use super::*;
use crate::exploration::{BASELINE, Penalty, Schedule, Treatment};
use crate::{Advantage, PROMPTS, Parameters, SUFFIXES, Score, Setting, TASKS, Tree, train_with};
use capri_group_replay::policy::sigmoid;

#[test]
fn full_paths_equal_the_uniform_gradient_in_expectation() {
    let group = [PREFIX_LIMIT; GROUP_SIZE];
    let logits = std::array::from_fn(|prefix| 2.0 * (prefix as f64).cos());
    let mut expected = [0.0; PREFIX_LIMIT];
    Treatment {
        penalty: Penalty::UniformFirst,
        schedule: Schedule::AllFailed,
        strength: STRENGTH,
    }
    .adjust(&logits, &mut expected);
    for method in [
        Method::Exact,
        Method::Fresh,
        Method::Frozen,
        Method::Balanced,
        Method::StratifiedPair,
        Method::StratifiedFour,
    ] {
        for pass in 0..PASSES {
            let mut average = [0.0; PREFIX_LIMIT];
            // The estimate is additive across strata, so it suffices to
            // integrate each marginal, using a common uniform offset.
            for offset in 0..PATHS {
                let draws = Draws([[offset; 4]; PASSES]);
                let weights = method.weights(group, &draws, pass);
                for prefix in ROOT..PREFIX_LIMIT {
                    average[prefix] +=
                        STRENGTH * weights[prefix] * (0.5 - sigmoid(logits[prefix])) / PATHS as f64;
                }
            }
            for prefix in ROOT..PREFIX_LIMIT {
                assert!((average[prefix] - expected[prefix]).abs() < 1e-14);
            }
        }
    }
}

#[test]
fn balanced_schedule_covers_every_path_once_at_fixed_logits() {
    let group = [PREFIX_LIMIT; GROUP_SIZE];
    let mut draws = Draws::new(&mut Stream(234));
    for offset in 0..PATHS {
        draws.0[0][0] = offset;
        let mut means = [0.0; PREFIX_LIMIT];
        for pass in 0..PASSES {
            let weights = Method::Balanced.weights(group, &draws, pass);
            for prefix in ROOT..PREFIX_LIMIT {
                means[prefix] += weights[prefix] / PASSES as f64;
            }
        }
        assert_eq!(means, Method::Exact.weights(group, &draws, 0));
    }
}

#[test]
fn observed_paths_preserve_multiplicity_and_have_no_extra_prefixes() {
    let group = [16, 16, 17, 17, 17, 17, 30, 31];
    let draws = Draws::new(&mut Stream(42));
    let weights = Method::Observed.weights(group, &draws, 3);
    assert_eq!(weights[ROOT], 1.0);
    for prefix in [2, 4, 8] {
        assert_eq!(weights[prefix], 0.75);
    }
    for prefix in [3, 7, 15] {
        assert_eq!(weights[prefix], 0.25);
    }
    assert_eq!(weights.iter().filter(|&&weight| weight != 0.0).count(), 7);
}

#[test]
fn a_single_observed_path_averages_to_the_empirical_weights() {
    let group = [16, 17, 17, 25, 28, 28, 28, 31];
    let mut draws = Draws::new(&mut Stream(42));
    let empirical = Method::Observed.weights(group, &draws, 0);
    for method in [
        Method::ObservedFresh,
        Method::ObservedInOrder,
        Method::ObservedFrozen,
    ] {
        let mut average = [0.0; PREFIX_LIMIT];
        for index in 0..GROUP_SIZE {
            draws.0[0][0] = index;
            draws.0[3][0] = index;
            let pass = if method == Method::ObservedInOrder {
                index
            } else {
                3
            };
            let weights = method.weights(group, &draws, pass);
            assert_eq!(weights.iter().sum::<f64>(), 4.0);
            for prefix in ROOT..PREFIX_LIMIT {
                average[prefix] += weights[prefix] / GROUP_SIZE as f64;
            }
        }
        assert_eq!(average, empirical);
    }
}

#[test]
fn sparse_cache_only_computes_required_ancestors_and_matches_full_backpropagation() {
    let mut parameters = Parameters::new(500);
    parameters.readout = [0.5; crate::layers::WIDTH];
    let complete = Tree::new(&parameters, 2);
    let mut sparse = Tree::default();
    for (prefix, expected) in [(11, 4), (11, 4), (10, 5), (12, 8)] {
        assert_eq!(
            sparse.evaluate(&parameters, 2, prefix),
            complete.logits[prefix]
        );
        assert_eq!(sparse.count(), expected);
    }
    let mut changes = [0.0; PREFIX_LIMIT];
    changes[10] = 0.2;
    changes[11] = -0.3;
    changes[12] = 0.7;
    let mut actual = Parameters::default();
    let mut expected = Parameters::default();
    sparse.backward(&parameters, 2, &changes, &mut actual);
    complete.backward(&parameters, 2, &changes, &mut expected);
    assert_eq!(actual.blocks(), expected.blocks());
}

#[test]
fn sparse_training_reproduces_the_full_decoder() {
    let uniform = Treatment {
        penalty: Penalty::UniformFirst,
        schedule: Schedule::AllFailed,
        strength: STRENGTH,
    };
    let setting = Setting {
        advantage: Advantage::LeaveOneOut,
        passes: PASSES,
        rate: RATE,
    };
    for tasks in [&TASKS, &SUFFIXES] {
        for (method, treatment) in [(Method::None, BASELINE), (Method::Exact, uniform)] {
            let seed = 20735;
            let (full, _) = train_with::<PROMPTS>(
                Parameters::new(seed),
                tasks,
                seed,
                setting,
                Score::CenterNegative,
                treatment,
            );
            let sparse = training::train(seed, tasks, method);
            for (column, original) in [0, 1, 9, 10, 13, 12].into_iter().enumerate() {
                assert_eq!(sparse[column], full.0[original]);
            }
        }
    }
}
