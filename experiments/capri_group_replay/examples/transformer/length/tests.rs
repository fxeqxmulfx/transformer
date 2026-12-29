use super::*;

#[test]
fn four_bits_match_prior_targets() {
    for (prompt, task) in TASKS.into_iter().enumerate() {
        assert_eq!(target(prompt, 4), task.target());
        assert_eq!(target(prompt, 8) % 256, (task.target() % 16) * 17);
    }
}

#[test]
fn compact_training_matches_the_original_decoder() {
    use crate::exploration::{BASELINE, Penalty, Schedule, Treatment};
    use crate::{Advantage, Parameters, Score, Setting, train_with};
    let exact = Treatment {
        penalty: Penalty::UniformFirst,
        schedule: Schedule::AllFailed,
        strength: STRENGTH,
    };
    let setting = Setting {
        advantage: Advantage::LeaveOneOut,
        passes: PASSES,
        rate: RATE,
    };
    for (method, treatment) in [(Method::None, BASELINE), (Method::Exact, exact)] {
        let seed = 41204;
        let (original, _) = train_with::<PROMPTS>(
            Parameters::new(seed),
            &TASKS,
            seed,
            setting,
            Score::CenterNegative,
            treatment,
        );
        let compact = train::<4>(seed, method, 4);
        for (index, column) in [0, 1, 9, 10, 13, 12, 14].into_iter().enumerate() {
            assert_eq!(compact[index], original.0[column]);
        }
    }
}

#[test]
fn prefix_reward_sums_the_correct_leaves() {
    let mut parameters = Weights::<8>::new(135);
    parameters.readout = [0.6; 8];
    let mut cache = Cache::new();
    for prompt in 0..PROMPTS {
        let prefix = target(prompt, 4);
        let sum: f64 = (0..16)
            .map(|suffix| cache.reward(&parameters, prompt, 16 * prefix + suffix))
            .sum();
        assert!((sum - cache.reward(&parameters, prompt, prefix)).abs() < 1e-13);
    }
}

#[test]
fn uniform_penalty_matches_enumeration_and_finite_differences() {
    let mut parameters = Weights::<6>::new(356);
    parameters.readout = [0.8, -0.7, 0.6, -0.5, 0.4, -0.3, 0.2, -0.1];
    let mut exact = Weights::default();
    let mut cache = Cache::new();
    cache.penalty(&parameters, &mut exact, 0, None, STRENGTH);
    let mut integrated = Weights::default();
    let mut path_cache = Cache::new();
    for leaf in 64..128 {
        path_cache.penalty(&parameters, &mut integrated, 0, Some(leaf), STRENGTH / 64.0);
    }
    assert_eq!(path_cache.bytes() * 63, cache.bytes() * 6);
    for (block, reference) in integrated.blocks().into_iter().zip(exact.blocks()) {
        for (actual, expected) in block.iter().flatten().zip(reference.iter().flatten()) {
            assert!((actual - expected).abs() < 1e-12);
        }
    }
    let mut objective = |weights: &Weights<6>| {
        let sum: f64 = (64..128)
            .map(|leaf| cache.reward(weights, 0, leaf).ln())
            .sum();
        STRENGTH * sum / 64.0
    };
    let step = 1e-5;
    for (block, row, column) in [(1, 5, 3), (2, 0, 1), (8, 0, 4)] {
        let weight = parameters.blocks()[block][row][column];
        parameters.blocks()[block][row][column] = weight + step;
        let plus = objective(&parameters);
        parameters.blocks()[block][row][column] = weight - step;
        let minus = objective(&parameters);
        parameters.blocks()[block][row][column] = weight;
        let derivative = (plus - minus) / (2.0 * step);
        assert!((derivative - exact.blocks()[block][row][column]).abs() < 1e-8);
    }
}

#[test]
fn no_mixed_group_leaves_the_policy_uniform() {
    let mut found = false;
    for seed in 0..16 {
        let control = train::<12>(seed, Method::None, 12);
        if control[6] == 0.0 {
            found = true;
            assert_eq!(control[0], 1.0 / 4096.0);
            for method in [
                Method::ObservedFresh,
                Method::MatchingPairs,
                Method::MixedBudget,
                Method::InitialOdds,
            ] {
                assert_eq!(train::<12>(seed, method, 12), control);
            }
            break;
        }
    }
    assert!(found);
}
