use super::*;
use crate::{Advantage, Batch, Score, TASKS};
use capri_group_replay::policy::path_probability;

fn objective(penalty: Penalty, logits: &PrefixValues) -> f64 {
    let uniform = 1.0 / PREFIX_LIMIT as f64;
    (PREFIX_LIMIT..2 * PREFIX_LIMIT)
        .map(|leaf| {
            let probability = path_probability(leaf, logits);
            match penalty {
                Penalty::None => 0.0,
                Penalty::PolicyFirst => -probability * (probability / uniform).ln(),
                Penalty::UniformFirst => -uniform * (uniform / probability).ln(),
            }
        })
        .sum()
}

#[test]
fn exact_sequence_gradients_match_finite_differences() {
    let logits = std::array::from_fn(|prefix| 3.0 * (prefix as f64).sin());
    let entropy = remaining_entropy(&logits)[ROOT];
    let expected = (PREFIX_LIMIT as f64).ln() + objective(Penalty::PolicyFirst, &logits);
    assert!((expected - entropy).abs() < 1e-12);
    for penalty in [Penalty::PolicyFirst, Penalty::UniformFirst] {
        let treatment = Treatment {
            penalty,
            schedule: Schedule::Always,
            strength: 0.3,
        };
        let mut changes = [0.7; PREFIX_LIMIT];
        treatment.adjust(&logits, &mut changes);
        for prefix in ROOT..PREFIX_LIMIT {
            let step = 1e-5;
            let mut plus = logits;
            let mut minus = logits;
            plus[prefix] += step;
            minus[prefix] -= step;
            let derivative =
                (objective(penalty, &plus) - objective(penalty, &minus)) / (2.0 * step);
            assert!((changes[prefix] - 0.7 - 0.3 * derivative).abs() < 1e-9);
        }
    }
}

#[test]
fn only_uniform_first_keeps_a_large_gradient_at_saturation() {
    for penalty in [Penalty::PolicyFirst, Penalty::UniformFirst] {
        let treatment = Treatment {
            penalty,
            schedule: Schedule::Always,
            strength: 1.0,
        };
        let mut changes = [0.0; PREFIX_LIMIT];
        treatment.adjust(&[0.0; PREFIX_LIMIT], &mut changes);
        assert_eq!(changes, [0.0; PREFIX_LIMIT]);
        treatment.adjust(&[100.0; PREFIX_LIMIT], &mut changes);
        let expected = if penalty == Penalty::PolicyFirst {
            0.0
        } else {
            -0.5
        };
        assert!((changes[ROOT] - expected).abs() < 1e-12);
    }
}

#[test]
fn schedules_gate_the_penalty_per_prompt() {
    let mut treatment = Treatment {
        penalty: Penalty::UniformFirst,
        schedule: Schedule::Early,
        strength: 0.1,
    };
    let group = [PREFIX_LIMIT; GROUP_SIZE];
    assert!(treatment.for_group(47, 8, group).is_some());
    assert!(treatment.for_group(48, 0, group).is_none());
    treatment.schedule = Schedule::AllFailed;
    assert!(treatment.for_group(63, 0, group).is_some());
    assert!(treatment.for_group(63, 1, group).is_none());
    assert!(treatment.for_group(63, 8, group).is_none());
    assert!(BASELINE.for_group(0, 0, group).is_none());
}

#[test]
fn matching_pairs_weights_only_repeated_failures() {
    let treatment = Treatment {
        penalty: Penalty::UniformFirst,
        schedule: Schedule::MatchingPairs,
        strength: 1.0,
    };
    let distinct = std::array::from_fn(|position| PREFIX_LIMIT + position);
    let identical = [PREFIX_LIMIT; GROUP_SIZE];
    let split = [16, 16, 16, 16, 17, 17, 17, 17];
    assert!(treatment.for_group(0, 0, distinct).is_none());
    assert_eq!(treatment.for_group(0, 0, identical), Some(treatment));
    assert!(treatment.for_group(0, 4, split).is_none());
    assert_eq!(
        treatment.for_group(0, 0, split).unwrap().strength,
        3.0 / 7.0
    );
}

#[test]
fn uniform_first_preserves_concavity_for_selective_centering() {
    let sampling = [0.0; PREFIX_LIMIT];
    let current = std::array::from_fn(|prefix| (prefix as f64).sin());
    let task = TASKS[0];
    let group = [task.target(), 16, 17, 18, 19, 20, 21, 22];
    let batch = Batch::new(task, group, Advantage::LeaveOneOut);
    assert!(batch.mass.iter().any(|&mass| mass < 0.0));
    assert!(batch.mass.iter().any(|&mass| mass > 0.0));
    let treatment = Treatment {
        penalty: Penalty::UniformFirst,
        schedule: Schedule::Always,
        strength: 0.3,
    };
    let gradient = |logits: &PrefixValues| {
        let mut changes = batch.replay_gradient(Score::CenterNegative, &sampling, logits);
        treatment.adjust(logits, &mut changes);
        changes
    };
    for prefix in ROOT..PREFIX_LIMIT {
        let mut plus = current;
        let mut minus = current;
        let step = 1e-5;
        plus[prefix] += step;
        minus[prefix] -= step;
        let slope = (gradient(&plus)[prefix] - gradient(&minus)[prefix]) / (2.0 * step);
        let probability = sigmoid(current[prefix]);
        let reach = 2.0_f64.powi(-(prefix.ilog2() as i32));
        let expected = -(batch.mass[prefix].max(0.0) + treatment.strength * reach)
            * probability
            * (1.0 - probability);
        assert!(slope < 0.0 && (slope - expected).abs() < 1e-9);
    }
}
