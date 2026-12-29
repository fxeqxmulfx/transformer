use super::*;
use policy::{PREFIX_LIMIT, ROOT, sigmoid};
use replay::divergence;

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual} versus {expected}"
    );
}

#[test]
fn weights_match_the_individual_baselines() {
    for successes in 0..=GROUP_SIZE {
        let group = std::array::from_fn(|index| if index < successes { 7 } else { 4 });
        let size = GROUP_SIZE as f64;
        let mean = successes as f64 / size;
        for advantage in [Advantage::LeaveOneOut, Advantage::Standardized] {
            let batch = Batch::new(Task::Separate, group, advantage);
            let mut expected = 0.0;
            for (index, &path) in group.iter().enumerate() {
                if path != 7 {
                    continue;
                }
                let others = group
                    .iter()
                    .enumerate()
                    .filter(|&(other, &answer)| other != index && answer == 7)
                    .count();
                expected += match advantage {
                    Advantage::LeaveOneOut => 2.0 * (1.0 - others as f64 / (size - 1.0)),
                    Advantage::Standardized => (1.0 - mean) / ((mean * (1.0 - mean)).sqrt() + 1e-8),
                };
            }
            close(batch.chosen[ROOT], expected / size, 1e-14);
            close(batch.mass[2], -expected / size, 1e-14);
            close(batch.mass[3], expected / size, 1e-14);
            assert_eq!(batch.mass[ROOT], 0.0);
        }
    }
}

#[test]
fn exhaustive_replay_has_opposite_effects_on_the_two_branches() {
    let sampling = Separate::default().logits();
    for advantage in [Advantage::LeaveOneOut, Advantage::Standardized] {
        let setting = Setting {
            advantage,
            passes: 8,
            rate: 1.0,
        };
        let mut strict = [0; 2];
        for encoded in 0..GROUP_COUNT {
            let batch = Batch::new(Task::Separate, decode(encoded), advantage);
            assert_eq!(batch.mass[ROOT], 0.0);
            assert!(batch.mass[2] <= 0.0 && batch.mass[3] >= 0.0);
            let outcome = |score| batch.replay(&mut Separate::default(), &sampling, setting, score);
            let reinforce = outcome(Score::Reinforce);
            let capri = outcome(Score::Capri);
            assert_eq!(capri[ROOT], reinforce[ROOT]);
            let gaps = [reinforce[2].abs() - capri[2].abs(), capri[3] - reinforce[3]];
            for (count, gap) in strict.iter_mut().zip(gaps) {
                assert!(gap >= -1e-13);
                *count += usize::from(gap > 1e-13);
            }
        }
        assert!(strict[0] > 0 && strict[1] > 0);
    }
}

#[test]
fn replay_matches_the_two_token_expectation_after_external_policy_change() {
    let mut changed = [0.0; PREFIX_LIMIT];
    changed[2] = 9_f64.ln();
    let mut totals = [[0.0; 3]; 2];
    for encoded in 0..GROUP_COUNT {
        let batch = Batch::new(Task::Separate, decode(encoded), Advantage::LeaveOneOut);
        for (total, reference) in totals.iter_mut().zip([[0.0; PREFIX_LIMIT], changed]) {
            for (sum, entry) in total.iter_mut().zip(&batch.gradient(&reference)[ROOT..4]) {
                *sum += entry;
            }
        }
    }
    for (total, expected) in totals
        .into_iter()
        .zip([[0.25, 0.0, 0.25], [0.25, 0.1, 0.25]])
    {
        for (sum, value) in total.into_iter().zip(expected) {
            close(sum / GROUP_COUNT as f64, value, 1e-12);
        }
    }
}

#[test]
fn divergence_works_at_saturation_and_path_averages_match_enumeration() {
    close(divergence(0.0, 100.0), 50.0 - 2_f64.ln(), 1e-13);
    close(divergence(100.0, -100.0), 100.0, 1e-13);
    let sampling = Separate {
        logits: [0.6, -0.2, 1.0],
    }
    .logits();
    let current = Separate {
        logits: [0.3, 1.5, -0.9],
    }
    .logits();
    let mut measurements = Measurements::default();
    measurements.observe(Task::Separate, &sampling, &current);
    let values = measurements.finish(1);
    let mut failed = 0.0;
    let mut failed_mass = 0.0;
    for leaf in 4..8 {
        let mut probability = 1.0;
        let mut distance = 0.0;
        let mut path = leaf;
        while path > ROOT {
            let original = sigmoid(sampling[path / 2]);
            let updated = sigmoid(current[path / 2]);
            probability *= if path % 2 == 1 {
                original
            } else {
                1.0 - original
            };
            distance += original * (original / updated).ln()
                + (1.0 - original) * ((1.0 - original) / (1.0 - updated)).ln();
            path /= 2;
        }
        if leaf == 7 {
            close(values[5], distance, 1e-14);
        } else {
            failed += probability * distance;
            failed_mass += probability;
        }
    }
    close(values[6], failed / failed_mass, 1e-14);
}

#[test]
fn shared_backpropagation_matches_a_directional_derivative() {
    let mut policy = Shared::new(42);
    policy.outputs = [0.3, -0.2, 0.5, 0.1, -0.4, 0.2, 0.1, 0.6];
    let previous_inputs = policy.inputs;
    let previous_outputs = policy.outputs;
    let batch = Batch::new(
        Task::Shared,
        [26, 26, 29, 28, 25, 24, 18, 20],
        Advantage::LeaveOneOut,
    );
    let gradient = batch.gradient(&policy.logits());
    policy.ascend(&gradient, 1.0);
    let perturbed = |step: f64| {
        let mut candidate = Shared::new(42);
        for (unit, input) in candidate.inputs.iter_mut().enumerate() {
            for (position, weight) in input.iter_mut().enumerate() {
                *weight += step * (policy.inputs[unit][position] - previous_inputs[unit][position]);
            }
            candidate.outputs[unit] =
                previous_outputs[unit] + step * (policy.outputs[unit] - previous_outputs[unit]);
        }
        candidate.refresh();
        candidate
            .logits()
            .iter()
            .zip(gradient)
            .map(|(logit, change)| logit * change)
            .sum::<f64>()
    };
    let squared_norm: f64 = policy
        .inputs
        .iter()
        .flatten()
        .chain(&policy.outputs)
        .zip(previous_inputs.iter().flatten().chain(&previous_outputs))
        .map(|(current, previous)| (current - previous).powi(2))
        .sum();
    assert!(squared_norm > 1e-4);
    close(
        (perturbed(1e-5) - perturbed(-1e-5)) / 2e-5,
        squared_norm,
        1e-9,
    );
}

#[test]
fn curvature_depends_on_the_sum_of_advantages_at_the_prefix() {
    let batch = Batch::new(
        Task::Separate,
        [7, 7, 6, 6, 6, 5, 4, 4],
        Advantage::LeaveOneOut,
    );
    let sampling = Separate {
        logits: [0.8, 0.1, -0.3],
    }
    .logits();
    let step = 1e-5;
    let plus = batch.gradient(&sampling.map(|logit| logit + step));
    let minus = batch.gradient(&sampling.map(|logit| logit - step));
    for prefix in ROOT..4 {
        let probability = sigmoid(sampling[prefix]);
        let derivative = (plus[prefix] - minus[prefix]) / (2.0 * step);
        close(
            derivative,
            -batch.mass[prefix] * probability * (1.0 - probability),
            1e-10,
        );
    }
    let setting = Setting {
        advantage: Advantage::LeaveOneOut,
        passes: 8,
        rate: 0.25,
    };
    let mut policy = Separate {
        logits: [0.8, 0.1, -0.3],
    };
    let updated = batch.replay(&mut policy, &sampling, setting, Score::Capri);
    for prefix in ROOT..4 {
        close(
            updated[prefix],
            sampling[prefix] + 2.0 * batch.gradient(&sampling)[prefix],
            1e-14,
        );
    }
}

#[test]
fn selective_centering_changes_only_the_chosen_sign_with_separate_logits() {
    let setting = Setting {
        advantage: Advantage::LeaveOneOut,
        passes: 8,
        rate: 1.0,
    };
    let batch = Batch::new(Task::Separate, [7, 7, 6, 6, 6, 5, 4, 4], setting.advantage);
    let sampling = Separate::default().logits();
    let run = |score| batch.replay(&mut Separate::default(), &sampling, setting, score);
    let baseline = run(Score::Reinforce);
    let centered = run(Score::Capri);
    assert_ne!(baseline[2], centered[2]);
    assert_ne!(baseline[3], centered[3]);
    assert_eq!(
        run(Score::CenterNegative)[ROOT..4],
        [baseline[ROOT], centered[2], baseline[3]]
    );
    assert_eq!(
        run(Score::CenterPositive)[ROOT..4],
        [baseline[ROOT], baseline[2], centered[3]]
    );
}
