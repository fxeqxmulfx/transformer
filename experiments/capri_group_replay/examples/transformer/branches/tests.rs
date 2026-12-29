use super::diagnostics::{Probe, Probes, summarize};
use super::training::{Network, train};
use super::*;
use crate::layers::{PROMPTS, Parameters};
use crate::{SUFFIXES, train as original_training};
use capri_group_replay::policy::{Stream, path_probability};
use capri_group_replay::replay::Setting;

const FAMILIES: [TaskFamily; 4] = [
    TaskFamily::Suffix,
    TaskFamily::Fork,
    TaskFamily::Uneven,
    TaskFamily::Copy,
];

#[test]
fn winning_sets_and_conditional_values_match_leaf_enumeration() {
    let logits = std::array::from_fn(|prefix| (prefix as f64 - 6.0) / 3.0);
    for (family, count) in FAMILIES.into_iter().zip([2, 2, 4, 8]) {
        for (prompt, target) in TASKS.into_iter().enumerate() {
            let answers = Answers::new(family, prompt);
            let winners: Vec<_> = (PREFIX_LIMIT..NODES)
                .filter(|&leaf| answers.viable[leaf])
                .collect();
            assert_eq!(winners.len(), count);
            assert!(answers.viable[2] && answers.viable[3]);
            match family {
                TaskFamily::Suffix => {
                    assert_eq!(winners, SUFFIXES[prompt].winners().collect::<Vec<_>>())
                }
                TaskFamily::Fork => assert_eq!(winners[0] ^ winners[1], 0b1110),
                TaskFamily::Uneven => {
                    assert_eq!(
                        winners
                            .iter()
                            .filter(|&&leaf| leaf / 8 == target.target() / 8)
                            .count(),
                        1
                    );
                }
                TaskFamily::Copy => {
                    assert!(
                        answers.viable[ROOT..PREFIX_LIMIT]
                            .iter()
                            .all(|&viable| viable)
                    );
                    for leaf in &winners {
                        let bits = [leaf / 8 % 2, leaf / 4 % 2, leaf / 2 % 2, leaf % 2];
                        assert_eq!(bits[3] == bits[prompt / 2], prompt % 2 == 0);
                    }
                }
            }
            let values = answers.values(&logits);
            for (prefix, &value) in values.iter().enumerate().take(PREFIX_LIMIT).skip(ROOT) {
                let joint: f64 = winners
                    .iter()
                    .filter(|&&leaf| leaf >> (leaf.ilog2() - prefix.ilog2()) == prefix)
                    .map(|&leaf| path_probability(leaf, &logits))
                    .sum();
                assert!((path_probability(prefix, &logits) * value - joint).abs() < 1e-14);
                assert_eq!(answers.viable[prefix], joint > 0.0);
            }
        }
    }
}

#[test]
fn distinguish_a_missed_winner_from_a_sampled_winner_on_a_negative_branch() {
    let answers = Answers::new(TaskFamily::Suffix, 0);
    let sampling = [0.0; PREFIX_LIMIT];
    let current = [1.0; PREFIX_LIMIT];
    // 0010 and 1010 win. The zero branch has one or zero sampled winners.
    for (first, branch) in [(18, Branch::Seen), (16, Branch::Missed)] {
        let draw = Draw::new(&answers, sampling, [first, 26, 26, 26, 16, 16, 16, 16]);
        assert_eq!(draw.branches[ROOT], None);
        assert_eq!(draw.branches[2], Some(branch));
        assert_eq!(draw.branches[8], Some(Branch::Dead));
        if branch == Branch::Seen {
            assert!((draw.batch.mass[2] + 12.0 / 28.0).abs() < 1e-14);
        }
        let centered = draw.gradient(&current, Method::Negative);
        let ordinary = draw.gradient(&current, Method::DeadOnly);
        assert_ne!(centered[2], ordinary[2]);
        assert_eq!(centered[8], ordinary[8]);
        assert_eq!(
            draw.gradient(&current, Method::NoWinner)[2],
            if branch == Branch::Seen {
                ordinary[2]
            } else {
                centered[2]
            }
        );
        assert_eq!(
            draw.gradient(&current, Method::ExceptMissed)[2],
            if branch == Branch::Missed {
                ordinary[2]
            } else {
                centered[2]
            }
        );
    }
}

#[test]
fn centering_can_limit_damage_even_when_the_branch_contains_a_sampled_win() {
    let answers = Answers::new(TaskFamily::Suffix, 0);
    let sampling = [0.0; PREFIX_LIMIT];
    let draw = Draw::new(&answers, sampling, [18, 26, 26, 26, 16, 16, 16, 16]);
    let [selected, ordinary] = [Method::Negative, Method::DeadOnly].map(|method| {
        let mut logits = sampling;
        for _ in 0..8 {
            logits[2] += draw.gradient(&logits, method)[2] / 8.0;
        }
        answers.values(&logits)[2]
    });
    assert!((selected - sigmoid(-3.0 / 14.0) / 4.0).abs() < 1e-14);
    assert!((ordinary - 0.111022128929).abs() < 1e-12);
    assert!(ordinary < selected && selected < answers.values(&sampling)[2]);
}

#[test]
fn every_intervention_preserves_the_first_step() {
    for family in FAMILIES {
        let answers = std::array::from_fn(|prompt| Answers::new(family, prompt));
        let initial = Network::new(Parameters::new(654));
        let draws = initial.draw(&answers, &mut Stream(432));
        let results = [
            Method::Negative,
            Method::DeadOnly,
            Method::NoWinner,
            Method::Reinforce,
            Method::Capri,
            Method::ExceptMissed,
        ]
        .map(|method| {
            let mut network = Network::new(initial.parameters.clone());
            network.replay(&draws, method, 1);
            network.trees.map(|tree| tree.logits)
        });
        assert!(results.windows(2).all(|pair| pair[0] == pair[1]));
    }
}

#[test]
fn replay_diagnostics_leave_the_original_suffix_training_unchanged() {
    let answers = std::array::from_fn(|prompt| Answers::new(TaskFamily::Suffix, prompt));
    let setting = Setting {
        advantage: Advantage::LeaveOneOut,
        passes: 8,
        rate: 0.125,
    };
    let seed = 250;
    let original = original_training::<PROMPTS>(
        Parameters::new(seed),
        &SUFFIXES,
        seed,
        setting,
        Score::CenterNegative,
    );
    let mut probes = Probes::default();
    let selected = train(seed, &answers, Method::Negative, Some(&mut probes));
    assert_eq!(selected, train(seed, &answers, Method::Negative, None));
    assert!((selected[0] - original.0[0]).abs() < 1e-14);
    assert!(probes.iter().all(|probe| probe.count > 0));
}

#[test]
fn no_dead_prefixes_makes_the_oracle_identical_to_reinforce() {
    let answers = std::array::from_fn(|prompt| Answers::new(TaskFamily::Copy, prompt));
    let oracle = train(321, &answers, Method::DeadOnly, None);
    assert_eq!(oracle[3], 0.0);
    assert_eq!(oracle, train(321, &answers, Method::Reinforce, None));
}

#[test]
fn event_means_weight_each_prefix_but_standard_errors_cluster_by_seed() {
    let mut first = Probe::default();
    let mut second = Probe::default();
    first.count = 3;
    first.totals[0] = 3.0;
    second.count = 1;
    let (count, means, errors) = summarize(&[first, second]).unwrap();
    assert_eq!(count, 4);
    assert_eq!(means[0], 0.75);
    assert_eq!(errors[0], 0.375);
    assert!(summarize(&[Probe::default(); 2]).is_none());
}
