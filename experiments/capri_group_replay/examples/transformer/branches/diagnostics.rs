//! Compare two replays of the same group before any resampling.
use super::{Answers, Branch, Draw, training::Network};
use crate::layers::PROMPTS;
use capri_group_replay::policy::path_probability;

pub(super) const COLUMNS: [&str; 7] = [
    "conditional_before",
    "conditional_centered",
    "conditional_ordinary",
    "conditional_gain",
    "joint_centered",
    "joint_ordinary",
    "joint_gain",
];
type Totals = [f64; COLUMNS.len()];
pub(super) type Probes = [Probe; 2];

#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub(super) struct Probe {
    pub count: usize,
    pub totals: Totals,
}

impl Probe {
    pub fn observe(
        &mut self,
        branch: Branch,
        answers: &[Answers; PROMPTS],
        draws: &[Draw; PROMPTS],
        selected: &Network,
        comparison: &Network,
    ) {
        for (prompt, draw) in draws.iter().enumerate() {
            let task = &answers[prompt];
            let selected_logits = &selected.trees[prompt].logits;
            let alternative_logits = &comparison.trees[prompt].logits;
            let before = task.values(&draw.sampling);
            let centered = task.values(selected_logits);
            let ordinary = task.values(alternative_logits);
            for (prefix, &kind) in draw.branches.iter().enumerate() {
                if kind != Some(branch) {
                    continue;
                }
                let selected_joint = path_probability(prefix, selected_logits) * centered[prefix];
                let alternative_joint =
                    path_probability(prefix, alternative_logits) * ordinary[prefix];
                let measurements = [
                    before[prefix],
                    centered[prefix],
                    ordinary[prefix],
                    centered[prefix] - ordinary[prefix],
                    selected_joint,
                    alternative_joint,
                    selected_joint - alternative_joint,
                ];
                self.count += 1;
                for (total, value) in self.totals.iter_mut().zip(measurements) {
                    *total += value;
                }
            }
        }
    }
}

// A prefix event is the unit of averaging. Independent seeds are the units
// of uncertainty, including those with no events in this category.
pub(super) fn summarize(probes: &[Probe]) -> Option<(usize, Totals, Totals)> {
    let count: usize = probes.iter().map(|probe| probe.count).sum();
    if count == 0 {
        return None;
    }
    let seeds = probes.len() as f64;
    let means = std::array::from_fn(|column| {
        probes.iter().map(|probe| probe.totals[column]).sum::<f64>() / count as f64
    });
    let errors = std::array::from_fn(|column| {
        let squares = probes
            .iter()
            .map(|probe| (probe.totals[column] - probe.count as f64 * means[column]).powi(2))
            .sum::<f64>();
        (seeds / (seeds - 1.0) * squares).sqrt() / count as f64
    });
    Some((count, means, errors))
}
