//! Exact diversity penalties over the 16 possible completions of one prompt.
mod study;
#[cfg(test)]
mod tests;

use super::{RECENT_ROUNDS, ROUNDS};
use capri_group_replay::policy::{GROUP_SIZE, Group, PREFIX_LIMIT, PrefixValues, ROOT, sigmoid};

pub use study::{Study, run};

const COLUMNS: [&str; 5] = [
    "distinct",
    "entropy",
    "application_fraction",
    "late_distinct",
    "late_entropy",
];

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Penalty {
    None,
    PolicyFirst,
    UniformFirst,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Schedule {
    Always,
    Early,
    AllFailed,
    MatchingPairs,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Treatment {
    pub penalty: Penalty,
    pub schedule: Schedule,
    pub strength: f64,
}

pub const BASELINE: Treatment = Treatment {
    penalty: Penalty::None,
    schedule: Schedule::Always,
    strength: 0.0,
};

fn binary_entropy(logit: f64) -> f64 {
    let magnitude = logit.abs();
    (-magnitude).exp().ln_1p() + magnitude * sigmoid(-magnitude)
}

fn remaining_entropy(logits: &PrefixValues) -> [f64; 2 * PREFIX_LIMIT] {
    let mut entropy = [0.0; 2 * PREFIX_LIMIT];
    for prefix in (ROOT..PREFIX_LIMIT).rev() {
        let logit = logits[prefix];
        entropy[prefix] = binary_entropy(logit)
            + sigmoid(-logit) * entropy[2 * prefix]
            + sigmoid(logit) * entropy[2 * prefix + 1];
    }
    entropy
}

impl Treatment {
    // Freeze this decision and the observed fraction of equal pairs for every replay.
    pub fn for_group(self, round: usize, successes: usize, group: Group) -> Option<Self> {
        let enabled = match self.schedule {
            Schedule::Always => true,
            Schedule::Early => round < 3 * ROUNDS / 4,
            Schedule::AllFailed | Schedule::MatchingPairs => successes == 0,
        };
        if !enabled || self.strength == 0.0 {
            return None;
        }
        if self.schedule != Schedule::MatchingPairs {
            return Some(self);
        }
        let matches: usize = group
            .iter()
            .enumerate()
            .map(|(position, leaf)| {
                group[..position]
                    .iter()
                    .filter(|other| *other == leaf)
                    .count()
            })
            .sum();
        let pairs = GROUP_SIZE * (GROUP_SIZE - 1) / 2;
        (matches > 0).then_some(Self {
            strength: self.strength * matches as f64 / pairs as f64,
            ..self
        })
    }

    // Add the gradient of minus the selected sequence KL, recomputed at each pass.
    pub fn adjust(self, logits: &PrefixValues, changes: &mut PrefixValues) {
        match self.penalty {
            Penalty::None => {}
            Penalty::PolicyFirst => {
                let entropy = remaining_entropy(logits);
                let mut reach = [0.0; PREFIX_LIMIT];
                reach[ROOT] = 1.0;
                for prefix in ROOT..PREFIX_LIMIT {
                    if prefix != ROOT {
                        let parent = logits[prefix / 2];
                        reach[prefix] = reach[prefix / 2]
                            * sigmoid(if prefix % 2 == 1 { parent } else { -parent });
                    }
                    let logit = logits[prefix];
                    let continuation = entropy[2 * prefix + 1] - entropy[2 * prefix];
                    changes[prefix] += self.strength
                        * reach[prefix]
                        * sigmoid(logit)
                        * sigmoid(-logit)
                        * (continuation - logit);
                }
            }
            Penalty::UniformFirst => {
                for prefix in ROOT..PREFIX_LIMIT {
                    let reach = 1.0 / (1_usize << prefix.ilog2()) as f64;
                    changes[prefix] += self.strength * reach * (0.5 - sigmoid(logits[prefix]));
                }
            }
        }
    }
}

#[derive(Default)]
pub struct Diversity {
    unique: usize,
    entropy: f64,
    applications: usize,
    late_unique: usize,
    late_entropy: f64,
}

impl Diversity {
    pub fn observe(&mut self, round: usize, group: Group, sampling: &PrefixValues, enabled: bool) {
        let mut seen = [false; 2 * PREFIX_LIMIT];
        for leaf in group {
            seen[leaf] = true;
        }
        let unique = seen.into_iter().filter(|&present| present).count();
        let entropy = remaining_entropy(sampling)[ROOT];
        self.unique += unique;
        self.entropy += entropy;
        self.applications += usize::from(enabled);
        if round >= ROUNDS - RECENT_ROUNDS {
            self.late_unique += unique;
            self.late_entropy += entropy;
        }
    }

    fn means(self, prompts: usize) -> [f64; COLUMNS.len()] {
        let groups = (ROUNDS * prompts) as f64;
        let late_groups = (RECENT_ROUNDS * prompts) as f64;
        [
            self.unique as f64 / groups,
            self.entropy / groups,
            self.applications as f64 / groups,
            self.late_unique as f64 / late_groups,
            self.late_entropy / late_groups,
        ]
    }
}
