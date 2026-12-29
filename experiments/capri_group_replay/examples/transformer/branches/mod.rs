//! Does the sign rule still help when a below-average prefix can win?
pub mod conflict;
mod diagnostics;
mod study;
#[cfg(test)]
mod tests;
mod training;

use crate::TASKS;
use capri_group_replay::policy::{GROUP_SIZE, Group, PREFIX_LIMIT, PrefixValues, ROOT, sigmoid};
use capri_group_replay::replay::{Advantage, Batch, Score};
pub use study::run;

const NODES: usize = 2 * PREFIX_LIMIT;

#[derive(Clone, Copy, Debug)]
enum TaskFamily {
    Suffix,
    Fork,
    Uneven,
    Copy,
}

struct Answers {
    viable: [bool; NODES],
}

impl Answers {
    fn new(family: TaskFamily, prompt: usize) -> Self {
        let mut viable = [false; NODES];
        for (leaf, accepted) in viable.iter_mut().enumerate().skip(PREFIX_LIMIT) {
            let difference = leaf ^ TASKS[prompt].target();
            *accepted = match family {
                TaskFamily::Suffix => matches!(difference, 0 | 0b1000),
                TaskFamily::Fork => matches!(difference, 0 | 0b1110),
                TaskFamily::Uneven => matches!(difference, 0 | 0b1001 | 0b1010 | 0b1100),
                TaskFamily::Copy => {
                    let source = (leaf >> (3 - prompt / 2)) % 2;
                    leaf % 2 == source ^ (prompt % 2)
                }
            };
        }
        for prefix in (ROOT..PREFIX_LIMIT).rev() {
            viable[prefix] = viable[2 * prefix] || viable[2 * prefix + 1];
        }
        Self { viable }
    }

    // Conditional success even if the probability of reaching this prefix rounds to zero.
    fn values(&self, logits: &PrefixValues) -> [f64; NODES] {
        let mut values = self.viable.map(f64::from);
        for prefix in (ROOT..PREFIX_LIMIT).rev() {
            values[prefix] = sigmoid(-logits[prefix]) * values[2 * prefix]
                + sigmoid(logits[prefix]) * values[2 * prefix + 1];
        }
        values
    }
}

// Classify only negative masses. A winner is counted in the current group.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Branch {
    Dead,
    Missed,
    Seen,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Method {
    Negative,
    DeadOnly,
    NoWinner,
    Reinforce,
    Capri,
    // A one-round diagnostic on the Negative trajectory.
    ExceptMissed,
}

struct Draw {
    sampling: PrefixValues,
    batch: Batch,
    branches: [Option<Branch>; PREFIX_LIMIT],
    active: bool,
}

impl Draw {
    fn new(answers: &Answers, sampling: PrefixValues, group: Group) -> Self {
        let rewards = group.map(|leaf| answers.viable[leaf]);
        let batch = Batch::from_outcomes(group, rewards, Advantage::LeaveOneOut);
        let mut seen = [false; PREFIX_LIMIT];
        for (leaf, reward) in group.into_iter().zip(rewards) {
            if reward {
                let mut prefix = leaf / 2;
                while prefix >= ROOT {
                    seen[prefix] = true;
                    prefix /= 2;
                }
            }
        }
        let branches = std::array::from_fn(|prefix| {
            if batch.mass[prefix] >= 0.0 {
                None
            } else if seen[prefix] {
                Some(Branch::Seen)
            } else if answers.viable[prefix] {
                Some(Branch::Missed)
            } else {
                Some(Branch::Dead)
            }
        });
        let wins = rewards.into_iter().filter(|reward| *reward).count();
        Self {
            sampling,
            batch,
            branches,
            active: (1..GROUP_SIZE).contains(&wins),
        }
    }

    fn gradient(&self, current: &PrefixValues, method: Method) -> PrefixValues {
        let score = match method {
            Method::Negative => Score::CenterNegative,
            Method::Reinforce => Score::Reinforce,
            Method::Capri => Score::Capri,
            Method::DeadOnly | Method::NoWinner | Method::ExceptMissed => {
                let reference = std::array::from_fn(|prefix| {
                    let centered = match self.branches[prefix] {
                        Some(Branch::Dead) => true,
                        Some(Branch::Missed) => method == Method::NoWinner,
                        Some(Branch::Seen) => method == Method::ExceptMissed,
                        None => false,
                    };
                    if centered {
                        self.sampling[prefix]
                    } else {
                        current[prefix]
                    }
                });
                return self.batch.gradient(&reference);
            }
        };
        self.batch.replay_gradient(score, &self.sampling, current)
    }
}
