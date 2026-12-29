//! All passes in one round share the trajectories, advantages and sampling policy.
use crate::policy::{
    GROUP_SIZE, Group, PREFIX_LIMIT, Policy, PrefixValues, ROOT, Task, path_probability, sigmoid,
};

#[derive(Clone, Copy, Debug)]
pub enum Score {
    Reinforce,
    Capri,
    CenterNegative,
    CenterPositive,
}

#[derive(Clone, Copy, Debug)]
pub enum Advantage {
    LeaveOneOut,
    Standardized,
}

#[derive(Clone, Copy)]
pub struct Setting {
    pub advantage: Advantage,
    pub passes: usize,
    pub rate: f64,
}

pub struct Batch {
    // Coefficients of the chosen logit and the log-partition at each prefix.
    pub chosen: PrefixValues,
    pub mass: PrefixValues,
}

impl Batch {
    pub fn new(task: Task, group: Group, advantage: Advantage) -> Self {
        Self::from_outcomes(group, group.map(|path| task.viable(path)), advantage)
    }

    /// Use only the observed binary rewards, including for tasks with many winning leaves.
    pub fn from_outcomes(group: Group, rewards: [bool; GROUP_SIZE], advantage: Advantage) -> Self {
        let successes = rewards.iter().filter(|&&reward| reward).count() as f64;
        let size = GROUP_SIZE as f64;
        let mean = successes / size;
        // Accumulate K R_i - successes as integers before scaling, including 1/K.
        let scale = match advantage {
            Advantage::LeaveOneOut => 2.0 / (size * (size - 1.0)),
            Advantage::Standardized => 1.0 / (size * size * ((mean * (1.0 - mean)).sqrt() + 1e-8)),
        };
        let mut chosen = [0.0; PREFIX_LIMIT];
        let mut mass = [0.0; PREFIX_LIMIT];
        for (mut path, reward) in group.into_iter().zip(rewards) {
            let numerator = if reward { size - successes } else { -successes };
            while path > ROOT {
                if path % 2 == 1 {
                    chosen[path / 2] += numerator;
                }
                mass[path / 2] += numerator;
                path /= 2;
            }
        }
        Self {
            chosen: chosen.map(|weight| weight * scale),
            mass: mass.map(|weight| weight * scale),
        }
    }

    pub fn gradient(&self, reference: &PrefixValues) -> PrefixValues {
        std::array::from_fn(|prefix| {
            self.chosen[prefix] - self.mass[prefix] * sigmoid(reference[prefix])
        })
    }

    pub fn replay_gradient(
        &self,
        score: Score,
        sampling: &PrefixValues,
        current: &PrefixValues,
    ) -> PrefixValues {
        let reference = std::array::from_fn(|prefix| {
            let centered = match score {
                Score::Reinforce => false,
                Score::Capri => true,
                Score::CenterNegative => self.mass[prefix] < 0.0,
                Score::CenterPositive => self.mass[prefix] > 0.0,
            };
            if centered {
                sampling[prefix]
            } else {
                current[prefix]
            }
        });
        self.gradient(&reference)
    }

    pub fn replay(
        &self,
        policy: &mut impl Policy,
        sampling: &PrefixValues,
        setting: Setting,
        score: Score,
    ) -> PrefixValues {
        let mut current = *sampling;
        for _ in 0..setting.passes {
            policy.ascend(
                &self.replay_gradient(score, sampling, &current),
                setting.rate,
            );
            current = policy.logits();
        }
        current
    }
}

fn softplus(logit: f64) -> f64 {
    logit.max(0.0) + (-logit.abs()).exp().ln_1p()
}

// Evaluate both log probabilities directly, even when sigmoid rounds to one.
pub fn divergence(sampling: f64, current: f64) -> f64 {
    if sampling == current {
        return 0.0;
    }
    let value = sigmoid(sampling) * (softplus(-current) - softplus(-sampling))
        + sigmoid(-sampling) * (softplus(current) - softplus(sampling));
    assert!(value >= -1e-14);
    value.max(0.0)
}

#[derive(Default)]
pub struct Measurements {
    final_reward: f64,
    reward_sum: f64,
    root_divergence: f64,
    viable_divergence: f64,
    dead_divergence: f64,
    success_divergence: f64,
    failure_divergence: f64,
    dead_preference: f64,
    signed_preference: f64,
}

pub const COLUMNS: [&str; 9] = [
    "final_reward",
    "mean_reward",
    "root_divergence",
    "viable_divergence",
    "dead_divergence",
    "success_path_sum",
    "failure_path_sum",
    "dead_preference",
    "signed_preference",
];
pub type Row = [f64; COLUMNS.len()];

impl Measurements {
    pub fn observe(&mut self, task: Task, sampling: &PrefixValues, current: &PrefixValues) {
        self.final_reward = task.reward(current);
        self.reward_sum += self.final_reward;
        // Accepted leaves are unique within each first-token branch. Accumulate
        // joint success masses and conditional failure probabilities separately
        // so a near-certain outcome does not round its complement away.
        let mut failure = [1.0; PREFIX_LIMIT];
        let mut success = [0.0; PREFIX_LIMIT];
        for mut path in task.winners() {
            let probability = path_probability(path, sampling);
            let mut remaining = 0.0;
            while path / 2 > ROOT {
                let logit = sampling[path / 2];
                let correct = if path % 2 == 1 { logit } else { -logit };
                remaining = sigmoid(-correct) + sigmoid(correct) * remaining;
                path /= 2;
                failure[path] = remaining;
                success[path] = probability;
            }
            success[ROOT] += probability;
        }
        failure[ROOT] =
            sigmoid(-sampling[ROOT]) * failure[2] + sigmoid(sampling[ROOT]) * failure[3];
        let mut reach = [0.0; PREFIX_LIMIT];
        reach[ROOT] = 1.0;
        let mut dead_count = 0;
        let mut viable_count = 0;
        let mut dead = 0.0;
        let mut viable = 0.0;
        let mut preference = 0.0;
        let mut signed = 0.0;
        for prefix in ROOT..task.limit() {
            if prefix != ROOT {
                let logit = sampling[prefix / 2];
                reach[prefix] =
                    reach[prefix / 2] * sigmoid(if prefix % 2 == 1 { logit } else { -logit });
            }
            let distance = divergence(sampling[prefix], current[prefix]);
            // Average local divergences along old paths conditional on their outcome.
            self.failure_divergence += distance * reach[prefix] * failure[prefix] / failure[ROOT];
            if task.viable(prefix) {
                self.success_divergence += distance * (success[prefix] / success[ROOT]);
                if prefix == ROOT {
                    self.root_divergence += distance;
                } else {
                    viable_count += 1;
                    viable += distance;
                }
            } else {
                dead_count += 1;
                dead += distance;
                let deviation = sigmoid(current[prefix]) - 0.5;
                preference += deviation.abs();
                signed += deviation;
            }
        }
        self.viable_divergence += viable / f64::from(viable_count);
        self.dead_divergence += dead / f64::from(dead_count);
        self.dead_preference = preference / f64::from(dead_count);
        self.signed_preference = signed / f64::from(dead_count);
    }

    pub fn finish(self, rounds: usize) -> Row {
        let count = rounds as f64;
        let row = [
            self.final_reward,
            self.reward_sum / count,
            self.root_divergence / count,
            self.viable_divergence / count,
            self.dead_divergence / count,
            self.success_divergence / count,
            self.failure_divergence / count,
            self.dead_preference,
            self.signed_preference,
        ];
        assert!(row.iter().all(|value| value.is_finite()));
        row
    }
}
