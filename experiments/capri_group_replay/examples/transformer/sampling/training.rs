use super::{Draws, Method, PASSES, RATE, STRENGTH};
use crate::{
    Advantage, Batch, PROMPTS, Parameters, RECENT_ROUNDS, ROUNDS, Score, Stream, Task, Tree,
};
use capri_group_replay::policy::{GROUP_SIZE, Group, PREFIX_LIMIT, PrefixValues, ROOT, sigmoid};

pub(super) const COLUMNS: [&str; 10] = [
    "final_reward",
    "mean_reward",
    "minimum_reward",
    "any_failure",
    "no_recent_success",
    "informative_fraction",
    "failed_fraction",
    "penalty_prefixes",
    "outside_group",
    "forward_prefixes",
];
pub(super) type Row = [f64; COLUMNS.len()];

#[derive(Default)]
struct Counts {
    mixed: usize,
    failed: usize,
    penalty: usize,
    outside: usize,
    forward: usize,
}

struct Replay {
    group: Group,
    successes: usize,
    draws: Draws,
    batch: Batch,
    sampling: PrefixValues,
    visited: PrefixValues,
    tree: Tree,
}

impl Replay {
    fn draw(
        parameters: &Parameters,
        prompt: usize,
        task: Task,
        stream: &mut Stream,
        draws: Draws,
    ) -> Self {
        let mut tree = Tree::default();
        let group: Group = std::array::from_fn(|_| {
            let mut prefix = ROOT;
            while prefix < PREFIX_LIMIT {
                let logit = tree.evaluate(parameters, prompt, prefix);
                prefix = 2 * prefix + usize::from(stream.uniform() < sigmoid(logit));
            }
            prefix
        });
        Self {
            group,
            successes: group.iter().filter(|&&leaf| task.viable(leaf)).count(),
            batch: Batch::new(task, group, Advantage::LeaveOneOut),
            sampling: tree.logits,
            visited: Method::Observed.weights(group, &draws, 0),
            draws,
            tree,
        }
    }

    fn changes(
        &mut self,
        parameters: &Parameters,
        prompt: usize,
        method: Method,
        pass: usize,
        counts: &mut Counts,
    ) -> PrefixValues {
        // Only the first pass can reuse the rollout cache at identical weights.
        if pass > 0 {
            self.tree = Tree::default();
        }
        let mut changes = [0.0; PREFIX_LIMIT];
        if self.successes == 0 {
            let weights = method.weights(self.group, &self.draws, pass);
            for prefix in ROOT..PREFIX_LIMIT {
                if weights[prefix] > 0.0 {
                    counts.penalty += 1;
                    counts.outside += usize::from(self.visited[prefix] == 0.0);
                    let logit = self.tree.evaluate(parameters, prompt, prefix);
                    changes[prefix] = STRENGTH * weights[prefix] * (0.5 - sigmoid(logit));
                }
            }
        } else if self.successes < GROUP_SIZE {
            for prefix in ROOT..PREFIX_LIMIT {
                if self.batch.chosen[prefix] != 0.0 || self.batch.mass[prefix] != 0.0 {
                    self.tree.evaluate(parameters, prompt, prefix);
                }
            }
            changes = self.batch.replay_gradient(
                Score::CenterNegative,
                &self.sampling,
                &self.tree.logits,
            );
        }
        counts.forward += self.tree.count();
        changes
    }
}

// Only the evaluator knows which paths win without sampling them.
// It runs after the update and never populates the training cache.
fn evaluate(parameters: &Parameters, prompt: usize, task: Task) -> f64 {
    let mut tree = Tree::default();
    for leaf in task.winners() {
        tree.evaluate(parameters, prompt, leaf / 2);
    }
    task.reward(&tree.logits)
}

pub(super) fn train(seed: u64, tasks: &[Task; PROMPTS], method: Method) -> Row {
    let mut parameters = Parameters::new(seed);
    let mut stream = Stream(seed);
    let mut auxiliary = Stream(seed ^ 0xe67c_8ad2_bf94_5213);
    let mut counts = Counts::default();
    let mut recent = [false; PROMPTS];
    let mut rewards = [0.0; PROMPTS];
    let mut sums = [0.0; PROMPTS];
    for round in 0..ROUNDS {
        let mut groups: [Replay; PROMPTS] = std::array::from_fn(|prompt| {
            let replay = Replay::draw(
                &parameters,
                prompt,
                tasks[prompt],
                &mut stream,
                Draws::new(&mut auxiliary),
            );
            counts.mixed += usize::from((1..GROUP_SIZE).contains(&replay.successes));
            counts.failed += usize::from(replay.successes == 0);
            recent[prompt] |= round >= ROUNDS - RECENT_ROUNDS && replay.successes > 0;
            replay
        });
        for pass in 0..PASSES {
            let mut gradient = Parameters::default();
            for (prompt, replay) in groups.iter_mut().enumerate() {
                let changes = replay.changes(&parameters, prompt, method, pass, &mut counts);
                if changes.iter().any(|&value| value != 0.0) {
                    replay
                        .tree
                        .backward(&parameters, prompt, &changes, &mut gradient);
                }
            }
            parameters.ascend(&mut gradient, RATE / PROMPTS as f64);
        }
        for prompt in 0..PROMPTS {
            rewards[prompt] = evaluate(&parameters, prompt, tasks[prompt]);
            sums[prompt] += rewards[prompt];
        }
    }
    let minimum = rewards.into_iter().fold(1.0, f64::min);
    let groups = (ROUNDS * PROMPTS) as f64;
    let failures = (counts.failed * PASSES).max(1) as f64;
    [
        rewards.iter().sum::<f64>() / PROMPTS as f64,
        sums.iter().sum::<f64>() / groups,
        minimum,
        f64::from(minimum < 0.5),
        recent.iter().filter(|&&success| !success).count() as f64 / PROMPTS as f64,
        counts.mixed as f64 / groups,
        counts.failed as f64 / groups,
        counts.penalty as f64 / failures,
        counts.outside as f64 / failures,
        counts.forward as f64,
    ]
}
