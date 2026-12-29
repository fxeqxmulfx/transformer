use super::{Answers, Branch, Draw, Method, diagnostics::Probes};
use crate::decoder::Tree;
use crate::layers::{PROMPTS, Parameters};
use crate::{ROUNDS, TASKS};
use capri_group_replay::policy::{PREFIX_LIMIT, ROOT, Stream, path_probability};

const PASSES: usize = 8;
const STEP: f64 = 0.125;
pub(super) const COLUMNS: &str = "final_reward,other_winners,all_pass,dead,missed,seen";
pub(super) type Row = [f64; 6];

pub(super) struct Network {
    pub parameters: Parameters,
    pub trees: [Tree; PROMPTS],
}

impl Network {
    pub fn new(parameters: Parameters) -> Self {
        let trees = std::array::from_fn(|prompt| Tree::new(&parameters, prompt));
        Self { parameters, trees }
    }

    pub fn draw(&self, answers: &[Answers; PROMPTS], stream: &mut Stream) -> [Draw; PROMPTS] {
        std::array::from_fn(|prompt| {
            let sampling = self.trees[prompt].logits;
            // The sampler uses only the four-bit length. Answers supplies all rewards.
            let group = stream.draw(TASKS[prompt], &sampling);
            Draw::new(&answers[prompt], sampling, group)
        })
    }

    pub fn replay(&mut self, draws: &[Draw; PROMPTS], method: Method, passes: usize) {
        if !draws.iter().any(|draw| draw.active) {
            return;
        }
        for _ in 0..passes {
            let mut gradient = Parameters::default();
            for (prompt, draw) in draws.iter().enumerate() {
                if draw.active {
                    let tree = &self.trees[prompt];
                    let changes = draw.gradient(&tree.logits, method);
                    tree.backward(&self.parameters, prompt, &changes, &mut gradient);
                }
            }
            self.parameters.ascend(&mut gradient, STEP / PROMPTS as f64);
            for (prompt, tree) in self.trees.iter_mut().enumerate() {
                *tree = Tree::new(&self.parameters, prompt);
            }
        }
    }

    fn evaluate(&self, answers: &[Answers; PROMPTS], counts: [usize; 3]) -> Row {
        let mut reward = 0.0;
        let mut other_winners = 0.0;
        let mut all_pass = true;
        for (tree, task) in self.trees.iter().zip(answers) {
            let probability = task.values(&tree.logits)[ROOT];
            let largest = (PREFIX_LIMIT..task.viable.len())
                .filter(|&leaf| task.viable[leaf])
                .map(|leaf| path_probability(leaf, &tree.logits))
                .fold(0.0, f64::max);
            reward += probability / PROMPTS as f64;
            other_winners += (probability - largest) / PROMPTS as f64;
            all_pass &= probability >= 0.5;
        }
        let [dead, missed, seen] = counts.map(|count| count as f64);
        [
            reward,
            other_winners,
            f64::from(all_pass),
            dead,
            missed,
            seen,
        ]
    }
}

pub(super) fn train(
    seed: u64,
    answers: &[Answers; PROMPTS],
    method: Method,
    mut probes: Option<&mut Probes>,
) -> Row {
    let mut network = Network::new(Parameters::new(seed));
    let mut stream = Stream(seed);
    let mut counts = [0; 3];
    for _ in 0..ROUNDS {
        let draws = network.draw(answers, &mut stream);
        let mut affected = [false; 2];
        for branch in draws.iter().flat_map(|draw| draw.branches.iter().flatten()) {
            match branch {
                Branch::Dead => counts[0] += 1,
                Branch::Missed => {
                    counts[1] += 1;
                    affected[0] = true;
                }
                Branch::Seen => {
                    counts[2] += 1;
                    affected[1] = true;
                }
            }
        }
        let initial =
            (probes.is_some() && affected.contains(&true)).then(|| network.parameters.clone());
        network.replay(&draws, method, PASSES);
        if let (Some(probes), Some(initial)) = (probes.as_deref_mut(), initial) {
            assert_eq!(method, Method::Negative);
            for (index, (branch, alternative)) in [
                (Branch::Missed, Method::ExceptMissed),
                (Branch::Seen, Method::NoWinner),
            ]
            .into_iter()
            .enumerate()
            {
                if affected[index] {
                    let mut comparison = Network::new(initial.clone());
                    comparison.replay(&draws, alternative, PASSES);
                    probes[index].observe(branch, answers, &draws, &network, &comparison);
                }
            }
        }
    }
    network.evaluate(answers, counts)
}
