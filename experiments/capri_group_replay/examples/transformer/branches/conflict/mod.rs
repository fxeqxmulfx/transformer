//! Branch gradients in the decoder's parameter space before the last replay step.
mod continuation;
mod distribution;
mod geometry;
mod report;
mod statistics;
#[cfg(test)]
mod tests;

use super::{Answers, Draw, Method, TaskFamily, training::Network};
use crate::layers::{PROMPTS, Parameters};
use crate::map_seeds;
use capri_group_replay::policy::{ROOT, Stream};
pub use continuation::run as run_continuation;
use geometry::Pairs;
use std::io::Result;
use std::ops::Range;
use std::path::PathBuf;

const METHODS: [Method; 3] = [Method::Negative, Method::Reinforce, Method::Capri];
const CHECKPOINTS: [usize; 4] = [16, 64, 128, 256];

#[derive(Default)]
struct Window {
    reward: f64,
    pairs: Pairs,
}

type Trajectory = [Window; CHECKPOINTS.len()];
type Seed = [Trajectory; METHODS.len()];

fn reward(network: &Network, tasks: &[Answers; PROMPTS]) -> f64 {
    network
        .trees
        .iter()
        .zip(tasks)
        .map(|(tree, task)| task.values(&tree.logits)[ROOT])
        .sum::<f64>()
        / PROMPTS as f64
}

fn train(seed: u64, tasks: &[Answers; PROMPTS], method: Method) -> Trajectory {
    let mut network = Network::new(Parameters::new(seed));
    let mut stream = Stream(seed);
    let mut completed = 0;
    std::array::from_fn(|index| {
        let mut window = Window::default();
        for _ in completed..CHECKPOINTS[index] {
            let draws = network.draw(tasks, &mut stream);
            if draws.iter().any(|draw| draw.active) {
                network.replay(&draws, method, 7);
                // Probe all scores without mutating the rollout, weights or stream.
                window.pairs.measure(&network, &draws);
                network.replay(&draws, method, 1);
            }
        }
        completed = CHECKPOINTS[index];
        window.reward = reward(&network, tasks);
        assert!(window.reward.is_finite());
        window
    })
}

pub fn run(directory: PathBuf, seeds: Range<u64>) -> Result<()> {
    let mut output = report::Output::open(directory)?;
    for family in [
        TaskFamily::Suffix,
        TaskFamily::Fork,
        TaskFamily::Uneven,
        TaskFamily::Copy,
    ] {
        let tasks = std::array::from_fn(|prompt| Answers::new(family, prompt));
        let records = map_seeds(seeds.clone(), |seed| {
            METHODS.map(|method| train(seed, &tasks, method))
        });
        output.record(family, seeds.start, &records)?;
        eprintln!("Completed {family:?}");
    }
    Ok(())
}
