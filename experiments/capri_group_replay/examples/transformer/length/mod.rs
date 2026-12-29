//! Vary the binary answer length with a compact cache and a fixed reward budget.
mod batch;
mod cache;
mod study;
#[cfg(test)]
mod tests;
pub mod timing;

use crate::layers::{PROMPTS, Weights};
use crate::{RECENT_ROUNDS, ROUNDS, TASKS};
use batch::Batch;
use cache::Cache;
use capri_group_replay::policy::{GROUP_SIZE, ROOT, Stream};
pub use study::{Study, run};

const PASSES: usize = 8;
const RATE: f64 = 0.125;
const STRENGTH: f64 = 0.3;
const COLUMNS: [&str; 8] = [
    "final_reward",
    "mean_reward",
    "minimum_reward",
    "any_failure",
    "no_recent_success",
    "informative_fraction",
    "ever_informative",
    "failed_fraction",
];
type Row = [f64; COLUMNS.len()];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Method {
    None,
    Exact,
    Fresh,
    ObservedFresh,
    InitialOdds,
    MatchingPairs,
    MixedBudget,
}

fn initial_odds(length: usize) -> f64 {
    let success = 1.0 / (1_usize << length) as f64;
    let failed = (1.0 - success).powi(GROUP_SIZE as i32);
    (1.0 - failed - success.powi(GROUP_SIZE as i32)) / failed
}

fn target(prompt: usize, length: usize) -> usize {
    let pattern = TASKS[prompt].target();
    (0..length).fold(ROOT, |prefix, position| {
        2 * prefix + ((pattern >> (3 - position % 4)) & 1)
    })
}

fn train<const LENGTH: usize>(seed: u64, method: Method, checked: usize) -> Row
where
    [f64; LENGTH]: Default,
{
    let mut parameters = Weights::<LENGTH>::new(seed);
    let mut cache = Cache::new();
    let mut stream = Stream(seed);
    let mut auxiliary = Stream(seed ^ 0xe67c_8ad2_bf94_5213);
    let targets: [usize; PROMPTS] = std::array::from_fn(|prompt| target(prompt, checked));
    let mut recent = [false; PROMPTS];
    let mut rewards = [0.0; PROMPTS];
    let mut sums = [0.0; PROMPTS];
    let mut mixed = 0;
    let mut failed = 0;
    for round in 0..ROUNDS {
        let groups: [_; PROMPTS] = std::array::from_fn(|prompt| {
            let group = Batch::draw(
                &parameters,
                &mut cache,
                prompt,
                targets[prompt],
                &mut stream,
                &mut auxiliary,
            );
            mixed += usize::from((1..GROUP_SIZE).contains(&group.successes));
            failed += usize::from(group.successes == 0);
            recent[prompt] |= round >= ROUNDS - RECENT_ROUNDS && group.successes > 0;
            group
        });
        // Before the first mixed group the readout is zero and all penalties vanish.
        if mixed > 0 {
            let informative = groups
                .iter()
                .filter(|group| (1..GROUP_SIZE).contains(&group.successes))
                .count();
            let failures = groups.iter().filter(|group| group.successes == 0).count();
            let budget = (informative as f64 / failures.max(1) as f64).min(1.0);
            for pass in 0..PASSES {
                let mut gradient = Weights::default();
                for group in &groups {
                    group.accumulate(&parameters, &mut gradient, &mut cache, method, pass, budget);
                }
                parameters.ascend(&mut gradient, RATE / PROMPTS as f64);
            }
        }
        for prompt in 0..PROMPTS {
            rewards[prompt] = cache.reward(&parameters, prompt, targets[prompt]);
            sums[prompt] += rewards[prompt];
        }
    }
    let groups = (ROUNDS * PROMPTS) as f64;
    let minimum = rewards.into_iter().fold(1.0, f64::min);
    [
        rewards.iter().sum::<f64>() / PROMPTS as f64,
        sums.iter().sum::<f64>() / groups,
        minimum,
        f64::from(minimum < 0.5),
        recent.iter().filter(|&&success| !success).count() as f64 / PROMPTS as f64,
        mixed as f64 / groups,
        f64::from(mixed > 0),
        failed as f64 / groups,
    ]
}
