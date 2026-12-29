//! Paired replay experiments with one decoder shared by all prompts.
mod branches;
mod decoder;
mod exploration;
mod layers;
mod length;
mod report;
mod sampling;
mod supervised;
#[cfg(test)]
mod tests;

use capri_group_replay::policy::{GROUP_SIZE, Stream, Task};
use capri_group_replay::replay::{Advantage, Batch, Measurements, Score, Setting};
use decoder::Tree;
use exploration::{BASELINE, Diversity, Study, Treatment};
use layers::{PROMPTS, Parameters};
use report::{Report, Results};
use std::io::Result;
use std::path::PathBuf;

const TASKS: [Task; PROMPTS] = [
    Task::Answer([true, false, true, false]),
    Task::Answer([false, true, false, true]),
    Task::Answer([true, true, false, false]),
    Task::Answer([false, false, true, true]),
];
const SUFFIXES: [Task; PROMPTS] = [
    Task::Suffix([false, true, false]),
    Task::Suffix([true, false, true]),
    Task::Suffix([true, false, false]),
    Task::Suffix([false, true, true]),
];
const ROUNDS: usize = 64;
const RECENT_ROUNDS: usize = 16;
const SCORES: [Score; 4] = [
    Score::Reinforce,
    Score::Capri,
    Score::CenterNegative,
    Score::CenterPositive,
];

fn train<const COUNT: usize>(
    parameters: Parameters,
    tasks: &[Task; PROMPTS],
    seed: u64,
    setting: Setting,
    score: Score,
) -> Results {
    train_with::<COUNT>(parameters, tasks, seed, setting, score, BASELINE).0
}

fn train_with<const COUNT: usize>(
    mut parameters: Parameters,
    tasks: &[Task; PROMPTS],
    seed: u64,
    setting: Setting,
    score: Score,
    treatment: Treatment,
) -> (Results, Diversity) {
    let mut diversity = Diversity::default();
    let mut stream = Stream(seed);
    let mut measurements: [Measurements; COUNT] = std::array::from_fn(|_| Measurements::default());
    let mut trees: [Tree; COUNT] = std::array::from_fn(|prompt| Tree::new(&parameters, prompt));
    let mut informative = 0;
    let mut recent_success = [false; COUNT];
    let mut first_move = None;
    for round in 0..ROUNDS {
        let sampling: [_; COUNT] = std::array::from_fn(|prompt| trees[prompt].logits);
        let mut active = [false; COUNT];
        let mut penalties = [None; COUNT];
        let batches: [_; COUNT] = std::array::from_fn(|prompt| {
            let task = tasks[prompt];
            let group = stream.draw(task, &sampling[prompt]);
            let successes = group.iter().filter(|&&path| task.viable(path)).count();
            active[prompt] = (1..GROUP_SIZE).contains(&successes);
            penalties[prompt] = treatment.for_group(round, successes, group);
            diversity.observe(round, group, &sampling[prompt], penalties[prompt].is_some());
            if round >= ROUNDS - RECENT_ROUNDS && successes > 0 {
                recent_success[prompt] = true;
            }
            Batch::new(task, group, setting.advantage)
        });
        informative += active.iter().filter(|&&present| present).count();
        if active.contains(&true) || penalties.iter().any(Option::is_some) {
            for _ in 0..setting.passes {
                let mut gradient = Parameters::default();
                for prompt in 0..COUNT {
                    if active[prompt] || penalties[prompt].is_some() {
                        let mut changes = batches[prompt].replay_gradient(
                            score,
                            &sampling[prompt],
                            &trees[prompt].logits,
                        );
                        if let Some(penalty) = penalties[prompt] {
                            penalty.adjust(&trees[prompt].logits, &mut changes);
                        }
                        trees[prompt].backward(&parameters, prompt, &changes, &mut gradient);
                    }
                }
                parameters.ascend(&mut gradient, setting.rate / COUNT as f64);
                for (prompt, tree) in trees.iter_mut().enumerate() {
                    *tree = Tree::new(&parameters, prompt);
                }
            }
        }
        if active.contains(&true) {
            first_move.get_or_insert_with(|| {
                let mut initial = Measurements::default();
                for prompt in 0..COUNT {
                    initial.observe(tasks[prompt], &sampling[prompt], &trees[prompt].logits);
                }
                initial.finish(COUNT)
            });
        }
        for prompt in 0..COUNT {
            measurements[prompt].observe(tasks[prompt], &sampling[prompt], &trees[prompt].logits);
        }
    }
    let results = Results::new(
        measurements.map(|record| record.finish(ROUNDS)),
        informative,
        recent_success,
        first_move,
    );
    (results, diversity)
}

fn map_seeds<Item: Send>(
    seeds: std::ops::Range<u64>,
    run: impl Fn(u64) -> Item + Sync,
) -> Vec<Item> {
    // Give each worker whole seeds and merge in seed order for deterministic reductions.
    let workers = 6;
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        let chunk = (seeds.end - seeds.start).div_ceil(workers);
        for start in (seeds.start..seeds.end).step_by(chunk as usize) {
            let end = (start + chunk).min(seeds.end);
            let run = &run;
            handles.push(scope.spawn(move || (start..end).map(run).collect::<Vec<_>>()));
        }
        handles
            .into_iter()
            .flat_map(|handle| handle.join().unwrap())
            .collect::<Vec<_>>()
    })
}

fn compare<const COUNT: usize>(
    seeds: std::ops::Range<u64>,
    tasks: &[Task; PROMPTS],
    setting: Setting,
    output: &mut Report,
) -> Result<()> {
    let pairs = map_seeds(seeds, |seed| {
        let rows =
            SCORES.map(|score| train::<COUNT>(Parameters::new(seed), tasks, seed, setting, score));
        if setting.passes == 1 {
            assert!(rows.windows(2).all(|pair| pair[0] == pair[1]));
        }
        (seed, rows)
    });
    output.record(COUNT, setting, &pairs)
}

fn main() -> Result<()> {
    let mut arguments = std::env::args().skip(1);
    let first = arguments.next().expect("supply a run directory");
    if first == "--time-penalty" {
        return length::timing::worker(arguments);
    }
    let directory = PathBuf::from(first);
    let start: u64 = arguments
        .next()
        .expect("supply the first seed")
        .parse()
        .unwrap();
    let count: u64 = arguments
        .next()
        .expect("supply the seed count")
        .parse()
        .unwrap();
    let mode = arguments.next();
    assert!(count >= 2 && arguments.next().is_none());
    let seeds = start..start.checked_add(count).expect("seed range overflow");
    let tasks = match mode.as_deref() {
        None | Some("--confirmation") => &TASKS,
        Some("--suffixes") => &SUFFIXES,
        Some("--viable-branches") => return branches::run(directory, seeds),
        Some("--gradient-conflict") => return branches::conflict::run(directory, seeds),
        Some("--gradient-continuation") => {
            return branches::conflict::run_continuation(directory, seeds);
        }
        Some("--warm-start") => return supervised::compare(directory, seeds),
        Some("--replay-timing") => return length::timing::run(directory, seeds),
        Some("--lengths") => return length::run(directory, seeds, length::Study::Sweep),
        Some("--reward-prefix") => return length::run(directory, seeds, length::Study::Prefix),
        Some("--lengths-exact") => return length::run(directory, seeds, length::Study::Exact),
        Some("--lengths-adaptive") => {
            return length::run(directory, seeds, length::Study::Adaptive);
        }
        Some("--sampled-prefixes") => {
            return sampling::run(directory, seeds, sampling::Study::Uniform);
        }
        Some("--observed-prefixes") => {
            return sampling::run(directory, seeds, sampling::Study::Observed);
        }
        Some("--exploration") => return exploration::run(directory, seeds, Study::Selection),
        Some("--exploration-confirmation") => {
            return exploration::run(directory, seeds, Study::Confirmation);
        }
        Some("--exploration-repetitions") => {
            return exploration::run(directory, seeds, Study::Repetitions);
        }
        _ => panic!("unknown experiment mode {mode:?}"),
    };
    let mut output = Report::open(directory)?;
    for (advantage, passes, rate) in [
        (Advantage::LeaveOneOut, 1, 1.0),
        (Advantage::LeaveOneOut, 2, 1.0),
        (Advantage::LeaveOneOut, 4, 1.0),
        (Advantage::LeaveOneOut, 8, 1.0),
        (Advantage::LeaveOneOut, 8, 0.5),
        (Advantage::LeaveOneOut, 8, 0.25),
        (Advantage::LeaveOneOut, 8, 0.125),
        (Advantage::LeaveOneOut, 8, 0.0625),
        (Advantage::Standardized, 8, 1.0),
        (Advantage::Standardized, 8, 0.125),
    ] {
        if mode.is_some() && (passes != 8 || ![1.0, 0.125].contains(&rate)) {
            continue;
        }
        let setting = Setting {
            advantage,
            passes,
            rate,
        };
        compare::<1>(seeds.clone(), tasks, setting, &mut output)?;
        compare::<PROMPTS>(seeds.clone(), tasks, setting, &mut output)?;
        eprintln!("Completed {advantage:?}, {passes} passes at {rate}");
    }
    Ok(())
}
