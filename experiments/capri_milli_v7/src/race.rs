//! One independent directory per seed and architecture. A restart begins at the
//! last complete checkpoint, including both AdamW moments and the curriculum.
pub mod report;
use crate::{
    device::{Command, Device},
    lookup::{self, SAMPLES, WINDOWS},
    model::{self, INPUT, LOGITS, Variant},
};
use capri_milli_mixed::schedule::{scalars, wsd};
use cudarc::driver::CudaGraph;
use std::{fs, io::Write, path::Path, time::Instant};

const UPDATES: usize = 30_000;
const TEST_QUESTIONS: usize = 40960;
const REPORT: usize = 250;
const PERIOD: usize = 2500;
const BUDGETS: [usize; 5] = [1, 2, 3, 5, 10];
const SCORE_HEADER: &str =
    "model,seed,stage,update,passes,correct,questions,hop1,hop2,hop3,hop4,hop5,hop6,hop7,hop8,hop9,hop10\n";

fn replace(path: &Path, bytes: &[u8]) {
    let temporary = path.with_extension("partial");
    fs::write(&temporary, bytes).unwrap();
    fs::rename(temporary, path).unwrap();
}

fn checkpoint(device: &Device, path: &Path, count: usize, update: usize, bound: usize) {
    let values = device.download(0, count);
    assert!(values.iter().all(|value| value.is_finite()), "nonfinite state at {update}");
    let mut bytes = Vec::with_capacity(8 + 4 * count);
    bytes.extend_from_slice(&(update as u32).to_le_bytes());
    bytes.extend_from_slice(&(bound as u32).to_le_bytes());
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    replace(path, &bytes);
}

fn load(device: &mut Device, path: &Path, count: usize) -> (usize, usize) {
    let bytes = fs::read(path).unwrap();
    assert_eq!(bytes.len(), 8 + count * 4);
    let values: Vec<f32> = bytes[8..].as_chunks::<4>().0.iter().copied().map(f32::from_le_bytes).collect();
    device.upload(0, &values);
    let header = |start| u32::from_le_bytes(bytes[start..start + 4].try_into().unwrap()) as usize;
    (header(0), header(4))
}

fn products(commands: &[Command]) -> u64 {
    let matrices: u64 = commands
        .iter()
        .map(|command| match command {
            Command::Product { dimensions, .. } => dimensions.iter().map(|value| *value as u64).product(),
            _ => 0,
        })
        .sum();
    matrices + 3 * (SAMPLES * 5 * model::WIDTH) as u64
}

#[derive(Debug, Clone, Copy)]
struct Budget {
    matched: usize,
    matched_cost: u64,
    baseline_cost: u64,
    extended: usize,
    full_cost: u64,
}

fn budget(seed: u64) -> Budget {
    let costs: Vec<_> = (1..=5).map(|passes| products(&model::plan(Variant::from_index(1), passes, true))).collect();
    let target = costs[0] * UPDATES as u64;
    let mut total = 0;
    let mut matched = 0;
    let mut matched_cost = 0;
    for update in 1..=UPDATES {
        total += costs[lookup::passes(seed, update) - 1];
        if total <= target {
            matched = update;
            matched_cost = total;
        }
    }
    Budget { matched, matched_cost, baseline_cost: target, extended: (total / costs[0]) as usize, full_cost: total }
}

fn score(device: &mut Device, graph: &CudaGraph, seed: u64, bound: usize, questions: usize) -> [usize; 11] {
    let mut correct = [0; 11];
    for first in (0..questions).step_by(WINDOWS) {
        let batch = lookup::batch(seed, first, bound, false);
        device.upload(INPUT, &batch);
        graph.launch().unwrap();
        let logits = device.download(LOGITS, WINDOWS * 5);
        for (window, choices) in logits.as_chunks::<5>().0.iter().enumerate() {
            assert!(choices.iter().all(|score| score.is_finite()), "nonfinite evaluation");
            let answer = (1..5).fold(0, |best, index| if choices[index] > choices[best] { index } else { best });
            let hops = if bound > 10 { 1 + (first + window) % 10 } else { bound };
            correct[hops] += usize::from(answer == batch[lookup::ROWS + SAMPLES + window] as usize);
        }
    }
    correct
}

fn capture(device: &Device, variant: Variant, passes: usize, training: bool) -> CudaGraph {
    let commands = model::plan(variant, passes, training);
    device.capture(&commands)
}

fn train(device: &mut Device, variant: Variant, seed: u64, directory: &Path, matched: usize, updates: usize) {
    let initial = variant.initial(seed);
    let parameters = initial.len();
    let loops = if variant == Variant::Baseline { 1 } else { 5 };
    let latest = directory.join("resume.bin");
    let mut fresh = initial;
    fresh.resize(parameters * 3, 0.);
    device.upload(0, &fresh);
    let mut warmup = lookup::batch(seed, 0, 0, true);
    warmup.extend_from_slice(&[1., 0., 1.]);
    device.upload(INPUT, &warmup);
    device.execute(&model::plan(variant, loops, true));
    device.wait();
    let graphs: Vec<_> = (1..=loops).map(|passes| capture(device, variant, passes, true)).collect();
    let validation = capture(device, variant, loops, false);
    let (completed, mut bound) = if latest.is_file() {
        load(device, &latest, parameters * 3)
    } else {
        device.upload(0, &fresh);
        (0, 0)
    };
    let start = Instant::now();
    println!(
        "start {} seed {seed} parameters {parameters} completed {completed} matched {matched} updates {updates}",
        variant.name()
    );
    for update in completed + 1..=updates {
        let passes = if loops == 1 { 1 } else { lookup::passes(seed, update) };
        let mut batch = lookup::batch(seed, (update - 1) * WINDOWS, bound, true);
        batch.extend_from_slice(&scalars(update, wsd(update, updates), 0.001, 0.1));
        device.upload(INPUT, &batch);
        graphs[passes - 1].launch().unwrap();
        if update % REPORT == 0 {
            let count = score(device, &validation, lookup::VALIDATION, bound, 512)[bound];
            println!(
                "step {} {seed} {update} bound {bound} correct {count}/512 seconds {:.2}",
                variant.name(),
                start.elapsed().as_secs_f64()
            );
            if count * 10 >= 9 * 512 && bound < 10 {
                bound += 1;
            }
        }
        if update == matched && loops > 1 {
            checkpoint(device, &directory.join("matched.bin"), parameters, update, bound);
        }
        if update % PERIOD == 0 {
            checkpoint(device, &latest, parameters * 3, update, bound);
        }
    }
    checkpoint(device, &directory.join("final.bin"), parameters, updates, bound);
}

fn evaluate(device: &mut Device, variant: Variant, seed: u64, directory: &Path, matched: usize, updates: usize) {
    let parameters = variant.initial(seed).len();
    let mut results = String::from(SCORE_HEADER);
    for stage in ["matched", "final"] {
        if stage == "matched" && variant == Variant::Baseline {
            continue;
        }
        let (update, _) = load(device, &directory.join(format!("{stage}.bin")), parameters);
        assert_eq!(update, if stage == "matched" { matched } else { updates });
        for passes in BUDGETS {
            if variant == Variant::Baseline && passes != 1 {
                continue;
            }
            let graph = capture(device, variant, passes, false);
            let counts = score(device, &graph, lookup::TEST, 11, TEST_QUESTIONS);
            let name = if updates > UPDATES { "v6-long" } else { variant.name() };
            let line = score_line(name, seed, stage, update, passes, counts[1..].try_into().unwrap());
            print!("test {line}");
            results.push_str(&line);
        }
    }
    replace(&directory.join("scores.csv"), results.as_bytes());
}

fn score_line(name: &str, seed: u64, stage: &str, update: usize, passes: usize, row: report::Counts) -> String {
    assert!(row.iter().all(|&count| count <= TEST_QUESTIONS / 10));
    let correct = row.iter().sum::<usize>();
    let cells = row.iter().map(usize::to_string).collect::<Vec<_>>().join(",");
    format!("{name},{seed},{stage},{update},{passes},{correct},{TEST_QUESTIONS},{cells}\n")
}

/// Fill the missing pass counts on frozen final weights. Replay five passes
/// as a control before accepting any extra measurements for this checkpoint.
pub fn sweep(root: &Path, seeds: [u64; 6], variants: [Variant; 2]) {
    let mut device = Device::new(false);
    let limits = seeds.map(|seed| budget(seed).matched);
    report::header(seeds);
    for variant in variants {
        let name = variant.name();
        let parameters = variant.initial(0).len();
        let mut rows = [[[0; 10]; 10]; 6];
        for (index, seed) in seeds.into_iter().enumerate() {
            let directory = root.join(format!("{name}-seed-{seed}"));
            let original = report::load(root, name, seed, limits[index]).expect("finish all paired runs first");
            let (update, _) = load(&mut device, &directory.join("final.bin"), parameters);
            assert_eq!(update, UPDATES);
            if index == 0 {
                device.upload(INPUT, &lookup::batch(lookup::TEST, 0, 11, false));
                device.execute(&model::plan(variant, 5, false));
                device.wait();
            }
            let mut results = String::from(SCORE_HEADER);
            for passes in 1..=10 {
                let previous =
                    BUDGETS.iter().position(|&count| count == passes).map(|place| original[BUDGETS.len() + place]);
                let row = match previous {
                    Some(row) if passes != 5 => row,
                    _ => {
                        let graph = capture(&device, variant, passes, false);
                        let counts = score(&mut device, &graph, lookup::TEST, 11, TEST_QUESTIONS);
                        let measured: report::Counts = counts[1..].try_into().unwrap();
                        if let Some(reference) = previous {
                            assert_eq!(measured, reference, "{name} seed {seed} failed five-pass replay");
                        }
                        measured
                    }
                };
                rows[index][passes - 1] = row;
                results.push_str(&score_line(name, seed, "final", update, passes, row));
            }
            replace(&directory.join("passes.csv"), results.as_bytes());
            eprintln!("Verified five passes and scored the full range for {name} seed {seed}");
        }
        for passes in 1..=10 {
            report::summarize(name, "final", passes, rows.iter().map(|run| Some(run[passes - 1])));
        }
    }
}

pub fn run(root: &Path, seeds: impl IntoIterator<Item = u64>, variants: &[Variant], extended: bool) {
    fs::create_dir_all(root).unwrap();
    let mut device = Device::new(false);
    for seed in seeds {
        let Budget { matched, matched_cost, baseline_cost, extended: long, full_cost } = budget(seed);
        let updates = if extended { long } else { UPDATES };
        println!(
            "budget seed {seed} update {matched} products {matched_cost} target {baseline_cost} long {long} full {full_cost}"
        );
        for &variant in variants {
            let name = if extended { "v6-long" } else { variant.name() };
            let directory = root.join(format!("{name}-seed-{seed}"));
            fs::create_dir_all(&directory).unwrap();
            if directory.join("scores.csv").exists() {
                continue;
            }
            if !directory.join("final.bin").exists() {
                train(&mut device, variant, seed, &directory, matched, updates);
            }
            evaluate(&mut device, variant, seed, &directory, matched, updates);
            println!("complete {name} seed {seed}");
            std::io::stdout().flush().unwrap();
        }
    }
}

#[test]
fn matched_budget_uses_the_last_affordable_whole_update() {
    for passes in 1..=5 {
        assert_eq!(
            products(&model::plan(Variant::UnnormalizedController, passes, true)),
            products(&model::plan(Variant::from_index(2), passes, true))
        );
    }
    let baseline = products(&model::plan(Variant::Baseline, 1, true));
    assert_eq!(baseline, 3 * (lookup::ROWS * (4 * (6 * 128 * 128 + 2 * 144 * 128)) + SAMPLES * 5 * 128) as u64);
    for seed in 100..=111 {
        let Budget { matched, matched_cost: total, baseline_cost: target, extended, full_cost } = budget(seed);
        let next = products(&model::plan(Variant::from_index(6), lookup::passes(seed, matched + 1), true));
        assert_eq!(target, UPDATES as u64 * baseline);
        assert!(total <= target && total + next > target);
        assert!(extended as u64 * baseline <= full_cost && (extended + 1) as u64 * baseline > full_cost);
        assert!(extended > UPDATES);
    }
}
