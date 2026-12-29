//! The original architecture comparisons, kept separate from single-model training.
mod report;
use crate::{
    device::{Command, Device},
    engine::{self, TEST_QUESTIONS, Training, UPDATES, capture, load, replace, score},
    lookup::{self, SAMPLES},
    model::{self, INPUT, Variant},
};
use std::{fs, io::Write, path::Path};

const BUDGETS: [usize; 5] = [1, 2, 3, 5, 10];
const SCORE_HEADER: &str =
    "model,seed,stage,update,passes,correct,questions,hop1,hop2,hop3,hop4,hop5,hop6,hop7,hop8,hop9,hop10\n";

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
fn sweep(root: &Path, seeds: [u64; 6], variants: [Variant; 2]) {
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

fn run(root: &Path, seeds: impl IntoIterator<Item = u64>, variants: &[Variant], extended: bool) {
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
                engine::train(
                    &mut device,
                    Training {
                        variant,
                        name: variant.name(),
                        seed,
                        directory: &directory,
                        matched: (variant != Variant::Baseline).then_some(matched),
                        updates,
                        stop_at: updates,
                    },
                )
                .unwrap();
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

pub fn study(root: &Path, arguments: Vec<std::ffi::OsString>) {
    if arguments == ["--explore"] {
        report::explore(root);
        return;
    }
    let mut replicate = false;
    let mut report = false;
    let mut extended = false;
    let mut unnormalized_controller = false;
    let mut controller_replication = false;
    let mut pass_sweep = false;
    for flag in arguments {
        match flag.to_str() {
            Some("--replicate") => replicate = true,
            Some("--report") => report = true,
            Some("--long-baseline") => extended = true,
            Some("--unnormalized-controller") => unnormalized_controller = true,
            Some("--controller-replication") => controller_replication = true,
            Some("--pass-sweep") => pass_sweep = true,
            _ => panic!("unknown option {flag:?} or incompatible use of --explore"),
        }
    }
    if unnormalized_controller || controller_replication || pass_sweep {
        assert!(!extended && !replicate, "controller studies use separate six-seed groups");
        assert!(!unnormalized_controller || !(controller_replication || pass_sweep));
        let seeds =
            if controller_replication { [106, 107, 108, 109, 110, 111] } else { [100, 101, 102, 103, 104, 105] };
        let pair = [Variant::from_index(2), Variant::UnnormalizedController];
        if pass_sweep {
            assert!(!report, "--pass-sweep prints its own report");
            sweep(root, seeds, pair);
        } else if report {
            report::compare(root, seeds, &pair.map(Variant::name));
        } else {
            run(root, seeds, if controller_replication { &pair } else { &pair[1..] }, false);
        }
        return;
    }
    let seeds = if replicate { [103, 104, 105] } else { [100, 101, 102] };
    if report {
        report::compare(root, seeds, &report::original_models());
    } else {
        let variants = (0..=if extended { 0 } else { 6 }).map(Variant::from_index).collect::<Vec<_>>();
        run(root, seeds, &variants, extended);
    }
}
