//! Validate the modular-division sweep, select on historical seeds, and report paired outcomes.
use std::collections::BTreeMap;
use std::path::Path;

const HISTORICAL: [u32; 9] = [11, 17, 23, 31, 47, 71, 101, 137, 181];
const COMMON: &str = "wsd:20:500,200,0.035,0.03,0.03,0.9,0.98,1e-8";
const PREFIX: &str = "capri-micro-v1-silu-w32-d4-h64-narrow-";

struct Run {
    full: Option<usize>,
    last: usize,
    seconds: f64,
    curve: Vec<usize>,
}
type Seeds = BTreeMap<u32, Run>;

fn read(file: &Path) -> BTreeMap<String, Seeds> {
    let data =
        std::fs::read_to_string(file).unwrap_or_else(|err| panic!("{}: {err}", file.display()));
    let mut lines = data.lines();
    assert_eq!(
        lines.next(),
        Some(
            "schedule,epochs,lr,wd,embedding_wd,beta1,beta2,epsilon,seed,first99,first100,best_epoch,best_correct,last_epoch,seconds,curve,train_at_first100,first_full"
        )
    );
    let mut trials = BTreeMap::<String, Seeds>::new();
    for line in lines {
        let f: Vec<_> = line.split(',').collect();
        assert_eq!(f.len(), 18);
        let number = |i: usize| f[i].parse::<usize>().unwrap();
        let optional = |i: usize| (!f[i].is_empty()).then(|| number(i));
        let curve: Vec<usize> = f[15]
            .split_whitespace()
            .map(|v| v.parse().unwrap())
            .collect();
        let last = number(13);
        let full = optional(17);
        let first = curve.iter().position(|v| *v == 4656);
        assert_eq!(curve.len(), last + 1);
        assert_eq!(curve.iter().max(), Some(&number(12)));
        assert!(curve.iter().all(|&v| v <= 4656));
        assert_eq!(first, optional(10));
        if let Some(epoch) = full {
            assert_eq!(epoch, last);
            assert_eq!(curve[epoch], 4656);
            if first == full {
                assert_eq!(optional(16), Some(4656));
            }
        } else {
            assert_eq!(last, number(1));
        }
        assert!(last <= number(1));
        let seconds: f64 = f[14].parse().unwrap();
        assert!(seconds.is_finite() && seconds > 0.0);
        let seed = u32::try_from(number(8)).unwrap();
        let runs = trials.entry(f[..8].join(",")).or_default();
        assert!(
            runs.insert(
                seed,
                Run {
                    full,
                    last,
                    seconds,
                    curve,
                }
            )
            .is_none(),
            "duplicate seed {seed}"
        );
    }
    trials
}

fn select(file: &Path) {
    let trials = read(file);
    assert_eq!(trials.len(), 4);
    let (_, _, trial) = trials
        .iter()
        .map(|(trial, rows)| {
            assert!(rows.keys().copied().eq(HISTORICAL));
            let failed = rows.values().filter(|r| r.full.is_none()).count();
            let epochs: usize = rows.values().map(|r| r.last).sum();
            (failed, epochs, trial)
        })
        .min()
        .unwrap();
    println!("{trial}");
}

fn exact_p(left: usize, right: usize) -> f64 {
    let n = left + right;
    let mut mass = 0.5_f64.powi(n as i32);
    let mut tail = mass;
    for k in 1..=left.min(right) {
        mass *= (n + 1 - k) as f64 / k as f64;
        tail += mass;
    }
    (2.0 * tail).min(1.0)
}

fn summary(dir: &Path, cohort: &str) {
    let coverage = cohort.starts_with("coverage-");
    let ports = matches!(cohort, "ports-mixed" | "ports-all-weights" | "ports-long");
    let rotation = cohort.starts_with("rotation-");
    let cohort = cohort
        .trim_start_matches("coverage-")
        .trim_start_matches("rotation-");
    let mut common_seeds = HISTORICAL.to_vec();
    if ports {
        common_seeds = (65000..if cohort == "ports-long" { 65009 } else { 65032 }).collect();
    } else if coverage && cohort == "long" {
        common_seeds = (64000..64032).collect();
    } else if coverage {
        common_seeds.extend(64000..64032);
    } else {
        common_seeds.extend(61000..61032);
        common_seeds.extend(62000..62032);
    }
    let seeds: Vec<_> = match cohort {
        "historical" => HISTORICAL.to_vec(),
        "ports-mixed" | "ports-all-weights" | "ports-long" => common_seeds.clone(),
        "fresh" | "long" if coverage => (64000..64032).collect(),
        "previous" => (61000..61032).collect(),
        "fresh" => (62000..62032).collect(),
        "confirm" => (63000..63032).collect(),
        _ => panic!("unknown cohort {cohort}"),
    };
    let recipes: &[&str] = if cohort == "ports-mixed" {
        &["capri-nvfp4", "capri-mxfp4", "capri-int4"]
    } else if matches!(cohort, "ports-all-weights" | "ports-long") {
        &[
            "capri-nvfp4-all-weights",
            "capri-mxfp4-all-weights",
            "capri-int4-all-weights",
        ]
    } else if coverage && cohort == "long" {
        &["capri-nvfp4", "capri-nvfp4-all-weights"]
    } else if coverage {
        &[
            "capri-nvfp4",
            "capri-nvfp4-all-projections",
            "capri-nvfp4-all-weights",
        ]
    } else if rotation {
        &["capri-nvfp4", "capri-nvfp4-identity"]
    } else if cohort == "confirm" {
        &[
            "quartet-mixed",
            "mosaic",
            "capri-nvfp4",
            "capri-nvfp4-identity",
        ]
    } else {
        &[
            "quartet-mixed",
            "mosaic",
            "capri-nvfp4",
            "four-over-six-nvidia",
            "nvidia",
        ]
    };
    let mut arms = BTreeMap::new();
    for &name in recipes {
        let trials = read(&dir.join(format!("{PREFIX}{name}-full.csv")));
        assert_eq!(trials.len(), 1);
        let (trial, rows) = trials.into_iter().next().unwrap();
        if cohort != "confirm" {
            let expected = if (coverage && cohort == "long") || cohort == "ports-long" {
                "wsd:20:500,400,0.035,0.03,0.03,0.9,0.98,1e-8"
            } else {
                COMMON
            };
            assert_eq!(trial, expected);
            assert!(rows.keys().copied().eq(common_seeds.iter().copied()));
        } else {
            assert!(rows.keys().copied().eq(seeds.iter().copied()));
        }
        let by = |epoch| {
            seeds
                .iter()
                .filter(|s| rows[s].full.is_some_and(|v| v <= epoch))
                .count()
        };
        let n = seeds.len() as f64;
        let epochs = seeds.iter().map(|s| rows[s].last).sum::<usize>() as f64 / n;
        let seconds = seeds.iter().map(|s| rows[s].seconds).sum::<f64>() / n;
        println!(
            "{name}: by 100/150/200 {}/{}/{}, mean epochs {epochs:.2}, mean seconds {seconds:.4}, {trial}",
            by(100),
            by(150),
            by(200)
        );
        if (coverage && cohort == "long") || cohort == "ports-long" {
            println!("{name}: by 300/400 {}/{}", by(300), by(400));
        }
        arms.insert(name, rows);
    }
    let control = if ports { recipes[0] } else { "capri-nvfp4" };
    let capri = &arms[control];
    for (name, other) in &arms {
        if *name == control {
            continue;
        }
        let only = |a: &Seeds, b: &Seeds| {
            seeds
                .iter()
                .filter(|s| a[s].full.is_some() && b[s].full.is_none())
                .count()
        };
        let (left, right) = (only(capri, other), only(other, capri));
        println!(
            "{control} only / {name} only {left}/{right}, exact McNemar p {:.6}",
            exact_p(left, right)
        );
    }
}

fn cross(confirmation: &Path, crossed: &Path) {
    for lr in ["0.025", "0.035"] {
        let mut statuses = Vec::new();
        for (mode, selected_lr) in [("capri-nvfp4", "0.025"), ("capri-nvfp4-identity", "0.035")] {
            let dir = if lr == selected_lr {
                confirmation
            } else {
                crossed
            };
            let trials = read(&dir.join(format!("{PREFIX}{mode}-full.csv")));
            assert_eq!(trials.len(), 1);
            let (trial, runs) = trials.into_iter().next().unwrap();
            assert_eq!(
                trial,
                format!("wsd:20:500,200,{lr},0.03,0.03,0.9,0.98,1e-8")
            );
            assert!(runs.keys().copied().eq(63000..63032));
            let epochs = runs.values().map(|r| r.last).sum::<usize>() as f64 / 32.0;
            let solved: Vec<_> = runs.values().map(|r| r.full.is_some()).collect();
            println!(
                "LR {lr}, {mode}: {}/32, mean capped epochs {epochs:.2}",
                solved.iter().filter(|s| **s).count()
            );
            statuses.push(solved);
        }
        let pairs = || statuses[0].iter().copied().zip(statuses[1].iter().copied());
        let rht = pairs().filter(|&(r, i)| r && !i).count();
        let identity = pairs().filter(|&(r, i)| !r && i).count();
        println!(
            "RHT only / identity only {rht}/{identity}, exact McNemar p {:.6}",
            exact_p(rht, identity)
        );
    }
}

/// Compare the common pre-decay trajectory across independently restarted budgets.
fn check_prefix(
    long: &Seeds,
    short_file: &Path,
    trial: &str,
    end: usize,
    seeds: std::ops::Range<u32>,
) {
    let mut trials = read(short_file);
    assert_eq!(trials.len(), 1);
    let short = trials.remove(trial).expect("wrong comparison schedule");
    assert!(short.keys().copied().eq(seeds));
    for (seed, run) in short {
        assert!(
            long[&seed]
                .curve
                .iter()
                .take(end + 1)
                .eq(run.curve.iter().take(end + 1)),
            "{} seed {seed} diverged before epoch {end}",
            short_file.display()
        );
    }
}

fn thousand(parent: &Path, check_prefixes: bool) {
    const FORMATS: [&str; 3] = ["capri-nvfp4", "capri-mxfp4", "capri-int4"];
    let trial = "wsd:20:500,1000,0.035,0.03,0.03,0.9,0.98,1e-8";
    let long_trial = "wsd:20:500,400,0.035,0.03,0.03,0.9,0.98,1e-8";
    let mut names: Vec<String> = ["mosaic", "quartet-mixed", "nvidia", "four-over-six-nvidia"]
        .into_iter()
        .map(String::from)
        .collect();
    for suffix in ["", "-identity", "-all-weights", "-identity-all-weights"] {
        names.extend(FORMATS.map(|name| format!("{name}{suffix}")));
    }
    let mut arms = BTreeMap::new();
    for name in &names {
        let file = format!("{PREFIX}{name}-full.csv");
        let mut trials = read(&parent.join("1000").join(&file));
        assert_eq!(trials.len(), 1);
        let rows = trials.remove(trial).expect("wrong 1000-epoch schedule");
        assert!(rows.keys().copied().eq(65000..65032));
        if check_prefixes && name.starts_with("capri-") && !name.contains("-identity") {
            check_prefix(&rows, &parent.join(&file), COMMON, 150, 65000..65032);
            if name.ends_with("-all-weights") {
                check_prefix(
                    &rows,
                    &parent.join("long").join(&file),
                    long_trial,
                    350,
                    65000..65009,
                );
            }
        }
        arms.insert(name.as_str(), rows);
    }
    // A tie on either measure is dominated only if the other one improves strictly.
    let measurements: BTreeMap<_, _> = arms
        .iter()
        .map(|(&name, rows)| {
            let solves = rows.values().filter(|r| r.full.is_some()).count();
            let seconds = rows.values().map(|r| r.seconds).sum::<f64>() / rows.len() as f64;
            (name, (solves, seconds))
        })
        .collect();
    println!(
        "recipe,by200,by400,by950,by1000,mean_capped_epochs,mean_seconds,control_only,recipe_only,paired_p,final_heldout_accuracy,coverage_frontier,control_fewer_epochs,recipe_fewer_epochs"
    );
    for name in names.iter().map(String::as_str) {
        let rows = &arms[name];
        let control = if name.ends_with("-all-weights") {
            "capri-nvfp4-all-weights"
        } else {
            "capri-nvfp4"
        };
        let reference = &arms[control];
        let only = |a: &Seeds, b: &Seeds| {
            a.iter()
                .filter(|(s, r)| r.full.is_some() && b[s].full.is_none())
                .count()
        };
        let (left, right) = (only(reference, rows), only(rows, reference));
        let by = |t| {
            rows.values()
                .filter(|r| r.full.is_some_and(|e| e <= t))
                .count()
        };
        let n = rows.len() as f64;
        let epochs = rows.values().map(|r| r.last).sum::<usize>() as f64 / n;
        let fewer_epochs =
            |a: &Seeds, b: &Seeds| a.iter().filter(|(s, r)| r.last < b[s].last).count();
        let (solves, seconds) = measurements[name];
        let heldout = rows.values().map(|r| r.curve[r.last]).sum::<usize>() as f64 / (n * 4656.0);
        let all_weights = name.ends_with("-all-weights");
        let frontier = !measurements.iter().any(|(other, &(count, time))| {
            other.ends_with("-all-weights") == all_weights
                && count >= solves
                && time <= seconds
                && (count > solves || time < seconds)
        });
        println!(
            "{name},{},{},{},{},{epochs:.2},{seconds:.4},{left},{right},{:.6},{heldout:.8},{frontier},{},{}",
            by(200),
            by(400),
            by(950),
            by(1000),
            exact_p(left, right),
            fewer_epochs(reference, rows),
            fewer_epochs(rows, reference)
        );
    }
}

fn native_runs(dir: &Path, variant: &str, scope: &str) -> Seeds {
    native_cohort(dir, variant, scope, 65000..65032)
}

fn native_cohort(dir: &Path, variant: &str, scope: &str, seeds: std::ops::Range<u32>) -> Seeds {
    let file = dir.join(format!(
        "{PREFIX}capri-nvfp4-native{variant}{scope}-full.csv"
    ));
    let mut trials = read(&file);
    assert_eq!(trials.len(), 1);
    let rows = trials
        .remove("wsd:20:500,1000,0.035,0.03,0.03,0.9,0.98,1e-8")
        .expect("matched schedule");
    assert!(rows.keys().copied().eq(seeds));
    rows
}

fn check_native_curves(baseline: &Seeds, candidate: &Seeds) {
    for (seed, row) in baseline {
        assert_eq!(
            row.curve, candidate[seed].curve,
            "seed {seed}: accuracy curve"
        );
        assert_eq!(row.full, candidate[seed].full, "seed {seed}: full table");
    }
}

fn native_row(coverage: &str, name: &str, runs: &Seeds) {
    let epochs: usize = runs.values().map(|r| r.last).sum();
    let time: f64 = runs.values().map(|r| r.seconds).sum();
    let solves = runs.values().filter(|r| r.full.is_some()).count();
    let early = runs
        .values()
        .filter(|r| r.full.is_some_and(|e| e <= 200))
        .count();
    println!(
        "{coverage},{name},{solves},{early},{epochs},{:.4},{:.3}",
        time / runs.len() as f64,
        1000.0 * time / epochs as f64
    );
}

// Eager four-bit and three-plus-one consume exactly the same rank for each coordinate.
fn compare_coins(compressed: &Path, reference: &Path) {
    println!("coverage,coins,full_solves,by_200,total_epochs,mean_seconds,ms_per_epoch");
    for (coverage, scope) in [("mixed", ""), ("all", "-all-weights")] {
        let regular = native_runs(reference, "", scope);
        let eager = native_runs(compressed, "-coins-4", scope);
        let lazy = native_runs(compressed, "-coins-3+1", scope);
        check_native_curves(&eager, &lazy);
        for (name, runs) in [("24", regular), ("4", eager), ("3+1", lazy)] {
            native_row(coverage, name, &runs);
        }
    }
}

fn compare_conversion(dir: &Path) {
    println!("coverage,encoder,full_solves,by_200,total_epochs,mean_seconds,ms_per_epoch");
    for (coverage, scope) in [("mixed-24", ""), ("all-3+1", "-coins-3+1-all-weights")] {
        let packed = native_runs(dir, "", scope);
        let converted = native_runs(dir, "-cvt", scope);
        check_native_curves(&packed, &converted);
        native_row(coverage, "integer", &packed);
        native_row(coverage, "cvt", &converted);
    }
}

fn compare_alternatives(dir: &Path) {
    println!("coverage,coins,full_solves,by_200,total_epochs,mean_seconds,ms_per_epoch");
    for (coverage, scope) in [("mixed", ""), ("all", "-all-weights")] {
        let three_one = native_runs(dir, "-cvt-coins-3+1", scope);
        let two_two = native_runs(dir, "-cvt-coins-2+2", scope);
        let fixed = native_runs(dir, "-cvt-coins-3", scope);
        check_native_curves(&three_one, &two_two);
        for (label, runs) in [("3+1", three_one), ("2+2", two_two), ("3", fixed)] {
            native_row(coverage, label, &runs);
        }
    }
}

// The 4x8 default against 24-bit draws, both through native pair conversion.
fn compare_nibbles(dir: &Path) {
    println!("coverage,coins,full_solves,by_200,total_epochs,mean_seconds,ms_per_epoch");
    for (coverage, scope) in [("mixed", ""), ("all", "-all-weights")] {
        native_row(coverage, "24", &native_runs(dir, "-cvt", scope));
        native_row(coverage, "4x8", &native_runs(dir, "-cvt-coins-4x8", scope));
    }
}

fn compare_peak_slots(dir: &Path) {
    println!("coverage,configuration,full_solves,by_200,total_epochs,mean_seconds,ms_per_epoch");
    for (coverage, scope) in [("mixed", ""), ("all", "-all-weights")] {
        let previous = native_runs(&dir.join("previous"), "-cvt", scope);
        let current = native_runs(&dir.join("current"), "-cvt", scope);
        let compressed = native_runs(&dir.join("current"), "-cvt-coins-2+2", scope);
        check_native_curves(&previous, &current);
        assert!(previous.iter().all(|(seed, r)| r.last == current[seed].last));
        native_row(coverage, "previous-24", &previous);
        native_row(coverage, "current-24", &current);
        native_row(coverage, "current-2+2", &compressed);
    }
}

fn compare_sass(dir: &Path) {
    println!("coverage,encoder,full_solves,by_200,total_epochs,mean_seconds,ms_per_epoch");
    for (coverage, suffix) in [("mixed", ""), ("all", "-all-weights")] {
        let load = |name: &str| native_cohort(&dir.join(name), "-cvt", suffix, 65000..65008);
        let baseline = load("reference");
        native_row(coverage, "reference", &baseline);
        for arm in ["branch_nop", "fixed24", "pow2"] {
            let candidate = load(arm);
            check_native_curves(&baseline, &candidate);
            native_row(coverage, arm, &candidate);
        }
    }
}

fn compare_short_draws(dir: &Path) {
    println!("coverage,draw,full_solves,by_200,total_epochs,mean_seconds_to_stop,ms_per_epoch");
    for (coverage, suffix) in [("mixed", ""), ("all", "-all-weights")] {
        let load = |name: &str, variant: &str| {
            native_cohort(&dir.join(name), variant, suffix, 65000..65008)
        };
        let eager = load("eager4", "-cvt-coins-4");
        for (name, variant) in [
            ("pow2", "-cvt"),
            ("word16", "-cvt"),
            ("word8", "-cvt"),
            ("word4", "-cvt"),
            ("word3", "-cvt"),
            ("word2", "-cvt"),
            ("word1", "-cvt"),
            ("eager4", "-cvt-coins-4"),
            ("three_one", "-cvt-coins-3+1"),
            ("two_two", "-cvt-coins-2+2"),
            ("shared3", "-cvt-coins-3"),
        ] {
            let candidate = load(name, variant);
            if matches!(name, "three_one" | "two_two") {
                check_native_curves(&eager, &candidate);
            }
            native_row(coverage, name, &candidate);
        }
    }
}

fn compare_pair_hashes(dir: &Path) {
    println!("coverage,draw,full_solves,by_200,total_epochs,mean_seconds_to_stop,ms_per_epoch");
    for (coverage, suffix) in [("mixed", ""), ("all", "-all-weights")] {
        for (original, reused, variant) in [
            ("eager4", "pair4", "-cvt-coins-4"),
            ("shared3", "pair3", "-cvt-coins-3"),
        ] {
            let load = |name: &str| native_cohort(&dir.join(name), variant, suffix, 65000..65004);
            let baseline = load(original);
            let candidate = load(reused);
            check_native_curves(&baseline, &candidate);
            native_row(coverage, original, &baseline);
            native_row(coverage, reused, &candidate);
        }
    }
}

fn confirm_word8(dir: &Path) {
    println!("coverage,draw,full_solves,by_200,total_epochs,mean_seconds_to_stop,ms_per_epoch");
    let load = |name: &str| native_cohort(&dir.join(name), "-cvt", "-all-weights", 65008..65032);
    let baseline = load("pow2");
    let candidate = load("word8");
    native_row("all", "pow2", &baseline);
    native_row("all", "word8", &candidate);
    let faster = candidate.iter().filter(|(seed, row)| row.last < baseline[seed].last).count();
    let slower = candidate.iter().filter(|(seed, row)| row.last > baseline[seed].last).count();
    eprintln!("8-bit epochs on paired confirmation seeds: {faster} fewer, {slower} more, {} ties",
        candidate.len() - faster - slower);
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [mode, dir] if mode == "sass" => compare_sass(Path::new(dir)),
        [mode, dir] if mode == "sass-short" => compare_short_draws(Path::new(dir)),
        [mode, dir] if mode == "sass-pairs" => compare_pair_hashes(Path::new(dir)),
        [mode, dir] if mode == "sass-confirm" => confirm_word8(Path::new(dir)),
        [mode, dir] if mode == "peak-slots" => compare_peak_slots(Path::new(dir)),
        [mode, dir] if mode == "alternatives" => compare_alternatives(Path::new(dir)),
        [mode, dir] if mode == "nibbles" => compare_nibbles(Path::new(dir)),
        [mode, dir] if mode == "conversion" => compare_conversion(Path::new(dir)),
        [mode, coins, native] if mode == "coins" => {
            compare_coins(Path::new(coins), Path::new(native))
        }
        [mode, file] if mode == "select" => select(Path::new(file)),
        [mode, dir, cohort] if mode == "summary" => summary(Path::new(dir), cohort),
        [mode, confirm, extra] if mode == "cross" => cross(Path::new(confirm), Path::new(extra)),
        [mode, parent] if mode == "thousand" => thousand(Path::new(parent), false),
        [mode, parent, flag] if mode == "thousand" && flag == "--check-prefixes" => {
            thousand(Path::new(parent), true)
        }
        _ => panic!(
            "use sass, sass-short, sass-pairs or sass-confirm DIRECTORY, peak-slots DIRECTORY, alternatives DIRECTORY, nibbles DIRECTORY, conversion DIRECTORY, coins COMPRESSED_DIR NATIVE_DIR, select CSV, summary DIRECTORY COHORT, cross CONFIRM_DIR CROSS_DIR, or thousand PORTS_DIRECTORY [--check-prefixes]"
        ),
    }
}
