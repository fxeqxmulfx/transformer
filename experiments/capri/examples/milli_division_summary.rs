//! Summarize the completed, tied-input Capri-Milli division grid.
use serde_json::Value;
use std::{collections::BTreeMap, env, error::Error, fs, io, path::Path};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const DEPTHS: [u64; 3] = [32, 64, 128];
const SEEDS: [u64; 3] = [11, 17, 23];
const RESIDUAL_NORMS: u64 = 4 | 32 | 256;
const QK_INPUT_FLIPS: u64 = 512 | 1024;
const V_INPUT_FLIP: u64 = QK_INPUT_FLIPS | 1;
const QK_PROJECTED_MODES: u64 = 24 | 4096;
const SCORE_MODES: u64 = 2048 | 8192 | 32768;
const HELD_OUT: u64 = 4656;

// Q/K inputs use bit 1 XOR bits 512+1024, while V input uses bit 1.
const FACTORS: [(&str, &[u64]); 11] = [
    ("output before depth gain", &[0, 2]),
    ("residual sum", &[0, 4]),
    ("skip", &[0, 32]),
    ("projected V", &[0, 64]),
    ("mixed V", &[0, 128]),
    ("output after depth gain", &[0, 256]),
    ("Q/K inputs", &[0, QK_INPUT_FLIPS]),
    ("V input", &[0, V_INPUT_FLIP]),
    ("projected Q/K", &[0, 24, 4096]),
    ("scores", &[0, 2048, 8192, 32768]),
    ("disable attention depth gain", &[0, 16384]),
];

#[derive(Clone, Copy)]
struct Run {
    best: u64,
    last: u64,
    first_perfect: Option<u64>,
    cpu: bool,
}

fn read_run(dir: &Path, depth: u64, seed: u64, mask: u64, mask_bits: u64) -> Result<Run> {
    let path = dir.join(format!("d{depth}-s{seed}-m{mask}/result.json"));
    let result: Value = serde_json::from_reader(fs::File::open(&path)?)?;
    let number = |key| {
        result[key]
            .as_u64()
            .ok_or_else(|| format!("{}: missing {key}", path.display()))
    };
    for (key, expected) in [
        ("depth", depth),
        ("seed", seed),
        ("mask", mask),
        ("mask_bits", mask_bits),
        ("held_out", HELD_OUT),
        ("budget", 1000),
    ] {
        if number(key)? != expected {
            return Err(format!("{}: unexpected {key}", path.display()).into());
        }
    }
    if mask & 16384 != 0
        && result["ffn_residual_gain"].as_f64().map(|gain| gain as f32)
            != Some((2.0 * depth as f32).sqrt().recip())
    {
        return Err(format!(
            "{}: expected the attention-only depth gain ablation",
            path.display()
        )
        .into());
    }
    let best = number("best_correct")?;
    let last = number("last_correct")?;
    let step = number("step")?;
    let first_perfect = result["first_perfect"].as_u64();
    let cpu = match result["device"].as_str() {
        Some("cpu") => true,
        Some("gpu") => false,
        _ => return Err(format!("{}: unknown device", path.display()).into()),
    };
    let completed = match result["status"].as_str() {
        Some("perfect") => best == HELD_OUT && last == HELD_OUT && first_perfect == Some(step),
        Some("budget") => best < HELD_OUT && step == 1000 && first_perfect.is_none(),
        _ => false,
    };
    if !completed
        || step > 1000
        || !step.is_multiple_of(10)
        || last > best
        || result["peak_rate"].as_f64().map(|rate| rate as f32) != Some(0.01)
    {
        return Err(format!("{}: inconsistent 1,000-update result", path.display()).into());
    }
    Ok(Run {
        best,
        last,
        first_perfect,
        cpu,
    })
}

type Grid = BTreeMap<(u64, u64, u64), Run>;

fn load_grid(dir: &Path) -> Result<Grid> {
    let mask_bits = match fs::read_to_string(dir.join("mask-bits")) {
        Ok(bits) => bits.trim().parse()?,
        Err(e) if e.kind() == io::ErrorKind::NotFound => 14,
        Err(e) => return Err(e.into()),
    };
    if !matches!(mask_bits, 14 | 16) {
        return Err(format!("unsupported tied-input grid width {mask_bits}").into());
    }
    let mut grid = Grid::new();
    for depth in DEPTHS {
        for seed in SEEDS {
            for mask in 0..1 << mask_bits {
                if !matches!(mask & QK_PROJECTED_MODES, 0 | 24 | 4096)
                    || !matches!(mask & QK_INPUT_FLIPS, 0 | QK_INPUT_FLIPS)
                    || (mask & SCORE_MODES).count_ones() > 1
                {
                    continue;
                }
                grid.insert(
                    (depth, seed, mask),
                    read_run(dir, depth, seed, mask, mask_bits)?,
                );
            }
        }
    }
    Ok(grid)
}

fn summarize(label: &str, runs: impl Iterator<Item = Run>) {
    let runs: Vec<_> = runs.collect();
    let mut steps: Vec<_> = runs.iter().filter_map(|r| r.first_perfect).collect();
    steps.sort_unstable();
    let n = runs.len() as f64;
    let peak = runs.iter().map(|r| r.best).sum::<u64>() as f64 / n;
    let last = runs.iter().map(|r| r.last).sum::<u64>() as f64 / n;
    let near = runs
        .iter()
        .filter(|r| 100 * r.best >= 99 * HELD_OUT)
        .count();
    let cpu = runs.iter().filter(|r| r.cpu).count();
    let cpu_perfect = runs
        .iter()
        .filter(|r| r.cpu && r.first_perfect.is_some())
        .count();
    let median = (!steps.is_empty())
        .then(|| (steps[(steps.len() - 1) / 2] + steps[steps.len() / 2]) as f64 / 2.0);
    println!(
        "{label}: n={}, perfect={}, peak≥99%={near}, mean peak={:.2}%, mean last={:.2}%, CPU={cpu} ({cpu_perfect} perfect), first perfect min/median/max={:?}/{:?}/{:?}",
        runs.len(),
        steps.len(),
        percent(peak),
        percent(last),
        steps.first(),
        median,
        steps.last(),
    );
}

fn percent(correct: f64) -> f64 {
    100.0 * correct / HELD_OUT as f64
}

fn factor_mode(mask: u64, bits: u64) -> u64 {
    match bits {
        QK_INPUT_FLIPS => {
            QK_INPUT_FLIPS * u64::from(matches!(mask & V_INPUT_FLIP, 1 | QK_INPUT_FLIPS))
        }
        V_INPUT_FLIP => V_INPUT_FLIP * (mask & 1),
        _ => mask & bits,
    }
}

#[derive(Default)]
struct Comparison {
    pairs: usize,
    only_from: usize,
    only_to: usize,
    both: usize,
    peak_change: i64,
}

impl Comparison {
    fn add(&mut self, from: Run, to: Run) {
        self.pairs += 1;
        let from_perfect = from.first_perfect.is_some();
        let to_perfect = to.first_perfect.is_some();
        self.only_from += usize::from(from_perfect && !to_perfect);
        self.only_to += usize::from(to_perfect && !from_perfect);
        self.both += usize::from(from_perfect && to_perfect);
        self.peak_change += to.best as i64 - from.best as i64;
    }

    fn show(&self, label: &str) {
        if self.pairs != 0 {
            let mean = percent(self.peak_change as f64 / self.pairs as f64);
            println!(
                "  {label}: n={}, perfect {}→{}, only left/right={}/{}, peak Δ={mean:+.2} pp",
                self.pairs,
                self.only_from + self.both,
                self.only_to + self.both,
                self.only_from,
                self.only_to,
            );
        }
    }
}

fn compare(grid: &Grid, required_off: u64, required_on: u64) {
    let in_scope = |mask| mask & required_off == 0 && mask & required_on == required_on;
    for (name, modes) in FACTORS {
        let factor_bits = modes.iter().fold(0, |bits, mode| bits | mode);
        for (index, &from) in modes.iter().enumerate() {
            for &to in &modes[index + 1..] {
                let mut all = Comparison::default();
                let mut cpu = Comparison::default();
                let mut gpu = Comparison::default();
                let mut by_depth = BTreeMap::<u64, Comparison>::new();
                for (&(depth, seed, mask), &left) in grid {
                    let partner = mask ^ from ^ to;
                    if factor_mode(mask, factor_bits) != from
                        || !in_scope(mask)
                        || !in_scope(partner)
                    {
                        continue;
                    }
                    // Historical grids omit the new residual gain and the double score norm.
                    let Some(&right) = grid.get(&(depth, seed, partner)) else {
                        continue;
                    };
                    if right.cpu == left.cpu {
                        if left.cpu {
                            cpu.add(left, right);
                        } else {
                            gpu.add(left, right);
                        }
                    }
                    all.add(left, right);
                    by_depth.entry(depth).or_default().add(left, right);
                }
                if all.pairs != 0 {
                    println!("{name} ({from}→{to})");
                    all.show("all");
                    cpu.show("CPU/CPU");
                    gpu.show("GPU/GPU");
                    for (depth, stats) in by_depth {
                        stats.show(&format!("depth {depth}"));
                    }
                }
            }
        }
    }
}

fn main() -> Result<()> {
    let usage = "usage: milli_division_summary RUN_DIRECTORY [--field-notes]";
    let mut args = env::args_os().skip(1);
    let dir = args.next().ok_or(usage)?;
    let field_notes = args.next();
    if field_notes
        .as_ref()
        .is_some_and(|arg| arg != "--field-notes")
        || args.next().is_some()
    {
        return Err(usage.into());
    }
    let grid = load_grid(Path::new(&dir))?;
    if field_notes.is_some() {
        type RunsByMask = BTreeMap<u64, (u64, Option<u64>, bool)>;
        let mut results = BTreeMap::<u64, BTreeMap<u64, RunsByMask>>::new();
        for ((depth, seed, mask), run) in grid {
            results
                .entry(depth)
                .or_default()
                .entry(seed)
                .or_default()
                .insert(mask, (run.best, run.first_perfect, run.cpu));
        }
        serde_json::to_writer(io::stdout().lock(), &results)?;
        return Ok(());
    }
    summarize("Full grid", grid.values().copied());
    for depth in DEPTHS {
        summarize(
            &format!("Depth {depth}"),
            grid.iter()
                .filter_map(|(&(d, _, _), &run)| (d == depth).then_some(run)),
        );
    }
    summarize(
        "No norms on skip, residual sum or output after gain",
        grid.iter()
            .filter_map(|(&(_, _, mask), &run)| (mask & RESIDUAL_NORMS == 0).then_some(run)),
    );
    for cutoff in [500, 800, 900, 950, 1000] {
        let count = grid
            .values()
            .filter(|r| r.first_perfect.is_some_and(|step| step <= cutoff))
            .count();
        println!("First perfect by update {cutoff}: {count}");
    }
    let mut ranking: Vec<_> = grid
        .range((32, 11, 0)..=(32, 11, u64::MAX))
        .map(|(&(_, _, mask), _)| {
            let runs = DEPTHS
                .into_iter()
                .flat_map(|d| SEEDS.map(|s| grid[&(d, s, mask)]));
            let perfect = runs.clone().filter(|r| r.first_perfect.is_some()).count();
            let peak = runs.map(|r| r.best).sum::<u64>();
            (std::cmp::Reverse((perfect, peak)), mask)
        })
        .collect();
    ranking.sort_unstable();
    // The two original controls and the partners of mask 7746 in the worked example.
    for mask in [0, 24, 7744, 8000]
        .into_iter()
        .chain(ranking.iter().take(5).map(|&(_, mask)| mask))
    {
        summarize(
            &format!("Mask {mask}"),
            DEPTHS
                .into_iter()
                .flat_map(|d| SEEDS.map(|s| grid[&(d, s, mask)])),
        );
        for depth in DEPTHS {
            println!(
                "  depth {depth}: {:?}",
                SEEDS.map(|seed| {
                    let run = grid[&(depth, seed, mask)];
                    (
                        run.best,
                        run.first_perfect,
                        if run.cpu { "cpu" } else { "gpu" },
                    )
                })
            );
        }
    }
    for (label, off, on) in [
        ("Full grid", 0, 0),
        ("Without the three residual norms", RESIDUAL_NORMS, 0),
        ("With output normalization before gain", RESIDUAL_NORMS, 2),
        (
            "With score normalization before SSMax",
            RESIDUAL_NORMS,
            8192,
        ),
    ] {
        println!("\n{label}");
        compare(&grid, off, on);
    }
    for (label, enabled) in [
        ("Top five after fixing the score norm before SSMax", 8192),
        (
            "Top five after also fixing output normalization before gain",
            8192 | 2,
        ),
    ] {
        println!("\n{label}");
        for &(std::cmp::Reverse((perfect, peak)), mask) in ranking
            .iter()
            .filter(|&&(_, mask)| mask & RESIDUAL_NORMS == 0 && mask & enabled == enabled)
            .take(5)
        {
            let by_depth = DEPTHS.map(|depth| {
                SEEDS
                    .iter()
                    .filter(|&&seed| grid[&(depth, seed, mask)].first_perfect.is_some())
                    .count()
            });
            let mean = percent(peak as f64 / (DEPTHS.len() * SEEDS.len()) as f64);
            println!(
                "  mask {mask}: {perfect} perfect, by depth {by_depth:?}, mean peak {mean:.2}%"
            );
        }
    }
    Ok(())
}
