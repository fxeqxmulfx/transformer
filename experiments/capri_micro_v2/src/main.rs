//! Capri-Micro v2 on division modulo 97: mask 643 with SiLU, or mask 647 with `--mask 647`, every
//! weight and product in FP32, AdamW at a constant rate. See `README.md`.
#![forbid(unsafe_code)]

mod average;
mod characters;
mod data;
mod decompose;
mod drift;
mod edge;
mod engine;
mod explain;
mod figures;
mod flow;
mod gpu;
mod lazy;
mod model;
mod neurons;
mod probe;
mod race_causes;
mod race_census;
mod race_continue;
mod race_count;
mod race_equations;
mod race_fit;
mod race_groups;
mod race_ideal;
mod race_lead;
mod race_memory;
mod race_planting;
mod race_prediction;
mod race_sensitivity;
mod race_symmetry;
mod race_timeline;
mod recipe;
mod rest;
mod row_zero;
mod spectrum;
mod sphere;
mod velocity;
mod waves;

use data::{HALF, Sampler, Split};
use engine::{AdamW, Engine, State};
use kernite_cuda::Cuda;
use model::{Shape, Variant};
use std::io::Write;
use std::path::Path;
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// What a run did: the first epoch at which both halves are answered, and how it held after.
struct Summary {
    first_full: Option<usize>,
    /// Epochs after `first_full` at which some equation was missed.
    lapses: usize,
    /// The last epoch with a miss, 0 if there was none after the start.
    last_miss: usize,
    final_train: usize,
    final_heldout: usize,
    /// Epochs trained: fewer than asked when the run stopped early.
    epochs: usize,
    /// Consecutive epochs, up to the last one, at which both halves were answered.
    streak: usize,
    /// The cells of the training part, `HALF` unless `--cells` asks for fewer.
    cells: usize,
}

impl Summary {
    fn new(cells: usize) -> Self {
        Summary {
            first_full: None,
            lapses: 0,
            last_miss: 0,
            final_train: 0,
            final_heldout: 0,
            epochs: 0,
            streak: 0,
            cells,
        }
    }

    /// Record the scores after `epoch`; true once both halves have been answered for `hold`
    /// consecutive epochs.
    fn record(&mut self, epoch: usize, train: usize, heldout: usize, hold: Option<usize>) -> bool {
        if train == self.cells && heldout == HALF {
            self.first_full.get_or_insert(epoch);
            self.streak += 1;
        } else {
            self.last_miss = epoch;
            self.streak = 0;
            if self.first_full.is_some() {
                self.lapses += 1;
            }
        }
        (self.final_train, self.final_heldout, self.epochs) = (train, heldout, epoch);
        hold.is_some_and(|k| self.streak >= k)
    }
}

const CURVE: &str = "width,depth,hidden,seed,lr,wd,eps,epoch,train_correct,train_loss,heldout_correct,heldout_loss";
const SUMMARY: &str =
    "width,depth,hidden,seed,lr,wd,eps,epochs,first_full,lapses_after,last_miss,final_train,final_heldout,seconds";

/// The seeds of the initial weights, of the split and of the minibatches: `S` for all three, or
/// `WEIGHTS/SPLIT/BATCHES`.
struct Seeds {
    weights: u32,
    split: u32,
    batches: u32,
}

impl std::str::FromStr for Seeds {
    type Err = Box<dyn std::error::Error + Send + Sync>;

    fn from_str(text: &str) -> Result<Self> {
        let parts: Vec<u32> = text.split('/').map(str::parse).collect::<std::result::Result<_, _>>()?;
        match parts[..] {
            [seed] => Ok(Self { weights: seed, split: seed, batches: seed }),
            [weights, split, batches] => Ok(Self { weights, split, batches }),
            _ => Err(format!("{text}: a seed is S or WEIGHTS/SPLIT/BATCHES").into()),
        }
    }
}

impl std::fmt::Display for Seeds {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self { weights, split, batches } = self;
        if weights == split && split == batches {
            write!(f, "{weights}")
        } else {
            write!(f, "{weights}-{split}-{batches}")
        }
    }
}

/// What a run starts from in place of its seed's draws: the weights of a checkpoint (`--start FILE`),
/// and the answers of another table (`--table FILE`, 97 rows `a` of 96 answers `b = 1..=96`).
struct Start {
    weights: Option<Vec<f32>>,
    table: Option<Vec<u32>>,
}

/// The epochs after which a run saves its state: every `K`-th, or those of a list.
enum When {
    Every(usize),
    At(Vec<usize>),
}

impl When {
    fn saves(&self, epoch: usize) -> bool {
        match self {
            When::Every(count) => epoch % count == 0,
            When::At(epochs) => epochs.contains(&epoch),
        }
    }
}

/// Train `seed` on the first `cells` cells of its training half (all of them make ten updates an
/// epoch) for `epochs` epochs at a constant `adamw.rate`, scoring them and the held-out half after each
/// epoch, and append each epoch's row to `curve`. With `save = Some((dir, k))`, write
/// the state after every `k`-th epoch, epoch 0 included, to `dir/e{epoch:05}.bin` (six digits when
/// `epochs` has six). With `hold = Some(k)`, stop once both halves have been answered for `k`
/// consecutive epochs, saving that last state too.
fn run(
    cuda: &Cuda,
    shape: Shape,
    (seed, start): (&Seeds, &Start),
    (adamw, recipe): (AdamW, recipe::Recipe),
    epochs: usize,
    curve: &mut impl Write,
    (save, hold, cells): (Option<(&Path, &When)>, Option<usize>, usize),
) -> Result<Summary> {
    let mut split = Split::new(seed.split);
    if let Some(table) = &start.table {
        let relabel = |row: &mut data::Row| row[2] = table[row[0] as usize * (data::P - 1) + row[1] as usize - 1];
        split.train.iter_mut().chain(&mut split.heldout).for_each(relabel);
    }
    split.train.truncate(cells);
    let weights = match &start.weights {
        Some(weights) => weights.clone(),
        None => data::initial(seed.weights, shape.width, shape.depth, shape.hidden),
    };
    let mut engine = Engine::new(cuda, shape, &weights)?;
    let mut sampler = Sampler::new(seed.batches, split.train.len());
    let updates = split.train.len().div_ceil(data::BATCH);
    let mut summary = Summary::new(split.train.len());
    let Shape { width, depth, hidden, .. } = shape;
    let digits = epochs.to_string().len().max(5);
    let checkpoint = |engine: &Engine, epoch: usize, last: bool| -> Result<()> {
        match save {
            Some((dir, when)) if last || when.saves(epoch) => {
                engine.state()?.save(&dir.join(format!("e{epoch:0digits$}.bin")))
            }
            _ => Ok(()),
        }
    };
    checkpoint(&engine, 0, false)?;
    for epoch in 1..=epochs {
        for _ in 0..updates {
            let batch: Vec<_> = sampler.next().iter().map(|&i| split.train[i]).collect();
            recipe.step(&mut engine, shape, &batch, adamw, epoch)?;
        }
        let (train, train_loss) = engine.score(&split.train)?;
        let (heldout, heldout_loss) = engine.score(&split.heldout)?;
        writeln!(
            curve,
            "{width},{depth},{hidden},{seed},{},{},{},{epoch},{train},{train_loss:.6e},{heldout},{heldout_loss:.6e}",
            adamw.rate, adamw.decay, adamw.epsilon
        )?;
        let held = summary.record(epoch, train, heldout, hold);
        checkpoint(&engine, epoch, held)?;
        if held || !train_loss.is_finite() {
            break;
        }
    }
    Ok(summary)
}

/// `LR:WD`, `LR:WD:EPS` or `LR:WD:EPS:RECIPE` with `β = (0.9, 0.98)`; `ε = 10⁻⁸` when it is left
/// out. The recipe (`recipe::Recipe`) is read apart.
fn adamw(trial: &str) -> Result<AdamW> {
    let fields: Vec<&str> = trial.split(':').collect();
    let (rate, decay, epsilon) = match fields[..] {
        [rate, decay] => (rate, decay, "1e-8"),
        [rate, decay, epsilon] | [rate, decay, epsilon, _] => (rate, decay, epsilon),
        _ => return Err("a trial is LR:WD, LR:WD:EPS or LR:WD:EPS:RECIPE".into()),
    };
    Ok(AdamW { rate: rate.parse()?, decay: decay.parse()?, beta1: 0.9, beta2: 0.98, epsilon: epsilon.parse()? })
}

/// `metrics|spectra|drift WIDTH DEPTH HIDDEN DIR SEED LR:WD:EPS`: for each checkpoint `DIR/e*.bin` of
/// that run, one row of `probe::HEADER` in `DIR/metrics.csv` (S1, S2 of `task.md`), or one row of
/// `spectrum::HEADER` in `DIR/spectra.csv` (S3), or one row of `drift::HEADER` per pair of
/// consecutive checkpoints in `DIR/drift.csv` (S7a).
fn measure(cmd: &str, args: &[String], variant: Variant) -> Result<()> {
    let [width, depth, hidden, dir, seed, trial] = args else {
        return Err(format!("usage: {cmd} WIDTH DEPTH HIDDEN DIR SEED LR:WD:EPS").into());
    };
    let shape = Shape::parse(width, depth, hidden, variant)?;
    let (dir, adamw, split) = (Path::new(dir), adamw(trial)?, Split::new(seed.parse()?));
    let mut files: Vec<_> = std::fs::read_dir(dir)?
        .map(|e| e.map(|e| e.path()))
        .collect::<std::result::Result<Vec<_>, _>>()?
        .into_iter()
        .filter(|p| p.extension().is_some_and(|x| x == "bin"))
        .collect();
    files.sort();
    let cuda = Cuda::new()?;
    let mut engine = Engine::new(&cuda, shape, &data::initial(0, shape.width, shape.depth, shape.hidden))?;
    let (name, header) = match cmd {
        "metrics" => ("metrics.csv", probe::HEADER),
        "spectra" => ("spectra.csv", spectrum::HEADER),
        "drift" => ("drift.csv", drift::HEADER),
        "margins" => ("margins.csv", probe::MARGINS_HEADER),
        "velocity" => ("velocity.csv", velocity::HEADER),
        _ => ("rivals.csv", "epoch,cells"),
    };
    let mut out = std::fs::File::create(dir.join(name))?;
    writeln!(out, "{header}")?;
    if cmd == "rivals" {
        // S7: the 8 held-out cells of least margin at the last checkpoint, and their rivals at each.
        let last = State::load(files.last().ok_or("no checkpoint")?)?;
        engine.restore(&last)?;
        let (_, _, m) = probe::margins(&mut engine, &split.heldout)?;
        let mut order: Vec<usize> = (0..m.len()).collect();
        order.sort_by(|&i, &j| m[i].total_cmp(&m[j]));
        let cells: Vec<data::Row> = order[..8].iter().map(|&i| split.heldout[i]).collect();
        for file in files {
            let epoch: usize =
                file.file_stem().and_then(|s| s.to_str()).and_then(|s| s.strip_prefix('e')).ok_or("e*.bin")?.parse()?;
            engine.restore(&State::load(&file)?)?;
            let row = format!("{epoch},{}", drift::rivals(&mut engine, &cells)?);
            writeln!(out, "{row}")?;
            println!("{row}");
        }
        return Ok(());
    }
    if cmd == "margins" {
        for file in files {
            let epoch: usize =
                file.file_stem().and_then(|s| s.to_str()).and_then(|s| s.strip_prefix('e')).ok_or("e*.bin")?.parse()?;
            engine.restore(&State::load(&file)?)?;
            writeln!(out, "{}", probe::margin_row(&mut engine, &split, epoch)?)?;
        }
        return Ok(());
    }
    if cmd == "velocity" {
        for file in files {
            let epoch: usize =
                file.file_stem().and_then(|s| s.to_str()).and_then(|s| s.strip_prefix('e')).ok_or("e*.bin")?.parse()?;
            let row = velocity::row(&mut engine, &split, epoch, &State::load(&file)?.params)?;
            writeln!(out, "{row}")?;
            println!("{row}");
        }
        return Ok(());
    }
    if cmd == "drift" {
        // S7a: each checkpoint after the first update against the next one.
        let mut previous: Option<(usize, State)> = None;
        for file in files {
            let epoch: usize =
                file.file_stem().and_then(|s| s.to_str()).and_then(|s| s.strip_prefix('e')).ok_or("e*.bin")?.parse()?;
            let state = State::load(&file)?;
            if let Some((e0, s0)) = previous.as_ref().filter(|(_, s)| s.step > 0) {
                let row = drift::row(&mut engine, &split, adamw, (*e0, s0), (epoch, &state))?;
                writeln!(out, "{row}")?;
                println!("{row}");
            }
            previous = Some((epoch, state));
        }
        return Ok(());
    }
    // S3 reads every cell, `(a, b)` at `a·96 + (b − 1)`, and marks the held-out ones.
    let cells: Vec<data::Row> = (0..data::P as u32).flat_map(|a| (1..data::P as u32).map(move |b| [a, b, 0])).collect();
    let heldout: Vec<bool> = {
        let held: std::collections::HashSet<(u32, u32)> = split.heldout.iter().map(|r| (r[0], r[1])).collect();
        cells.iter().map(|r| held.contains(&(r[0], r[1]))).collect()
    };
    for file in files {
        let epoch: usize =
            file.file_stem().and_then(|s| s.to_str()).and_then(|s| s.strip_prefix('e')).ok_or("e*.bin")?.parse()?;
        let state = State::load(&file)?;
        let row = if cmd == "metrics" {
            // The sampler is a function of the seed alone: replay it to the batches of epoch + 1.
            let mut sampler = Sampler::new(seed.parse()?, split.train.len());
            let updates = split.train.len().div_ceil(data::BATCH);
            for _ in 0..epoch * updates {
                sampler.next();
            }
            let batches: Vec<Vec<data::Row>> =
                (0..updates).map(|_| sampler.next().iter().map(|&i| split.train[i]).collect()).collect();
            probe::row(&mut engine, shape, &split, adamw, epoch, &state, &batches)?
        } else {
            engine.restore(&state)?;
            let probabilities = probe::probabilities(&mut engine, &cells)?;
            let table = probe::normalized_table(&state.params, shape.width);
            spectrum::row(epoch, &probabilities, &heldout, &table, shape.width)
        };
        writeln!(out, "{row}")?;
        println!("{row}");
    }
    Ok(())
}

/// `attribute WIDTH DEPTH HIDDEN EARLY LATE A B RIVAL`: the weights that carry the change of the
/// margin of cell `(A, B)` against `RIVAL` between two checkpoints (S7b of `task.md`).
fn attribute(args: &[String], variant: Variant) -> Result<()> {
    let [width, depth, hidden, early, late, a, b, rival] = args else {
        return Err("usage: attribute WIDTH DEPTH HIDDEN EARLY.bin LATE.bin A B RIVAL".into());
    };
    let shape = Shape::parse(width, depth, hidden, variant)?;
    let (a, b, rival): (u32, u32, usize) = (a.parse()?, b.parse()?, rival.parse()?);
    let p = data::P as u32;
    let label = a * (1..p).find(|i| b * i % p == 1).ok_or("b = 0")? % p;
    let cuda = Cuda::new()?;
    let mut engine = Engine::new(&cuda, shape, &data::initial(0, shape.width, shape.depth, shape.hidden))?;
    let (early, late) = (State::load(Path::new(early))?.params, State::load(Path::new(late))?.params);
    println!("{}", drift::attribute(&mut engine, shape, &early, &late, [a, b, label], rival)?);
    Ok(())
}

/// The share of weights where Adam's `√v̂` is at least `ε`, and the median of `√v̂/ε`.
fn adam_regime(state: &State, adamw: AdamW) -> (f64, f64) {
    let bc2 = 1.0 - adamw.beta2.powi(state.step as i32);
    let mut ratios: Vec<f64> =
        state.under_root().iter().map(|&v| (f64::from(v) / bc2).sqrt() / adamw.epsilon).collect();
    ratios.sort_by(f64::total_cmp);
    let above = ratios.iter().filter(|&&r| r >= 1.0).count() as f64 / ratios.len() as f64;
    (above, ratios[ratios.len() / 2])
}

/// `resume WIDTH DEPTH HIDDEN DIR SEED LR:WD:EPS FROM EPOCHS MODE OUT` (S7g of `task.md`): continues
/// the run of `DIR` from its checkpoint of epoch `FROM` for `EPOCHS` epochs of ten updates, each on
/// `MODE`: `mini`, the run's own batches; `mini:S`, batches from the sampler of seed `S`; `full`,
/// the whole training half. Writes `OUT/curve.csv`, a line per epoch, and the state every `every`
/// epochs (`--save EVERY`, 25 by default), `FROM` and the last included; prints the share of
/// weights with `√v̂ ≥ ε` at the start and the end.
fn resume(args: &[String], variant: Variant, every: usize) -> Result<()> {
    let [width, depth, hidden, dir, seed, trial, from, epochs, mode, out] = args else {
        return Err("usage: resume WIDTH DEPTH HIDDEN DIR SEED LR:WD:EPS FROM EPOCHS MODE OUT [--save EVERY]".into());
    };
    if every == 0 {
        return Err("--save needs a positive count".into());
    }
    let shape = Shape::parse(width, depth, hidden, variant)?;
    let (dir, out, adamw, seed) = (Path::new(dir), Path::new(out), adamw(trial)?, seed.parse::<u32>()?);
    let recipe = recipe::Recipe::parse(trial)?;
    let (from, epochs): (usize, usize) = (from.parse()?, epochs.parse()?);
    let split = Split::new(seed);
    let updates = split.train.len().div_ceil(data::BATCH);
    let mut sampler = match mode.as_str() {
        "full" => None,
        "mini" => {
            let mut sampler = Sampler::new(seed, split.train.len());
            for _ in 0..from * updates {
                sampler.next();
            }
            Some(sampler)
        }
        other => {
            let s = other.strip_prefix("mini:").ok_or("MODE is mini, mini:S or full")?;
            Some(Sampler::new(s.parse()?, split.train.len()))
        }
    };
    // Runs of 100000 epochs or more name their checkpoints with six digits.
    let name = |digits: usize| dir.join(format!("e{from:0digits$}.bin"));
    let start = State::load(&[name(5), name(6)].into_iter().find(|p| p.exists()).ok_or("no checkpoint FROM")?)?;
    let cuda = Cuda::new()?;
    let mut engine = Engine::new(&cuda, shape, &start.params)?;
    engine.restore(&start)?;
    std::fs::create_dir_all(out)?;
    start.save(&out.join(format!("e{from:05}.bin")))?;
    let mut curve = std::fs::File::create(out.join("curve.csv"))?;
    writeln!(curve, "epoch,train_correct,train_loss,heldout_correct,heldout_loss")?;
    for epoch in from + 1..=from + epochs {
        for _ in 0..updates {
            match &mut sampler {
                Some(sampler) => {
                    let batch: Vec<_> = sampler.next().iter().map(|&i| split.train[i]).collect();
                    recipe.step(&mut engine, shape, &batch, adamw, epoch)?;
                }
                None => recipe.step(&mut engine, shape, &split.train, adamw, epoch)?,
            }
        }
        let (train, train_loss) = engine.score(&split.train)?;
        let (heldout, heldout_loss) = engine.score(&split.heldout)?;
        writeln!(curve, "{epoch},{train},{train_loss:.6e},{heldout},{heldout_loss:.6e}")?;
        if (epoch - from).is_multiple_of(every) || epoch == from + epochs {
            engine.state()?.save(&out.join(format!("e{epoch:05}.bin")))?;
        }
    }
    let (before, after) = (adam_regime(&start, adamw), adam_regime(&engine.state()?, adamw));
    println!(
        "{mode}: share with √v̂ ≥ ε {:.3} → {:.3}, median √v̂/ε {:.3} → {:.3}",
        before.0, after.0, before.1, after.1
    );
    Ok(())
}

/// `average WIDTH DEPTH HIDDEN DIR SEED LR:WD:EPS FROM WINDOWS EPOCHS`: replays the run of
/// `DIR` update by update from its checkpoint of epoch `FROM`, in `WINDOWS` windows of `EPOCHS`
/// epochs, and compares the motion of the windows' centers with three averaged models (S7e of
/// `task.md`, `average::rows`), in `DIR/average-EPOCHS.csv`.
fn average(args: &[String], variant: Variant) -> Result<()> {
    let [width, depth, hidden, dir, seed, trial, from, windows, epochs] = args else {
        return Err("usage: average WIDTH DEPTH HIDDEN DIR SEED LR:WD:EPS FROM WINDOWS EPOCHS".into());
    };
    let shape = Shape::parse(width, depth, hidden, variant)?;
    let (dir, adamw, seed) = (Path::new(dir), adamw(trial)?, seed.parse::<u32>()?);
    let (from, windows, epochs): (usize, usize, usize) = (from.parse()?, windows.parse()?, epochs.parse()?);
    let split = Split::new(seed);
    let mut sampler = Sampler::new(seed, split.train.len());
    for _ in 0..from * split.train.len().div_ceil(data::BATCH) {
        sampler.next();
    }
    let start = State::load(&dir.join(format!("e{from:05}.bin")))?;
    let cuda = Cuda::new()?;
    let mut engine = Engine::new(&cuda, shape, &data::initial(0, shape.width, shape.depth, shape.hidden))?;
    let output =
        average::rows(&mut engine, (&split, adamw, &mut sampler), (dir, from, &start), (shape, windows, epochs))?;
    let (checked, differed) = (output.checked, output.differed);
    for (name, header, lines) in [
        (format!("average-{epochs}.csv"), average::HEADER.to_string(), output.lines),
        (format!("average-{epochs}-groups.csv"), average::group_header(shape), output.groups),
        (format!("average-{epochs}-spheres.csv"), sphere::Units::new(shape).header(), output.spheres),
    ] {
        let mut out = std::fs::File::create(dir.join(name))?;
        writeln!(out, "{header}")?;
        for line in lines {
            writeln!(out, "{line}")?;
        }
    }
    println!("replay: {checked} epochs with a checkpoint, {differed} differ");
    Ok(())
}

/// The checkpoints `DIR/e*.bin` of epochs `FROM..=TO`, in order.
fn checkpoints(dir: &Path, from: usize, to: usize) -> Result<Vec<(usize, std::path::PathBuf)>> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        let epoch = path.file_name().and_then(|s| s.to_str()).and_then(|s| s.strip_prefix('e')?.strip_suffix(".bin"));
        if let Some(epoch) = epoch.map(str::parse::<usize>).transpose()?
            && (from..=to).contains(&epoch)
        {
            found.push((epoch, path));
        }
    }
    found.sort();
    Ok(found)
}

/// `flow WIDTH DEPTH HIDDEN DIR SEED LR:WD:EPS FROM TO [STRIDE]`: on the checkpoints `DIR/e*.bin`
/// of epochs `FROM, FROM + STRIDE, …` up to `TO`, the change of the effective rank of `K̂` through
/// `χ_1` and its first-order parts (S7d of `task.md`, `flow::rows`), in `DIR/flow.csv`, or
/// `DIR/flow-STRIDE.csv` when `STRIDE` is given.
fn flow(args: &[String], variant: Variant) -> Result<()> {
    let usage = "usage: flow WIDTH DEPTH HIDDEN DIR SEED LR:WD:EPS FROM TO [STRIDE]";
    let (fixed, stride) = match args {
        [fixed @ .., stride] if args.len() == 9 => (fixed, Some(stride.parse::<usize>()?)),
        _ => (args, None),
    };
    let [width, depth, hidden, dir, seed, trial, from, to] = fixed else {
        return Err(usage.into());
    };
    let shape = Shape::parse(width, depth, hidden, variant)?;
    let (dir, adamw, split) = (Path::new(dir), adamw(trial)?, Split::new(seed.parse()?));
    let from: usize = from.parse()?;
    let mut found = checkpoints(dir, from, to.parse()?)?;
    found.retain(|(epoch, _)| (epoch - from).is_multiple_of(stride.unwrap_or(1)));
    let cuda = Cuda::new()?;
    let mut engine = Engine::new(&cuda, shape, &data::initial(0, shape.width, shape.depth, shape.hidden))?;
    let name = stride.map_or("flow.csv".into(), |s| format!("flow-{s}.csv"));
    let mut out = std::fs::File::create(dir.join(name))?;
    writeln!(out, "{}", flow::HEADER)?;
    for line in flow::rows(&mut engine, &split, adamw, &found)? {
        writeln!(out, "{line}")?;
    }
    Ok(())
}

/// `influence WIDTH DEPTH HIDDEN DIR SEED LR:WD:EPS A B RIVAL FROM TO`: on the checkpoints
/// `DIR/e*.bin` of epochs `FROM..=TO`, which training cells move the margin of `(A, B)` against
/// `RIVAL` (S7c of `task.md`, `drift::influence`). Writes `DIR/influence-A-B.csv`, a line per
/// pair of checkpoints, and `DIR/influence-A-B-cells.csv`, a line per training cell.
fn influence(args: &[String], variant: Variant) -> Result<()> {
    let [width, depth, hidden, dir, seed, trial, a, b, rival, from, to] = args else {
        return Err("usage: influence WIDTH DEPTH HIDDEN DIR SEED LR:WD:EPS A B RIVAL FROM TO".into());
    };
    let shape = Shape::parse(width, depth, hidden, variant)?;
    let (dir, adamw, split) = (Path::new(dir), adamw(trial)?, Split::new(seed.parse()?));
    let (a, b, rival, from, to): (u32, u32, usize, usize, usize) =
        (a.parse()?, b.parse()?, rival.parse()?, from.parse()?, to.parse()?);
    let p = data::P as u32;
    let label = a * (1..p).find(|i| b * i % p == 1).ok_or("b = 0")? % p;
    let states = checkpoints(dir, from, to)?
        .into_iter()
        .map(|(epoch, path)| Ok((epoch, State::load(&path)?)))
        .collect::<Result<Vec<_>>>()?;
    let cuda = Cuda::new()?;
    let mut engine = Engine::new(&cuda, shape, &data::initial(0, shape.width, shape.depth, shape.hidden))?;
    let (pairs, cells) = drift::influence(&mut engine, shape, (&split, adamw), &states, [a, b, label], rival)?;
    let (pair_header, cell_header) = drift::influence_headers(shape);
    for (name, header, lines) in [("", pair_header, pairs), ("-cells", cell_header, cells)] {
        let mut out = std::fs::File::create(dir.join(format!("influence-{a}-{b}{name}.csv")))?;
        writeln!(out, "{header}")?;
        for line in lines {
            writeln!(out, "{line}")?;
        }
    }
    Ok(())
}

/// `linear WIDTH DEPTH HIDDEN DIR SEED FROM TO...` (S7i of `task.md`, `lazy::row`): prints, for
/// each `TO`, how well the model linearized at `DIR/e{FROM}.bin` gives the logits of
/// `DIR/e{TO}.bin`, with central-difference steps `10⁻⁴` and `10⁻³` of `‖θ‖`.
fn linear(args: &[String], variant: Variant) -> Result<()> {
    let [width, depth, hidden, dir, seed, from, tos @ ..] = args else {
        return Err("usage: linear WIDTH DEPTH HIDDEN DIR SEED FROM TO...".into());
    };
    let shape = Shape::parse(width, depth, hidden, variant)?;
    let (dir, split, from) = (Path::new(dir), Split::new(seed.parse()?), from.parse::<usize>()?);
    let load = |epoch: usize| State::load(&dir.join(format!("e{epoch:05}.bin")));
    let start = load(from)?;
    let cuda = Cuda::new()?;
    let mut engine = Engine::new(&cuda, shape, &start.params)?;
    println!("{}", lazy::HEADER);
    for to in tos {
        let to = to.parse::<usize>()?;
        let end = load(to)?;
        for step in [1e-4, 1e-3] {
            println!("{}", lazy::row(&mut engine, &split, (from, to), (&start.params, &end.params), step)?);
        }
    }
    Ok(())
}

/// `units WIDTH DEPTH HIDDEN EARLY.bin LATE.bin A B` (S7l of `task.md`): the hidden units whose
/// pre-activation on `a / b` changes sign from `EARLY` to `LATE`, block after block, with both
/// values, in binary64.
fn units(args: &[String], variant: Variant) -> Result<()> {
    let [width, depth, hidden, early, late, a, b] = args else {
        return Err("usage: units WIDTH DEPTH HIDDEN EARLY.bin LATE.bin A B".into());
    };
    let shape = Shape::parse(width, depth, hidden, variant)?;
    let (a, b): (u32, u32) = (a.parse()?, b.parse()?);
    let load = |path: &str| -> Result<Vec<f64>> {
        Ok(State::load(Path::new(path))?.params.into_iter().map(f64::from).collect())
    };
    let (before, after) =
        (model::preactivations(&load(early)?, shape, a, b), model::preactivations(&load(late)?, shape, a, b));
    for (l, (x, y)) in before.iter().zip(&after).enumerate() {
        let flips: Vec<String> = (0..shape.hidden)
            .filter(|&k| (x[k] > 0.0) != (y[k] > 0.0))
            .map(|k| format!("{k}:{:.2}→{:.2}", x[k], y[k]))
            .collect();
        let scale = x.iter().map(|v| v.abs()).sum::<f64>() / x.len() as f64;
        println!("block {l}: mean |pre| {scale:.2}, flips {}", flips.join(" "));
    }
    Ok(())
}

/// `rest WIDTH DEPTH HIDDEN OUT.csv FILE.bin... [--cell A B RIVAL]` (S11 of `task.md`): the rest of
/// each checkpoint's logits split between its sources (`rest::sources`), one row per source in
/// `OUT.csv`, with its share, its power and its part of the margin of cell `(A, B)` against
/// `RIVAL`, and a summary with the rest's spectrum on the standard output.
fn rest(args: &[String], variant: Variant) -> Result<()> {
    let (args, cell) = match args {
        [rest @ .., flag, a, b, rival] if flag == "--cell" => (rest, Some((a.parse()?, b.parse()?, rival.parse()?))),
        _ => (args, None),
    };
    let [width, depth, hidden, out, files @ ..] = args else {
        return Err("usage: rest WIDTH DEPTH HIDDEN OUT.csv FILE.bin... [--cell A B RIVAL]".into());
    };
    let shape = Shape::parse(width, depth, hidden, variant)?;
    let mut out = std::fs::File::create(out)?;
    writeln!(out, "epoch,source,share,power,cell,column_share,other_share,cell_column,cell_other")?;
    for file in files {
        let file = Path::new(file);
        let epoch: usize =
            file.file_stem().and_then(|s| s.to_str()).and_then(|s| s.strip_prefix('e')).ok_or("e*.bin")?.parse()?;
        let w: Vec<f64> = State::load(file)?.params.into_iter().map(f64::from).collect();
        let report = rest::sources(&w, shape, cell);
        let (classes, top) = rest::spectrum(&report.rest);
        println!("e{epoch}: rest rms {:.3}, sources add up to within {:.1e}", report.mean_square.sqrt(), report.gap);
        for s in &report.sources {
            writeln!(
                out,
                "{epoch},{},{:.5},{:.5},{:.4},{:.5},{:.5},{:.4},{:.4}",
                s.name, s.share, s.power, s.cell, s.column_share, s.other_share, s.cell_column, s.cell_other
            )?;
            println!(
                "  {:24} share {:+.3} power {:.3} | column {:+.3} other {:+.3} | cell {:+.3}: column {:+.3} other {:+.3}",
                s.name, s.share, s.power, s.column_share, s.other_share, s.cell, s.cell_column, s.cell_other
            );
        }
        let top: Vec<String> = top.iter().map(|((a, b, q), p)| format!("({a},{b},{q}) {p:.3}")).collect();
        println!(
            "  spectrum: clock by label (cross-talk) {:.3}, by row {:.3}, by column {:.3}, other {:.3}, leak {:.1e}\n    {}",
            classes[0],
            classes[1],
            classes[2],
            classes[3],
            classes[4],
            top.join(", ")
        );
        // The clocks of each column, row and label, and their margins.
        let m = rest::Modulations::of(&report.rest);
        let p = m.powers();
        let (_, other_top) = rest::spectrum(&rest::other_of(&report.rest, &m));
        let other_top: Vec<String> = other_top.iter().map(|((a, b, q), p)| format!("({a},{b},{q}) {p:.3}")).collect();
        println!("  other part: {}", other_top.join(", "));
        let (_, log) = spectrum::discrete_log();
        let mut by_log = [0usize; data::P - 1];
        for q in 1..data::P {
            by_log[log[q]] = q;
        }
        for (name, (k, field)) in
            ["column b", "row a", "label a/b"].iter().zip([&m.column, &m.row, &m.label].iter().enumerate())
        {
            let margins = rest::clock_margins(&report.task, field);
            let mut order: Vec<usize> = (0..margins.len()).collect();
            order.sort_by(|&x, &y| margins[x].total_cmp(&margins[y]));
            let worst: Vec<String> = order[..4].iter().map(|&x| format!("{}: {:.2}", by_log[x], margins[x])).collect();
            println!(
                "  {name:9} share {:.3} | clock margins median {:.2}, at 1 {:.2}, least {}",
                p[k] / report.mean_square,
                margins[order[margins.len() / 2]],
                margins[0],
                worst.join(", ")
            );
        }
        if let Some((a, b, rival)) = cell {
            let label = a * (1..data::P).find(|i| b * i % data::P == 1).unwrap_or(0) % data::P;
            let d = (log[label] + data::P - 1 - log[rival]) % (data::P - 1);
            let by = m.at(log[a], log[b], d);
            println!("  cell ({a},{b}) {label} vs {rival}: column {:+.3} row {:+.3} label {:+.3}", by[0], by[1], by[2]);
        }
    }
    Ok(())
}

/// `decompose WIDTH DEPTH HIDDEN SEED OUT FILE.bin...` (S10 of `task.md`): the logits of each
/// checkpoint split into the task, bias, `a`, `b` and rest parts (`decompose`). It writes one row of
/// `decompose::HEADER` per checkpoint in `OUT.csv`, with the change since the previous file, and
/// the task part's character amplitudes and phases in `OUT-frequencies.csv`. The split of `SEED`
/// marks the held-out cells.
fn decompose(args: &[String], variant: Variant) -> Result<()> {
    let [width, depth, hidden, seed, out, files @ ..] = args else {
        return Err("usage: decompose WIDTH DEPTH HIDDEN SEED OUT FILE.bin...".into());
    };
    let shape = Shape::parse(width, depth, hidden, variant)?;
    let held = decompose::held_mask(&Split::new(seed.parse()?));
    let mut rows = std::fs::File::create(format!("{out}.csv"))?;
    writeln!(rows, "{}", decompose::HEADER)?;
    let mut frequencies = std::fs::File::create(format!("{out}-frequencies.csv"))?;
    let names: Vec<String> = (1..=48).map(|k| format!("amp{k}")).chain((1..=48).map(|k| format!("phase{k}"))).collect();
    writeln!(frequencies, "epoch,{}", names.join(","))?;
    let mut previous: Option<decompose::Reading> = None;
    for file in files {
        let file = Path::new(file);
        let epoch: usize =
            file.file_stem().and_then(|s| s.to_str()).and_then(|s| s.strip_prefix('e')).ok_or("e*.bin")?.parse()?;
        let reading = decompose::read(decompose::model_logits(&State::load(file)?.params, shape), &held);
        let (row, amplitudes, summary) = decompose::row(epoch, &reading, previous.as_ref(), &held);
        writeln!(rows, "{row}")?;
        writeln!(frequencies, "{amplitudes}")?;
        println!("{summary}");
        previous = Some(reading);
    }
    Ok(())
}

/// `characters WIDTH DEPTH HIDDEN OUT.csv FILE.bin...` (S9 of `task.md`): every pre-activation,
/// SiLU and write channel of each checkpoint read through products of characters, one row of
/// `characters::HEADER` each in `OUT.csv`, and a summary per block on the standard output. The
/// epoch is read from the file name `e*.bin`.
fn characters(args: &[String], variant: Variant) -> Result<()> {
    let [width, depth, hidden, out, files @ ..] = args else {
        return Err("usage: characters WIDTH DEPTH HIDDEN OUT.csv FILE.bin...".into());
    };
    let shape = Shape::parse(width, depth, hidden, variant)?;
    let mut out = std::fs::File::create(out)?;
    writeln!(out, "{}", characters::HEADER)?;
    for file in files {
        let file = Path::new(file);
        let epoch: usize =
            file.file_stem().and_then(|s| s.to_str()).and_then(|s| s.strip_prefix('e')).ok_or("e*.bin")?.parse()?;
        let (rows, summary) = characters::checkpoint(epoch, &State::load(file)?.params, shape);
        for row in rows {
            writeln!(out, "{row}")?;
        }
        summary.iter().for_each(|line| println!("{line}"));
    }
    Ok(())
}

/// `neurons WIDTH DEPTH HIDDEN OUT.csv FILE.bin...` (S14 of `task.md`): each unit of block 0 read
/// as a max-margin neuron of arXiv 2311.07568, one row of `neurons::HEADER` per unit and checkpoint
/// in `OUT.csv`, and a summary line per checkpoint.
fn neurons(args: &[String], variant: Variant) -> Result<()> {
    let [width, depth, hidden, out, files @ ..] = args else {
        return Err("usage: neurons WIDTH DEPTH HIDDEN OUT.csv FILE.bin...".into());
    };
    let shape = Shape::parse(width, depth, hidden, variant)?;
    if variant.input_norm {
        return Err("neurons reads mask 643, where block 0 reads x₀ itself".into());
    }
    let mut out = std::fs::File::create(out)?;
    writeln!(out, "{}", neurons::HEADER)?;
    for file in files {
        let file = Path::new(file);
        let epoch: usize =
            file.file_stem().and_then(|s| s.to_str()).and_then(|s| s.strip_prefix('e')).ok_or("e*.bin")?.parse()?;
        let (rows, summary) = neurons::checkpoint(epoch, &State::load(file)?.params, shape);
        for row in rows {
            writeln!(out, "{row}")?;
        }
        println!("{summary}");
    }
    Ok(())
}

/// `figures WIDTH DEPTH HIDDEN DIR OUT.json`: the data of the Field Notes article on Dirichlet
/// clocks from the `--hold` cohort in `DIR` (`figures::export`).
fn figures(args: &[String], variant: Variant) -> Result<()> {
    let [width, depth, hidden, dir, out] = args else {
        return Err("usage: figures WIDTH DEPTH HIDDEN DIR OUT.json".into());
    };
    if variant.input_norm {
        return Err("figures reads mask 643, where block 0 reads x₀ itself".into());
    }
    let shape = Shape::parse(width, depth, hidden, variant)?;
    std::fs::write(out, figures::export(shape, Path::new(dir))?)?;
    Ok(())
}

/// `explain WIDTH 1 HIDDEN OUT.csv SEED FILE.bin...`: the interventions of S15 of `task.md` on the
/// checkpoints of one seed (`explain::checkpoint`), all of them on the last file and the short list on
/// the others. The main frequencies are those of the last file.
fn explain(args: &[String], variant: Variant) -> Result<()> {
    let [width, depth, hidden, out, seed, files @ .., last] = args else {
        return Err("usage: explain WIDTH 1 HIDDEN OUT.csv SEED FILE.bin...".into());
    };
    let shape = Shape::parse(width, depth, hidden, variant)?;
    if shape.depth != 1 || variant.input_norm {
        return Err("explain reads one block under mask 643".into());
    }
    let seed: u32 = seed.parse()?;
    let main = explain::main_frequencies(&State::load(Path::new(last))?.params, shape);
    let mut out = std::io::BufWriter::new(std::fs::File::create(out)?);
    writeln!(out, "{}", explain::HEADER)?;
    for (place, file) in files.iter().chain([last]).enumerate() {
        let path = Path::new(file);
        let epoch: usize =
            path.file_stem().and_then(|s| s.to_str()).and_then(|s| s.strip_prefix('e')).ok_or("e*.bin")?.parse()?;
        let state = State::load(path)?;
        for row in explain::checkpoint((seed, epoch), &state.params, shape, &main, place == files.len()) {
            writeln!(out, "{row}")?;
        }
    }
    Ok(())
}

/// `waves WIDTH 1 HIDDEN OUT.csv FILE.bin...`: the strength of every multiplicative frequency in each
/// checkpoint (`waves::rows`, S16 of `task.md`). A run is named by the folder of its file.
fn waves(args: &[String], variant: Variant) -> Result<()> {
    let [width, depth, hidden, out, files @ ..] = args else {
        return Err("usage: waves WIDTH 1 HIDDEN OUT.csv FILE.bin...".into());
    };
    let shape = Shape::parse(width, depth, hidden, variant)?;
    if shape.depth != 1 || variant.input_norm {
        return Err("waves reads one block under mask 643".into());
    }
    let mut out = std::io::BufWriter::new(std::fs::File::create(out)?);
    writeln!(out, "{}", waves::HEADER)?;
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    for files in files.chunks(threads) {
        let read = |file: &String| -> Result<Vec<String>> {
            let path = Path::new(file);
            let epoch = path.file_stem().and_then(|name| name.to_str()).and_then(|name| name.strip_prefix('e'));
            let run = path.parent().and_then(Path::file_name).and_then(|name| name.to_str()).unwrap_or("");
            Ok(waves::rows(run, epoch.ok_or("e*.bin")?.parse()?, &State::load(path)?.params, shape))
        };
        let blocks: Vec<Result<Vec<String>>> = std::thread::scope(|scope| {
            let workers: Vec<_> = files.iter().map(|file| scope.spawn(move || read(file))).collect();
            workers.into_iter().map(|worker| worker.join().expect("a worker reads its file")).collect()
        });
        for block in blocks {
            for row in block? {
                writeln!(out, "{row}")?;
            }
        }
    }
    Ok(())
}

/// `memory` (`waves/memory.md`, `race_memory.rs`). NAME is a table: `division` (`a / b`), `shuffled`, `latin` (a random
/// Latin square), `mixed-K` or `mixture-K` (the first K trained cells keep `a / b` or the Latin square, the answers of
/// the others are shuffled).
/// - `table NAME SEED OUT [--cells COUNT]` writes the table for `train --table`;
/// - `prices OUT.csv STARTS SEED,... CELLS,... NAME...` what a unit pays on the trained cells of each table;
/// - `train WIDTH 1 HIDDEN OUT UPDATES KEPT,... SEED,... CELLS,... NAME [--every N] [--temperature T --after UPDATE]`
///   trains on the CPU, three runs at a time, scores after every N updates (25) and saves the states at the updates
///   KEPT; after UPDATE the loss is that of the logits over T;
/// - `follow WIDTH 1 HIDDEN OUT.csv FILE.bin... [--cells COUNT] [--table SEED]` the shared and the cells'
///   own part of the network and of its gradient; the seed of the split is read from the directory `*-sSEED-*`,
///   and `--table SEED` takes the answers of `table shuffled SEED`.
/// - `push WIDTH 1 HIDDEN FILE.bin... --cells COUNT [--temperature T]` how much the trained cells still push a state;
/// - `race CURVES.csv READINGS.csv...` the waves of each run of `train` when 99% of its trained cells are right.
fn memory(args: &[String], variant: Variant) -> Result<()> {
    let mut args = args.to_vec();
    let cells = take_count(&mut args, "--cells")?.unwrap_or(HALF).min(HALF);
    let table = take_count(&mut args, "--table")?.map(|seed| race_memory::shuffled(seed as u32));
    let between = take_count(&mut args, "--every")?.unwrap_or(25);
    let temperature = take_text(&mut args, "--temperature")?.map_or(Ok(1.0), |text| text.parse())?;
    let heat = (temperature, take_count(&mut args, "--after")?.unwrap_or(0));
    let split_of = |seed: u32, cells: usize, table: Option<&Vec<u32>>| {
        let mut split = Split::new(seed);
        split.train.truncate(cells);
        if let Some(table) = table {
            let relabel = |row: &mut data::Row| row[2] = table[row[0] as usize * (data::P - 1) + row[1] as usize - 1];
            split.train.iter_mut().chain(&mut split.heldout).for_each(relabel);
        }
        split
    };
    let list = |text: &str| text.split(',').map(str::parse::<usize>).collect::<std::result::Result<Vec<_>, _>>();
    match &args[..] {
        [command, name, seed, out] if command == "table" => {
            let answers = race_memory::table(name, seed.parse()?, cells)?.ok_or("a / b needs no file")?;
            let rows = answers.chunks(data::P - 1);
            let lines = rows.map(|row| row.iter().map(u32::to_string).collect::<Vec<_>>().join(" "));
            std::fs::write(out, lines.collect::<Vec<_>>().join("\n") + "\n")?;
        }
        [command, out, starts, seeds, counts, names @ ..] if command == "prices" => {
            let mut out = std::fs::File::create(out)?;
            writeln!(out, "{}", race_memory::PRICE_HEADER)?;
            for seed in list(seeds)? {
                let tables: Vec<_> =
                    names.iter().map(|name| race_memory::table(name, seed as u32, HALF)).collect::<Result<_>>()?;
                for cells in list(counts)? {
                    for (name, table) in names.iter().zip(&tables) {
                        let mut split = split_of(seed as u32, HALF, table.as_ref());
                        // Past the half, the first held-out cells too.
                        split.train.append(&mut split.heldout);
                        split.train.truncate(cells);
                        writeln!(out, "{}", race_memory::price_row(name, seed as u32, &split.train, starts.parse()?))?;
                    }
                }
            }
        }
        [command, width, depth, hidden, out, files @ ..] if command == "follow" => {
            let shape = Shape::parse(width, depth, hidden, variant)?;
            let mut out = std::fs::File::create(out)?;
            writeln!(out, "{}", race_memory::HEADER)?;
            for file in files {
                let path = Path::new(file);
                let name = |path: &Path| path.file_stem().and_then(|name| name.to_str()).unwrap_or("").to_string();
                let epoch: usize = name(path).strip_prefix('e').ok_or("e*.bin")?.parse()?;
                let run = path.parent().and_then(Path::file_name).and_then(|name| name.to_str()).unwrap_or("");
                let seed = run.split("-s").nth(1).and_then(|rest| rest.split('-').next()).ok_or("*-sSEED-*")?;
                let split = split_of(seed.parse()?, cells, table.as_ref());
                let reading = race_memory::follow(&State::load(path)?.params, shape, &split.train, &split.heldout);
                writeln!(out, "{}", reading.row(run, epoch, cells))?;
            }
        }
        [command, width, depth, hidden, out, updates, kept, seeds, counts, name] if command == "train" => {
            let shape = Shape::parse(width, depth, hidden, variant)?;
            let (out, kept, updates) = (Path::new(out), list(kept)?, updates.parse()?);
            std::fs::create_dir_all(out)?;
            let mut jobs = Vec::new();
            for seed in list(seeds)? {
                list(counts)?.into_iter().for_each(|cells| jobs.push((seed as u32, cells)));
            }
            let queue = std::sync::Mutex::new(jobs.into_iter());
            let file = std::sync::Mutex::new(std::fs::File::create(out.join("curves.csv"))?);
            writeln!(file.lock().expect("the file"), "{}", race_memory::CURVE_HEADER)?;
            let work = || -> Result<()> {
                while let Some((seed, cells)) = { queue.lock().expect("the queue").next() } {
                    let table = race_memory::table(name, seed, cells)?;
                    let split = split_of(seed, cells, table.as_ref());
                    let folder = out.join(format!("{name}-{cells}-s{seed}-"));
                    let adamw = adamw("0.001:0.01:1e-8")?;
                    let job = (&split, race_memory::Course { adamw, updates, between, heat });
                    let lines = race_memory::train((name, seed, shape), job, (&folder, &kept))?;
                    writeln!(file.lock().expect("the file"), "{}", lines.join("\n"))?;
                }
                Ok(())
            };
            std::thread::scope(|scope| -> Result<()> {
                let workers: Vec<_> = (0..3).map(|_| scope.spawn(work)).collect();
                workers.into_iter().try_for_each(|worker| worker.join().expect("a worker ends"))
            })?;
        }
        [command, width, depth, hidden, files @ ..] if command == "push" => {
            let shape = Shape::parse(width, depth, hidden, variant)?;
            println!("{}", race_memory::PUSH_HEADER);
            for file in files {
                let path = Path::new(file);
                let run = path.parent().and_then(Path::file_name).and_then(|name| name.to_str()).unwrap_or("");
                let seed = run.split("-s").nth(1).and_then(|rest| rest.split('-').next()).ok_or("*-sSEED-*")?;
                let split = split_of(seed.parse()?, cells, None);
                let state = State::load(path)?;
                let updates = state.step;
                let line = race_memory::push_left(state, shape, (&split.train, heat.0));
                println!("{run},{updates},{cells},{line}");
            }
        }
        [command, curves, readings @ ..] if command == "race" => {
            let readings = readings.iter().map(std::fs::read_to_string).collect::<std::io::Result<Vec<_>>>()?;
            println!("{}", race_memory::RACE_HEADER);
            race_memory::race(&std::fs::read_to_string(curves)?, &readings).iter().for_each(|line| println!("{line}"));
        }
        _ => return Err("usage: memory table | prices | train | follow | push | race, see main.rs".into()),
    }
    Ok(())
}

/// `timeline read WIDTH 1 HIDDEN OUT FOLDER...`: every frequency of every checkpoint of each run folder `...-sSEED-...`;
/// `timeline watch WIDTH 1 HIDDEN OUT SEEDS FINE EPOCHS LR:WD:EPS`: of runs trained here, after every update
/// of the first `FINE` epochs and after every epoch then.
/// `timeline switches WIDTH 1 HIDDEN OUT SEEDS EPOCHS LR:WD:EPS NUMERATOR DIVISOR GAIN [nudge SIZE | remove EPOCH
/// winners|half|losers RACES]` trains on the processor with `NUMERATOR` of `⟨r_a, r_q⟩`, `DIVISOR` of `⟨J r_b, r_q⟩` in
/// the logits and that gain; from weights nudged by a part `SIZE`, or with waves held at zero in the table from
/// `EPOCH` on, those that `RACES`, an `OUT` of the same seeds, names.
/// All three write `OUT-tones.csv` and `OUT-steps.csv`.
/// `timeline report OUT` and `timeline contest OUT` print the tables of `waves/timeline.md`;
/// `timeline curves FILE` gives the epochs of the time table from the curves of `train`;
/// `timeline compare EPOCH BASE OTHER...` puts other trainings of the same seeds beside `BASE`;
/// `timeline silence WIDTH 1 HIDDEN RACES EPOCHS FOLDER...` prints the forces with the winners' waves taken away.
fn timeline(args: &[String], variant: Variant) -> Result<()> {
    let [mode, rest @ ..] = args else {
        return Err("usage: timeline read|watch|switches|report ...".into());
    };
    let load = |out: &String| {
        race_timeline::load(Path::new(&format!("{out}-tones.csv")), Path::new(&format!("{out}-steps.csv")))
    };
    match (mode.as_str(), rest) {
        ("report", [out]) => return Ok(race_timeline::report::print(&load(out)?)),
        ("contest", [out]) => return Ok(race_timeline::contest::print(&load(out)?)),
        ("curves", [file]) => return Ok(race_timeline::contest::print_curves(&std::fs::read_to_string(file)?)),
        ("compare", [since, base, others @ ..]) => {
            let others = others.iter().map(|out| Ok((out.clone(), load(out)?))).collect::<Result<Vec<_>>>()?;
            return Ok(race_timeline::contest::compare(&load(base)?, &others, since.parse()?));
        }
        _ => {}
    }

    let [width, depth, hidden, out, rest @ ..] = rest else {
        return Err("usage: timeline read|watch|switches WIDTH 1 HIDDEN OUT ...".into());
    };
    let shape = Shape::parse(width, depth, hidden, variant)?;
    if shape.depth != 1 || variant.input_norm {
        return Err("timeline reads one block under mask 643".into());
    }
    if let ("silence", [epochs, folders @ ..]) = (mode.as_str(), rest) {
        let races = load(out)?;
        let mut all = Vec::new();
        for epoch in epochs.split(',') {
            let epoch: usize = epoch.parse()?;
            let queue = std::sync::Mutex::new(folders.iter());
            let found = std::sync::Mutex::new(Vec::new());
            std::thread::scope(|scope| -> Result<()> {
                let work = || -> Result<()> {
                    loop {
                        let Some(folder) = queue.lock().expect("no worker panics").next() else { return Ok(()) };
                        let seed = folder.rsplit("-s").next().and_then(|text| text.split('-').next());
                        let seed = seed.ok_or("...-sSEED-...")?;
                        let race = races.iter().find(|race| race.run == seed).ok_or("the race was not read")?;
                        let state = State::load(&Path::new(folder).join(format!("e{epoch:05}.bin")))?;
                        let split = Split::new(seed.parse()?);
                        let silenced = race_timeline::silence(&state.params, shape, &split, race, epoch)?;
                        found.lock().expect("no worker panics").push((race.clone(), silenced));
                    }
                };
                let workers: Vec<_> = (0..3).map(|_| scope.spawn(work)).collect();
                workers.into_iter().try_for_each(|worker| worker.join().expect("a worker reads its runs"))
            })?;
            all.push((epoch, found.into_inner().expect("no worker panics")));
        }
        race_timeline::contest::print_silence(&all);
        return Ok(());
    }

    let open = |name: &str, header: &str| -> Result<std::io::BufWriter<std::fs::File>> {
        let mut file = std::io::BufWriter::new(std::fs::File::create(format!("{out}-{name}.csv"))?);
        writeln!(file, "{header}")?;
        Ok(file)
    };
    let (mut tones, mut steps) = (open("tones", race_timeline::TONES)?, open("steps", race_timeline::STEPS)?);
    match (mode.as_str(), rest) {
        ("read", folders) => {
            for folders in folders.chunks(3) {
                let races: Vec<Result<race_timeline::Race>> = std::thread::scope(|scope| {
                    let workers: Vec<_> = folders
                        .iter()
                        .map(|folder| {
                            scope.spawn(move || {
                                let seed = folder.rsplit("-s").next().and_then(|text| text.split('-').next());
                                race_timeline::checkpoints(
                                    Path::new(folder),
                                    seed.ok_or("...-sSEED-...")?.parse()?,
                                    shape,
                                )
                            })
                        })
                        .collect();
                    workers.into_iter().map(|worker| worker.join().expect("a worker reads its run")).collect()
                });
                for race in races {
                    race_timeline::write(&race?, &mut tones, &mut steps)?;
                }
            }
        }
        ("watch", [seeds, fine, epochs, trial]) => {
            let (adamw, cuda) = (adamw(trial)?, Cuda::new()?);
            for seed in seeds.split(',') {
                let seed = seed.parse()?;
                let weights = data::initial(seed, shape.width, 1, shape.hidden);
                let mut engine = Engine::new(&cuda, shape, &weights)?;
                let times = (fine.parse()?, epochs.parse()?);
                race_timeline::write(
                    &race_timeline::watch(&mut engine, shape, seed, adamw, times)?,
                    &mut tones,
                    &mut steps,
                )?;
            }
        }
        ("switches", [seeds, epochs, trial, numerator, divisor, gain, meddling @ ..]) => {
            use race_timeline::Meddling;
            let (adamw, epochs) = (adamw(trial)?, epochs.parse()?);
            let (numerator, divisor, gain) = (numerator.parse()?, divisor.parse()?, gain.parse()?);
            let switches = race_timeline::Switches { numerator, divisor, gain };
            let seeds: Vec<u32> = seeds.split(',').map(str::parse).collect::<std::result::Result<_, _>>()?;
            let meddling: Box<dyn Fn(u32) -> Result<Meddling>> = match meddling {
                [] => Box::new(|_| Ok(Meddling::Nothing)),
                [name, size] if name == "nudge" => {
                    let size = size.parse()?;
                    Box::new(move |_| Ok(Meddling::Nudge(size)))
                }
                [name, epoch, which, races] if name == "remove" => {
                    let (races, epoch, which) = (load(races)?, epoch.parse()?, which.clone());
                    Box::new(move |seed| {
                        let race = races.iter().find(|race| race.run == seed.to_string());
                        let race = race.ok_or("the race of the seed was not read")?;
                        Ok(Meddling::Removal(epoch, race_timeline::chosen(race, epoch, &which)?))
                    })
                }
                _ => return Err("nudge SIZE or remove EPOCH winners|half|losers RACES".into()),
            };
            for seeds in seeds.chunks(3) {
                let runs = seeds.iter().map(|&seed| Ok((seed, meddling(seed)?))).collect::<Result<Vec<_>>>()?;
                let races: Vec<_> = std::thread::scope(|scope| {
                    let train = |(seed, meddling): &(u32, Meddling)| {
                        race_timeline::train_with(*seed, shape, adamw, epochs, (switches, meddling))
                    };
                    let workers: Vec<_> = runs.iter().map(|run| scope.spawn(move || train(run))).collect();
                    workers.into_iter().map(|worker| worker.join().expect("a worker trains its seed")).collect()
                });
                for race in &races {
                    race_timeline::write(race, &mut tones, &mut steps)?;
                }
            }
        }
        _ => return Err("usage: timeline watch WIDTH 1 HIDDEN OUT SEEDS FINE EPOCHS LR:WD:EPS".into()),
    }
    Ok(())
}

/// `count WIDTH 1 HIDDEN OUT.csv FILE.bin...`: the number of waves of each checkpoint
/// (`race_count::HEADER`), in the order of the files. `count-theory` and `count-standing`: what `race_count` foretells, before
/// any network is read. `count-start WIDTH 1 HIDDEN SEED TABLE UP DOWN OUT.bin`: the initial weights of
/// `SEED` with the table, `Up` and `Down` times these factors. `count-race WIDTH 1 HIDDEN SHARPNESS
/// FILE.bin...`: the race of `race_count::Race` run on from each checkpoint's clock, for three
/// exponents, and for 2/3 with the same push on every wave. `count-continue WIDTH 1 HIDDEN OUT.csv FOLDER TRIAL SEEDS
/// FROM EPOCHS ARM...`: twins of the networks of `FOLDER` that part at the epoch `FROM` (`race_continue::Arm`), read at
/// each of `EPOCHS`; `count-arms FILE.csv...`: its tables. See `waves/count.md`.
fn count(args: &[String], variant: Variant) -> Result<()> {
    match args {
        [name] if name == "count-theory" => {
            let targets = [1.0, 0.1, 0.01, 0.001];
            println!(
                "m waves of random frequencies, equal amplitudes: least gap, and the scale needed for a loss of {targets:?}, median and (least) over the sets"
            );
            for waves in (1..=16).chain([20, 24, 32, 48]) {
                let (gap, scales) = race_count::arithmetic(waves, 1001, &targets);
                let scales: Vec<String> =
                    scales.iter().map(|[median, least]| format!("{median:.1} ({least:.1})")).collect();
                println!("{waves:3} {gap:.4} {}", scales.join(" "));
            }
            println!(
                "the race, set at W = H = 128: effective number of waves (10%, median, 90%) and waves above 5%, at each loss"
            );
            let sizes = [32, 64, 128, 256, 512];
            let networks = sizes.iter().map(|&hidden| (128, hidden, 1.0));
            let networks = networks.chain(sizes.iter().map(|&width| (width, 128, 1.0)));
            let networks = networks.chain([(64, 64, 1.0), (256, 256, 1.0)]);
            for (width, hidden, factor) in networks.chain([0.5, 2.0].map(|factor| (128, 128, factor))) {
                let race = race_count::Race::calibrated(width, hidden, factor);
                let runs: Vec<_> = std::thread::scope(|scope| {
                    let targets = &targets;
                    let run =
                        |part: u64| move || (0..17).map(|seed| race.run(3 * seed + part, targets)).collect::<Vec<_>>();
                    let workers: Vec<_> = (0..3).map(|part| scope.spawn(run(part))).collect();
                    workers.into_iter().flat_map(|worker| worker.join().expect("a race ends")).collect()
                });
                print!(
                    "W {width:3} H {hidden:3} up x{factor}: B {:.1} start {:.2} spread {:.3} |",
                    race.bound, race.start, race.spread
                );
                for place in 0..targets.len() {
                    let reached: Vec<&Vec<f64>> =
                        runs.iter().filter_map(|run| run.get(place)).map(|finish| &finish.scales).collect();
                    if reached.len() < 26 {
                        print!(" {} of 51 |", reached.len());
                        continue;
                    }
                    let [low, median, high] =
                        race_count::middle(reached.iter().map(|scales| race_count::effective(scales)).collect());
                    let above = race_count::middle(
                        reached.iter().map(|scales| race_count::above(scales, 0.05) as f64).collect(),
                    )[1];
                    print!(" {low:.1} {median:.1} {high:.1} ({above}) |");
                }
                println!();
            }
            Ok(())
        }
        [name] if name == "count-standing" => {
            println!(
                "the waves that stand side by side at a fixed sum of amplitudes, exponents 1/3, 2/3 and 1, 15 draws each"
            );
            for total in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 14.0, 17.0, 20.0, 30.0, 40.0] {
                print!("{total:4}");
                for exponent in [1.0 / 3.0, 2.0 / 3.0, 1.0] {
                    let race = race_count::Race { exponent, ..race_count::Race::calibrated(128, 128, 1.0) };
                    let counts: Vec<f64> = std::thread::scope(|scope| {
                        let run = |part: u64| {
                            move || {
                                (0..5)
                                    .map(|seed| race_count::effective(&race.standing(3 * seed + part, total)))
                                    .collect::<Vec<_>>()
                            }
                        };
                        let workers: Vec<_> = (0..3).map(|part| scope.spawn(run(part))).collect();
                        workers.into_iter().flat_map(|worker| worker.join().expect("a race ends")).collect()
                    });
                    let [low, median, high] = race_count::middle(counts);
                    print!(" | {low:.1} {median:.1} {high:.1}");
                }
                println!();
            }
            Ok(())
        }
        [name, width, depth, hidden, sharpness, files @ ..] if name == "count-race" => {
            let shape = Shape::parse(width, depth, hidden, variant)?;
            let sharpness: f64 = sharpness.parse()?;
            let targets = [1.0, 0.1, 0.01, 0.001];
            println!(
                "exponent,file,start_effective,start_sum,effective_1,above_1,effective_0.1,above_0.1,effective_0.01,above_0.01,effective_0.001,above_0.001"
            );
            for file in files {
                let clock = race_count::read(&State::load(Path::new(file))?.params, shape).clock;
                let sum: f64 = clock.iter().filter(|&&scale| scale > 0.0).sum();
                let sixth = 2.0 / 3.0;
                for (name, exponent, level) in
                    [("1/3", 0.5 * sixth, false), ("2/3", sixth, false), ("1", 1.0, false), ("2/3 level", sixth, true)]
                {
                    let race =
                        race_count::Race { exponent, level, ..race_count::Race::of(shape.width, shape.hidden, 1.0) };
                    let ends: Vec<String> = race
                        .follow(&clock, sharpness, &targets)
                        .iter()
                        .map(|end| {
                            format!(
                                "{:.2},{}",
                                race_count::effective(&end.scales),
                                race_count::above(&end.scales, 0.05)
                            )
                        })
                        .collect();
                    println!("{name},{file},{:.2},{sum:.3},{}", race_count::effective(&clock), ends.join(","));
                }
            }
            Ok(())
        }
        [name, width, depth, hidden, seed, table, up, down, out] if name == "count-start" => {
            let shape = Shape::parse(width, depth, hidden, variant)?;
            let factors: [f32; 3] = [table.parse()?, up.parse()?, down.parse()?];
            let mut params = data::initial(seed.parse()?, shape.width, shape.depth, shape.hidden);
            for (place, value) in params.iter_mut().enumerate() {
                *value *= factors[usize::from(place >= shape.up(0)) + usize::from(place >= shape.down(0))];
            }
            let zeros = vec![0.0; params.len()];
            State { moments: zeros.clone(), variances: zeros, maxima: Vec::new(), step: 0, params }.save(Path::new(out))
        }
        [name, width, depth, hidden, out, files @ ..] if name == "count" => {
            let shape = Shape::parse(width, depth, hidden, variant)?;
            if shape.depth != 1 || variant.input_norm {
                return Err("count reads one block under mask 643".into());
            }
            let mut out = std::io::BufWriter::new(std::fs::File::create(out)?);
            writeln!(out, "{}", race_count::HEADER)?;
            let read = |file: &String| -> Result<String> {
                let path = Path::new(file);
                let epoch = path.file_stem().and_then(|name| name.to_str()).and_then(|name| name.strip_prefix('e'));
                let run = path.parent().and_then(Path::file_name).and_then(|name| name.to_str()).unwrap_or("");
                let reading = race_count::read(&State::load(path)?.params, shape);
                Ok(reading.row(run, epoch.ok_or("e*.bin")?.parse()?))
            };
            for files in files.chunks(3) {
                let rows: Vec<Result<String>> = std::thread::scope(|scope| {
                    let workers: Vec<_> = files.iter().map(|file| scope.spawn(|| read(file))).collect();
                    workers.into_iter().map(|worker| worker.join().expect("a worker reads its file")).collect()
                });
                for row in rows {
                    writeln!(out, "{}", row?)?;
                }
            }
            Ok(())
        }
        [name, width, depth, hidden, out, folder, trial, seeds, from, epochs, arms @ ..]
            if name == "count-continue" =>
        {
            let shape = Shape::parse(width, depth, hidden, variant)?;
            let (from, adamw): (usize, _) = (from.parse()?, adamw(trial)?);
            let list = |text: &str| -> Result<Vec<u32>> {
                Ok(text.split(',').map(str::parse).collect::<std::result::Result<_, _>>()?)
            };
            let epochs: Vec<usize> = list(epochs)?.into_iter().map(|epoch| epoch as usize).collect();
            let mut out = std::fs::File::create(out)?;
            writeln!(out, "{}", race_continue::HEADER)?;
            let cuda = Cuda::new()?;
            let mut engine = Engine::new(&cuda, shape, &data::initial(0, shape.width, shape.depth, shape.hidden))?;
            // The card trains the next arm while three threads read the waves of the last ones.
            type Job<'a> = (u32, &'a String, usize, std::sync::Arc<Vec<f32>>, State, Vec<f64>);
            let (jobs, queue) = std::sync::mpsc::sync_channel::<Job>(12);
            let (queue, out) = (std::sync::Mutex::new(queue), std::sync::Mutex::new(out));
            std::thread::scope(|scope| -> Result<()> {
                for _ in 0..3 {
                    scope.spawn(|| {
                        loop {
                            let job = queue.lock().expect("no reader fails").recv();
                            let Ok((seed, name, epoch, first, state, push)) = job else { break };
                            let arm = name.parse().expect("parsed before");
                            let both = (&first[..], &state);
                            let rows = race_continue::rows((seed, from, name), arm, epoch, both, &push, shape);
                            out.lock().expect("no reader fails").write_all(rows.as_bytes()).expect("the disk has room");
                        }
                    });
                }
                let jobs = jobs;
                for seed in list(seeds)? {
                    let file = format!(
                        "{folder}/bounded-6-w{width}-d{depth}-h{hidden}-s{seed}-{}/e{from:05}.bin",
                        trial.replace(':', "_")
                    );
                    let state = State::load(Path::new(&file))?;
                    for name in arms {
                        let mut first = None;
                        let read = |epoch, state: State, push| {
                            let first = first.get_or_insert_with(|| std::sync::Arc::new(state.params.clone())).clone();
                            jobs.send((seed, name, epoch, first, state, push)).map_err(|_| "the readers stopped".into())
                        };
                        race_continue::run(
                            &mut engine,
                            shape,
                            (seed, from, &state),
                            (name.parse()?, adamw),
                            &epochs,
                            read,
                        )?;
                    }
                }
                Ok(())
            })
        }
        [name, files @ ..] if name == "count-arms" => {
            let texts = files.iter().map(std::fs::read_to_string).collect::<std::io::Result<Vec<_>>>()?;
            let all = race_continue::fields(&texts)?;
            for table in [
                race_continue::lead_table(&all),
                race_continue::settled_table(&all),
                race_continue::place_table(&all),
                race_continue::twin_table(&all),
                race_continue::spread_table(&all, Shape::parse("128", "1", "128", variant)?),
                race_continue::speed_table(&all),
                race_continue::late_table(&all),
                race_continue::offset_table(&all),
            ] {
                println!("{}\n", table.join("\n"));
            }
            Ok(())
        }
        _ => Err("usage: count WIDTH 1 HIDDEN OUT.csv FILE.bin... | count-theory | \
                  count-start WIDTH 1 HIDDEN SEED TABLE UP DOWN OUT.bin"
            .into()),
    }
}
/// `census WAVES.csv CURVES.csv EPOCH`: which frequencies win at `EPOCH`, how many and with whom, over the
/// networks of a file of `waves` and the curves of their training (`waves/census.md`).
/// `census pressure WIDTH 1 HIDDEN OUT.csv FILE.bin...`: the pull of the loss on every frequency.
/// `census interplay WAVES.csv PRESSURE.csv`: whether that pull says which waves grow.
/// `census group-table FILE`: the table of `Z/2 × Z/48` for `train --table`; `census group WIDTH 1 HIDDEN FILE.bin...`:
/// the characters of that group which win in each checkpoint.
/// `census plant WIDTH 1 HIDDEN DIR FROM TO`: the starts of three arms with planted waves for the seeds `FROM..=TO`.
/// `census flow WAVES.csv PRESSURE.csv FROM TO`: the flow of the 48 heights from epoch `FROM` to `TO`.
/// `census planted DIR`: what those networks did; `census checks WAVES.csv PRESSURE.csv`: the checks of the review.
/// `census units`: how often one unit alone would end at 48 (`race_census::unit_race`).
fn census(args: &[String], variant: Variant) -> Result<()> {
    match args {
        [mode, width, depth, hidden, out, files @ ..] if mode == "pressure" => {
            let shape = Shape::parse(width, depth, hidden, variant)?;
            let mut out = std::io::BufWriter::new(std::fs::File::create(out)?);
            writeln!(out, "{}", race_census::PRESSURE_HEADER)?;
            for files in files.chunks(3) {
                let blocks: Vec<Result<Vec<String>>> = std::thread::scope(|scope| {
                    let read = |file| scope.spawn(move || race_census::pressure_rows(Path::new(file), shape));
                    let workers: Vec<_> = files.iter().map(read).collect();
                    workers.into_iter().map(|worker| worker.join().expect("a worker reads its file")).collect()
                });
                for block in blocks {
                    for row in block? {
                        writeln!(out, "{row}")?;
                    }
                }
            }
        }
        [mode, width, depth, hidden, folder, from, to] if mode == "plant" => {
            let seeds: Vec<u32> = (from.parse()?..=to.parse()?).collect();
            race_census::planted::write_starts(Shape::parse(width, depth, hidden, variant)?, Path::new(folder), &seeds)?;
        }
        [mode, file] if mode == "group-table" => std::fs::write(file, race_census::group_table())?,
        [mode, width, depth, hidden, files @ ..] if mode == "group" => {
            let shape = Shape::parse(width, depth, hidden, variant)?;
            println!("file,winners,real winners,the winners (m n)");
            for file in files {
                let winners = race_census::group_winners(&State::load(Path::new(file))?.params, shape);
                let real = winners.iter().filter(|winner| winner.1 % 24 == 0).count();
                let list: Vec<String> = winners.iter().map(|(m, n)| format!("{m} {n}")).collect();
                println!("{file},{},{real},{}", winners.len(), list.join(";"));
            }
        }
        [mode] if mode == "units" => {
            let odds = race_census::unit_race(60_000, &mut data::Random(1));
            println!("odds of 48 against another frequency in one unit: {odds:.2}");
        }
        [mode, waves, pressure, from, to] if mode == "flow" => {
            print!("{}", race_census::flows(waves, pressure, from.parse()?, to.parse()?)?)
        }
        [mode, waves, pressure] if mode == "checks" => print!("{}", race_census::checks::report(waves, pressure)?),
        [mode, folder] if mode == "planted" => print!("{}", race_census::planted::report(folder)?),
        [mode, waves, pressure] if mode == "interplay" => print!("{}", race_census::interplay(waves, pressure)?),
        [waves, curves, epoch] => print!("{}", race_census::report(waves, curves, epoch.parse()?)?),
        _ => return Err("usage: census WAVES.csv CURVES.csv EPOCH, or census pressure|interplay|checks|flow|units|group-table|group|plant|planted ...".into()),
    }
    Ok(())
}

/// `readout WIDTH DIR`: for each checkpoint `DIR/e*.bin`, the geometry of the readout rows of the
/// units in `DIR/readout.csv` (S7 of `task.md`): `d_Δ` for `Δ = 1..48` and `p_k` for `k = 0..48`,
/// `p_k` with its conjugate `96 − k` added (`spectrum::readout_geometry`).
fn readout(args: &[String]) -> Result<()> {
    let [width, dir] = args else {
        return Err("usage: readout WIDTH DIR".into());
    };
    let (width, dir): (usize, _) = (width.parse()?, Path::new(dir));
    let mut files: Vec<_> = std::fs::read_dir(dir)?
        .map(|e| e.map(|e| e.path()))
        .collect::<std::result::Result<Vec<_>, _>>()?
        .into_iter()
        .filter(|p| p.extension().is_some_and(|x| x == "bin"))
        .collect();
    files.sort();
    let mut out = std::fs::File::create(dir.join("readout.csv"))?;
    let names: Vec<String> = (1..=48).map(|d| format!("d{d}")).chain((0..=48).map(|k| format!("p{k}"))).collect();
    writeln!(out, "epoch,{}", names.join(","))?;
    for file in files {
        let epoch: usize =
            file.file_stem().and_then(|s| s.to_str()).and_then(|s| s.strip_prefix('e')).ok_or("e*.bin")?.parse()?;
        let table = probe::normalized_table(&State::load(&file)?.params, width);
        let (d, p) = spectrum::readout_geometry(&table, width);
        let folded = (0..=48).map(|k| if k == 0 || k == 48 { p[k] } else { p[k] + p[96 - k] });
        let fields: Vec<String> = d[1..=48].iter().copied().chain(folded).map(|x| format!("{x:.5}")).collect();
        writeln!(out, "{epoch},{}", fields.join(","))?;
    }
    Ok(())
}

/// `edge DIR`: for each window of `edge::WINDOW` consecutive deltas between the checkpoints
/// `DIR/e*.bin`, one row of `edge::HEADER` in `DIR/edge.csv` (S4 of `task.md`).
fn edge(args: &[String]) -> Result<()> {
    let [dir] = args else {
        return Err("usage: edge DIR".into());
    };
    let dir = Path::new(dir);
    let mut files: Vec<_> = std::fs::read_dir(dir)?
        .map(|e| e.map(|e| e.path()))
        .collect::<std::result::Result<Vec<_>, _>>()?
        .into_iter()
        .filter(|p| p.extension().is_some_and(|x| x == "bin"))
        .collect();
    files.sort();
    let mut out = std::fs::File::create(dir.join("edge.csv"))?;
    writeln!(out, "{}", edge::HEADER)?;
    let (mut previous, mut deltas): (Option<Vec<f64>>, Vec<Vec<f64>>) = (None, Vec::new());
    for file in files {
        let epoch: usize =
            file.file_stem().and_then(|s| s.to_str()).and_then(|s| s.strip_prefix('e')).ok_or("e*.bin")?.parse()?;
        let params: Vec<f64> = State::load(&file)?.params.into_iter().map(f64::from).collect();
        if let Some(p) = previous {
            deltas.push(params.iter().zip(&p).map(|(a, b)| a - b).collect());
            if deltas.len() > edge::WINDOW {
                deltas.remove(0);
            }
            if deltas.len() == edge::WINDOW {
                writeln!(out, "{}", edge::row(epoch, &deltas))?;
            }
        }
        previous = Some(params);
    }
    Ok(())
}

/// Takes `--mask 643|647` out of `args`: whether `Up` reads the normalized state (647). Without the
/// option the mask is 643.
fn take_mask(args: &mut Vec<String>) -> Result<bool> {
    let Some(i) = args.iter().position(|a| a == "--mask") else {
        return Ok(false);
    };
    let mask = args.get(i + 1).cloned().ok_or("--mask needs 643 or 647")?;
    args.drain(i..i + 2);
    match mask.as_str() {
        "643" => Ok(false),
        "647" => Ok(true),
        _ => Err(format!("mask {mask}: the masks are 643 and 647").into()),
    }
}

/// Takes `--bound C` out of `args`: the bound of bounded-silu, or `None`, SiLU, without the option.
fn take_bound(args: &mut Vec<String>) -> Result<Option<f64>> {
    let Some(place) = args.iter().position(|argument| argument == "--bound") else {
        return Ok(None);
    };
    let bound: f64 = args.get(place + 1).ok_or("--bound needs a number")?.parse()?;
    args.drain(place..place + 2);
    if bound > 0.0 && bound.is_finite() { Ok(Some(bound)) } else { Err("--bound needs a positive number".into()) }
}

/// Strip `FLAG TEXT` from `args`: `Some(TEXT)`, or `None` without the flag.
fn take_text(args: &mut Vec<String>, flag: &str) -> Result<Option<String>> {
    let Some(place) = args.iter().position(|argument| argument == flag) else {
        return Ok(None);
    };
    let text = args.get(place + 1).cloned().ok_or_else(|| format!("{flag} needs a value"))?;
    args.drain(place..place + 2);
    Ok(Some(text))
}

/// Strip `FLAG N` from `args`: `Some(N)`, or `None` without the flag.
fn take_count(args: &mut Vec<String>, flag: &str) -> Result<Option<usize>> {
    let Some(i) = args.iter().position(|a| a == flag) else {
        return Ok(None);
    };
    let count = args.get(i + 1).ok_or(format!("{flag} needs a count"))?.parse()?;
    args.drain(i..i + 2);
    Ok(Some(count))
}

fn main() -> Result<()> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let variant = Variant { input_norm: take_mask(&mut args)?, bound: take_bound(&mut args)? };
    if args.first().is_some_and(|c| c == "attribute") {
        return attribute(&args[1..], variant);
    }
    if args.first().is_some_and(|c| c == "units") {
        return units(&args[1..], variant);
    }
    if args.first().is_some_and(|c| c == "linear") {
        return linear(&args[1..], variant);
    }
    if args.first().is_some_and(|c| c == "resume") {
        let every = take_count(&mut args, "--save")?.unwrap_or(25);
        return resume(&args[1..], variant, every);
    }
    if args.first().is_some_and(|c| c == "average") {
        return average(&args[1..], variant);
    }
    if args.first().is_some_and(|c| c == "flow") {
        return flow(&args[1..], variant);
    }
    if args.first().is_some_and(|c| c == "influence") {
        return influence(&args[1..], variant);
    }
    if args.first().is_some_and(|c| c == "rest") {
        return rest(&args[1..], variant);
    }
    if args.first().is_some_and(|c| c == "decompose") {
        return decompose(&args[1..], variant);
    }
    if args.first().is_some_and(|c| c == "characters") {
        return characters(&args[1..], variant);
    }
    if args.first().is_some_and(|c| c == "neurons") {
        return neurons(&args[1..], variant);
    }
    if args.first().is_some_and(|c| c == "explain") {
        return explain(&args[1..], variant);
    }
    if args.first().is_some_and(|c| c == "causes") {
        return race_causes::command(&args[1..]);
    }
    if args.first().is_some_and(|c| c == "sensitivity") {
        return race_sensitivity::command(&args[1..]);
    }
    if args.first().is_some_and(|c| c == "fit") {
        return race_fit::command(&args[1..]);
    }
    if args.first().is_some_and(|c| c == "race-prediction") {
        return race_prediction::command(&args[1..], variant);
    }
    if args.first().is_some_and(|c| c == "ideal") {
        return race_ideal::command(&args[1..]);
    }
    if args.first().is_some_and(|c| c == "waves") {
        return waves(&args[1..], variant);
    }
    if args.first().is_some_and(|c| c == "symmetry") {
        return race_symmetry::command(&args[1..], variant);
    }
    if args.first().is_some_and(|c| c == "equations") {
        return race_equations::command(&args[1..], variant);
    }
    if let Some(cmd @ ("planting" | "planting-odds" | "planting-causes" | "planting-sets")) =
        args.first().map(String::as_str)
    {
        return race_planting::command(cmd, &args[1..], variant);
    }
    if args.first().is_some_and(|c| c == "groups") {
        return race_groups::command(&args[1..], variant);
    }
    if args.first().is_some_and(|c| c == "memory") {
        return memory(&args[1..], variant);
    }
    if args.first().is_some_and(|c| c == "timeline") {
        return timeline(&args[1..], variant);
    }
    if args.first().is_some_and(|c| c.starts_with("count")) {
        return count(&args, variant);
    }
    if args.first().is_some_and(|c| c == "census") {
        return census(&args[1..], variant);
    }
    if args.first().is_some_and(|c| c == "readout") {
        return readout(&args[1..]);
    }
    if args.first().is_some_and(|c| c == "figures") {
        return figures(&args[1..], variant);
    }
    if args.first().is_some_and(|c| c == "edge") {
        return edge(&args[1..]);
    }
    if let Some(cmd @ ("metrics" | "spectra" | "drift" | "rivals" | "margins" | "velocity")) =
        args.first().map(String::as_str)
    {
        return measure(cmd, &args[1..], variant);
    }
    let usage = "usage: train WIDTH DEPTH HIDDEN OUT SEEDS EPOCHS LR:WD[:EPS]... [--save EVERY] [--hold EPOCHS] [--save-at EPOCH,...] [--cells COUNT] [--start FILE.bin (SEED in its name stands for the seed)] [--table FILE] [--mask 643|647] [--bound C]; a seed is S or WEIGHTS/SPLIT/BATCHES";
    let when = match (take_count(&mut args, "--save")?, take_text(&mut args, "--save-at")?) {
        (Some(count), None) => Some(When::Every(count)),
        (None, Some(list)) => Some(When::At(list.split(',').map(str::parse).collect::<std::result::Result<_, _>>()?)),
        (None, None) => None,
        _ => return Err("--save and --save-at exclude each other".into()),
    };
    let first = take_text(&mut args, "--start")?;
    let table = match take_text(&mut args, "--table")? {
        Some(file) => {
            let text = std::fs::read_to_string(file)?;
            let answers: Vec<u32> = text.split_whitespace().map(str::parse).collect::<std::result::Result<_, _>>()?;
            if answers.len() != data::P * (data::P - 1) || answers.iter().any(|&answer| answer as usize >= data::P) {
                return Err("--table needs 97 rows of 96 answers below 97".into());
            }
            Some(answers)
        }
        None => None,
    };
    let hold = take_count(&mut args, "--hold")?;
    let cells = take_count(&mut args, "--cells")?.unwrap_or(HALF).min(HALF);
    let [cmd, width, depth, hidden, out, seeds, epochs, trials @ ..] = &args[..] else {
        return Err(usage.into());
    };
    if cmd != "train" || trials.is_empty() {
        return Err(usage.into());
    }
    let shape = Shape::parse(width, depth, hidden, variant)?;
    let epochs: usize = epochs.parse()?;
    let seeds: Vec<Seeds> = seeds.split(',').map(str::parse).collect::<Result<_>>()?;
    let start = |seed: &Seeds| -> Result<Start> {
        let load = |file: &String| State::load(Path::new(&file.replace("SEED", &seed.to_string())));
        let weights = first.as_ref().map(load).transpose()?.map(|state| state.params);
        if weights.as_ref().is_some_and(|weights| weights.len() != shape.parameters()) {
            return Err("--start holds the weights of another shape".into());
        }
        Ok(Start { weights, table: table.clone() })
    };
    let out = Path::new(out);
    std::fs::create_dir_all(out)?;
    // Runs of mask 643 keep the names they had before mask 647.
    let prefix = if variant.input_norm { "m647-" } else { "" };
    let activation = variant.bound.map_or(String::new(), |bound| format!("bounded-{bound}-"));
    let name = format!("{prefix}{activation}w{}-d{}-h{}", shape.width, shape.depth, shape.hidden);
    let open = |file: String, header: &str| -> Result<std::fs::File> {
        let path = out.join(file);
        let fresh = !path.exists();
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
        if fresh {
            writeln!(f, "{header}")?;
        }
        Ok(f)
    };
    let mut curve = std::io::BufWriter::new(open(format!("{name}-curves.csv"), CURVE)?);
    let mut summary = open(format!("{name}-summary.csv"), SUMMARY)?;
    let cuda = Cuda::new()?;
    println!("Capri-Micro v2 mask {} {name}, {} weights, on {}", shape.mask(), shape.parameters(), cuda.name());
    for trial in trials {
        let adamw = adamw(trial)?;
        let (rate, decay, epsilon) = (adamw.rate, adamw.decay, adamw.epsilon);
        for seed in &seeds {
            let clock = Instant::now();
            let dir = out.join("ckpt").join(format!("{name}-s{seed}-{}", trial.replace(':', "_")));
            if when.is_some() {
                std::fs::create_dir_all(&dir)?;
            }
            let s = run(
                &cuda,
                shape,
                (seed, &start(seed)?),
                (adamw, recipe::Recipe::parse(trial)?),
                epochs,
                &mut curve,
                (when.as_ref().map(|when| (dir.as_path(), when)), hold, cells),
            )?;
            curve.flush()?;
            let seconds = clock.elapsed().as_secs_f64();
            let first = s.first_full.map_or("".into(), |e| e.to_string());
            writeln!(
                summary,
                "{},{},{},{seed},{rate},{decay},{epsilon},{},{first},{},{},{},{},{seconds:.1}",
                shape.width, shape.depth, shape.hidden, s.epochs, s.lapses, s.last_miss, s.final_train, s.final_heldout
            )?;
            println!(
                "lr {rate} wd {decay} eps {epsilon} seed {seed}: first full {first:>4}, lapses after {:>4}, last miss {:>4}, \
                 {} epochs, final {}/{cells} train, {}/{} held out, {seconds:.1}s",
                s.lapses, s.last_miss, s.epochs, s.final_train, s.final_heldout, HALF
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A hold counts only consecutive full epochs, a miss restarts it, and lapses count misses
    /// after the first full epoch.
    #[test]
    fn hold_counts_consecutive_full_epochs() {
        let mut s = Summary::new(HALF);
        let scores = [(HALF, HALF - 1), (HALF, HALF), (HALF, HALF), (HALF - 1, HALF), (HALF, HALF), (HALF, HALF)];
        let held: Vec<bool> = (1..).zip(scores).map(|(epoch, (t, h))| s.record(epoch, t, h, Some(3))).collect();
        assert_eq!(held, [false; 6]);
        assert!(s.record(7, HALF, HALF, Some(3)));
        assert_eq!((s.first_full, s.lapses, s.last_miss, s.epochs, s.streak), (Some(2), 1, 4, 7, 3));
        assert!(!s.record(8, HALF, HALF, None));
    }

    /// The GPU's logits match the binary64 reference to FP32 accuracy, and its gradient matches
    /// central differences of the binary64 loss in the table and in each matrix, under masks 643
    /// and 647.
    #[test]
    #[ignore = "requires NVIDIA CUDA"]
    fn gpu_matches_the_binary64_reference() -> Result<()> {
        let masks = |shape: Shape| {
            [
                shape,
                Shape { input_norm: true, ..shape },
                Shape { bound: Some(6.0), ..shape },
                Shape { bound: Some(0.5), ..shape },
            ]
        };
        for shape in [Shape::new(16, 4, 16), Shape::new(24, 2, 32)].into_iter().flat_map(masks) {
            let weights = data::initial(11, shape.width, shape.depth, shape.hidden);
            let mut engine = Engine::new(&Cuda::new()?, shape, &weights)?;
            let rows = [[7, 7, 1], [0, 9, 0], [6, 3, 2], [96, 95, 50], [5, 1, 5]];
            engine.forward(&rows)?;
            let w: Vec<f64> = weights.iter().map(|&x| f64::from(x)).collect();
            let expected = rows.iter().flat_map(|&[a, b, _]| model::logits(&w, shape, a, b));
            for (actual, expected) in engine.read_logits(rows.len())?.into_iter().zip(expected) {
                let error = (f64::from(actual) - expected).abs();
                assert!(error < 1e-4 * expected.abs().max(1.0), "{shape:?}: {actual} versus {expected}");
            }
            engine.backward(rows.len())?;
            let grad = engine.gradient()?;
            let mut groups = vec![0..data::P * shape.width];
            for l in 0..shape.depth {
                groups.push(shape.up(l)..shape.down(l));
                groups.push(shape.down(l)..shape.down(l) + shape.width * shape.hidden);
            }
            for group in groups {
                let (mut plus, mut minus, mut analytic) = (w.clone(), w.clone(), 0.0);
                let h = 1e-6;
                for i in group.clone() {
                    let direction = (((i * 17 + 5) % 23) as f64 - 11.0) / 11.0;
                    plus[i] += h * direction;
                    minus[i] -= h * direction;
                    analytic += f64::from(grad[i]) * direction;
                }
                let numerical = (model::loss(&plus, shape, &rows) - model::loss(&minus, shape, &rows)) / (2.0 * h);
                assert!(
                    (analytic - numerical).abs() < 1e-3 * numerical.abs().max(1.0),
                    "{shape:?}, weights {group:?}: GPU {analytic}, binary64 {numerical}"
                );
            }
        }
        Ok(())
    }

    /// The GPU's gradient of one cell's margin `z_t − z_r` matches central differences of the
    /// binary64 margin in the table and in each matrix, under masks 643 and 647.
    #[test]
    #[ignore = "requires NVIDIA CUDA"]
    fn margin_gradient_matches_the_binary64_reference() -> Result<()> {
        for shape in [Shape::new(16, 4, 16), Shape { input_norm: true, ..Shape::new(16, 4, 16) }] {
            let weights = data::initial(11, shape.width, shape.depth, shape.hidden);
            let mut engine = Engine::new(&Cuda::new()?, shape, &weights)?;
            let (row, rival) = ([92, 1, 92], 2);
            engine.forward(&[row])?;
            engine.backward_margin(92, rival)?;
            let grad = engine.gradient()?;
            let w: Vec<f64> = weights.iter().map(|&x| f64::from(x)).collect();
            let margin = |w: &[f64]| {
                let z = model::logits(w, shape, row[0], row[1]);
                z[92] - z[rival]
            };
            let mut groups = vec![0..data::P * shape.width];
            for l in 0..shape.depth {
                groups.push(shape.up(l)..shape.down(l));
                groups.push(shape.down(l)..shape.down(l) + shape.width * shape.hidden);
            }
            for group in groups {
                let (mut plus, mut minus, mut analytic) = (w.clone(), w.clone(), 0.0);
                let h = 1e-6;
                for i in group.clone() {
                    let direction = (((i * 17 + 5) % 23) as f64 - 11.0) / 11.0;
                    plus[i] += h * direction;
                    minus[i] -= h * direction;
                    analytic += f64::from(grad[i]) * direction;
                }
                let numerical = (margin(&plus) - margin(&minus)) / (2.0 * h);
                assert!(
                    (analytic - numerical).abs() < 1e-3 * numerical.abs().max(1.0),
                    "weights {group:?}: GPU {analytic}, binary64 {numerical}"
                );
            }
        }
        Ok(())
    }

    /// One update of AdamW moves each weight by the rate, less the decay, in the direction against
    /// its gradient's sign, to FP32 accuracy: at the first step `m̂ = g` and `√v̂ = |g|`.
    #[test]
    #[ignore = "requires NVIDIA CUDA"]
    fn first_update_is_a_signed_step() -> Result<()> {
        let shape = Shape::new(16, 1, 16);
        let weights = data::initial(17, 16, 1, 16);
        let mut engine = Engine::new(&Cuda::new()?, shape, &weights)?;
        engine.forward(&Split::new(17).train[..512])?;
        engine.backward(512)?;
        let grad = engine.gradient()?;
        let adamw = AdamW { rate: 0.01, decay: 0.1, beta1: 0.9, beta2: 0.98, epsilon: 1e-8 };
        engine.update(adamw)?;
        for ((&before, &after), &g) in weights.iter().zip(&engine.weights()?).zip(&grad) {
            let expected = f64::from(before) * (1.0 - 0.001) - 0.01 * f64::from(g) / (f64::from(g).abs() + 1e-8);
            assert!((f64::from(after) - expected).abs() < 1e-6, "{before} → {after}, expected {expected}");
        }
        Ok(())
    }

    /// Forty AMSGrad updates on the run's own minibatches: the maxima are the running largest second
    /// moments bit for bit, some second moments have fallen below them, each update matches a binary64
    /// one made from the GPU's gradient, and a run resumed from a saved checkpoint repeats the rest.
    #[test]
    #[ignore = "requires NVIDIA CUDA"]
    fn amsgrad_divides_by_the_largest_second_moment() -> Result<()> {
        let shape = Shape::new(16, 1, 16);
        let split = Split::new(17);
        let cuda = Cuda::new()?;
        let mut engine = Engine::new(&cuda, shape, &data::initial(17, 16, 1, 16))?;
        let mut sampler = Sampler::new(17, split.train.len());
        let batches: Vec<Vec<data::Row>> =
            (0..40).map(|_| sampler.next().iter().map(|&i| split.train[i]).collect()).collect();
        let adamw = AdamW { rate: 0.01, decay: 0.1, beta1: 0.9, beta2: 0.98, epsilon: 1e-8 };
        let path = std::env::temp_dir().join(format!("capri-micro-v2-amsgrad-{}.bin", std::process::id()));
        let mut maxima = vec![0f32; shape.parameters()];
        let mut before = engine.state()?;
        for (step, batch) in (1..).zip(&batches) {
            engine.forward(batch)?;
            engine.backward(batch.len())?;
            let gradient = engine.gradient()?;
            engine.update_amsgrad(adamw)?;
            let after = engine.state()?;
            maxima.iter_mut().zip(&after.variances).for_each(|(largest, &v)| *largest = largest.max(v));
            assert!(maxima.iter().zip(&after.maxima).all(|(x, y)| x.to_bits() == y.to_bits()));
            for i in 0..maxima.len() {
                let slope = f64::from(gradient[i]);
                let moment = 0.9 * f64::from(before.moments[i]) + 0.1 * slope;
                let variance = 0.98 * f64::from(before.variances[i]) + 0.02 * slope * slope;
                let largest = variance.max(before.maxima.get(i).map_or(0.0, |&x| f64::from(x)));
                let root = (largest / (1.0 - 0.98f64.powi(step))).sqrt();
                let expected = f64::from(before.params[i]) * (1.0 - 0.001)
                    - 0.01 * moment / (1.0 - 0.9f64.powi(step)) / (root + 1e-8);
                let actual = f64::from(after.params[i]);
                assert!((actual - expected).abs() < 1e-6, "step {step}, weight {i}: {actual}, expected {expected}");
            }
            if step == 20 {
                after.save(&path)?;
            }
            before = after;
        }
        assert!(before.variances.iter().zip(&before.maxima).any(|(v, largest)| v < largest));
        let mut resumed = Engine::new(&cuda, shape, &data::initial(0, 16, 1, 16))?;
        resumed.restore(&State::load(&path)?)?;
        std::fs::remove_file(&path)?;
        for batch in &batches[20..] {
            resumed.forward(batch)?;
            resumed.backward(batch.len())?;
            resumed.update_amsgrad(adamw)?;
        }
        assert_eq!(resumed.state()?, before);
        Ok(())
    }

    /// A checkpoint reads back bit for bit, with and without the maxima, and a file of the wrong
    /// length is refused.
    #[test]
    fn state_reads_back_bit_for_bit() -> Result<()> {
        let state = State {
            params: vec![1.5, -0.0, f32::MIN_POSITIVE, 3e-41],
            moments: vec![0.25, 1e-20, -7.0, 0.0],
            variances: vec![1e-30, 2.0, 0.5, 9.0],
            maxima: vec![1e-30, 2.5, 0.5, 11.0],
            step: 4321,
        };
        let path = std::env::temp_dir().join(format!("capri-micro-v2-state-{}.bin", std::process::id()));
        state.save(&path)?;
        let back = State::load(&path)?;
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!((back.step, bits(&back.params)), (state.step, bits(&state.params)));
        assert_eq!((bits(&back.moments), bits(&back.variances)), (bits(&state.moments), bits(&state.variances)));
        assert_eq!(bits(&back.maxima), bits(&state.maxima));
        let without = State { maxima: Vec::new(), ..state };
        without.save(&path)?;
        assert_eq!(State::load(&path)?, without);
        let mut bytes = std::fs::read(&path)?;
        bytes.pop();
        std::fs::write(&path, bytes)?;
        assert!(State::load(&path).is_err());
        std::fs::remove_file(&path)?;
        Ok(())
    }
}
