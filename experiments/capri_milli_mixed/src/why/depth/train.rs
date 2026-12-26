//! `why depth train LABEL [OPTION VALUE]...`: the plain recipe, `recipe --trainer fused --batch 2048 --epochs 2000 --rate 1e-2
//! --decay 1e-2 --hide-pairs 500`, of one network, by the same pieces of `main.rs` and `recipe.rs` in the same order, so
//! that a whole network gives the reports of `recipe` to the last digit. It differs in when it stops, and in the first weights.
//!
//! - `--seed S`, `--layers L` (4), `--width D` (128) in heads of 32, `--ffn F` (128), `--activation silu|bounded-silu`;
//! - `--without PARTS` holds parts at 0, or drops blocks; see `parts`;
//! - `--from DIR:UPDATE` starts from saved weights, of the shape in `DIR/shape.txt`, with the moments at 0;
//! - `--stop-at N` (100,000) is the last update;
//! - `--right-pairs A` (0.99) stops at the first report with that share of the hidden pairs and of the other held-out triples;
//! - `--standstill N` stops at the first report `N` updates from the start or later if no report had 4% of the held-out triples;
//! - `--rate R` and `--decay D` (1e-2 each) are those of AdamW;
//! - `--unit-of DIR:UPDATE` makes AdamW work on the weights as numbers of a unit, which is how many times larger the first weights
//!   are than those saved in `DIR`: its steps are as much larger and its `ε` as much smaller. So weights that grew without decay
//!   train on as they would at their old size, where a larger unit is the only trace of their growth (and the bend of SiLU,
//!   which is that of ReLU for a large Up);
//! - `--heat N:F` takes the decay away after update `N` and holds the rate at `F` times its ratio to the size of the weights there,
//!   as `recipe --decay-until N --then-decay relative:F`;
//! - `--save-every N` (none) keeps weights on the way; the last ones are kept if any update was made.
//!
//! `why depth batch LIST [SECONDS]` trains each line of the file `LIST`, `LABEL [OPTION VALUE]...`, that has no result yet, and
//! starts none after `SECONDS` (200), so that others get their turn on the card.

use super::parts::{self, Part};
use super::stages::{Report, Stages};
use crate::data::{self, Divide};
use crate::model::{Activation, Shape};
use crate::recipe::{Recipe, Trainer};
use crate::{EVERY, Result, Run, SAMPLE, SCORE_WINDOWS, Then, answered, asked};
use kernite_cuda::Cuda;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

const RUNS: &str = "runs/why/depth";
const WINDOWS: usize = 2048;
const EPOCHS: usize = 2000;
const HIDDEN: usize = 500;

struct Options {
    label: String,
    seed: u64,
    shape: Shape,
    without: Vec<Part>,
    from: Option<(PathBuf, usize)>,
    stop_at: usize,
    right_pairs: f64,
    standstill: usize,
    save_every: usize,
    heat: Option<(usize, f64)>,
    rate: f64,
    decay: f64,
    unit_of: Option<(PathBuf, usize)>,
}

impl Options {
    fn new(args: &[String]) -> Result<Self> {
        let [label, args @ ..] = args else { return Err("why depth train: LABEL [OPTION VALUE]...".into()) };
        let (mut seed, mut layers, mut width, mut ffn, mut activation) = (0, 4, 128, 128, Activation::Silu);
        let (mut without, mut from, mut heat, mut unit_of) = (Vec::new(), None, None, None);
        let (mut rate, mut decay) = (1e-2, 1e-2);
        let saved = |value: &str| -> Result<(PathBuf, usize)> {
            let (dir, update) = value.rsplit_once(':').ok_or("saved weights are DIR:UPDATE")?;
            Ok((PathBuf::from(dir), update.parse()?))
        };
        let (mut stop_at, mut right_pairs, mut standstill, mut save_every) = (100_000, 0.99, usize::MAX, 0);
        for pair in args.chunks(2) {
            let [name, value] = pair else { return Err(format!("why depth train: {} needs a value", pair[0]).into()) };
            match name.as_str() {
                "--seed" => seed = value.parse()?,
                "--layers" => layers = value.parse()?,
                "--width" => width = value.parse()?,
                "--ffn" => ffn = value.parse()?,
                "--activation" => activation = Activation::named(value)?,
                "--without" => without = parts::named(value)?,
                "--from" => from = Some(saved(value)?),
                "--unit-of" => unit_of = Some(saved(value)?),
                "--rate" => rate = value.parse()?,
                "--decay" => decay = value.parse()?,
                "--stop-at" => stop_at = value.parse()?,
                "--right-pairs" => right_pairs = value.parse()?,
                "--standstill" => standstill = value.parse()?,
                "--save-every" => save_every = value.parse()?,
                "--heat" => {
                    let (after, times) = value.split_once(':').ok_or("--heat takes N:F")?;
                    heat = Some((after.parse::<usize>()?, times.parse()?));
                }
                other => return Err(format!("why depth train: no option {other}").into()),
            }
        }
        let shape = Shape::new(width, width / 32, ffn, layers).with_activation(activation).check()?;
        let updates = [from.as_ref().map_or(0, |from| from.1), save_every, stop_at, heat.map_or(0, |heat| heat.0)];
        if updates.iter().any(|update| update % EVERY != 0) {
            return Err(format!("why depth train: updates are multiples of {EVERY}").into());
        }
        if heat.is_some() && unit_of.is_some() {
            return Err("why depth train: --heat has a unit of its own, of the size of the weights".into());
        }
        Ok(Options {
            label: label.clone(),
            seed,
            shape,
            without,
            from,
            stop_at,
            right_pairs,
            standstill,
            save_every,
            heat,
            rate,
            decay,
            unit_of,
        })
    }

    fn dir(&self) -> PathBuf {
        Path::new(RUNS).join(&self.label)
    }
}

pub fn train(args: &[String]) -> Result<()> {
    one(&Cuda::new()?, args)
}

pub fn batch(args: &[String]) -> Result<()> {
    let [list, rest @ ..] = args else { return Err("why depth batch LIST [SECONDS]".into()) };
    let seconds: f64 = rest.first().map_or(Ok(200.0), |seconds| seconds.parse())?;
    let text = std::fs::read_to_string(list)?;
    let lines: Vec<Vec<String>> = text
        .lines()
        .filter(|line| !line.trim().is_empty() && !line.starts_with('#'))
        .map(|line| line.split_whitespace().map(str::to_string).collect())
        .collect();
    let left = |line: &&Vec<String>| !Path::new(RUNS).join(&line[0]).join("result.txt").exists();
    let cuda = Cuda::new()?;
    let start = Instant::now();
    for line in lines.iter().filter(left) {
        if start.elapsed().as_secs_f64() > seconds {
            break;
        }
        one(&cuda, line)?;
    }
    println!("left: {} of {}", lines.iter().filter(left).count(), lines.len());
    Ok(())
}

/// Trains by the options `args` and writes the run's files: `command.txt`, `commit.txt`, `train.log`, `shape.txt`, weights
/// and at the end `result.txt`.
fn one(cuda: &Cuda, args: &[String]) -> Result<()> {
    let options = Options::new(args)?;
    let dir = options.dir();
    std::fs::create_dir_all(&dir)?;
    std::fs::write(
        dir.join("command.txt"),
        format!("target/release/capri-milli-mixed why depth train {}\n", args.join(" ")),
    )?;
    let commit = std::process::Command::new("git").args(["rev-parse", "HEAD"]).output()?.stdout;
    std::fs::write(dir.join("commit.txt"), commit)?;
    let mut log = std::fs::File::create(dir.join("train.log"))?;

    let (first, whole, from) = match &options.from {
        Some((source, update)) => {
            let (shape, _) = crate::analysis::shape_of(source)?;
            (crate::drift::saved(source, shape, *update)?, shape, *update)
        }
        None => (data::initial(options.seed as u32, options.shape), options.shape, 0),
    };
    let (weights, shape) = parts::cut(&first, whole, &options.without)?;
    let data = Divide::hiding(options.seed, HIDDEN);
    let half = data.seen.len();
    let updates = (EPOCHS * half).div_ceil(WINDOWS);
    #[rustfmt::skip]
    let run = Run { seed: options.seed, batch: WINDOWS, updates, longer: 0, warmup: None, rate: options.rate, decay: options.decay,
                    decay_until: options.heat.map_or(usize::MAX, |heat| heat.0),
                    then: options.heat.map_or(Then::Nothing, |heat| Then::Relative(heat.1)), fewer: None, order: options.seed, from,
                    trainer: Trainer::Fused };
    let mut model = Recipe::new(cuda, shape, &weights, WINDOWS, SCORE_WINDOWS, EVERY)?.with_trainer(run.trainer);
    writeln!(
        log,
        "# {shape:?}, {} weights, seed {}, without {:?}, from {from}",
        shape.parameters(),
        run.seed,
        options.without
    )?;
    let others = data.held.len() - data.hidden.len();
    let report = |model: &mut Recipe, update: usize, count: usize| -> Result<Report> {
        let seen = answered(model, &data.seen[..count], false)?;
        let held = answered(model, &data.held[..count.min(others)], false)?;
        let pairs = answered(model, &data.hidden[..count.min(data.hidden.len())], false)?;
        Ok(Report { update, seen, held, pairs })
    };
    let unit = match &options.unit_of {
        Some((source, update)) => {
            let (of, _) = crate::analysis::shape_of(source)?;
            let unit = crate::size(&weights[..shape.gains()])
                / crate::size(&crate::drift::saved(source, of, *update)?[..of.gains()]);
            writeln!(log, "# unit {unit}")?;
            unit
        }
        None => 1.0,
    };
    let start = Instant::now();
    let (mut update, mut stages) = (from, Stages::default());
    // Of the weights cut, what they answer before any training.
    let cut = report(&mut model, update, SAMPLE)?;
    writeln!(log, "{}", cut.line(0.0, 0.0))?;
    // The size of the weights at the last update with the decay.
    let mut first_size = None::<f64>;
    let mut why = "the last update";
    while update < options.stop_at {
        let (tokens, targets, mut hyper) = run.windows(half, |i| asked(data.seen[i], false), update, EVERY);
        let mut of_weights = options.unit_of.is_some().then(|| in_units(&hyper, unit));
        if let Then::Relative(times) = run.then
            && update >= run.decay_until
        {
            let size = crate::size(&model.weights()?[..shape.gains()]);
            let first = *first_size.get_or_insert(size);
            let faster = |by: f64| hyper.chunks(3).flat_map(|h| [h[0], (f64::from(h[1]) * by) as f32, h[2]]).collect();
            (of_weights, hyper) = (Some(faster(times * size / first)), faster(times));
        }
        model.load(&tokens, &targets, &hyper)?;
        if let Some(of_weights) = of_weights {
            model.load_hyper_of_weights(&of_weights)?;
        }
        (0..EVERY).try_for_each(|j| model.update(j))?;
        update += EVERY;
        let loss = model.train_loss()? / (EVERY * WINDOWS) as f64;
        let report = report(&mut model, update, SAMPLE)?;
        writeln!(log, "{}", report.line(loss, start.elapsed().as_secs_f64()))?;
        stages.add(&report);
        if options.save_every > 0 && update % options.save_every == 0 {
            crate::saved_with_hidden_pairs(&dir, shape, options.seed, HIDDEN, update, &model)?;
        }
        if report.pairs.1 >= options.right_pairs && report.held.1 >= options.right_pairs {
            why = "right on the hidden pairs";
            break;
        }
        if update - from >= options.standstill && stages.left.is_none() {
            why = "the standstill";
            break;
        }
    }
    if update > from {
        crate::saved_with_hidden_pairs(&dir, shape, options.seed, HIDDEN, update, &model)?;
    }
    let last = report(&mut model, update, half)?;
    writeln!(log, "final{}", last.line(0.0, start.elapsed().as_secs_f64()))?;
    // What was cut is still 0. A first weight may be 0 by its draw too, so the places are those that a cut of ones leaves at 0.
    let (kept, _) = parts::cut(&vec![1.0; whole.parameters()], whole, &options.without)?;
    let grown = kept.iter().zip(&model.weights()?).filter(|&(&kept, &weight)| kept == 0.0 && weight != 0.0).count();
    if grown > 0 {
        return Err(format!("{}: {grown} weights that were cut are not 0", options.label).into());
    }
    #[rustfmt::skip]
    let result = format!(
        "{} from {from} to {update} ({why}) {} | at the cut: held {:.4} pairs {:.4} | whole halves: seen {:.5} held {:.5} pairs {:.5} | {:.1} s\n",
        options.label, stages.line(), cut.held.1, cut.pairs.1, last.seen.1, last.held.1, last.pairs.1, start.elapsed().as_secs_f64());
    print!("{result}");
    std::fs::write(dir.join("result.txt"), result)?;
    Ok(())
}

/// AdamW's scalars, three an update, for weights that are numbers of `unit`: with `p = unit · q` the gradient by `q` is `unit` times that
/// by `p`, so the step `rate · m / (√v / root + ε)` of `q` is `rate · unit² · m / (√v / (root / unit) + ε)` of `p`.
fn in_units(hyper: &[f32], unit: f64) -> Vec<f32> {
    let larger = |scalars: &[f32]| {
        [scalars[0], (f64::from(scalars[1]) * unit * unit) as f32, (f64::from(scalars[2]) / unit) as f32]
    };
    hyper.chunks(3).flat_map(larger).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Weights 64 times as large, as numbers of that unit, train as they do at their own size: after 5 updates they are 64 times the same,
    /// but for 2% of the way they went, and without the unit in `ε` for half of it. (After one update all parts are the same to 10⁻⁶, but Q, K and
    /// Out of block 1, by 0.3%: AdamW takes a full step on a gradient of nearly 0 too.) The units are all steep, as the bend of SiLU has
    /// a scale of its own.
    #[test]
    fn weights_train_alike_in_units() -> Result<()> {
        let cuda = Cuda::new()?;
        let shape = Shape::new(64, 2, 64, 2).check()?;
        let (steep, unit, count) = (65536.0, 64.0, 5);
        let first = data::initial(3, shape);
        let data = Divide::hiding(3, HIDDEN);
        let trained = |unit: f32, scalars: &dyn Fn(&[f32]) -> Vec<f32>| -> Result<Vec<f32>> {
            let mut weights = first.clone();
            weights[..shape.gains()].iter_mut().for_each(|weight| *weight *= steep * unit);
            let mut model =
                Recipe::new(&cuda, shape, &weights, 256, SCORE_WINDOWS, count)?.with_trainer(Trainer::Fused);
            #[rustfmt::skip]
            let run = Run { seed: 3, batch: 256, updates: 100, longer: 0, warmup: Some(1), rate: 1e-2, decay: 1e-2, decay_until: usize::MAX,
                            then: Then::Nothing, fewer: None, order: 3, from: 0, trainer: Trainer::Fused };
            let (tokens, targets, hyper) = run.windows(data.seen.len(), |i| asked(data.seen[i], false), 0, count);
            model.load(&tokens, &targets, &hyper)?;
            model.load_hyper_of_weights(&scalars(&hyper))?;
            (0..count).try_for_each(|j| model.update(j))?;
            Ok(model.weights()?[..shape.gains()].iter().map(|weight| weight / unit).collect())
        };
        let steep = f64::from(steep);
        let one = trained(1.0, &|hyper| in_units(hyper, steep))?;
        let large = trained(unit, &|hyper| in_units(hyper, steep * f64::from(unit)))?;
        // The steps as much larger and `ε` as it was, which is what `--heat` does.
        let plain = trained(unit, &|hyper| {
            let larger = |scalars: &[f32]| [scalars[0], scalars[1] * (steep as f32) * unit, scalars[2]];
            hyper.chunks(3).flat_map(larger).collect()
        })?;
        let moved = |of: &[f32]| -> f64 {
            let square = |a: f32, b: f32| f64::from(a - b).powi(2);
            let apart: f64 = of.iter().zip(&one).map(|(&a, &b)| square(a, b)).sum();
            let path: f64 = one.iter().zip(&first).map(|(&a, &b)| square(a, b * steep as f32)).sum();
            (apart / path).sqrt()
        };
        assert!(moved(&large) < 0.03, "{}", moved(&large));
        assert!(moved(&plain) > 0.3, "{}", moved(&plain));
        Ok(())
    }
}
