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
}

impl Options {
    fn new(args: &[String]) -> Result<Self> {
        let [label, args @ ..] = args else { return Err("why depth train: LABEL [OPTION VALUE]...".into()) };
        let (mut seed, mut layers, mut width, mut ffn, mut activation) = (0, 4, 128, 128, Activation::Silu);
        let (mut without, mut from, mut heat) = (Vec::new(), None, None);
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
                "--from" => {
                    let (dir, update) = value.rsplit_once(':').ok_or("--from takes DIR:UPDATE")?;
                    from = Some((PathBuf::from(dir), update.parse()?));
                }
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
    let run = Run { seed: options.seed, batch: WINDOWS, updates, longer: 0, warmup: None, rate: 1e-2, decay: 1e-2,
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
        let mut of_weights = None;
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
            crate::saved(&dir, shape, options.seed, HIDDEN, update, &model)?;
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
        crate::saved(&dir, shape, options.seed, HIDDEN, update, &model)?;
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
