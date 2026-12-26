//! The track `data-size` of `experiments/capri_milli_convergence`: how much of the table must be seen?
//!
//! `why data-size train DIR SEED STOP [--triples N] [--hide K] [--shifts C] [--quotients X] [--often C --times W]`
//! trains the plain recipe (4 blocks of width 128, rate and decay 0.01, 2,048 windows an update, the schedule of
//! 441,047 updates whatever the number of triples) on `N` triples, up to update `STOP`: of the values of `c` and of
//! `x = a / b` only `C` and `X` occur, and of the pairs `(x, c)` of those `K` are hidden whole. `--often` leaves
//! nothing out: it draws the windows of `C` values of `c` `W` times as often as those of the others. Without options it
//! is `recipe --hide-pairs 500 --trainer fused` bit for bit. A run whose hidden pairs are 99% right in 8 reports in a
//! row has its answer and stops; without hidden pairs, one whose clock's shape is half of its scores.
//!
//! `why data-size shares DIR UPDATE...` gives the clock's shares of the saved models of `DIR`, to be held against
//! `spectral`. `why data-size times LOG...` reads the times of the stages from the logs of either trainer.

mod choice;
mod clock;
mod times;

use crate::data::{self, Row};
use crate::model::{self, P, Shape};
use crate::recipe::{Recipe, Trainer};
use crate::{EVERY, Result, Run, SAMPLE, SCORE_WINDOWS, Then, answered, asked, saved};
use choice::{Choice, Table};
use kernite_cuda::Cuda;
use std::path::Path;
use std::time::Instant;

/// The updates of the schedule: 2,000 epochs of half of the table, as in the recorded runs.
const SCHEDULE: usize = 441_047;
const BATCH: usize = 2048;
const RATE: f64 = 1e-2;
const DECAY: f64 = 1e-2;
/// Updates between two saved models.
const SAVE_EVERY: usize = 10_000;
/// Reports in a row that have to hold the answer before a run stops.
const HELD: usize = 8;
/// Triples of the sample that the clock's shares are read from.
const CLOCK_SAMPLE: usize = 4096;
/// The same of `shares`, which reads them on this many threads of the processor.
const READ_SAMPLE: usize = 2048;
const THREADS: usize = 6;

pub fn run(args: &[String]) -> Result<()> {
    match args {
        [command, dir, seed, stop, options @ ..] if command == "train" => {
            train(Path::new(dir), Choice::parse(seed.parse()?, options)?, stop.parse()?)
        }
        [command, dir, updates @ ..] if command == "shares" => shares(Path::new(dir), updates),
        [command, logs @ ..] if command == "times" => times::times(logs),
        _ => Err("usage: why data-size train DIR SEED STOP [--triples N] [--hide K] [--shifts C] [--quotients X] \
                  [--often C --times W] | \
                  shares DIR UPDATE... | times LOG..."
            .into()),
    }
}

fn shape() -> Result<Shape> {
    Shape::new(128, 4, 128, 4).check()
}

/// The loss and the share answered of the first `SAMPLE` of `rows`, under `name`; nothing of no rows.
fn scored(model: &mut Recipe, name: &str, rows: &[Row]) -> Result<(String, f64)> {
    if rows.is_empty() {
        return Ok((String::new(), 0.0));
    }
    let (loss, right) = answered(model, &rows[..SAMPLE.min(rows.len())], false)?;
    Ok((format!("  {name} {loss:.4} acc {right:.4}"), right))
}

fn train(dir: &Path, choice: Choice, stop: usize) -> Result<()> {
    let (shape, seed, table) = (shape()?, choice.seed, Table::new(choice)?);
    println!("# data-size: {choice:?}, {shape:?}, rate {RATE}, decay {DECAY}, {stop} of {SCHEDULE} updates");
    println!("# {}", table.counts());
    let run = Run {
        seed,
        batch: BATCH,
        updates: SCHEDULE,
        longer: 0,
        warmup: None,
        rate: RATE,
        decay: DECAY,
        decay_until: usize::MAX,
        then: Then::Nothing,
        fewer: None,
        order: seed,
        from: 0,
        trainer: Trainer::Fused,
    };
    let drawn = table.drawn(choice);
    let cuda = Cuda::new()?;
    let weights = data::initial(seed as u32, shape);
    let mut model = Recipe::new(&cuda, shape, &weights, BATCH, SCORE_WINDOWS, EVERY)?.with_trainer(run.trainer);
    let sample = table.sample(seed, CLOCK_SAMPLE);
    let (start, mut step, mut held) = (Instant::now(), 0, 0);
    saved(dir, shape, seed, choice.hide, 0, &model)?;
    while step < stop && held < HELD {
        let count = EVERY.min(stop - step);
        let (tokens, targets, scalars) = run.windows(drawn.len(), |i| asked(drawn[i], false), step, count);
        model.load(&tokens, &targets, &scalars)?;
        (0..count).try_for_each(|i| model.update(i))?;
        step += count;
        let trained = model.train_loss()? / (count * BATCH) as f64;
        let mut line = format!("{step:6}  train {trained:.4}");
        let mut pairs = 0.0;
        for (name, rows) in
            [("seen", &table.seen), ("held-out", &table.others), ("pairs", &table.hidden), ("absent", &table.absent)]
        {
            let (part, right) = scored(&mut model, name, rows)?;
            line += &part;
            pairs = if name == "pairs" { right } else { pairs };
        }
        let [form, spike] = clock::shares(&model.last_logits(&clock::windows(&sample))?, &sample);
        println!("{line}  clock {form:.4} spike {spike:.4}  {:6.1} s", start.elapsed().as_secs_f64());
        let answers = if table.hidden.is_empty() { form >= 0.5 } else { pairs >= 0.99 };
        held = if answers { held + 1 } else { 0 };
        if step % SAVE_EVERY == 0 {
            saved(dir, shape, seed, choice.hide, step, &model)?;
        }
    }
    if held == HELD {
        println!("the answer held in {HELD} reports in a row: stopped at update {step}");
    }
    saved(dir, shape, seed, choice.hide, step, &model)
}

/// The clock's shares of the plain runs' models that `--save` wrote to `DIR` at the updates, by the binary64 model on
/// the processor, from `READ_SAMPLE` triples of the whole table.
fn shares(dir: &Path, updates: &[String]) -> Result<()> {
    let (shape, seed) = crate::analysis::shape_of(dir)?;
    let table = Table::new(Choice { hide: crate::analysis::hidden_of(dir)?, ..Choice::plain(seed) })?;
    let sample = table.sample(seed, READ_SAMPLE);
    for update in updates {
        let weights = crate::analysis::weights_of(dir, update.parse()?, shape)?;
        let rows = model::rows(&weights, shape);
        let logits = |row: &Row| {
            let states = model::trace(&weights, shape, &row[..3]).states;
            model::scores(&rows, &states[2 * shape.layers][2]).into_iter().map(|score| score as f32)
        };
        let read = |some: &[Row]| some.iter().flat_map(logits).collect::<Vec<f32>>();
        let parts: Vec<Vec<f32>> = std::thread::scope(|scope| {
            let workers: Vec<_> =
                sample.chunks(READ_SAMPLE.div_ceil(THREADS)).map(|some| scope.spawn(|| read(some))).collect();
            workers.into_iter().map(|worker| worker.join().expect("the forward pass does not fail")).collect()
        });
        let [form, spike] = clock::shares(&parts.concat(), &sample);
        println!("{update:>6}  clock {form:.4} spike {spike:.4}");
    }
    Ok(())
}

/// The pair `(x, c)` of a triple, `x = q − c`.
fn pair(&[_, _, c, q]: &Row) -> [usize; 2] {
    let c = c as usize;
    [(q as usize + P - c) % P, c]
}
