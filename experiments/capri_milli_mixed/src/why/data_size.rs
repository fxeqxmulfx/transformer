//! The track `data-size` of `experiments/capri_milli_convergence`: how much of the table must be seen?
//!
//! `why data-size train DIR SEED STOP [--triples N] [--hide K] [--shifts C] [--quotients X] [--often C --times W]
//! [--tilt M] [--step D] [--scatter C] [--divisions K]`
//! trains the plain recipe (4 blocks of width 128, rate and decay 0.01, 2,048 windows an update, the schedule of
//! 441,047 updates whatever the number of triples) on `N` triples, up to update `STOP`: of the values of `c` and of
//! `x = a / b` only `C` and `X` occur, and of the pairs `(x, c)` of those `K` are hidden whole. `--often` leaves
//! nothing out: it draws the windows of `C` values of `c` `W` times as often as those of the others. With `--tilt` the
//! `C` values are of `c + M x`, with `--step` they are `D` apart, with `--scatter` every value of `c` occurs with `C`
//! random values of `x`. `--divisions` leaves `K` pairs `(a, b)` out whole and scores their triples apart. Without
//! options it is `recipe --hide-pairs 500 --trainer fused` bit for bit. A run whose hidden pairs are 99% right in 8
//! reports in a row has its answer and stops; without hidden pairs, one whose clock's shape is half of its scores.
//! `why data-size go-on DIR SEED STOP SOURCE UPDATE`, with the options of `train`, starts after update `UPDATE` from
//! the weights saved in `SOURCE`, with the moments at 0.
//!
//! `why data-size shares DIR UPDATE...` gives the clock's shares of the saved models of `DIR`, to be held against
//! `spectral`. With the options of the run, `why data-size waves DIR UPDATE` ranks the waves of its clock among those
//! of the set of values that occur, and `why data-size parts DIR UPDATE` says what the clock adds to the functions of
//! one input and how much of each set of triples is right. `why data-size times LOG...` reads the times of the stages
//! from the logs of either trainer.

mod choice;
mod clock;
mod times;

use crate::data::{self, Row};
use crate::model::{self, P, Shape};
use crate::recipe::{Recipe, Trainer};
use crate::{EVERY, Result, Run, SAMPLE, SCORE_WINDOWS, Then, answered, asked, saved_with_hidden_pairs};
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
/// Triples of each set that `parts` answers.
const PART: usize = 3000;

pub fn run(args: &[String]) -> Result<()> {
    match args {
        [command, dir, seed, stop, options @ ..] if command == "train" => {
            train(Path::new(dir), Choice::parse(seed.parse()?, options)?, stop.parse()?, None)
        }
        [command, dir, seed, stop, source, update, options @ ..] if command == "go-on" => {
            let source = (Path::new(source), update.parse()?);
            train(Path::new(dir), Choice::parse(seed.parse()?, options)?, stop.parse()?, Some(source))
        }
        [command, dir, update, options @ ..] if command == "parts" => parts(Path::new(dir), update, options),
        [command, dir, update, options @ ..] if command == "waves" => waves(Path::new(dir), update, options),
        [command, dir, updates @ ..] if command == "shares" => shares(Path::new(dir), updates),
        [command, logs @ ..] if command == "times" => times::times(logs),
        _ => Err("usage: why data-size train DIR SEED STOP [--triples N] [--hide K] [--shifts C] [--quotients X] \
                  [--often C --times W] [--tilt M] [--step D] [--scatter C] [--divisions K] | \
                  go-on DIR SEED STOP SOURCE UPDATE [the options of train] | shares DIR UPDATE... | \
                  waves DIR UPDATE [the options of train] | parts DIR UPDATE [the options of train] | times LOG..."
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

fn train(dir: &Path, choice: Choice, stop: usize, source: Option<(&Path, usize)>) -> Result<()> {
    let from = source.map_or(0, |(_, update)| update);
    if from % EVERY != 0 {
        return Err(format!("data-size: go-on takes an update that is a multiple of {EVERY}").into());
    }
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
        from,
        trainer: Trainer::Fused,
    };
    let drawn = table.drawn(choice);
    let cuda = Cuda::new()?;
    let weights = match source {
        Some((dir, update)) => {
            println!("# from update {update} of {}", dir.display());
            crate::drift::saved(dir, shape, update)?
        }
        None => data::initial(seed as u32, shape),
    };
    let mut model = Recipe::new(&cuda, shape, &weights, BATCH, SCORE_WINDOWS, EVERY)?.with_trainer(run.trainer);
    let sample = table.of_often(choice).sample(seed, CLOCK_SAMPLE);
    let (start, mut step, mut held) = (Instant::now(), from, 0);
    saved_with_hidden_pairs(dir, shape, seed, choice.hide, from, &model)?;
    while step < stop && held < HELD {
        let count = EVERY.min(stop - step);
        let (tokens, targets, scalars) = run.windows(drawn.len(), |i| asked(drawn[i], false), step, count);
        model.load(&tokens, &targets, &scalars)?;
        (0..count).try_for_each(|i| model.update(i))?;
        step += count;
        let trained = model.train_loss()? / (count * BATCH) as f64;
        let mut line = format!("{step:6}  train {trained:.4}");
        let mut pairs = 0.0;
        for (name, rows) in table.sets() {
            let (part, right) = scored(&mut model, name, rows)?;
            line += &part;
            pairs = if name == "pairs" { right } else { pairs };
        }
        let [form, spike] = clock::shares(&model.last_logits(&clock::windows(&sample))?, &sample);
        println!("{line}  clock {form:.4} spike {spike:.4}  {:6.1} s", start.elapsed().as_secs_f64());
        let answers = if table.hidden.is_empty() { form >= 0.5 } else { pairs >= 0.99 };
        held = if answers { held + 1 } else { 0 };
        if step % SAVE_EVERY == 0 {
            saved_with_hidden_pairs(dir, shape, seed, choice.hide, step, &model)?;
        }
    }
    if held == HELD {
        println!("the answer held in {HELD} reports in a row: stopped at update {step}");
    }
    saved_with_hidden_pairs(dir, shape, seed, choice.hide, step, &model)
}

/// The scores of `rows` at `c` by the model that `--save` wrote to `DIR` at the update, in binary64 on the processor.
fn read(dir: &Path, update: &str, shape: Shape, rows: &[Row]) -> Result<Vec<f32>> {
    let weights = crate::analysis::weights_of(dir, update.parse()?, shape)?;
    let table = model::rows(&weights, shape);
    let logits = |row: &Row| {
        let states = model::trace(&weights, shape, &row[..3]).states;
        model::scores(&table, &states[2 * shape.layers][2]).into_iter().map(|score| score as f32)
    };
    let some = |rows: &[Row]| rows.iter().flat_map(logits).collect::<Vec<f32>>();
    let parts: Vec<Vec<f32>> = std::thread::scope(|scope| {
        let workers: Vec<_> =
            rows.chunks(rows.len().div_ceil(THREADS)).map(|rows| scope.spawn(|| some(rows))).collect();
        workers.into_iter().map(|worker| worker.join().expect("the forward pass does not fail")).collect()
    });
    Ok(parts.concat())
}

/// The clock's shares of a plain run's models at the updates, from `READ_SAMPLE` triples of the whole table.
fn shares(dir: &Path, updates: &[String]) -> Result<()> {
    let (shape, seed) = crate::analysis::shape_of(dir)?;
    let table = Table::new(Choice { hide: crate::analysis::hidden_of(dir)?, ..Choice::plain(seed) })?;
    let sample = table.sample(seed, READ_SAMPLE);
    for update in updates {
        let [form, spike] = clock::shares(&read(dir, update, shape, &sample)?, &sample);
        println!("{update:>6}  clock {form:.4} spike {spike:.4}");
    }
    Ok(())
}

/// The waves of the clock of a model, the largest first, each with its share of the clock's shape and its rank among
/// the waves of the shares `p` of the windows that each residue has, `|p̂(k)|²`, of the input that few values occur of.
fn waves(dir: &Path, update: &str, options: &[String]) -> Result<()> {
    let (shape, seed) = crate::analysis::shape_of(dir)?;
    let choice = Choice::parse(seed, options)?;
    let table = Table::new(choice)?;
    let sample = table.of_often(choice).sample(seed, READ_SAMPLE);
    let mut windows = [0.0; P];
    table.drawn(choice).iter().for_each(|row| windows[choice.few(pair(row))] += 1.0);
    let hint = clock::powers(&windows);
    let clock = clock::powers(&clock::of_distance(&read(dir, update, shape, &sample)?, &sample).0);
    let ranked = clock::ranked(&hint);
    let rank = |wave: usize| 1 + ranked.iter().position(|&other| other == wave).expect("every wave has a rank");
    let largest: Vec<usize> = clock::ranked(&clock);
    let text = |&wave: &usize| format!("{wave}: {:.0}% rank {}", 100.0 * clock[wave - 1], rank(wave));
    let mean = largest[..4].iter().map(|&wave| rank(wave) as f64).sum::<f64>() / 4.0;
    println!(
        "{} {update}: mean rank of four {mean:.2}; {}",
        dir.display(),
        largest[..8].iter().map(text).collect::<Vec<_>>().join(", ")
    );
    Ok(())
}

/// The shares of the functions of one input, what the clock adds to them, and the share right of the first `PART`
/// triples of each set. Where some values of `c` are drawn more often it reads those alone first, then all.
fn parts(dir: &Path, update: &str, options: &[String]) -> Result<()> {
    let (shape, seed) = crate::analysis::shape_of(dir)?;
    let choice = Choice::parse(seed, options)?;
    let table = Table::new(choice)?;
    if choice.often > 0 {
        print!("often: ");
        parts_of(&table.of_often(choice), dir, update, shape, seed)?;
    }
    parts_of(&table, dir, update, shape, seed)
}

fn parts_of(table: &Table, dir: &Path, update: &str, shape: Shape, seed: u64) -> Result<()> {
    let sample = table.sample(seed, READ_SAMPLE);
    let scores = read(dir, update, shape, &sample)?;
    let ([form, spike], (lone, adds)) = (clock::shares(&scores, &sample), clock::beyond(&scores, &sample));
    let lone = lone.map(|share| format!("{share:.3}")).join(" ");
    print!(
        "{} {update}: clock {form:.3} spike {spike:.3} of q, x, c, 2x, 2c {lone} clock adds {adds:.3}",
        dir.display()
    );
    for (name, rows) in table.sets() {
        let rows = &rows[..PART.min(rows.len())];
        if rows.is_empty() {
            continue;
        }
        let scores = read(dir, update, shape, rows)?;
        let right = |(scores, row): &(&[f32], &Row)| scores.iter().all(|&score| score <= scores[row[3] as usize]);
        let count = scores.chunks(P).zip(rows).filter(right).count();
        print!("  {name} {:.4}", count as f64 / rows.len() as f64);
    }
    println!();
    Ok(())
}

/// The pair `(x, c)` of a triple, `x = q − c`.
fn pair(&[_, _, c, q]: &Row) -> [usize; 2] {
    let c = c as usize;
    [(q as usize + P - c) % P, c]
}
