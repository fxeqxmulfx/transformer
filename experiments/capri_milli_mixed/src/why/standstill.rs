//! The track `standstill` of `experiments/capri_milli_convergence`: what grows while the score stands still.
//!
//! `why standstill read OUT.jsonl DIR:UPDATE,UPDATE...`...: a line for each model that `recipe --save DIR` wrote: the lift of the
//! answer, what the scores know of `x = a / b`, by the characters of `x`; see `reading.rs`. `at-b OUT.jsonl ...` reads the state at `b`
//! in its place, `at-c SHIFT OUT.jsonl ...` that at `c = SHIFT`, and `read-slowly SHIFTS OUT.jsonl ...` the lift over so many shifts
//! `c`; these need no GPU.
//!
//! `why standstill edit DIR:UPDATE OUT lift|character:INDEX|joint FACTOR...`: the model with its lift, one character's part of it, or the
//! mean square of what the scores have of `a` and `b` jointly, `FACTOR` times as large, to `OUT/FACTOR`, and a sham whose matrices move as far, to
//! `OUT/sham-FACTOR`; see `editing.rs`.
//!
//! `why standstill exits OUT.jsonl UNTIL EVERY AFTER half|whole|first:COUNT DIR:UPDATE:ORDER,ORDER...`...: trains on from each model, on
//! the batches of each order, `own` for those of the recorded run, until `AFTER` updates past the first report whose held-out loss is
//! under 4.3, or to `UNTIL`, and reads the lift every `EVERY` updates, a multiple of 250, or never if 0; see `training.rs`. It draws
//! from the triples of the recorded half, from every triple of the pairs that are not hidden, or from the first `COUNT` of the half.
//!
//! `why standstill push OUT.jsonl DIR:UPDATE,UPDATE...`...: how fast the loss makes the lift grow; see `pushing.rs`.

mod editing;
mod pushing;
mod reading;
mod training;

use crate::Result;
use crate::analysis::{hidden_of, shape_of};
use crate::data::Divide;
use crate::drift::saved;
use crate::model::P;
use editing::Bench;
use kernite_cuda::Cuda;
use serde_json::{Value, json};
use std::io::Write;
use std::path::Path;

/// `work` of each number below `count`, in their order, on `threads` threads.
fn spread<T: Send>(count: usize, threads: usize, work: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut results: Vec<(usize, T)> = std::thread::scope(|scope| {
        let one = || {
            let taken = || Some(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)).filter(|&value| value < count);
            std::iter::from_fn(taken).map(|value| (value, work(value))).collect::<Vec<_>>()
        };
        let workers: Vec<_> = (0..threads).map(|_| scope.spawn(one)).collect();
        workers.into_iter().flat_map(|worker| worker.join().unwrap()).collect()
    });
    results.sort_by_key(|(value, _)| *value);
    results.into_iter().map(|(_, result)| result).collect()
}

/// The threads that `job` gives.
fn threads() -> usize {
    std::env::var("RAYON_NUM_THREADS").ok().and_then(|count| count.parse().ok()).unwrap_or(4)
}

/// `DIR:LAST`, its two parts.
fn parted(text: &str) -> Result<(&Path, &str)> {
    let (dir, last) = text.rsplit_once(':').ok_or_else(|| format!("why standstill: {text} has no ':'"))?;
    Ok((Path::new(dir), last))
}

fn appended(out: &str) -> Result<std::fs::File> {
    Ok(std::fs::OpenOptions::new().create(true).append(true).open(out)?)
}

/// What `read`, `at-b` and `at-c` read.
#[derive(Clone, Copy)]
enum Read {
    Lift,
    /// The state at `b`, or at `c` of one shift.
    State(Option<u32>),
    /// The lift over so many shifts `c`, on the processor.
    Slowly(usize),
}

fn read(out: &str, models: &[String], what: Read) -> Result<()> {
    let cuda = if matches!(what, Read::Lift) { Some(Cuda::new()?) } else { None };
    let mut file = appended(out)?;
    for model in models {
        let (dir, updates) = parted(model)?;
        let (shape, seed) = shape_of(dir)?;
        let kinds = reading::kinds(&Divide::hiding(seed, hidden_of(dir)?));
        for update in updates.split(',') {
            let update: usize = update.parse()?;
            let weights = saved(dir, shape, update)?;
            let mut line = match (&cuda, what) {
                (Some(cuda), _) => Bench { cuda, shape, kinds: kinds.clone() }.survey(&weights)?.value(),
                (None, Read::State(shift)) => reading::state(&weights, shape, shift, threads()),
                (None, Read::Slowly(count)) => {
                    let shifts: Vec<usize> = (0..count).map(|at| (2 * at + 1) * P / (2 * count)).collect();
                    reading::Survey::slowly(&weights, shape, &shifts, &kinds, threads()).value()
                }
                (None, Read::Lift) => return Err("why standstill read needs the GPU".into()),
            };
            (line["dir"], line["seed"], line["update"]) = (dir.to_string_lossy().into(), seed.into(), update.into());
            writeln!(file, "{line}")?;
        }
    }
    Ok(())
}

/// Writes `weights` as `recipe --save` does, with the shape of `dir`.
fn written(dir: &Path, out: &Path, update: usize, weights: &[f32]) -> Result<()> {
    std::fs::create_dir_all(out)?;
    std::fs::copy(dir.join("shape.txt"), out.join("shape.txt"))?;
    let bytes: Vec<u8> = weights.iter().flat_map(|weight| weight.to_le_bytes()).collect();
    Ok(std::fs::write(out.join(format!("weights-{update}.f32")), bytes)?)
}

fn edit(model: &str, out: &str, what: &str, factors: &[String]) -> Result<()> {
    let (dir, update) = parted(model)?;
    let (shape, seed) = shape_of(dir)?;
    let weights = saved(dir, shape, update.parse()?)?;
    let (aim, sham) = editing::Aim::named(what, seed)?;
    let cuda = Cuda::new()?;
    let on = Bench { cuda: &cuda, shape, kinds: reading::kinds(&Divide::hiding(seed, hidden_of(dir)?)) };
    let survey = on.survey(&weights)?;
    let way = editing::Way::new(&on, &weights, &aim, &survey)?;
    let sham = editing::sized(shape, &sham.gradient(&on, &weights, &survey)?, &way.direction);
    std::fs::create_dir_all(out)?;
    let mut file = appended(&format!("{out}/edits.jsonl"))?;
    let start = aim.value(&survey);
    for factor in factors {
        let edited = way.reach(&on, &weights, &aim, [start, start * factor.parse::<f64>()?])?;
        let other = editing::moved(&weights, &sham, edited.length);
        let of_sham = on.survey(&other)?.value();
        let line = json!({"model": model, "what": what, "factor": factor, "before": survey.value(), "slope": way.slope,
            "length": edited.length, "after": edited.survey.value(), "sham": of_sham});
        writeln!(file, "{line}")?;
        written(dir, &Path::new(out).join(factor), update.parse()?, &edited.weights)?;
        written(dir, &Path::new(out).join(format!("sham-{factor}")), update.parse()?, &other)?;
    }
    Ok(())
}

/// The triples of a run: `half` for those of the recorded one, `whole` for every triple of the pairs that are not hidden, or
/// `first:COUNT` for the first of the half.
fn trained_on(data: Divide, which: &str) -> Result<Divide> {
    let Divide { mut seen, held, pairs, hidden } = data;
    match which.strip_prefix("first:") {
        Some(count) => seen.truncate(count.parse()?),
        None if which == "whole" => seen.extend_from_slice(&held[..held.len() - hidden.len()]),
        None if which == "half" => {}
        None => return Err(format!("why standstill: no triples {which}").into()),
    }
    Ok(Divide { seen, held, pairs, hidden })
}

fn exits(out: &str, [until, every, after]: [usize; 3], which: &str, models: &[String]) -> Result<()> {
    let cuda = Cuda::new()?;
    let mut file = appended(out)?;
    for model in models {
        let (one, orders) = parted(model)?;
        let one = one.to_string_lossy();
        let (dir, update) = parted(&one)?;
        let (shape, seed) = shape_of(dir)?;
        let from: usize = update.parse()?;
        let (weights, data) = (saved(dir, shape, from)?, trained_on(Divide::hiding(seed, hidden_of(dir)?), which)?);
        for order in orders.split(',') {
            let order = if order == "own" { seed } else { order.parse()? };
            let course = training::Course { from, order, until, every, after };
            let mut line: Value = training::train(&cuda, shape, &weights, &data, &course)?;
            (line["dir"], line["seed"], line["from"], line["order"], line["triples"]) =
                (dir.to_string_lossy().into(), seed.into(), from.into(), order.into(), which.into());
            println!("{} from {from}, order {order}, {which}: left at {}", dir.display(), line["left"]);
            writeln!(file, "{line}")?;
        }
    }
    Ok(())
}

fn push(out: &str, models: &[String]) -> Result<()> {
    let cuda = Cuda::new()?;
    let mut file = appended(out)?;
    models.iter().try_for_each(|model| pushing::push(&cuda, model, &mut |line| Ok(writeln!(file, "{line}")?)))
}

pub fn run(args: &[String]) -> Result<()> {
    match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["read", out, _, ..] => read(out, &args[2..], Read::Lift),
        ["read-slowly", count, out, _, ..] => read(out, &args[3..], Read::Slowly(count.parse()?)),
        ["at-b", out, _, ..] => read(out, &args[2..], Read::State(None)),
        ["at-c", shift, out, _, ..] => read(out, &args[3..], Read::State(Some(shift.parse()?))),
        ["edit", model, out, what, _, ..] => edit(model, out, what, &args[4..]),
        ["exits", out, until, every, after, which, _, ..] => {
            exits(out, [until.parse()?, every.parse()?, after.parse()?], which, &args[6..])
        }
        ["push", out, _, ..] => push(out, &args[2..]),
        _ => Err(
            "usage: why standstill read|at-b|push OUT.jsonl DIR:UPDATE,... | at-c SHIFT OUT.jsonl DIR:UPDATE,... | \
                  edit DIR:UPDATE OUT lift|character:INDEX|joint FACTOR... | \
                  exits OUT.jsonl UNTIL EVERY AFTER half|whole|first:COUNT DIR:UPDATE:ORDER,..."
                .into(),
        ),
    }
}
