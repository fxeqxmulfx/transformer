//! The track `standstill` of `experiments/capri_milli_convergence`: what grows while the score stands still.
//!
//! `why standstill read OUT.jsonl DIR:UPDATE,UPDATE...`...: a line for each model that `recipe --save DIR` wrote: the lift of the
//! answer, what the scores know of `x = a / b`, by the characters of `x`; see `reading.rs`. `at-b OUT.jsonl ...` reads the state at `b`
//! in its place, `at-c SHIFT OUT.jsonl ...` that at `c = SHIFT`, and neither needs the GPU.
//!
//! `why standstill edit DIR:UPDATE OUT lift|character:INDEX FACTOR...`: the model with its lift, or one character's part of it,
//! `FACTOR` times as large, to `OUT/FACTOR`, and one whose matrices move as far for the lift of a wrong answer, to
//! `OUT/sham-FACTOR`; see `editing.rs`.
//!
//! `why standstill exits OUT.jsonl UNTIL EVERY AFTER DIR:UPDATE:ORDER,ORDER...`...: trains on from each model, on the batches of
//! each order, `own` for those of the recorded run, until `AFTER` updates past the first report whose held-out loss is under 4.3, or
//! to `UNTIL`, and reads the lift every `EVERY` updates, a multiple of 250, or never if 0; see `training.rs`.

mod editing;
mod reading;
mod training;

use crate::Result;
use crate::analysis::{hidden_of, shape_of};
use crate::data::Divide;
use crate::drift::saved;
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
}

fn read(out: &str, models: &[String], what: Read) -> Result<()> {
    let cuda = if matches!(what, Read::Lift) { Some(Cuda::new()?) } else { None };
    let mut file = appended(out)?;
    for model in models {
        let (dir, updates) = parted(model)?;
        let (shape, seed) = shape_of(dir)?;
        for update in updates.split(',') {
            let update: usize = update.parse()?;
            let weights = saved(dir, shape, update)?;
            let mut line = match (&cuda, what) {
                (Some(cuda), _) => reading::Lift::of(&editing::distances_of(cuda, shape, &weights)?).value(),
                (None, Read::State(shift)) => reading::state(&weights, shape, shift, threads()),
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
    let aim = || -> Result<editing::Aim> {
        Ok(match what.strip_prefix("character:") {
            Some(index) => editing::Aim::character(index.parse()?),
            None => editing::Aim::lift(),
        })
    };
    let cuda = Cuda::new()?;
    let gradient = aim()?.gradient(&cuda, shape, &weights)?;
    let direction = editing::steepest(shape, &weights, &gradient);
    let slope: f64 = direction.iter().zip(&gradient).map(|(one, other)| one * other).sum();
    let start = aim()?.value(&editing::distances_of(&cuda, shape, &weights)?);
    let sham = editing::sized(shape, &editing::Aim::sham(seed).gradient(&cuda, shape, &weights)?, &direction);
    let mut file = appended(&format!("{out}/edits.jsonl"))?;
    for factor in factors {
        let target = start * factor.parse::<f64>()?;
        let edited = editing::reach(&cuda, shape, &weights, &aim()?, &direction, slope, target)?;
        let other = editing::moved(&weights, &sham, edited.length);
        let of_sham = reading::Lift::of(&editing::distances_of(&cuda, shape, &other)?);
        let line = json!({"model": model, "what": what, "factor": factor, "before": start, "slope": slope, "length": edited.length,
            "after": edited.lift.value(), "sham": of_sham.value()});
        writeln!(file, "{line}")?;
        written(dir, &Path::new(out).join(factor), update.parse()?, &edited.weights)?;
        written(dir, &Path::new(out).join(format!("sham-{factor}")), update.parse()?, &other)?;
    }
    Ok(())
}

fn exits(out: &str, [until, every, after]: [usize; 3], models: &[String]) -> Result<()> {
    let cuda = Cuda::new()?;
    let mut file = appended(out)?;
    for model in models {
        let (one, orders) = parted(model)?;
        let one = one.to_string_lossy();
        let (dir, update) = parted(&one)?;
        let (shape, seed) = shape_of(dir)?;
        let from: usize = update.parse()?;
        let (weights, data) = (saved(dir, shape, from)?, Divide::hiding(seed, hidden_of(dir)?));
        for order in orders.split(',') {
            let order = if order == "own" { seed } else { order.parse()? };
            let course = training::Course { from, order, until, every, after, held: None };
            let mut line: Value = training::train(&cuda, shape, &weights, &data, &course)?;
            (line["dir"], line["seed"], line["from"], line["order"]) =
                (dir.to_string_lossy().into(), seed.into(), from.into(), order.into());
            println!("{} from {from}, order {order}: left at {}", dir.display(), line["left"]);
            writeln!(file, "{line}")?;
        }
    }
    Ok(())
}

pub fn run(args: &[String]) -> Result<()> {
    match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["read", out, _, ..] => read(out, &args[2..], Read::Lift),
        ["at-b", out, _, ..] => read(out, &args[2..], Read::State(None)),
        ["at-c", shift, out, _, ..] => read(out, &args[3..], Read::State(Some(shift.parse()?))),
        ["edit", model, out, what, _, ..] => edit(model, out, what, &args[4..]),
        ["exits", out, until, every, after, _, ..] => {
            exits(out, [until.parse()?, every.parse()?, after.parse()?], &args[5..])
        }
        _ => Err("usage: why standstill read|at-b OUT.jsonl DIR:UPDATE,... | edit DIR:UPDATE OUT lift|character:INDEX FACTOR... | \
                  exits OUT.jsonl UNTIL EVERY AFTER DIR:UPDATE:ORDER,..."
            .into()),
    }
}
