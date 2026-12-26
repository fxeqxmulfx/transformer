//! The track `standstill` of `experiments/capri_milli_convergence`: what grows while the score stands still.
//!
//! `why standstill read OUT.jsonl DIR:UPDATE,UPDATE...`...: a line for each model that `recipe --save DIR` wrote: the lift of the
//! answer, what the scores know of `x = a / b`, by the characters of `x`; see `reading.rs`. `at-b OUT.jsonl ...` reads the state at `b`
//! in its place, `at-c SHIFT OUT.jsonl ...` that at `c = SHIFT`, and `read-slowly SHIFTS OUT.jsonl ...` the lift over so many shifts
//! `c`; these need no GPU.
//!
//! `why standstill edit DIR:UPDATE OUT lift|character:INDEX|joint FACTOR...`: the model with its lift, one character's part of it, or the
//! mean square of what the scores have of `a` and `b` jointly, `FACTOR` times as large, or with `to-VALUE` that large, to `OUT/FACTOR`, and a
//! sham whose matrices move as far, to
//! `OUT/sham-FACTOR`; see `editing.rs`.
//!
//! `why standstill exits OUT.jsonl UNTIL EVERY AFTER SETTINGS DIR:UPDATE:ORDER,ORDER...`...: trains on from each model, on
//! the batches of each order, `own` for those of the recorded run, until `AFTER` updates past the first report whose held-out loss is
//! under 4.3, or to `UNTIL`, and reads the lift every `EVERY` updates, a multiple of 250, or never if 0; see `training.rs`. It trains
//! as the recorded run did, or as `SETTINGS` say, see [`Settings`]; `change DIR:UPDATE OUT SETTINGS` writes what it starts from. `sizes OUT.jsonl DIR:UPDATE,...` reads the size of every matrix, and `looks` where
//! the attention looks, `rows` the characters and the waves of the table's rows.
//!
//! `why standstill push OUT.jsonl DIR:UPDATE,UPDATE...`...: how fast the loss makes the lift grow; see `pushing.rs`.
//!
//! `why standstill blur OUT.jsonl UPDATES DRAWS SHIFTS all|rows|rest DIR:UPDATE...`: what is left of the lift when every weight of the table and the matrices
//! walks `UPDATES` independent steps of the rate, read over so many shifts on the processor.
//!
//! `why standstill twins OUT.jsonl UPDATES PAIRS DIR:UPDATE...`: the same for the noise that training has, read off pairs of runs that part
//! for `UPDATES` updates; see `twins.rs`.

mod editing;
mod looking;
mod pushing;
mod reading;
mod training;
mod twins;

use crate::Result;
use crate::analysis::{hidden_of, shape_of};
use crate::data::{Divide, Random};
use crate::drift::saved;
use crate::model::{P, Shape};
use editing::Bench;
use kernite_cuda::Cuda;
use reading::Survey;
use serde_json::{Value, json};
use std::io::Write;
use std::path::Path;
use training::Walkers;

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
    Sizes,
    Looks,
    Rows,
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
                (None, Read::Looks) => looking::looking(&weights, shape),
                (None, Read::Rows) => reading::rows_of_table(&weights, shape),
                (None, Read::Sizes) => sizes(shape, &weights),
                (None, Read::State(shift)) => reading::state(&weights, shape, shift, threads()),
                (None, Read::Slowly(count)) => {
                    let shifts = shifts(count);
                    Survey::slowly(&weights, shape, &shifts, &kinds, threads()).value()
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
        let target = match factor.strip_prefix("to-") {
            Some(value) => value.parse()?,
            None => start * factor.parse::<f64>()?,
        };
        let edited = way.reach(&on, &weights, &aim, [start, target])?;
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

/// How runs differ from the recorded one: `half` for none of it, or by commas `whole` for training on every triple of the pairs that
/// are not hidden, `first:COUNT` for the first of the half alone, `rate:FACTOR` for that many times the rate, and `scale:FACTOR` for
/// starting from that many times each matrix whose scale the scores do not see, all but Up: the same scores, under smaller steps;
/// `open:BLOCK` for starting with the queries and keys that the block had before any update, at the size they have now, and its gains
/// 1, so that its heads look at every position again; `hold:BLOCK` for holding the block's queries and keys as they start; and
/// `rows:INDEX:SHARE` for starting with that share of the power of the table's rows in one pair of characters, `scrambled:INDEX:SHARE` in a
/// function as rough that is no character, see [`reading::implanted`]; and `walk:TIMES` for adding a random walk of that many times the variance of
/// independent steps of the rate, 250 updates at a time, `walk:rows:TIMES` to the table's rows alone and `walk:rest:TIMES` to the matrices alone;
/// `apart:PART` for starting with that part of the mean square of the table's rows not shared by all of them, and `turned` with their mean laid
/// another way, see [`reading::part_rows`] and [`reading::turn_rows`].
#[derive(Default)]
struct Settings {
    whole: bool,
    first: Option<usize>,
    rate: Option<f64>,
    scale: Option<f32>,
    open: Option<usize>,
    hold: Option<usize>,
    walk: Option<(f64, Walkers)>,
    apart: Option<f64>,
    turned: bool,
    rows: Option<(usize, f64, bool)>,
}

impl Settings {
    fn named(text: &str) -> Result<Self> {
        let mut out = Self::default();
        for one in text.split(',') {
            match one.split_once(':') {
                None if one == "half" => {}
                None if one == "whole" => out.whole = true,
                Some(("first", count)) => out.first = Some(count.parse()?),
                Some(("rate", factor)) => out.rate = Some(factor.parse()?),
                Some(("scale", factor)) => out.scale = Some(factor.parse()?),
                Some(("open", block)) => out.open = Some(block.parse()?),
                Some(("hold", block)) => out.hold = Some(block.parse()?),
                Some(("walk", times)) => {
                    let (walkers, times) = times.split_once(':').unwrap_or(("all", times));
                    out.walk = Some((times.parse()?, Walkers::named(walkers)?));
                }
                Some(("apart", part)) => out.apart = Some(part.parse()?),
                None if one == "turned" => out.turned = true,
                Some((kind @ ("rows" | "scrambled"), rest)) => {
                    let (index, share) = rest.split_once(':').ok_or("why standstill: rows:INDEX:SHARE")?;
                    out.rows = Some((index.parse()?, share.parse()?, kind == "scrambled"));
                }
                _ => return Err(format!("why standstill: no setting {one}").into()),
            }
        }
        Ok(out)
    }

    fn triples(&self, data: Divide) -> Divide {
        let Divide { mut seen, held, pairs, hidden } = data;
        if self.whole {
            seen.extend_from_slice(&held[..held.len() - hidden.len()]);
        }
        seen.truncate(self.first.unwrap_or(usize::MAX));
        Divide { seen, held, pairs, hidden }
    }

    /// The weights that a run starts from, `first` those before any update.
    fn weights(&self, shape: Shape, mut weights: Vec<f32>, first: &[f32]) -> Vec<f32> {
        if let Some(block) = self.open {
            for range in [shape.q(block)..shape.k(block), shape.k(block)..shape.v(block)] {
                let size = |weights: &[f32]| weights.iter().map(|weight| weight * weight).sum::<f32>().sqrt();
                let times = size(&weights[range.clone()]) / size(&first[range.clone()]);
                range.for_each(|at| weights[at] = times * first[at]);
            }
            let gains = shape.gains() + block * shape.heads;
            weights[gains..gains + shape.heads].fill(1.0);
        }
        if let Some(apart) = self.apart {
            reading::part_rows(&mut weights, shape, apart);
        }
        if self.turned {
            reading::turn_rows(&mut weights, shape, 1);
        }
        if let Some((index, share, scrambled)) = self.rows {
            reading::implanted(&mut weights, shape, index, share, scrambled.then_some(1));
        }
        let scale = self.scale.unwrap_or(1.0);
        let up = |at: usize| (0..shape.layers).any(|l| (shape.up(l)..shape.down(l)).contains(&at));
        let seen_scale = |at: &usize| *at < shape.gains() && !up(*at);
        (0..weights.len()).filter(seen_scale).for_each(|at| weights[at] *= scale);
        weights
    }
}

/// `change`: the weights that a run by `settings` starts from, as `recipe --save` writes them.
fn change(model: &str, out: &str, settings: &str) -> Result<()> {
    let (dir, update) = parted(model)?;
    let update = update.parse()?;
    let shape = shape_of(dir)?.0;
    let weights = Settings::named(settings)?.weights(shape, saved(dir, shape, update)?, &saved(dir, shape, 0)?);
    written(dir, Path::new(out), update, &weights)
}

fn exits(out: &str, [until, every, after]: [usize; 3], settings: &str, models: &[String]) -> Result<()> {
    let with = Settings::named(settings)?;
    let cuda = Cuda::new()?;
    let mut file = appended(out)?;
    for model in models {
        let (one, orders) = parted(model)?;
        let one = one.to_string_lossy();
        let (dir, update) = parted(&one)?;
        let (shape, seed) = shape_of(dir)?;
        let from: usize = update.parse()?;
        let first = if with.open.is_some() { saved(dir, shape, 0)? } else { Vec::new() };
        let weights = with.weights(shape, saved(dir, shape, from)?, &first);
        let held = with.hold.map(|block| shape.q(block)..shape.v(block));
        let data = with.triples(Divide::hiding(seed, hidden_of(dir)?));
        for order in orders.split(',') {
            let order = if order == "own" { seed } else { order.parse()? };
            let course = training::Course {
                from,
                order,
                until,
                every,
                after,
                rate: 1e-2 * with.rate.unwrap_or(1.0),
                held: held.clone(),
                walk: with.walk,
            };
            let mut line: Value = training::train(&cuda, shape, &weights, &data, &course)?;
            (line["dir"], line["seed"], line["from"], line["order"], line["settings"]) =
                (dir.to_string_lossy().into(), seed.into(), from.into(), order.into(), settings.into());
            println!("{} from {from}, order {order}, {settings}: left at {}", dir.display(), line["left"]);
            writeln!(file, "{line}")?;
        }
    }
    Ok(())
}

/// The root mean square of each matrix, the gains of the attention and the offsets of its turns.
fn sizes(shape: Shape, weights: &[f32]) -> Value {
    let size = |range: std::ops::Range<usize>| {
        let count = range.len() as f64;
        (weights[range].iter().map(|&weight| f64::from(weight).powi(2)).sum::<f64>() / count).sqrt()
    };
    let names = ["query", "key", "value", "out", "up", "down"];
    let mut ranges = editing::matrices(shape).into_iter();
    let table = ranges.next().map(size);
    let blocks: Vec<Value> = (0..shape.layers)
        .map(|_| {
            names.iter().zip(ranges.by_ref()).map(|(name, range)| (name.to_string(), json!(size(range)))).collect()
        })
        .collect();
    json!({"table": table, "blocks": blocks, "gains": weights[shape.gains()..shape.offsets()], "offsets": weights[shape.offsets()..]})
}

/// `blur`: the lifts of a model, and their mean over `draws` walks of `updates` independent steps of the rate, each way.
fn blur(out: &str, [updates, draws, count]: [usize; 3], who: &str, models: &[String]) -> Result<()> {
    let walkers = Walkers::named(who)?;
    let mut file = appended(out)?;
    let size = 1e-2 * (updates as f64).sqrt();
    for model in models {
        let (dir, update) = parted(model)?;
        let (shape, seed) = shape_of(dir)?;
        let kinds = reading::kinds(&Divide::hiding(seed, hidden_of(dir)?));
        let weights = saved(dir, shape, update.parse()?)?;
        let read = |weights: &[f32]| Survey::slowly(weights, shape, &shifts(count), &kinds, threads()).value();
        let mut walked = Vec::new();
        for draw in 0..draws {
            let step: Vec<f64> = Random(0x77616c6b + draw as u64)
                .normals(shape.gains(), size)
                .into_iter()
                .enumerate()
                .map(|(at, one)| if walkers.take(shape, at) { f64::from(one) } else { 0.0 })
                .collect();
            for side in [1.0, -1.0] {
                walked.push(read(&walk(&weights, &step, side)));
            }
        }
        let line = json!({"model": model, "seed": seed, "updates": updates, "walkers": who, "start": read(&weights), "walked": walked});
        writeln!(file, "{line}")?;
    }
    Ok(())
}

/// So many of the shifts `c`, evenly spaced.
fn shifts(count: usize) -> Vec<usize> {
    (0..count).map(|at| (2 * at + 1) * P / (2 * count)).collect()
}

/// `weights` with `side` times `step` added to the first of them.
fn walk(weights: &[f32], step: &[f64], side: f64) -> Vec<f32> {
    let steps = step.iter().copied().chain(std::iter::repeat(0.0));
    weights.iter().zip(steps).map(|(&weight, step)| (f64::from(weight) + side * step) as f32).collect()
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
        ["rows", out, _, ..] => read(out, &args[2..], Read::Rows),
        ["looks", out, _, ..] => read(out, &args[2..], Read::Looks),
        ["sizes", out, _, ..] => read(out, &args[2..], Read::Sizes),
        ["at-b", out, _, ..] => read(out, &args[2..], Read::State(None)),
        ["at-c", shift, out, _, ..] => read(out, &args[3..], Read::State(Some(shift.parse()?))),
        ["change", model, out, settings] => change(model, out, settings),
        ["edit", model, out, what, _, ..] => edit(model, out, what, &args[4..]),
        ["exits", out, until, every, after, which, _, ..] => {
            exits(out, [until.parse()?, every.parse()?, after.parse()?], which, &args[6..])
        }
        ["blur", out, updates, draws, shifts, who, _, ..] => {
            blur(out, [updates.parse()?, draws.parse()?, shifts.parse()?], who, &args[6..])
        }
        ["twins", out, updates, pairs, _, ..] => {
            let (cuda, mut file) = (Cuda::new()?, appended(out)?);
            let (updates, pairs) = (updates.parse()?, pairs.parse()?);
            args[4..].iter().try_for_each(|model| {
                twins::twins(&cuda, model, updates, pairs, &mut |line| Ok(writeln!(file, "{line}")?))
            })
        }
        ["push", out, _, ..] => push(out, &args[2..]),
        _ => Err(
            "usage: why standstill read|at-b|sizes|looks|rows|push OUT.jsonl DIR:UPDATE,... | at-c SHIFT OUT.jsonl DIR:UPDATE,... | \
                  edit DIR:UPDATE OUT lift|character:INDEX|joint FACTOR... | \
                  exits OUT.jsonl UNTIL EVERY AFTER SETTINGS DIR:UPDATE:ORDER,..."
                .into(),
        ),
    }
}
