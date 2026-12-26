//! `why division-first read THREADS OUT.jsonl DIR[:UPDATE,UPDATE...]...`: what the models saved in the directories know of
//! the quotient `x = a / b` at `b` and at `c`, a JSON line each; without updates, every model of the directory.
//! A model that `OUT.jsonl` has already is passed over. All of it is on nonzero `a`.
//!
//! - `b` and `c`: at that position, after the table and after each of the eight writes, the share of the state's power
//!   that is an interaction of `a` and `b`, and of that the share `quotient` that is a function of `a / b`, `chance` and
//!   `highest`, the mean and the largest of the 48 twists, and `characters`, the three largest characters of the
//!   quotient; see `shares.rs`. At `c` it is the mean over [`SHIFTS`], `c` held.
//! - `readable`: how well a linear readout fitted on half of the pairs gives the characters of the quotient on the
//!   other half, `1 − error / power`: the three best, and `decoy`, the best of the same characters twisted, which is chance.
//!   At `b` after blocks 1, 2 and 3, which is what the next block's attention lets `c` see, and at `c`
//!   after the last attention, before the last FFN.
//! - `routes`: the score on [`ASKED`] random triples, `intact` and with the memories that `c` reads taken from another
//!   window: that of `b` from a pair of the same quotient (`same`); that of `b` from a pair of another
//!   quotient `x'` (`other`; `follows` rates the answer `x' + c`); that of `a` from another window (`numerator`); and both from
//!   one pair of the same quotient (`both`). Each is the share answered and the mean loss.
use super::network::{Memory, Network, Place};
use super::shares::{DECOY, PAIRS, Shares, TWISTS, readable, shares};
use crate::Result;
use crate::analysis::shape_of;
use crate::data::Random;
use crate::drift::saved;
use crate::model::P;
use crate::spectral::ORDER;
use serde_json::{Value, json};
use std::collections::HashSet;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// The values of `c` that the states at `c` are read for.
const SHIFTS: [usize; 4] = [3, 31, 59, 87];
/// The random triples of `routes`.
const ASKED: usize = 4096;

/// `5^log` modulo 97 of each logarithm.
pub(super) fn powers() -> Vec<usize> {
    let mut power = 1;
    (0..ORDER)
        .map(|_| {
            let now = power;
            power = power * 5 % P;
            now
        })
        .collect()
}

/// The states of `places` after write `write`, side by side.
fn after(places: &[Place], width: usize, write: usize) -> Vec<f32> {
    places.iter().flat_map(|place| place.states[write * width..][..width].iter().copied()).collect()
}

/// The largest `count` of `values`, each with its place counted from 1.
fn largest(values: &[f64], count: usize) -> Vec<(usize, f64)> {
    let mut ranked: Vec<(usize, f64)> = values.iter().enumerate().map(|(at, &value)| (at + 1, value)).collect();
    ranked.sort_by(|one, other| other.1.total_cmp(&one.1));
    ranked.truncate(count);
    ranked
}

fn described(all: &[Shares]) -> Value {
    let mean = |of: &dyn Fn(&Shares) -> f64| all.iter().map(of).sum::<f64>() / all.len() as f64;
    let characters: Vec<f64> = (0..ORDER / 2).map(|at| mean(&|one| one.characters[at])).collect();
    json!({
        "interaction": mean(&|one| one.interaction),
        "quotient": mean(&|one| one.quotient),
        "chance": mean(&|one| one.twisted.iter().sum::<f64>() / TWISTS as f64),
        "highest": mean(&|one| largest(&one.twisted, 1)[0].1),
        "characters": largest(&characters, 3),
    })
}

fn readout(states: &[f32], width: usize) -> Value {
    let decoy = largest(&readable(states, width, DECOY), 1)[0].1;
    json!({ "characters": largest(&readable(states, width, 0), 3), "decoy": decoy })
}

/// The hits and the loss of the answer `sum` by the scores `scores`.
fn rated(scores: &[f32], sum: usize) -> [f64; 2] {
    let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let total: f64 = scores.iter().map(|&score| f64::from(score - top).exp()).sum();
    let best = (0..P).max_by(|&one, &other| scores[one].total_cmp(&scores[other])).unwrap();
    [f64::from(u8::from(best == sum)), f64::from(top - scores[sum]) + total.ln()]
}

fn routes(network: &Network, numerators: &[Memory], pairs: &[Place]) -> Value {
    let (powers, mut random) = (powers(), Random(0x726f757465730001));
    let mut sums = [[0f64; 2]; 6];
    for _ in 0..ASKED {
        let (numerator, denominator, shift) = (random.below(ORDER), random.below(ORDER), random.below(P));
        let quotient = (numerator + ORDER - denominator) % ORDER;
        let other_quotient = (quotient + 1 + random.below(ORDER - 1)) % ORDER;
        let (one, two, three) = (random.below(ORDER), random.below(ORDER), random.below(ORDER));
        let own = &pairs[numerator * ORDER + denominator].memory;
        let same = &pairs[(quotient + one) % ORDER * ORDER + one].memory;
        let other = &pairs[(other_quotient + two) % ORDER * ORDER + two].memory;
        let score = |first: &Memory, second: &Memory| network.scores(&network.place(shift, 2, &[first, second]));
        let (right, wrong) = ((powers[quotient] + shift) % P, (powers[other_quotient] + shift) % P);
        let swapped = score(&numerators[numerator], other);
        let rows = [
            rated(&score(&numerators[numerator], own), right),
            rated(&score(&numerators[numerator], same), right),
            rated(&swapped, right),
            rated(&swapped, wrong),
            rated(&score(&numerators[three], own), right),
            rated(&score(&numerators[(quotient + one) % ORDER], same), right),
        ];
        for (sum, row) in sums.iter_mut().zip(rows) {
            (0..2).for_each(|at| sum[at] += row[at] / ASKED as f64);
        }
    }
    json!({ "intact": sums[0], "same": sums[1], "other": sums[2], "follows": sums[3], "numerator": sums[4], "both": sums[5] })
}

/// The reading of the model saved in `directory` at `update`.
fn read(directory: &Path, update: usize) -> Result<Value> {
    let (shape, _) = shape_of(directory)?;
    let network = Network::new(shape, saved(directory, shape, update)?);
    let (width, writes, powers) = (shape.width, 2 * shape.layers + 1, powers());
    let numerators: Vec<Memory> = powers.iter().map(|&number| network.place(number, 0, &[]).memory).collect();
    let pairs: Vec<Place> =
        (0..PAIRS).map(|pair| network.place(powers[pair % ORDER], 1, &[&numerators[pair / ORDER]])).collect();
    let mut at_shift: Vec<Vec<Shares>> = (0..writes).map(|_| Vec::new()).collect();
    let mut readable_shift = Value::Null;
    for (number, &shift) in SHIFTS.iter().enumerate() {
        let places: Vec<Place> =
            (0..PAIRS).map(|pair| network.place(shift, 2, &[&numerators[pair / ORDER], &pairs[pair].memory])).collect();
        (0..writes).for_each(|write| at_shift[write].push(shares(&after(&places, width, write), width)));
        if number == 0 {
            readable_shift = readout(&after(&places, width, writes - 2), width);
        }
    }
    let of_pairs = |write: usize| after(&pairs, width, write);
    let blocks: Vec<Value> = (1..shape.layers).map(|block| readout(&of_pairs(2 * block), width)).collect();
    Ok(json!({
        "directory": directory.display().to_string(),
        "update": update,
        "b": (0..writes).map(|write| described(&[shares(&of_pairs(write), width)])).collect::<Vec<_>>(),
        "c": at_shift.iter().map(|all| described(all)).collect::<Vec<_>>(),
        "readable": { "b": blocks, "c": readable_shift },
        "routes": routes(&network, &numerators, &pairs),
    }))
}

/// The updates of the models saved in `directory`, in their order.
pub(super) fn updates_of(directory: &Path) -> Result<Vec<usize>> {
    let mut updates = Vec::new();
    for entry in std::fs::read_dir(directory)? {
        let name = entry?.file_name().to_string_lossy().into_owned();
        if let Some(update) = name.strip_prefix("weights-").and_then(|rest| rest.strip_suffix(".f32")) {
            updates.push(update.parse()?);
        }
    }
    updates.sort_unstable();
    Ok(updates)
}

/// The lines of `path`, none if there is no such file.
pub(super) fn lines_of(path: &Path) -> Result<Vec<Value>> {
    let text = if path.exists() { std::fs::read_to_string(path)? } else { String::new() };
    Ok(text.lines().map(serde_json::from_str).collect::<std::result::Result<_, _>>()?)
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let [threads, out, directories @ ..] = args else {
        return Err("usage: why division-first read THREADS OUT.jsonl DIR[:UPDATE,UPDATE...]...".into());
    };
    let key = |line: &Value| (line["directory"].as_str().unwrap_or("").to_string(), line["update"].as_u64());
    let known: HashSet<_> = lines_of(Path::new(out))?.iter().map(key).collect();
    let mut models: Vec<(PathBuf, usize)> = Vec::new();
    for directory in directories {
        let (path, updates) = match directory.split_once(':') {
            Some((path, updates)) => {
                (PathBuf::from(path), updates.split(',').map(str::parse).collect::<std::result::Result<_, _>>()?)
            }
            None => (PathBuf::from(directory), updates_of(Path::new(directory))?),
        };
        let new = |&update: &usize| !known.contains(&(path.display().to_string(), Some(update as u64)));
        models.extend(updates.into_iter().filter(new).map(|update| (path.clone(), update)));
    }
    let file = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(out)?);
    let (next, failure) = (AtomicUsize::new(0), Mutex::new(None::<String>));
    std::thread::scope(|scope| {
        for _ in 0..threads.parse().unwrap_or(1usize) {
            scope.spawn(|| {
                while let Some((directory, update)) = models.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let done = read(directory, *update).and_then(|line| Ok(writeln!(file.lock().unwrap(), "{line}")?));
                    if let Err(error) = done {
                        *failure.lock().unwrap() = Some(format!("{} at {update}: {error}", directory.display()));
                    }
                }
            });
        }
    });
    match failure.into_inner().unwrap() {
        Some(error) => Err(error.into()),
        None => Ok(println!("{} models read into {out}", models.len())),
    }
}

/// The inverse of each number, as the training's windows need it.
pub(super) fn quotient(inverse: &[u32], numerator: u32, denominator: u32) -> u32 {
    numerator * inverse[denominator as usize] % P as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_powers_run_through_the_nonzero_numbers() {
        let powers = powers();
        let logs = crate::analysis::logs();
        assert!((0..ORDER).all(|log| logs[powers[log]] == log));
        let inverse = crate::data::inverses();
        assert_eq!(quotient(&inverse, 6, 3), 2);
        // `log (a / b) = log a − log b`.
        let (numerator, denominator) = (powers[70] as u32, powers[90] as u32);
        assert_eq!(logs[quotient(&inverse, numerator, denominator) as usize], (70 + ORDER - 90) % ORDER);
    }
}
