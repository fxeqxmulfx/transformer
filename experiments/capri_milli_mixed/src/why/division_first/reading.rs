//! `why division-first read THREADS OUT.jsonl DIR[:UPDATE,UPDATE...]...`: what the models saved in the directories know of
//! the quotient `x = a / b` at `b` and at `c`, a JSON line each; without updates, every model of the directory.
//! A model that `OUT.jsonl` has already is passed over.
//!
//! - `readable`: how well a linear readout fitted on half of the pairs of nonzero `a` and `b` gives each character of the quotient on the
//!   other half, and each additive wave of it, `1 − error / power`, and `decoy`, the best of the same functions
//!   twisted by a character of `b`, which are none of the quotient; see `readout.rs`.
//!   `b` is that after blocks 1, 2 and 3, which is what the next block's attention lets `c` see; `c` is after the last attention, before the last FFN, `c` held at
//!   the first of [`SHIFTS`]; and `across` is fitted there at the first [`KNOWN`] of these values and asked at the others.
//! - `routes`: the loss on [`ASKED`] random triples of nonzero `a`, `intact` and with the memory of `b` that `c` reads taken from a pair of the same quotient (`same`) or of another
//!   quotient (`other`).
//! - `held`: the loss and the share answered on the held-out triples of the run's own reports, `a = 0` among them.
//! - `table`: the strongest character and the strongest additive wave of the table's rows with their shares, and how far the rows are apart; see `letters.rs`.
use super::letters::{apart, spectra};
use super::network::{Memory, Network, Place};
use super::readout::{DECOY, PAIRS, drawn, powers, readable, readable_across};
use crate::analysis::{hidden_of, shape_of};
use crate::data::{Divide, Random};
use crate::drift::saved;
use crate::model::P;
use crate::spectral::ORDER;
use crate::{Result, SAMPLE};
use serde_json::{Value, json};
use std::collections::HashSet;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// The values of `c` that the states at `c` are read for.
const SHIFTS: [usize; 12] = [3, 11, 20, 31, 42, 50, 59, 66, 73, 80, 87, 94];
/// How many of them `across` is fitted on, and on how many pairs it is.
const KNOWN: usize = 8;
const ACROSS: usize = 3072;
/// The random triples of `routes`.
const ASKED: usize = 4096;

/// The states of `places` after write `write`, side by side.
fn after(places: &[Place], width: usize, write: usize) -> Vec<f32> {
    places.iter().flat_map(|place| place.states[write * width..][..width].iter().copied()).collect()
}

/// The best of `values` and its number, counted from 1.
pub(super) fn largest(values: &[f64]) -> (usize, f64) {
    values.iter().enumerate().fold((0, f64::MIN), |best, (at, &one)| if one > best.1 { (at + 1, one) } else { best })
}

fn told(readout: &[f64], decoy: &[f64]) -> Value {
    let short = |values: &[f64]| values.iter().map(|one| (one * 1e3).round() / 1e3).collect::<Vec<_>>();
    json!({ "quotient": short(readout), "decoy": largest(decoy).1 })
}

/// The hits and the loss of the answer `sum` by the scores `scores`.
fn rated(scores: &[f32], sum: usize) -> [f64; 2] {
    let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let total: f64 = scores.iter().map(|&score| f64::from(score - top).exp()).sum();
    let best = (0..P).max_by(|&one, &other| scores[one].total_cmp(&scores[other])).unwrap();
    [f64::from(u8::from(best == sum)), f64::from(top - scores[sum]) + total.ln()]
}

/// The places of the numerators and of the pairs `(a, b)`, by the logarithms, the pairs of the numerator 0 after the others.
struct Places {
    numerators: Vec<Memory>,
    pairs: Vec<Place>,
}

impl Places {
    fn new(network: &Network) -> Self {
        let powers = powers();
        let numerators: Vec<Memory> =
            powers.iter().chain(&[0]).map(|&number| network.place(number, 0, &[]).memory).collect();
        let pair = |pair: usize| network.place(powers[pair % ORDER], 1, &[&numerators[pair / ORDER]]);
        let pairs = (0..PAIRS + ORDER).map(pair).collect();
        Places { numerators, pairs }
    }

    /// The place of `shift` after the numerator and the denominator of the pair `pair`.
    fn at_shift(&self, network: &Network, pair: usize, shift: usize) -> Place {
        network.place(shift, 2, &[&self.numerators[pair / ORDER], &self.pairs[pair].memory])
    }
}

/// The losses on random triples, intact and with the memory of `b` from another pair of the same quotient and of another one.
fn routes(network: &Network, places: &Places) -> Value {
    let (powers, mut random) = (powers(), Random(0x726f757465730001));
    let mut sums = [0f64; 3];
    for _ in 0..ASKED {
        let (numerator, denominator, shift) = (random.below(ORDER), random.below(ORDER), random.below(P));
        let quotient = (numerator + ORDER - denominator) % ORDER;
        let other = (quotient + 1 + random.below(ORDER - 1)) % ORDER;
        let sum = (powers[quotient] + shift) % P;
        let of = |quotient: usize, denominator: usize| (quotient + denominator) % ORDER * ORDER + denominator;
        let seen = [of(quotient, denominator), of(quotient, random.below(ORDER)), of(other, random.below(ORDER))];
        for (total, pair) in sums.iter_mut().zip(seen) {
            let memories = [&places.numerators[numerator], &places.pairs[pair].memory];
            *total += rated(&network.scores(&network.place(shift, 2, &memories)), sum)[1] / ASKED as f64;
        }
    }
    json!({ "intact": sums[0], "same": sums[1], "other": sums[2] })
}

/// The loss and the share answered on the held-out triples of the reports of the run in `directory`.
fn held(network: &Network, places: &Places, directory: &Path) -> Result<Value> {
    let (data, logs) = (Divide::hiding(shape_of(directory)?.1, hidden_of(directory)?), crate::analysis::logs());
    let others = data.held.len() - data.hidden.len();
    let rows = &data.held[..SAMPLE.min(others)];
    let mut sums = [0f64; 2];
    for &[a, b, c, q] in rows {
        let numerator = if a == 0 { ORDER } else { logs[a as usize] };
        let place = places.at_shift(network, numerator * ORDER + logs[b as usize], c as usize);
        let one = rated(&network.scores(&place), q as usize);
        (0..2).for_each(|at| sums[at] += one[at] / rows.len() as f64);
    }
    Ok(json!({ "accuracy": sums[0], "loss": sums[1] }))
}

/// The reading of the model saved in `directory` at `update`.
fn read(directory: &Path, update: usize) -> Result<Value> {
    let (shape, _) = shape_of(directory)?;
    let weights = saved(directory, shape, update)?;
    let table = spectra(&weights, shape).map(|shares| largest(&shares));
    let apart = apart(&weights, shape);
    let network = Network::new(shape, weights);
    let (width, places, pairs) = (shape.width, Places::new(&network), drawn(PAIRS));
    let readout = |states: &[f32]| told(&readable(states, width, &pairs, 0), &readable(states, width, &pairs, DECOY));
    let at_second = |block: usize| -> Vec<f32> {
        pairs.iter().flat_map(|&pair| places.pairs[pair].states[2 * block * width..][..width].to_vec()).collect()
    };
    // Before the last FFN.
    let last = 2 * shape.layers - 1;
    let at_shift = |pairs: &[usize], shift: usize| -> Vec<f32> {
        let all: Vec<Place> = pairs.iter().map(|&pair| places.at_shift(&network, pair, shift)).collect();
        after(&all, width, last)
    };
    let few = &pairs[..ACROSS];
    let across = |twist: usize, states: &[f32]| readable_across(states, width, few, KNOWN, twist);
    let many: Vec<f32> = SHIFTS.iter().flat_map(|&shift| at_shift(few, shift)).collect();
    Ok(json!({
        "directory": directory.display().to_string(),
        "update": update,
        "readable": {
            "b": (1..shape.layers).map(|block| readout(&at_second(block))).collect::<Vec<_>>(),
            "c": readout(&at_shift(&pairs, SHIFTS[0])),
            "across": told(&across(0, &many), &across(DECOY, &many)),
        },
        "routes": routes(&network, &places),
        "held": held(&network, &places, directory)?,
        "table": { "character": table[0], "wave": table[1], "apart": apart },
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

/// `numerator / denominator` by the table of inverses.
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
