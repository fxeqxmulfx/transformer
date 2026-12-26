//! Which characters came when, from the lines that `why characters read` wrote.
//!
//! What the last attention at `c` can read of the position of `b` is its state before the last block. A reading
//! of a run *has characters* if there one of them holds [`LEADS`] of the power of the function of the quotient or
//! more, where an even spread gives each 1/48 = 0.021; that one *leads*, and those with [`WINS`] or more are its *winners*.
//! `divisor` is the greatest number that divides 96 and all of the winners: `x` and `x · 5^(96 / divisor)` then look the
//! same through them, so that they can tell the quotient up to `divisor` numbers.
//!
//! `why characters story READINGS.jsonl...` prints of each run every reading, with the share answered of the triples
//! trained on, and in which order the characters came to win.
//!
//! `why characters compare UPDATE FOLDER ARM ARM` takes the runs `FOLDER/ARM-s*.jsonl` of two arms, pairs those of one
//! seed, and prints how far they have the same winners at the update: the correlation over the 48 characters
//! of winning (0 on the mean for sets drawn at random, 1 for equal ones), of the shares, and of the shares of the
//! table's power; how often the same character led first; and the same of the pairs of runs of different seeds, which is what
//! nothing shared gives. `chance` is how often seeds matched at random agree as well as the right ones, of 10,000 draws.

use crate::Result;
use crate::data::Random;
use serde_json::Value;
use std::path::{Path, PathBuf};

const LEADS: f64 = 0.20;
const WINS: f64 = 0.05;
/// The state at `b` before the last of four blocks: after the table and six writes.
const READ: usize = 6;

pub(super) struct Reading {
    pub(super) update: usize,
    pub(super) loss: f64,
    pub(super) seen: f64,
    pub(super) quotient: f64,
    pub(super) characters: Vec<f64>,
    pub(super) waves: Vec<f64>,
    pub(super) table: Vec<f64>,
}

fn numbers(value: &Value) -> Vec<f64> {
    value.as_array().map_or(Vec::new(), |values| values.iter().map(|value| value.as_f64().unwrap_or(0.0)).collect())
}

/// The readings of one run, in the order of their updates.
pub(super) fn readings(file: &Path) -> Result<Vec<Reading>> {
    let mut readings = Vec::new();
    for line in std::fs::read_to_string(file)?.lines() {
        let line: Value = serde_json::from_str(line)?;
        let state = &line["states"][READ];
        readings.push(Reading {
            update: line["update"].as_u64().ok_or("a reading has no update")? as usize,
            loss: line["log"]["train"].as_f64().unwrap_or(f64::NAN),
            seen: line["log"]["seen"].as_f64().unwrap_or(f64::NAN),
            quotient: state["quotient"].as_f64().unwrap_or(0.0),
            characters: numbers(&state["characters"]),
            waves: numbers(&state["waves"]),
            table: numbers(&line["table"]["characters"]),
        });
    }
    readings.sort_by_key(|reading| reading.update);
    Ok(readings)
}

/// The places of the values in falling order, counted from 1 as characters are.
pub(super) fn ranked(values: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (1..=values.len()).collect();
    order.sort_by(|&one, &other| values[other - 1].total_cmp(&values[one - 1]));
    order
}

impl Reading {
    /// The character that leads, if the reading has characters.
    pub(super) fn leader(&self) -> Option<usize> {
        let first = ranked(&self.characters)[0];
        (self.characters[first - 1] >= LEADS).then_some(first)
    }

    /// The winners, the strongest first; none if no character leads.
    pub(super) fn winners(&self) -> Vec<usize> {
        if self.leader().is_none() {
            return Vec::new();
        }
        ranked(&self.characters).into_iter().filter(|character| self.characters[character - 1] >= WINS).collect()
    }
}

fn common_divisor(one: usize, other: usize) -> usize {
    if other == 0 { one } else { common_divisor(other, one % other) }
}

/// The greatest number that divides 96 and all of the characters.
pub(super) fn divisor(characters: &[usize]) -> usize {
    characters.iter().fold(96, |divisor, &character| common_divisor(divisor, character))
}

fn listed(values: &[f64], count: usize, least: f64) -> String {
    let strong = ranked(values).into_iter().take(count).filter(|place| values[place - 1] >= least);
    strong.map(|place| format!("{place}:{:.0}", 100.0 * values[place - 1])).collect::<Vec<_>>().join(" ")
}

pub(super) fn story(files: &[String]) -> Result<()> {
    for file in files {
        let readings = readings(Path::new(file))?;
        println!("{file}");
        println!("  update   loss   seen  1/divisor  quotient  winners at b | waves at b | table");
        let mut came: Vec<(usize, usize)> = Vec::new();
        for reading in &readings {
            let winners = reading.winners();
            for &winner in &winners {
                if came.iter().all(|&(known, _)| known != winner) {
                    came.push((winner, reading.update));
                }
            }
            let share = if winners.is_empty() { "    -".into() } else { format!("{:.3}", 1.0 / divisor(&winners) as f64) };
            println!(
                "  {:6} {:6.3} {:6.3}      {share}    {:6.3}  {} | {} | {}",
                reading.update,
                reading.loss,
                reading.seen,
                reading.quotient,
                if winners.is_empty() { "-".into() } else { listed(&reading.characters, 8, WINS) },
                listed(&reading.waves, 4, 0.08),
                listed(&reading.table, 5, 0.04)
            );
        }
        let order: Vec<String> = came.iter().map(|(character, update)| format!("{character} at {update}")).collect();
        println!("  came: {}", order.join(", "));
    }
    Ok(())
}

/// Pearson's correlation, none if one side is constant.
pub(super) fn correlation(one: &[f64], other: &[f64]) -> Option<f64> {
    let count = one.len() as f64;
    let (mean_one, mean_other) = (one.iter().sum::<f64>() / count, other.iter().sum::<f64>() / count);
    let product: f64 = one.iter().zip(other).map(|(a, b)| (a - mean_one) * (b - mean_other)).sum();
    let squares = |values: &[f64], mean: f64| values.iter().map(|value| (value - mean).powi(2)).sum::<f64>();
    let size = (squares(one, mean_one) * squares(other, mean_other)).sqrt();
    (size > 0.0).then(|| product / size)
}

/// The runs `folder/arm-s*.jsonl`, each with the number after its last `s`.
fn runs(folder: &str, arm: &str) -> Result<Vec<(u64, PathBuf)>> {
    let mut runs = Vec::new();
    for entry in std::fs::read_dir(folder)? {
        let path = entry?.path();
        let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
        let seed = name.strip_prefix(arm).and_then(|rest| rest.strip_prefix("-s")).and_then(|rest| rest.strip_suffix(".jsonl"));
        if let Some(seed) = seed.and_then(|seed| seed.parse().ok()) {
            runs.push((seed, path));
        }
    }
    runs.sort();
    Ok(runs)
}

/// What `compare` looks at in a run: winning, the shares and the table's shares at the update, and who led first.
struct Outcome {
    seed: u64,
    winning: Vec<f64>,
    shares: Vec<f64>,
    table: Vec<f64>,
    first: Option<usize>,
}

fn outcomes(folder: &str, arm: &str, update: usize) -> Result<Vec<Outcome>> {
    let mut outcomes = Vec::new();
    for (seed, file) in runs(folder, arm)? {
        let readings = readings(&file)?;
        let first = readings.iter().filter(|reading| reading.update <= update).find_map(Reading::leader);
        let Some(reading) = readings.into_iter().find(|reading| reading.update == update) else { continue };
        let winners = reading.winners();
        let winning = (1..=reading.characters.len()).map(|character| f64::from(u8::from(winners.contains(&character)))).collect();
        println!("  {arm}-s{seed}: first {first:?}, winners {winners:?}, divisor {}, seen {:.3}", divisor(&winners), reading.seen);
        outcomes.push(Outcome { seed, winning, shares: reading.characters, table: reading.table, first });
    }
    Ok(outcomes)
}

pub(super) fn compare(args: &[String]) -> Result<()> {
    let [update, folder, one, other] = args else {
        return Err("usage: why characters compare UPDATE FOLDER ARM ARM".into());
    };
    let update: usize = update.parse()?;
    let (ones, others) = (outcomes(folder, one, update)?, outcomes(folder, other, update)?);
    let pairs: Vec<(&Outcome, &Outcome)> =
        ones.iter().filter_map(|one| Some((one, others.iter().find(|other| other.seed == one.seed)?))).collect();
    let measures: [(&str, fn(&Outcome, &Outcome) -> Option<f64>); 4] = [
        ("winning", |one, other| correlation(&one.winning, &other.winning)),
        ("shares at b", |one, other| correlation(&one.shares, &other.shares)),
        ("shares of the table", |one, other| correlation(&one.table, &other.table)),
        ("the same first leader", |one, other| Some(f64::from(u8::from(one.first? == other.first?)))),
    ];
    println!("{} pairs of runs of one seed, {one} and {other}, at update {update}", pairs.len());
    for (name, measure) in measures {
        let mean = |values: &[f64]| values.iter().sum::<f64>() / values.len().max(1) as f64;
        let own: Vec<f64> = pairs.iter().filter_map(|(one, other)| measure(one, other)).collect();
        let strange: Vec<f64> = (0..pairs.len())
            .flat_map(|i| (0..pairs.len()).filter(move |&j| j != i).map(move |j| (i, j)))
            .filter_map(|(i, j)| measure(pairs[i].0, pairs[j].1))
            .collect();
        let deviation = (own.iter().map(|value| (value - mean(&own)).powi(2)).sum::<f64>() / (own.len().max(2) - 1) as f64).sqrt();
        let (mut random, mut order) = (Random(1), (0..pairs.len()).collect::<Vec<_>>());
        let mut as_well = 0;
        for _ in 0..10_000 {
            random.shuffle(&mut order);
            let matched: Vec<f64> = (0..pairs.len()).filter_map(|i| measure(pairs[i].0, pairs[order[i]].1)).collect();
            as_well += usize::from(mean(&matched) >= mean(&own) - 1e-12);
        }
        println!(
            "  {name}: {:.2} ± {:.2} (from {:.2} to {:.2}, {} pairs), different seeds {:.2}, chance {:.4}",
            mean(&own),
            deviation / (own.len().max(1) as f64).sqrt(),
            own.iter().copied().fold(f64::INFINITY, f64::min),
            own.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            own.len(),
            mean(&strange),
            as_well as f64 / 10_000.0
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn winners_and_their_divisor() {
        let mut characters = vec![0.0; 48];
        (characters[27], characters[39], characters[11], characters[4]) = (0.7, 0.16, 0.06, 0.04);
        let empty = Vec::new;
        let mut reading =
            Reading { update: 0, loss: 0.0, seen: 0.0, quotient: 0.0, characters, waves: empty(), table: empty() };
        assert_eq!((reading.leader(), reading.winners()), (Some(28), vec![28, 40, 12]));
        assert_eq!((divisor(&[28, 40, 12]), divisor(&[39, 48]), divisor(&[48]), divisor(&[28, 23])), (4, 3, 48, 1));
        reading.characters[27] = 0.19;
        assert!(reading.leader().is_none() && reading.winners().is_empty());
        assert!((correlation(&[1.0, 2.0, 3.0], &[3.0, 5.0, 7.0]).unwrap() - 1.0).abs() < 1e-12);
    }
}
