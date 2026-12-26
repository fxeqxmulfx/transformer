//! The mechanistic foreteller of the end of the standstill: a Dirichlet character that grows in the table's rows, followed over a few
//! hundred imitated updates and carried on at the rate it grows by.

use super::decided::reports_of;
use super::fits::{Ridge, Worth, mean, worth};
use super::lines;
use super::record::reports;
use super::tell::{Awaited, Seed};
use crate::Result;
use serde_json::Value;
use std::path::Path;

/// The share that a character of frequency below 48 has of rows drawn at random; the character of frequency 48, which is its own
/// mirror, has half of it.
const AT_RANDOM: f64 = 2.0 / 96.0;
/// The reports of a window, 250 updates apart.
const WINDOW: usize = 4;

/// What the foreteller goes by, set on the fitting seeds.
#[derive(Clone, Copy, Debug)]
pub struct Rule {
    /// A character counts as growing from this much above its share at random.
    pub seen_from: f64,
    /// It has grown up at this much above its share at random.
    pub grown: f64,
    /// The updates to the event when no character is seen to grow.
    pub otherwise: f64,
}

/// A character seen to grow: its frequency, how much it has above its share at random, and its rate, of the logarithm of that an update.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Growing {
    frequency: usize,
    excess: f64,
    rate: f64,
}

/// The slope of `values` at `places`.
fn slope(places: &[f64], values: &[f64]) -> f64 {
    let (middle, level) = (mean(places), mean(values));
    let product: f64 = places.iter().zip(values).map(|(place, value)| (place - middle) * (value - level)).sum();
    product / places.iter().map(|place| (place - middle).powi(2)).sum::<f64>()
}

/// The characters that grow in the last reports of `rows`, a list of 48 shares for each.
fn growing(rows: &[Vec<f64>], every: f64, seen_from: f64) -> Vec<Growing> {
    let window = &rows[rows.len().saturating_sub(WINDOW)..];
    let places: Vec<f64> = (0..window.len()).map(|at| at as f64 * every).collect();
    let of = |at: usize| {
        let random = if at == 47 { AT_RANDOM / 2.0 } else { AT_RANDOM };
        let excess: Vec<f64> = window.iter().map(|row| row[at] - random).collect();
        let last = mean(&excess[excess.len().saturating_sub(2)..]);
        // Below a fifth of the least excess that counts, the logarithm is of noise.
        let logs: Vec<f64> = excess.iter().map(|value| value.max(seen_from / 5.0).ln()).collect();
        let rate = slope(&places, &logs);
        (last >= seen_from && rate > 0.0).then_some(Growing { frequency: at + 1, excess: last, rate })
    };
    (0..48).filter_map(of).collect()
}

/// The update of the event, foretold after the reports `rows`, the last of them at `now`.
fn foretold(rows: &[Vec<f64>], now: f64, every: f64, rule: Rule) -> (f64, Option<Growing>) {
    let wait = |one: &Growing| ((rule.grown / one.excess).ln() / one.rate).max(0.0);
    let first = growing(rows, every, rule.seen_from).into_iter().min_by(|one, other| wait(one).total_cmp(&wait(other)));
    // A character that grows ever so slowly tells no more than none.
    (now + first.as_ref().map_or(rule.otherwise, |one| wait(one).min(rule.otherwise)), first)
}

fn rows_of(line: &Value) -> Vec<Vec<f64>> {
    let row = |row: &Value| row.as_array().map_or(Vec::new(), |all| all.iter().filter_map(Value::as_f64).collect());
    line["rows"].as_array().map_or(Vec::new(), |all| all.iter().map(row).collect())
}

/// The median.
fn middle(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// `imitate`: from the repeats of each run from one update in `file`, the event of the run itself, foretold from their first `length`
/// updates, the mean over the repeats of the logarithm of what each foretells; `level` is the mean of `ln` of the times of the
/// fitting seeds.
pub fn imitate(runs: &Path, event: Awaited, file: &Path, length: usize, rule: Rule, level: Option<f64>) -> Result<()> {
    let all = lines(file)?;
    let mut names: Vec<(&str, u64)> =
        all.iter().filter_map(|line| Some((line["run"].as_str()?, line["from"].as_u64()?))).collect();
    names.sort_unstable();
    names.dedup();
    let mut starts: Vec<u64> = names.iter().map(|name| name.1).collect();
    starts.sort_unstable();
    starts.dedup();
    for from in starts {
        println!(
            "{event:?} foretold from {length} imitated updates after {from}: the run, foretold; what grows, its excess, its rate a thousand"
        );
        let (mut told, mut truth, mut grown_at) = (Vec::new(), Vec::new(), Vec::new());
        for (name, _) in names.iter().filter(|name| name.1 == from) {
            let time = event.time(&reports(&runs.join(name))?) as f64;
            let now = from as f64 + length as f64;
            if time <= now {
                continue;
            }
            let mine = |line: &&Value| line["run"].as_str() == Some(name) && line["from"].as_u64() == Some(from);
            let mut logs = Vec::new();
            let mut shown = String::new();
            for line in all.iter().filter(mine) {
                let (reports, rows) = (reports_of(line), rows_of(line));
                let own = event.time(&reports);
                if let Some(at) = reports.iter().position(|report| report.update == own) {
                    grown_at.push(rows[at].iter().copied().fold(0.0, f64::max) - AT_RANDOM);
                }
                let count = (length / crate::EVERY).min(rows.len());
                let (guess, one) = foretold(&rows[..count], now, crate::EVERY as f64, rule);
                logs.push(guess.ln());
                shown += &one.map_or("  -".to_string(), |one| {
                    format!("  {} {:.3} {:.2}", one.frequency, one.excess, 1000.0 * one.rate)
                });
            }
            let guess = mean(&logs);
            println!("  {name}  {:6.2}  {:6.2} {shown}", time / 1000.0, guess.exp() / 1000.0);
            told.push(guess);
            truth.push(time.ln());
        }
        if !grown_at.is_empty() {
            println!("  the largest character's excess at the event of the repeats, middle {:.3}", middle(grown_at));
        }
        if told.len() < 5 {
            continue;
        }
        let waits: Vec<f64> = truth.iter().map(|time| time.exp() - from as f64 - length as f64).collect();
        println!("  {} seeds; the middle wait is {:.0} updates", told.len(), middle(waits));
        let Worth { explained, ranks, interval: [low, high], chance } =
            worth(&told, &truth, level.unwrap_or(mean(&truth)));
        println!("  R² {explained:.2} [{low:.2}, {high:.2}], chance {chance:.2}, ranks {ranks:.2}");
    }
    Ok(())
}

/// How fast the characters of the rows part: the slope, a thousand updates, of `ln` of the standard deviation of the shares of the 47 characters that
/// are not their own mirror.
fn parting(rows: &[Vec<f64>], every: f64) -> f64 {
    let spread = |row: &Vec<f64>| {
        let middle = mean(&row[..47]);
        mean(&row[..47].iter().map(|share| (share - middle).powi(2)).collect::<Vec<_>>()).sqrt().ln()
    };
    let places: Vec<f64> = (0..rows.len()).map(|at| at as f64 * every / 1000.0).collect();
    slope(&places, &rows.iter().map(spread).collect::<Vec<_>>())
}

/// Of each repeat in `file` whose run still waits for its event `length` updates on: the run, how fast the characters part in those updates, and
/// `ln` of the time of the run itself.
fn partings(runs: &Path, event: Awaited, file: &Path, length: usize) -> Result<Vec<(String, f64, f64)>> {
    let mut all = Vec::new();
    for line in lines(file)? {
        let (Some(run), Some(from)) = (line["run"].as_str(), line["from"].as_u64()) else { continue };
        let time = event.time(&reports(&runs.join(run))?);
        let (rows, count) = (rows_of(&line), length / crate::EVERY);
        if time > from as usize + length && rows.len() >= count {
            all.push((run.to_string(), parting(&rows[..count], crate::EVERY as f64), (time as f64).ln()));
        }
    }
    Ok(all)
}

/// `part`: a line fitted from how fast the characters part in the repeats of `fitting` to the times of their runs, and what it tells of the
/// runs repeated in `testing`.
pub fn part(runs: &Path, event: Awaited, length: usize, fitting: &Path, testing: &Path) -> Result<()> {
    let (known, asked) = (partings(runs, event, fitting, length)?, partings(runs, event, testing, length)?);
    let columns = |all: &[(String, f64, f64)]| -> (Vec<Vec<f64>>, Vec<f64>) {
        all.iter().map(|one| (vec![one.1], one.2)).unzip()
    };
    let ((rates, times), (asked_rates, truth)) = (columns(&known), columns(&asked));
    let line = Ridge::new(&rates, &times, 1e-9);
    println!(
        "{event:?} told from how fast the characters part in {length} imitated updates; {} repeats to fit",
        known.len()
    );
    let told: Vec<f64> = asked_rates.iter().map(|row| line.foretold(row)).collect();
    for ((run, rate, time), told) in asked.iter().zip(&told) {
        println!(
            "  {run}  parting {rate:6.3} a thousand  {:6.2}  told {:6.2}",
            time.exp() / 1000.0,
            told.exp() / 1000.0
        );
    }
    if told.len() > 4 {
        let Worth { explained, ranks, interval: [low, high], chance } = worth(&told, &truth, mean(&times));
        println!(
            "  R² {explained:.2} [{low:.2}, {high:.2}], chance {chance:.2}, ranks {ranks:.2}, {} repeats",
            told.len()
        );
    }
    Ok(())
}

/// `winners`: the largest character of the rows at the first character `C`, in each repeat in `file` and in its run, there at the first reading after `C`; and the share of the
/// pairs of runs from one checkpoint that have the same.
pub fn winners(readings: &Path, runs: &Path, file: &Path) -> Result<()> {
    let largest = |shares: &[f64]| {
        (0..shares.len()).max_by(|&one, &other| shares[one].total_cmp(&shares[other])).map_or(0, |at| at + 1)
    };
    let mut all: Vec<(String, Vec<usize>)> = Vec::new();
    for line in lines(file)? {
        let run = line["run"].as_str().unwrap_or("").to_string();
        let (reports, rows) = (reports_of(&line), rows_of(&line));
        let came = Awaited::Character.time(&reports);
        let Some(at) = reports.iter().position(|report| report.update == came) else { continue };
        if !all.iter().any(|one| one.0 == run) {
            let seed = Seed::new(readings, &runs.join(&run))?;
            let own = seed.first_after(Awaited::Character.time(&seed.reports)).and_then(|update| seed.reading(update));
            all.push((
                run.clone(),
                own.map(|reading| super::features::largest(&reading["tableCharacters"]).1).into_iter().collect(),
            ));
        }
        all.iter_mut().filter(|one| one.0 == run).for_each(|one| one.1.push(largest(&rows[at])));
    }
    let (mut same, mut pairs) = (0, 0);
    for (run, winners) in &all {
        println!("  {run}  {winners:?}");
        for one in 0..winners.len() {
            for other in 0..one {
                same += usize::from(winners[one] == winners[other]);
                pairs += 1;
            }
        }
    }
    println!("the same largest character in {same} of {pairs} pairs from one checkpoint");
    Ok(())
}

#[cfg(test)]
mod tests {
    /// The shares part by a factor of e every 2,000 updates.
    #[test]
    fn characters_part_at_the_rate_they_were_given() {
        let row =
            |at: usize| (0..48).map(|k| AT_RANDOM + 1e-4 * (k as f64).sin() * (at as f64 * 0.125).exp()).collect();
        let rows: Vec<Vec<f64>> = (0..6).map(row).collect();
        assert!((parting(&rows, 250.0) - 0.5).abs() < 1e-9);
    }

    use super::*;

    /// Character 7 doubles its excess every 500 updates from 0.01, the others stay at random: it is at 0.08 after 1,500 more.
    #[test]
    fn a_growing_character_is_carried_on() {
        let row = |at: usize| {
            let mut row = vec![AT_RANDOM; 48];
            row[6] += 0.01 * 2f64.powf((at as f64 - 3.0) / 2.0);
            row[47] = AT_RANDOM / 2.0;
            row
        };
        let rows: Vec<Vec<f64>> = (0..4).map(row).collect();
        let one = growing(&rows, 250.0, 0.006)[0];
        assert_eq!(one.frequency, 7);
        assert!((one.rate - 2f64.ln() / 500.0).abs() < 1e-9);
        let rule = Rule { seen_from: 0.006, grown: 0.08, otherwise: 9000.0 };
        let (time, _) = foretold(&rows, 11_000.0, 250.0, rule);
        // The excess is the mean of the last two reports, 125 updates or so behind the last.
        assert!((time - 12_500.0).abs() < 150.0, "{time}");
        assert_eq!(foretold(&rows[..1], 11_000.0, 250.0, Rule { seen_from: 0.02, ..rule }), (20_000.0, None));
    }
}
