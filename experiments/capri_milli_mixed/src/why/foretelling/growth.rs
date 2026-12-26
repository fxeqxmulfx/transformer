//! The mechanistic foreteller of the end of the standstill: a Dirichlet character that grows in the table's rows, followed over a few
//! hundred imitated updates and carried on at the rate it grows by.

use super::decided::reports_of;
use super::fits::{Worth, mean, worth};
use super::lines;
use super::record::reports;
use super::tell::Awaited;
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
        println!("{event:?} foretold from {length} imitated updates after {from}: the run, foretold; what grows, its excess, its rate a thousand");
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
                shown += &one.map_or("  -".to_string(), |one| format!("  {} {:.3} {:.2}", one.frequency, one.excess, 1000.0 * one.rate));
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
        let Worth { explained, ranks, interval: [low, high], chance } = worth(&told, &truth, level.unwrap_or(mean(&truth)));
        println!("  R² {explained:.2} [{low:.2}, {high:.2}], chance {chance:.2}, ranks {ranks:.2}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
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
