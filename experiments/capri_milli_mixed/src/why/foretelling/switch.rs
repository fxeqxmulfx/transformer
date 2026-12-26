//! The foretellers of the switch that are fitted to nothing or to one number: the crowded rows, the wave that grows in the rows, and the law
//! of the clock's share.

use super::features::{OF_WEIGHTS, largest, of_weights};
use super::fits::{correlation, mean};
use super::tell::{Awaited, LAST, Seed, seeds};
use crate::Result;
use std::path::Path;

/// The share of the rows' power in one character from which the rows count as crowded.
const CROWDED: f64 = 0.17;
/// The share that a wave has of rows drawn at random.
const AT_RANDOM: f64 = 2.0 / 97.0;
/// A wave counts as growing from this much above that, and has grown up at `GROWN` above it.
const SEEN_FROM: f64 = 0.006;
const GROWN: f64 = 0.075;
/// How far apart the readings are that a rate is read off, and how many.
const APART: usize = 10_000;
const READINGS: usize = 3;
/// `g` of the law `balance' = g · share`, an update, of seed 4 in `capri_milli_mixed/README.md`.
const PACE: f64 = 0.63e-3;
/// The clock's share of itself and the table at which half of the hidden pairs are right, of the same seed.
const HALF_RIGHT: f64 = 0.71;

/// The share of the pairs of seeds whose times differ that are told in the right order, a tie counting half.
pub fn in_order(foretold: &[f64], times: &[f64]) -> f64 {
    let (mut right, mut pairs) = (0.0, 0.0);
    for one in 0..times.len() {
        for other in 0..times.len() {
            if times[one] < times[other] {
                pairs += 1.0;
                right += if foretold[one] < foretold[other] { 1.0 } else if foretold[one] == foretold[other] { 0.5 } else { 0.0 };
            }
        }
    }
    right / pairs
}

/// The update of the switch by the largest wave of the rows, carried on from the last readings.
fn by_wave(seed: &Seed, update: usize) -> Option<f64> {
    let excess: Vec<(f64, f64)> = (0..READINGS)
        .filter_map(|back| {
            let at = update.checked_sub(back * APART)?;
            Some((at as f64, largest(&seed.reading(at)?["tableWaves"]).0 - AT_RANDOM))
        })
        .collect();
    let now = excess.first()?.1;
    if now < SEEN_FROM || excess.len() < 2 {
        return Some(LAST as f64);
    }
    let places: Vec<f64> = excess.iter().map(|one| one.0).collect();
    let logs: Vec<f64> = excess.iter().map(|one| one.1.max(SEEN_FROM / 5.0).ln()).collect();
    let (middle, level) = (mean(&places), mean(&logs));
    let product: f64 = places.iter().zip(&logs).map(|(place, log)| (place - middle) * (log - level)).sum();
    let rate = product / places.iter().map(|place| (place - middle).powi(2)).sum::<f64>();
    let wait = if rate > 0.0 { (GROWN / now).ln().max(0.0) / rate } else { f64::INFINITY };
    Some((update as f64 + wait).min(LAST as f64))
}

/// The time that `balance' = PACE · share` takes from `balance = ln (A² / T²)` to [`HALF_RIGHT`]: `balance − e^(−balance)` goes up at one rate.
fn by_law(balance: f64, update: usize) -> f64 {
    let end = (HALF_RIGHT / (1.0 - HALF_RIGHT)).ln();
    let of = |balance: f64| balance - (-balance).exp();
    (update as f64 + ((of(end) - of(balance)) / PACE).max(0.0)).min(LAST as f64)
}

/// The switch of the seeds still at risk at each update, told by each foreteller.
pub fn switch(readings: &Path, runs: &Path, list: &str, updates: &[usize]) -> Result<()> {
    let seeds = seeds(readings, runs, list)?;
    let place = |name: &str| OF_WEIGHTS.iter().position(|one| *one == name).unwrap();
    for &update in updates {
        println!("the switch told at {update}: run, its time, the largest character of the rows; by the wave; by the law of the share");
        let (mut times, mut told) = (Vec::new(), [Vec::new(), Vec::new(), Vec::new()]);
        let (mut right, mut count) = (0, 0);
        for seed in &seeds {
            let time = Awaited::Switch.time(&seed.reports);
            let done = seed.reports.last().is_some_and(|report| report.update >= LAST || time < LAST);
            let (Some(reading), true) = (seed.reading(update), done && time > update) else { continue };
            let features = of_weights(reading);
            let crowded = features[place("rowsCharacter")];
            let (wave, law) = (by_wave(seed, update).unwrap_or(LAST as f64), by_law(features[place("balance")], update));
            let shown = |time: f64| if time < LAST as f64 { format!("{:6.1}", time / 1000.0) } else { "   160".to_string() };
            println!("  {}  {}  {crowded:.3}  {}  {}", seed.name, shown(time as f64), shown(wave), shown(law));
            right += usize::from((crowded < CROWDED) == (time < LAST));
            count += 1;
            times.push(time as f64);
            told.iter_mut().zip([crowded, wave, law]).for_each(|(all, one)| all.push(one));
        }
        if count < 3 {
            continue;
        }
        println!("  crowded rows: {right} of {count} right about a switch by {LAST}");
        for (name, told) in ["the largest character", "the wave carried on", "the law of the share"].iter().zip(&told) {
            println!("  {name:22} pairs in order {:.2}, correlation {:.2}", in_order(told, &times), correlation(told, &times));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pairs_in_order_are_counted() {
        // Of the pairs (1, 2), (1, 9) and (1, 9), (2, 9) and (2, 9), the last two seeds being cut off alike.
        assert_eq!(in_order(&[1.0, 2.0, 3.0, 4.0], &[1.0, 2.0, 9.0, 9.0]), 1.0);
        assert_eq!(in_order(&[4.0, 2.0, 3.0, 3.0], &[1.0, 2.0, 9.0, 9.0]), 0.4);
        assert_eq!(in_order(&[1.0, 1.0, 1.0], &[1.0, 2.0, 9.0]), 0.5);
    }

    /// The law from a share of a tenth: `(8 + ln 9) / g` to a half, by `capri_milli_mixed/README.md`, and on to 0.71.
    #[test]
    fn the_law_is_that_of_the_notes() {
        let half = (8.0 + 9f64.ln()) / PACE;
        let on = ((0.71f64 / 0.29).ln() - 0.29 / 0.71 + 1.0) / PACE;
        assert!((by_law((0.1f64 / 0.9).ln(), 50_000) - 50_000.0 - half - on).abs() < 1e-6);
    }
}
