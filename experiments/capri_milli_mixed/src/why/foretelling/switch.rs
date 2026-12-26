//! The foretellers of the switch that are fitted to nothing or to one number: the crowded rows, the wave that grows in the rows, and the law
//! of the clock's share.

use super::features::{OF_WEIGHTS, largest, of_log, of_weights};
use super::fits::{correlation, dealt, explained, mean, rank_correlation, worth};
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
/// Paces that the law is asked at beside it.
const OTHER_PACES: [f64; 3] = [0.45e-3, 0.8e-3, 1.04e-3];
/// The clock's share of itself and the table at which half of the hidden pairs are right, of the same seed.
const HALF_RIGHT: f64 = 0.71;

/// The seeds whose mean `ln S` is what a foreteller that knows nothing tells: the fitting seeds of the design.
const FITTING: &str = "100-115";

/// The share of the pairs of seeds whose times differ that are told in the right order, a tie counting half.
pub fn in_order(foretold: &[f64], times: &[f64]) -> f64 {
    let (mut right, mut pairs) = (0.0, 0.0);
    for one in 0..times.len() {
        for other in 0..times.len() {
            if times[one] < times[other] {
                pairs += 1.0;
                right += if foretold[one] < foretold[other] {
                    1.0
                } else if foretold[one] == foretold[other] {
                    0.5
                } else {
                    0.0
                };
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

/// The time that `balance' = pace · share` takes from `balance = ln (A² / T²)` to [`HALF_RIGHT`]: `balance − e^(−balance)` goes up at one rate.
fn by_law(balance: f64, update: usize, pace: f64) -> f64 {
    let end = (HALF_RIGHT / (1.0 - HALF_RIGHT)).ln();
    let of = |balance: f64| balance - (-balance).exp();
    (update as f64 + ((of(end) - of(balance)) / pace).max(0.0)).min(LAST as f64)
}

/// The switch told when a seed is just out: by the exit itself, by the loss on the hidden pairs in the 2,000 updates to 2,500 after it, and by the
/// largest character of the rows at the first reading after that, of the seeds that have one.
fn just_out(seeds: &[Seed]) {
    println!("the switch told just out: run, exit, switch, the hidden pairs' loss, the largest character of the rows");
    let (mut times, mut told) = (Vec::new(), [Vec::new(), Vec::new()]);
    let (mut read_times, mut read) = (Vec::new(), Vec::new());
    for seed in seeds {
        let (exit, time) = (Awaited::Exit.time(&seed.reports), Awaited::Switch.time(&seed.reports));
        let long = seed.reports.last().is_some_and(|report| report.update >= LAST);
        let (true, Some(log)) = (long, of_log(&seed.reports, exit + 2500)) else { continue };
        let largest =
            seed.just_out().and_then(|at| seed.reading(at)).map(|reading| largest(&reading["tableCharacters"]).0);
        let shown = largest.map_or("-".to_string(), |share| format!("{share:.3}"));
        println!(
            "  {}  {:5.1}  {:5.1}  {:5.2}  {shown}",
            seed.name,
            exit as f64 / 1000.0,
            time as f64 / 1000.0,
            log[2]
        );
        times.push(time as f64);
        told.iter_mut().zip([-(exit as f64), log[2]]).for_each(|(all, one)| all.push(one));
        if let Some(share) = largest {
            read_times.push(time as f64);
            read.push(share);
        }
    }
    println!(
        "  pairs in order: the later out the sooner {:.2}, the hidden pairs' loss {:.2}",
        in_order(&told[0], &times),
        in_order(&told[1], &times)
    );
    println!(
        "  pairs in order: the largest character of the rows {:.2}, of {} seeds",
        in_order(&read, &read_times),
        read.len()
    );
}

/// The switch of the seeds still at risk at each update, told by each foreteller.
pub fn switch(readings: &Path, runs: &Path, list: &str, updates: &[usize]) -> Result<()> {
    let (fitting, seeds) = (seeds(readings, runs, FITTING)?, seeds(readings, runs, list)?);
    let place = |name: &str| OF_WEIGHTS.iter().position(|one| *one == name).unwrap();
    let logs = |all: &[f64]| all.iter().map(|time| time.ln()).collect::<Vec<_>>();
    for &update in updates {
        println!(
            "the switch told at {update}: run, its time, the largest character of the rows; by the wave; by the law of the share"
        );
        let (mut times, mut told) = (Vec::new(), [Vec::new(), Vec::new(), Vec::new()]);
        // Whether the switch came, and by the rule of the crowded rows it would; and the balance.
        let (mut came, mut foreseen, mut balances) = (Vec::new(), Vec::new(), Vec::new());
        for seed in &seeds {
            let when = Awaited::Switch.when(&seed.reports);
            let time = when.unwrap_or(LAST);
            let done = when.is_some() || seed.reports.last().is_some_and(|report| report.update >= LAST);
            let (Some(reading), true) = (seed.reading(update), done && time > update) else { continue };
            let features = of_weights(reading);
            let (crowded, balance) = (features[place("rowsCharacter")], features[place("balance")]);
            let (wave, law) = (by_wave(seed, update).unwrap_or(LAST as f64), by_law(balance, update, PACE));
            let shown =
                |time: f64| if time < LAST as f64 { format!("{:6.1}", time / 1000.0) } else { "   160".to_string() };
            let own = when.map_or("  none".to_string(), |time| format!("{:6.1}", time as f64 / 1000.0));
            println!("  {}  {own}  {crowded:.3}  {}  {}", seed.name, shown(wave), shown(law));
            came.push(when.is_some());
            foreseen.push(crowded < CROWDED);
            balances.push(balance);
            times.push(time as f64);
            told.iter_mut().zip([crowded, wave, law]).for_each(|(all, one)| all.push(one));
        }
        let count = times.len();
        if count < 3 {
            continue;
        }
        let switched = came.iter().filter(|&&came| came).count();
        println!(
            "  {switched} of {count} switched by {LAST}; crowded rows right on {}, \"it switches\" on {switched}",
            came.iter().zip(&foreseen).filter(|(came, foreseen)| came == foreseen).count()
        );
        for (name, told) in ["the largest character", "the wave carried on", "the law of the share"].iter().zip(&told) {
            println!(
                "  {name:22} pairs in order {:.2} (dealt at random {:.2}), correlation {:.2}",
                in_order(told, &times),
                dealt(told, |told| in_order(told, &times)),
                correlation(told, &times)
            );
        }
        println!("  ranks: the largest character with the balance {:.2}", rank_correlation(&told[0], &balances));
        // Those of the fitting seeds that are at risk now.
        let known: Vec<f64> = fitting.iter().map(|seed| Awaited::Switch.time(&seed.reports) as f64).collect();
        let known: Vec<f64> = known.into_iter().filter(|&time| time > update as f64).collect();
        let level = mean(&logs(&known));
        let of_those = |all: &[f64]| -> Vec<f64> {
            all.iter().zip(&came).filter(|(_, came)| **came).map(|(&one, _)| one).collect()
        };
        for (name, told) in ["the wave carried on", "the law of the share"].iter().zip(&told[1..]) {
            let truth = logs(&times);
            // Of the seeds whose switch came: how many times too long or too short the wait is told.
            let (own, told_own) = (of_those(&times), of_those(told));
            let mut factors: Vec<f64> = own
                .iter()
                .zip(&told_own)
                .map(|(time, told)| ((told - update as f64) / (time - update as f64)).ln().abs().exp())
                .collect();
            factors.sort_by(f64::total_cmp);
            let factor = factors.get(factors.len() / 2).copied().unwrap_or(f64::NAN);
            let told_so = worth(&logs(told), &truth, level);
            println!(
                "  {name:22} R² {:.2} [{:.2}, {:.2}], chance {:.2}, against the mean of these seeds {:.2}; the wait off by a factor of {factor:.2} in the middle of the {} that switched",
                told_so.explained,
                told_so.interval[0],
                told_so.interval[1],
                told_so.chance,
                explained(&logs(told), &truth, mean(&truth)),
                factors.len()
            );
            if own.len() > 4 {
                // How well the time is told where there is one, and not merely that there is one.
                let truth = logs(&own);
                let alone = worth(&logs(&told_own), &truth, mean(&truth));
                println!(
                    "  {:22} among those that switched R² {:.2} [{:.2}, {:.2}], chance {:.2}, pairs in order {:.2} (dealt at random {:.2})",
                    "",
                    alone.explained,
                    alone.interval[0],
                    alone.interval[1],
                    alone.chance,
                    in_order(&told_own, &own),
                    dealt(&told_own, |told| in_order(told, &own))
                );
            }
        }
        // The pace is of an earlier seed: how much of the score is due to it.
        let paces: String = OTHER_PACES
            .iter()
            .map(|&pace| {
                let told: Vec<f64> = balances.iter().map(|&balance| by_law(balance, update, pace)).collect();
                format!("  {:.2} with {:.2}", explained(&logs(&told), &logs(&times), level), 1000.0 * pace)
            })
            .collect();
        println!("  the law at other paces a thousand updates, R²:{paces}");
    }
    just_out(&seeds);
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
        assert!((by_law((0.1f64 / 0.9).ln(), 50_000, PACE) - 50_000.0 - half - on).abs() < 1e-6);
    }
}
