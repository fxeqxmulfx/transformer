//! `law PACE DIR IN.jsonl...`: the law by which the clock takes over from the table, read off what
//! `spectral` wrote to `IN.jsonl` of the models of `DIR`.
//!
//! The clock's share is `A² / (A² + T²)`, `A` the root mean square of the clock's shape over the wrong
//! candidates and `T` the table's. Its `balance` is `ln (A² / T²)`. Between the updates at which the
//! share passes [`SHARES`] the command prints two rates, each of which would be the same in every leg
//! if its law held: `steady`, the balance gained by the time gone, and `fed`, that of
//! `balance − e^(−balance)`, which grows evenly when the balance grows by the clock's share
//! (`odometer` of `src/Transformer/TwoBases/SelfFed.lean`).
//!
//! The time is in thousands of updates of the pace of seed 4 at update 100,000. With `PACE` a number `F`,
//! of a run whose steps are `F` times as large against the weights, an update counts `F²`. With
//! `size`, it counts [`REST`] over the mean square of the weights.

use crate::Result;
use crate::analysis::shape_of;
use serde_json::Value;
use std::path::Path;

/// The shares of the clock that a switch is cut at.
const SHARES: [f64; 5] = [0.05, 0.1, 0.5, 0.8, 0.9];
/// The mean square of the weights of seed 4 at update 100,000, the gains and the offsets aside.
const REST: f64 = 0.393;

/// The log odds of the share `share`.
fn balance_of(share: f64) -> f64 {
    (share / (1.0 - share)).ln()
}

/// What grows evenly when the balance grows by the clock's share.
fn odometer(balance: f64) -> f64 {
    balance - (-balance).exp()
}

/// Where a run is first at each of [`SHARES`] that it passes, out of its `[update, time, balance]`: a line
/// in the balance between two models.
pub fn crossings(points: &[[f64; 3]]) -> Vec<(f64, [f64; 3])> {
    let first = |share: f64| {
        let at = balance_of(share);
        let pair = points.windows(2).find(|pair| pair[0][2] < at && pair[1][2] >= at)?;
        let part = (at - pair[0][2]) / (pair[1][2] - pair[0][2]);
        Some((share, std::array::from_fn(|i| pair[0][i] + part * (pair[1][i] - pair[0][i]))))
    };
    SHARES.into_iter().filter_map(first).collect()
}

/// The rates `[steady, fed]` between two crossings.
pub fn rates(from: [f64; 3], to: [f64; 3]) -> [f64; 2] {
    let time = to[1] - from[1];
    [(to[2] - from[2]) / time, (odometer(to[2]) - odometer(from[2])) / time]
}

/// The time of a thousand updates each between two models, of mean squares `a` and `b` on a line.
fn time(updates: f64, a: f64, b: f64) -> f64 {
    let mean = if (a / b - 1.0).abs() < 1e-9 { a } else { (b - a) / (b / a).ln() };
    updates / 1000.0 * REST / mean
}

/// The mean square of the weights of `DIR` at `update`, the gains and the offsets aside.
fn mean_square(dir: &Path, update: u64) -> Result<f64> {
    let bytes = std::fs::read(dir.join(format!("weights-{update}.f32")))?;
    let weights = bytes.as_chunks::<4>().0.iter().map(|&four| f64::from(f32::from_le_bytes(four)));
    let count = shape_of(dir)?.0.gains();
    Ok(weights.take(count).map(|weight| weight * weight).sum::<f64>() / count as f64)
}

pub fn law(args: &[String]) -> Result<()> {
    let [pace, dir, files @ ..] = args else {
        return Err("law: PACE DIR IN.jsonl...".into());
    };
    let times = if pace == "size" { None } else { Some(pace.parse::<f64>()?) };
    let dir = Path::new(dir);
    let mut models = Vec::new();
    for file in files {
        for line in std::fs::read_to_string(file)?.lines() {
            let one: Value = serde_json::from_str(line)?;
            let number = |at: &str| one.pointer(at).and_then(Value::as_f64).ok_or(format!("law: no {at} in {file}"));
            let shape = number("/shares/clock")? - number("/clock/spike")?;
            models.push((number("/update")? as u64, (shape / number("/shares/pairs")?).ln()));
        }
    }
    models.sort_by_key(|model| model.0);
    models.dedup_by_key(|model| model.0);
    let mut points: Vec<[f64; 3]> = Vec::new();
    let mut before = 0.0;
    for &(update, balance) in &models {
        let size = if times.is_none() { mean_square(dir, update)? } else { 0.0 };
        let gone = points.last().map_or(0.0, |last| {
            let updates = update as f64 - last[0];
            last[1] + times.map_or_else(|| time(updates, before, size), |times| updates / 1000.0 * times * times)
        });
        points.push([update as f64, gone, balance]);
        before = size;
    }
    let passed = crossings(&points);
    for (i, (share, at)) in passed.iter().enumerate() {
        print!("share {share:4.2} at {:7.0}, time {:6.1}", at[0], at[1]);
        if let Some((_, from)) = i.checked_sub(1).map(|i| passed[i]) {
            let [steady, fed] = rates(from, *at);
            print!("   steady {steady:.3}  fed {fed:.3}");
        }
        println!();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// On a run of each law, its own rate is the one put in, in every leg, and the other's is not.
    #[test]
    fn each_law_reads_its_own_rate() {
        let gain = 0.65;
        let balances = || (0..6000).map(|i| -3.5 + f64::from(i) * 1e-3);
        let start = odometer(-3.5);
        let fed: Vec<_> = balances().map(|balance| [0.0, (odometer(balance) - start) / gain, balance]).collect();
        let steady: Vec<_> = balances().map(|balance| [0.0, (balance + 3.5) / gain, balance]).collect();
        for (points, own) in [(steady, 0), (fed, 1)] {
            let passed = crossings(&points);
            assert_eq!(passed.len(), SHARES.len());
            let legs: Vec<_> = passed.windows(2).map(|pair| rates(pair[0].1, pair[1].1)).collect();
            assert!(legs.iter().all(|leg| (leg[own] - gain).abs() < 1e-3), "{legs:?}");
            assert!(legs[0][1 - own] / legs[3][1 - own] < 0.2 || legs[0][1 - own] / legs[3][1 - own] > 5.0, "{legs:?}");
        }
    }

    /// The time on a line of mean squares is the integral of [`REST`] over it.
    #[test]
    fn the_time_is_the_integral() {
        let sum: f64 = (0..10_000).map(|i| 1.0 / (0.4 + 0.6 * (f64::from(i) + 0.5) / 1e4)).sum::<f64>() / 1e4;
        assert!((time(5000.0, 0.4, 1.0) - 5.0 * REST * sum).abs() < 1e-6);
        assert!((time(5000.0, 0.4, 0.4) - 5.0 * REST / 0.4).abs() < 1e-9);
    }
}
