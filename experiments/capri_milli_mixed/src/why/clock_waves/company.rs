//! What the switch does to the leading waves of the clock, by their company.
//!
//! *The loss of a clock alone.* For `F(d) = Σ A_k cos(2π k d / 97)` the loss is `ln Σ_d e^{F(d)} − F(0)`. The first terms of its logarithm are the
//! cumulants of `F` over the 97 distances, `ln 97 + κ₂ / 2 + κ₃ / 6 + …`, with `κ₂ = Σ A_k² / 2`. The third, the mean of `F³`, is `3/2 · A_i A_j A_k` for each sum
//! `k = ± i ± j` and `3/4 · A_i² A_k` for each doubling `k = ± 2i`, and 0 without them: a set of waves with sums costs more loss than one without,
//! at the same amplitudes. The pull of the loss on a wave is `1 − Σ_d p(d) cos(2π k d / 97)`, `p` the softmax of `F`.

use super::census::{Reading, area, mean_error, readings, relations, reports, winners};
use super::read::FREQUENCIES;
use crate::Result;
use crate::data::Random;
use crate::model::P;
use std::f64::consts::TAU;
use std::path::Path;

/// The leading waves of the clock before the switch that are followed.
const LEADING: usize = 12;
const DRAWS: usize = 10_000;
/// About the amplitude of a wave of a trained clock.
const EVEN: f64 = 2.0;

/// `1 − Σ_d p(d) cos(2π k d / 97)` of each frequency of `waves`, whose clock has the `amplitudes` there and nothing else.
pub(super) fn pulls(waves: &[usize], amplitudes: &[f64]) -> Vec<f64> {
    let turn = |wave: usize, distance: usize| (TAU * ((wave + 1) * distance % P) as f64 / P as f64).cos();
    let clock: Vec<f64> = (0..P)
        .map(|distance| waves.iter().zip(amplitudes).map(|(&wave, size)| size * turn(wave, distance)).sum())
        .collect();
    let weights: Vec<f64> = clock.iter().map(|score| (score - clock[0]).exp()).collect();
    let total: f64 = weights.iter().sum();
    waves
        .iter()
        .map(|&wave| 1.0 - (0..P).map(|distance| weights[distance] * turn(wave, distance)).sum::<f64>() / total)
        .collect()
}

/// The loss `ln Σ_d e^{F(d) − F(0)}` of a clock of these waves alone.
pub(super) fn loss(waves: &[usize], amplitudes: &[f64]) -> f64 {
    let turn = |wave: usize, distance: usize| (TAU * ((wave + 1) * distance % P) as f64 / P as f64).cos() - 1.0;
    let below =
        |distance: usize| waves.iter().zip(amplitudes).map(|(&wave, size)| size * turn(wave, distance)).sum::<f64>();
    (0..P).map(|distance| below(distance).exp()).sum::<f64>().ln()
}

/// `count` frequencies drawn at random.
fn drawn_waves(random: &mut Random, count: usize) -> Vec<usize> {
    let mut all: Vec<usize> = (0..FREQUENCIES).collect();
    random.shuffle(&mut all);
    all.truncate(count);
    all
}

/// The share of random sets of as many frequencies that have a lower loss than `waves`, every wave of amplitude [`EVEN`]: a
/// reading of the frequencies alone, 0.5 by chance.
pub(super) fn even_rank(waves: &[usize], random: &mut Random) -> f64 {
    let sizes = vec![EVEN; waves.len()];
    let own = loss(waves, &sizes);
    let below = (0..DRAWS / 5).filter(|_| loss(&drawn_waves(random, waves.len()), &sizes) < own).count();
    below as f64 / (DRAWS / 5) as f64
}

/// Of each of `waves` the sum of `A_i A_j` over the sums that it has with two others, over the mean square amplitude.
pub(super) fn sums_with(waves: &[usize], amplitudes: &[f64]) -> Vec<f64> {
    let level = amplitudes.iter().map(|size| size * size).sum::<f64>() / amplitudes.len() as f64;
    let mut company = vec![0.0; waves.len()];
    for i in 0..waves.len() {
        for j in i + 1..waves.len() {
            for k in j + 1..waves.len() {
                let mut set = [waves[i], waves[j], waves[k]];
                set.sort_unstable();
                if relations(&set, 1).0 > 0 {
                    company[i] += amplitudes[j] * amplitudes[k] / level;
                    company[j] += amplitudes[i] * amplitudes[k] / level;
                    company[k] += amplitudes[i] * amplitudes[j] / level;
                }
            }
        }
    }
    company
}

/// A run's leading waves before its switch, their amplitudes there, and which of them win.
struct Case {
    amplitudes: Vec<f64>,
    waves: Vec<usize>,
    won: Vec<bool>,
}

/// The mean over `cases` of the mean of `value` over the winners less that over the others.
fn contrast(cases: &[Case], waves: &dyn Fn(usize) -> Vec<usize>, value: &dyn Fn(&[usize], &[f64]) -> Vec<f64>) -> f64 {
    let one = |(at, case): (usize, &Case)| {
        let values = value(&waves(at), &case.amplitudes);
        let mean = |kept: bool| {
            let some: Vec<f64> =
                values.iter().zip(&case.won).filter(|(_, won)| **won == kept).map(|(value, _)| *value).collect();
            some.iter().sum::<f64>() / some.len() as f64
        };
        mean(true) - mean(false)
    };
    cases.iter().enumerate().map(one).sum::<f64>() / cases.len() as f64
}

/// `company READINGS.jsonl...`: of the runs that switched, the 12 leading waves of the last model with less than 10% of the hidden pairs right: do
/// those that win later stand in fewer sums than those that do not? The amplitudes stay with the winning and losing, and
/// the test draws the 12 frequencies anew.
pub fn company(args: &[String]) -> Result<()> {
    let mut cases = Vec::new();
    let (mut before, mut after, mut by_size) = (Vec::new(), Vec::new(), Vec::new());
    let (mut ranks_before, mut ranks_after) = (Vec::new(), Vec::new());
    let (mut even_before, mut even_after) = (Vec::new(), Vec::new());
    let mut random = Random(0x636f6d70616e79);
    println!(
        "run, last update before the switch, sums of three among the leading waves there and among as many winners; the leading waves, * for those that win"
    );
    for (run, readings) in readings(&args.iter().collect::<Vec<_>>())? {
        let reports = reports(Path::new(&run))?;
        let right = |update: usize| reports.iter().rfind(|report| report.0 <= update).map_or(0.0, |report| report.2);
        let (&last, end) = readings.last_key_value().ok_or("a run without readings")?;
        let Some((&update, pre)) = readings.iter().rfind(|(update, _)| right(**update) < 0.1) else { continue };
        if right(last) < 0.9 || update == 0 {
            continue;
        }
        let order = |reading: &Reading| -> Vec<usize> {
            let mut order: Vec<usize> = (0..FREQUENCIES).collect();
            order.sort_by(|a, b| reading.cosines[*b].total_cmp(&reading.cosines[*a]));
            order
        };
        let won = winners(&end.clock);
        let waves = order(pre)[..LEADING].to_vec();
        let count = |some: &[usize]| {
            let mut some = some.to_vec();
            some.sort_unstable();
            relations(&some, 1).0 as f64
        };
        before.push(count(&waves[..won.len()]));
        // The share of random frequencies with the same amplitudes whose clock has a lower loss.
        let mut rank = |waves: &[usize], reading: &Reading| -> f64 {
            let sizes: Vec<f64> = waves.iter().map(|&at| reading.cosines[at]).collect();
            let own = loss(waves, &sizes);
            (0..DRAWS / 10).filter(|_| loss(&drawn_waves(&mut random, waves.len()), &sizes) < own).count() as f64
                / (DRAWS / 10) as f64
        };
        ranks_before.push(rank(&waves[..won.len()], pre));
        ranks_after.push(rank(&won, end));
        even_before.push(even_rank(&waves[..won.len()], &mut random));
        even_after.push(even_rank(&won, &mut random));
        after.push(count(&won));
        let case = Case {
            amplitudes: waves.iter().map(|&at| pre.cosines[at]).collect(),
            won: waves.iter().map(|at| won.contains(at)).collect(),
            waves,
        };
        let names: Vec<String> = (0..LEADING)
            .map(|at| {
                format!("{}{}:{:.2}", case.waves[at] + 1, if case.won[at] { "*" } else { "" }, case.amplitudes[at])
            })
            .collect();
        println!("{run} {update}  {} {}  {}", before.last().unwrap(), after.last().unwrap(), names.join(" "));
        let kept: Vec<usize> = (0..LEADING).filter(|&at| case.won[at]).collect();
        if !kept.is_empty() && kept.len() < LEADING {
            by_size.push(area(&case.amplitudes, &kept));
            cases.push(case);
        }
    }
    let show = |values: &[f64]| format!("{:.2} ± {:.2}", mean_error(values).0, mean_error(values).1);
    println!(
        "{} runs; sums before {}, after {}; the size before tells the winners among the 12 by {}",
        before.len(),
        show(&before),
        show(&after),
        show(&by_size)
    );
    println!(
        "share of random frequencies with the same amplitudes whose clock has a lower loss, 0.5 by chance: of the leading waves before {}, of the winners {}",
        show(&ranks_before),
        show(&ranks_after)
    );
    println!(
        "the same with every wave of amplitude {EVEN}: before {}, of the winners {}",
        show(&even_before),
        show(&even_after)
    );
    // The pull at the amplitudes as they are, and at those that the switch leads to, some 12 in all.
    let grown = |waves: &[usize], amplitudes: &[f64]| -> Vec<f64> {
        let sum: f64 = amplitudes.iter().sum();
        pulls(waves, &amplitudes.iter().map(|size| 12.0 * size / sum).collect::<Vec<_>>())
    };
    type Value<'a> = &'a dyn Fn(&[usize], &[f64]) -> Vec<f64>;
    let values: [(&str, Value); 3] = [
        ("sums with two others", &sums_with),
        ("pull of the loss", &pulls),
        ("pull at amplitudes of 12 in all", &grown),
    ];
    for (name, value) in values {
        let seen = contrast(&cases, &|at| cases[at].waves.clone(), value);
        let mut drawn: Vec<f64> = Vec::with_capacity(DRAWS);
        for _ in 0..DRAWS {
            let sets: Vec<Vec<usize>> = cases.iter().map(|_| drawn_waves(&mut random, LEADING)).collect();
            drawn.push(contrast(&cases, &|at| sets[at].clone(), value));
        }
        let (mean, _) = mean_error(&drawn);
        let spread = (drawn.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / DRAWS as f64).sqrt();
        let beyond = drawn.iter().filter(|value| (*value - mean).abs() >= (seen - mean).abs()).count();
        println!(
            "{name}: winners less losers {seen:+.4}, with frequencies drawn anew {mean:+.4} ± {spread:.4}, p {:.4}",
            (beyond + 1) as f64 / (DRAWS + 1) as f64
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The third cumulant of small waves: a sum of three pulls each of them back by a quarter of the product of the others.
    #[test]
    fn a_sum_takes_from_the_pull() {
        let size = 0.05;
        let (free, bound) = (pulls(&[2, 11, 29], &[size; 3]), pulls(&[2, 11, 14], &[size; 3]));
        // 3 + 12 = 15; the second cumulant takes half of the amplitude from each.
        assert!((free[2] - (1.0 - size / 2.0)).abs() < 2e-4, "{}", free[2]);
        assert!((bound[2] - free[2] + size * size / 4.0).abs() < 1e-4, "{}", bound[2] - free[2]);
        assert_eq!(sums_with(&[2, 11, 29], &[size; 3]), vec![0.0; 3]);
        assert!(sums_with(&[14, 11, 2], &[size; 3]).iter().all(|value| (value - 1.0).abs() < 1e-9));
    }
}
