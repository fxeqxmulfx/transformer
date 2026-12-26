//! Are some waves favoured in every seed, and what of the numbers favours them?
//!
//! *Which rules treat all frequencies alike.* New names `(α a, β b, γ c, κ q)` keep `q = a / b + c` if and only if `κ = γ = α / β`. One table for all four
//! asks `α = β = γ = κ`, so `κ = 1`: the plain network has no symmetry that moves a wave, and a frequency may be favoured. With rows of its own for `b`
//! or for `a`, or with a random name between the quotient and the sum, there is one for every `κ`, and none can be.

use super::census::{Readings, area, mean_error, multiple, rank_correlation, readings, reports, winners};
use super::read::{FREQUENCIES, row_powers, updates_of};
use crate::Result;
use crate::data::Random;
use crate::model::{P, Shape};
use std::collections::BTreeMap;
use std::f64::consts::TAU;
use std::path::Path;

const DRAWS: usize = 5_000;

/// The share of the other waves that each one is above.
fn standing(values: &[f64]) -> Vec<f64> {
    let others = (values.len() - 1) as f64;
    values.iter().map(|value| values.iter().filter(|other| *other < value).count() as f64 / others).collect()
}

/// The mean over runs of what they give each wave.
fn mean_of(runs: &[Vec<f64>]) -> Vec<f64> {
    (0..FREQUENCIES).map(|at| runs.iter().map(|run| run[at]).sum::<f64>() / runs.len() as f64).collect()
}

/// How far the mean standings of the waves are from even: about 48 if each run orders them by chance.
fn unevenness(runs: &[Vec<f64>]) -> f64 {
    mean_of(runs).iter().map(|mean| (mean - 0.5).powi(2)).sum::<f64>() * 12.0 * runs.len() as f64
}

/// The unevenness, and the share of draws that reach it when the waves of each run are multiplied by a random number of its own, as
/// they could be without a change of law if the network had the symmetry.
fn tested(runs: &[Vec<f64>], random: &mut Random) -> (f64, f64) {
    let seen = unevenness(runs);
    let turned = |run: &Vec<f64>, factor: usize| (0..FREQUENCIES).map(|at| run[multiple(at, factor)]).collect();
    let reached = (0..DRAWS)
        .filter(|_| {
            let drawn: Vec<Vec<f64>> = runs.iter().map(|run| turned(run, 1 + random.below(P - 1))).collect();
            unevenness(&drawn) >= seen
        })
        .count();
    (seen, (reached + 1) as f64 / (DRAWS + 1) as f64)
}

/// `Σ_m cos(2π k (m + sign / m) / 97) / 96` of each frequency `k`: a Kloosterman sum. With `sign` −1 a share `(1 + S) / 2` of the
/// wave `k` of `x ≠ 0`, cosine and sine together, is even under `x → 1 / x`.
fn kloosterman(sign: usize) -> Vec<f64> {
    let inverse = crate::data::inverses();
    (1..=FREQUENCIES)
        .map(|frequency| {
            let term = |number: usize| {
                let exponent = frequency * (number + sign * inverse[number] as usize) % P;
                (TAU * exponent as f64 / P as f64).cos()
            };
            (1..P).map(term).sum::<f64>() / (P - 1) as f64
        })
        .collect()
}

/// The rank correlation of `first` and `second` with that of either with `third` taken out.
fn partial(first: &[f64], second: &[f64], third: &[f64]) -> f64 {
    let (both, one, other) =
        (rank_correlation(first, second), rank_correlation(first, third), rank_correlation(second, third));
    (both - one * other) / ((1.0 - one * one) * (1.0 - other * other)).sqrt()
}

/// The seed at the end of the name of a run.
fn seed_of(run: &str) -> &str {
    run.rsplit('s').next().unwrap_or(run)
}

/// The rows in the state that the track `symmetry` left of a run, or else in the last weights that a run saved: their powers.
fn left_rows(dir: &Path) -> Result<Vec<f64>> {
    let shape = Shape::new(128, 4, 128, 4);
    let mut file = dir.join("state.f32");
    if !file.try_exists()? {
        let last = updates_of(dir)?.pop().ok_or_else(|| format!("{}: no weights", dir.display()))?;
        file = dir.join(format!("weights-{last}.f32"));
    }
    let bytes = std::fs::read(&file).map_err(|error| format!("{}: {error}", file.display()))?;
    let rows: Vec<f32> =
        bytes.as_chunks::<4>().0[..P * shape.width].iter().map(|&word| f32::from_le_bytes(word)).collect();
    Ok(row_powers(&rows, shape))
}

fn show(values: &[f64]) -> String {
    let (mean, error) = mean_error(values);
    format!("{mean:.3} ± {error:.3}")
}

/// `favoured UPDATE READINGS.jsonl... [-- DIR...]`: over all runs of the readings, switched or not, how uneven the mean standings of the 48 waves are at each
/// update, and whether two halves of the seeds agree; of `UPDATE`, which waves stand high, whether they tell the winners of a run left out, and how they go
/// with sums of the arithmetic of 97. Of other runs `DIR`, as those of the track `symmetry` whose rules treat all waves alike, the rows of the last state against those of `UPDATE`.
pub fn favoured(args: &[String]) -> Result<()> {
    let split = args.iter().position(|arg| arg == "--").unwrap_or(args.len());
    let (files, others) = (&args[..split], args.get(split + 1..).unwrap_or(&[]));
    let [update, files @ ..] = files else {
        return Err("usage: favoured UPDATE READINGS.jsonl... [-- DIR...]".into());
    };
    let update: usize = update.parse()?;
    let runs = readings(&files.iter().collect::<Vec<_>>())?;
    let mut random = Random(0x6661766f757265);
    let at = |update: usize, rows: bool| -> Vec<(&String, Vec<f64>)> {
        let of = |readings: &Readings| {
            readings.get(&update).map(|reading| standing(if rows { &reading.rows } else { &reading.cosines }))
        };
        runs.iter().filter_map(|(run, readings)| Some((run, of(readings)?))).collect()
    };
    let only = |picked: &[(&String, Vec<f64>)]| -> Vec<Vec<f64>> { picked.iter().map(|one| one.1.clone()).collect() };
    let mut updates = BTreeMap::<usize, usize>::new();
    runs.values().flat_map(|readings| readings.keys()).for_each(|&update| *updates.entry(update).or_default() += 1);
    println!(
        "update, runs, unevenness of the mean standings of the 48 waves (48 by chance), random multiples reach it with p; the two halves of the runs by the rank correlation; that of each run with the sum of cos(2 pi k (m - 1/m) / 97), on the mean, and of their mean standings"
    );
    let even = kloosterman(P - 1);
    for (&now, _) in updates.iter().filter(|(_, count)| 4 * **count >= 3 * runs.len()) {
        for (name, rows) in [("rows", true), ("clock", false)] {
            let picked = only(&at(now, rows));
            let (seen, chance) = tested(&picked, &mut random);
            let (first, second) = picked.split_at(picked.len() / 2);
            let own: Vec<f64> = picked.iter().map(|run| rank_correlation(run, &even)).collect();
            println!(
                "{now:>8} {name:>5} {:>3}  {seen:6.1}  p {chance:.4}  halves {:+.2}  sum {} {:+.2}",
                picked.len(),
                rank_correlation(&mean_of(first), &mean_of(second)),
                show(&own),
                rank_correlation(&mean_of(&picked), &even)
            );
        }
    }
    for (name, rows) in [("rows", true), ("clock", false)] {
        let picked = at(update, rows);
        let mean = mean_of(&only(&picked));
        let mut order: Vec<usize> = (0..FREQUENCIES).collect();
        order.sort_by(|a, b| mean[*b].total_cmp(&mean[*a]));
        let names: Vec<String> = order.iter().map(|&at| format!("{}:{:.2}", at + 1, mean[at])).collect();
        println!("\nthe {name} at {update}, {} runs, from the highest on: {}", picked.len(), names.join(" "));
        // The winners of each run by the mean standings in the other runs.
        let mut cases = Vec::new();
        for (left, (run, _)) in picked.iter().enumerate() {
            let (last, end) = runs[*run].last_key_value().ok_or("a run without readings")?;
            let right =
                reports(Path::new(run))?.iter().rfind(|report| report.0 <= *last).map_or(0.0, |report| report.2);
            if right >= 0.9 {
                let rest: Vec<Vec<f64>> =
                    picked.iter().enumerate().filter(|(at, _)| *at != left).map(|(_, one)| one.1.clone()).collect();
                cases.push((mean_of(&rest), winners(&end.clock)));
            }
        }
        if cases.len() > 1 {
            let areas: Vec<f64> = cases.iter().map(|(mean, won)| area(mean, won)).collect();
            println!("  the other runs tell the winners of a run by {} over {}", show(&areas), cases.len());
        }
        for (name, sign) in [("m - 1/m", P - 1), ("m + 1/m", 1)] {
            let sum = kloosterman(sign);
            let seen = rank_correlation(&mean, &sum);
            let beyond = (1..=FREQUENCIES)
                .filter(|&factor| {
                    let turned: Vec<f64> = (0..FREQUENCIES).map(|at| sum[multiple(at, factor)]).collect();
                    rank_correlation(&mean, &turned).abs() >= seen.abs()
                })
                .count();
            println!(
                "  against the sum of cos(2 pi k ({name}) / 97): {seen:+.2}, {beyond} of the 48 multiples of k reach its size"
            );
        }
    }
    // How far so few runs tell: the mean over the runs of the correlation with the sum, in random subsets.
    if runs.len() > 14 {
        for (name, rows) in [("rows", true), ("clock", false)] {
            let mut own: Vec<f64> = only(&at(update, rows)).iter().map(|run| rank_correlation(run, &even)).collect();
            let mut means: Vec<f64> = (0..DRAWS)
                .map(|_| {
                    random.shuffle(&mut own);
                    own[..7].iter().sum::<f64>() / 7.0
                })
                .collect();
            means.sort_by(f64::total_cmp);
            println!(
                "{name}: over 7 of these runs the mean correlation with the sum lies within {:+.2} and {:+.2} in 95%",
                means[DRAWS / 40],
                means[DRAWS - 1 - DRAWS / 40]
            );
        }
    }
    if others.is_empty() {
        return Ok(());
    }
    // Plain runs of other seeds alone: a seed's first weights and batches are the same under every rule.
    let mut plain = at(update, true);
    plain.retain(|(run, _)| others.iter().all(|other| seed_of(other) != seed_of(run)));
    let plain = only(&plain);
    let favourites = mean_of(&plain);
    let mut groups = BTreeMap::<String, Vec<Vec<f64>>>::new();
    for dir in others {
        let dir = Path::new(dir);
        // `RULE/sSEED` of the track `symmetry`, `ARM-sSEED` of this one.
        let of = |path: Option<&Path>| path.and_then(Path::file_name).map(|name| name.to_string_lossy().into_owned());
        let name = of(Some(dir)).ok_or("favoured: a run without a name")?;
        let rule = match name.rsplit_once('-') {
            Some((arm, _)) => arm.to_string(),
            None => of(dir.parent()).ok_or("favoured: RULE/SEED")?,
        };
        groups.entry(rule).or_default().push(standing(&left_rows(dir)?));
    }
    println!("\nrows of the other runs, against the {} plain runs of other seeds at {update}", plain.len());
    let all: Vec<Vec<f64>> = groups.values().flatten().cloned().collect();
    let tell = |name: &str, runs: &[Vec<f64>], random: &mut Random| {
        let (seen, chance) = tested(runs, random);
        let mean = mean_of(runs);
        // Each run multiplied by a number of its own.
        let drawn: Vec<Vec<f64>> = (0..DRAWS)
            .map(|_| {
                let turned: Vec<Vec<f64>> = runs
                    .iter()
                    .map(|run| {
                        let factor = 1 + random.below(P - 1);
                        (0..FREQUENCIES).map(|at| run[multiple(at, factor)]).collect()
                    })
                    .collect();
                mean_of(&turned)
            })
            .collect();
        let reached = |value: &dyn Fn(&[f64]) -> f64| {
            let seen = value(&mean);
            let beyond = drawn.iter().filter(|one| value(one).abs() >= seen.abs()).count();
            format!("{seen:+.2} (p {:.4})", (beyond + 1) as f64 / (DRAWS + 1) as f64)
        };
        println!(
            "{name:>16} {:>3} runs: unevenness {seen:.1}, p {chance:.4}; mean standings with the sum {}, with those of the plain runs {}, the sum taken out {}",
            runs.len(),
            reached(&|one| rank_correlation(one, &even)),
            reached(&|one| rank_correlation(one, &favourites)),
            reached(&|one| partial(one, &favourites, &even))
        );
    };
    groups.iter().for_each(|(name, runs)| tell(name, runs, &mut random));
    tell("all", &all, &mut random);
    // The same number of plain runs against the other plain ones.
    if all.len() + 4 <= plain.len() {
        let mut order: Vec<usize> = (0..plain.len()).collect();
        let (mut alike, mut uneven) = (Vec::new(), Vec::new());
        for _ in 0..DRAWS {
            random.shuffle(&mut order);
            let of = |some: &[usize]| -> Vec<Vec<f64>> { some.iter().map(|&at| plain[at].clone()).collect() };
            let (some, rest) = (of(&order[..all.len()]), of(&order[all.len()..]));
            alike.push(rank_correlation(&mean_of(&some), &mean_of(&rest)));
            uneven.push(unevenness(&some));
        }
        alike.sort_by(f64::total_cmp);
        uneven.sort_by(f64::total_cmp);
        let part = |values: &[f64], share: f64| values[(share * (values.len() - 1) as f64) as usize];
        println!(
            "as many plain runs against the other {}: {:+.2} on the mean, 95% within {:+.2} and {:+.2}; their unevenness {:.1}, 95% within {:.1} and {:.1}",
            plain.len() - all.len(),
            mean_error(&alike).0,
            part(&alike, 0.025),
            part(&alike, 0.975),
            mean_error(&uneven).0,
            part(&uneven, 0.025),
            part(&uneven, 0.975)
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::inverses;

    /// `(α, β, γ, κ)` keeps `q = a / b + c`: one name for all four does not, rows of its own for `b` or for `a` do.
    #[test]
    fn one_table_has_no_symmetry_that_moves_a_wave() {
        let inverse = inverses();
        let keeps = |[alpha, beta, gamma, kappa]: [usize; 4]| {
            (0..P).all(|a| {
                (1..P).all(|b| {
                    let (own, other) = (a * inverse[b] as usize, alpha * a % P * inverse[beta * b % P] as usize);
                    [0, 1, 5].iter().all(|c| (other + gamma * c) % P == kappa * (own + c) % P)
                })
            })
        };
        for m in 2..P {
            assert!(!keeps([m; 4]));
            assert!(keeps([m, 1, m, m]));
            assert!(keeps([m * m % P, m, m, m]));
        }
    }

    /// The share of a wave that is even under `x → 1 / x`, by its projection.
    #[test]
    fn the_sum_is_the_even_share() {
        let (inverse, sums) = (inverses(), kloosterman(P - 1));
        for frequency in [1, 7, 30] {
            let turn = |number: usize| (TAU * (frequency * number % P) as f64 / P as f64).sin_cos();
            let (mut even, mut all) = (0.0, 0.0);
            for number in 1..P {
                let ((sine, cosine), (other_sine, other_cosine)) = (turn(number), turn(inverse[number] as usize));
                even += ((sine + other_sine) / 2.0).powi(2) + ((cosine + other_cosine) / 2.0).powi(2);
                all += sine * sine + cosine * cosine;
            }
            assert!((even / all - (1.0 + sums[frequency - 1]) / 2.0).abs() < 1e-9);
        }
    }

    /// Two lists that share nothing but a third have no correlation left without it.
    #[test]
    fn what_a_third_brings_is_taken_out() {
        let mut random = Random(3);
        let mut draw = || -> Vec<f64> { (0..400).map(|_| random.unit()).collect() };
        let (one, two, third) = (draw(), draw(), draw());
        let with = |own: &[f64]| -> Vec<f64> { own.iter().zip(&third).map(|(own, third)| own + third).collect() };
        assert!(rank_correlation(&with(&one), &with(&two)) > 0.35);
        assert!(partial(&with(&one), &with(&two), &third).abs() < 0.12);
    }

    /// Runs that all lift the same few waves are uneven, and runs that lift random ones are not.
    #[test]
    fn a_favourite_is_found_and_chance_is_not() {
        let mut random = Random(11);
        let mut draw = |lifted: Option<usize>| -> Vec<f64> {
            let values: Vec<f64> =
                (0..FREQUENCIES).map(|at| random.unit() + if lifted == Some(at) { 1.0 } else { 0.0 }).collect();
            standing(&values)
        };
        let favoured: Vec<Vec<f64>> = (0..30).map(|_| draw(Some(6))).collect();
        let even: Vec<Vec<f64>> = (0..30).map(|run| draw(Some(run))).collect();
        assert!(tested(&favoured, &mut Random(1)).1 < 0.05);
        assert!(tested(&even, &mut Random(1)).1 > 0.05);
    }
}
