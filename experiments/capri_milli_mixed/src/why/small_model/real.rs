//! What the equations say of the network itself.

use crate::Result;
use crate::analysis::shape_of;
use crate::drift::saved;
use std::path::Path;

/// `scaled DIR OUT FACTOR`: the first weights of the run saved in `DIR`, the table and all matrices times `FACTOR`, the gains and offsets as they
/// are, as `OUT/weights-0.f32`, for `recipe --from OUT:0`.
pub fn scaled(args: &[String]) -> Result<()> {
    let [dir, out, factor] = args else { return Err("usage: why small-model scaled DIR OUT FACTOR".into()) };
    let (dir, out, factor): (&Path, &Path, f32) = (Path::new(dir), Path::new(out), factor.parse()?);
    let (shape, _) = shape_of(dir)?;
    let mut weights = saved(dir, shape, 0)?;
    weights[..shape.gains()].iter_mut().for_each(|weight| *weight *= factor);
    std::fs::create_dir_all(out)?;
    std::fs::copy(dir.join("shape.txt"), out.join("shape.txt"))?;
    let bytes: Vec<u8> = weights.iter().flat_map(|weight| weight.to_le_bytes()).collect();
    std::fs::write(out.join("weights-0.f32"), bytes)?;
    Ok(())
}

/// A model of the network read: its update, the root mean square `clock` of the clock's shape and `table` of the table of the pairs.
#[derive(Clone, Copy, Debug)]
pub struct Reading {
    pub update: f64,
    pub clock: f64,
    pub table: f64,
}

/// The laws compared, by what they need: the last reading alone, or the one before too.
pub const LAWS: [&str; 5] = [
    "line of 1/A",
    "line of A^(-1/3) bent by the decay",
    "line of ln A",
    "share, g = 0.63",
    "no change: the time gone",
];

/// The updates from `now` until the clock's shape is as large as the table, by each of [`LAWS`]; infinite where a law says never.
/// `A' = g A²` makes `1 / A` a line. A product of three factors under the decay `rest`, an update, makes `A^(−1/3)` grow away from a number by `e^(rest t)`.
pub fn waits(before: Reading, now: Reading, rest: f64) -> [f64; 5] {
    let gone = now.update - before.update;
    let ahead = |wait: f64| if wait.is_finite() && wait >= 0.0 { wait } else { f64::INFINITY };
    let inverse = |clock: f64| 1.0 / clock;
    let line = (inverse(now.clock) - inverse(now.table)) / ((inverse(before.clock) - inverse(now.clock)) / gone);
    let root = |clock: f64| clock.powf(-1.0 / 3.0);
    // `root(t) = middle − away · e^(rest · t)`, `t` from `now`.
    let away = (root(before.clock) - root(now.clock)) / (1.0 - (-rest * gone).exp());
    let bent = ((root(now.clock) - root(now.table)) / away + 1.0).ln() / rest;
    let even = (now.table / now.clock).ln() / ((now.clock / before.clock).ln() / gone);
    let share = now.clock.powi(2) / (now.clock.powi(2) + now.table.powi(2));
    let fed = (1.0 / share - 2.0 + ((1.0 - share) / share).ln()) / 0.63e-3;
    [ahead(line), ahead(bent), ahead(even), ahead(fed), now.update]
}

/// Where the clock's shape is first as large as the table, by a line between the logarithms of their ratio.
pub fn passing(readings: &[Reading]) -> Option<f64> {
    let ratio = |reading: &Reading| (reading.clock / reading.table).ln();
    let pair = readings.windows(2).find(|pair| ratio(&pair[0]) < 0.0 && ratio(&pair[1]) >= 0.0)?;
    let part = -ratio(&pair[0]) / (ratio(&pair[1]) - ratio(&pair[0]));
    Some(pair[0].update + part * (pair[1].update - pair[0].update))
}

/// `laws FIRST LAST IN.jsonl...`: of what `why foretelling` read of the shared runs, the models at multiples of 10,000 updates. For each at which the clock's
/// shape is between `FIRST` and `LAST` of the table and larger than 10,000 updates before, the wait until it is as large as the table, by each law and as it came.
/// Then for each law the median of the seeds' median `|ln (foretold / came)|`, one that says never counted as 3, and how often it says that a run that
/// has not passed by its end would have, or one that has would not.
pub fn laws(args: &[String]) -> Result<()> {
    let [first, last, files @ ..] = args else {
        return Err("usage: why small-model laws FIRST LAST IN.jsonl...".into());
    };
    let (first, last): (f64, f64) = (first.parse()?, last.parse()?);
    let mut errors: [Vec<f64>; 5] = Default::default();
    let mut wrong = [[0usize; 2]; 5];
    let (mut passed, mut stayed) = (0, 0);
    for file in files {
        let mut readings: Vec<Reading> = std::fs::read_to_string(file)?
            .lines()
            .map(|line| {
                let line: serde_json::Value = serde_json::from_str(line)?;
                let part = |value: &serde_json::Value| value.as_f64().unwrap_or(0.0).max(1e-9).sqrt();
                let scores = &line["scores"];
                Ok(Reading {
                    update: line["update"].as_f64().ok_or("no update")?,
                    clock: part(&scores["shape"]),
                    table: part(&scores["parts"]["pairs"]),
                })
            })
            .collect::<Result<_>>()?;
        readings.retain(|reading| reading.update % 10_000.0 == 0.0 && reading.update >= 10_000.0);
        readings.sort_by(|a, b| a.update.total_cmp(&b.update));
        let end = readings.last().ok_or("no readings")?.update;
        let came = passing(&readings);
        let mut of_seed: [Vec<f64>; 5] = Default::default();
        for pair in readings.windows(2) {
            let (before, now) = (pair[0], pair[1]);
            let ratio = now.clock / now.table;
            if ratio < first || ratio > last || now.clock <= before.clock || came.is_some_and(|came| came <= now.update)
            {
                continue;
            }
            let foretold = waits(before, now, 1e-4);
            println!(
                "{file} {:.0} A {:.2} T {:.2} came {:?} foretold {:.0?}",
                now.update,
                now.clock,
                now.table,
                came.map(|came| (came - now.update).round()),
                foretold
            );
            for (law, wait) in foretold.into_iter().enumerate() {
                match came {
                    Some(came) => {
                        of_seed[law].push(if wait.is_finite() { (wait / (came - now.update)).ln().abs() } else { 3.0 });
                        wrong[law][0] += usize::from(now.update + wait > end);
                    }
                    None => wrong[law][1] += usize::from(now.update + wait < end),
                }
            }
            if came.is_some() { passed += 1 } else { stayed += 1 }
        }
        for (all, of_seed) in errors.iter_mut().zip(&mut of_seed) {
            if !of_seed.is_empty() {
                all.push(median(of_seed));
            }
        }
    }
    for ((law, errors), [late, early]) in LAWS.iter().zip(&mut errors).zip(wrong) {
        println!(
            "{law}: off by a factor {:.2} (median of {} seeds, {:.2?}); says not by the end {late} of {passed}, by the end {early} of {stayed}",
            median(errors).exp(),
            errors.len(),
            errors.iter().map(|error| error.exp()).collect::<Vec<_>>()
        );
    }
    Ok(())
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    match values.len() {
        0 => f64::NAN,
        count if count % 2 == 1 => values[count / 2],
        count => (values[count / 2 - 1] + values[count / 2]) / 2.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each law foretells the runs that obey it.
    #[test]
    fn each_law_knows_its_own() {
        let at = |update: f64, clock: f64| Reading { update, clock, table: 3.0 };
        // `1 / A = 2 − t / 50,000` is `1 / 3` at 83,333.
        let line = |t: f64| at(t, 1.0 / (2.0 - t / 50_000.0));
        assert!((waits(line(20_000.0), line(30_000.0), 1e-4)[0] - 53_333.0).abs() < 1.0);
        // `A^(−1/3) = 1.2 − 0.01 e^(t / 10,000)` is `3^(−1/3)` at `10,000 ln (100 (1.2 − 3^(−1/3)))`.
        let bent = |t: f64| at(t, (1.2 - 0.01 * (t / 10_000.0).exp()).powi(-3));
        let end = 10_000.0 * (100.0 * (1.2 - 3f64.powf(-1.0 / 3.0))).ln();
        assert!((waits(bent(10_000.0), bent(20_000.0), 1e-4)[1] - (end - 20_000.0)).abs() < 1.0);
        let even = |t: f64| at(t, 0.3 * (t / 40_000.0).exp());
        assert!((waits(even(10_000.0), even(20_000.0), 1e-4)[2] - (40_000.0 * 10f64.ln() - 20_000.0)).abs() < 1.0);
        let run: Vec<Reading> = (1..10).map(|i| even(10_000.0 * i as f64)).chain([even(100_000.0)]).collect();
        assert!((passing(&run).unwrap() - 40_000.0 * 10f64.ln()).abs() < 1.0);
    }
}
