//! What makes the clock grow by its own share: the models that `recipe --save` wrote, changed by hand or
//! run on many times over. The parts of the scores are those of `drift.rs`.
//!
//! `cause refit DIR UPDATE OUT [PART FACTOR]...`: trains the model at `UPDATE` for [`FITTING`] updates to give
//! its own scores with each `PART` named `FACTOR` times as large, on batches of the whole table, hidden
//! pairs and all, by the mean square of what it lacks, and writes the model to `OUT`. Without a `PART` it is
//! trained as long to give the scores that it gives already, which is the control.
//!
//! `cause spread DIR OUT.jsonl RATE DECAY ORDERS LENGTH UPDATE...`: from each model `ORDERS` runs of `LENGTH`
//! updates that differ in the batches alone, after [`SETTLE`] updates for the moments; a line of
//! the parts' sizes for each, before and after. It prints the mean change of the balance `ln(A² / T²)` of the
//! clock's shape and the table over a thousand updates, its standard error, and the same for each part.

use crate::Result;
use crate::data::Random;
use crate::drift::{CHUNK, FOLLOWED, Readings, SOURCES, Training, WINDOWS, component, groups, opened, saved};
use crate::recipe::NONE;
use crate::model::{P, Shape};
use crate::spectral::TRIPLES;
use crate::Run;
use kernite_cuda::Cuda;
use serde_json::{Value, json};
use std::io::Write;
use std::path::Path;

/// Updates of a refit, and the rate of its first, which falls to 0 on a line.
const FITTING: usize = 10_000;
const FIT_RATE: f64 = 1e-2;
/// Updates that a run from fresh moments is given before it is read.
const SETTLE: usize = 250;

/// The root mean square of each of [`SOURCES`] in the scores of the model of `weights`.
fn sizes(on: &Readings, weights: &[f32]) -> Result<Vec<f64>> {
    let (scores, spectrum) = on.spectrum(weights)?;
    let size = |source| (component(&scores, &spectrum, &on.inverse, source).1 / (TRIPLES * P) as f64).sqrt();
    Ok((0..SOURCES.len()).map(size).collect())
}

/// Writes `weights` to `out` as `recipe --save` does, with the shape of `dir`.
fn written(dir: &Path, out: &Path, update: usize, weights: &[f32]) -> Result<()> {
    std::fs::create_dir_all(out)?;
    std::fs::copy(dir.join("shape.txt"), out.join("shape.txt"))?;
    let bytes: Vec<u8> = weights.iter().flat_map(|weight| weight.to_le_bytes()).collect();
    Ok(std::fs::write(out.join(format!("weights-{update}.f32")), bytes)?)
}

fn line(sizes: &[f64]) -> String {
    SOURCES.iter().zip(sizes).map(|(name, size)| format!("{name} {size:.3}  ")).collect()
}

fn refit(on: &Readings, update: usize, out: &Path, factors: &[f64]) -> Result<()> {
    let weights = saved(on.dir, on.shape, update)?;
    let (mut wanted, spectrum) = on.spectrum(&weights)?;
    let first = wanted.clone();
    println!("before  {}", line(&sizes(on, &weights)?));
    for (source, factor) in factors.iter().enumerate().filter(|(_, factor)| **factor != 1.0) {
        let (part, _) = component(&first, &spectrum, &on.inverse, source);
        wanted.iter_mut().zip(&part).for_each(|(sum, one)| *sum += (factor - 1.0) as f32 * one);
    }
    let mut recipe = on.reader_of(&weights)?.recipe;
    let mut random = Random(0x7265666974);
    let mut lacking = 0.0;
    for start in (0..FITTING).step_by(CHUNK) {
        let rows: Vec<usize> = (0..CHUNK * WINDOWS).map(|_| random.below(TRIPLES)).collect();
        let mut tokens = vec![0; 3 * rows.len()];
        for (at, &row) in rows.iter().enumerate() {
            let (slot, window) = (at / WINDOWS, at % WINDOWS);
            (0..3).for_each(|t| tokens[(3 * slot + t) * WINDOWS + window] = on.table[row][t]);
        }
        let hyper: Vec<f32> = (start + 1..=start + CHUNK)
            .flat_map(|step| {
                let (first, second) = (1.0 - 0.9f64.powi(step as i32), 1.0 - 0.98f64.powi(step as i32));
                let rate = FIT_RATE * (1.0 - step as f64 / FITTING as f64);
                [1.0, (rate / first) as f32, second.sqrt() as f32]
            })
            .collect();
        recipe.load(&tokens, &vec![NONE; tokens.len()], &hyper)?;
        lacking = 0.0;
        for (slot, rows) in rows.chunks(WINDOWS).enumerate() {
            recipe.update_by(slot, |logits| {
                let mut cotangents = Vec::with_capacity(logits.len());
                for (scores, &row) in logits.chunks(P).zip(rows) {
                    let mean = scores.iter().sum::<f32>() / P as f32;
                    cotangents.extend(scores.iter().zip(&wanted[row * P..][..P]).map(|(z, want)| z - mean - want));
                }
                lacking += cotangents.iter().map(|&one| f64::from(one).powi(2)).sum::<f64>();
                cotangents.iter_mut().for_each(|one| *one /= WINDOWS as f32);
                cotangents
            })?;
        }
    }
    let lacking = (lacking / (CHUNK * WINDOWS * P) as f64).sqrt();
    let weights = recipe.weights()?;
    println!("after   {}lacking {lacking:.3}", line(&sizes(on, &weights)?));
    println!("{}", moved(on.shape, &saved(on.dir, on.shape, update)?, &weights));
    written(on.dir, out, update, &weights)
}

/// How far each group of weights went, over its root mean square.
fn moved(shape: Shape, before: &[f32], after: &[f32]) -> String {
    let square = |values: &mut dyn Iterator<Item = f64>| values.map(|value| value * value).sum::<f64>();
    let one = |(name, range): (String, std::ops::Range<usize>)| {
        let pairs = before[range.clone()].iter().zip(&after[range.clone()]);
        let gone = square(&mut pairs.map(|(a, b)| f64::from(*b) - f64::from(*a)));
        let size = square(&mut before[range].iter().map(|&weight| f64::from(weight)));
        format!("{name} {:.4}  ", (gone / size).sqrt())
    };
    format!("moved    {}", groups(shape).into_iter().map(one).collect::<String>())
}

/// The mean and its standard error.
fn mean(values: &[f64]) -> (f64, f64) {
    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    let variance = values.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / (count - 1.0);
    (mean, (variance / count).sqrt())
}

fn spread(on: &Readings, with: &Training, orders: usize, length: usize, update: usize, file: &mut std::fs::File) -> Result<()> {
    let weights = saved(on.dir, on.shape, update)?;
    let mut changes: Vec<Vec<f64>> = vec![Vec::new(); FOLLOWED.len()];
    let mut shares = Vec::new();
    for order in 0..orders {
        let mut recipe = on.reader_of(&weights)?.recipe;
        // No order is the seed's own: that is the saved run's.
        let run = Run { order: 1000 + order as u64, ..with.run };
        let mut train = |done: usize, count: usize| -> Result<(Vec<f64>, f64)> {
            for start in (done..done + count).step_by(CHUNK) {
                let one = CHUNK.min(done + count - start);
                with.load(&mut recipe, &run, update, start, one)?;
                (0..one).try_for_each(|slot| recipe.update(slot))?;
            }
            Ok((sizes(on, &recipe.weights()?)?, recipe.train_loss()? / (count * run.batch) as f64))
        };
        let (before, _) = train(0, SETTLE)?;
        let (after, loss) = train(SETTLE, length)?;
        let named = |sizes: &[f64]| -> Value { SOURCES.iter().zip(sizes).map(|(name, size)| (name.to_string(), json!(size))).collect() };
        writeln!(file, "{}", json!({"update": update, "order": run.order, "length": length, "loss": loss,
            "before": named(&before), "after": named(&after)}))?;
        for part in 0..FOLLOWED.len() {
            changes[part].push((after[part] / before[part]).ln() * 1000.0 / length as f64);
        }
        let [table, shape] = [0, 1].map(|part| (before[part] * after[part]).sqrt());
        shares.push(shape * shape / (shape * shape + table * table));
    }
    let balance: Vec<f64> = changes[1].iter().zip(&changes[0]).map(|(shape, table)| 2.0 * (shape - table)).collect();
    let show = |values: &[f64]| {
        let (mean, error) = mean(values);
        format!("{mean:+.4} ± {error:.4}")
    };
    let parts: String = FOLLOWED.iter().zip(&changes).map(|(name, change)| format!("  {name} {}", show(change))).collect();
    println!("{update:6}  share {:.3}  balance {}{parts}", mean(&shares).0, show(&balance));
    Ok(())
}

pub fn cause(args: &[String]) -> Result<()> {
    let usage = "usage: cause refit DIR UPDATE OUT [PART FACTOR]... | spread DIR OUT.jsonl RATE DECAY ORDERS LENGTH UPDATE...";
    let [mode, dir, rest @ ..] = args else { return Err(usage.into()) };
    let dir = Path::new(dir);
    match (mode.as_str(), rest) {
        ("refit", [update, out, pairs @ ..]) if pairs.len().is_multiple_of(2) => {
            let mut factors = [1.0; SOURCES.len()];
            for pair in pairs.chunks(2) {
                let at = SOURCES.iter().position(|name| *name == pair[0]).ok_or(format!("cause: no part {}", pair[0]))?;
                factors[at] = pair[1].parse()?;
            }
            let cuda = Cuda::new()?;
            refit(&opened(&cuda, dir, 0.0, 0.0)?.0, update.parse()?, Path::new(out), &factors)
        }
        ("spread", [out, rate, decay, orders, length, updates @ ..]) => {
            let cuda = Cuda::new()?;
            let (on, with) = opened(&cuda, dir, rate.parse()?, decay.parse()?)?;
            let mut file = std::fs::OpenOptions::new().create(true).append(true).open(out)?;
            let (orders, length) = (orders.parse()?, length.parse()?);
            updates.iter().try_for_each(|update| spread(&on, &with, orders, length, update.parse()?, &mut file))
        }
        _ => Err(usage.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_error_of_a_mean_is_that_of_its_values() {
        let (mean, error) = mean(&[1.0, 2.0, 3.0, 6.0]);
        // The squares about 3 are 4 + 1 + 0 + 9 = 14, over 3 and over 4.
        assert_eq!(mean, 3.0);
        assert!((error * error - 14.0 / 12.0).abs() < 1e-12);
    }
}
