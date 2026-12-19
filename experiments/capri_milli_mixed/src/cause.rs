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
//!
//! `cause sharpness DIR OUT.jsonl RATE DECAY UPDATE...`: the drift that the flatness of the loss would give, with
//! nothing fitted. Of one weight whose loss is `h y² / 2`, of which AdamW divides the gradient by its root
//! mean square `N`, the error rests at `h · E y² = rate · N / 2`, and any other weight `j` that `h` hangs
//! on drifts by `−(rate² / 4) · (N / N_j) · ∂ ln h / ∂ w_j` an update (`Valley.lean` with one `N`). Summed over the
//! weights as if the Hessian were diagonal, the weights descend `Σ N ln h`, and the log of the size of a part `A` goes by
//! `−(rate² / 4)` times that sum's derivative along `M Jᵀ A / ‖A‖²`, `M = 1 / N`. With `N` in proportion to `√h`, as
//! under label noise, the sum's derivative is that of `2 Σ √h`, the sharpness of arXiv 2511.02773. `h` is the
//! diagonal of the Fisher matrix on the seen triples, from [`FISHER`] batches with cotangents drawn
//! by the model's own softmax, the same draws at both ends of a central difference.

use crate::Result;
use crate::data::Random;
use crate::drift::{CHUNK, FOLLOWED, Readings, SOURCES, Training, WINDOWS, component, dot, groups, opened, saved};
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

/// Batches that the Fisher matrix's diagonal is read off, and the blocks of them that give its error.
const FISHER: usize = 400;
const BLOCKS: usize = 8;
/// The change of the log of a part's size to either side of a central difference.
const ASIDE: f64 = 0.1;

/// Two draws of a normal variable.
fn normals(random: &mut Random) -> [f64; 2] {
    let uniform = |random: &mut Random| ((random.next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
    let (radius, angle) = ((-2.0 * uniform(random).ln()).sqrt(), std::f64::consts::TAU * uniform(random));
    [radius * angle.cos(), radius * angle.sin()]
}

/// A draw `√p ∘ ξ − p · ⟨√p, ξ⟩`, `p` the softmax of `logits` and `ξ` normal: its mean square is the Hessian of the
/// cross-entropy by the logits, `diag p − p pᵀ`.
fn drawn_cotangent(logits: &[f32], random: &mut Random) -> Vec<f64> {
    let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f64> = logits.iter().map(|&z| f64::from(z - top).exp()).collect();
    let sum: f64 = weights.iter().sum();
    let mut noise: Vec<f64> = (0..logits.len().div_ceil(2)).flat_map(|_| normals(random)).collect();
    noise.truncate(logits.len());
    let roots: Vec<f64> = weights.iter().map(|weight| (weight / sum).sqrt()).collect();
    let along: f64 = roots.iter().zip(&noise).map(|(root, one)| root * one).sum();
    roots.iter().zip(&noise).map(|(root, one)| root * one - root * root * along).collect()
}

/// The diagonal of the Fisher matrix of the loss at `weights`, for each of [`BLOCKS`] blocks of batches.
fn fisher(on: &Readings, with: &Training, weights: &[f32]) -> Result<Vec<Vec<f64>>> {
    let mut recipe = on.reader_of(weights)?.recipe;
    let mut random = Random(0x666973686572);
    let mut blocks = vec![vec![0.0; on.shape.parameters()]; BLOCKS];
    for batch in 0..FISHER {
        let mut tokens = vec![0; 3 * WINDOWS];
        for window in 0..WINDOWS {
            let row = with.trained[random.below(with.trained.len())];
            (0..3).for_each(|t| tokens[t * WINDOWS + window] = row[t]);
        }
        recipe.load(&tokens, &vec![NONE; tokens.len()], &[1.0, 0.0, 1.0])?;
        // A draw for each window, of its own generator, so that the threads' order does not matter.
        let seeds: Vec<u64> = (0..WINDOWS).map(|_| random.next()).collect();
        let gradient = recipe.gradient_by(0, |logits| {
            let one = |(row, &seed): (&[f32], &u64)| -> Vec<f32> {
                let scale = 1.0 / (WINDOWS as f64).sqrt();
                drawn_cotangent(row, &mut Random(seed)).iter().map(|value| (value * scale) as f32).collect()
            };
            logits.chunks(P).zip(&seeds).flat_map(one).collect()
        })?;
        let block = &mut blocks[batch * BLOCKS / FISHER];
        block.iter_mut().zip(&gradient).for_each(|(sum, &one)| *sum += f64::from(one).powi(2));
    }
    Ok(blocks)
}

/// `cause sharpness`: one line.
fn sharpness(on: &Readings, with: &Training, update: usize, file: &mut std::fs::File) -> Result<()> {
    let weights = saved(on.dir, on.shape, update)?;
    let mut reader = on.reader_of(&weights)?;
    let (scores, spectrum) = on.spectrum(&weights)?;
    let (preconditioner, _) = reader.preconditioner(&with.run, &with.trained, update)?;
    let mut rates = Vec::new();
    // The table, then the clock's shape, as in `SOURCES`.
    for source in 0..2 {
        let (part, square) = component(&scores, &spectrum, &on.inverse, source);
        let gradient = reader.transposed(&part)?;
        let along: Vec<f64> = gradient.iter().zip(&preconditioner).map(|(g, m)| g * m / square).collect();
        // How far the log of the part's size goes for a unit of `along`.
        let speed = dot(&gradient, &along) / square;
        let unit = ASIDE / speed;
        let moved = |sign: f64| -> Vec<f32> {
            weights.iter().zip(&along).map(|(&weight, one)| (f64::from(weight) + sign * unit * one) as f32).collect()
        };
        let (below, above) = (moved(-1.0), moved(1.0));
        let gone = (sizes(on, &above)?[source] / sizes(on, &below)?[source]).ln() / (2.0 * ASIDE);
        let relative = (dot(&along, &along).sqrt() * unit) / weights.iter().map(|&w| f64::from(w).powi(2)).sum::<f64>().sqrt();
        let (below, above) = (fisher(on, with, &below)?, fisher(on, with, &above)?);
        let slopes: Vec<f64> = below
            .iter()
            .zip(&above)
            .map(|(below, above)| {
                let one = |((below, above), m): ((&f64, &f64), &f64)| {
                    if *below > 0.0 && *above > 0.0 { (above / below).ln() / m } else { 0.0 }
                };
                below.iter().zip(above).zip(&preconditioner).map(one).sum::<f64>() / (2.0 * unit)
            })
            .collect();
        let rate: Vec<f64> = slopes.iter().map(|slope| -with.rate * with.rate / 4.0 * slope * 1000.0).collect();
        let (middle, error) = mean(&rate);
        println!(
            "{update:6}  {:5}  {middle:+.4} ± {error:.4} a thousand updates; moved by {relative:.4} of the weights, {gone:.2} of what was asked",
            SOURCES[source]
        );
        rates.push(json!({"part": SOURCES[source], "rate": middle, "error": error, "moved": relative, "gone": gone}));
    }
    writeln!(file, "{}", json!({"update": update, "parts": rates}))?;
    Ok(())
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
    let usage = "usage: cause refit DIR UPDATE OUT [PART FACTOR]... | spread DIR OUT.jsonl RATE DECAY ORDERS LENGTH UPDATE... | \
                 sharpness DIR OUT.jsonl RATE DECAY UPDATE...";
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
        ("sharpness", [out, rate, decay, updates @ ..]) => {
            let cuda = Cuda::new()?;
            let (on, with) = opened(&cuda, dir, rate.parse()?, decay.parse()?)?;
            let mut file = std::fs::OpenOptions::new().create(true).append(true).open(out)?;
            updates.iter().try_for_each(|update| sharpness(&on, &with, update.parse()?, &mut file))
        }
        _ => Err(usage.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The mean of `c cᵀ` over the draws is `diag p − p pᵀ`, and every draw sums to 0.
    #[test]
    fn the_drawn_cotangents_have_the_hessian_as_their_mean_square() {
        let logits = [0.3f32, -1.0, 1.2, 0.0, 0.7];
        let sum: f64 = logits.iter().map(|&z| f64::from(z).exp()).sum();
        let p: Vec<f64> = logits.iter().map(|&z| f64::from(z).exp() / sum).collect();
        let (draws, mut random) = (200_000, Random(11));
        let mut mean = [[0.0; 5]; 5];
        for _ in 0..draws {
            let one = drawn_cotangent(&logits, &mut random);
            assert!(one.iter().sum::<f64>().abs() < 1e-12);
            (0..25).for_each(|at| mean[at / 5][at % 5] += one[at / 5] * one[at % 5] / f64::from(draws));
        }
        for (i, row) in mean.iter().enumerate() {
            for (j, value) in row.iter().enumerate() {
                let want = if i == j { p[i] } else { 0.0 } - p[i] * p[j];
                assert!((value - want).abs() < 4e-3, "{i} {j}: {value} for {want}");
            }
        }
    }

    #[test]
    fn the_error_of_a_mean_is_that_of_its_values() {
        let (mean, error) = mean(&[1.0, 2.0, 3.0, 6.0]);
        // The squares about 3 are 4 + 1 + 0 + 9 = 14, over 3 and over 4.
        assert_eq!(mean, 3.0);
        assert!((error * error - 14.0 / 12.0).abs() < 1e-12);
    }
}
