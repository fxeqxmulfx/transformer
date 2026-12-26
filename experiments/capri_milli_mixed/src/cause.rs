//! What makes the clock grow by its own share: the models that `recipe --save` wrote, changed by hand or
//! run on many times over. The parts of the scores are those of `drift.rs`.
//!
//! `cause refit DIR UPDATE OUT [PART FACTOR|DIR:UPDATE]... [shake SIZE] [to DIR:UPDATE]`: trains the model at `UPDATE` for [`FITTING`] updates to give
//! its own scores with each `PART` named `FACTOR` times as large, on batches of the whole table, hidden
//! pairs and all, by the mean square of what it lacks, and writes the model to `OUT`. Without a `PART` it is
//! trained as long to give the scores that it gives already, which is the control. With `shake` each pass sees every
//! weight moved by a normal draw of `SIZE` times the root mean square of its matrix, so that the model learns to give
//! the scores in spite of it. With `to` the scores to give are those of another model. With
//! `DIR:UPDATE` for a `FACTOR` the part is that of another model, and it prints how far apart the two parts are. `table-hidden` and
//! `table-seen` take the other table on the hidden pairs alone and on the pairs trained on, `table-half-0` and `table-half-1` on
//! either half of the pairs trained on, drawn once for all, and `table-spectrum` keeps the own table but
//! scales each of its 48 frequencies along the candidates to the power that it has in the other.
//!
//! `cause rescale DIR UPDATE OUT LIKE:UPDATE`: the model at `UPDATE` with each matrix whose scale the scores do not
//! see, all but Up, scaled to the root mean square that it has in the model of `LIKE`, written to `OUT`. It prints how far the
//! scores move. A step of AdamW then goes as far against the weights in both.
//!
//! `cause table DIR OUT UPDATE...`: the table of the pairs itself, `97³` FP32 numbers in the order of `x = a / b`, `c` and
//! the candidate, to `OUT/table-UPDATE.f32`, and to `OUT/seen.bin` a byte for each pair `(x, c)`, 1 if it is trained on.
//!
//! `cause spread DIR OUT.jsonl RATE DECAY ORDERS LENGTH UPDATE...`: from each model `ORDERS` runs of `LENGTH`
//! updates that differ in the batches alone, after [`SETTLE`] updates for the moments; a line of
//! the parts' sizes for each, before and after. It prints the mean change of the balance `ln(A² / T²)` of the
//! clock's shape and the table over a thousand updates, its standard error, and the same for each part.
//!
//! `cause sharpness DIR OUT.jsonl UPDATE...`: how sharp the loss on the seen triples is, `Σ √h` over the table and
//! the matrices, `h` the diagonal of the Hessian: what AdamW lowers near a manifold of minimizers under label noise
//! (arXiv 2511.02773). Each matrix's sum goes times its root mean square, so that a matrix whose scale the
//! scores do not see gives the same at any scale. `h` is the diagonal of the Fisher matrix, from [`FISHER`]
//! batches with cotangents drawn by the model's own softmax, the same batches and draws for every model.
//!
//! `cause noise DIR OUT.jsonl WINDOWS UPDATE...`: the noise of the batches, at a model held still. Over [`DRAWS`] batches of
//! `WINDOWS` triples, drawn as training draws them, `noise` is the root of the sum over the table and the matrices
//! of the gradient's variance, and `signal` that of its mean's square, both of the mean loss of a batch. Of
//! the gradient's mean square, which AdamW divides by, `random` is the part that is variance, the
//! mean over the weights, and `small` the share of weights whose root mean square is below AdamW's `ε`, with the loss
//! as `recipe` scales it, over 2,048 windows whatever `WINDOWS` is.
//!
//! `cause blur DIR OUT.jsonl SIZE DRAWS all|groups UPDATE...`: how much of each part a blur of the weights takes. Every weight of
//! the table and the matrices, or of one group at a time, moves by a normal draw of `SIZE` times the root mean
//! square of its matrix, and by the same draw the other way, so that the first order cancels. `blur` is minus the mean
//! change of the log of the part's size, over `SIZE²`: it does not see the scale of a matrix that the
//! scores do not see.

use crate::Result;
use crate::data::Random;
use crate::drift::{CHUNK, FOLLOWED, Field, Readings, SOURCES, Training, WINDOWS, component, groups, opened, saved};
use crate::recipe::NONE;
use crate::model::{P, Shape};
use crate::spectral::{TRIPLES, over_values};
use crate::Run;
use kernite_cuda::Cuda;
use serde_json::{Value, json};
use std::f64::consts::TAU;
use std::io::Write;
use std::path::Path;

/// Updates of a refit, and the rate of its first, which falls to 0 on a line.
const FITTING: usize = 10_000;
const FIT_RATE: f64 = 1e-2;
/// Normal draws that the shakes of a refit are taken from.
const SHAKES: usize = 1 << 22;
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

/// What a refit does to a part of the scores: makes it so many times as large, or takes that of another model's weights.
pub(crate) enum Edit {
    Times(f64),
    From(Vec<f32>, Taken),
    /// These scores, by `x = a / b`, `c` and the candidate.
    Given(Vec<f32>),
}

/// What is taken of the other model's part: all of it, the half on the pairs that are trained on or not, or the power of each
/// frequency along the candidates.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Taken {
    All,
    Pairs { trained: bool },
    Half(bool),
    Spectrum,
}

/// The pairs that `which` takes, `seen` those trained on.
fn chosen_pairs(seen: &[bool], which: Taken) -> Vec<bool> {
    let mut random = Random(0x68616c66);
    let one = |&seen: &bool| {
        let side = random.below(2) == 1;
        match which {
            Taken::Pairs { trained } => seen == trained,
            Taken::Half(half) => seen && side == half,
            Taken::All | Taken::Spectrum => true,
        }
    };
    seen.iter().map(one).collect()
}

/// The power of each frequency along the candidates, `0` to `48`, over the rows of `field`.
fn powers(field: &[f32]) -> Vec<f64> {
    let shifted = over_values(|lag| {
        field.chunks(P).map(|row| (0..P).map(|q| f64::from(row[q]) * f64::from(row[(q + lag) % P])).sum::<f64>()).sum::<f64>()
    });
    let wave = |frequency: usize, lag: usize| (TAU * (frequency * lag % P) as f64 / P as f64).cos();
    (0..=P / 2).map(|frequency| (0..P).map(|lag| shifted[lag] * wave(frequency, lag)).sum()).collect()
}

/// `field` with each frequency along the candidates scaled to the power that it has in `other`.
fn with_powers_of(field: &[f32], other: &[f32]) -> Field {
    let own = powers(field);
    // A frequency that the field does not have, up to rounding, is left alone.
    let least = 1e-9 * own.iter().sum::<f64>();
    let gain = |(own, other): (&f64, f64)| if *own > least { (other.max(0.0) / own).sqrt() } else { 1.0 };
    let gains: Vec<f64> = own.iter().zip(powers(other)).map(gain).collect();
    let wave = |frequency: usize, lag: usize| (TAU * (frequency * lag % P) as f64 / P as f64).cos();
    let filter: Vec<f32> = (0..P)
        .map(|lag| {
            let waves: f64 = (1..=P / 2).map(|frequency| 2.0 * gains[frequency] * wave(frequency, lag)).sum();
            ((gains[0] + waves) / P as f64) as f32
        })
        .collect();
    let rows = field.len() / P;
    let parts = over_values(|part| {
        field[rows * part / P * P..rows * (part + 1) / P * P]
            .chunks(P)
            .flat_map(|row| (0..P).map(|q| (0..P).map(|lag| row[(q + lag) % P] * filter[lag]).sum::<f32>()).collect::<Vec<_>>())
            .collect::<Vec<_>>()
    });
    parts.concat()
}

/// `cause refit`, with an edit for each place of [`SOURCES`] named.
pub(crate) fn refit(on: &Readings, with: &Training, update: usize, out: &Path, edits: &[(usize, Edit)], shake: f64, to: Option<&[f32]>) -> Result<()> {
    let weights = saved(on.dir, on.shape, update)?;
    let (mut wanted, spectrum) = on.spectrum(to.unwrap_or(&weights))?;
    let first = wanted.clone();
    println!("before  {}", line(&sizes(on, &weights)?));
    for (source, edit) in edits {
        let own = component(&first, &spectrum, &on.inverse, *source).0;
        match edit {
            Edit::Times(factor) => wanted.iter_mut().zip(&own).for_each(|(sum, one)| *sum += (factor - 1.0) as f32 * one),
            Edit::Given(given) => {
                for ((sum, own), &[a, b, c, _]) in wanted.chunks_mut(P).zip(own.chunks(P)).zip(&on.table) {
                    let row = &given[pair_of(&on.inverse, a, b, c) * P..][..P];
                    sum.iter_mut().zip(own.iter().zip(row)).for_each(|(sum, (own, given))| *sum += given - own);
                }
            }
            Edit::From(other, which) => {
                let (scores, spectrum) = on.spectrum(other)?;
                let mut taken = component(&scores, &spectrum, &on.inverse, *source).0;
                match which {
                    Taken::All => {}
                    Taken::Spectrum => taken = with_powers_of(&own, &taken),
                    Taken::Pairs { .. } | Taken::Half(_) => {
                        let pairs = chosen_pairs(&with.pairs(&on.inverse), *which);
                        for ((taken, own), &[a, b, c, _]) in taken.chunks_mut(P).zip(own.chunks(P)).zip(&on.table) {
                            if !pairs[pair_of(&on.inverse, a, b, c)] {
                                taken.copy_from_slice(own);
                            }
                        }
                    }
                }
                let apart = own.iter().zip(&taken).map(|(a, b)| f64::from(a - b).powi(2)).sum::<f64>() / own.len() as f64;
                println!("{} of the two apart {:.3}", SOURCES[*source], apart.sqrt());
                wanted.iter_mut().zip(own.iter().zip(&taken)).for_each(|(sum, (own, taken))| *sum += taken - own);
            }
        }
    }
    let mut recipe = on.reader_of(&weights)?.recipe;
    let mut random = Random(0x7265666974);
    let mut lacking = 0.0;
    // The draws of a shake are a stretch of these, from a place drawn anew for each matrix.
    let pool: Vec<f32> = if shake > 0.0 {
        (0..SHAKES / 2).flat_map(|_| normals(&mut random)).map(|draw| draw as f32).collect()
    } else {
        Vec::new()
    };
    let scales = scales(on.shape, &weights);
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
            if shake > 0.0 {
                let mut moves = Vec::with_capacity(on.shape.gains());
                for (range, scale) in &scales {
                    let place = random.below(SHAKES - range.len());
                    moves.extend(pool[place..place + range.len()].iter().map(|draw| (f64::from(*draw) * shake * scale) as f32));
                }
                recipe.shake(&moves)?;
            }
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

/// The root mean square of `weights` over each matrix.
fn scales(shape: Shape, weights: &[f32]) -> Vec<(std::ops::Range<usize>, f64)> {
    let square = |range: &std::ops::Range<usize>| weights[range.clone()].iter().map(|&weight| f64::from(weight).powi(2)).sum::<f64>();
    matrices(shape).into_iter().map(|range| (range.clone(), (square(&range) / range.len() as f64).sqrt())).collect()
}

/// `weights` with each matrix but the Ups scaled to the root mean square that it has in `like`.
fn rescaled(shape: Shape, weights: &[f32], like: &[f32]) -> Vec<f32> {
    let ups: Vec<usize> = (0..shape.layers).map(|layer| shape.up(layer)).collect();
    let mut out = weights.to_vec();
    for ((range, now), (_, then)) in scales(shape, weights).into_iter().zip(scales(shape, like)) {
        if !ups.contains(&range.start) {
            out[range].iter_mut().for_each(|weight| *weight = (f64::from(*weight) * then / now) as f32);
        }
    }
    out
}

/// `DIR:UPDATE`.
fn named(shape: Shape, name: &str) -> Result<Vec<f32>> {
    let (dir, update) = name.rsplit_once(':').ok_or(format!("cause: {name} is not DIR:UPDATE"))?;
    saved(Path::new(dir), shape, update.parse()?)
}

/// The place of the pair `(a / b, c)`.
fn pair_of(inverse: &[u32], a: u32, b: u32, c: u32) -> usize {
    (a * inverse[b as usize]) as usize % P * P + c as usize
}

impl Training {
    /// Which pairs `(a / b, c)` are trained on.
    fn pairs(&self, inverse: &[u32]) -> Vec<bool> {
        let mut seen = vec![false; P * P];
        self.trained.iter().for_each(|&[a, b, c, _]| seen[pair_of(inverse, a, b, c)] = true);
        seen
    }
}

/// The table of `scores` by `x`, `c` and the candidate. It is the same for the 96 pairs `a / b = x` but for 0, where `b` is free.
fn pairs_table(on: &Readings, weights: &[f32]) -> Result<Vec<f32>> {
    let (scores, spectrum) = on.spectrum(weights)?;
    let table = component(&scores, &spectrum, &on.inverse, 0).0;
    let mut sums = vec![0.0f64; P * P * P];
    for (scores, &[a, b, c, _]) in table.chunks(P).zip(&on.table) {
        sums[pair_of(&on.inverse, a, b, c) * P..][..P].iter_mut().zip(scores).for_each(|(sum, &one)| *sum += f64::from(one));
    }
    Ok(sums.iter().map(|sum| (sum / (P - 1) as f64) as f32).collect())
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
    let parts = sizes(on, &weights)?;
    let share = parts[1].powi(2) / (parts[1].powi(2) + parts[0].powi(2));
    let sums: Vec<f64> = fisher(on, with, &weights)?
        .iter()
        .map(|block| {
            let of = |range: std::ops::Range<usize>| {
                let squares = weights[range.clone()].iter().map(|&weight| f64::from(weight).powi(2)).sum::<f64>();
                let size = (squares / range.len() as f64).sqrt();
                let batches = (FISHER / BLOCKS) as f64;
                size * block[range].iter().map(|sum| (sum / batches).sqrt()).sum::<f64>()
            };
            matrices(on.shape).into_iter().map(of).sum()
        })
        .collect();
    let (middle, error) = mean(&sums);
    println!("{update:6}  share {share:.3}  sharpness {middle:.1} ± {error:.1}");
    writeln!(file, "{}", json!({"update": update, "share": share, "sharpness": middle, "error": error}))?;
    Ok(())
}

/// The matrices of `shape`, the table's rows first.
fn matrices(shape: Shape) -> Vec<std::ops::Range<usize>> {
    let mut starts = vec![0];
    for l in 0..shape.layers {
        starts.extend([shape.q(l), shape.k(l), shape.v(l), shape.out(l), shape.up(l), shape.down(l)]);
    }
    starts.push(shape.gains());
    starts.windows(2).map(|pair| pair[0]..pair[1]).collect()
}

/// Batches that the noise is read off, and AdamW's `ε`.
const DRAWS: usize = 500;
const EPSILON: f64 = 1e-8;

/// The square of the mean and the variance, without bias, of `count` values of sum `sum` and sum of squares `squares`.
fn signal_and_noise(sum: f64, squares: f64, count: f64) -> (f64, f64) {
    let variance = (squares - sum * sum / count) / (count - 1.0);
    ((sum / count).powi(2) - variance / count, variance)
}

/// `cause noise`: one line.
fn noise(on: &Readings, with: &Training, windows: usize, update: usize, file: &mut std::fs::File) -> Result<()> {
    let weights = saved(on.dir, on.shape, update)?;
    let mut recipe = on.reader_of(&weights)?.recipe;
    let run = Run { fewer: Some((0, windows)), ..with.run };
    let count = on.shape.gains();
    let (mut sums, mut squares) = (vec![0.0; count], vec![0.0; count]);
    for start in (0..DRAWS).step_by(CHUNK) {
        with.load(&mut recipe, &run, update, start, CHUNK)?;
        for slot in 0..CHUNK {
            let gradient = recipe.loss_gradient(slot)?;
            for ((sum, square), one) in sums.iter_mut().zip(&mut squares).zip(&gradient) {
                *sum += f64::from(*one);
                *square += f64::from(*one).powi(2);
            }
        }
    }
    let loss = recipe.train_loss()? / (DRAWS * windows) as f64;
    let draws = DRAWS as f64;
    let parts: Vec<(f64, f64)> = sums.iter().zip(&squares).map(|(&sum, &square)| signal_and_noise(sum, square, draws)).collect();
    // From the mean over 2,048 windows to that over those asked.
    let scale = WINDOWS as f64 / windows as f64;
    let total = |of: fn(&(f64, f64)) -> f64| parts.iter().map(of).sum::<f64>().max(0.0).sqrt() * scale;
    let (signal, noise) = (total(|part| part.0), total(|part| part.1));
    let sizes: Vec<f64> = squares.iter().map(|square| (square / draws).sqrt()).collect();
    let moving = sizes.iter().filter(|&&size| size > 0.0).count().max(1) as f64;
    let shares = parts.iter().zip(&sizes).filter(|(_, size)| **size > 0.0).map(|(part, size)| part.1 / (size * size));
    let random = shares.sum::<f64>() / moving;
    let small = sizes.iter().filter(|&&size| size < EPSILON).count() as f64 / count as f64;
    let middle = {
        let mut sorted = sizes;
        sorted.sort_by(f64::total_cmp);
        sorted[count / 2]
    };
    println!(
        "{update:6}  {windows:4} windows  loss {loss:.5}  noise {noise:.3e}  signal {signal:.3e}  random {random:.3}  \
         middle weight {middle:.2e}  small {small:.3}"
    );
    writeln!(file, "{}", json!({"update": update, "windows": windows, "loss": loss, "noise": noise, "signal": signal,
        "random": random, "middle": middle, "small": small}))?;
    Ok(())
}

/// `weights` with each matrix in `moved` moved by `size` times its root mean square times a normal draw, and by
/// minus that.
fn blurred(shape: Shape, weights: &[f32], moved: &std::ops::Range<usize>, size: f64, random: &mut Random) -> [Vec<f32>; 2] {
    let mut out = [weights.to_vec(), weights.to_vec()];
    for (range, scale) in scales(shape, weights).into_iter().filter(|(range, _)| moved.contains(&range.start)) {
        let scale = size * scale;
        for at in range.step_by(2) {
            for (at, draw) in (at..at + 2).zip(normals(random)) {
                out[0][at] = (f64::from(weights[at]) + scale * draw) as f32;
                out[1][at] = (f64::from(weights[at]) - scale * draw) as f32;
            }
        }
    }
    out
}

/// `cause blur`: one line.
fn blur(on: &Readings, size: f64, draws: usize, by_group: bool, update: usize, file: &mut std::fs::File) -> Result<()> {
    let weights = saved(on.dir, on.shape, update)?;
    let first = sizes(on, &weights)?;
    let mut moved = vec![("all".to_string(), 0..on.shape.gains())];
    if by_group {
        moved = groups(on.shape).into_iter().filter(|group| group.1.start < on.shape.gains()).collect();
    }
    let mut lines = Vec::new();
    for (name, range) in &moved {
        let mut random = Random(0x626c7572);
        let mut taken: Vec<Vec<f64>> = vec![Vec::new(); SOURCES.len()];
        for _ in 0..draws {
            let mut change = vec![0.0; SOURCES.len()];
            for one in blurred(on.shape, &weights, range, size, &mut random) {
                let after = sizes(on, &one)?;
                (0..SOURCES.len()).for_each(|part| change[part] -= (after[part] / first[part]).ln() / 2.0 / (size * size));
            }
            taken.iter_mut().zip(change).for_each(|(all, one)| all.push(one));
        }
        let parts: Vec<(f64, f64)> = taken.iter().map(|values| mean(values)).collect();
        let show: String =
            SOURCES.iter().zip(&parts).map(|(part, (middle, error))| format!("{part} {middle:.1} ± {error:.1}  ")).collect();
        println!("{update:6}  {name:10}  {show}");
        let of = |at: fn(&(f64, f64)) -> f64| -> Value {
            SOURCES.iter().zip(&parts).map(|(part, pair)| (part.to_string(), json!(at(pair)))).collect()
        };
        lines.push(json!({"moved": name, "blur": of(|pair| pair.0), "error": of(|pair| pair.1)}));
    }
    let named: Value = SOURCES.iter().zip(&first).map(|(part, size)| (part.to_string(), json!(size))).collect();
    writeln!(file, "{}", json!({"update": update, "size": size, "parts": named, "blurs": lines}))?;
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
    let usage = "usage: cause refit DIR UPDATE OUT [PART FACTOR|DIR:UPDATE]... [shake SIZE] [to DIR:UPDATE] | \
                 rescale DIR UPDATE OUT LIKE:UPDATE | table DIR OUT UPDATE... | spread DIR OUT.jsonl RATE DECAY ORDERS LENGTH UPDATE... | \
                 sharpness DIR OUT.jsonl UPDATE... | noise DIR OUT.jsonl WINDOWS UPDATE... | \
                 blur DIR OUT.jsonl SIZE DRAWS all|groups UPDATE...";
    let [mode, dir, rest @ ..] = args else { return Err(usage.into()) };
    let dir = Path::new(dir);
    match (mode.as_str(), rest) {
        ("refit", [update, out, pairs @ ..]) if pairs.len().is_multiple_of(2) => {
            let cuda = Cuda::new()?;
            let (on, with) = opened(&cuda, dir, 0.0, 0.0)?;
            let (mut edits, mut shake, mut to) = (Vec::new(), 0.0, None);
            for pair in pairs.chunks(2) {
                if pair[0] == "shake" {
                    shake = pair[1].parse()?;
                    continue;
                }
                if pair[0] == "to" {
                    to = Some(named(on.shape, &pair[1])?);
                    continue;
                }
                let (name, which) = match pair[0].as_str() {
                    "table-hidden" => ("table", Taken::Pairs { trained: false }),
                    "table-seen" => ("table", Taken::Pairs { trained: true }),
                    "table-half-0" => ("table", Taken::Half(false)),
                    "table-half-1" => ("table", Taken::Half(true)),
                    "table-spectrum" => ("table", Taken::Spectrum),
                    name => (name, Taken::All),
                };
                let at = SOURCES.iter().position(|source| *source == name).ok_or(format!("cause: no part {name}"))?;
                let edit = if pair[1].contains(':') || which != Taken::All {
                    Edit::From(named(on.shape, &pair[1])?, which)
                } else {
                    Edit::Times(pair[1].parse()?)
                };
                edits.push((at, edit));
            }
            refit(&on, &with, update.parse()?, Path::new(out), &edits, shake, to.as_deref())
        }
        ("table", [out, updates @ ..]) => {
            let cuda = Cuda::new()?;
            let (on, with) = opened(&cuda, dir, 0.0, 0.0)?;
            std::fs::create_dir_all(out)?;
            let seen: Vec<u8> = with.pairs(&on.inverse).into_iter().map(u8::from).collect();
            std::fs::write(Path::new(out).join("seen.bin"), seen)?;
            updates.iter().try_for_each(|update| {
                let table = pairs_table(&on, &saved(on.dir, on.shape, update.parse()?)?)?;
                let bytes: Vec<u8> = table.iter().flat_map(|value| value.to_le_bytes()).collect();
                Ok(std::fs::write(Path::new(out).join(format!("table-{update}.f32")), bytes)?)
            })
        }
        ("rescale", [update, out, like]) => {
            let cuda = Cuda::new()?;
            let on = opened(&cuda, dir, 0.0, 0.0)?.0;
            let update = update.parse()?;
            let weights = saved(on.dir, on.shape, update)?;
            let after = rescaled(on.shape, &weights, &named(on.shape, like)?);
            let (one, other) = (on.spectrum(&weights)?.0, on.spectrum(&after)?.0);
            let apart = one.iter().zip(&other).map(|(a, b)| f64::from(a - b).powi(2)).sum::<f64>() / one.len() as f64;
            println!("before  {}\nafter   {}", line(&sizes(&on, &weights)?), line(&sizes(&on, &after)?));
            println!("scores apart {:.2e}", apart.sqrt());
            written(on.dir, Path::new(out), update, &after)
        }
        ("spread", [out, rate, decay, orders, length, updates @ ..]) => {
            let cuda = Cuda::new()?;
            let (on, with) = opened(&cuda, dir, rate.parse()?, decay.parse()?)?;
            let mut file = std::fs::OpenOptions::new().create(true).append(true).open(out)?;
            let (orders, length) = (orders.parse()?, length.parse()?);
            updates.iter().try_for_each(|update| spread(&on, &with, orders, length, update.parse()?, &mut file))
        }
        ("noise", [out, windows, updates @ ..]) => {
            let cuda = Cuda::new()?;
            let (on, with) = opened(&cuda, dir, 0.0, 0.0)?;
            let mut file = std::fs::OpenOptions::new().create(true).append(true).open(out)?;
            let windows = windows.parse()?;
            if windows == 0 || windows > WINDOWS {
                return Err(format!("cause: noise takes 1 to {WINDOWS} windows").into());
            }
            updates.iter().try_for_each(|update| noise(&on, &with, windows, update.parse()?, &mut file))
        }
        ("blur", [out, size, draws, which, updates @ ..]) if which == "all" || which == "groups" => {
            let cuda = Cuda::new()?;
            let (on, _) = opened(&cuda, dir, 0.0, 0.0)?;
            let mut file = std::fs::OpenOptions::new().create(true).append(true).open(out)?;
            let (size, draws) = (size.parse()?, draws.parse()?);
            updates.iter().try_for_each(|update| blur(&on, size, draws, which == "groups", update.parse()?, &mut file))
        }
        ("sharpness", [out, updates @ ..]) => {
            let cuda = Cuda::new()?;
            let (on, with) = opened(&cuda, dir, 0.0, 0.0)?;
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

    /// The two moves are opposite, of the size asked in each matrix moved, and leave the others alone.
    #[test]
    fn the_blur_moves_what_it_is_told_to() {
        let shape = Shape::new(128, 4, 128, 2);
        let weights: Vec<f32> = (0..shape.parameters()).map(|at| if at < shape.q(1) { 1.0 } else { 3.0 }).collect();
        let [one, other] = blurred(shape, &weights, &(shape.q(1)..shape.up(1)), 0.1, &mut Random(3));
        for range in matrices(shape) {
            let moves: Vec<f64> = range.clone().map(|at| f64::from(one[at] - weights[at])).collect();
            assert!(range.clone().all(|at| (one[at] + other[at] - 2.0 * weights[at]).abs() < 1e-5));
            let size = (moves.iter().map(|value| value * value).sum::<f64>() / moves.len() as f64).sqrt();
            let want = if (shape.q(1)..shape.up(1)).contains(&range.start) { 0.3 } else { 0.0 };
            assert!((size - want).abs() < 0.01, "{range:?}: {size}");
        }
        assert_eq!(one[shape.gains()..], weights[shape.gains()..]);
    }

    #[test]
    fn a_rescaled_model_has_the_sizes_asked_for() {
        let shape = Shape::new(128, 4, 128, 2);
        let of = |factor: f32| -> Vec<f32> { (0..shape.parameters()).map(|at| factor * (1.0 + (at % 7) as f32)).collect() };
        let (weights, like) = (of(1.0), of(0.5));
        let after = rescaled(shape, &weights, &like);
        for range in matrices(shape) {
            let want = if range.start == shape.up(0) || range.start == shape.up(1) { &weights } else { &like };
            assert!(range.clone().all(|at| (after[at] - want[at]).abs() < 1e-5), "{range:?}");
        }
        assert_eq!(after[shape.gains()..], weights[shape.gains()..]);
    }

    /// The rows take the powers asked for, and keep the phases: a row of one wave is scaled.
    #[test]
    fn a_table_takes_the_powers_of_another() {
        let waves = |sizes: [f64; 2]| -> Vec<f32> {
            let wave = |at: usize, row: usize, frequency: usize| (TAU * (at * frequency + 5 * row) as f64 / P as f64).sin();
            let one = |at: usize, row: usize| sizes[0] * wave(at, row, 3) + sizes[1] * wave(at, row, 41);
            (0..4 * P).map(|at| one(at % P, at / P) as f32).collect()
        };
        let (own, other) = (waves([1.0, 2.0]), waves([3.0, 0.5]));
        let after = with_powers_of(&own, &other);
        assert!(after.iter().zip(&other).all(|(a, b)| (a - b).abs() < 1e-4));
        let all = powers(&own);
        let squares = all[0] + 2.0 * all[1..].iter().sum::<f64>();
        let direct = own.iter().map(|&value| f64::from(value).powi(2)).sum::<f64>() * P as f64;
        assert!((squares / direct - 1.0).abs() < 1e-6, "{squares} {direct}");
    }

    #[test]
    fn the_two_halves_make_the_pairs_trained_on() {
        let seen: Vec<bool> = (0..P * P).map(|pair| pair % 19 != 0).collect();
        let [one, other] = [false, true].map(|half| chosen_pairs(&seen, Taken::Half(half)));
        assert!((0..P * P).all(|pair| !(one[pair] && other[pair]) && (one[pair] || other[pair]) == seen[pair]));
        let count = |pairs: &[bool]| pairs.iter().filter(|&&one| one).count() as f64;
        assert!((count(&one) / count(&seen) - 0.5).abs() < 0.03);
    }

    /// Without bias: over all samples of three of the values 1, 2 and 6, with replacement, the two means are the
    /// square of their mean 3 and their variance 14 / 3.
    #[test]
    fn the_signal_and_the_noise_have_no_bias() {
        let values = [1.0f64, 2.0, 6.0];
        let (mut signal, mut noise) = (0.0, 0.0);
        for at in 0..27 {
            let sample = [values[at % 3], values[at / 3 % 3], values[at / 9]];
            let squares = sample.iter().map(|value| value * value).sum();
            let (one, other) = signal_and_noise(sample.iter().sum(), squares, 3.0);
            (signal, noise) = (signal + one / 27.0, noise + other / 27.0);
        }
        assert!((signal - 9.0).abs() < 1e-12 && (noise - 14.0 / 3.0).abs() < 1e-12, "{signal} {noise}");
    }

    #[test]
    fn the_error_of_a_mean_is_that_of_its_values() {
        let (mean, error) = mean(&[1.0, 2.0, 3.0, 6.0]);
        // The squares about 3 are 4 + 1 + 0 + 9 = 14, over 3 and over 4.
        assert_eq!(mean, 3.0);
        assert!((error * error - 14.0 / 12.0).abs() < 1e-12);
    }
}
