//! Compare the class-aligned and flat parts of the cross-entropy gradient.
//! Only the final competition bound sees the held-out rows.
mod geometry;
#[cfg(test)]
mod tests;

use super::characters::{Wave, mean};
use super::{PAIRS, Profile};
use crate::Outcome;
use crate::data::{BATCH, P, Row};
use crate::model::{Model, Q, VersionTwo};
use crate::train::Run;
use geometry::{Competition, Separation, competition, forces, norm, separate};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

fn align(rows: &[Row], derivatives: &[f64], aligned: &mut Vec<Profile>) {
    for (row, derivative) in rows.iter().zip(derivatives.as_chunks::<Q>().0) {
        aligned.push(std::array::from_fn(|offset| derivative[(row[2] as usize + offset) % P]));
    }
}

/// Recompute both summands independently through the tied network.
/// Filling the padded columns with zero keeps them out of the gradient.
fn pullback(run: &Run, version: &mut VersionTwo, average: &Profile, residual: Option<&[Profile]>) -> Vec<f64> {
    let mut scratch = run.model.scratch();
    let mut total = vec![0.0; run.w.len()];
    let mut partial = vec![0.0; run.w.len()];
    let mut index = 0;
    for rows in run.train.chunks(BATCH) {
        version.forward(&run.model, rows, &mut scratch);
        for (row, derivative) in rows.iter().zip(scratch.r.as_chunks_mut::<Q>().0) {
            for (offset, &value) in average.iter().enumerate() {
                let class = (row[2] as usize + offset) % P;
                derivative[class] = residual.map_or(value, |coefficients| coefficients[index][offset] - value);
            }
            derivative[P..].fill(0.0);
            index += 1;
        }
        partial.fill(0.0);
        version.pullback(&run.model, rows, &mut scratch, &mut partial);
        for (sum, change) in total.iter_mut().zip(&partial) {
            *sum += change;
        }
    }
    for value in &mut total {
        *value *= (run.train.len() as f64).recip();
    }
    total
}

struct Gradient {
    loss: f64,
    length: f64,
    wrong: f64,
    derivatives: [f64; PAIRS],
    flat: Separation,
    aligned: Separation,
    competition: Competition,
}

fn measure(run: &Run) -> Outcome<Gradient> {
    let mut version = VersionTwo::new(&run.model, run.w.len());
    let mut scratch = run.model.scratch();
    let mut partial = vec![0.0; run.w.len()];
    let mut total = vec![0.0; run.w.len()];
    let mut loss = 0.0;
    let mut coefficients = Vec::with_capacity(P * P);
    for rows in run.train.chunks(BATCH) {
        partial.fill(0.0);
        loss += version.gradient(&run.model, &run.w, rows, &mut scratch, &mut partial);
        align(rows, &scratch.r, &mut coefficients);
        for (sum, change) in total.iter_mut().zip(&partial) {
            *sum += change;
        }
    }
    let scale = (run.train.len() as f64).recip();
    loss *= scale;
    for value in &mut total {
        *value *= scale;
    }
    let length = norm(&total);
    let average = mean(&coefficients);
    let wrong: f64 = average[1..].iter().sum();
    if !loss.is_finite() || !length.is_finite() || loss <= 0.0 || wrong > loss + 1e-12 {
        return Err("invalid loss or training gradient".into());
    }
    let derivatives = forces(&average, wrong)?;
    let mut decomposition = |profile: &Profile| {
        let signal = pullback(run, &mut version, profile, None);
        let remainder = pullback(run, &mut version, profile, Some(&coefficients));
        separate(&signal, &remainder, &total)
    };
    let aligned = decomposition(&average)?;
    let mut constant = [wrong / (P - 1) as f64; P];
    constant[0] = -wrong;
    let flat = decomposition(&constant)?;

    let mut held = run.heldout.clone();
    held.resize(held.len().next_multiple_of(4), held[0]);
    for rows in held.chunks(BATCH) {
        version.forward(&run.model, rows, &mut scratch);
        for ((row, logits), derivative) in
            rows.iter().zip(scratch.z.as_chunks::<Q>().0).zip(scratch.r.as_chunks_mut::<Q>().0)
        {
            Model::probabilities(logits, derivative);
            derivative[row[2] as usize] -= 1.0;
        }
        align(rows, &scratch.r, &mut coefficients);
    }
    let competition = competition(&coefficients[..P * P])?;
    Ok(Gradient { loss, length, wrong, derivatives, flat, aligned, competition })
}

pub(super) const HEADER: &str = concat!(
    "seed,epoch,loss,gradient_norm,wrong_probability,minimum_cosine_force,maximum_cosine_force,",
    "flat_norm,flat_remainder_norm,flat_cosine,flat_lower,flat_lower_over_loss,",
    "aligned_norm,aligned_remainder_norm,aligned_cosine,aligned_lower,aligned_lower_over_loss,",
    "maximum_competition,parity_upper,parity_upper_over_wrong_probability"
);

pub(super) fn report(directory: &Path, seed: u32, epoch: usize, details: bool) -> Outcome {
    let run = super::scores::load_run(directory, seed, epoch)?;
    let Gradient { loss, length, wrong, derivatives, flat, aligned, competition } = measure(&run)?;
    if details {
        let mut file = BufWriter::new(File::create(directory.join(format!("cosine-forces-{epoch}.csv")))?);
        writeln!(file, "frequency,negative_derivative,negative_derivative_over_wrong_probability")?;
        for (index, derivative) in derivatives.iter().enumerate() {
            writeln!(file, "{},{},{}", index + 1, derivative * wrong, derivative)?;
        }
        file.flush()?;
    }
    let minimum = derivatives.into_iter().fold(f64::INFINITY, f64::min);
    let maximum = derivatives.into_iter().fold(0.0, f64::max);
    println!(
        "{seed},{epoch},{loss},{length},{wrong},{minimum},{maximum},{},{},{},{},{},{},{},{},{},{},{},{},{}",
        flat.signal,
        flat.remainder,
        flat.cosine,
        flat.lower,
        flat.lower / loss,
        aligned.signal,
        aligned.remainder,
        aligned.cosine,
        aligned.lower,
        aligned.lower / loss,
        competition.maximum,
        competition.upper,
        competition.upper / wrong
    );
    Ok(())
}
