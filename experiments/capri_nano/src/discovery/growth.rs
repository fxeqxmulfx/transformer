//! Radial and orthogonal growth of the mean aligned profile.
//! The fixed direction comes from the quotient label before any training.

use super::{Energy, RelativeClasses, UNITS, measure};
use crate::Outcome;
use crate::cert::{rate, read_state, weights};
use crate::data::{HALF, Row, Sampler, split};
use crate::model::Model;
use std::ops::RangeInclusive;

pub fn radial(
    dir: &str,
    steps: RangeInclusive<usize>,
    model: &Model,
    rows: &[Row],
    classes: &RelativeClasses,
) -> Outcome {
    let mut previous: Option<Energy> = None;
    let mut radial_floor = 0.0;
    let label_norm = (1.0 - 1.0 / UNITS as f64).sqrt();
    println!("step,coherent,residual,label_amplitude,label_energy,radial_floor,radial_gain,transverse_gain");
    for t in steps {
        let w = weights(&read_state(&format!("{dir}/state_{t}.bin"), t)?);
        let current = measure(model, &w, rows, classes);
        let Energy { coherent, residual, .. } = current;
        let label_amplitude = current.mean[0] / label_norm;
        let label_energy = label_amplitude.powi(2);
        print!("{t},{coherent:.12e},{residual:.12e},{label_amplitude:.12e},{label_energy:.12e},");
        if let Some(old) = previous {
            let dot = old.mean.iter().zip(&current.mean).map(|(u, v)| u * v).sum::<f64>();
            // Propagate only the component parallel to the previous mean.
            // The exact decomposition of the current mean still includes
            // its orthogonal component. A zero old mean supplies no direction.
            let factor = if old.coherent > 0.0 { dot / old.coherent } else { 0.0 };
            radial_floor *= factor * factor;
            let radial_gain = old.coherent * (factor - 1.0).powi(2);
            let transverse_gain = current.mean.iter().zip(old.mean).map(|(v, u)| (v - factor * u).powi(2)).sum::<f64>();
            println!("{radial_floor:.12e},{radial_gain:.12e},{transverse_gain:.12e}");
        } else {
            radial_floor = coherent;
            println!("{radial_floor:.12e},,");
        }
        previous = Some(current);
    }
    Ok(())
}

/// Forecast the change of mean using the first AdamW direction from the seed.
/// Open the saved state only after producing the forecast and the full trial step.
pub fn initial(dir: &str, seed: u32, model: &Model, rows: &[Row], classes: &RelativeClasses) -> Outcome {
    let w = crate::data::initial(seed, model.d, model.depth);
    let (train, _) = split(seed);
    let mut sampler = Sampler::new(seed, HALF);
    let batch: Vec<_> = sampler.next().iter().map(|&i| train[i]).collect();
    let mut direction = vec![0.0; model.size()];
    let mut label = vec![0.0; model.size()];
    let mut correction = vec![0.0; model.size()];
    let mut scratch = model.scratch();
    model.gradient(&w, &batch, &mut scratch, &mut direction);
    model.uniform_label_gradient(&w, &batch, &mut scratch, &mut label);
    let eta = rate(0) as f64 / 100.0;
    for i in 0..w.len() {
        let g = direction[i] / batch.len() as f64;
        let gy = label[i] / batch.len() as f64;
        // Both bias corrections cancel against the first moment insertions.
        let denominator = g.abs() + 1e-8;
        direction[i] = -eta * (1e-4 * w[i] + g / denominator);
        label[i] = -eta * gy / denominator;
        correction[i] = -eta * (g - gy) / denominator;
    }
    let mut trial = vec![0.0; w.len()];
    let mut profile_at = |displacement: &[f64], scale: f64| {
        for (trial, (&w, &d)) in trial.iter_mut().zip(w.iter().zip(displacement)) {
            *trial = w + scale * d;
        }
        measure(model, &trial, rows, classes).mean
    };
    let old = profile_at(&direction, 0.0);
    let mut tangent = |displacement: &[f64], h: f64| {
        let (plus, minus) = (profile_at(displacement, h), profile_at(displacement, -h));
        std::array::from_fn::<_, UNITS, _>(|i| (plus[i] - minus[i]) / (2.0 * h))
    };
    let coarse = tangent(&direction, 1e-3);
    let fine = tangent(&direction, 5e-4);
    // Individually preconditioned terms are much larger when the current
    // gradient nearly cancels, so stay closer to the base point for these.
    let label_coarse = tangent(&label, 1e-5);
    let label_fine = tangent(&label, 5e-6);
    let correction_coarse = tangent(&correction, 1e-5);
    let correction_fine = tangent(&correction, 5e-6);
    let next = profile_at(&direction, 1.0);
    let saved = measure(model, &weights(&read_state(&format!("{dir}/state_1.bin"), 1)?), rows, classes).mean;
    println!(
        "relative_class,initial,tangent,one_step,saved,scale_disagreement,label,correction,label_disagreement,correction_disagreement"
    );
    for i in 0..UNITS {
        let predicted = old[i] + fine[i];
        let disagreement = (coarse[i] - fine[i]).abs();
        let label_disagreement = (label_coarse[i] - label_fine[i]).abs();
        let correction_disagreement = (correction_coarse[i] - correction_fine[i]).abs();
        println!(
            "{},{:.12e},{predicted:.12e},{:.12e},{:.12e},{disagreement:.12e},{:.12e},{:.12e},{label_disagreement:.12e},{correction_disagreement:.12e}",
            i + 1,
            old[i],
            next[i],
            saved[i],
            label_fine[i],
            correction_fine[i]
        );
    }
    Ok(())
}
