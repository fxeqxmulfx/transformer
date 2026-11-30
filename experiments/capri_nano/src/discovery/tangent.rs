//! Test the initial logit tangent along the actual accumulated displacement.
//! The two central differences check numerical sensitivity at ReLU kinks.

use super::{RelativeClasses, UNITS, energy, measure, visit_aligned};
use crate::Outcome;
use crate::cert::{read_state, weights};
use crate::data::Row;
use crate::model::Model;
use std::ops::RangeInclusive;

pub fn run(dir: &str, steps: RangeInclusive<usize>, model: &Model, rows: &[Row], classes: &RelativeClasses) -> Outcome {
    let w0 = weights(&read_state(&format!("{dir}/state_0.bin"), 0)?);
    let mut base = Vec::with_capacity(rows.len() * UNITS);
    visit_aligned(model, &w0, rows, classes, |_, x| base.push(x));
    let mut plus = Vec::with_capacity(base.len());
    let mut perturbed = w0.clone();
    println!("step,actual_fraction,initial_tangent_fraction,scale_disagreement");
    for t in steps {
        let w = weights(&read_state(&format!("{dir}/state_{t}.bin"), t)?);
        let displacement: Vec<_> = w.iter().zip(&w0).map(|(x, y)| x - y).collect();
        let mut tangent = |h: f64| {
            for (v, (&x, &d)) in perturbed.iter_mut().zip(w0.iter().zip(&displacement)) {
                *v = x + h * d;
            }
            plus.clear();
            visit_aligned(model, &perturbed, rows, classes, |_, x| plus.push(x));
            for (v, (&x, &d)) in perturbed.iter_mut().zip(w0.iter().zip(&displacement)) {
                *v = x - h * d;
            }
            let mut mean = [0.0; UNITS];
            let mut total = 0.0;
            let mut i = 0;
            visit_aligned(model, &perturbed, rows, classes, |offset, minus| {
                let value = base[i] + (plus[i] - minus) / (2.0 * h);
                mean[offset] += value;
                total += value * value;
                i += 1;
            });
            let e = energy(mean, total, rows.len());
            e.coherent / (e.coherent + e.residual)
        };
        let estimate = tangent(5e-4);
        let disagreement = (estimate - tangent(1e-3)).abs();
        let actual = measure(model, &w, rows, classes);
        let fraction = actual.coherent / (actual.coherent + actual.residual);
        println!("{t},{fraction:.9e},{estimate:.9e},{disagreement:.9e}");
    }
    Ok(())
}
