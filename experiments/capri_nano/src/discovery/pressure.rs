//! Decompose the actual bias-corrected AdamW direction at saved checkpoints.
//! The second-moment denominator stays fixed across the contributions.

use super::{RelativeClasses, measure};
use crate::Outcome;
use crate::cert::{moments, rate, read_state, weights};
use crate::data::{HALF, Row, Sampler, split};
use crate::model::Model;
use std::ops::RangeInclusive;

const BETA1: f64 = 0.9;
const BETA2: f64 = 0.98;
const EPSILON: f64 = 1e-8;
const DECAY: f64 = 1e-4;

fn log_odds(model: &Model, w: &[f64], rows: &[Row], classes: &RelativeClasses) -> f64 {
    let energy = measure(model, w, rows, classes);
    (energy.coherent / energy.residual).ln()
}

pub fn run(
    dir: &str,
    steps: RangeInclusive<usize>,
    seed: u32,
    model: &Model,
    rows: &[Row],
    classes: &RelativeClasses,
) -> Outcome {
    let (train, _) = split(seed);
    let mut sampler = Sampler::new(seed, HALF);
    for _ in 0..*steps.start() {
        sampler.next();
    }
    let mut scratch = model.scratch();
    let n = model.size();
    let mut batch_gradient = vec![0.0; n];
    let mut label_gradient = vec![0.0; n];
    let mut directions = [(); 4].map(|()| vec![0.0; n]);
    let mut perturbed = vec![0.0; n];
    println!(
        "step,observed,decay,inherited_moment,label,softmax_correction,remainder,max_direction_error,scale_disagreement"
    );
    for t in steps {
        let s = read_state(&format!("{dir}/state_{t}.bin"), t)?;
        let next = read_state(&format!("{dir}/state_{}.bin", t + 1), t + 1)?;
        let w = weights(&s);
        let w_next = weights(&next);
        let (first, _) = moments(&s);
        let (_, roots) = moments(&next);
        let batch: Vec<_> = sampler.next().iter().map(|&i| train[i]).collect();
        model.gradient(&w, &batch, &mut scratch, &mut batch_gradient);
        model.uniform_label_gradient(&w, &batch, &mut scratch, &mut label_gradient);
        let eta = rate(t) as f64 / 100.0;
        let time = (t + 1) as f64;
        let b1 = 1.0 - BETA1.powf(time);
        let sqrt_b2 = (1.0 - BETA2.powf(time)).sqrt();
        let mut error: f64 = 0.0;
        for i in 0..n {
            let scale = -eta / (b1 * (roots[i] / sqrt_b2 + EPSILON));
            let label = label_gradient[i] / batch.len() as f64;
            let current = batch_gradient[i] / batch.len() as f64;
            directions[0][i] = -eta * DECAY * w[i];
            directions[1][i] = scale * BETA1 * first[i];
            directions[2][i] = scale * (1.0 - BETA1) * label;
            directions[3][i] = scale * (1.0 - BETA1) * (current - label);
            let reconstructed = directions.iter().map(|d| d[i]).sum::<f64>();
            error = error.max((reconstructed - (w_next[i] - w[i])).abs());
        }
        if error > 1e-8 {
            return Err(format!("step {t} does not match the saved AdamW displacement (error {error:e})").into());
        }
        let mut estimate = |d: &[f64], h: f64| {
            for (v, (&x, &u)) in perturbed.iter_mut().zip(w.iter().zip(d)) {
                *v = x + h * u;
            }
            let plus = log_odds(model, &perturbed, rows, classes);
            for (v, (&x, &u)) in perturbed.iter_mut().zip(w.iter().zip(d)) {
                *v = x - h * u;
            }
            (plus - log_odds(model, &perturbed, rows, classes)) / (2.0 * h)
        };
        let mut disagreement: f64 = 0.0;
        let [decay, inherited, label, correction] = std::array::from_fn(|i| {
            let coarse = estimate(&directions[i], 1e-3);
            let fine = estimate(&directions[i], 5e-4);
            disagreement = disagreement.max((coarse - fine).abs());
            fine
        });
        let observed = log_odds(model, &w_next, rows, classes) - log_odds(model, &w, rows, classes);
        let remainder = observed - decay - inherited - label - correction;
        println!(
            "{t},{observed:.9e},{decay:.9e},{inherited:.9e},{label:.9e},{correction:.9e},{remainder:.9e},{error:.9e},{disagreement:.9e}"
        );
    }
    Ok(())
}
