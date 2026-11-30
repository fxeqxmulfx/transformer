//! Decompose the actual bias-corrected AdamW direction at saved checkpoints.
//! The second-moment denominator stays fixed across the contributions.

use super::{RelativeClasses, UNITS, energy, measure};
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

// Pair the residual with the conditional 96-class softmax and with the
// nonzero probabilities of the full softmax. The row-constant uniform
// subtraction pairs to zero with the centered residual.
fn direct_damping(model: &Model, w: &[f64], rows: &[Row], classes: &RelativeClasses) -> [f64; 2] {
    let mut mean_logit = [0.0; UNITS];
    let mut mean_probability = [[0.0; UNITS]; 2];
    let mut dot = [0.0; 2];
    let mut total = 0.0;
    model.visit_logits(w, rows, &mut model.scratch(), |row, logits| {
        let shift = logits[1..].iter().sum::<f64>() / UNITS as f64;
        let nonzero_max = logits[1..].iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exponentials: [f64; UNITS] = std::array::from_fn(|i| (logits[i + 1] - nonzero_max).exp());
        let partition = exponentials.iter().sum::<f64>();
        let mass = 1.0 / (1.0 + (logits[0] - nonzero_max - partition.ln()).exp());
        for (offset, &c) in classes[row[2] as usize].iter().enumerate() {
            let z = logits[c] - shift;
            let conditional = exponentials[c - 1] / partition;
            mean_logit[offset] += z;
            total += z * z;
            for (i, p) in [conditional, mass * conditional].into_iter().enumerate() {
                mean_probability[i][offset] += p;
                dot[i] += z * p;
            }
        }
        false
    });
    let count = rows.len() as f64;
    let energy = energy(mean_logit, total, rows.len());
    std::array::from_fn(|i| {
        let mean_dot = energy.mean.iter().zip(mean_probability[i]).map(|(z, p)| z * p).sum::<f64>();
        (dot[i] - mean_dot) / (count * energy.residual)
    })
}

pub fn run(
    dir: &str,
    steps: RangeInclusive<usize>,
    seed: u32,
    model: &Model,
    rows: &[Row],
    classes: &RelativeClasses,
    damping: bool,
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
    if damping {
        println!(
            "step,direct_conditional,direct_full,adam_coherent,adam_residual,raw_coherent,raw_residual,max_direction_error,scale_disagreement"
        );
    } else {
        println!(
            "step,observed,decay,inherited_moment,label,softmax_correction,remainder,max_direction_error,scale_disagreement"
        );
    }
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
            batch_gradient[i] = label - current;
            let reconstructed = directions.iter().map(|d| d[i]).sum::<f64>();
            error = error.max((reconstructed - (w_next[i] - w[i])).abs());
        }
        if error > 1e-8 {
            return Err(format!("step {t} does not match the saved AdamW displacement (error {error:e})").into());
        }
        let mut estimate = |d: &[f64], h: f64, evaluate: &dyn Fn(&[f64]) -> [f64; 2]| {
            for (v, (&x, &u)) in perturbed.iter_mut().zip(w.iter().zip(d)) {
                *v = x + h * u;
            }
            let plus = evaluate(&perturbed);
            for (v, (&x, &u)) in perturbed.iter_mut().zip(w.iter().zip(d)) {
                *v = x - h * u;
            }
            let minus = evaluate(&perturbed);
            std::array::from_fn::<_, 2, _>(|i| (plus[i] - minus[i]) / (2.0 * h))
        };
        let mut disagreement: f64 = 0.0;
        if damping {
            let evaluate = |w: &[f64]| {
                let e = measure(model, w, rows, classes);
                [e.coherent.ln(), e.residual.ln()]
            };
            // Equal Euclidean norms give a comparable probe length without changing either sign.
            let squared_norm = |d: &[f64]| d.iter().map(|x| x * x).sum::<f64>();
            let raw_norm_sq = squared_norm(&batch_gradient);
            if raw_norm_sq > 0.0 {
                let scale = (squared_norm(&directions[3]) / raw_norm_sq).sqrt();
                batch_gradient.iter_mut().for_each(|x| *x *= scale);
            }
            let mut derivative = |d: &[f64]| {
                let coarse = estimate(d, 1e-3, &evaluate);
                let fine = estimate(d, 5e-4, &evaluate);
                for i in 0..2 {
                    disagreement = disagreement.max((coarse[i] - fine[i]).abs());
                }
                fine
            };
            let [adam_c, adam_r] = derivative(&directions[3]);
            let [raw_c, raw_r] = derivative(&batch_gradient);
            let [conditional, full] = direct_damping(model, &w, rows, classes);
            println!(
                "{t},{conditional:.9e},{full:.9e},{adam_c:.9e},{adam_r:.9e},{raw_c:.9e},{raw_r:.9e},{error:.9e},{disagreement:.9e}"
            );
            continue;
        }
        let evaluate = |w: &[f64]| [log_odds(model, w, rows, classes), 0.0];
        let [decay, inherited, label, correction] = std::array::from_fn(|i| {
            let [coarse, _] = estimate(&directions[i], 1e-3, &evaluate);
            let [fine, _] = estimate(&directions[i], 5e-4, &evaluate);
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
