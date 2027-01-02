//! Numerical cross-check of the exact stationary family in convergence.md.
//! These are derivative probes at specified weights. No training run starts here.
use super::*;
use crate::data::P;
use crate::model::EPS;
use std::f64::consts::SQRT_2;

const WIDTH: usize = 32;

/// The last two blocks are diagonal on the half-sum and half-difference
/// subspaces. The first two act separately on the constant vector.
fn family(last: (f64, f64)) -> (Vec<f64>, f64) {
    let input = -0.2_f64;
    let sigmoid = (1.0 + (-input).exp()).recip();
    let bounded = (input / 6.0).tanh();
    let magnitude = -6.0 * bounded * sigmoid;
    let slope = (1.0 - bounded.powi(2)) * sigmoid - magnitude * (1.0 - sigmoid);
    let divisor = (magnitude.powi(2) + EPS).sqrt();
    let normalized = magnitude / divisor;
    let column_square = 1.0 / (1.0 + EPS);
    let scale = 4.0 * EPS.sqrt();
    let large = (2.0 * column_square - scale.powi(2)).sqrt();
    let mut weights = vec![0.0; PARAMETERS];
    for pair in weights[..P * WIDTH].as_chunks_mut::<2>().0 {
        pair[0] = SQRT_2 * magnitude;
    }
    let mut gain = 1.0;
    for (layer, matrix) in weights[P * WIDTH..].as_chunks_mut::<{ WIDTH * WIDTH }>().0.iter_mut().enumerate() {
        let parallel = (layer + 1) as f64 * input / normalized;
        let transverse = ((32.0 * column_square - parallel.powi(2)) / 31.0).sqrt();
        let (difference, sum) = if layer == 2 { (-scale, large) } else { last };
        if layer < 2 {
            gain *= 1.0 + 0.5 * transverse * slope / divisor;
        }
        for (source, column) in matrix.as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
            for (target, value) in column.iter_mut().enumerate() {
                let diagonal = f64::from(source == target);
                let off_diagonal = f64::from(source.abs_diff(target) == WIDTH / 2);
                let effective = if layer < 2 {
                    transverse * diagonal + (parallel - transverse) / 32.0
                } else {
                    (difference + sum) * 0.5 * diagonal + (sum - difference) * 0.5 * off_diagonal
                };
                *value = effective * (1.0 + EPS).sqrt();
            }
            assert!((norm(column) - 1.0).abs() < 1e-14);
        }
    }
    gain *= (1.0 + large / scale) * (1.0 + last.1 / scale);
    (weights, SQRT_2 * gain / divisor.powi(2))
}

#[test]
fn stationary_family_matches_the_full_training_gradient_and_curvature() {
    let mut objective = Objective::new();
    let scale = 4.0 * EPS.sqrt();
    let large = (2.0 / (1.0 + EPS) - scale.powi(2)).sqrt();
    for last in [(large, -scale), (-scale, large), (-scale, -large)] {
        let (weights, factor) = family(last);
        let (loss, gradient) = objective.evaluate(&weights);
        assert!((loss - (P as f64).ln()).abs() < 1e-10);
        assert!(norm(&gradient) < 1e-8, "stationary gradient norm {}", norm(&gradient));
        let curvature = |token: usize| {
            let mut difference = 0.0;
            for &[left, right, _] in &objective.run.train {
                if left as usize == token {
                    difference += 1.0 / P as f64 - f64::from(right == 0);
                }
            }
            factor * difference / objective.run.train.len() as f64
        };
        let token = (0..P).max_by(|&first, &second| curvature(first).total_cmp(&curvature(second))).unwrap();
        let expected = curvature(token);
        if last.1.abs() == large {
            assert!(expected > 2.0 / RATE);
        }
        let direction = [(0, 0.5), (2, -0.5), (16, 0.5), (18, -0.5)];
        let mut derivative = |distance: f64| {
            let mut perturbed = weights.clone();
            for (channel, value) in direction {
                perturbed[token * WIDTH + channel] += distance * value;
            }
            let (_, gradient) = objective.evaluate(&perturbed);
            direction.iter().map(|&(channel, value)| value * gradient[token * WIDTH + channel]).sum::<f64>()
        };
        let radius = 1e-9;
        let actual = (derivative(radius) - derivative(-radius)) / (2.0 * radius);
        assert!((actual - expected).abs() < 1e-4 * (1.0 + expected.abs()), "{actual} versus {expected}");
    }
}
