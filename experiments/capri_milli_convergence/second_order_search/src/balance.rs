//! The least penalty among the weights with the same outputs, for a product of two matrices.
//!
//! The codes `U` and the readout `V` have the outputs of `U G` and `V G⁻ᵀ` for every invertible `G`. The loss does not change
//! along these weights and the penalty hardly does, so a descent is slow there, and also Newton, whose steps are straight.
//! Here `G` is found by Newton alone, and the weights move without changing an output.

use crate::linear::{add_scaled, cholesky, dot, inverse, norm, solve_lower, solve_upper};
use crate::problem::{Model, Problem};

/// Both matrices times `I + change` and the transpose of its inverse.
fn turned(problem: &Problem, weights: &[f64], change: &[f64]) -> Vec<f64> {
    let width = problem.width;
    let mut forward = change.to_vec();
    (0..width).for_each(|unit| forward[unit * width + unit] += 1.0);
    let back = inverse(&forward, width);
    let mut result = vec![0.0; weights.len()];
    for (block, (old, new)) in weights.chunks_exact(width).zip(result.chunks_exact_mut(width)).enumerate() {
        for unit in 0..width {
            if block < problem.quotients.len() {
                add_scaled(old[unit], &forward[unit * width..(unit + 1) * width], new);
            } else {
                new[unit] = dot(old, &back[unit * width..(unit + 1) * width]);
            }
        }
    }
    result
}

/// The slope of the penalty in the change of `G`, and its second derivative.
fn slope_and_bend(problem: &Problem, weights: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let width = problem.width;
    let size = width * width;
    let (mut slope, mut bend) = (vec![0.0; size], vec![0.0; size * size]);
    let mut readout_slopes = vec![0.0; size];
    for (block, row) in weights.chunks_exact(width).enumerate() {
        let is_code = block < problem.quotients.len();
        for target in 0..width {
            let (first, second) = problem.penalty_slopes(block * width + target, row[target]);
            for source in 0..width {
                let place = if is_code { source * width + target } else { target * width + source };
                slope[place] += if is_code { first * row[source] } else { -first * row[source] };
                if !is_code {
                    readout_slopes[source * width + target] += first * row[source];
                }
                for other in 0..width {
                    let beside = if is_code { other * width + target } else { target * width + other };
                    bend[place * size + beside] += second * row[source] * row[other];
                }
            }
        }
    }
    for first in 0..width {
        for second in 0..width {
            for middle in 0..width {
                let (left, right) = (middle * width + first, second * width + middle);
                bend[left * size + right] += readout_slopes[first * width + second];
                bend[right * size + left] += readout_slopes[first * width + second];
            }
        }
    }
    (slope, bend)
}

/// The weights with the same outputs whose penalty is still along all changes of `G`, below the given ones.
pub fn balance(problem: &Problem, mut weights: Vec<f64>) -> Vec<f64> {
    if problem.model == Model::SharedReadout {
        return weights;
    }
    let size = problem.width * problem.width;
    let mut penalty = problem.penalty(&weights);
    for _ in 0..200 {
        let (slope, bend) = slope_and_bend(problem, &weights);
        if norm(&slope) <= 1e-13 * penalty {
            break;
        }
        let mut shift = 0.0;
        let step = loop {
            let mut lower = bend.clone();
            (0..size).for_each(|place| lower[place * size + place] += shift);
            cholesky(&mut lower, size);
            if (0..size).all(|place| lower[place * size + place] > 0.0) {
                let mut step: Vec<f64> = slope.iter().map(|entry| -entry).collect();
                solve_lower(&lower, size, &mut step);
                solve_upper(&lower, size, &mut step);
                break step;
            }
            shift =
                (4.0 * shift).max(1e-6 * (0..size).map(|place| bend[place * size + place].abs()).fold(0.0, f64::max));
        };
        let reach = norm(&step);
        let lower = (0..40).map(|halvings| 0.5f64.powi(halvings) * (0.5 / reach).min(1.0)).find_map(|length| {
            let change: Vec<f64> = step.iter().map(|entry| length * entry).collect();
            let next = turned(problem, &weights, &change);
            let value = problem.penalty(&next);
            (value < penalty).then_some((next, value))
        });
        match lower {
            Some((next, value)) => (weights, penalty) = (next, value),
            None => break,
        }
    }
    weights
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::problem::Seen;
    use crate::random::Random;

    #[test]
    fn balancing_keeps_the_loss_and_lowers_the_penalty() {
        for model in [Model::Wave, Model::OwnReadout] {
            let mut random = Random(11);
            let problem = Problem::new(model, 5, 3, Seen::Pairs(0.8), 1e-3, 0.1, &mut random);
            let weights: Vec<f64> = (0..problem.size()).map(|_| 0.8 * random.normal()).collect();
            let balanced = balance(&problem, weights.clone());
            assert!((problem.loss(&weights) - problem.loss(&balanced)).abs() < 1e-9 * problem.loss(&weights));
            assert!(problem.penalty(&balanced) < problem.penalty(&weights));
            assert!(norm(&slope_and_bend(&problem, &balanced).0) < 1e-7 * problem.penalty(&balanced));
        }
    }
}
