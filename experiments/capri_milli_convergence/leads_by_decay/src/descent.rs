//! Descent by L-BFGS, with a line search that asks for enough fall and for a slope that has turned.

use std::collections::VecDeque;

/// How many of the last steps the search direction is made of.
const KEPT: usize = 20;

fn product(first: &[f64], second: &[f64]) -> f64 {
    first.iter().zip(second).map(|(left, right)| left * right).sum()
}

struct Step {
    moved: Vec<f64>,
    turned: Vec<f64>,
    inverse: f64,
}

/// The slope, turned by what the last steps told of the curvature, against which the next step goes.
fn direction(steps: &VecDeque<Step>, slope: &[f64]) -> Vec<f64> {
    let mut direction: Vec<f64> = slope.iter().map(|own| -own).collect();
    let mut factors = Vec::with_capacity(steps.len());
    for step in steps.iter().rev() {
        let factor = step.inverse * product(&step.moved, &direction);
        direction.iter_mut().zip(&step.turned).for_each(|(slot, own)| *slot -= factor * own);
        factors.push(factor);
    }
    if let Some(step) = steps.back() {
        let scale = 1.0 / (step.inverse * product(&step.turned, &step.turned));
        direction.iter_mut().for_each(|slot| *slot *= scale);
    }
    for (step, factor) in steps.iter().zip(factors.iter().rev()) {
        let correction = factor - step.inverse * product(&step.turned, &direction);
        direction.iter_mut().zip(&step.moved).for_each(|(slot, own)| *slot += correction * own);
    }
    direction
}

/// Moves `point` to where the slope of `function` has at most the length `tolerance`, or by at most `rounds` steps.
/// `function` writes the slope and returns the value.
pub fn descend(
    point: &mut Vec<f64>,
    rounds: usize,
    tolerance: f64,
    mut function: impl FnMut(&[f64], &mut [f64]) -> f64,
) {
    let mut slope = vec![0.0; point.len()];
    let mut value = function(point, &mut slope);
    let mut steps: VecDeque<Step> = VecDeque::new();
    let mut next = vec![0.0; point.len()];
    let mut next_slope = vec![0.0; point.len()];
    for _ in 0..rounds {
        let square = product(&slope, &slope);
        if square.sqrt() <= tolerance {
            return;
        }
        let mut towards = direction(&steps, &slope);
        let mut along = product(&towards, &slope);
        if along >= 0.0 {
            steps.clear();
            towards = slope.iter().map(|own| -own).collect();
            along = -square;
        }
        let mut length = if steps.is_empty() { (0.1 / square.sqrt()).min(1.0) } else { 1.0 };
        let (mut low, mut high) = (0.0, f64::INFINITY);
        let mut next_value = f64::INFINITY;
        for _ in 0..30 {
            next.iter_mut()
                .zip(point.iter())
                .zip(&towards)
                .for_each(|((slot, start), own)| *slot = start + length * own);
            next_value = function(&next, &mut next_slope);
            if next_value > value + 1e-4 * length * along {
                high = length;
            } else if product(&next_slope, &towards) < 0.9 * along {
                low = length;
            } else {
                break;
            }
            length = if high.is_finite() { 0.5 * (low + high) } else { 2.0 * length };
        }
        if next_value >= value {
            if steps.is_empty() {
                return;
            }
            steps.clear();
            continue;
        }
        let moved: Vec<f64> = next.iter().zip(point.iter()).map(|(new, old)| new - old).collect();
        let turned: Vec<f64> = next_slope.iter().zip(&slope).map(|(new, old)| new - old).collect();
        value = next_value;
        std::mem::swap(point, &mut next);
        std::mem::swap(&mut slope, &mut next_slope);
        let curvature = product(&moved, &turned);
        if curvature > 1e-14 * product(&turned, &turned) {
            steps.push_back(Step { moved, turned, inverse: 1.0 / curvature });
            if steps.len() > KEPT {
                steps.pop_front();
            }
        }
    }
}
