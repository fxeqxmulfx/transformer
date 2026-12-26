//! The last steps to a second-order point, with the whole second derivative of the energy. For small problems only.
//!
//! The loss hardly changes when both factors are turned together, and L-BFGS is slow in such a valley. A step of Newton is
//! not. And a Cholesky factor of the second derivative shows that it bends down in no direction, up to rounding.

use crate::balance::balance;
use crate::descent::{LEVEL, relative_slope};
use crate::linear::{add_scaled, cholesky, dot, solve_lower, solve_upper};
use crate::problem::{Model, Problem};
use crate::random::Random;

/// The step of the differences between gradients. Their formula is exact along a line for a gradient of the fourth degree, as
/// that of the squared loss is but for the penalty. The cross-entropy asks for a shorter step.
fn difference_step(model: Model) -> f64 {
    if model == Model::Wave { 3e-3 } else { 1e-4 }
}
/// The relative slope at which Newton stops.
const STILL: f64 = 1e-7;

/// The second derivative of the energy, from differences of four gradients for each weight.
fn second_derivative(problem: &Problem, weights: &[f64]) -> Vec<f64> {
    let size = weights.len();
    let shift = difference_step(problem.model);
    let (mut moved, mut gradient) = (weights.to_vec(), vec![0.0; size]);
    let mut matrix = vec![0.0; size * size];
    for (place, row) in matrix.chunks_exact_mut(size).enumerate() {
        for (steps, factor) in [(1.0, 8.0), (-1.0, -8.0), (2.0, -1.0), (-2.0, 1.0)] {
            moved[place] = weights[place] + steps * shift;
            problem.energy(&moved, &mut gradient);
            add_scaled(factor / (12.0 * shift), &gradient, row);
        }
        moved[place] = weights[place];
    }
    for row in 0..size {
        for column in 0..row {
            let mean = 0.5 * (matrix[row * size + column] + matrix[column * size + row]);
            matrix[row * size + column] = mean;
            matrix[column * size + row] = mean;
        }
    }
    matrix
}

/// The Cholesky factor of `matrix + shift · metric`, when it is positive definite.
fn factor(problem: &Problem, matrix: &[f64], shift: f64) -> Option<Vec<f64>> {
    let size = problem.size();
    let mut lower = matrix.to_vec();
    for place in 0..size {
        lower[place * size + place] += shift * problem.copies(place);
    }
    cholesky(&mut lower, size);
    (0..size).all(|place| lower[place * size + place] > 0.0).then_some(lower)
}

pub struct End {
    pub energy: f64,
    pub slope: f64,
    /// The least bend over `count ε decay`, by inverse iteration.
    pub bend: f64,
    /// Whether a Cholesky factor shows that no bend is below `-LEVEL`.
    pub certified: bool,
    pub escapes: usize,
}

/// A point of the search with its energy and gradient.
struct State {
    weights: Vec<f64>,
    energy: f64,
    gradient: Vec<f64>,
    slope: f64,
}

impl State {
    fn new(problem: &Problem, weights: Vec<f64>) -> Self {
        let mut gradient = vec![0.0; weights.len()];
        let energy = problem.energy(&weights, &mut gradient);
        let slope = relative_slope(problem, &weights, &gradient);
        Self { weights, energy, gradient, slope }
    }

    fn moved(&self, problem: &Problem, length: f64, direction: &[f64]) -> Self {
        Self::new(problem, self.weights.iter().zip(direction).map(|(value, change)| value + length * change).collect())
    }
}

/// The step of Newton, halved until the energy falls, or, where rounding hides that, until the slope does.
fn newton_step(problem: &Problem, state: &State, lower: &[f64]) -> Option<State> {
    let size = state.weights.len();
    let mut step: Vec<f64> = state.gradient.iter().map(|entry| -entry).collect();
    solve_lower(lower, size, &mut step);
    solve_upper(lower, size, &mut step);
    let fall = dot(&step, &state.gradient);
    (0..30).map(|halvings| 0.5f64.powi(halvings)).find_map(|length| {
        let next = state.moved(problem, length, &step);
        let rounding = 1e-13 * state.energy.abs().max(1.0);
        let falls = next.energy <= state.energy + 1e-4 * length * fall;
        let hidden = (next.energy - state.energy).abs() <= rounding && next.slope < state.slope;
        (falls || hidden).then_some(next)
    })
}

/// At most `steps` steps of Newton, each with a shift that makes the second derivative positive definite. Where the energy
/// is still and bends down, the step is along the direction in which it bends down most.
pub fn finish(problem: &Problem, weights: Vec<f64>, random: &mut Random, steps: usize) -> (Vec<f64>, End) {
    let unit = problem.strength * problem.decay;
    let mut state = State::new(problem, balance(problem, weights));
    let (mut done, mut escapes) = (0, 0);
    loop {
        let matrix = second_derivative(problem, &state.weights);
        let mut shift = 0.0;
        let lower = loop {
            match factor(problem, &matrix, shift) {
                Some(lower) => break lower,
                None => shift = (4.0 * shift).max(0.5 * LEVEL * unit),
            }
        };
        let next = if done < steps && state.slope > STILL { newton_step(problem, &state, &lower) } else { None };
        if let Some(next) = next {
            state = State::new(problem, balance(problem, next.weights));
            done += 1;
            continue;
        }
        let (bend, direction) = least(problem, &matrix, &lower, random);
        let certified = shift <= LEVEL * unit;
        let lengths = (0..20).flat_map(|power| [3f64.powi(-power), -(3f64.powi(-power))]);
        let below = lengths.map(|length| state.moved(problem, length, &direction));
        let lowest = below.min_by(|first, second| first.energy.total_cmp(&second.energy));
        match lowest.filter(|lowest| !certified && done < steps && lowest.energy < state.energy) {
            Some(lowest) => state = lowest,
            None => {
                let end = End { energy: state.energy, slope: state.slope, bend: bend / unit, certified, escapes };
                return (state.weights, end);
            }
        }
        done += 1;
        escapes += 1;
    }
}

/// The least bend, by inverse iteration with a positive definite shift, and its direction with length one.
fn least(problem: &Problem, matrix: &[f64], lower: &[f64], random: &mut Random) -> (f64, Vec<f64>) {
    let size = problem.size();
    let mut vector: Vec<f64> = (0..size).map(|_| random.normal()).collect();
    for _ in 0..40 {
        for (place, entry) in vector.iter_mut().enumerate() {
            *entry *= problem.copies(place);
        }
        solve_lower(lower, size, &mut vector);
        solve_upper(lower, size, &mut vector);
        let length = problem.squared_length(&vector).sqrt();
        vector.iter_mut().for_each(|entry| *entry /= length);
    }
    let bend = matrix.chunks_exact(size).zip(&vector).map(|(row, entry)| entry * dot(row, &vector)).sum();
    (bend, vector)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::problem::Seen;

    #[test]
    fn one_unit_too_few_is_a_wrong_second_order_point() {
        let mut random = Random(7);
        let problem = Problem::new(Model::Wave, 7, 1, Seen::Pairs(1.0), 1.7e-5, 0.01, &mut random);
        let weights = (0..problem.size()).map(|_| random.normal()).collect();
        let (weights, end) = finish(&problem, weights, &mut random, 100);
        // All phases can be turned together at this width, so the slope is small and not at the level of rounding.
        assert!(end.certified && end.slope < 0.1);
        assert!(problem.answers(&weights).seen_wrong > 0);
    }

    #[test]
    fn two_units_have_the_whole_table() {
        let mut random = Random(8);
        let problem = Problem::new(Model::Wave, 7, 2, Seen::Pairs(1.0), 1.7e-5, 0.01, &mut random);
        let weights = (0..problem.size()).map(|_| random.normal()).collect();
        let (weights, end) = finish(&problem, weights, &mut random, 100);
        assert!(end.certified && end.slope < 1e-6);
        assert_eq!(problem.answers(&weights).seen_wrong, 0);
    }
}
