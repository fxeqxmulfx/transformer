//! The way to a second-order point: steps of L-BFGS down the energy, then a direction in which it bends down, and again.
//!
//! This is not AdamW. It looks for the points at which runs of AdamW with small rates end, not for the runs.

use crate::linear::{add_scaled, dot, norm};
use crate::newton;
use crate::problem::{Blocks, Problem};
use crate::random::Random;

/// The steps that L-BFGS remembers.
const MEMORY: usize = 30;
/// After so many steps the blocks of the second derivative are computed anew.
const REFRESH: usize = 100;
/// The gradient that counts as zero, over `count ε decay` times the length of the weights.
pub const STILL: f64 = 1e-4;
/// The bend that counts as none, over `count ε decay`; the theorems take the margin `1 / 100`.
pub const LEVEL: f64 = 1e-2;

/// How long the search goes on.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Steps of the first descent, without the blocks of the second derivative.
    pub plain: usize,
    /// Steps of each later descent, with them.
    pub steps: usize,
    /// Descents, with a step along a direction that bends down between two.
    pub rounds: usize,
    /// Rounds of Lanczos in a look for such a direction.
    pub directions: usize,
    /// Up to so many weights the search ends with steps of Newton.
    pub whole: usize,
    /// The most steps of Newton.
    pub newton: usize,
}

pub struct Point {
    pub weights: Vec<f64>,
    pub energy: f64,
    /// The length of the gradient over `count ε decay |weights|`.
    pub slope: f64,
    /// The least bend `d·H d / |d|²` that was found, over `count ε decay`.
    pub bend: f64,
    pub steps: usize,
    pub escapes: usize,
    /// Whether a Cholesky factor of the whole second derivative shows that no bend is below `-LEVEL`.
    pub certified: bool,
}

impl Point {
    /// Whether the search takes it for a second-order point.
    pub fn settled(&self) -> bool {
        self.slope <= STILL && self.bend >= -LEVEL
    }
}

struct Pair {
    step: Vec<f64>,
    change: Vec<f64>,
    inverse: f64,
}

pub fn relative_slope(problem: &Problem, weights: &[f64], gradient: &[f64]) -> f64 {
    norm(gradient) / (problem.strength * problem.decay * norm(weights)).max(f64::MIN_POSITIVE)
}

/// The direction of L-BFGS, whose first guess of the second derivative are the blocks.
fn direction(gradient: &[f64], pairs: &[Pair], blocks: Option<&Blocks>) -> Vec<f64> {
    let mut result = gradient.to_vec();
    let mut shares = vec![0.0; pairs.len()];
    for (share, pair) in shares.iter_mut().zip(pairs).rev() {
        *share = pair.inverse * dot(&pair.step, &result);
        add_scaled(-*share, &pair.change, &mut result);
    }
    if let Some(blocks) = blocks {
        blocks.solve_lower(&mut result);
        blocks.solve_upper(&mut result);
    } else {
        let scale = match pairs.last() {
            Some(pair) => 1.0 / (pair.inverse * dot(&pair.change, &pair.change)),
            None => 0.1 / norm(gradient).max(1.0),
        };
        result.iter_mut().for_each(|entry| *entry *= scale);
    }
    for (share, pair) in shares.iter().zip(pairs) {
        let back = pair.inverse * dot(&pair.change, &result);
        add_scaled(share - back, &pair.step, &mut result);
    }
    result.iter_mut().for_each(|entry| *entry = -*entry);
    result
}

/// Up to `steps` steps down the energy. With `scaled` the first guess of the second derivative are its blocks; such steps are long
/// and leave narrow basins, and those without stay in them more often. Returns the energy, the relative slope and the steps taken.
pub fn descend(problem: &Problem, weights: &mut [f64], steps: usize, scaled: bool) -> (f64, f64, usize) {
    let size = weights.len();
    let (mut gradient, mut next_gradient, mut next) = (vec![0.0; size], vec![0.0; size], vec![0.0; size]);
    let mut energy = problem.energy(weights, &mut gradient);
    let (mut pairs, mut blocks): (Vec<Pair>, Option<Blocks>) = (Vec::new(), None);
    let mut done = 0;
    while done < steps && relative_slope(problem, weights, &gradient) > STILL / 10.0 {
        if done % REFRESH == 0 {
            blocks = if scaled { problem.blocks(weights) } else { None };
        }
        done += 1;
        let step = direction(&gradient, &pairs, blocks.as_ref());
        let slope = dot(&step, &gradient);
        let mut length: f64 = 1.0;
        for (value, change) in weights.iter().zip(&step).filter(|(_, change)| **change != 0.0) {
            length = length.min(0.9 * (1.0 / problem.decay - value * change.signum()) / change.abs());
        }
        let mut lower = false;
        for _ in 0..50 {
            for (entry, (value, change)) in next.iter_mut().zip(weights.iter().zip(&step)) {
                *entry = value + length * change;
            }
            let next_energy = problem.energy(&next, &mut next_gradient);
            if next_energy <= energy + 1e-4 * length * slope {
                energy = next_energy;
                lower = true;
                break;
            }
            length *= 0.5;
        }
        if !lower {
            if pairs.is_empty() {
                break;
            }
            pairs.clear();
            blocks = if scaled { problem.blocks(weights) } else { None };
            continue;
        }
        let step: Vec<f64> = next.iter().zip(weights.iter()).map(|(new, old)| new - old).collect();
        let change: Vec<f64> = next_gradient.iter().zip(&gradient).map(|(new, old)| new - old).collect();
        let product = dot(&step, &change);
        if product > 1e-12 * norm(&step) * norm(&change) {
            if pairs.len() == MEMORY {
                pairs.remove(0);
            }
            pairs.push(Pair { step, change, inverse: 1.0 / product });
        }
        weights.copy_from_slice(&next);
        std::mem::swap(&mut gradient, &mut next_gradient);
    }
    (energy, relative_slope(problem, weights, &gradient), done)
}

/// The least eigenvalue of a symmetric matrix with three diagonals, and its vector.
fn least_of_tridiagonal(diagonal: &[f64], beside: &[f64]) -> (f64, Vec<f64>) {
    let size = diagonal.len();
    let below = |value: f64| {
        let (mut count, mut pivot) = (0, 1.0f64);
        for index in 0..size {
            let square = if index == 0 { 0.0 } else { beside[index - 1].powi(2) };
            pivot = diagonal[index] - value - square / if pivot == 0.0 { 1e-300 } else { pivot };
            count += (pivot < 0.0) as usize;
        }
        count
    };
    let reach = diagonal.iter().chain(beside).fold(0.0f64, |most, entry| most.max(entry.abs())) * 3.0 + 1.0;
    let (mut low, mut high) = (-reach, reach);
    for _ in 0..200 {
        let middle = 0.5 * (low + high);
        if below(middle) > 0 { high = middle } else { low = middle }
    }
    let shift = high - 1e-10 * reach;
    let mut vector = vec![1.0; size];
    for _ in 0..5 {
        let (mut upper, mut right) = (vec![0.0; size], vec![0.0; size]);
        for index in 0..size {
            let left = if index == 0 { 0.0 } else { beside[index - 1] };
            let (above, before) = if index == 0 { (0.0, 0.0) } else { (upper[index - 1], right[index - 1]) };
            let pivot = diagonal[index] - shift - left * above;
            upper[index] = beside.get(index).filter(|_| index + 1 < size).map_or(0.0, |entry| entry / pivot);
            right[index] = (vector[index] - left * before) / pivot;
        }
        for index in (0..size).rev() {
            let after = if index + 1 < size { vector[index + 1] } else { 0.0 };
            vector[index] = right[index] - upper[index] * after;
        }
        let length = norm(&vector);
        vector.iter_mut().for_each(|entry| *entry /= length);
    }
    (high, vector)
}

/// A direction in which the energy bends down most, by Lanczos on the second derivative between the factors of its blocks,
/// and its bend. The blocks change the scale and not the signs.
fn least_bend(problem: &Problem, weights: &[f64], random: &mut Random, rounds: usize) -> (f64, Vec<f64>) {
    let size = weights.len();
    let blocks = problem.blocks(weights);
    let bent = |direction: &[f64]| {
        let shift = 1e-4 / norm(direction).max(1e-300);
        let (mut ahead, mut behind) = (vec![0.0; size], vec![0.0; size]);
        let moved = |sign: f64| -> Vec<f64> {
            weights.iter().zip(direction).map(|(value, change)| value + sign * shift * change).collect()
        };
        problem.energy(&moved(1.0), &mut ahead);
        problem.energy(&moved(-1.0), &mut behind);
        ahead.iter().zip(&behind).map(|(first, second)| (first - second) / (2.0 * shift)).collect::<Vec<f64>>()
    };
    let (mut basis, mut diagonal, mut beside): (Vec<Vec<f64>>, Vec<f64>, Vec<f64>) = (vec![], vec![], vec![]);
    let mut vector: Vec<f64> = (0..size).map(|_| random.normal()).collect();
    let length = norm(&vector);
    vector.iter_mut().for_each(|entry| *entry /= length);
    for _ in 0..rounds.min(size) {
        let mut inner = vector.clone();
        if let Some(blocks) = &blocks {
            blocks.solve_upper(&mut inner);
        }
        let mut image = bent(&inner);
        if let Some(blocks) = &blocks {
            blocks.solve_lower(&mut image);
        }
        diagonal.push(dot(&vector, &image));
        basis.push(vector);
        for _ in 0..2 {
            for known in &basis {
                add_scaled(-dot(known, &image), known, &mut image);
            }
        }
        let rest = norm(&image);
        if rest < 1e-12 {
            vector = image;
            break;
        }
        beside.push(rest);
        vector = image.into_iter().map(|entry| entry / rest).collect();
    }
    drop(vector);
    let (_, shares) = least_of_tridiagonal(&diagonal, &beside);
    let mut result = vec![0.0; size];
    for (share, known) in shares.iter().zip(&basis) {
        add_scaled(*share, known, &mut result);
    }
    if let Some(blocks) = &blocks {
        blocks.solve_upper(&mut result);
    }
    let bend = dot(&result, &bent(&result)) / problem.squared_length(&result);
    (bend / (problem.strength * problem.decay), result)
}

/// Descends, looks for a direction that bends down, steps along it, and again, at most `rounds` times.
pub fn second_order_point(problem: &Problem, mut weights: Vec<f64>, random: &mut Random, limits: Limits) -> Point {
    let (_, _, mut taken) = descend(problem, &mut weights, limits.plain, false);
    let mut escapes = 0;
    loop {
        let (energy, slope, done) = descend(problem, &mut weights, limits.steps, true);
        taken += done;
        if weights.len() <= limits.whole {
            let (weights, end) = newton::finish(problem, weights, random, limits.newton);
            let newton::End { energy, slope, bend, certified, escapes } = end;
            return Point { weights, energy, slope, bend, steps: taken, escapes, certified };
        }
        let (bend, direction) = least_bend(problem, &weights, random, limits.directions);
        if bend >= -LEVEL || escapes + 1 == limits.rounds {
            return Point { weights, energy, slope, bend, steps: taken, escapes, certified: false };
        }
        escapes += 1;
        let mut unused = vec![0.0; weights.len()];
        let mut best = (energy, weights.clone());
        for power in 0..16 {
            for sign in [-1.0, 1.0] {
                let length = sign * 10f64.powf(-4.0 + 0.4 * power as f64) / norm(&direction);
                let moved: Vec<f64> =
                    weights.iter().zip(&direction).map(|(value, change)| value + length * change).collect();
                let lower = problem.energy(&moved, &mut unused);
                if lower < best.0 {
                    best = (lower, moved);
                }
            }
        }
        weights = best.1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::problem::{Model, Seen};

    #[test]
    fn the_least_eigenvalue_of_three_diagonals() {
        let (least, vector) = least_of_tridiagonal(&[2.0, 2.0, 2.0], &[-1.0, -1.0]);
        assert!((least - (2.0 - 2f64.sqrt())).abs() < 1e-9);
        assert!((vector[1] / vector[0] - 2f64.sqrt()).abs() < 1e-6);
    }

    #[test]
    fn the_gradient_is_that_of_the_energy() {
        for model in [Model::Wave, Model::OwnReadout, Model::SharedReadout] {
            let mut random = Random(3);
            let problem = Problem::new(model, 5, 3, Seen::Pairs(0.6), 1e-3, 0.1, &mut random);
            let weights: Vec<f64> = (0..problem.size()).map(|_| 0.7 * random.normal()).collect();
            let direction: Vec<f64> = (0..problem.size()).map(|_| random.normal()).collect();
            let (mut gradient, mut unused) = (vec![0.0; weights.len()], vec![0.0; weights.len()]);
            problem.energy(&weights, &mut gradient);
            let mut at = |time: f64| {
                let moved: Vec<f64> =
                    weights.iter().zip(&direction).map(|(value, change)| value + time * change).collect();
                problem.energy(&moved, &mut unused)
            };
            let slope = (at(1e-5) - at(-1e-5)) / 2e-5;
            assert!((slope - dot(&gradient, &direction)).abs() < 1e-5 * slope.abs().max(1.0));
        }
    }
}
