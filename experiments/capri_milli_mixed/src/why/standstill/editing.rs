//! A model of the standstill changed by hand: its lift made so many times as large by the least change of the weights, and
//! by a change of the same size in every matrix that is told of another answer, which is the sham.

use super::Result;
use super::reading::{Lift, ORDER, distances};
use crate::data::{Random, inverses};
use crate::model::{P, Shape};
use crate::recipe::{NONE, Recipe};
use kernite_cuda::Cuda;
use std::f64::consts::TAU;
use std::ops::Range;

/// Windows of a backward pass, as many as an update of training has.
const WINDOWS: usize = 2048;

/// What a change of the weights is told to move: a weighted sum of `D(x, d)`, the mean score of the candidate `c + d`
/// at the quotient `x`, by `P × P` weights.
pub struct Aim(Vec<f64>);

impl Aim {
    /// The lift of `answer(x)`, a nonzero residue for each nonzero `x`.
    fn of(answer: impl Fn(usize) -> usize) -> Self {
        let mut weights = vec![0.0; P * P];
        for x in 1..P {
            for d in 1..P {
                weights[x * P + d] = f64::from(u8::from(d == answer(x))) / ORDER as f64 - 1.0 / (ORDER * ORDER) as f64;
            }
        }
        Self(weights)
    }

    /// The lift of the answer.
    pub fn lift() -> Self {
        Self::of(|x| x)
    }

    /// The part of the lift that one pair of characters of `x` makes, of index 1 to 48.
    pub fn character(index: usize) -> Self {
        let log = crate::analysis::logs();
        let both = if 2 * index == ORDER { 1.0 } else { 2.0 };
        let mut weights = vec![0.0; P * P];
        for x in 1..P {
            for d in 1..P {
                let angle = TAU * (index * (log[d] + ORDER - log[x]) % ORDER) as f64 / ORDER as f64;
                weights[x * P + d] = both * angle.cos() / (ORDER * ORDER) as f64;
            }
        }
        Self(weights)
    }

    /// The lift of another answer: `σ(x)`, a permutation of the nonzero residues drawn by `seed`.
    pub fn sham(seed: u64) -> Self {
        let mut order: Vec<usize> = (1..P).collect();
        Random(seed ^ 0x7368616d).shuffle(&mut order);
        Self::of(|x| order[x - 1])
    }

    /// Its value of the scores of `distances`.
    pub fn value(&self, distance: &[f64]) -> f64 {
        self.0.iter().zip(distance).map(|(weight, value)| weight * value).sum()
    }

    /// Its gradient by the weights of the model, in `Shape`'s order.
    pub fn gradient(&self, cuda: &Cuda, shape: Shape, weights: &[f32]) -> Result<Vec<f64>> {
        let mut recipe = Recipe::new(cuda, shape, weights, WINDOWS, 64, 1)?;
        let inverse = inverses();
        let triples = P * ORDER * P;
        // The backward pass runs at the scale of a training batch's cotangents.
        let scale = self.0.iter().fold(0.0, |most: f64, weight| most.max(weight.abs())) * WINDOWS as f64;
        let mut sum = vec![0.0; shape.parameters()];
        for start in (0..triples).step_by(WINDOWS) {
            let mut tokens = vec![0u32; 3 * WINDOWS];
            let mut cotangents = vec![0f32; WINDOWS * P];
            for (window, at) in (start..triples.min(start + WINDOWS)).enumerate() {
                let (a, b, c) = (at / P / ORDER, at / P % ORDER + 1, at % P);
                [a, b, c].iter().enumerate().for_each(|(t, &token)| tokens[t * WINDOWS + window] = token as u32);
                let row = &self.0[a * inverse[b] as usize % P * P..][..P];
                (0..P).for_each(|d| cotangents[window * P + (c + d) % P] = (row[d] / scale) as f32);
            }
            recipe.load(&tokens, &vec![NONE; 3 * WINDOWS], &[1.0, 0.0, 1.0])?;
            let gradient = recipe.transposed_jacobian(&cotangents)?;
            sum.iter_mut().zip(&gradient).for_each(|(sum, &one)| *sum += f64::from(one));
        }
        let per_pair = scale / (ORDER * P) as f64;
        sum.iter_mut().for_each(|sum| *sum *= per_pair);
        Ok(sum)
    }
}

/// The table and the matrices, each apart.
pub fn matrices(shape: Shape) -> Vec<Range<usize>> {
    let mut ranges = vec![0..shape.q(0)];
    for l in 0..shape.layers {
        let starts = [shape.q(l), shape.k(l), shape.v(l), shape.out(l), shape.up(l), shape.down(l), shape.q(l + 1)];
        ranges.extend(starts.windows(2).map(|ends| ends[0]..ends[1]));
    }
    ranges
}

fn squares(values: impl Iterator<Item = f64>) -> f64 {
    values.map(|value| value * value).sum()
}

/// The direction in which the value of `gradient` changes the most for the least sum over the matrices of the change's square
/// against the matrix's, of that sum 1.
pub fn steepest(shape: Shape, weights: &[f32], gradient: &[f64]) -> Vec<f64> {
    let mut direction = vec![0.0; weights.len()];
    let mut size = 0.0;
    for range in matrices(shape) {
        let own = squares(weights[range.clone()].iter().map(|&weight| f64::from(weight)));
        range.clone().for_each(|at| direction[at] = gradient[at] * own);
        size += squares(direction[range].iter().copied()) / own;
    }
    direction.iter_mut().for_each(|value| *value /= size.sqrt());
    direction
}

/// `gradient` scaled in each matrix to the size that `like` has there.
pub fn sized(shape: Shape, gradient: &[f64], like: &[f64]) -> Vec<f64> {
    let mut direction = vec![0.0; gradient.len()];
    for range in matrices(shape) {
        let [own, other] = [gradient, like].map(|values| squares(values[range.clone()].iter().copied()).sqrt());
        range.for_each(|at| direction[at] = gradient[at] * other / own);
    }
    direction
}

/// `weights` moved by `length` times `direction`.
pub fn moved(weights: &[f32], direction: &[f64], length: f64) -> Vec<f32> {
    weights.iter().zip(direction).map(|(&weight, &one)| (f64::from(weight) + length * one) as f32).collect()
}

/// `D(x, d)` of the model of `weights`.
pub fn distances_of(cuda: &Cuda, shape: Shape, weights: &[f32]) -> Result<Vec<f64>> {
    distances(&mut Recipe::new(cuda, shape, weights, 512, 4096, 1)?)
}

/// A model of an edit: how far it went, its weights and its lift.
pub struct Edited {
    pub length: f64,
    pub weights: Vec<f32>,
    pub lift: Lift,
}

/// The model moved along `direction`, of slope `slope` in the value of `aim`, until that value is `target`, by the secant rule.
pub fn reach(
    cuda: &Cuda,
    shape: Shape,
    weights: &[f32],
    aim: &Aim,
    direction: &[f64],
    slope: f64,
    target: f64,
) -> Result<Edited> {
    let start = aim.value(&distances_of(cuda, shape, weights)?);
    let (mut before, mut length) = ((0.0, start), (target - start) / slope);
    let mut best: Option<(f64, Edited)> = None;
    for _ in 0..8 {
        let after = moved(weights, direction, length);
        let distance = distances_of(cuda, shape, &after)?;
        let value = aim.value(&distance);
        let missed = (value - target).abs();
        if best.as_ref().is_none_or(|(least, _)| missed < *least) {
            best = Some((missed, Edited { length, weights: after, lift: Lift::of(&distance) }));
        }
        if missed < 0.02 * start.abs().max(target.abs()) || value == before.1 {
            break;
        }
        let next = length + (target - value) * (length - before.0) / (value - before.1);
        before = (length, value);
        // A step at most twice as far as before, on the same side.
        length = next.abs().min(2.0 * length.abs()).copysign(length);
    }
    Ok(best.ok_or("no edit")?.1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data;

    /// The gradient of the lift is its slope along a line, and the sham moves each matrix as far.
    #[test]
    #[ignore = "needs the GPU"]
    fn the_gradient_is_the_slope_of_the_lift() -> Result<()> {
        let cuda = Cuda::new()?;
        let shape = Shape::new(128, 4, 128, 2);
        let weights = data::initial(3, shape);
        for aim in [Aim::lift(), Aim::character(48), Aim::sham(1)] {
            let gradient = aim.gradient(&cuda, shape, &weights)?;
            let direction = steepest(shape, &weights, &gradient);
            let slope: f64 = direction.iter().zip(&gradient).map(|(one, other)| one * other).sum();
            let value = |length: f64| -> Result<f64> {
                Ok(aim.value(&distances_of(&cuda, shape, &moved(&weights, &direction, length))?))
            };
            let measured = (value(0.05)? - value(-0.05)?) / 0.1;
            assert!((measured / slope - 1.0).abs() < 0.05, "{measured} for {slope}");
            let other = sized(shape, &Aim::sham(2).gradient(&cuda, shape, &weights)?, &direction);
            for range in matrices(shape) {
                let [one, other] = [&direction, &other].map(|values| squares(values[range.clone()].iter().copied()));
                assert!((one / other - 1.0).abs() < 1e-6);
            }
        }
        Ok(())
    }

    /// The lift is the sum of its characters' parts, as `Lift` reads it.
    #[test]
    fn the_aims_are_the_parts_of_the_lift() {
        let distance: Vec<f64> = Random(9).normals(P * P, 1.0).iter().map(|&value| f64::from(value)).collect();
        let lift = Lift::of(&distance);
        assert!((Aim::lift().value(&distance) - lift.total).abs() < 1e-9);
        for index in [1, 7, 32, 48] {
            assert!((Aim::character(index).value(&distance) - lift.characters[index - 1]).abs() < 1e-9);
        }
    }
}
