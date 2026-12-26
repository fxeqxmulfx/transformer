//! Is the network with the waves of the squares, with or without the constant wave, a local minimum of the loss?
//!
//!     joint-layers half squares|constant PRIME DECAY TURNS SEEDS
//!
//! The network has a unit of the first layer for each Dirichlet character and one of the second for each square, and with
//! `constant` one more in each layer, all of whose functions are constant. It goes down to the critical point of the weight
//! decay. There the program looks for the smallest second derivative, by `TURNS` steps of a power iteration on differences of
//! the gradient, and then moves the critical point by random steps of four lengths and goes down again.

use crate::Draws;
use crate::matrix::Matrix;
use crate::network::{Residues, Weights, count_right, loss, square};
use std::f64::consts::PI;

const STEPS: usize = 20_000;

/// Fills a row with the numbers of the angles, so that the sum of the squares is `size²`.
fn fill(matrix: &mut Matrix, row: usize, size: f64, columns: std::ops::Range<usize>, angle: impl Fn(usize) -> f64) {
    let scale = size / (columns.len() as f64).sqrt();
    for column in columns {
        let index = row * matrix.columns + column;
        (matrix.imaginary[index], matrix.real[index]) = (scale * angle(column).sin(), scale * angle(column).cos());
    }
}

/// The cheapest network with these waves, as in `sharedNetwork` of `EndsNetwork.lean`: all functions of a unit have one
/// size, and the first layer writes into one channel for each wave.
pub fn network(residues: &Residues, constant: bool) -> Weights {
    let prime = residues.prime;
    let (lines, squares, more) = (prime - 1, (prime - 1) / 2, usize::from(constant));
    let columns = [prime, lines, prime, prime, prime, prime];
    let mut weights: Weights =
        std::array::from_fn(|part| Matrix::zero(if part < 3 { lines } else { squares } + more, columns[part]));
    let [numerators, denominators, writes, reads, summands, outs] = &mut weights;
    let product = ((prime * lines) as f64).sqrt();
    // The two sizes have the product `(prime * squares)^(1/6)`, and the squares of both layers have one sum.
    let first = ((prime * squares) as f64).powf(1.0 / 12.0) / 2f64.powf(0.25);
    let second = first * 2f64.sqrt();
    let wave = |value: usize| 2.0 * PI * (value % prime) as f64 / prime as f64;
    let character = |line: usize, place: usize| 2.0 * PI * (line * place % lines) as f64 / lines as f64;
    for line in 0..lines {
        // The best numerators have the angles of the character and of its Gauss sum, and only the trivial one has a value at 0.
        let terms = |part: fn(f64) -> f64| -> f64 {
            (0..lines).map(|place| part(wave(residues.power[place]) - character(line, place))).sum()
        };
        let gauss = terms(f64::sin).atan2(terms(f64::cos));
        let zero = if line == 0 { first * (lines as f64 / prime as f64).sqrt() } else { 0.0 };
        let rest = (first * first - zero * zero).sqrt();
        fill(numerators, line, rest, 1..prime, |place| gauss + character(line, place - 1));
        numerators.real[line * prime] = zero;
        fill(denominators, line, first, 0..lines, |place| -character(line, place));
        fill(writes, line, first, 0..squares, |unit| character(line, 2 * unit));
    }
    for unit in 0..squares {
        let ratio = residues.power[2 * unit];
        reads.real[unit * prime + unit] = second;
        fill(summands, unit, second, 0..prime, |value| wave(ratio * value));
        fill(outs, unit, second, 0..prime, |value| -wave(ratio * value));
    }
    if constant {
        let size = product.powf(1.0 / 6.0);
        fill(numerators, lines, size, 0..prime, |_| 0.0);
        fill(denominators, lines, size, 0..lines, |_| 0.0);
        fill(summands, squares, size, 0..prime, |_| 0.0);
        fill(outs, squares, size, 0..prime, |_| 0.0);
        writes.real[lines * prime + lines] = size;
        reads.real[squares * prime + lines] = size;
    }
    weights
}

fn numbers(weights: &mut Weights) -> impl Iterator<Item = &mut f64> {
    weights.iter_mut().flat_map(|part| part.real.iter_mut().chain(&mut part.imaginary))
}

fn moved(weights: &Weights, step: f64, direction: &Weights) -> Weights {
    let mut result = weights.clone();
    result.iter_mut().zip(direction).for_each(|(weight, change)| weight.add(step, change));
    result
}

fn with_length_one(mut weights: Weights) -> Weights {
    let length = square(&weights).sqrt();
    numbers(&mut weights).for_each(|value| *value /= length);
    weights
}

/// A direction drawn evenly from all.
fn direction(weights: &Weights, seed: u64) -> Weights {
    let mut draws = Draws(seed.wrapping_mul(0xD1342543DE82EF95));
    let mut result = weights.clone();
    numbers(&mut result).for_each(|value| *value = draws.normal().0);
    with_length_one(result)
}

fn inner(first: &Weights, second: &Weights) -> f64 {
    let mut first = first.clone();
    let mut second = second.clone();
    numbers(&mut first).zip(numbers(&mut second)).map(|(one, other)| *one * *other).sum()
}

/// Gradient descent as in `run`, until the gradient is next to nothing. The weights and their loss.
pub fn descend(residues: &Residues, mut weights: Weights, decay: f64) -> (Weights, f64) {
    let floor = (residues.prime * residues.prime * (residues.prime - 1)) as f64 * 1e-19;
    let (mut value, _, mut gradient) = loss(residues, &weights, decay);
    let mut rate = 1e-4;
    for _ in 0..STEPS {
        let slope = square(&gradient);
        if slope < floor || rate < 1e-14 {
            break;
        }
        let next = moved(&weights, -rate, &gradient);
        let after = loss(residues, &next, decay);
        if after.0 <= value - 0.5 * rate * slope + 1e-14 * value {
            weights = next;
            (value, _, gradient) = after;
            rate *= 1.1;
        } else {
            rate *= 0.5;
        }
    }
    (weights, value)
}

/// The least and the largest square of a function in some units of a layer.
fn squares(functions: &[Matrix], units: std::ops::Range<usize>) -> String {
    let squares = functions.iter().flat_map(|part| units.clone().map(|unit| part.row_square(unit)));
    let (least, most) = squares.fold((f64::MAX, 0.0f64), |(least, most), square| (least.min(square), most.max(square)));
    format!("{least:.4} to {most:.4}")
}

pub fn run(constant: bool, prime: usize, decay: f64, turns: usize, seeds: u64) {
    let residues = Residues::new(prime);
    let right = |weights: &Weights| if prime < 40 { count_right(&residues, weights).to_string() } else { "?".into() };
    let start = network(&residues, constant);
    println!(
        "without weight decay: loss {:.6}, squares of all weights {:.4}",
        loss(&residues, &start, 0.0).0,
        square(&start)
    );
    let (point, least) = descend(&residues, start, decay);
    let slope = square(&loss(&residues, &point, decay).2).sqrt();
    println!("critical point: loss {least:.6}, slope {slope:.1e}, right {}", right(&point));
    let (lines, waves) = (prime - 1, (prime - 1) / 2);
    println!(
        "squares of the functions: first layer {}, second {}",
        squares(&point[..3], 0..lines),
        squares(&point[3..], 0..waves)
    );
    if constant {
        println!(
            "of the constant units: {} and {}",
            squares(&point[..3], lines..lines + 1),
            squares(&point[3..], waves..waves + 1)
        );
    }
    let bent = |along: &Weights| {
        let slope = |step: f64| loss(&residues, &moved(&point, step, along), decay).2;
        let mut change = moved(&slope(1e-4), -1.0, &slope(-1e-4));
        numbers(&mut change).for_each(|value| *value /= 2e-4);
        change
    };
    let mut along = direction(&point, 1);
    for _ in 0..60 {
        along = with_length_one(bent(&along));
    }
    let largest = inner(&along, &bent(&along));
    let mut along = direction(&point, 2);
    for _ in 0..turns {
        let mut next = bent(&along);
        numbers(&mut next).for_each(|value| *value /= -1.05 * largest);
        along = with_length_one(moved(&next, 1.0, &along));
    }
    println!("second derivatives: largest {largest:.3}, smallest found {:.6}", inner(&along, &bent(&along)));
    for length in [0.1, 0.3, 1.0, 3.0] {
        for seed in 0..seeds {
            let away = moved(&point, length, &direction(&point, 100 + seed));
            let high = loss(&residues, &away, decay).0;
            let (end, value) = descend(&residues, away, decay);
            println!("moved by {length}: loss {high:.6} goes to {value:.6}, right {}", right(&end));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each wave takes half of `prime (prime - 1)` off the loss, and the network has the best sizes.
    #[test]
    fn the_network_has_the_waves_that_it_should_and_no_slope() {
        for (constant, waves) in [(false, 3), (true, 4)] {
            let residues = Residues::new(7);
            let weights = network(&residues, constant);
            let (value, _, gradient) = loss(&residues, &weights, 0.0);
            assert!((value - (21 * (7 - waves)) as f64).abs() < 1e-9);
            assert!(square(&gradient) < 1e-18);
            assert_eq!(count_right(&residues, &weights), 7 * 6 * 7);
        }
    }

    /// The constant unit of the first layer and the one with the trivial character have the same function of `b`. Turned
    /// into each other, so that no score changes to first order, they cost weight decay: with `x² = 2^(-2/3)`, the ratio of
    /// the squares of their functions, the second derivative is `1 - (x + x³) / (1 + x⁴)` times the decay for a small decay.
    #[test]
    fn the_exchange_of_two_units_costs_a_part_of_the_weight_decay() {
        let (residues, decay) = (Residues::new(7), 0.001);
        let (point, _) = descend(&residues, network(&residues, true), decay);
        let (trivial, constant) = (0, 6);
        let size = |part: usize, unit: usize| point[part].row_square(unit).sqrt();
        let ratio = size(0, trivial) / size(0, constant);
        let expected = 0.5f64.powf(1.0 / 3.0);
        assert!((ratio - expected).abs() < 1e-3);
        let mut exchange: Weights = std::array::from_fn(|part| Matrix::zero(point[part].rows, point[part].columns));
        for part in [0, 2] {
            // `amount` goes to the constant unit along the function of the trivial one, and back.
            for (to, from, amount) in [(trivial, constant, 1.0), (constant, trivial, -ratio * ratio)] {
                for column in 0..point[part].columns {
                    let (real, imaginary) = point[part].at(from, column);
                    let index = to * point[part].columns + column;
                    exchange[part].real[index] = amount * real / size(part, from);
                    exchange[part].imaginary[index] = amount * imaginary / size(part, from);
                }
            }
        }
        let exchange = with_length_one(exchange);
        let slope = |step: f64| loss(&residues, &moved(&point, step, &exchange), decay).2;
        let mut change = moved(&slope(1e-4), -1.0, &slope(-1e-4));
        numbers(&mut change).for_each(|value| *value /= 2e-4);
        let found = inner(&exchange, &change) / decay;
        let told = 1.0 - (expected + expected.powi(3)) / (1.0 + expected.powi(4));
        assert!((found - told).abs() < 0.01, "{found} {told}");
    }
}
