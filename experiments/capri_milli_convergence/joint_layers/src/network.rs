//! The network of `jointLoss` in `src/Transformer/TwoBases/SelfFound/TrainingJoint.lean`: two layers of complex units that
//! multiply their inputs, for `a / b + c` modulo a prime. The loss is half the squared error against the labels of all
//! questions plus half the decay times the squares of all weights. Loss and gradient are computed from sums over units, not
//! over questions; the test compares them with the sum over all questions.

use crate::matrix::{Matrix, pairing};

/// Numerators, denominators and quotients that are not zero stand in the order of the powers of a generator, after the zero.
pub struct Residues {
    pub prime: usize,
    /// `power[i]` is the generator to the power `i`.
    pub power: Vec<usize>,
}

impl Residues {
    pub fn new(prime: usize) -> Residues {
        let powers = |generator: usize| {
            let mut power = vec![1];
            while power.last().unwrap() * generator % prime != 1 {
                power.push(power.last().unwrap() * generator % prime);
            }
            power
        };
        let power = (2..prime).map(powers).find(|power| power.len() == prime - 1).expect("an odd prime");
        Residues { prime, power }
    }

    /// The residue that stands at `place` of a function of `a` or of the quotient.
    pub fn residue(&self, place: usize) -> usize {
        if place == 0 { 0 } else { self.power[place - 1] }
    }

    /// The place of the quotient of the numerator at `numerator` and the denominator at `denominator`.
    pub fn quotient(&self, numerator: usize, denominator: usize) -> usize {
        if numerator == 0 { 0 } else { 1 + (numerator - 1 + self.prime - 1 - denominator) % (self.prime - 1) }
    }
}

/// `numerators`, `denominators`, `writes`, `reads`, `summands`, `outs`, one row for each unit.
pub type Weights = [Matrix; 6];

pub fn square(weights: &Weights) -> f64 {
    weights.iter().map(Matrix::square).sum()
}

fn doubled(values: &[f64]) -> Vec<f64> {
    [values, values].concat()
}

/// For each row the function `shift ↦ ∑ c, first c * second (c + shift)` on a cycle.
fn correlation(first: &Matrix, second: &Matrix) -> Matrix {
    let length = first.columns;
    let mut result = Matrix::zero(first.rows, length);
    for row in 0..first.rows {
        let (real, imaginary) = second.row(row);
        let (real, imaginary) = (doubled(real), doubled(imaginary));
        for shift in 0..length {
            let value = pairing(first.row(row), (&real[shift..shift + length], &imaginary[shift..shift + length]));
            (result.real[row * length + shift], result.imaginary[row * length + shift]) = value;
        }
    }
    result
}

/// The values at the zero and at all other places of a function of `a`.
fn split(functions: &Matrix) -> (Matrix, Matrix) {
    (
        Matrix::from(functions.rows, 1, |row, _| functions.at(row, 0)),
        Matrix::from(functions.rows, functions.columns - 1, |row, column| functions.at(row, column + 1)),
    )
}

fn joined(zero: &Matrix, rest: &Matrix) -> Matrix {
    Matrix::from(
        rest.rows,
        rest.columns + 1,
        |row, column| if column == 0 { zero.at(row, 0) } else { rest.at(row, column - 1) },
    )
}

fn total(functions: &Matrix) -> Matrix {
    Matrix::from(functions.rows, 1, |row, _| {
        let (real, imaginary) = functions.row(row);
        (real.iter().sum(), imaginary.iter().sum())
    })
}

/// What each unit of the first layer has of the quotient: its values added over all `a` and `b` with this quotient.
pub fn made(numerators: &Matrix, denominators: &Matrix) -> Matrix {
    let (zero, rest) = split(numerators);
    joined(&zero.entrywise(&total(denominators)), &correlation(denominators, &rest))
}

/// The loss, the error in it, and the gradient.
pub fn loss(residues: &Residues, weights: &Weights, decay: f64) -> (f64, f64, Weights) {
    let [numerators, denominators, writes, reads, summands, outs] = weights;
    let prime = residues.prime;
    let bond = reads.times(&writes.turned(false));
    let numerator_products = numerators.times(&numerators.turned(true));
    let denominator_products = denominators.times(&denominators.turned(true));
    let bond_products = bond.times(&numerator_products.entrywise(&denominator_products));
    let read_products = bond_products.times(&bond.turned(true));
    let summand_products = summands.times(&summands.turned(true));
    let out_products = outs.times(&outs.turned(true));
    let second_products = summand_products.entrywise(&out_products);

    // What the second layer asks of the quotient, for each of its units: a function of the quotient.
    let additive = correlation(summands, outs);
    let asked = Matrix::from(additive.rows, prime, |row, place| additive.at(row, residues.residue(place)));
    // What the first layer has of the quotient.
    let (numerator_zero, numerator_rest) = split(numerators);
    let made = made(numerators, denominators);
    let asked_first = bond.turned(false).times(&asked);
    let made_second = bond.times(&made);
    let shared = pairing((&made.real, &made.imaginary), (&asked_first.real, &asked_first.imaginary)).0;
    let size: f64 =
        pairing((&read_products.real, &read_products.imaginary), (&second_products.real, &second_products.imaginary)).0;
    let questions = (prime * prime * (prime - 1)) as f64;
    let error = 0.5 * size - shared + 0.5 * questions;

    let mut bond_slope = second_products.turned(false).times(&bond_products);
    bond_slope.add(-1.0, &asked.times(&made.turned(false)).conjugate());
    let pull = bond.turned(false).times(&second_products.times(&bond.clone().conjugate()));

    let (asked_zero, asked_rest) = split(&asked_first);
    let mut numerator_slope = pull.entrywise(&denominator_products).turned(false).times(numerators);
    // The sum over `b` of `denominator b * asked (a / b)`.
    let reversed = Matrix::from(denominators.rows, prime - 1, |row, column| {
        denominators.at(row, (prime - 1 - column) % (prime - 1))
    });
    numerator_slope.add(
        -1.0,
        &joined(&asked_zero.entrywise(&total(denominators)), &correlation(&reversed, &asked_rest)).conjugate(),
    );
    let mut denominator_slope = pull.entrywise(&numerator_products).turned(false).times(denominators);
    let mut denominator_wanted = correlation(&asked_rest, &numerator_rest);
    let zero = numerator_zero.entrywise(&asked_zero);
    for row in 0..denominators.rows {
        for column in 0..prime - 1 {
            denominator_wanted.real[row * (prime - 1) + column] += zero.real[row];
            denominator_wanted.imaginary[row * (prime - 1) + column] += zero.imaginary[row];
        }
    }
    denominator_slope.add(-1.0, &denominator_wanted.conjugate());

    let mut place = vec![0; prime];
    (0..prime).for_each(|index| place[residues.residue(index)] = index);
    let made_additive = Matrix::from(made_second.rows, prime, |row, value| made_second.at(row, place[value]));
    let mut summand_slope = read_products.entrywise(&out_products).turned(false).times(summands);
    summand_slope.add(-1.0, &correlation(&made_additive, outs).conjugate());
    let mut out_slope = read_products.entrywise(&summand_products).turned(false).times(outs);
    let mirrored = Matrix::from(made_additive.rows, prime, |row, value| made_additive.at(row, (prime - value) % prime));
    out_slope.add(-1.0, &correlation(&mirrored, summands).conjugate());

    let write_slope = bond_slope.turned(false).times(&reads.clone().conjugate());
    let read_slope = bond_slope.times(&writes.clone().conjugate());
    let mut gradient = [numerator_slope, denominator_slope, write_slope, read_slope, summand_slope, out_slope];
    for (slope, weight) in gradient.iter_mut().zip(weights) {
        slope.add(decay, weight);
    }
    (error + 0.5 * decay * square(weights), error, gradient)
}

/// How many questions give the right answer the strictly largest real part, counted by four threads.
pub fn count_right(residues: &Residues, weights: &Weights) -> usize {
    let numerators: Vec<usize> = (0..residues.prime).collect();
    std::thread::scope(|scope| {
        let parts: Vec<_> = numerators
            .chunks(residues.prime.div_ceil(4))
            .map(|part| scope.spawn(move || count_right_of(residues, weights, part)))
            .collect();
        parts.into_iter().map(|part| part.join().unwrap()).sum()
    })
}

/// The same for the questions with these numerators.
fn count_right_of(residues: &Residues, weights: &Weights, chosen: &[usize]) -> usize {
    let [numerators, denominators, writes, reads, summands, outs] = weights;
    let prime = residues.prime;
    let bond = reads.times(&writes.turned(false));
    let mut right = 0;
    for &numerator in chosen {
        for denominator in 0..prime - 1 {
            let products: Vec<(f64, f64)> = (0..numerators.rows)
                .map(|unit| {
                    let (first, second) = (numerators.at(unit, numerator), denominators.at(unit, denominator));
                    (first.0 * second.0 - first.1 * second.1, first.0 * second.1 + first.1 * second.0)
                })
                .collect();
            let read: Vec<(f64, f64)> = (0..reads.rows)
                .map(|unit| {
                    products.iter().enumerate().fold((0.0, 0.0), |sum, (index, value)| {
                        let factor = bond.at(unit, index);
                        (
                            sum.0 + factor.0 * value.0 - factor.1 * value.1,
                            sum.1 + factor.0 * value.1 + factor.1 * value.0,
                        )
                    })
                })
                .collect();
            let quotient = residues.residue(residues.quotient(numerator, denominator));
            for summand in 0..prime {
                let mut scores = vec![0.0; prime];
                for (unit, value) in read.iter().enumerate() {
                    let factor = summands.at(unit, summand);
                    let (real, imaginary) =
                        (value.0 * factor.0 - value.1 * factor.1, value.0 * factor.1 + value.1 * factor.0);
                    let (out_real, out_imaginary) = outs.row(unit);
                    for candidate in 0..prime {
                        scores[candidate] += real * out_real[candidate] - imaginary * out_imaginary[candidate];
                    }
                }
                let answer = (quotient + summand) % prime;
                right +=
                    usize::from((0..prime).all(|candidate| candidate == answer || scores[candidate] < scores[answer]));
            }
        }
    }
    right
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::start;

    fn plain(residues: &Residues, weights: &Weights) -> f64 {
        let [numerators, denominators, writes, reads, summands, outs] = weights;
        let product = |first: (f64, f64), second: (f64, f64)| {
            (first.0 * second.0 - first.1 * second.1, first.0 * second.1 + first.1 * second.0)
        };
        let prime = residues.prime;
        let mut error = 0.0;
        for a in 0..prime {
            for b in 0..prime - 1 {
                for c in 0..prime {
                    // The quotient is found by trial, not by the table of powers.
                    let quotient =
                        (0..prime).find(|value| value * residues.power[b] % prime == residues.residue(a)).unwrap();
                    for candidate in 0..prime {
                        let mut score = (0.0, 0.0);
                        for unit in 0..reads.rows {
                            for channel in 0..prime {
                                for first in 0..numerators.rows {
                                    let value = [
                                        reads.at(unit, channel),
                                        numerators.at(first, a),
                                        denominators.at(first, b),
                                        writes.at(first, channel),
                                        summands.at(unit, c),
                                        outs.at(unit, candidate),
                                    ]
                                    .into_iter()
                                    .reduce(product)
                                    .unwrap();
                                    score = (score.0 + value.0, score.1 + value.1);
                                }
                            }
                        }
                        let label = if candidate == (quotient + c) % prime { 1.0 } else { 0.0 };
                        error += 0.5 * ((score.0 - label) * (score.0 - label) + score.1 * score.1);
                    }
                }
            }
        }
        error
    }

    #[test]
    fn loss_and_gradient_are_those_of_all_questions() {
        let residues = Residues::new(5);
        let weights = start(5, 3, 2, 1.1, 7);
        let (value, error, gradient) = loss(&residues, &weights, 0.3);
        assert!((error - plain(&residues, &weights)).abs() < 1e-9);
        assert!((value - error - 0.15 * square(&weights)).abs() < 1e-9);
        for part in 0..6 {
            for index in 0..weights[part].real.len() {
                let slope = |imaginary: bool| {
                    let moved = |step: f64| {
                        let mut other = weights.clone();
                        if imaginary {
                            other[part].imaginary[index] += step
                        } else {
                            other[part].real[index] += step
                        }
                        loss(&residues, &other, 0.3).0
                    };
                    (moved(1e-5) - moved(-1e-5)) / 2e-5
                };
                assert!((slope(false) - gradient[part].real[index]).abs() < 1e-6, "part {part} real {index}");
                assert!((slope(true) - gradient[part].imaginary[index]).abs() < 1e-6, "part {part} imaginary {index}");
            }
        }
    }
}
