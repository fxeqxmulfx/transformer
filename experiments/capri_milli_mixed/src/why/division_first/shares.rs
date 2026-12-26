//! What a state says of the quotient. The states of the 96 · 96 pairs `(a, b)` of nonzero numbers are functions on
//! the square of the multiplicative group, a product of two cycles of 96 by the discrete logarithms, so they are sums
//! of products `χ(a) ψ(b)` of two characters. Their centered power is that of `a` alone (`ψ = 1`), that of `b` alone
//! (`χ = 1`), and the interaction, the 95 · 95 products of two others.
//!
//! The functions of the quotient are the 95 products `χ(a) χ̄(b)`. Twisted by one character of `b` they are as many
//! products again, `χ(a) χ̄(b) ψ(b)`, two of which are no interaction. So a state whose interaction prefers nothing
//! gives the quotient 1/95 = 1.05% of it, and the 95 twists, two by two of the same power, say what
//! the share would be by chance in the very same state.

use crate::data::Random;
use crate::model::P;
use crate::spectral::ORDER;
use std::f64::consts::TAU;

/// Pairs `(a, b)` of nonzero numbers, in the order of `log a`, then `log b`.
pub(super) const PAIRS: usize = ORDER * ORDER;
/// The twists read, each with its conjugate.
pub(super) const TWISTS: usize = ORDER / 2;
/// The twist of the functions that the linear readout is asked in the quotient's place, for its chance level.
pub(super) const DECOY: usize = 7;

/// The shares of a state's centered power.
pub(super) struct Shares {
    /// The share of the interaction of `a` and `b`.
    pub(super) interaction: f64,
    /// Of the interaction, the share of the functions of the quotient.
    pub(super) quotient: f64,
    /// The same of the functions of the quotient times each of the characters 1 to 48 of `b`.
    pub(super) twisted: Vec<f64>,
    /// Of the interaction, the share of each character 1 to 48 of the quotient, with its conjugate.
    pub(super) characters: Vec<f64>,
}

/// `cos` and `sin` of the character `number` at each logarithm.
fn character(number: usize) -> Vec<[f32; 2]> {
    (0..ORDER)
        .map(|log| {
            let (sine, cosine) = (TAU * (number * log % ORDER) as f64 / ORDER as f64).sin_cos();
            [cosine as f32, sine as f32]
        })
        .collect()
}

fn power(values: &[f32]) -> f64 {
    values.iter().map(|&value| f64::from(value).powi(2)).sum()
}

fn ratio(numerator: usize, denominator: usize) -> usize {
    (numerator + ORDER - denominator) % ORDER
}

/// `states` less their mean.
fn centered(states: &[f32], width: usize) -> Vec<f32> {
    let mut mean = vec![0f64; width];
    for state in states.chunks_exact(width) {
        mean.iter_mut().zip(state).for_each(|(sum, &value)| *sum += f64::from(value) / PAIRS as f64);
    }
    let less = |(&value, mean): (&f32, &f64)| (f64::from(value) - mean) as f32;
    states.chunks_exact(width).flat_map(|state| state.iter().zip(&mean).map(less)).collect()
}

/// The mean of `states` over the pairs of each of the 96 values of `group`.
fn means(states: &[f32], width: usize, group: impl Fn(usize, usize) -> usize) -> Vec<f32> {
    let mut means = vec![0f32; ORDER * width];
    for (pair, state) in states.chunks_exact(width).enumerate() {
        let to = &mut means[group(pair / ORDER, pair % ORDER) * width..][..width];
        to.iter_mut().zip(state).for_each(|(sum, value)| *sum += value / ORDER as f32);
    }
    means
}

/// The power of the function whose values are `means` along the character `by`, its conjugate not counted.
fn along(means: &[f32], width: usize, by: &[[f32; 2]]) -> f64 {
    let sums = |part: usize| -> f64 {
        let mut sum = vec![0f64; width];
        for (mean, factor) in means.chunks_exact(width).zip(by) {
            sum.iter_mut().zip(mean).for_each(|(sum, &value)| *sum += f64::from(value * factor[part]));
        }
        sum.iter().map(|value| value * value).sum()
    };
    sums(0) + sums(1)
}

/// The shares of `states`, `width` numbers for each pair.
pub(super) fn shares(states: &[f32], width: usize) -> Shares {
    let states = centered(states, width);
    let total = power(&states).max(f64::MIN_POSITIVE);
    let of_numerator = means(&states, width, |numerator, _| numerator);
    let of_denominator = means(&states, width, |_, denominator| denominator);
    let of_quotient = means(&states, width, ratio);
    let whole = |means: &[f32]| ORDER as f64 * power(means);
    // Below the rounding of the sums there is no interaction to share out.
    let interaction = (total - whole(&of_numerator) - whole(&of_denominator)).max(1e-9 * total);
    let twisted = (1..=TWISTS)
        .map(|twist| {
            let by = character(twist);
            let sums = |part: usize| -> f64 {
                let mut sums = vec![0f32; ORDER * width];
                for (pair, state) in states.chunks_exact(width).enumerate() {
                    let factor = by[pair % ORDER][part] / ORDER as f32;
                    let to = &mut sums[ratio(pair / ORDER, pair % ORDER) * width..][..width];
                    to.iter_mut().zip(state).for_each(|(sum, value)| *sum += factor * value);
                }
                whole(&sums)
            };
            // The two of its products that are a function of `a` alone and one of `b` alone.
            let alone = along(&of_numerator, width, &by) + along(&of_denominator, width, &by);
            (sums(0) + sums(1) - alone).max(0.0) / interaction
        })
        .collect();
    let characters = (1..=ORDER / 2)
        .map(|number| {
            let conjugates = if 2 * number == ORDER { 1.0 } else { 2.0 };
            conjugates * along(&of_quotient, width, &character(number)) / interaction
        })
        .collect();
    Shares { interaction: interaction / total, quotient: whole(&of_quotient) / interaction, twisted, characters }
}

/// Factors the symmetric positive `matrix` of `width` as `L Lᵀ` in place, `L` below the diagonal.
fn factor(matrix: &mut [f64], width: usize) {
    for column in 0..width {
        for row in column..width {
            let known: f64 = (0..column).map(|at| matrix[row * width + at] * matrix[column * width + at]).sum();
            let rest = matrix[row * width + column] - known;
            matrix[row * width + column] =
                if row == column { rest.sqrt() } else { rest / matrix[column * width + column] };
        }
    }
}

/// `x` of `L Lᵀ x = right`.
fn solve(factor: &[f64], width: usize, right: &[f64]) -> Vec<f64> {
    let mut out = right.to_vec();
    for row in 0..width {
        let known: f64 = (0..row).map(|at| factor[row * width + at] * out[at]).sum();
        out[row] = (out[row] - known) / factor[row * width + row];
    }
    for row in (0..width).rev() {
        let known: f64 = (row + 1..width).map(|at| factor[at * width + row] * out[at]).sum();
        out[row] = (out[row] - known) / factor[row * width + row];
    }
    out
}

/// `5^log` modulo 97 of each logarithm.
pub(super) fn powers() -> Vec<usize> {
    let mut power = 1;
    (0..ORDER)
        .map(|_| {
            let now = power;
            power = power * 5 % P;
            now
        })
        .collect()
}

/// How well a linear readout of the states gives each character 1 to 48 of the quotient, then each additive wave 1 to
/// 48 of it, all times the conjugate of the character `twist` of `b`, which for a twist from 1 to 47 leaves no
/// function of the quotient: one minus the squared error over the function's own power, of a ridge regression fitted
/// on a random half of the pairs and asked the other half, both ways round. 1 is a perfect readout, and a state
/// that has nothing of it gives a little less than 0.
pub(super) fn readable(states: &[f32], width: usize, twist: usize) -> Vec<f64> {
    let states = centered(states, width);
    let mut order: Vec<usize> = (0..PAIRS).collect();
    Random(0x7265616461626c65).shuffle(&mut order);
    let wave = |number: usize| -> Vec<[f32; 2]> {
        let turns = |power: usize| (TAU * (number * power % P) as f64 / P as f64).sin_cos();
        powers().into_iter().map(turns).map(|(sine, cosine)| [cosine as f32, sine as f32]).collect()
    };
    let targets: Vec<Vec<[f32; 2]>> = (1..=ORDER / 2).map(character).chain((1..=ORDER / 2).map(wave)).collect();
    let turn = character(twist);
    // The real and the imaginary part of every character at a pair.
    let target = |pair: usize, number: usize| {
        let ([real, imaginary], [cosine, sine]) =
            (targets[number][ratio(pair / ORDER, pair % ORDER)], turn[pair % ORDER]);
        [real * cosine + imaginary * sine, imaginary * cosine - real * sine]
    };
    let state = |pair: usize| &states[pair * width..][..width];
    let mut errors = vec![0f64; ORDER];
    let mut whole = vec![0f64; ORDER];
    for asked in 0..2 {
        let (fitted, held) = if asked == 0 {
            order.split_at(PAIRS / 2)
        } else {
            let (one, two) = order.split_at(PAIRS / 2);
            (two, one)
        };
        let mut spread = vec![0f64; width * width];
        let mut along = vec![0f64; 2 * ORDER * width];
        for &pair in fitted {
            let one = state(pair);
            for (row, &value) in one.iter().enumerate() {
                let to = &mut spread[row * width..][..=row];
                to.iter_mut().zip(one).for_each(|(sum, &other)| *sum += f64::from(value * other));
            }
            for number in 0..ORDER {
                for (part, goal) in target(pair, number).into_iter().enumerate() {
                    let to = &mut along[(2 * number + part) * width..][..width];
                    to.iter_mut().zip(one).for_each(|(sum, &value)| *sum += f64::from(goal * value));
                }
            }
        }
        let ridge = 1e-4 * (0..width).map(|at| spread[at * width + at]).sum::<f64>() / width as f64 + 1e-12;
        (0..width).for_each(|at| spread[at * width + at] += ridge);
        factor(&mut spread, width);
        let readers: Vec<Vec<f32>> = along
            .chunks_exact(width)
            .map(|right| solve(&spread, width, right).into_iter().map(|value| value as f32).collect())
            .collect();
        for &pair in held {
            for number in 0..ORDER {
                for (part, goal) in target(pair, number).into_iter().enumerate() {
                    let read: f32 =
                        readers[2 * number + part].iter().zip(state(pair)).map(|(one, other)| one * other).sum();
                    errors[number] += f64::from(goal - read).powi(2);
                    whole[number] += f64::from(goal).powi(2);
                }
            }
        }
    }
    errors.iter().zip(&whole).map(|(error, whole)| 1.0 - error / whole).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const WIDTH: usize = 16;

    /// Noise of every pair, and `signal(log a, log b, entry)` on top of it.
    fn states(noise: f64, signal: impl Fn(usize, usize, usize) -> f64) -> Vec<f32> {
        let mut out = Random(9).normals(PAIRS * WIDTH, noise.max(1e-9));
        for (at, value) in out.iter_mut().enumerate() {
            let pair = at / WIDTH;
            *value += signal(pair / ORDER, pair % ORDER, at % WIDTH) as f32;
        }
        out
    }

    fn largest(values: &[f64]) -> f64 {
        values.iter().copied().fold(f64::NEG_INFINITY, f64::max)
    }

    /// Noise gives the quotient and each of its twists about 1/95 of the interaction, and the readout nothing.
    #[test]
    fn noise_is_at_chance() {
        let noise = states(1.0, |_, _, _| 0.0);
        let read = shares(&noise, WIDTH);
        assert!((read.quotient * 95.0 - 1.0).abs() < 0.15, "{}", read.quotient);
        // A twist has two products less.
        assert!(read.twisted.iter().all(|share| (share * 96.0 - 1.0).abs() < 0.15), "{:?}", read.twisted);
        assert!((read.interaction - 95.0 * 95.0 / (96.0 * 96.0 - 1.0)).abs() < 0.01);
        assert!((read.characters.iter().sum::<f64>() - read.quotient).abs() < 1e-6);
        let best = largest(&readable(&noise, WIDTH, 0));
        assert!(best < 0.01, "{best}");
    }

    /// A function of `a` plus one of `b` has no interaction, whatever its size, and no quotient to read.
    #[test]
    fn a_sum_of_functions_has_no_interaction() {
        let of = |log: usize, entry: usize| ((log * log + 7 * entry) % 13) as f64;
        let sum = states(0.0, |one, other, entry| of(one, entry) + 3.0 * of(other, entry + 5));
        assert!(shares(&sum, WIDTH).interaction < 1e-6);
        assert!(largest(&readable(&sum, WIDTH, 0)) < 0.01);
    }

    /// An additive wave of the quotient is found as that wave, and spread thinly over the characters.
    #[test]
    fn a_wave_of_the_quotient_is_found() {
        let powers = powers();
        let wave = |one: usize, other: usize, entry: usize| {
            (TAU * (4 * powers[ratio(one, other)] % P) as f64 / P as f64 + entry as f64).cos()
        };
        let states = states(1e-3, wave);
        assert!(shares(&states, WIDTH).quotient > 0.999);
        let read = readable(&states, WIDTH, 0);
        assert!(read[ORDER / 2 + 3] > 0.99, "{}", read[ORDER / 2 + 3]);
        assert!(largest(&read[..ORDER / 2]) < 0.1 && largest(&readable(&states, WIDTH, DECOY)) < 0.01);
    }

    /// The character 7 of the quotient is found, as that one and no other, and so is the sign, 48.
    #[test]
    fn a_character_of_the_quotient_is_found() {
        for number in [7, 48] {
            let wave = |one: usize, other: usize, entry: usize| {
                (TAU * (number * ratio(one, other) % ORDER) as f64 / ORDER as f64 + entry as f64).cos()
            };
            let read = shares(&states(1e-3, wave), WIDTH);
            assert!(read.quotient > 0.999 && read.interaction > 0.999);
            assert!(largest(&read.twisted) < 1e-3, "{:?}", read.twisted);
            assert!(read.characters[number - 1] > 0.999);
            let clean = readable(&states(1e-3, wave), WIDTH, 0);
            assert!(clean[number - 1] > 0.999);
            assert!((1..=48).filter(|&other| other != number).all(|other| clean[other - 1] < 0.01));
            assert!(largest(&readable(&states(1e-3, wave), WIDTH, DECOY)) < 0.01);
        }
        // Twisted by the decoy, the same character is no function of the quotient.
        let twisted = |one: usize, other: usize, entry: usize| {
            (TAU * ((7 * ratio(one, other) + (ORDER - DECOY) * other) % ORDER) as f64 / ORDER as f64 + entry as f64)
                .cos()
        };
        let read = shares(&states(1e-3, twisted), WIDTH);
        assert!(read.quotient < 1e-3 && read.twisted[DECOY - 1] > 0.499, "{} {:?}", read.quotient, read.twisted);
        assert!(readable(&states(1e-3, twisted), WIDTH, DECOY)[6] > 0.999);
    }
}
