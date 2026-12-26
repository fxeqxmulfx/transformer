//! How well a state read by a line tells the waves and the characters of `x`: the least squares of functions of `x` on
//! the channels of functions of `x` and `c`, over the pairs.

use super::readings::strongest;
use super::waves::participation;
use crate::model::P;
use crate::spectral::{ORDER, over_values};
use serde_json::{Value, json};
use std::f64::consts::TAU;

/// The factor `L` of `matrix = L Lᵀ`, of side `side`, a row after another.
fn factored(mut matrix: Vec<f64>, side: usize) -> Vec<f64> {
    for column in 0..side {
        for row in column..side {
            let inner: f64 = (0..column).map(|at| matrix[row * side + at] * matrix[column * side + at]).sum();
            let rest = matrix[row * side + column] - inner;
            matrix[row * side + column] =
                if row == column { rest.max(f64::MIN_POSITIVE).sqrt() } else { rest / matrix[column * side + column] };
        }
    }
    matrix
}

/// `|L⁻¹ v|²`.
fn explained(factor: &[f64], side: usize, vector: &[f64]) -> f64 {
    let mut solved = vec![0.0; side];
    for row in 0..side {
        let inner: f64 = (0..row).map(|at| factor[row * side + at] * solved[at]).sum();
        solved[row] = (vector[row] - inner) / factor[row * side + row];
    }
    solved.iter().map(|value| value * value).sum()
}

/// A share of the channels' variance added to each, so that directions of rounding alone are not read.
const RIDGE: f64 = 1e-6;

/// Of functions of `x` and `c`, `channels` side by side: the share of the variance of each wave of `x`, 1 to 48, that a line on the
/// channels tells over the pairs, and of each character of `x`, 1 to 48, its value at 0 being 0.
pub(super) struct Decoded {
    pub(super) waves: Vec<f64>,
    pub(super) characters: Vec<f64>,
    /// The share of each character 0 to 48 of the power of the channels' functions of `x` alone.
    pub(super) powers: Vec<f64>,
}

impl Decoded {
    pub(super) fn of(values: &[f32], channels: usize, log: &[usize]) -> Self {
        // The means over `c`, of each `x`, less the mean over all.
        let mut of_quotients: Vec<Vec<f64>> = over_values(|x| {
            let mut mean = vec![0.0; channels];
            for row in values[x * P * channels..(x + 1) * P * channels].chunks(channels) {
                mean.iter_mut().zip(row).for_each(|(sum, &value)| *sum += f64::from(value) / P as f64);
            }
            mean
        });
        let middle: Vec<f64> =
            (0..channels).map(|at| of_quotients.iter().map(|mean| mean[at]).sum::<f64>() / P as f64).collect();
        let products = over_values(|x| {
            let mut sums = vec![0.0; channels * channels];
            for row in values[x * P * channels..(x + 1) * P * channels].chunks(channels) {
                let row: Vec<f64> = row.iter().zip(&middle).map(|(&value, middle)| f64::from(value) - middle).collect();
                for (one, line) in row.iter().zip(sums.chunks_mut(channels)) {
                    line.iter_mut().zip(&row).for_each(|(sum, other)| *sum += one * other);
                }
            }
            sums
        });
        let mut covariance = vec![0.0; channels * channels];
        for sums in &products {
            covariance.iter_mut().zip(sums).for_each(|(sum, one)| *sum += one / (P * P) as f64);
        }
        let ridge = RIDGE * (0..channels).map(|at| covariance[at * channels + at]).sum::<f64>() / channels as f64;
        (0..channels).for_each(|at| covariance[at * channels + at] += ridge);
        let factor = factored(covariance, channels);
        of_quotients
            .iter_mut()
            .for_each(|mean| mean.iter_mut().zip(&middle).for_each(|(value, middle)| *value -= middle));
        // Of a function of `x` the share told, its own mean taken off.
        let told = |function: &dyn Fn(usize) -> f64| -> f64 {
            let of: Vec<f64> = (0..P).map(function).collect();
            let mean = of.iter().sum::<f64>() / P as f64;
            let variance = of.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / P as f64;
            let with: Vec<f64> = (0..channels)
                .map(|at| of_quotients.iter().zip(&of).map(|(mean, value)| mean[at] * value).sum::<f64>() / P as f64)
                .collect();
            explained(&factor, channels, &with) / variance
        };
        let both = |angle: &dyn Fn(usize) -> f64, count: f64| -> f64 {
            let cosine = told(&|x| if count == ORDER as f64 && x == 0 { 0.0 } else { angle(x).cos() });
            let sine = |x: usize| if count == ORDER as f64 && x == 0 { 0.0 } else { angle(x).sin() };
            // The character of order 2 has no sine.
            if (0..P).all(|x| sine(x).abs() < 1e-9) { cosine } else { (cosine + told(&sine)) / 2.0 }
        };
        let frequencies = 1..=P / 2;
        let waves = frequencies.clone().map(|k| both(&|x| TAU * (k * x % P) as f64 / P as f64, P as f64)).collect();
        let characters =
            frequencies.map(|k| both(&|x| TAU * (k * log[x] % ORDER) as f64 / ORDER as f64, ORDER as f64)).collect();
        let power = |frequency: usize| -> f64 {
            let mirrors = if frequency == 0 || frequency == ORDER / 2 { 1.0 } else { 2.0 };
            let of = |channel: usize| {
                let (mut real, mut imaginary) = (0.0, 0.0);
                for x in 1..P {
                    let (sine, cosine) = (TAU * (frequency * log[x] % ORDER) as f64 / ORDER as f64).sin_cos();
                    (real, imaginary) =
                        (real + cosine * of_quotients[x][channel], imaginary + sine * of_quotients[x][channel]);
                }
                real * real + imaginary * imaginary
            };
            mirrors * (0..channels).map(of).sum::<f64>()
        };
        let powers: Vec<f64> = (0..=ORDER / 2).map(power).collect();
        let total: f64 = powers.iter().sum::<f64>().max(f64::MIN_POSITIVE);
        Decoded { waves, characters, powers: powers.iter().map(|power| power / total).collect() }
    }

    pub(super) fn line(&self, keys: &[usize]) -> Value {
        let mean = |values: &[f64]| values.iter().sum::<f64>() / values.len() as f64;
        let own: Vec<f64> = keys.iter().filter(|&&key| key > 0).map(|&key| self.waves[key - 1]).collect();
        json!({"waves": mean(&self.waves), "wavesAtKeys": mean(&own), "characters": mean(&self.characters),
            "participation": participation(&self.powers), "strongest": strongest(&self.powers)})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::logs;
    use crate::data::Random;

    /// A channel that is a wave of `x` tells it whole, one with as much noise beside it a half, and none tells no other; a character's channel
    /// has its power at itself.
    #[test]
    fn a_line_tells_what_is_there() {
        let log = logs();
        let noise = Random(8).normals(P * P, 1.0);
        let wave = |k: usize, x: usize| (TAU * (k * x % P) as f64 / P as f64).cos() as f32;
        let sine = |k: usize, x: usize| (TAU * (k * x % P) as f64 / P as f64).sin() as f32;
        let root = 0.5f32.sqrt();
        let channels: Vec<f32> = (0..P * P)
            .flat_map(|pair| {
                let x = pair / P;
                [
                    wave(4, x),
                    sine(4, x),
                    wave(9, x) + root * noise[pair],
                    sine(9, x) + root * noise[(pair * 7 + 1) % (P * P)],
                ]
            })
            .collect();
        let decoded = Decoded::of(&channels, 4, &log);
        assert!((decoded.waves[3] - 1.0).abs() < 1e-3, "{}", decoded.waves[3]);
        assert!((decoded.waves[8] - 0.5).abs() < 0.03, "{}", decoded.waves[8]);
        assert!(decoded.waves[20] < 0.01);
        // A wave has a 97th to a 48th of each character: the Gauss sums are all alike.
        assert!((participation(&decoded.powers) - 48.0).abs() < 2.0, "{}", participation(&decoded.powers));
        let character =
            |x: usize| if x == 0 { 0.0 } else { (TAU * (6 * log[x] % ORDER) as f64 / ORDER as f64).cos() as f32 };
        let one: Vec<f32> = (0..P * P).map(|pair| character(pair / P)).collect();
        let decoded = Decoded::of(&one, 1, &log);
        assert!((decoded.powers[6] - 1.0).abs() < 1e-6 && (decoded.characters[5] - 0.5).abs() < 1e-3);
    }
}
