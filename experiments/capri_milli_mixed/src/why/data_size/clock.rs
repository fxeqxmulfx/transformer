//! The clock's part of the scores, read from a sample of triples: the function of `q − x − c`.

use crate::data::Row;
use crate::model::P;
use std::f64::consts::TAU;

pub fn windows(rows: &[Row]) -> Vec<[u32; 3]> {
    rows.iter().map(|&[a, b, c, _]| [a, b, c]).collect()
}

/// The mean scores by the distance `q − x − c`, each triple's less their mean over the candidates, and the sum of all
/// the squares of the scores.
pub fn of_distance(logits: &[f32], rows: &[Row]) -> ([f64; P], f64) {
    let (mut of_distance, mut square) = ([0.0; P], 0.0);
    for (scores, row) in logits.chunks(P).zip(rows) {
        let mean = scores.iter().map(|&score| f64::from(score)).sum::<f64>() / P as f64;
        for (candidate, &score) in scores.iter().enumerate() {
            let score = f64::from(score) - mean;
            of_distance[(candidate + P - row[3] as usize) % P] += score;
            square += score * score;
        }
    }
    (of_distance.map(|sum| sum / rows.len() as f64), square)
}

/// The shares of the scores' mean square, less each triple's mean over the candidates, that the function of the
/// distance `q − x − c` has: of its shape over the 96 wrong candidates, and of its spike at the answer. They are
/// `spectral`'s `clock` in two orthogonal parts, from a sample in place of the whole table: scores without a clock
/// give about one over the number of triples.
pub fn shares(logits: &[f32], rows: &[Row]) -> [f64; 2] {
    let (clock, square) = of_distance(logits, rows);
    let wrong = clock[1..].iter().sum::<f64>() / (P - 1) as f64;
    let shape: f64 = clock[1..].iter().map(|value| (value - wrong).powi(2)).sum();
    let spike = clock[0].powi(2) + (P - 1) as f64 * wrong.powi(2);
    [shape, spike].map(|part| part * rows.len() as f64 / square)
}

/// The share of each of the 48 waves, `1` first, in the variance of a function of a residue.
pub fn powers(values: &[f64; P]) -> Vec<f64> {
    let power = |wave: usize| {
        let angle = |at: usize| TAU * (wave * at % P) as f64 / P as f64;
        let part =
            |turn: fn(f64) -> f64| values.iter().enumerate().map(|(at, value)| value * turn(angle(at))).sum::<f64>();
        part(f64::cos).powi(2) + part(f64::sin).powi(2)
    };
    let powers: Vec<f64> = (1..=P / 2).map(power).collect();
    let total: f64 = powers.iter().sum();
    powers.into_iter().map(|power| power / total).collect()
}

/// The waves by their powers, the largest first.
pub fn ranked(powers: &[f64]) -> Vec<usize> {
    let mut waves: Vec<usize> = (1..=powers.len()).collect();
    waves.sort_by(|&one, &other| powers[other - 1].total_cmp(&powers[one - 1]));
    waves
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{Divide, mix64};

    /// The shares of the scores `value(x, c, q)` on 4,096 triples.
    fn of(value: impl Fn(usize, usize, usize) -> f64) -> [f64; 2] {
        let rows = &Divide::new(1).seen[..4096];
        let scores = rows.iter().flat_map(|row| {
            let [x, c] = super::super::pair(row);
            (0..P).map(move |q| (x, c, q)).map(|(x, c, q)| value(x, c, q) as f32).collect::<Vec<_>>()
        });
        shares(&scores.collect::<Vec<_>>(), rows)
    }

    fn wave(x: usize, c: usize, q: usize) -> f64 {
        (TAU * (5 * (q + 2 * P - x - c) % P) as f64 / P as f64).cos()
    }

    /// Of variance 1/2, a draw of its own for each pair and candidate.
    fn table(x: usize, c: usize, q: usize) -> f64 {
        let draw = mix64((x * P * P + c * P + q) as u64) >> 40;
        (draw as f64 / 16777216.0 - 0.5) * 6f64.sqrt()
    }

    #[test]
    fn known_scores_have_their_shares() {
        let near = |got: [f64; 2], want: [f64; 2]| {
            assert!(got.iter().zip(want).all(|(got, want)| (got - want).abs() < 0.01), "{got:?} {want:?}");
        };
        // A wave is 1 at the answer, so its spike has (1 + 1/96) / (97/2) of it.
        let spike = (1.0 + 1.0 / 96.0) / 48.5;
        near(of(wave), [1.0 - spike, spike]);
        near(of(|x, c, q| f64::from(u8::from((x + c) % P == q))), [0.0, 1.0]);
        near(of(table), [0.0, 0.0]);
        near(of(|x, c, q| wave(x, c, q) + table(x, c, q)), [0.5 - spike / 2.0, spike / 2.0]);
        near(of(|x, _, q| ((q * x) % P) as f64), [0.0, 0.0]);
    }

    #[test]
    fn the_waves_are_ranked_by_power() {
        let values: [f64; P] = std::array::from_fn(|at| {
            let wave = |wave: usize| (TAU * (wave * at) as f64 / P as f64 + 0.3).cos();
            2.0 * wave(7) + wave(40) + 5.0
        });
        let powers = powers(&values);
        assert!((powers[6] - 0.8).abs() < 1e-9 && (powers[39] - 0.2).abs() < 1e-9);
        assert_eq!(ranked(&powers)[..2], [7, 40]);
    }
}
