//! `why roads bases DIR@N...`: which basis the rows of the table of numbers are in, at the weights that a run saved to `DIR` at
//! update `N`: the largest share of the normed rows' centered power in one additive wave `cos(2πkv / 97)`, with its
//! mirror, and in one Dirichlet character `cos(2πk log v / 96)` of the numbers from 1. Random rows have 0.021 of it in
//! each, at most some 0.026 in the largest of the 48.

use crate::Result;
use crate::analysis::{logs, shape_of};
use crate::model::{self, P};
use std::f64::consts::TAU;
use std::path::Path;

/// The largest share of the centered power of `rows` in one frequency from 1 to 48, and that frequency; row `i` lies
/// `turns[i]` steps along the circle of `period`.
fn largest(rows: &[Vec<f64>], turns: &[usize], period: usize) -> (f64, usize) {
    let count = rows.len() as f64;
    let mean: Vec<f64> = (0..rows[0].len()).map(|j| rows.iter().map(|row| row[j]).sum::<f64>() / count).collect();
    let total: f64 = rows.iter().flat_map(|row| row.iter().zip(&mean).map(|(x, m)| (x - m).powi(2))).sum();
    let share = |frequency: usize| -> f64 {
        let angle = |turn: usize| TAU * (frequency * turn % period) as f64 / period as f64;
        let power: f64 = (0..mean.len())
            .map(|j| {
                let sum = |wave: fn(f64) -> f64| -> f64 {
                    rows.iter().zip(turns).map(|(row, &turn)| (row[j] - mean[j]) * wave(angle(turn))).sum()
                };
                sum(f64::cos).powi(2) + sum(f64::sin).powi(2)
            })
            .sum();
        // A frequency and its mirror, but the one that is its own.
        power * if 2 * frequency == period { 1.0 } else { 2.0 } / count / total
    };
    (1..=P / 2)
        .map(|frequency| (share(frequency), frequency))
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .expect("48 frequencies")
}

/// The largest wave and the largest character of the 97 normed `rows`.
fn read(rows: &[Vec<f64>]) -> [(f64, usize); 2] {
    let (log, numbers) = (logs(), (0..P).collect::<Vec<_>>());
    [largest(rows, &numbers, P), largest(&rows[1..], &log[1..], P - 1)]
}

pub fn run(args: &[String]) -> Result<()> {
    println!("| run | update | largest wave: share, frequency | largest character: share, frequency |");
    println!("| --- | ---: | ---: | ---: |");
    for text in args {
        let (dir, update) = text.rsplit_once('@').ok_or("usage: why roads bases DIR@N...")?;
        let (dir, update) = (Path::new(dir), update.parse()?);
        let shape = shape_of(dir)?.0;
        let weights: Vec<f64> = crate::drift::saved(dir, shape, update)?.into_iter().map(f64::from).collect();
        let [(wave, frequency), (character, order)] = read(&model::rows(&weights, shape));
        let name = dir.file_name().map_or_else(String::new, |name| name.to_string_lossy().into_owned());
        println!("| {name} | {update} | {wave:.3}, {frequency} | {character:.3}, {order} |");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::Random;

    /// Rows of one wave have all of their power in it, rows of one character all but that of 0, and random ones none.
    #[test]
    fn a_wave_and_a_character_are_found_in_their_own_basis() {
        let log = logs();
        let wave = |v: usize, j: usize| (TAU * (7 * v % P) as f64 / P as f64 + j as f64).cos();
        let character = |v: usize, j: usize| (TAU * (5 * log[v] % (P - 1)) as f64 / (P - 1) as f64 + j as f64).cos();
        let rows = |value: &dyn Fn(usize, usize) -> f64| -> Vec<Vec<f64>> {
            (0..P).map(|v| (0..32).map(|j| value(v, j)).collect()).collect()
        };
        let [additive, other] = read(&rows(&wave));
        assert!((additive.0 - 1.0).abs() < 1e-9 && additive.1 == 7 && other.0 < 0.1, "{additive:?} {other:?}");
        let [other, multiplicative] = read(&rows(&character));
        assert!((multiplicative.0 - 1.0).abs() < 1e-9 && multiplicative.1 == 5 && other.0 < 0.1);
        let noise = Random(3).normals(P * 128, 1.0);
        let [additive, multiplicative] = read(&rows(&|v, j| f64::from(noise[v * 32 + j])));
        assert!(additive.0 < 0.06 && multiplicative.0 < 0.06, "{additive:?} {multiplicative:?}");
    }
}
