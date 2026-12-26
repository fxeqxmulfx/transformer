//! Functions of a number modulo 97 in waves and in characters, and what is left of them when some are taken out.

use crate::analysis::logs;
use crate::data::Random;
use crate::model::P;
use std::f64::consts::TAU;

/// The order of the multiplicative group.
const N: usize = P - 1;
/// The frequencies of either basis, each with its mirror.
pub const FREQUENCIES: usize = 48;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Basis {
    Waves,
    Characters,
}

/// The orthonormal functions of frequency `k`, 1 to 48: its cosine and its sine, or the one of the character 48.
/// A character is 0 at 0.
pub fn functions(basis: Basis, k: usize) -> Vec<Vec<f64>> {
    let log = logs();
    let make = |shift: f64, size: f64| -> Vec<f64> {
        (0..P)
            .map(|v| match basis {
                Basis::Waves => size * (TAU * (k * v % P) as f64 / P as f64 - shift).cos(),
                Basis::Characters if v == 0 => 0.0,
                Basis::Characters => size * (TAU * (k * log[v] % N) as f64 / N as f64 - shift).cos(),
            })
            .collect()
    };
    match basis {
        Basis::Characters if k == N / 2 => vec![make(0.0, 1.0 / (N as f64).sqrt())],
        Basis::Characters => [0.0, TAU / 4.0].map(|shift| make(shift, (2.0 / N as f64).sqrt())).to_vec(),
        Basis::Waves => [0.0, TAU / 4.0].map(|shift| make(shift, (2.0 / P as f64).sqrt())).to_vec(),
    }
}

/// The functions of several frequencies.
pub fn functions_of(basis: Basis, frequencies: &[usize]) -> Vec<Vec<f64>> {
    frequencies.iter().flat_map(|&k| functions(basis, k)).collect()
}

/// `count` orthonormal functions drawn at random among those of mean 0.
pub fn random_functions(count: usize, random: &mut Random) -> Vec<Vec<f64>> {
    let mut chosen: Vec<Vec<f64>> = vec![vec![1.0 / (P as f64).sqrt(); P]];
    while chosen.len() <= count {
        let mut one: Vec<f64> = random.normals(P, 1.0).into_iter().map(f64::from).collect();
        for _ in 0..2 {
            for other in &chosen {
                let along: f64 = one.iter().zip(other).map(|(a, b)| a * b).sum();
                one.iter_mut().zip(other).for_each(|(a, b)| *a -= along * b);
            }
        }
        let size = one.iter().map(|v| v * v).sum::<f64>().sqrt();
        one.iter_mut().for_each(|v| *v /= size);
        chosen.push(one);
    }
    chosen.split_off(1)
}

/// The part of `table`, 97 rows of functions of the row's number, that lies in the span of the orthonormal `functions`.
pub fn projected(table: &[f32], functions: &[Vec<f64>]) -> Vec<f32> {
    let columns = table.len() / P;
    let mut out = vec![0f32; table.len()];
    let mut along = vec![0f32; columns];
    for function in functions {
        along.fill(0.0);
        for (row, &value) in table.chunks_exact(columns).zip(function) {
            along.iter_mut().zip(row).for_each(|(sum, entry)| *sum += value as f32 * entry);
        }
        for (row, &value) in out.chunks_exact_mut(columns).zip(function) {
            row.iter_mut().zip(&along).for_each(|(entry, sum)| *entry += value as f32 * sum);
        }
    }
    out
}

/// `table` less the mean of its 97 rows.
pub fn centered(table: &[f32]) -> Vec<f32> {
    let columns = table.len() / P;
    let mut mean = vec![0f64; columns];
    for row in table.chunks_exact(columns) {
        mean.iter_mut().zip(row).for_each(|(sum, value)| *sum += f64::from(*value) / P as f64);
    }
    table.iter().enumerate().map(|(i, value)| value - mean[i % columns] as f32).collect()
}

pub fn power(table: &[f32]) -> f64 {
    table.iter().map(|value| f64::from(*value).powi(2)).sum()
}

/// How a function of a number divides among the frequencies of a basis.
#[derive(Clone, Debug)]
pub struct Spectrum {
    /// The share of each frequency, from 1: of a wave in the centered power over all 97 values, of a character in that over the 96 but 0.
    pub shares: Vec<f64>,
}

impl Spectrum {
    pub fn of(table: &[f32], basis: Basis) -> Self {
        let columns = table.len() / P;
        let total = match basis {
            Basis::Waves => power(&centered(table)),
            Basis::Characters => {
                let mut mean = vec![0f64; columns];
                for row in table.chunks_exact(columns).skip(1) {
                    mean.iter_mut().zip(row).for_each(|(sum, value)| *sum += f64::from(*value) / N as f64);
                }
                power(&table[columns..]) - N as f64 * mean.iter().map(|m| m * m).sum::<f64>()
            }
        };
        let shares = (1..=FREQUENCIES)
            .map(|k| {
                let parts: f64 = functions(basis, k)
                    .iter()
                    .map(|function| {
                        let mut along = vec![0f64; columns];
                        for (row, &value) in table.chunks_exact(columns).zip(function) {
                            along.iter_mut().zip(row).for_each(|(sum, entry)| *sum += value * f64::from(*entry));
                        }
                        along.iter().map(|a| a * a).sum::<f64>()
                    })
                    .sum();
                if total > 0.0 { parts / total } else { 0.0 }
            })
            .collect();
        Spectrum { shares }
    }

    /// The frequencies, the largest share first.
    pub fn order(&self) -> Vec<usize> {
        let mut order: Vec<usize> = (1..=FREQUENCIES).collect();
        order.sort_by(|a, b| self.shares[b - 1].total_cmp(&self.shares[a - 1]));
        order
    }

    /// The fewest frequencies that together hold `share`, the largest first.
    pub fn holding(&self, share: f64) -> Vec<usize> {
        let mut order = self.order();
        let mut sum = 0.0;
        let count = order
            .iter()
            .take_while(|&&k| {
                let before = sum;
                sum += self.shares[k - 1];
                before < share
            })
            .count();
        order.truncate(count);
        order
    }

    pub fn largest(&self) -> (usize, f64) {
        let k = self.order()[0];
        (k, self.shares[k - 1])
    }
}

/// What a set of characters gives a wave when only they are kept: `K(u)`, `ψ_j(x)` becoming `Σ_u K(u) ψ_j(u x)`. The constant,
/// which holds 1/96² of the wave, is not counted as kept.
#[cfg(test)]
pub fn echoes(kept: &[usize]) -> Vec<f64> {
    let log = logs();
    let mut out = vec![0.0; P];
    for (u, value) in out.iter_mut().enumerate().skip(1) {
        for &k in kept {
            let mirrors = if k == N / 2 { 1.0 } else { 2.0 };
            *value += mirrors * (TAU * (k * log[u] % N) as f64 / N as f64).cos() / N as f64;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wave(j: usize, shift: f64) -> Vec<f32> {
        (0..P).map(|v| (TAU * (j * v % P) as f64 / P as f64 + shift).cos() as f32).collect()
    }

    /// A wave is one wave, and flat over the characters: each of 47 pairs holds 97 · 2 / 96² of it, the 48th half as much.
    #[test]
    fn a_wave_is_flat_in_characters() {
        // Both phases, so that even and odd characters are both there.
        let table: Vec<f32> =
            wave(7, 0.3).into_iter().zip(wave(7, 0.3 + TAU / 4.0)).flat_map(|(a, b)| [a, b]).collect();
        let waves = Spectrum::of(&table, Basis::Waves);
        assert_eq!(waves.largest().0, 7);
        assert!((waves.shares[6] - 1.0).abs() < 1e-5 && waves.holding(0.9) == [7]);
        let characters = Spectrum::of(&table, Basis::Characters);
        // Of the power over x ≠ 0 less the mean there.
        for k in 1..48 {
            assert!((characters.shares[k - 1] - 2.0 / 95.0).abs() < 1e-3, "{k}: {}", characters.shares[k - 1]);
        }
        assert!((characters.shares[47] - 1.0 / 95.0).abs() < 1e-3);
        assert_eq!(characters.holding(0.9).len(), 43);
    }

    #[test]
    fn a_character_is_one_character() {
        let log = logs();
        let table: Vec<f32> = (0..P)
            .map(|v| if v == 0 { 0.0 } else { (TAU * (5 * log[v]) as f64 / N as f64 + 1.0).cos() as f32 })
            .collect();
        let characters = Spectrum::of(&table, Basis::Characters);
        assert_eq!(characters.holding(0.99), [5]);
        assert!(Spectrum::of(&table, Basis::Waves).largest().1 < 0.08);
    }

    /// The functions of either basis and the drawn ones are orthonormal.
    #[test]
    fn functions_are_orthonormal() {
        let all: Vec<usize> = (1..=FREQUENCIES).collect();
        for functions in [
            functions_of(Basis::Waves, &all),
            functions_of(Basis::Characters, &all),
            random_functions(48, &mut Random(4)),
        ] {
            for (i, a) in functions.iter().enumerate() {
                assert!(a.iter().sum::<f64>().abs() < 1e-9);
                for (j, b) in functions.iter().enumerate() {
                    let dot: f64 = a.iter().zip(b).map(|(a, b)| a * b).sum();
                    assert!((dot - f64::from(i == j)).abs() < 1e-9);
                }
            }
        }
        assert_eq!((functions_of(Basis::Waves, &all).len(), functions_of(Basis::Characters, &all).len()), (96, 95));
    }

    /// A wave without some of its characters is the sum of its echoes, plus its constant over the numbers but 0.
    #[test]
    fn taking_characters_out_leaves_echoes() {
        let taken = [1, 4, 9, 30, 31, 32, 48];
        let kept: Vec<usize> = (1..=FREQUENCIES).filter(|k| !taken.contains(k)).collect();
        let table = wave(11, 0.7);
        let rest: Vec<f64> =
            projected(&table, &functions_of(Basis::Characters, &kept)).iter().map(|&v| f64::from(v)).collect();
        let weights = echoes(&kept);
        for x in 1..P {
            let echoed: f64 = (1..P).map(|u| weights[u] * f64::from(table[u * x % P])).sum();
            assert!((echoed - rest[x]).abs() < 1e-5, "{x}: {echoed} {}", rest[x]);
        }
        assert!((weights[1] - (2 * kept.len()) as f64 / N as f64).abs() < 1e-12);
    }
}
