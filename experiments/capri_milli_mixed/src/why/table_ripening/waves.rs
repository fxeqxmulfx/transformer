//! The Fourier transform on the group `(Z/97)³` of a function of `x`, `c` and the candidate `q`, and on
//! `(Z/97)ˣ × (Z/97)²`, its rows by the Dirichlet characters of `x`.

use crate::model::P;
use crate::spectral::{ORDER, over_values};
use std::f64::consts::TAU;

/// The numbers of a function of three residues, or of its waves: the last residue goes fastest.
pub(super) const CELLS: usize = P * P * P;

/// The coefficients of the waves `e^(2πi (j x + k c + l q) / 97)`, over `√97³`, so that the squares keep their sum.
#[derive(Clone)]
pub(super) struct Waves {
    pub(super) real: Vec<f64>,
    pub(super) imaginary: Vec<f64>,
}

/// The transform along the first of three residues, which then comes last: three of them restore the order.
fn turned(values: &Waves, sign: f64) -> Waves {
    let root = (P as f64).sqrt();
    let circle: Vec<(f64, f64)> = (0..P).map(|step| (TAU * step as f64 / P as f64).sin_cos()).collect();
    let lines = over_values(|frequency| {
        let (mut real, mut imaginary) = (vec![0.0; P * P], vec![0.0; P * P]);
        for value in 0..P {
            let (sine, cosine) = circle[frequency * value % P];
            let (sine, cosine) = (sign * sine / root, cosine / root);
            let from = value * P * P..(value + 1) * P * P;
            let (first, second) = (&values.real[from.clone()], &values.imaginary[from]);
            for ((real, imaginary), (a, b)) in real.iter_mut().zip(&mut imaginary).zip(first.iter().zip(second)) {
                *real += a * cosine - b * sine;
                *imaginary += a * sine + b * cosine;
            }
        }
        (real, imaginary)
    });
    let mut out = Waves { real: vec![0.0; CELLS], imaginary: vec![0.0; CELLS] };
    for (frequency, (real, imaginary)) in lines.iter().enumerate() {
        for rest in 0..P * P {
            out.real[rest * P + frequency] = real[rest];
            out.imaginary[rest * P + frequency] = imaginary[rest];
        }
    }
    out
}

impl Waves {
    pub(super) fn of(field: &[f32]) -> Self {
        let start = Waves { real: field.iter().map(|&value| f64::from(value)).collect(), imaginary: vec![0.0; CELLS] };
        (0..3).fold(start, |values, _| turned(&values, -1.0))
    }

    /// The function of these waves; what is not real of it is dropped.
    pub(super) fn field(&self) -> Vec<f32> {
        let back = (0..3).fold(self.clone(), |values, _| turned(&values, 1.0));
        back.real.iter().map(|&value| value as f32).collect()
    }

    /// The square of each coefficient.
    pub(super) fn powers(&self) -> Vec<f64> {
        self.real.iter().zip(&self.imaginary).map(|(a, b)| a * a + b * b).collect()
    }

    /// These waves with each times `gain(j, k, l)`, which has to be the same for a wave and its mirror.
    pub(super) fn scaled(&self, gain: impl Fn(usize, usize, usize) -> f64 + Sync) -> Waves {
        let parts = over_values(|j| {
            let range = j * P * P..(j + 1) * P * P;
            let gains: Vec<f64> = (0..P * P).map(|at| gain(j, at / P, at % P)).collect();
            let times =
                |values: &[f64]| values.iter().zip(&gains).map(|(value, gain)| value * gain).collect::<Vec<_>>();
            (times(&self.real[range.clone()]), times(&self.imaginary[range]))
        });
        let (real, imaginary): (Vec<_>, Vec<_>) = parts.into_iter().unzip();
        Waves { real: real.concat(), imaginary: imaginary.concat() }
    }
}

/// The frequency without its sign: 0 to 48.
pub(super) fn folded(frequency: usize) -> usize {
    frequency.min(P - frequency)
}

/// Whether the wave `(j, k, l)` belongs to the table of the pairs: it is a function of no two of `x`, `c`, `q`, their sums
/// and their differences (`spectral.rs`).
pub(super) fn of_table(j: usize, k: usize, l: usize) -> bool {
    l != 0 && j != 0 && k != 0 && j != k && (l + k) % P != 0 && (l + j) % P != 0
}

/// The power of each frequency 0 to 48 along `x`, `c` and `q`, over all.
pub(super) fn along(powers: &[f64]) -> [Vec<f64>; 3] {
    let mut out = [vec![0.0; P / 2 + 1], vec![0.0; P / 2 + 1], vec![0.0; P / 2 + 1]];
    for (at, power) in powers.iter().enumerate() {
        for (axis, frequency) in [at / (P * P), at / P % P, at % P].into_iter().enumerate() {
            out[axis][folded(frequency)] += power;
        }
    }
    let total: f64 = powers.iter().sum::<f64>().max(f64::MIN_POSITIVE);
    out.iter_mut().flatten().for_each(|sum| *sum /= total);
    out
}

/// How alike a function of these powers is to itself moved by `d` along the three shifts that keep `q − x − c`: `(x + d, c − d, q)`, `(x + d, c, q + d)` and
/// `(x, c + d, q + d)`: of each the correlation of the largest size over `d ≠ 0`.
pub(super) fn moved_alike(powers: &[f64]) -> [f64; 3] {
    let mut sums = [vec![0.0; P], vec![0.0; P], vec![0.0; P]];
    for (at, power) in powers.iter().enumerate() {
        let (j, k, l) = (at / (P * P), at / P % P, at % P);
        for (sum, frequency) in sums.iter_mut().zip([(j + P - k) % P, (j + l) % P, (k + l) % P]) {
            sum[frequency] += power;
        }
    }
    let total: f64 = powers.iter().sum::<f64>().max(f64::MIN_POSITIVE);
    sums.map(|sum| {
        let of = |d: usize| {
            sum.iter().enumerate().map(|(m, power)| power * (TAU * (m * d % P) as f64 / P as f64).cos()).sum::<f64>()
                / total
        };
        (1..P).map(of).fold(0.0, |most: f64, one| if one.abs() > most.abs() { one } else { most })
    })
}

/// The power of each Dirichlet character 0 to 48 of `x ≠ 0`, with its mirror, over that of all of them.
pub(super) fn by_characters(field: &[f32], log: &[usize]) -> Vec<f64> {
    let circle: Vec<(f64, f64)> = (0..ORDER).map(|step| (TAU * step as f64 / ORDER as f64).sin_cos()).collect();
    let mut powers: Vec<f64> = over_values(|frequency| {
        if frequency > ORDER / 2 {
            return 0.0;
        }
        let (mut real, mut imaginary) = (vec![0.0f64; P * P], vec![0.0f64; P * P]);
        for x in 1..P {
            let (sine, cosine) = circle[frequency * log[x] % ORDER];
            let row = &field[x * P * P..(x + 1) * P * P];
            for ((real, imaginary), &value) in real.iter_mut().zip(&mut imaginary).zip(row) {
                *real += f64::from(value) * cosine;
                *imaginary += f64::from(value) * sine;
            }
        }
        let mirrors = if frequency == 0 || frequency == ORDER / 2 { 1.0 } else { 2.0 };
        mirrors * real.iter().chain(&imaginary).map(|value| value * value).sum::<f64>()
    });
    powers.truncate(ORDER / 2 + 1);
    let total: f64 = powers.iter().sum::<f64>().max(f64::MIN_POSITIVE);
    powers.iter().map(|power| power / total).collect()
}

/// `field` with the Dirichlet character `f` of `x ≠ 0`, 0 to 48 with its mirror, times `gains[f]`; its values at `x = 0` stay.
pub(super) fn with_characters(field: &[f32], gains: &[f64], log: &[usize]) -> Vec<f32> {
    // The kernel of the multiplicative convolution, by the difference of the logarithms.
    let kernel: Vec<f32> = (0..ORDER)
        .map(|step| {
            let wave = |(frequency, gain): (usize, &f64)| {
                let mirrors = if frequency == 0 || frequency == ORDER / 2 { 1.0 } else { 2.0 };
                mirrors * gain * (TAU * (frequency * step % ORDER) as f64 / ORDER as f64).cos()
            };
            (gains.iter().enumerate().map(wave).sum::<f64>() / ORDER as f64) as f32
        })
        .collect();
    let rows = over_values(|x| {
        if x == 0 {
            return field[..P * P].to_vec();
        }
        let mut out = vec![0f32; P * P];
        for other in 1..P {
            let weight = kernel[(log[x] + ORDER - log[other]) % ORDER];
            out.iter_mut().zip(&field[other * P * P..][..P * P]).for_each(|(sum, value)| *sum += weight * value);
        }
        out
    });
    rows.concat()
}

/// `1 / Σ p²`: how many frequencies share the power, all alike.
pub(super) fn participation(shares: &[f64]) -> f64 {
    let total: f64 = shares.iter().sum();
    total * total / shares.iter().map(|share| share * share).sum::<f64>().max(f64::MIN_POSITIVE)
}

/// How many directions share the squares of `field` as a matrix of 97 rows, one for each value of the residue `axis`:
/// `(tr G)² / tr G²`, `G` the products of the rows.
pub(super) fn rank(field: &[f32], axis: usize) -> f64 {
    let row = |value: usize| -> Vec<f32> {
        (0..P * P)
            .map(|rest| match axis {
                0 => field[value * P * P + rest],
                1 => field[(rest / P * P + value) * P + rest % P],
                _ => field[rest * P + value],
            })
            .collect()
    };
    let rows = over_values(row);
    let products = over_values(|one| {
        let inner = |other: &Vec<f32>| rows[one].iter().zip(other).map(|(a, b)| f64::from(a * b)).sum::<f64>();
        rows.iter().map(inner).collect::<Vec<_>>()
    });
    let trace: f64 = (0..P).map(|value| products[value][value]).sum();
    trace * trace / products.iter().flatten().map(|value| value * value).sum::<f64>().max(f64::MIN_POSITIVE)
}

/// The power of the waves `e^(2πi (j x + k c) / 97)` of functions of `x` and `c`, `channels` of them side by side, by `j`, `k` and the
/// channel, over `97²`.
pub(super) fn of_pairs(values: &[f32], channels: usize) -> Vec<f32> {
    let circle: Vec<(f32, f32)> = (0..P)
        .map(|step| ((TAU * step as f64 / P as f64).sin() as f32, (TAU * step as f64 / P as f64).cos() as f32))
        .collect();
    let line = P * channels;
    let rows = over_values(|j| {
        let (mut real, mut imaginary) = (vec![0f32; line], vec![0f32; line]);
        for x in 0..P {
            let (sine, cosine) = circle[j * x % P];
            for ((real, imaginary), value) in real.iter_mut().zip(&mut imaginary).zip(&values[x * line..][..line]) {
                *real += cosine * value;
                *imaginary -= sine * value;
            }
        }
        let mut powers = Vec::with_capacity(line);
        for k in 0..P {
            let (mut first, mut second) = (vec![0f32; channels], vec![0f32; channels]);
            for c in 0..P {
                let (sine, cosine) = circle[k * c % P];
                let (a, b) = (&real[c * channels..][..channels], &imaginary[c * channels..][..channels]);
                for ((first, second), (a, b)) in first.iter_mut().zip(&mut second).zip(a.iter().zip(b)) {
                    *first += a * cosine + b * sine;
                    *second += b * cosine - a * sine;
                }
            }
            powers.extend(first.iter().zip(&second).map(|(a, b)| (a * a + b * b) / (P * P) as f32));
        }
        powers
    });
    rows.concat()
}

/// The cosine of two fields.
pub(super) fn cosine(one: &[f32], other: &[f32]) -> f64 {
    let inner = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum::<f64>();
    inner(one, other) / (inner(one, one) * inner(other, other)).sqrt().max(f64::MIN_POSITIVE)
}

pub(super) fn root_mean_square(field: &[f32]) -> f64 {
    (field.iter().map(|&value| f64::from(value).powi(2)).sum::<f64>() / field.len() as f64).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::logs;
    use crate::data::Random;

    fn noise(seed: u64) -> Vec<f32> {
        Random(seed).normals(CELLS, 1.0)
    }

    /// One wave has all its power at its frequency and the mirror, and the way back gives the field.
    #[test]
    fn a_wave_is_at_its_frequency() {
        let (j, k, l) = (3, 90, 41);
        let wave =
            |at: usize| (TAU * (j * (at / (P * P)) + k * (at / P % P) + l * (at % P)) as f64 / P as f64 + 0.4).cos();
        let field: Vec<f32> = (0..CELLS).map(|at| wave(at) as f32).collect();
        let powers = Waves::of(&field).powers();
        let total: f64 = powers.iter().sum();
        assert!((total / (CELLS as f64 / 2.0) - 1.0).abs() < 1e-6);
        for (a, b, c) in [(j, k, l), (P - j, P - k, P - l)] {
            assert!((powers[(a * P + b) * P + c] / total - 0.5).abs() < 1e-6);
        }
        let axes = along(&powers);
        assert!((axes[0][3] - 1.0).abs() < 1e-6 && (axes[1][7] - 1.0).abs() < 1e-6 && (axes[2][41] - 1.0).abs() < 1e-6);
        // A wave of `x + c` and another frequency of `q` stays when `x` gives to `c`.
        let field: Vec<f32> = (0..CELLS)
            .map(|at| (TAU * (5 * (at / (P * P) + at / P % P) + 8 * (at % P)) as f64 / P as f64).cos() as f32)
            .collect();
        let alike = moved_alike(&Waves::of(&field).powers());
        assert!((alike[0] - 1.0).abs() < 1e-6 && (alike[1].abs() - 1.0).abs() < 1e-2);
        let field = noise(1);
        assert!(Waves::of(&field).field().iter().zip(&field).all(|(a, b)| (a - b).abs() < 1e-5));
    }

    /// A wave of `x` and `c` in one channel beside noise in another, and the squares keep their sum.
    #[test]
    fn a_wave_of_a_pair_is_at_its_frequencies() {
        let noise = Random(4).normals(P * P, 1.0);
        let wave = |x: usize, c: usize| (TAU * (8 * x + 60 * c) as f64 / P as f64 + 1.0).cos() as f32;
        let values: Vec<f32> = (0..P * P).flat_map(|pair| [wave(pair / P, pair % P), noise[pair]]).collect();
        let powers = of_pairs(&values, 2);
        let sums =
            [0, 1].map(|channel| powers.iter().skip(channel).step_by(2).map(|&power| f64::from(power)).sum::<f64>());
        assert!((sums[0] - (P * P) as f64 / 2.0).abs() < 1.0);
        assert!((f64::from(powers[(8 * P + 60) * 2]) / sums[0] - 0.5).abs() < 1e-3);
        let squares: f64 = noise.iter().map(|&value| f64::from(value).powi(2)).sum();
        assert!((sums[1] / squares - 1.0).abs() < 1e-3);
    }

    /// A character of `x` has its power at itself, and an even character's rows are one direction.
    #[test]
    fn a_character_is_at_its_frequency() {
        let log = logs();
        let field: Vec<f32> = (0..CELLS)
            .map(|at| {
                let (x, q) = (at / (P * P), at % P);
                if x == 0 { 0.0 } else { ((TAU * (7 * log[x]) as f64 / ORDER as f64).cos() * (q as f64 - 48.0)) as f32 }
            })
            .collect();
        let mut gains = vec![1.0; ORDER / 2 + 1];
        gains[7] = 0.5;
        assert!(with_characters(&field, &gains, &log).iter().zip(&field).all(|(a, b)| (a - 0.5 * b).abs() < 1e-3));
        let other = noise(6);
        gains[7] = 1.0;
        assert!(with_characters(&other, &gains, &log).iter().zip(&other).all(|(a, b)| (a - b).abs() < 1e-4));
        let shares = by_characters(&field, &log);
        assert!((shares[7] - 1.0).abs() < 1e-6);
        assert!((participation(&shares) - 1.0).abs() < 1e-6);
        assert!((rank(&field, 0) - 1.0).abs() < 1e-4 && (rank(&field, 2) - 1.0).abs() < 1e-4);
        // Noise fills all 97 directions but for the spread of its Gram matrix, by about 97² / 9409 of them.
        assert!((rank(&noise(3), 1) - P as f64 / (1.0 + 1.0 / P as f64)).abs() < 1.0);
    }
}
