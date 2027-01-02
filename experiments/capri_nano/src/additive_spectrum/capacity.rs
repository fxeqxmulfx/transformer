//! Integer lower bounds on training loss when the positive cosine
//! coefficients of the aligned profile occupy only one or two pairs.
//! The mask and the architecture suffice. No learned weights are used.
use super::PAIRS;
use crate::Outcome;
use crate::data::{P, Row, Task};

#[cfg(test)]
mod tests;

type Matrix = [[i64; P]; P];
const SCALE: u128 = 1_000_000_000_000_000_000;

fn gram(matrix: &Matrix) -> Matrix {
    let mut result = [[0; P]; P];
    for (index, row) in matrix.iter().enumerate() {
        for (other, column) in matrix[..=index].iter().enumerate() {
            let product = row.iter().zip(column).map(|(left, right)| left * right).sum();
            result[index][other] = product;
            result[other][index] = product;
        }
    }
    result
}

/// For a signed mask M, the sixteenth power of its largest singular
/// value is bounded by trace((M Mᵀ)^8). Entries before squaring are at
/// most 97^7 in magnitude and the trace is at most 97^16.
fn moment(mask: &Matrix) -> u128 {
    let fourth = gram(&gram(&gram(mask)));
    fourth.iter().flatten().map(|&entry| u128::from(entry.unsigned_abs()).pow(2)).sum()
}

fn twice_norm_upper(moment: u128) -> u128 {
    (0..=2 * P as u128).find(|value| value.pow(16) >= moment << 16).unwrap()
}

struct Bound {
    sum_squares: u128,
    left_moment: u128,
    right_moment: u128,
    mass_tenths: u128,
}

fn bound(training: &[Row]) -> Bound {
    let count = training.len() as u128;
    assert_eq!(count, (P * P / 2) as u128);
    let mut left_mask = [[-1; P]; P];
    let mut right_mask = [[-1; P]; P];
    let mut frequency = [0_u128; P];
    for &[left, right, answer] in training {
        left_mask[answer as usize][left as usize] = 1;
        right_mask[answer as usize][right as usize] = 1;
        frequency[answer as usize] += 1;
    }
    let sum_squares: u128 = frequency.iter().map(|amount| amount * amount).sum();
    let left_moment = moment(&left_mask);
    let right_moment = moment(&right_mask);
    let twice_norm_sum = twice_norm_upper(left_moment) + twice_norm_upper(right_moment);
    let square = P as u128 * sum_squares;
    let root = square.isqrt();
    let ceiling = root + u128::from(root * root < square);
    // The input term uses √2 ≤ 99/70, the four residual writes use the
    // sum count above. Round the final upper bound up to the next tenth.
    let numerator = 64 * 70 * ceiling + 4 * 99 * P as u128 * twice_norm_sum;
    let mass_tenths = (10 * numerator).div_ceil(70 * count);
    Bound { sum_squares, left_moment, right_moment, mass_tenths }
}

fn square_distance(residue: usize) -> usize {
    let positive = residue % P;
    positive.min(P - positive).pow(2)
}

/// Multiply the offsets by the first nonzero frequency, so its index
/// becomes one. Negating the remaining frequency leaves cosines fixed.
fn rivals(ratio: usize) -> Option<(usize, usize, usize)> {
    for first in 1..=PAIRS {
        for second in first + 1..=PAIRS {
            for weight in 5..=20 {
                let cost = |frequency: usize| {
                    weight * square_distance(frequency * first) + (25 - weight) * square_distance(frequency * second)
                };
                if cost(1) <= 25 * 53 && cost(ratio) <= 25 * 53 {
                    return Some((first, second, weight));
                }
            }
        }
    }
    None
}

/// A lower bound on exp(-numerator / denominator), scaled by SCALE.
/// Repeatedly square a nonnegative lower bound on exp(-x / 2^18).
fn exponential_lower(numerator: u128, denominator: u128) -> u128 {
    let mut value = SCALE.saturating_sub((numerator * SCALE).div_ceil(denominator << 18));
    for _ in 0..18 {
        value = value * value / SCALE;
    }
    value
}

/// Bound log(1 + extra) from below by 2 extra / (2 + extra).
fn loss_lower(mass_tenths: u128, pairs: usize) -> u128 {
    let (distance, multiplicity) = match pairs {
        1 => (1, 4),
        2 => (53, 5),
        _ => unreachable!(),
    };
    let extra = multiplicity * exponential_lower(21 * distance * mass_tenths, 100_000) / 2;
    2 * extra * SCALE / (2 * SCALE + extra)
}

pub(super) fn report(seeds: &[u32]) -> Outcome {
    for ratio in 2..=PAIRS {
        rivals(ratio).ok_or_else(|| format!("no rival witness for frequency ratio {ratio}"))?;
    }
    println!("seed,sum_squares,left_moment,right_moment,mass_tenths,one_pair_loss_lower,two_pair_loss_lower");
    for &seed in seeds {
        let (training, _) = Task::Addition.split(seed);
        let Bound { sum_squares, left_moment, right_moment, mass_tenths } = bound(&training);
        let single = loss_lower(mass_tenths, 1);
        let double = loss_lower(mass_tenths, 2);
        println!("{seed},{sum_squares},{left_moment},{right_moment},{mass_tenths},0.{single:018},0.{double:018}");
    }
    Ok(())
}
