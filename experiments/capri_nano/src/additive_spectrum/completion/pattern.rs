//! The eight balancing passes propose a mask. Integer row and column
//! sums and a centered operator norm bound test that proposal.
use super::fixed::{Mass, SCALE, ceiling_root};
use super::{P, Profile};
use crate::Outcome;
use crate::data::Row;

const MASK_SCALE: u128 = 1 << 18;

pub(super) struct Pattern {
    pub(super) left_minimum: u128,
    pub(super) right_minimum: u128,
    pub(super) left_error: u128,
    pub(super) right_error: u128,
    pub(super) training_maximum: u128,
    pub(super) training_mean: u128,
    pub(super) weighted_error: u128,
    pub(super) balance: u128,
    pub(super) mixing: u128,
}

fn balance_mask(training: &[Row]) -> Vec<Mass> {
    let mut matrix = vec![[0.0; P]; P];
    for &[left, right, _] in training {
        matrix[left as usize][right as usize] = 1.0;
    }
    for _ in 0..8 {
        for row in &mut matrix {
            let total: f64 = row.iter().sum();
            for entry in row {
                *entry /= total;
            }
        }
        let totals: Profile = std::array::from_fn(|index| matrix.iter().map(|row| row[index]).sum());
        for row in &mut matrix {
            for (entry, total) in row.iter_mut().zip(&totals) {
                *entry /= total;
            }
        }
    }
    let mut result = vec![[0; P]; P];
    for &[left, right, _] in training {
        let (left, right) = (left as usize, right as usize);
        result[left][right] = ((matrix[left][right] * MASK_SCALE as f64).round() as u128).min(MASK_SCALE);
    }
    result
}

/// For A = 97 D − J, the maximum absolute row sum of (A Aᵀ)²
/// bounds ‖A‖⁴. The row sum in integer units is at most 97⁸ × 2^72
/// since each entry of A is at most 97 × 2^18 in magnitude.
fn mixing(matrix: &[Mass]) -> u128 {
    let centered: Vec<_> =
        matrix.iter().map(|row| row.map(|value| (P as u128 * value) as i128 - MASK_SCALE as i128)).collect();
    let mut gram = vec![[0_i128; P]; P];
    for (index, row) in centered.iter().enumerate() {
        for (other, column) in centered[..=index].iter().enumerate() {
            let dot = row.iter().zip(column).map(|(first, second)| first * second).sum();
            gram[index][other] = dot;
            gram[other][index] = dot;
        }
    }
    let mut sums = [0_u128; P];
    for (index, row) in gram.iter().enumerate() {
        for (other, column) in gram[..=index].iter().enumerate() {
            let dot = row.iter().zip(column).map(|(first, second)| first * second).sum::<i128>();
            sums[index] += dot.unsigned_abs();
            if index != other {
                sums[other] += dot.unsigned_abs();
            }
        }
    }
    let root = ceiling_root(ceiling_root(sums.into_iter().max().unwrap()));
    (root * SCALE).div_ceil(P as u128 * MASK_SCALE)
}

fn maximum_mean(errors: &Mass, counts: &Mass) -> u128 {
    errors.iter().zip(counts).map(|(total, count)| total.div_ceil(*count)).max().unwrap()
}

impl Pattern {
    pub(super) fn measure(training: &[Row], probabilities: &[Mass]) -> Outcome<Self> {
        let mut observed = [0_u128; P];
        let mut left_count = [0; P];
        let mut right_count = [0; P];
        let mut left_wrong = [0; P];
        let mut right_wrong = [0; P];
        let mut training_maximum = 0;
        for &[left, right, answer] in training {
            let (left, right) = (left as usize, right as usize);
            if left >= P || right >= P || answer as usize != (left + right) % P {
                return Err("unexpected training pair or answer for addition".into());
            }
            if observed[left] & (1 << right) != 0 {
                return Err("duplicate entry in training mask".into());
            }
            observed[left] |= 1 << right;
            let wrong = SCALE - probabilities[left * P + right][answer as usize];
            left_count[left] += 1;
            right_count[right] += 1;
            left_wrong[left] += wrong;
            right_wrong[right] += wrong;
            training_maximum = training_maximum.max(wrong);
        }
        let left_minimum = *left_count.iter().min().unwrap();
        let right_minimum = *right_count.iter().min().unwrap();
        if left_minimum == 0 || right_minimum == 0 {
            return Err("the training mask has an empty row or column".into());
        }
        let matrix = balance_mask(training);
        let weighted_error = training
            .iter()
            .map(|&[left, right, answer]| {
                let (left, right) = (left as usize, right as usize);
                matrix[left][right] * (SCALE - probabilities[left * P + right][answer as usize])
            })
            .sum::<u128>()
            .div_ceil(MASK_SCALE);
        let left = matrix.iter().map(|row| row.iter().sum::<u128>()).min().unwrap();
        let right = (0..P).map(|index| matrix.iter().map(|row| row[index]).sum::<u128>()).min().unwrap();
        let average = matrix.iter().flatten().sum::<u128>().div_ceil(P as u128);
        let balance = (left + right).saturating_sub(average) * (SCALE / MASK_SCALE);
        let mixing = mixing(&matrix);
        if balance <= mixing {
            return Err("the centered mask norm leaves no spectral gap".into());
        }
        Ok(Self {
            left_minimum,
            right_minimum,
            left_error: maximum_mean(&left_wrong, &left_count),
            right_error: maximum_mean(&right_wrong, &right_count),
            training_maximum,
            training_mean: left_wrong.iter().sum::<u128>().div_ceil(training.len() as u128),
            weighted_error,
            balance,
            mixing,
        })
    }

    pub(super) fn interaction(&self, nuclear: u128) -> Outcome<u128> {
        let upper = self.balance * nuclear + self.weighted_error * SCALE;
        let baseline = self.balance * P as u128 * SCALE;
        Ok(upper.checked_sub(baseline).ok_or("inconsistent nuclear bound")?.div_ceil(self.balance - self.mixing))
    }

    pub(super) fn bound(&self, interaction: u128) -> u128 {
        self.left_error
            + self.right_error
            + interaction
            + interaction.div_ceil(self.left_minimum.min(self.right_minimum))
    }
}
