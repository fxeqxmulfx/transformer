//! A unitary row rotation preserves the nuclear norm. The sum of
//! the row lengths bounds it from above after any number of rotations.
use super::super::characters::Coefficient;
use super::fixed::{self, Characters, Coordinate, Mass, Matrix, SCALE};
use super::{P, PAIRS};
use crate::Outcome;

type Row = [Coefficient; P];

fn squared_norm(row: &Row) -> f64 {
    row.iter().map(|value| value.real * value.real + value.imaginary * value.imaginary).sum()
}

/// First rotate the second phase to make the inner product real.
/// The real plane rotation then diagonalizes this two-row Gram matrix.
fn rotate(
    first: &mut Row,
    second: &mut Row,
    left_transform: &mut Row,
    right_transform: &mut Row,
    first_power: f64,
    second_power: f64,
) -> bool {
    let mut real = 0.0;
    let mut imaginary = 0.0;
    for (left, right) in first.iter().zip(second.iter()) {
        real += left.real * right.real + left.imaginary * right.imaginary;
        imaginary += left.real * right.imaginary - left.imaginary * right.real;
    }
    let magnitude = (real * real + imaginary * imaginary).sqrt();
    if magnitude <= 1e-12 * (first_power * second_power).sqrt() {
        return false;
    }
    let difference = first_power - second_power;
    let tangent = (2.0 * magnitude
        / (difference.abs() + (difference * difference + 4.0 * magnitude * magnitude).sqrt()))
    .copysign(difference);
    let cosine = (1.0 + tangent * tangent).sqrt().recip();
    let sine = tangent * cosine;
    let horizontal = real / magnitude;
    let vertical = imaginary / magnitude;
    for (left, right) in first.iter_mut().chain(left_transform).zip(second.iter_mut().chain(right_transform)) {
        let aligned_real = horizontal * right.real + vertical * right.imaginary;
        let aligned_imaginary = horizontal * right.imaginary - vertical * right.real;
        right.real = cosine * aligned_real - sine * left.real;
        right.imaginary = cosine * aligned_imaginary - sine * left.imaginary;
        left.real = cosine * left.real + sine * aligned_real;
        left.imaginary = cosine * left.imaginary + sine * aligned_imaginary;
    }
    true
}

fn rotate_rows(matrix: &mut [Row]) -> Outcome<(f64, Matrix)> {
    let mut transform = vec![[Coefficient::default(); P]; P];
    for (index, row) in transform.iter_mut().enumerate() {
        row[index].real = 1.0;
    }
    let mut powers: Vec<_> = matrix.iter().map(squared_norm).collect();
    let before = powers.iter().sum::<f64>();
    let mut upper = powers.iter().map(|square| square.sqrt()).sum::<f64>();
    for _ in 0..12 {
        for first in 0..P {
            let (prefix, suffix) = matrix.split_at_mut(first + 1);
            let (left, right) = transform.split_at_mut(first + 1);
            for (second, (row, change)) in (first + 1..P).zip(suffix.iter_mut().zip(right)) {
                if rotate(&mut prefix[first], row, &mut left[first], change, powers[first], powers[second]) {
                    powers[first] = squared_norm(&prefix[first]);
                    powers[second] = squared_norm(row);
                }
            }
        }
        let next: f64 = powers.iter().map(|power| power.sqrt()).sum();
        let after = powers.iter().sum::<f64>();
        if !next.is_finite() || (after - before).abs() > 1e-11 * before || next > upper + 1e-10 {
            return Err("unitary rotation changed energy or increased the row bound".into());
        }
        let improvement = upper - next;
        upper = next;
        if improvement < 1e-10 {
            break;
        }
    }
    let mut result = vec![[Coordinate::default(); P]; P];
    for (value, entry) in result.iter_mut().flatten().zip(transform.iter().flatten()) {
        *value = Coordinate::propose(entry.real, entry.imaginary)?;
    }
    Ok((upper, result))
}

/// Only model probabilities in the original class order enter this
/// statistic. Opposite frequencies have the same singular values.
pub(super) fn character_bounds(probabilities: &[Mass]) -> Outcome<([u128; PAIRS], u128)> {
    let characters = Characters::propose()?;
    let mut bounds = [0; PAIRS];
    let mut matrix = vec![[Coefficient::default(); P]; P];
    for (index, upper) in bounds.iter_mut().enumerate() {
        let exact = characters.matrix(probabilities, index + 1);
        for (value, entry) in matrix.iter_mut().flatten().zip(exact.iter().flatten()) {
            value.real = entry.real as f64 / (SCALE * SCALE) as f64;
            value.imaginary = entry.imaginary as f64 / (SCALE * SCALE) as f64;
        }
        let (_, transform) = rotate_rows(&mut matrix)?;
        // A sum of one rank-one matrix per entry also bounds the norm.
        *upper = fixed::nuclear_upper(&exact, &transform)?.min((P * P) as u128 * SCALE);
    }
    Ok((bounds, characters.error))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complex_rank_one_and_unitary_matrices_have_known_nuclear_norms() -> Outcome {
        let mut matrix = vec![[Coefficient::default(); P]; P];
        for (index, row) in matrix.iter_mut().enumerate() {
            row[index].imaginary = 1.0;
        }
        assert_eq!(rotate_rows(&mut matrix)?.0, P as f64);
        for (left, row) in matrix.iter_mut().enumerate() {
            for (right, coefficient) in row.iter_mut().enumerate() {
                let angle = std::f64::consts::TAU * ((2 * left + 5 * right) % P) as f64 / P as f64;
                (coefficient.imaginary, coefficient.real) = angle.sin_cos();
            }
        }
        assert!((rotate_rows(&mut matrix)?.0 - P as f64).abs() < 1e-10);
        for (left, row) in matrix.iter_mut().enumerate() {
            for (right, coefficient) in row.iter_mut().enumerate() {
                let angle = std::f64::consts::TAU * ((left * right) % P) as f64 / P as f64;
                (coefficient.imaginary, coefficient.real) = angle.sin_cos();
            }
        }
        assert!((rotate_rows(&mut matrix)?.0 - (P as f64).powf(1.5)).abs() < 1e-9);
        Ok(())
    }
}
