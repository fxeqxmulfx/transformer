//! The few pieces of linear algebra of the search: dot products and Cholesky factors of small matrices.

const LANES: usize = 8;

pub fn dot(left: &[f64], right: &[f64]) -> f64 {
    let (left_chunks, left_rest) = left.as_chunks::<LANES>();
    let (right_chunks, right_rest) = right.as_chunks::<LANES>();
    let mut lanes = [0.0; LANES];
    for (first, second) in left_chunks.iter().zip(right_chunks) {
        for lane in 0..LANES {
            lanes[lane] += first[lane] * second[lane];
        }
    }
    let rest: f64 = left_rest.iter().zip(right_rest).map(|(first, second)| first * second).sum();
    lanes.iter().sum::<f64>() + rest
}

/// `target += factor * source`.
pub fn add_scaled(factor: f64, source: &[f64], target: &mut [f64]) {
    for (entry, change) in target.iter_mut().zip(source) {
        *entry += factor * change;
    }
}

pub fn norm(vector: &[f64]) -> f64 {
    dot(vector, vector).sqrt()
}

/// The lower factor of a positive definite matrix, row by row, in place; what is above the diagonal is not read.
pub fn cholesky(matrix: &mut [f64], width: usize) {
    for row in 0..width {
        for column in 0..=row {
            let done =
                dot(&matrix[row * width..row * width + column], &matrix[column * width..column * width + column]);
            let rest = matrix[row * width + column] - done;
            matrix[row * width + column] =
                if row == column { rest.sqrt() } else { rest / matrix[column * width + column] };
        }
    }
}

/// Solves `lower * solution = vector` in place.
pub fn solve_lower(lower: &[f64], width: usize, vector: &mut [f64]) {
    for row in 0..width {
        let done = dot(&lower[row * width..row * width + row], &vector[..row]);
        vector[row] = (vector[row] - done) / lower[row * width + row];
    }
}

/// Solves `transpose(lower) * solution = vector` in place.
pub fn solve_upper(lower: &[f64], width: usize, vector: &mut [f64]) {
    for row in (0..width).rev() {
        vector[row] /= lower[row * width + row];
        let value = vector[row];
        add_scaled(-value, &lower[row * width..row * width + row], &mut vector[..row]);
    }
}

/// The inverse of a square matrix, by elimination with pivots.
pub fn inverse(matrix: &[f64], width: usize) -> Vec<f64> {
    let mut left = matrix.to_vec();
    let mut right = vec![0.0; width * width];
    (0..width).for_each(|unit| right[unit * width + unit] = 1.0);
    for column in 0..width {
        let largest = (column..width)
            .max_by(|first, second| left[first * width + column].abs().total_cmp(&left[second * width + column].abs()));
        let pivot = largest.expect("a column has a row left");
        for table in [&mut left, &mut right] {
            for place in 0..width {
                table.swap(pivot * width + place, column * width + place);
            }
        }
        let scale = 1.0 / left[column * width + column];
        for table in [&mut left, &mut right] {
            table[column * width..(column + 1) * width].iter_mut().for_each(|entry| *entry *= scale);
        }
        for row in (0..width).filter(|row| *row != column) {
            let factor = left[row * width + column];
            for table in [&mut left, &mut right] {
                let source = table[column * width..(column + 1) * width].to_vec();
                add_scaled(-factor, &source, &mut table[row * width..(row + 1) * width]);
            }
        }
    }
    right
}

/// The eigenvalues of a symmetric matrix, by the rotations of Jacobi.
pub fn eigenvalues(mut matrix: Vec<f64>, width: usize) -> Vec<f64> {
    for _ in 0..30 {
        for first in 0..width {
            for second in first + 1..width {
                let beside = matrix[first * width + second];
                if beside == 0.0 {
                    continue;
                }
                let spread = matrix[second * width + second] - matrix[first * width + first];
                let (sine, cosine) = (0.5 * (2.0 * beside).atan2(spread)).sin_cos();
                for place in 0..width {
                    let (left, right) = (matrix[place * width + first], matrix[place * width + second]);
                    matrix[place * width + first] = cosine * left - sine * right;
                    matrix[place * width + second] = sine * left + cosine * right;
                }
                for place in 0..width {
                    let (left, right) = (matrix[first * width + place], matrix[second * width + place]);
                    matrix[first * width + place] = cosine * left - sine * right;
                    matrix[second * width + place] = sine * left + cosine * right;
                }
            }
        }
    }
    (0..width).map(|place| matrix[place * width + place]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_factor_solves_the_system() {
        let mut lower = vec![4.0, 0.0, 0.0, 1.0, 3.0, 0.0, 0.5, -1.0, 2.0];
        cholesky(&mut lower, 3);
        let mut solution = vec![1.0, 2.0, 3.0];
        solve_lower(&lower, 3, &mut solution);
        solve_upper(&lower, 3, &mut solution);
        let matrix = [[4.0, 1.0, 0.5], [1.0, 3.0, -1.0], [0.5, -1.0, 2.0]];
        for (row, wanted) in matrix.iter().zip([1.0, 2.0, 3.0]) {
            assert!((dot(row, &solution) - wanted).abs() < 1e-12);
        }
    }

    #[test]
    fn an_inverse_times_its_matrix_is_one() {
        let matrix = [0.0, 2.0, 1.0, 1.0, 1.0, 0.0, 3.0, 0.0, 1.0];
        let inverse = inverse(&matrix, 3);
        for row in 0..3 {
            for column in 0..3 {
                let entry: f64 = (0..3).map(|unit| matrix[row * 3 + unit] * inverse[unit * 3 + column]).sum();
                assert!((entry - (row == column) as usize as f64).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn the_eigenvalues_have_the_trace_and_the_determinant() {
        let values = eigenvalues(vec![2.0, 1.0, 0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 2.0], 3);
        assert!((values.iter().sum::<f64>() - 6.0).abs() < 1e-12);
        assert!((values.iter().product::<f64>() - 4.0).abs() < 1e-12);
    }
}
