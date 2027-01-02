//! A fixed representability witness for the original tied architecture.
//! This module has no training entry point and never initializes an optimizer.
use super::WIDTH;
use crate::data::{BATCH, P, Row};
use crate::model::{EPS, Model, Q, VersionTwo, gap, scalar::reference};
use std::f64::consts::{SQRT_2, TAU};

const FIRST_SCALE: f64 = 0.04;
type Matrix = [[f64; WIDTH]; WIDTH];

fn point(token: usize, frequency: usize) -> [f64; 2] {
    let angle = TAU * ((frequency * token) % P) as f64 / P as f64;
    [angle.cos(), angle.sin()]
}

/// The first write stores four products and a copy of the left point.
/// Coordinates 0 through 7 contain the signed input before this write.
fn products() -> Matrix {
    let mut matrix = [[0.0; WIDTH]; WIDTH];
    let multiplier = FIRST_SCALE / (4.0 * SQRT_2 * (1.0 - EPS).sqrt());
    let mut connect = |source: usize, target: usize, sign: f64| {
        matrix[source][target] += sign * multiplier;
        matrix[source + 2][target] -= sign * multiplier;
    };
    for left in 0..2 {
        for right in 0..2 {
            let base = 8 + 4 * (2 * left + right);
            for (offset, signs) in [(1.0, 1.0), (-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0)].into_iter().enumerate() {
                connect(4 * left, base + offset, signs.0);
                connect(4 * right + 1, base + offset, signs.1);
            }
        }
        connect(4 * left, 24 + 2 * left, 1.0);
        connect(4 * left, 25 + 2 * left, -1.0);
    }
    matrix
}

/// The last three blocks all read the same untouched first-write channels.
/// The sum coordinates at 28 through 31 stabilize the RMS denominator.
fn correction() -> Matrix {
    let mut matrix = [[0.0; WIDTH]; WIDTH];
    let denominator = (EPS + 9.0 * FIRST_SCALE.powi(2) / 64.0).sqrt();
    let scale = (128.0 * EPS).sqrt();
    let product = scale * denominator / FIRST_SCALE.powi(2);
    let copy = 2.0 * scale * denominator / FIRST_SCALE;
    for (source, column) in matrix.iter_mut().enumerate().take(28).skip(8) {
        let (axis, output, auxiliary) = if source < 24 {
            let pair = (source - 8) / 4;
            let sign = if source % 4 < 2 { 1.0 } else { -1.0 };
            let coefficient = (if pair == 3 { -sign } else { sign }) * product;
            (usize::from(pair == 1 || pair == 2), coefficient, coefficient)
        } else {
            let coefficient = if source.is_multiple_of(2) { copy } else { -copy };
            ((source - 24) / 2, -coefficient, coefficient)
        };
        column[4 * axis] = output;
        column[4 * axis + 2] = -output;
        column[28 + 2 * axis] = auxiliary;
        column[29 + 2 * axis] = -auxiliary;
    }
    matrix
}

fn weights(frequency: usize) -> Vec<f64> {
    let mut raw = vec![0.0; P * WIDTH];
    for (token, row) in raw.as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
        for (axis, value) in point(token, frequency).into_iter().enumerate() {
            row[4 * axis] = 4.0 * (1.0 - EPS).sqrt() * value;
            row[4 * axis + 2] = -row[4 * axis];
        }
    }
    let later = correction();
    for matrix in [products(), later, later, later] {
        for column in matrix {
            let squared: f64 = column.iter().map(|value| value * value).sum();
            assert!(squared < 0.7_f64.powi(2));
            let inverse = (EPS / (1.0 - squared)).sqrt();
            raw.extend(column.map(|value| inverse * value));
        }
    }
    raw
}

#[test]
fn one_character_solves_every_sum_with_the_actual_four_residual_blocks() {
    let model = Model::new(WIDTH, 4);
    let mut rows: Vec<Row> = (0..P)
        .flat_map(|left| (0..P).map(move |right| [left as u32, right as u32, ((left + right) % P) as u32]))
        .collect();
    rows.resize(rows.len().next_multiple_of(4), rows[0]);
    let mut overall_margin = f64::INFINITY;
    let mut overall_error = 0.0_f64;
    for frequency in 1..P {
        let raw = weights(frequency);
        assert_eq!(raw.len(), model.size());
        let mut scratch = model.scratch();
        let mut version = VersionTwo::new(&model, raw.len());
        version.prepare(&raw, WIDTH);
        let mut minimum = f64::INFINITY;
        let mut maximum = 0.0_f64;
        for batch in rows.chunks(BATCH) {
            version.forward(&model, batch, &mut scratch);
            for (position, &row) in batch.iter().enumerate() {
                let answer = row[2] as usize;
                let hidden = &scratch.h[position * WIDTH..][..WIDTH];
                let target = point(answer, frequency);
                let squared: f64 = target
                    .iter()
                    .enumerate()
                    .map(|(axis, value)| {
                        let projected = (hidden[4 * axis] - hidden[4 * axis + 2]) / (4.0 * SQRT_2);
                        (projected - value).powi(2)
                    })
                    .sum();
                maximum = maximum.max(squared.sqrt());
                let logits = &scratch.z[position * Q..][..P];
                let scalar = reference::<WIDTH>(&raw, 4, row, EPS);
                assert!(logits.iter().zip(&scalar).all(|(first, second)| (first - second).abs() < 1e-11));
                minimum = minimum.min(gap(logits, answer)).min(gap(&scalar, answer));
            }
        }
        assert!(maximum < 0.011 && minimum > 0.029, "frequency {frequency}, error {maximum}, margin {minimum}");
        overall_margin = overall_margin.min(minimum);
        overall_error = overall_error.max(maximum);
    }
    eprintln!("all 96 frequencies, maximum projected error {overall_error}, minimum margin {overall_margin}");
}
