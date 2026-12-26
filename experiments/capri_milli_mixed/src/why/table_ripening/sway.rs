//! A model with the waves of `x` in its stream made larger or smaller by hand, without training: the directions in which the
//! stream at `c` holds them, and the writes of some layers along these.

use super::forge::model_named;
use super::forward::Network;
use crate::Result;
use crate::analysis::shape_of;
use crate::drift::saved;
use crate::model::{P, Shape};
use std::f64::consts::TAU;
use std::path::Path;

/// An orthonormal basis of the span of the products of the channels of `stream`, by `x`, `c` and the channel, with the cosine and the sine of each frequency of `x`.
pub(super) fn directions(stream: &[f32], width: usize, frequencies: &[usize]) -> Vec<Vec<f64>> {
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for &frequency in frequencies {
        for quarter in [0.0, 0.25] {
            let mut sum = vec![0.0; width];
            for (pair, row) in stream.chunks(width).enumerate() {
                let wave = (TAU * ((frequency * (pair / P)) as f64 / P as f64 - quarter)).cos();
                sum.iter_mut().zip(row).for_each(|(sum, &value)| *sum += wave * f64::from(value));
            }
            // Twice, against the rounding.
            for _ in 0..2 {
                for one in &basis {
                    let along: f64 = one.iter().zip(&sum).map(|(a, b)| a * b).sum();
                    sum.iter_mut().zip(one).for_each(|(sum, one)| *sum -= along * one);
                }
            }
            let norm = sum.iter().map(|value| value * value).sum::<f64>().sqrt();
            basis.push(sum.iter().map(|value| value / norm).collect());
        }
    }
    basis
}

/// Multiplies what the matrix `rows × columns` of outputs writes along each of `basis` by `factor`.
fn stretched(matrix: &mut [f32], columns: usize, basis: &[Vec<f64>], factor: f64) {
    for column in 0..columns {
        let change: Vec<f64> = basis
            .iter()
            .map(|one| (factor - 1.0) * one.iter().enumerate().map(|(row, value)| value * f64::from(matrix[row * columns + column])).sum::<f64>())
            .collect();
        for row in 0..basis[0].len() {
            matrix[row * columns + column] += basis.iter().zip(&change).map(|(one, change)| one[row] * change).sum::<f64>() as f32;
        }
    }
}

/// Of the groups `attentionL` and `ffnL` the matrix that writes into the stream, Out or Down, and its columns.
fn writer(shape: Shape, group: &str) -> Result<(std::ops::Range<usize>, usize)> {
    let layer = |digits: &str| digits.parse::<usize>().ok().filter(|&layer| layer < shape.layers);
    if let Some(l) = group.strip_prefix("attention").and_then(layer) {
        return Ok((shape.out(l)..shape.up(l), shape.width));
    }
    if let Some(l) = group.strip_prefix("ffn").and_then(layer) {
        return Ok((shape.down(l)..shape.q(l + 1), shape.ffn));
    }
    Err(format!("table-ripening: {group} does not write into the stream").into())
}

/// `why table-ripening sway`.
pub(super) fn sway(out: &Path, model: &str, state: usize, factor: f64, frequencies: &[usize], groups: &str) -> Result<()> {
    let (dir, update) = model_named(model)?;
    let shape = shape_of(dir)?.0;
    let mut weights = saved(dir, shape, update)?;
    let means = Network::new(&weights, shape).means(8);
    let stream = means.streams.get(state).ok_or("table-ripening: no such state of the stream")?;
    let basis = directions(stream, shape.width, frequencies);
    for group in groups.split(',') {
        let (range, columns) = writer(shape, group)?;
        stretched(&mut weights[range], columns, &basis, factor);
    }
    written(dir, out, update, &weights)
}

fn written(dir: &Path, out: &Path, update: usize, weights: &[f32]) -> Result<()> {
    std::fs::create_dir_all(out)?;
    std::fs::copy(dir.join("shape.txt"), out.join("shape.txt"))?;
    let bytes: Vec<u8> = weights.iter().flat_map(|weight| weight.to_le_bytes()).collect();
    Ok(std::fs::write(out.join(format!("weights-{update}.f32")), bytes)?)
}

/// The 97 rows of `width` numbers with their waves along the number at `frequencies` times `factor`.
fn gathered(rows: &[f32], width: usize, frequencies: &[usize], factor: f64) -> Vec<f32> {
    // The sum of the waves of one frequency and its mirror at a distance of two numbers.
    let kernel: Vec<f64> = (0..P)
        .map(|step| frequencies.iter().map(|frequency| (TAU * (frequency * step % P) as f64 / P as f64).cos()).sum::<f64>() * 2.0 / P as f64)
        .collect();
    let mut out = rows.to_vec();
    for number in 0..P {
        for channel in 0..width {
            let part: f64 = (0..P).map(|other| kernel[(number + P - other) % P] * f64::from(rows[other * width + channel])).sum();
            out[number * width + channel] += ((factor - 1.0) * part) as f32;
        }
    }
    out
}

/// `why table-ripening rows`.
pub(super) fn rows(out: &Path, model: &str, factor: f64, frequencies: &[usize]) -> Result<()> {
    let (dir, update) = model_named(model)?;
    let shape = shape_of(dir)?.0;
    let mut weights = saved(dir, shape, update)?;
    let after = gathered(&weights[..P * shape.width], shape.width, frequencies, factor);
    weights[..P * shape.width].copy_from_slice(&after);
    written(dir, out, update, &weights)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::Random;

    /// Of a stream with one wave of `x` in two channels beside another wave the directions are those two, and what a matrix writes there is scaled alone.
    #[test]
    fn a_wave_is_swayed_alone() {
        let wave = |k: usize, x: usize, quarter: f64| (TAU * ((k * x % P) as f64 / P as f64 - quarter)).cos() as f32;
        let stream: Vec<f32> = (0..P * P)
            .flat_map(|pair| {
                let x = pair / P;
                [0.0, wave(7, x, 0.0), wave(9, x, 0.0), 2.0 * wave(7, x, 0.25)]
            })
            .collect();
        let basis = directions(&stream, 4, &[7]);
        assert!((basis[0][1].abs() - 1.0).abs() < 1e-5 && (basis[1][3].abs() - 1.0).abs() < 1e-5);
        let matrix = Random(2).normals(4 * 3, 1.0);
        let mut after = matrix.clone();
        stretched(&mut after, 3, &basis, 2.0);
        for (at, (one, other)) in matrix.iter().zip(&after).enumerate() {
            let want = if at / 3 % 2 == 1 { 2.0 * one } else { *one };
            assert!((other - want).abs() < 1e-5, "{at}: {other} for {want}");
        }
        // Rows of two waves along the number: one doubles.
        let rows: Vec<f32> = (0..P).flat_map(|number| [wave(7, number, 0.1), wave(7, number, 0.0) + wave(9, number, 0.2)]).collect();
        for (number, row) in gathered(&rows, 2, &[7, 20], 2.0).chunks(2).enumerate() {
            assert!((row[0] - 2.0 * wave(7, number, 0.1)).abs() < 1e-5);
            assert!((row[1] - 2.0 * wave(7, number, 0.0) - wave(9, number, 0.2)).abs() < 1e-5);
        }
        let shape = Shape::new(128, 4, 128, 2);
        assert_eq!(writer(shape, "ffn1").unwrap(), (shape.down(1)..shape.gains(), 128));
        assert!(writer(shape, "rows").is_err() && writer(shape, "ffn2").is_err());
    }
}
