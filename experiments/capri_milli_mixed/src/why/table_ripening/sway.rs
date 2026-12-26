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
            .map(|one| {
                (factor - 1.0)
                    * one
                        .iter()
                        .enumerate()
                        .map(|(row, value)| value * f64::from(matrix[row * columns + column]))
                        .sum::<f64>()
            })
            .collect();
        for row in 0..basis[0].len() {
            matrix[row * columns + column] +=
                basis.iter().zip(&change).map(|(one, change)| one[row] * change).sum::<f64>() as f32;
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
pub(super) fn sway(
    out: &Path,
    model: &str,
    state: usize,
    factor: f64,
    frequencies: &[usize],
    groups: &str,
) -> Result<()> {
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

/// Solves `matrix · solution = right` for a symmetric positive matrix of side `side`, `columns` right sides beside each other, by elimination.
fn solved(mut matrix: Vec<f64>, mut right: Vec<f64>, side: usize, columns: usize) -> Vec<f64> {
    for pivot in 0..side {
        let (lead, rest) = matrix[pivot * side..].split_at_mut(side);
        let (own, others) = right[pivot * columns..].split_at_mut(columns);
        for (line, values) in rest.chunks_mut(side).zip(others.chunks_mut(columns)) {
            let factor = line[pivot] / lead[pivot];
            line[pivot..].iter_mut().zip(&lead[pivot..]).for_each(|(value, one)| *value -= factor * one);
            values.iter_mut().zip(&*own).for_each(|(value, one)| *value -= factor * one);
        }
    }
    for pivot in (0..side).rev() {
        for column in 0..columns {
            let after: f64 = (pivot + 1..side).map(|at| matrix[pivot * side + at] * right[at * columns + column]).sum();
            right[pivot * columns + column] = (right[pivot * columns + column] - after) / matrix[pivot * side + pivot];
        }
    }
    right
}

/// The change of Down, `width × ffn`, that makes the FFN write `gain` times more of the waves `frequencies` of `x` than it does at `c`: the waves as a line on
/// its units tells them best over the pairs, each along the direction in which it writes that wave already. With `gain` −1 it writes none. Also the shares of the
/// waves' variance that the line tells.
fn voiced(
    down: &[f32],
    units: &[f32],
    width: usize,
    ffn: usize,
    frequencies: &[usize],
    gain: f64,
) -> (Vec<f32>, Vec<f64>) {
    let pairs = units.len() / ffn;
    let waves: Vec<(usize, f64)> =
        frequencies.iter().flat_map(|&frequency| [(frequency, 0.0), (frequency, 0.25)]).collect();
    let wave =
        |(frequency, quarter): (usize, f64), x: usize| (TAU * ((frequency * x % P) as f64 / P as f64 - quarter)).cos();
    let mut mean = vec![0.0; ffn];
    units
        .chunks(ffn)
        .for_each(|row| mean.iter_mut().zip(row).for_each(|(sum, &unit)| *sum += f64::from(unit) / pairs as f64));
    let mut products = vec![0.0; ffn * ffn];
    let mut with = vec![0.0; ffn * waves.len()];
    for (pair, row) in units.chunks(ffn).enumerate() {
        let row: Vec<f64> = row.iter().zip(&mean).map(|(&unit, mean)| f64::from(unit) - mean).collect();
        let now: Vec<f64> = waves.iter().map(|&one| wave(one, pair / P)).collect();
        for (at, unit) in row.iter().enumerate() {
            products[at * ffn..][..ffn]
                .iter_mut()
                .zip(&row)
                .for_each(|(sum, other)| *sum += unit * other / pairs as f64);
            with[at * waves.len()..][..waves.len()]
                .iter_mut()
                .zip(&now)
                .for_each(|(sum, one)| *sum += unit * one / pairs as f64);
        }
    }
    let ridge = 1e-4 * (0..ffn).map(|at| products[at * ffn + at]).sum::<f64>() / ffn as f64;
    (0..ffn).for_each(|at| products[at * ffn + at] += ridge);
    let line = solved(products, with.clone(), ffn, waves.len());
    let count = waves.len();
    // How much of each wave the line for each other tells, twice their covariance: the shares on the diagonal.
    let mut told = vec![0.0; count * count];
    for unit in 0..ffn {
        for at in 0..count {
            (0..count).for_each(|other| {
                told[at * count + other] += 2.0 * line[unit * count + at] * with[unit * count + other]
            });
        }
    }
    let shares: Vec<f64> = (0..count).map(|at| told[at * count + at]).collect();
    // The lines mixed so that the one for each wave tells it whole and none of the others: count × ffn.
    let turned: Vec<f64> = (0..count * ffn).map(|at| line[at % ffn * count + at / ffn]).collect();
    let pure = solved(told, turned, count, ffn);
    let mut after = down.to_vec();
    for at in 0..count {
        for channel in 0..width {
            let written =
                2.0 * (0..ffn).map(|unit| f64::from(down[channel * ffn + unit]) * with[unit * count + at]).sum::<f64>();
            for unit in 0..ffn {
                after[channel * ffn + unit] += (gain * written * pure[at * ffn + unit]) as f32;
            }
        }
    }
    (after, shares)
}

/// `why table-ripening voice`.
pub(super) fn voice(out: &Path, model: &str, layer: usize, gain: f64, frequencies: &[usize]) -> Result<()> {
    let (dir, update) = model_named(model)?;
    let shape = shape_of(dir)?.0;
    let (range, ffn) = writer(shape, &format!("ffn{layer}"))?;
    let mut weights = saved(dir, shape, update)?;
    let means = Network::new(&weights, shape).means(8);
    let (after, told) = voiced(&weights[range.clone()], &means.units[layer], shape.width, ffn, frequencies, gain);
    let size = |values: &mut dyn Iterator<Item = f32>| values.map(|value| f64::from(value).powi(2)).sum::<f64>().sqrt();
    let gone = size(&mut after.iter().zip(&weights[range.clone()]).map(|(a, b)| a - b))
        / size(&mut weights[range.clone()].iter().copied());
    println!("the units tell {told:.2?} of the waves, Down moves by {gone:.3} of itself");
    weights[range].copy_from_slice(&after);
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
        .map(|step| {
            frequencies.iter().map(|frequency| (TAU * (frequency * step % P) as f64 / P as f64).cos()).sum::<f64>()
                * 2.0
                / P as f64
        })
        .collect();
    let mut out = rows.to_vec();
    for number in 0..P {
        for channel in 0..width {
            let part: f64 =
                (0..P).map(|other| kernel[(number + P - other) % P] * f64::from(rows[other * width + channel])).sum();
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
        let rows: Vec<f32> =
            (0..P).flat_map(|number| [wave(7, number, 0.1), wave(7, number, 0.0) + wave(9, number, 0.2)]).collect();
        for (number, row) in gathered(&rows, 2, &[7, 20], 2.0).chunks(2).enumerate() {
            assert!((row[0] - 2.0 * wave(7, number, 0.1)).abs() < 1e-5);
            assert!((row[1] - 2.0 * wave(7, number, 0.0) - wave(9, number, 0.2)).abs() < 1e-5);
        }
        // Four units, two of a wave of `x` in part, one noise and one another wave: the writes gain the asked part of the first wave and keep the other.
        let noise = Random(3).normals(P * P, 1.0);
        let second = |pair: usize| wave(7, pair / P, 0.3) - 0.5 * noise[(5 * pair + 1) % (P * P)];
        let units: Vec<f32> = (0..P * P)
            .flat_map(|pair| [wave(7, pair / P, 0.1) + noise[pair], noise[pair], wave(9, pair / P, 0.0), second(pair)])
            .collect();
        let down = [1.0, 0.5, 0.0, 0.3, 0.2, -1.0, 1.0, 0.9];
        let along = |down: &[f32], channel: usize, k: usize, quarter: f64| {
            let write = |pair: usize| (0..4).map(|unit| down[channel * 4 + unit] * units[pair * 4 + unit]).sum::<f32>();
            (0..P * P).map(|pair| f64::from(write(pair) * wave(k, pair / P, quarter))).sum::<f64>() * 2.0
                / (P * P) as f64
        };
        for gain in [-1.0, 0.5] {
            let (after, told) = voiced(&down, &units, 2, 4, &[7], gain);
            assert!(told.iter().all(|&share| share > 0.3), "{told:?}");
            for channel in 0..2 {
                for quarter in [0.0, 0.25] {
                    let (now, then) = (along(&after, channel, 7, quarter), along(&down, channel, 7, quarter));
                    assert!((now - (1.0 + gain) * then).abs() < 0.03, "{gain} {channel} {quarter}: {now} from {then}");
                }
                assert!((along(&after, channel, 9, 0.0) - along(&down, channel, 9, 0.0)).abs() < 0.03);
            }
        }
        let shape = Shape::new(128, 4, 128, 2);
        assert_eq!(writer(shape, "ffn1").unwrap(), (shape.down(1)..shape.gains(), 128));
        assert!(writer(shape, "rows").is_err() && writer(shape, "ffn2").is_err());
    }
}
