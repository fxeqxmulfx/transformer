//! Where in the FFNs the road is: the steps that training took, cut by the directions of the stream that Up reads and Down writes.

use super::forward::Network;
use super::sway::directions;
use crate::Result;
use crate::analysis::shape_of;
use crate::data::Random;
use crate::drift::saved;
use crate::model::{P, Shape};
use std::path::Path;

/// Directions of each kind, but for those of the clock's own frequencies, two for each.
const MOST: usize = 16;

/// Takes from `vector` what lies along `basis`, twice against the rounding, and gives its length after.
fn cleared(vector: &mut [f64], basis: &[Vec<f64>]) -> f64 {
    for _ in 0..2 {
        for one in basis {
            let along: f64 = one.iter().zip(&*vector).map(|(a, b)| a * b).sum();
            vector.iter_mut().zip(one).for_each(|(value, one)| *value -= along * one);
        }
    }
    vector.iter().map(|value| value * value).sum::<f64>().sqrt()
}

/// The `count` directions with most of the variance of `rows` that are at a right angle to `known`, by orthogonal iteration.
fn principal(rows: &[Vec<f64>], known: &[Vec<f64>], count: usize) -> Vec<Vec<f64>> {
    let width = rows[0].len();
    let mean: Vec<f64> = (0..width).map(|at| rows.iter().map(|row| row[at]).sum::<f64>() / rows.len() as f64).collect();
    let mut random = Random(0x6178657321);
    let mut basis: Vec<Vec<f64>> =
        (0..count).map(|_| random.normals(width, 1.0).into_iter().map(f64::from).collect()).collect();
    for _ in 0..60 {
        let mut next: Vec<Vec<f64>> = Vec::new();
        for one in &basis {
            let mut moved = vec![0.0; width];
            for row in rows {
                let along: f64 = row.iter().zip(&mean).zip(one).map(|((value, mean), one)| (value - mean) * one).sum();
                moved
                    .iter_mut()
                    .zip(row.iter().zip(&mean))
                    .for_each(|(sum, (value, mean))| *sum += along * (value - mean));
            }
            cleared(&mut moved, known);
            let length = cleared(&mut moved, &next).max(f64::MIN_POSITIVE);
            next.push(moved.iter().map(|value| value / length).collect());
        }
        basis = next;
    }
    basis
}

/// The step `delta` of a matrix whose lines are vectors of the stream, cut along `basis`: each line's part along each direction.
fn along(lines: &[Vec<f64>], basis: &[Vec<f64>]) -> Vec<f64> {
    lines.iter().flat_map(|line| basis.iter().map(move |one| line.iter().zip(one).map(|(a, b)| a * b).sum())).collect()
}

/// The difference of Up, or of Down, of block `l` in two models: a line for each unit, what it reads or writes in the stream.
fn step(shape: Shape, l: usize, up: bool, from: &[f32], to: &[f32]) -> Vec<Vec<f64>> {
    let place = |unit: usize, channel: usize| {
        if up { shape.up(l) + unit * shape.width + channel } else { shape.down(l) + channel * shape.ffn + unit }
    };
    (0..shape.ffn)
        .map(|unit| {
            (0..shape.width)
                .map(|channel| f64::from(to[place(unit, channel)]) - f64::from(from[place(unit, channel)]))
                .collect()
        })
        .collect()
}

/// `why table-ripening roads`: of three models of one run, the share of the later step in each kind of directions and the cosine of the two steps there.
pub(super) fn roads(dir: &Path, updates: [usize; 3], keys: &[usize]) -> Result<()> {
    let shape = shape_of(dir)?.0;
    let models = updates.iter().map(|&update| saved(dir, shape, update)).collect::<Result<Vec<_>>>()?;
    let means = Network::new(&models[1], shape).means(8);
    let width = shape.width;
    // The means of a state over `c`, by `x`, or over `x`, by `c`.
    let part = |state: usize, of_quotient: bool| -> Vec<Vec<f64>> {
        let mut out = vec![vec![0.0; width]; P];
        for (pair, row) in means.streams[state].chunks(width).enumerate() {
            let to = &mut out[if of_quotient { pair / P } else { pair % P }];
            to.iter_mut().zip(row).for_each(|(sum, &value)| *sum += f64::from(value) / P as f64);
        }
        out
    };
    // `directions` takes the waves of the first of the two values: here of `c`, so the pairs are turned about.
    let rows = part(0, false);
    let turned: Vec<f32> =
        rows.iter().flat_map(|row| (0..P).flat_map(move |_| row.iter().map(|&value| value as f32))).collect();
    let own = directions(&turned, width, keys);
    for l in 0..shape.layers {
        for up in [true, false] {
            let state = 2 * l + if up { 1 } else { 2 };
            let quotient = principal(&part(state, true), &own, MOST);
            let mut known = [own.clone(), quotient.clone()].concat();
            let shift = principal(&part(state, false), &known, MOST);
            known.extend(shift.clone());
            // The rest of the stream's directions.
            let mut rest: Vec<Vec<f64>> = Vec::new();
            for channel in 0..width {
                let mut axis: Vec<f64> = (0..width).map(|at| f64::from(u8::from(at == channel))).collect();
                cleared(&mut axis, &known);
                let length = cleared(&mut axis, &rest);
                if length > 1e-6 {
                    rest.push(axis.iter().map(|value| value / length).collect());
                }
            }
            let [first, second] = [0, 1].map(|at| step(shape, l, up, &models[at], &models[at + 1]));
            let whole: f64 = second.iter().flatten().map(|value| value * value).sum();
            let mut line = format!("{}{l}", if up { "up" } else { "down" });
            for (name, basis) in [("clock's c", &own), ("x", &quotient), ("other c", &shift), ("rest", &rest)] {
                let (one, other) = (along(&first, basis), along(&second, basis));
                let inner = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
                let steady = inner(&one, &other) / (inner(&one, &one) * inner(&other, &other)).sqrt();
                line += &format!("  {name} ({}) {:.2} {steady:+.2}", basis.len(), inner(&other, &other) / whole);
            }
            println!("{line}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The principal directions of points on two axes beside a known one are those two, the longer first.
    #[test]
    fn the_longest_axes_are_found() {
        let points: Vec<Vec<f64>> = (0..40)
            .map(|at| {
                let angle = at as f64 * 0.7;
                vec![9.0 * (3.0 * angle).sin(), 1.0 + 3.0 * angle.cos(), 2.0 * angle.sin(), 0.01 * (at % 3) as f64]
            })
            .collect();
        let known = vec![vec![1.0, 0.0, 0.0, 0.0]];
        let found = principal(&points, &known, 2);
        assert!(found[0][1].abs() > 0.99 && found[1][2].abs() > 0.99, "{found:?}");
        assert!(found.iter().all(|one| one[0].abs() < 1e-9));
        let cut = along(&[vec![1.0, 2.0, 0.0, 0.0], vec![0.0, 0.0, 3.0, 0.0]], &[vec![0.0, 1.0, 0.0, 0.0]]);
        assert_eq!(cut, [2.0, 0.0]);
    }
}
