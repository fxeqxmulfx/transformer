//! Independent scalar evaluation of one Nano v2 pair, including the original archived column convention.
use super::{EPS, P, Row};

fn normalize(vector: &mut [f64]) {
    let square: f64 = vector.iter().map(|value| value * value).sum();
    let divisor = (EPS + square / vector.len() as f64).sqrt();
    for value in vector {
        *value /= divisor;
    }
}

// Archived checkpoints from before column regularization use column_epsilon = 0.
pub(crate) fn reference<const WIDTH: usize>(
    weights: &[f64],
    depth: usize,
    [first, second, _]: Row,
    column_epsilon: f64,
) -> Vec<f64> {
    let mut table = weights[..P * WIDTH].to_vec();
    for row in table.as_chunks_mut::<WIDTH>().0 {
        normalize(row);
    }
    let left = &table[first as usize * WIDTH..];
    let right = &table[second as usize * WIDTH..];
    let mut state = [0.0; WIDTH];
    for channel in (0..WIDTH).step_by(2) {
        state[channel] = (left[channel] - right[channel + 1]) / 2.0_f64.sqrt();
        state[channel + 1] = (left[channel + 1] + right[channel]) / 2.0_f64.sqrt();
    }
    let end = (P + depth * WIDTH) * WIDTH;
    let layers = weights[P * WIDTH..end].chunks_exact(WIDTH * WIDTH);
    let divisor = (depth as f64).sqrt();
    for layer in layers {
        let mut branch = [0.0; WIDTH];
        for (input, column) in state.iter().zip(layer.as_chunks::<WIDTH>().0) {
            let length = (column.iter().map(|value| value.powi(2)).sum::<f64>() + column_epsilon).sqrt();
            if length > 0.0 {
                for output in 0..WIDTH {
                    branch[output] += input * column[output] / length;
                }
            }
        }
        for value in &mut branch {
            *value = 6.0 * (*value / 6.0).tanh() / (1.0 + (-*value).exp());
        }
        normalize(&mut branch);
        for channel in 0..WIDTH {
            state[channel] += branch[channel] / divisor;
        }
    }
    if weights.len() > end {
        table.copy_from_slice(&weights[end..]);
        for row in table.as_chunks_mut::<WIDTH>().0 {
            normalize(row);
        }
    }
    table
        .as_chunks::<WIDTH>()
        .0
        .iter()
        .map(|row| row.iter().zip(&state).map(|(value, hidden)| value * hidden).sum())
        .collect()
}
