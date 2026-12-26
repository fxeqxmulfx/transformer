//! The forward pass at the position of `b`, of all windows `(a, b)` with a fast product in FP32 on the processor. The
//! position of `a` sees `a` alone, so its states are those of 97 windows; the first block's Q, K and V at `b` are those of
//! 97 rows; and the products run down the columns of a matrix, which the compiler makes of vector instructions.

use crate::model::{self, P, QK_EPS, ROW_EPS, Shape};

/// A matrix, a column after the other.
struct Columns {
    outputs: usize,
    values: Vec<f32>,
}

impl Columns {
    /// Of `weights`, stored output by input.
    fn new(weights: &[f64], outputs: usize) -> Self {
        let inputs = weights.len() / outputs;
        let values = (0..inputs).flat_map(|i| (0..outputs).map(move |o| weights[o * inputs + i] as f32)).collect();
        Columns { outputs, values }
    }

    fn times(&self, vector: &[f32]) -> Vec<f32> {
        let mut product = vec![0.0; self.outputs];
        for (column, &value) in self.values.chunks_exact(self.outputs).zip(vector) {
            product.iter_mut().zip(column).for_each(|(sum, weight)| *sum += weight * value);
        }
        product
    }
}

fn normalized(row: &[f32], epsilon: f64) -> Vec<f32> {
    let square = row.iter().map(|&value| f64::from(value).powi(2)).sum::<f64>() / row.len() as f64;
    let scale = (1.0 / (square + epsilon).sqrt()) as f32;
    row.iter().map(|value| value * scale).collect()
}

struct Block {
    query: Columns,
    key: Columns,
    value: Columns,
    out: Columns,
    up: Columns,
    down: Columns,
    gains: Vec<f32>,
}

/// The model, and of each token at the position of `a` its keys and values in each block.
pub(super) struct Passes {
    shape: Shape,
    blocks: Vec<Block>,
    rows: Vec<Vec<f32>>,
    /// The cosine and the sine of each band's angle at the position of `b`; at that of `a` the angle is 0.
    turns: Vec<(f32, f32)>,
    first: Vec<Vec<(Vec<f32>, Vec<f32>)>>,
}

impl Passes {
    pub(super) fn new(weights: &[f64], shape: Shape) -> Self {
        let Shape { width, heads, ffn, layers, .. } = shape;
        let scale = shape.ssmax()[1];
        let square = |at: usize| Columns::new(&weights[at..at + width * width], width);
        let blocks: Vec<Block> = (0..layers)
            .map(|l| Block {
                query: square(shape.q(l)),
                key: square(shape.k(l)),
                value: square(shape.v(l)),
                out: square(shape.out(l)),
                up: Columns::new(&weights[shape.up(l)..shape.down(l)], ffn),
                down: Columns::new(&weights[shape.down(l)..shape.down(l) + width * ffn], width),
                gains: (0..heads).map(|h| (weights[shape.gains() + l * heads + h] * scale) as f32).collect(),
            })
            .collect();
        let offsets = &weights[shape.offsets()..];
        let turns = shape.base().into_iter().zip(offsets).map(|(base, offset)| {
            let (sine, cosine) = (base * offset.exp()).sin_cos();
            (cosine as f32, sine as f32)
        });
        let single = |row: &[f64]| row.iter().map(|&value| value as f32).collect::<Vec<f32>>();
        let rows = model::rows(weights, shape).iter().map(|row| single(row)).collect();
        let mut passes = Passes { shape, blocks, rows, turns: turns.collect(), first: Vec::new() };
        passes.first = (0..P as u32)
            .map(|token| {
                let trace = model::trace(weights, shape, &[token]);
                let of_block = |l: usize| {
                    let state = single(&trace.states[2 * l][0]);
                    (passes.heads(&passes.blocks[l].key.times(&state), false), passes.blocks[l].value.times(&state))
                };
                (0..layers).map(of_block).collect()
            })
            .collect();
        passes
    }

    /// Each head of a projection to Q or K normalized, and turned as at the position of `b` if `second`.
    fn heads(&self, projected: &[f32], second: bool) -> Vec<f32> {
        let half = self.shape.head() / 2;
        let mut all = Vec::with_capacity(projected.len());
        for head in projected.chunks_exact(self.shape.head()) {
            let mut head = normalized(head, QK_EPS);
            if second {
                for (band, &(cosine, sine)) in self.turns.iter().enumerate() {
                    let (left, right) = (head[band], head[band + half]);
                    (head[band], head[band + half]) = (left * cosine - right * sine, right * cosine + left * sine);
                }
            }
            all.extend(head);
        }
        all
    }

    /// The states at the position of `b` of the window `(a, b)`, after the table and after each write.
    pub(super) fn states(&self, numerator: usize, denominator: usize) -> Vec<Vec<f32>> {
        let (size, step) = (self.shape.head(), self.shape.gamma() as f32);
        let mut state = self.rows[denominator].clone();
        let mut states = vec![state.clone()];
        for (block, (first_key, first_value)) in self.blocks.iter().zip(&self.first[numerator]) {
            let query = self.heads(&block.query.times(&state), true);
            let key = self.heads(&block.key.times(&state), true);
            let value = block.value.times(&state);
            let mut mixed = vec![0.0; value.len()];
            for (h, gain) in block.gains.iter().enumerate() {
                let head = h * size..(h + 1) * size;
                let score = |key: &[f32]| gain * query[head.clone()].iter().zip(key).map(|(q, k)| q * k).sum::<f32>();
                let to_first = 1.0 / (1.0 + (score(&key[head.clone()]) - score(&first_key[head.clone()])).exp());
                for channel in head {
                    mixed[channel] = to_first * first_value[channel] + (1.0 - to_first) * value[channel];
                }
            }
            let mut add = |write: Vec<f32>, state: &mut Vec<f32>| {
                state.iter_mut().zip(normalized(&write, ROW_EPS)).for_each(|(sum, value)| *sum += step * value);
                states.push(state.clone());
            };
            add(block.out.times(&mixed), &mut state);
            let units: Vec<f32> =
                block.up.times(&state).iter().map(|&input| self.shape.activation.of(f64::from(input)) as f32).collect();
            add(block.down.times(&units), &mut state);
        }
        states
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The states of `model::trace`, with gains and offsets away from 1 and 0.
    #[test]
    fn the_fast_pass_is_the_reference() {
        let shape = Shape::new(32, 2, 48, 3);
        let mut weights: Vec<f64> = crate::data::initial(4, shape).iter().map(|&weight| f64::from(weight)).collect();
        for (i, weight) in weights[shape.gains()..].iter_mut().enumerate() {
            *weight += 0.3 * (i as f64 + 1.0).sin();
        }
        let passes = Passes::new(&weights, shape);
        for (numerator, denominator) in [(0, 1), (5, 96), (61, 13)] {
            let trace = model::trace(&weights, shape, &[numerator as u32, denominator as u32]);
            for (state, reference) in passes.states(numerator, denominator).iter().zip(&trace.states) {
                for (value, reference) in state.iter().zip(&reference[1]) {
                    assert!((f64::from(*value) - reference).abs() < 2e-5, "{value} {reference}");
                }
            }
        }
    }
}
