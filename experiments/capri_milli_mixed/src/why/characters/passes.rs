//! The forward pass of windows with a fast product in FP32 on the processor. A position sees those before it and not
//! those after it, so what `a` gives the later ones is kept for the 97 numbers, and what `b` gives for all `c`. The
//! products run down the columns of a matrix, which the compiler makes of vector instructions.

use crate::model::{self, QK_EPS, ROW_EPS, Shape};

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
    gains: Vec<f64>,
}

/// What a position gives the later ones: of each block its keys and its values.
pub(super) type Given = Vec<(Vec<f32>, Vec<f32>)>;

/// The model.
pub(super) struct Passes {
    shape: Shape,
    blocks: Vec<Block>,
    rows: Vec<Vec<f32>>,
    /// The cosine and the sine of each band's angle at each position.
    turns: Vec<Vec<(f32, f32)>>,
    /// `ln(t + e)/√head` of each position `t`.
    scales: Vec<f64>,
}

impl Passes {
    pub(super) fn new(weights: &[f64], shape: Shape) -> Self {
        let Shape { width, heads, ffn, layers, positions, .. } = shape;
        let square = |at: usize| Columns::new(&weights[at..at + width * width], width);
        let blocks: Vec<Block> = (0..layers)
            .map(|l| Block {
                query: square(shape.q(l)),
                key: square(shape.k(l)),
                value: square(shape.v(l)),
                out: square(shape.out(l)),
                up: Columns::new(&weights[shape.up(l)..shape.down(l)], ffn),
                down: Columns::new(&weights[shape.down(l)..shape.down(l) + width * ffn], width),
                gains: weights[shape.gains() + l * heads..][..heads].to_vec(),
            })
            .collect();
        let offsets = &weights[shape.offsets()..];
        let frequencies: Vec<f64> =
            shape.base().iter().zip(offsets).map(|(base, offset)| base * offset.exp()).collect();
        let turn = |position: usize| {
            let angles = frequencies.iter().map(|frequency| (position as f64 * frequency).sin_cos());
            angles.map(|(sine, cosine)| (cosine as f32, sine as f32)).collect()
        };
        let rows =
            model::rows(weights, shape).iter().map(|row| row.iter().map(|&value| value as f32).collect()).collect();
        Passes { shape, blocks, rows, turns: (0..positions).map(turn).collect(), scales: shape.ssmax() }
    }

    /// Each head of a projection to Q or K normalized, and turned as at the position.
    fn heads(&self, projected: &[f32], position: usize) -> Vec<f32> {
        let half = self.shape.head() / 2;
        let mut all = Vec::with_capacity(projected.len());
        for head in projected.chunks_exact(self.shape.head()) {
            let mut head = normalized(head, QK_EPS);
            for (band, &(cosine, sine)) in self.turns[position].iter().enumerate() {
                let (left, right) = (head[band], head[band + half]);
                (head[band], head[band + half]) = (left * cosine - right * sine, right * cosine + left * sine);
            }
            all.extend(head);
        }
        all
    }

    /// What states at a position give the later ones: `states` are those that [`Self::states`] returns, or others in their place.
    pub(super) fn given(&self, states: &[Vec<f32>], position: usize) -> Given {
        let read = |(block, state): (&Block, &Vec<f32>)| {
            (self.heads(&block.key.times(state), position), block.value.times(state))
        };
        self.blocks.iter().zip(states.iter().step_by(2)).map(read).collect()
    }

    /// The number whose row has the largest product with the last state.
    pub(super) fn answer(&self, state: &[f32]) -> usize {
        let score = |row: &Vec<f32>| row.iter().zip(state).map(|(row, value)| row * value).sum::<f32>();
        let scores: Vec<f32> = self.rows.iter().map(score).collect();
        (1..scores.len()).fold(0, |best, number| if scores[number] > scores[best] { number } else { best })
    }

    /// The states of `token` at the position after those that gave `before`, after the table and after each write, and
    /// what it gives.
    pub(super) fn states(&self, token: usize, before: &[&Given]) -> (Vec<Vec<f32>>, Given) {
        let (size, step, position) = (self.shape.head(), self.shape.gamma() as f32, before.len());
        let mut state = self.rows[token].clone();
        let mut states = vec![state.clone()];
        let mut given = Given::with_capacity(self.blocks.len());
        for (l, block) in self.blocks.iter().enumerate() {
            let query = self.heads(&block.query.times(&state), position);
            given.push((self.heads(&block.key.times(&state), position), block.value.times(&state)));
            let seen: Vec<_> = before.iter().map(|given| &given[l]).chain([&given[l]]).collect();
            let mut mixed = vec![0.0; query.len()];
            for (h, gain) in block.gains.iter().enumerate() {
                let head = h * size..(h + 1) * size;
                let scale = (gain * self.scales[position]) as f32;
                let score = |key: &[f32]| scale * query[head.clone()].iter().zip(key).map(|(q, k)| q * k).sum::<f32>();
                let scores: Vec<f32> = seen.iter().map(|(key, _)| score(&key[head.clone()])).collect();
                let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let total: f32 = scores.iter().map(|score| (score - top).exp()).sum();
                for (score, (_, value)) in scores.iter().zip(&seen) {
                    let weight = (score - top).exp() / total;
                    let into = mixed[head.clone()].iter_mut();
                    into.zip(&value[head.clone()]).for_each(|(sum, value)| *sum += weight * value);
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
        (states, given)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The states of `model::trace` at the three positions, with gains and offsets away from 1 and 0.
    #[test]
    fn the_fast_pass_is_the_reference() {
        let shape = Shape::new(32, 2, 48, 3);
        let mut weights: Vec<f64> = crate::data::initial(4, shape).iter().map(|&weight| f64::from(weight)).collect();
        for (i, weight) in weights[shape.gains()..].iter_mut().enumerate() {
            *weight += 0.3 * (i as f64 + 1.0).sin();
        }
        let passes = Passes::new(&weights, shape);
        for window in [[0u32, 1, 2], [5, 96, 0], [61, 13, 77]] {
            let trace = model::trace(&weights, shape, &window);
            let (first, of_first) = passes.states(window[0] as usize, &[]);
            let (second, of_second) = passes.states(window[1] as usize, &[&of_first]);
            assert!(passes.given(&second, 1) == of_second);
            let (third, _) = passes.states(window[2] as usize, &[&of_first, &of_second]);
            let reference = model::scores(&model::rows(&weights, shape), &trace.states[2 * shape.layers][2]);
            let largest = reference.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            assert_eq!(reference[passes.answer(&third[2 * shape.layers])], largest);
            for (position, states) in [first, second, third].iter().enumerate() {
                for (state, reference) in states.iter().zip(&trace.states) {
                    for (value, reference) in state.iter().zip(&reference[position]) {
                        assert!((f64::from(*value) - reference).abs() < 2e-5, "{value} {reference}");
                    }
                }
            }
        }
    }
}
