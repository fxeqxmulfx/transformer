//! The network of `model.rs` in FP32 on the processor, one position at a time. The attention is causal, so what the
//! positions of `a` and of `b` hand on is computed once and read by every `c` after them: the whole table then costs the
//! last position alone.

use crate::model::{Activation, P, QK_EPS, ROW_EPS, Shape, rms_norm};

/// A matrix by its inputs, so that a product is a sum of rows scaled.
struct Matrix {
    by_input: Vec<f32>,
    outputs: usize,
}

impl Matrix {
    /// From `outputs × inputs` weights, output by input.
    fn new(weights: &[f32], outputs: usize, inputs: usize) -> Self {
        let by_input = (0..inputs).flat_map(|input| (0..outputs).map(move |output| weights[output * inputs + input]));
        Matrix { by_input: by_input.collect(), outputs }
    }

    fn times(&self, state: &[f32]) -> Vec<f32> {
        let mut out = vec![0f32; self.outputs];
        for (row, &value) in self.by_input.chunks_exact(self.outputs).zip(state) {
            out.iter_mut().zip(row).for_each(|(out, &weight)| *out += weight * value);
        }
        out
    }
}

struct Block {
    query: Matrix,
    key: Matrix,
    value: Matrix,
    out: Matrix,
    up: Matrix,
    down: Matrix,
    gains: Vec<f32>,
}

pub struct Network {
    pub shape: Shape,
    /// The 97 normalized rows, which look a number up and score it.
    pub rows: Vec<Vec<f32>>,
    readout: Matrix,
    blocks: Vec<Block>,
    /// The cosine and sine of each band at each position.
    turns: Vec<Vec<(f32, f32)>>,
    positions: Vec<f32>,
}

/// What a position hands on to the later ones: of each block its keys and its values; and its state after the last write.
pub struct Position {
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    pub state: Vec<f32>,
}

fn normalize(values: &mut [f32], epsilon: f64) {
    let square: f32 = values.iter().map(|value| value * value).sum::<f32>() / values.len() as f32;
    let scale = 1.0 / (square + epsilon as f32).sqrt();
    values.iter_mut().for_each(|value| *value *= scale);
}

impl Network {
    pub fn new(weights: &[f32], shape: Shape) -> Self {
        let Shape { width, heads, ffn, layers, .. } = shape;
        let matrix = |at: usize, outputs: usize, inputs: usize| {
            Matrix::new(&weights[at..at + outputs * inputs], outputs, inputs)
        };
        let blocks = (0..layers)
            .map(|layer| Block {
                query: matrix(shape.q(layer), width, width),
                key: matrix(shape.k(layer), width, width),
                value: matrix(shape.v(layer), width, width),
                out: matrix(shape.out(layer), width, width),
                up: matrix(shape.up(layer), ffn, width),
                down: matrix(shape.down(layer), width, ffn),
                gains: weights[shape.gains() + layer * heads..][..heads].to_vec(),
            })
            .collect();
        let rows: Vec<Vec<f32>> = (0..P)
            .map(|number| {
                let wide: Vec<f64> =
                    weights[number * width..][..width].iter().map(|&weight| f64::from(weight)).collect();
                rms_norm(&wide, ROW_EPS).into_iter().map(|value| value as f32).collect()
            })
            .collect();
        let turns = (0..shape.positions)
            .map(|position| {
                let offsets = &weights[shape.offsets()..];
                let angle = |(base, &offset): (f64, &f32)| position as f64 * base * f64::from(offset).exp();
                let turned = |angle: f64| (angle.cos() as f32, angle.sin() as f32);
                shape.base().into_iter().zip(offsets).map(angle).map(turned).collect()
            })
            .collect();
        let readout = Matrix::new(&rows.concat(), P, width);
        let positions = shape.ssmax().into_iter().map(|value| value as f32).collect();
        Network { shape, rows, readout, blocks, turns, positions }
    }

    /// Each head normalized and turned to `position`.
    fn turned(&self, mut values: Vec<f32>, position: usize) -> Vec<f32> {
        let bands = self.shape.bands();
        for head in values.chunks_exact_mut(self.shape.head()) {
            normalize(head, QK_EPS);
            let (first, second) = head.split_at_mut(bands);
            for ((one, other), &(cosine, sine)) in first.iter_mut().zip(second).zip(&self.turns[position]) {
                (*one, *other) = (*one * cosine - *other * sine, *other * cosine + *one * sine);
            }
        }
        values
    }

    /// The position after `earlier`, which holds the number `token`.
    pub fn read(&self, token: usize, earlier: &[&Position]) -> Position {
        self.read_through(token, earlier, |_| ())
    }

    /// The same, with each state on the way shown to `seen`: the row, then the state after every write.
    pub fn read_through(&self, token: usize, earlier: &[&Position], mut seen: impl FnMut(&[f32])) -> Position {
        let (position, head, gamma) = (earlier.len(), self.shape.head(), self.shape.gamma() as f32);
        let mut state = self.rows[token].clone();
        seen(&state);
        let (mut keys, mut values) = (Vec::new(), Vec::new());
        for (layer, block) in self.blocks.iter().enumerate() {
            let query = self.turned(block.query.times(&state), position);
            keys.push(self.turned(block.key.times(&state), position));
            values.push(block.value.times(&state));
            let mut mixed = vec![0f32; self.shape.width];
            for (at, gain) in block.gains.iter().enumerate() {
                let range = at * head..(at + 1) * head;
                let scale = gain * self.positions[position];
                let of = |keys: &[f32]| {
                    let dot: f32 =
                        query[range.clone()].iter().zip(&keys[range.clone()]).map(|(one, other)| one * other).sum();
                    scale * dot
                };
                let mut scores: Vec<f32> = earlier.iter().map(|other| of(&other.keys[layer])).collect();
                scores.push(of(&keys[layer]));
                let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                scores.iter_mut().for_each(|score| *score = (*score - top).exp());
                let total: f32 = scores.iter().sum();
                let sources = earlier.iter().map(|other| &other.values[layer]).chain([&values[layer]]);
                for (score, source) in scores.iter().zip(sources) {
                    let share = score / total;
                    mixed[range.clone()]
                        .iter_mut()
                        .zip(&source[range.clone()])
                        .for_each(|(sum, &value)| *sum += share * value);
                }
            }
            let mut write = block.out.times(&mixed);
            normalize(&mut write, ROW_EPS);
            state.iter_mut().zip(&write).for_each(|(sum, &value)| *sum += gamma * value);
            seen(&state);
            let mut units = block.up.times(&state);
            match self.shape.activation {
                Activation::Silu => units.iter_mut().for_each(|unit| *unit /= 1.0 + (-*unit).exp()),
                other => units.iter_mut().for_each(|unit| *unit = other.of(f64::from(*unit)) as f32),
            }
            let mut write = block.down.times(&units);
            normalize(&mut write, ROW_EPS);
            state.iter_mut().zip(&write).for_each(|(sum, &value)| *sum += gamma * value);
            seen(&state);
        }
        Position { keys, values, state }
    }

    /// What the first block makes of each number's row: of each head its query, its key and its value, the query and the key normalized; and the units of its
    /// feed-forward network, before their activation.
    pub fn first_block(&self) -> Vec<(String, Vec<Vec<f32>>)> {
        let (block, head) = (&self.blocks[0], self.shape.head());
        let mut all = Vec::new();
        for (name, matrix) in [("query", &block.query), ("key", &block.key), ("value", &block.value)] {
            let rows: Vec<Vec<f32>> = self
                .rows
                .iter()
                .map(|row| if name == "value" { matrix.times(row) } else { self.turned(matrix.times(row), 0) })
                .collect();
            for at in 0..self.shape.heads {
                all.push((
                    format!("{name}{at}"),
                    rows.iter().map(|row| row[at * head..(at + 1) * head].to_vec()).collect(),
                ));
            }
        }
        all.push(("units".to_string(), self.rows.iter().map(|row| block.up.times(row)).collect()));
        all
    }

    /// The scores of the 97 numbers for a state.
    pub fn scores(&self, state: &[f32]) -> Vec<f32> {
        self.readout.times(state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{data, model};

    /// Against the binary64 model that the engine is checked against, with gains and offsets away from 1 and 0.
    #[test]
    fn the_scores_are_those_of_the_reference() {
        let shape = Shape::new(32, 2, 48, 3);
        let mut weights = data::initial(5, shape);
        for (at, weight) in weights[shape.gains()..].iter_mut().enumerate() {
            *weight += 0.1 * (at as f32 + 1.0).sin();
        }
        let wide: Vec<f64> = weights.iter().map(|&weight| f64::from(weight)).collect();
        let network = Network::new(&weights, shape);
        for [a, b, c] in [[0usize, 1, 2], [96, 5, 0], [40, 41, 42]] {
            let first = network.read(a, &[]);
            let second = network.read(b, &[&first]);
            let last = network.read(c, &[&first, &second]);
            let expected = model::logits(&wide, shape, &[a as u32, b as u32, c as u32]);
            for (score, expected) in network.scores(&last.state).iter().zip(expected) {
                assert!((f64::from(*score) - expected).abs() < 1e-3, "{score} is not {expected}");
            }
        }
    }
}
