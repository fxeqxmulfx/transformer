//! The network over the whole table on the processor, in FP32: the state of `a` is made once for each of the 97 numbers and
//! that of `b` once for each pair, as neither sees the positions after it. A model takes about 20 s on 6 threads and no turn
//! on the card.

use super::side_by_side;
use crate::model::{P, QK_EPS, ROW_EPS, Shape};
use crate::tensor::{bf16, value};

/// The weights as the forward pass uses them: the matrices input by output, so that a product adds up whole rows.
struct Weights {
    shape: Shape,
    /// The normed rows of the 97 numbers.
    table: Vec<Vec<f32>>,
    /// Q, K, V, Out, Up and Down of each block.
    blocks: Vec<[Vec<f32>; 6]>,
    /// The cosine and the sine of each band at each position.
    turns: Vec<Vec<(f32, f32)>>,
    /// The factor of the query's products of each block, head and position.
    scales: Vec<f32>,
}

/// The keys and the values of a position in every block, `heads · head` each, for the positions after it.
type Kept = Vec<(Vec<f32>, Vec<f32>)>;

fn normed(row: &mut [f32], epsilon: f32) {
    let mean = row.iter().map(|x| x * x).sum::<f32>() / row.len() as f32;
    let scale = (mean + epsilon).sqrt().recip();
    row.iter_mut().for_each(|x| *x *= scale);
}

/// The product of the matrix `turned`, input by output, with `x`.
fn product(turned: &[f32], x: &[f32], outputs: usize) -> Vec<f32> {
    let mut y = vec![0.0; outputs];
    for (row, &factor) in turned.chunks_exact(outputs).zip(x) {
        y.iter_mut().zip(row).for_each(|(y, w)| *y += factor * w);
    }
    y
}

impl Weights {
    fn new(weights: &[f32], shape: Shape) -> Self {
        let (width, ffn, heads) = (shape.width, shape.ffn, shape.heads);
        // The updates see the BF16 values of the table and the matrices.
        let rounded: Vec<f32> = weights[..shape.gains()].iter().map(|&weight| value(bf16(weight))).collect();
        let turned = |at: usize, outputs: usize, inputs: usize| {
            let mut out = vec![0.0; outputs * inputs];
            for output in 0..outputs {
                (0..inputs).for_each(|input| out[input * outputs + output] = rounded[at + output * inputs + input]);
            }
            out
        };
        let block = |l: usize| {
            let square = |at: usize| turned(at, width, width);
            let (up, down) = (turned(shape.up(l), ffn, width), turned(shape.down(l), width, ffn));
            [square(shape.q(l)), square(shape.k(l)), square(shape.v(l)), square(shape.out(l)), up, down]
        };
        let row = |number: usize| {
            let mut row = rounded[number * width..(number + 1) * width].to_vec();
            normed(&mut row, ROW_EPS as f32);
            row
        };
        let frequencies = shape.base().into_iter().zip(&weights[shape.offsets()..]);
        let frequencies: Vec<f64> = frequencies.map(|(base, &offset)| base * f64::from(offset).exp()).collect();
        let turn = |position: usize| {
            let angle = |frequency: &f64| (position as f64 * frequency).sin_cos();
            frequencies.iter().map(angle).map(|(sine, cosine)| (cosine as f32, sine as f32)).collect()
        };
        let ssmax = shape.ssmax();
        let scale = |at: usize| weights[shape.gains() + at / 3] * ssmax[at % 3] as f32;
        Weights {
            shape,
            table: (0..P).map(row).collect(),
            blocks: (0..shape.layers).map(block).collect(),
            turns: (0..3).map(turn).collect(),
            scales: (0..shape.layers * heads * 3).map(scale).collect(),
        }
    }

    /// Each head of `x` normed and turned by the angles of `position`.
    fn turned(&self, mut x: Vec<f32>, position: usize) -> Vec<f32> {
        let bands = self.shape.bands();
        for head in x.chunks_exact_mut(2 * bands) {
            normed(head, QK_EPS as f32);
            let (first, second) = head.split_at_mut(bands);
            for ((u, w), (cosine, sine)) in first.iter_mut().zip(second).zip(&self.turns[position]) {
                (*u, *w) = (*u * cosine - *w * sine, *w * cosine + *u * sine);
            }
        }
        x
    }

    /// The state of `token` at `position`, after the ones whose keys and values are `before`: after the table and each block,
    /// and its own keys and values.
    fn state(&self, token: usize, position: usize, before: &[&Kept]) -> (Vec<Vec<f32>>, Kept) {
        let (width, size) = (self.shape.width, self.shape.head());
        let gamma = self.shape.gamma() as f32;
        let mut x = self.table[token].clone();
        let (mut states, mut kept) = (vec![x.clone()], Vec::with_capacity(self.shape.layers));
        for (l, [q, k, v, out, up, down]) in self.blocks.iter().enumerate() {
            let query = self.turned(product(q, &x, width), position);
            let own = (self.turned(product(k, &x, width), position), product(v, &x, width));
            let mut mixed = vec![0.0; width];
            for h in 0..self.shape.heads {
                let head = h * size..(h + 1) * size;
                let scale = self.scales[(l * self.shape.heads + h) * 3 + position];
                let sources = || before.iter().map(|kept| &kept[l]).chain([&own]);
                let dot = |key: &[f32]| query[head.clone()].iter().zip(key).map(|(a, b)| a * b).sum::<f32>();
                let scores: Vec<f32> = sources().map(|(key, _)| scale * dot(&key[head.clone()])).collect();
                let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let parts: Vec<f32> = scores.iter().map(|score| (score - top).exp()).collect();
                let total: f32 = parts.iter().sum();
                for ((_, value), part) in sources().zip(parts) {
                    let mixed = mixed[head.clone()].iter_mut().zip(&value[head.clone()]);
                    mixed.for_each(|(m, v)| *m += part / total * v);
                }
            }
            let mut write = product(out, &mixed, width);
            normed(&mut write, ROW_EPS as f32);
            x.iter_mut().zip(&write).for_each(|(x, w)| *x += gamma * w);
            let mut raised = product(up, &x, self.shape.ffn);
            raised.iter_mut().for_each(|u| *u /= 1.0 + (-*u).exp());
            let mut write = product(down, &raised, width);
            normed(&mut write, ROW_EPS as f32);
            x.iter_mut().zip(&write).for_each(|(x, w)| *x += gamma * w);
            kept.push(own);
            states.push(x.clone());
        }
        (states, kept)
    }

    fn scores(&self, x: &[f32]) -> impl Iterator<Item = f32> {
        self.table.iter().map(move |row| row.iter().zip(x).map(|(a, b)| a * b).sum())
    }
}

/// The network over the table.
pub struct Whole {
    /// The 97 scores of each triple, by `a`, then `b` from 1, then `c`.
    pub scores: Vec<f32>,
    /// The states at `b` of each pair, by `a`, then `b` from 1: after the table and each block.
    pub at_b: Vec<Vec<Vec<f32>>>,
}

pub fn whole(weights: &[f32], shape: Shape) -> Whole {
    let weights = Weights::new(weights, shape);
    let numerators: Vec<usize> = (0..P).collect();
    let of = side_by_side(&numerators, |&a| {
        let first = weights.state(a, 0, &[]).1;
        let (mut scores, mut at_b) = (Vec::with_capacity((P - 1) * P * P), Vec::with_capacity(P - 1));
        for b in 1..P {
            let (states, second) = weights.state(b, 1, &[&first]);
            at_b.push(states);
            for c in 0..P {
                scores.extend(weights.scores(&weights.state(c, 2, &[&first, &second]).0[shape.layers]));
            }
        }
        (scores, at_b)
    });
    let (scores, at_b): (Vec<_>, Vec<_>) = of.into_iter().unzip();
    Whole { scores: scores.concat(), at_b: at_b.concat() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::initial;
    use crate::model::{logits, trace};

    /// The scores and the states at `b` are those of the binary64 model of `model.rs`, up to FP32.
    #[test]
    fn the_whole_table_is_that_of_the_reference() {
        let shape = Shape::new(128, 4, 128, 4);
        let mut weights = initial(3, shape);
        weights[shape.gains()..].iter_mut().enumerate().for_each(|(at, weight)| *weight += 0.1 * (at as f32).sin());
        weights[..shape.gains()].iter_mut().for_each(|weight| *weight = value(bf16(*weight)));
        let wide: Vec<f64> = weights.iter().map(|&weight| f64::from(weight)).collect();
        let ready = Weights::new(&weights, shape);
        for [a, b, c] in [[0, 1, 0], [5, 96, 41], [96, 17, 96]] {
            let first = ready.state(a, 0, &[]).1;
            let (at_b, second) = ready.state(b, 1, &[&first]);
            let last = ready.state(c, 2, &[&first, &second]).0.pop().unwrap();
            let tokens = [a as u32, b as u32, c as u32];
            let reference = logits(&wide, shape, &tokens);
            assert!(ready.scores(&last).zip(reference).all(|(own, want)| (f64::from(own) - want).abs() < 2e-3));
            let states = trace(&wide, shape, &tokens[..2]).states;
            for blocks in 0..=4 {
                let reference = &states[2 * blocks][1];
                assert!(at_b[blocks].iter().zip(reference).all(|(&own, want)| (f64::from(own) - want).abs() < 1e-3));
            }
        }
    }
}
