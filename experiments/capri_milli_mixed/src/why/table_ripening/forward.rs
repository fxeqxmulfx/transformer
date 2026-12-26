//! The network on the processor in FP32, for reading many models without the graphics card: the means over the denominators
//! `b` of what it does at `c` on the triples of one `x = a / b`. The weights are rounded to BF16 as in training, what flows is not.

use crate::data::inverses;
use crate::model::{Activation, P, QK_EPS, ROW_EPS, Shape};
use crate::spectral::over_values;

/// `x · m` for the rows `x` and a matrix stored input by output, into `out`.
fn times(rows: &[f32], matrix: &[f32], inputs: usize, outputs: usize) -> Vec<f32> {
    let mut out = vec![0f32; rows.len() / inputs * outputs];
    for (row, out) in rows.chunks(inputs).zip(out.chunks_mut(outputs)) {
        for (four, lines) in row.chunks(4).zip(matrix.chunks(4 * outputs)) {
            let (one, rest) = lines.split_at(outputs);
            let (two, rest) = rest.split_at(outputs);
            let (three, last) = rest.split_at(outputs);
            let &[a, b, c, d] = four else { unreachable!("widths are multiples of 4") };
            for ((((out, one), two), three), last) in out.iter_mut().zip(one).zip(two).zip(three).zip(last) {
                *out += a * one + b * two + c * three + d * last;
            }
        }
    }
    out
}

fn normalized(row: &mut [f32], epsilon: f64) {
    let mean = row.iter().map(|&value| f64::from(value).powi(2)).sum::<f64>() / row.len() as f64;
    let scale = (mean + epsilon).sqrt().recip() as f32;
    row.iter_mut().for_each(|value| *value *= scale);
}

/// The weights as the kernels round them.
fn rounded(weight: f32) -> f32 {
    crate::tensor::value(crate::tensor::bf16(weight))
}

struct Block {
    query: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    out: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
    /// Of each head.
    gains: Vec<f32>,
}

/// What a position offers the later ones in one block: its keys, normalized and turned, and its values, a row each.
#[derive(Clone, Default)]
struct Offer {
    keys: Vec<f32>,
    values: Vec<f32>,
}

pub(super) struct Network {
    shape: Shape,
    rows: Vec<f32>,
    blocks: Vec<Block>,
    /// The cosine and the sine of each band's angle at each position.
    turns: Vec<Vec<(f32, f32)>>,
}

/// What the network does at `c`, by `x` and `c`, in the mean over the denominators.
pub(super) struct Means {
    /// The scores less their mean over the candidates, by `x`, `c` and the candidate.
    pub(super) scores: Vec<f32>,
    /// Of each block the units after the activation, by `x`, `c` and the unit.
    pub(super) units: Vec<Vec<f32>>,
    /// The stream at `c`: the row, then after each write, by `x`, `c` and the channel.
    pub(super) streams: Vec<Vec<f32>>,
    /// The mean square of the scores over all triples read, and the share of the triples answered right, by pair.
    pub(super) square: f64,
    pub(super) right: Vec<f32>,
}

impl Network {
    pub(super) fn new(weights: &[f32], shape: Shape) -> Self {
        let (width, ffn) = (shape.width, shape.ffn);
        // Stored output by input, wanted input by output.
        let turned = |at: usize, outputs: usize, inputs: usize| -> Vec<f32> {
            (0..inputs * outputs).map(|to| rounded(weights[at + to % outputs * inputs + to / outputs])).collect()
        };
        let mut rows: Vec<f32> = weights[..P * width].iter().map(|&weight| rounded(weight)).collect();
        rows.chunks_mut(width).for_each(|row| normalized(row, ROW_EPS));
        let block = |l: usize| Block {
            query: turned(shape.q(l), width, width),
            key: turned(shape.k(l), width, width),
            value: turned(shape.v(l), width, width),
            out: turned(shape.out(l), width, width),
            up: turned(shape.up(l), ffn, width),
            down: turned(shape.down(l), width, ffn),
            gains: weights[shape.gains() + l * shape.heads..][..shape.heads].to_vec(),
        };
        let offsets = &weights[shape.offsets()..];
        let angle = |position: usize| -> Vec<(f32, f32)> {
            let one = |(base, offset): (&f64, &f32)| {
                let (sine, cosine) = (position as f64 * base * f64::from(*offset).exp()).sin_cos();
                (cosine as f32, sine as f32)
            };
            shape.base().iter().zip(offsets).map(one).collect()
        };
        Network { shape, rows, blocks: (0..shape.layers).map(block).collect(), turns: (0..3).map(angle).collect() }
    }

    /// The heads of queries or keys, each normalized and turned to `position`.
    fn heads(&self, mut projected: Vec<f32>, position: usize) -> Vec<f32> {
        let bands = self.shape.bands();
        for head in projected.chunks_mut(self.shape.head()) {
            normalized(head, QK_EPS);
            let (first, second) = head.split_at_mut(bands);
            for ((a, b), (cosine, sine)) in first.iter_mut().zip(second).zip(&self.turns[position]) {
                (*a, *b) = (*a * cosine - *b * sine, *b * cosine + *a * sine);
            }
        }
        projected
    }

    fn write(&self, stream: &mut [f32], mut written: Vec<f32>) {
        let gamma = self.shape.gamma() as f32;
        for (row, one) in stream.chunks_mut(self.shape.width).zip(written.chunks_mut(self.shape.width)) {
            normalized(one, ROW_EPS);
            row.iter_mut().zip(one).for_each(|(value, one)| *value += gamma * *one);
        }
    }

    /// Takes the rows of `stream`, all at `position` with the same `earlier` positions, through block `l`; `seen` is
    /// given the units and the stream after either write.
    fn through(
        &self,
        l: usize,
        position: usize,
        stream: &mut [f32],
        earlier: &[&Offer],
        mut seen: impl FnMut(&[f32], &[f32], &[f32]),
    ) -> Offer {
        let Shape { width, ffn, .. } = self.shape;
        let (block, head) = (&self.blocks[l], self.shape.head());
        let queries = self.heads(times(stream, &block.query, width, width), position);
        let keys = self.heads(times(stream, &block.key, width, width), position);
        let values = times(stream, &block.value, width, width);
        let mut mixed = vec![0f32; stream.len()];
        for (row, mixed) in mixed.chunks_mut(width).enumerate() {
            let own = row * width..(row + 1) * width;
            for (h, gain) in block.gains.iter().enumerate() {
                let range = h * head..(h + 1) * head;
                let scale = gain * self.shape.ssmax()[position] as f32;
                let query = &queries[own.clone()][range.clone()];
                let offers = earlier
                    .iter()
                    .map(|one| (&one.keys[..], &one.values[..]))
                    .chain([(&keys[own.clone()], &values[own.clone()])]);
                let score =
                    |keys: &[f32]| scale * query.iter().zip(&keys[range.clone()]).map(|(a, b)| a * b).sum::<f32>();
                let scores: Vec<f32> = offers.clone().map(|(keys, _)| score(keys)).collect();
                let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let total: f32 = scores.iter().map(|score| (score - top).exp()).sum();
                for (score, (_, values)) in scores.iter().zip(offers) {
                    let weight = (score - top).exp() / total;
                    mixed[range.clone()]
                        .iter_mut()
                        .zip(&values[range.clone()])
                        .for_each(|(sum, value)| *sum += weight * value);
                }
            }
        }
        self.write(stream, times(&mixed, &block.out, width, width));
        let middle = stream.to_vec();
        let mut units = times(stream, &block.up, width, ffn);
        for unit in &mut units {
            *unit = match self.shape.activation {
                Activation::Silu => *unit / (1.0 + (-*unit).exp()),
                other => other.of(f64::from(*unit)) as f32,
            };
        }
        self.write(stream, times(&units, &block.down, ffn, width));
        seen(&units, &middle, stream);
        Offer { keys, values }
    }

    /// The scores of the rows of `stream` less their mean over the candidates.
    fn scores(&self, stream: &[f32]) -> Vec<f32> {
        let width = self.shape.width;
        let score = |state: &[f32], row: &[f32]| state.iter().zip(row).map(|(a, b)| a * b).sum::<f32>();
        stream
            .chunks(width)
            .flat_map(|state| {
                let scores: Vec<f32> = self.rows.chunks(width).map(|row| score(state, row)).collect();
                let mean = scores.iter().sum::<f32>() / P as f32;
                scores.into_iter().map(move |score| score - mean)
            })
            .collect()
    }

    /// The means over every `step`-th denominator.
    pub(super) fn means(&self, step: usize) -> Means {
        let Shape { width, ffn, layers, .. } = self.shape;
        let nothing = |_: &[f32], _: &[f32], _: &[f32]| ();
        let mut stream = self.rows.clone();
        let first: Vec<Offer> = (0..layers).map(|l| self.through(l, 0, &mut stream, &[], nothing)).collect();
        let row = |offer: &Offer, at: usize| Offer {
            keys: offer.keys[at * width..][..width].to_vec(),
            values: offer.values[at * width..][..width].to_vec(),
        };
        let inverse = inverses();
        let denominators: Vec<usize> = (1..P).step_by(step).collect();
        let states = 2 * layers + 1;
        let by_quotient = over_values(|x| {
            let mut scores = vec![0f32; P * P];
            let mut units = vec![vec![0f32; P * ffn]; layers];
            let mut streams = vec![vec![0f32; P * width]; states];
            let (mut square, mut right) = (0.0, vec![0f32; P]);
            let share = 1.0 / denominators.len() as f32;
            let add = |sums: &mut [f32], values: &[f32]| {
                sums.iter_mut().zip(values).for_each(|(sum, value)| *sum += share * value)
            };
            for &b in &denominators {
                let a = x * b % P;
                debug_assert_eq!(a * inverse[b] as usize % P, x);
                let numerator: Vec<Offer> = first.iter().map(|offer| row(offer, a)).collect();
                let mut stream = self.rows[b * width..][..width].to_vec();
                let denominator: Vec<Offer> =
                    (0..layers).map(|l| self.through(l, 1, &mut stream, &[&numerator[l]], nothing)).collect();
                let mut stream = self.rows.clone();
                add(&mut streams[0], &stream);
                for l in 0..layers {
                    self.through(l, 2, &mut stream, &[&numerator[l], &denominator[l]], |unit, middle, after| {
                        add(&mut units[l], unit);
                        add(&mut streams[2 * l + 1], middle);
                        add(&mut streams[2 * l + 2], after);
                    });
                }
                let one = self.scores(&stream);
                add(&mut scores, &one);
                for (c, row) in one.chunks(P).enumerate() {
                    square += row.iter().map(|&score| f64::from(score).powi(2)).sum::<f64>();
                    let answer = row[(x + c) % P];
                    right[c] += if row.iter().all(|&score| score <= answer) { share } else { 0.0 };
                }
            }
            (scores, units, streams, square, right)
        });
        let count = (P * P * denominators.len() * P) as f64;
        let collect = |of: &dyn Fn(usize) -> Vec<f32>| (0..P).flat_map(of).collect::<Vec<f32>>();
        Means {
            scores: collect(&|x| by_quotient[x].0.clone()),
            units: (0..layers).map(|l| collect(&|x| by_quotient[x].1[l].clone())).collect(),
            streams: (0..states).map(|state| collect(&|x| by_quotient[x].2[state].clone())).collect(),
            square: by_quotient.iter().map(|one| one.3).sum::<f64>() / count,
            right: collect(&|x| by_quotient[x].4.clone()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::initial;
    use crate::model;

    /// The means are those of the binary64 model with the weights rounded alike, scores, units and streams.
    #[test]
    fn the_means_match_the_reference() {
        let shape = Shape::new(128, 4, 128, 2);
        let mut weights = initial(5, shape);
        // Gains and offsets away from 1 and 0.
        weights[shape.gains()..].iter_mut().enumerate().for_each(|(at, one)| *one += 0.1 + 0.03 * (at % 5) as f32);
        let step = 32;
        let means = Network::new(&weights, shape).means(step);
        let exact: Vec<f64> = weights
            .iter()
            .enumerate()
            .map(|(at, &one)| f64::from(if at < shape.gains() { rounded(one) } else { one }))
            .collect();
        let rows = model::rows(&exact, shape);
        for (x, c) in [(0, 5), (13, 96), (96, 0)] {
            let mut scores = vec![0.0; P];
            let (mut units, mut stream) = (vec![0.0; 128], vec![0.0; 128]);
            for b in [1, 33, 65] {
                let trace = model::trace(&exact, shape, &[(x * b % P) as u32, b as u32, c as u32]);
                let one = model::scores(&rows, &trace.states[4][2]);
                let mean = one.iter().sum::<f64>() / P as f64;
                scores.iter_mut().zip(&one).for_each(|(sum, score)| *sum += (score - mean) / 3.0);
                units.iter_mut().zip(&trace.units[1][2]).for_each(|(sum, unit)| *sum += unit / 3.0);
                stream.iter_mut().zip(&trace.states[3][2]).for_each(|(sum, value)| *sum += value / 3.0);
            }
            let close = |got: &[f32], want: &[f64]| got.iter().zip(want).all(|(a, b)| (f64::from(*a) - b).abs() < 1e-4);
            let at = x * P + c;
            assert!(close(&means.scores[at * P..][..P], &scores), "scores at {x} {c}");
            assert!(close(&means.units[1][at * 128..][..128], &units), "units at {x} {c}");
            assert!(close(&means.streams[3][at * 128..][..128], &stream), "stream at {x} {c}");
        }
    }
}
