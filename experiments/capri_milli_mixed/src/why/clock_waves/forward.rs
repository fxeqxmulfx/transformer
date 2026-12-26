//! The forward pass of `model.rs` in FP32 on the processor, for many windows of the table at once. The attention is
//! causal, so position 0 is run once for each `a`, position 1 once for each pair `(a, b)`, and only position 2 once for
//! each window. It needs no turn on the graphics card.

use crate::model::{Activation, P, QK_EPS, ROW_EPS, Shape};

/// `output += input · matrix`, the matrix stored input by output.
#[target_feature(enable = "avx2,fma")]
fn add_product(matrix: &[f32], input: &[f32], output: &mut [f32]) {
    let width = output.len();
    let mut rows = matrix.chunks_exact(4 * width);
    let mut inputs = input.chunks_exact(4);
    for (four, values) in (&mut rows).zip(&mut inputs) {
        let (first, rest) = four.split_at(width);
        let (second, rest) = rest.split_at(width);
        let (third, fourth) = rest.split_at(width);
        for ((((sum, first), second), third), fourth) in output.iter_mut().zip(first).zip(second).zip(third).zip(fourth)
        {
            let two = values[0].mul_add(*first, *sum);
            let three = values[1].mul_add(*second, two);
            *sum = values[3].mul_add(*fourth, values[2].mul_add(*third, three));
        }
    }
    for (row, &value) in rows.remainder().chunks_exact(width).zip(inputs.remainder()) {
        output.iter_mut().zip(row).for_each(|(sum, weight)| *sum = value.mul_add(*weight, *sum));
    }
}

#[target_feature(enable = "avx2,fma")]
fn norm(row: &mut [f32], eps: f64) {
    let mut lanes = [0f32; 8];
    for eight in row.chunks_exact(8) {
        lanes.iter_mut().zip(eight).for_each(|(sum, value)| *sum = value.mul_add(*value, *sum));
    }
    let mean = lanes.iter().map(|&sum| f64::from(sum)).sum::<f64>() / row.len() as f64;
    let scale = ((mean + eps).sqrt().recip()) as f32;
    row.iter_mut().for_each(|value| *value *= scale);
}

fn turned(matrix: &[f32], outputs: usize, inputs: usize) -> Vec<f32> {
    let mut out = vec![0.0; matrix.len()];
    for output in 0..outputs {
        for input in 0..inputs {
            out[input * outputs + output] = matrix[output * inputs + input];
        }
    }
    out
}

struct Block {
    queries: Vec<f32>,
    keys: Vec<f32>,
    values: Vec<f32>,
    out: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
    gains: Vec<f32>,
}

/// The weights of a model, each matrix stored input by output, and its normalized rows.
pub(super) struct Forward {
    shape: Shape,
    blocks: Vec<Block>,
    rows: Vec<f32>,
    /// The rows of the 97 numbers, channel by number: a state times it gives the scores.
    readout: Vec<f32>,
    /// The cosine and the sine of the angle of each band at each position.
    angles: Vec<Vec<(f32, f32)>>,
}

/// The keys and values that a position leaves for the ones after it, of each block.
type Left = Vec<(Vec<f32>, Vec<f32>)>;

impl Forward {
    pub(super) fn new(weights: &[f32], shape: Shape) -> Self {
        let width = shape.width;
        let square = |at: usize| turned(&weights[at..at + width * width], width, width);
        let blocks = (0..shape.layers)
            .map(|layer| Block {
                queries: square(shape.q(layer)),
                keys: square(shape.k(layer)),
                values: square(shape.v(layer)),
                out: square(shape.out(layer)),
                up: turned(&weights[shape.up(layer)..shape.down(layer)], shape.ffn, width),
                down: turned(&weights[shape.down(layer)..shape.down(layer) + width * shape.ffn], width, shape.ffn),
                gains: weights[shape.gains() + layer * shape.heads..][..shape.heads].to_vec(),
            })
            .collect();
        let mut rows = weights[..P * width].to_vec();
        assert!(
            is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"),
            "needs a processor with AVX2 and FMA"
        );
        assert!(shape.head().is_multiple_of(8), "needs heads of whole vectors");
        // SAFETY: the processor has both.
        rows.chunks_mut(width).for_each(|row| unsafe { norm(row, ROW_EPS) });
        let offsets = &weights[shape.offsets()..];
        let angles = (0..shape.positions)
            .map(|position| {
                let angle = |(base, offset): (&f64, &f32)| position as f64 * base * f64::from(*offset).exp();
                shape
                    .base()
                    .iter()
                    .zip(offsets)
                    .map(angle)
                    .map(|angle| (angle.cos() as f32, angle.sin() as f32))
                    .collect()
            })
            .collect();
        Forward { shape, blocks, readout: turned(&rows, P, width), rows, angles }
    }

    /// Runs `token` at the position after those that left `before`: its last state, and what it leaves. The states after every block go to the end of
    /// `after`, if given.
    #[target_feature(enable = "avx2,fma")]
    fn step(&self, token: usize, before: &[&Left], mut after: Option<&mut Vec<f32>>) -> (Vec<f32>, Left) {
        let (width, heads, head, bands) = (self.shape.width, self.shape.heads, self.shape.head(), self.shape.bands());
        let (position, gamma) = (before.len(), self.shape.gamma() as f32);
        let reach = self.shape.ssmax()[position] as f32;
        let mut state = self.rows[token * width..][..width].to_vec();
        let mut left = Vec::with_capacity(self.blocks.len());
        let turn = |projected: &mut [f32]| {
            for part in projected.chunks_mut(head) {
                norm(part, QK_EPS);
                let (low, high) = part.split_at_mut(bands);
                for ((low, high), (cosine, sine)) in low.iter_mut().zip(high).zip(&self.angles[position]) {
                    (*low, *high) = (*low * cosine - *high * sine, *high * cosine + *low * sine);
                }
            }
        };
        for (layer, block) in self.blocks.iter().enumerate() {
            let project = |matrix: &[f32]| {
                let mut out = vec![0f32; width];
                add_product(matrix, &state, &mut out);
                out
            };
            let (mut query, mut key, value) = (project(&block.queries), project(&block.keys), project(&block.values));
            turn(&mut query);
            turn(&mut key);
            let mut mixed = vec![0f32; width];
            for part in 0..heads {
                let range = part * head..(part + 1) * head;
                let sources: Vec<(&[f32], &[f32])> = before
                    .iter()
                    .map(|left| (&left[layer].0[range.clone()], &left[layer].1[range.clone()]))
                    .chain([(&key[range.clone()], &value[range.clone()])])
                    .collect();
                let own = &query[range.clone()];
                let scores: Vec<f32> = sources
                    .iter()
                    .map(|(key, _)| own.iter().zip(*key).map(|(a, b)| a * b).sum::<f32>() * block.gains[part] * reach)
                    .collect();
                let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let shares: Vec<f32> = scores.iter().map(|score| (score - top).exp()).collect();
                let total: f32 = shares.iter().sum();
                for (share, (_, value)) in shares.iter().zip(&sources) {
                    mixed[range.clone()].iter_mut().zip(*value).for_each(|(sum, value)| *sum += share / total * value);
                }
            }
            let mut write = vec![0f32; width];
            add_product(&block.out, &mixed, &mut write);
            norm(&mut write, ROW_EPS);
            state.iter_mut().zip(&write).for_each(|(state, write)| *state += gamma * write);
            let mut units = vec![0f32; self.shape.ffn];
            add_product(&block.up, &state, &mut units);
            match self.shape.activation {
                Activation::Silu => units.iter_mut().for_each(|unit| *unit /= 1.0 + (-*unit).exp()),
                other => units.iter_mut().for_each(|unit| *unit = other.of(f64::from(*unit)) as f32),
            }
            write.fill(0.0);
            add_product(&block.down, &units, &mut write);
            norm(&mut write, ROW_EPS);
            state.iter_mut().zip(&write).for_each(|(state, write)| *state += gamma * write);
            left.push((key, value));
            if let Some(after) = after.as_mut() {
                after.extend(&state);
            }
        }
        (state, left)
    }

    /// The 97 scores of each window `[a, b, c]`, one window after the other, on as many threads as the process may use.
    pub(super) fn scores(&self, windows: &[[u32; 3]]) -> Vec<f32> {
        self.at_the_end(windows, P, &|token, before, out| {
            // SAFETY: `new` checked that the processor has what they need.
            let state = unsafe { self.step(token, before, None) }.0;
            // SAFETY: as above.
            unsafe { add_product(&self.readout, &state, out) };
        })
    }

    /// The states at `c` of each window after every block, block by block.
    pub(super) fn states(&self, windows: &[[u32; 3]]) -> Vec<f32> {
        let count = self.blocks.len() * self.shape.width;
        self.at_the_end(windows, count, &|token, before, out| {
            let mut after = Vec::with_capacity(count);
            // SAFETY: `new` checked that the processor has what it needs.
            unsafe { self.step(token, before, Some(&mut after)) };
            out.copy_from_slice(&after);
        })
    }

    /// What `read` writes, `count` numbers of each window, of its last token and of what the two before it leave.
    fn at_the_end(
        &self,
        windows: &[[u32; 3]],
        count: usize,
        read: &(dyn Fn(usize, &[&Left], &mut [f32]) + Sync),
    ) -> Vec<f32> {
        // SAFETY: `new` checked that the processor has what they need.
        let step = |token: usize, before: &[&Left]| unsafe { self.step(token, before, None) };
        let first: Vec<Left> = (0..P).map(|a| step(a, &[]).1).collect();
        let threads = std::thread::available_parallelism().map_or(1, |count| count.get());
        let mut pairs: Vec<usize> = windows.iter().map(|&[a, b, _]| a as usize * P + b as usize).collect();
        pairs.sort_unstable();
        pairs.dedup();
        let shares = |count: usize| count.div_ceil(threads).max(1);
        let mut second: Vec<Option<Left>> = (0..P * P).map(|_| None).collect();
        let done: Vec<(usize, Left)> = std::thread::scope(|scope| {
            let workers: Vec<_> = pairs
                .chunks(shares(pairs.len()))
                .map(|some| {
                    let first = &first;
                    scope.spawn(move || -> Vec<(usize, Left)> {
                        some.iter().map(|&pair| (pair, step(pair % P, &[&first[pair / P]]).1)).collect()
                    })
                })
                .collect();
            workers.into_iter().flat_map(|worker| worker.join().unwrap()).collect()
        });
        done.into_iter().for_each(|(pair, left)| second[pair] = Some(left));
        let mut out = vec![0f32; windows.len() * count];
        let size = shares(windows.len());
        std::thread::scope(|scope| {
            for (some, out) in windows.chunks(size).zip(out.chunks_mut(size * count)) {
                let (first, second) = (&first, &second);
                scope.spawn(move || {
                    for (&[a, b, c], out) in some.iter().zip(out.chunks_mut(count)) {
                        let (a, b) = (a as usize, b as usize);
                        read(c as usize, &[&first[a], second[a * P + b].as_ref().unwrap()], out);
                    }
                });
            }
        });
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::initial;

    /// The scores are those of the binary64 reference.
    #[test]
    fn the_scores_are_the_references() {
        let shape = Shape::new(128, 4, 128, 4);
        let mut weights = initial(9, shape);
        let end = weights.len();
        weights[shape.gains()..].iter_mut().zip(1..).for_each(|(weight, at)| *weight += 0.01 * at as f32);
        assert_eq!(end, weights.len());
        let windows = [[3, 5, 7], [0, 1, 96], [96, 96, 0], [3, 5, 8], [50, 49, 48]];
        let scores = Forward::new(&weights, shape).scores(&windows);
        let exact: Vec<f64> = weights.iter().map(|&weight| f64::from(weight)).collect();
        for (window, scores) in windows.iter().zip(scores.chunks(P)) {
            for (score, wanted) in scores.iter().zip(crate::model::logits(&exact, shape, window)) {
                assert!((f64::from(*score) - wanted).abs() < 2e-3, "{window:?}: {score} for {wanted}");
            }
        }
    }
}
