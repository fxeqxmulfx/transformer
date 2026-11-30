//! FP64 square mask-92 blocks and the hard-routing replay from CapriMini/Lookup.lean.

use super::{Gains, Question, ScaleDepth};
use crate::data::P;

pub(super) const WIDTH: usize = 32;
const EMBEDDINGS: usize = P * WIDTH;
type Row = [f64; WIDTH];

struct Normalized {
    row: Row,
    inverse: f64,
}

impl Normalized {
    fn new(input: &Row) -> Self {
        let mean = input.iter().map(|x| x * x).sum::<f64>() / WIDTH as f64;
        let inverse = (1e-5 + mean).sqrt().recip();
        Self {
            row: input.map(|x| x * inverse),
            inverse,
        }
    }

    fn backward(&self, gradient: &Row) -> Row {
        let coupling = dot(gradient, &self.row) / WIDTH as f64;
        std::array::from_fn(|i| self.inverse * (gradient[i] - self.row[i] * coupling))
    }
}

struct Block {
    input: Normalized,
    pre_relu: Normalized,
}

struct Pass {
    blocks: Vec<Block>,
    value: usize,
    output: Normalized,
}

struct Trace {
    prelude: Block,
    passes: Vec<Pass>,
    coda: Block,
    output: Normalized,
    gains: Gains,
}

pub(super) struct Model<'a> {
    weights: &'a [f64],
    depth: usize,
    scale_depth: ScaleDepth,
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(&x, &y)| x * y).sum()
}

fn add_scaled(dst: &mut [f64], src: &[f64], scale: f64) {
    for (dst, &src) in dst.iter_mut().zip(src) {
        *dst += scale * src;
    }
}

fn argmax(logits: &[f64; P]) -> usize {
    let mut best = 0;
    for q in 1..P {
        if logits[q] > logits[best] {
            best = q;
        }
    }
    best
}

impl<'a> Model<'a> {
    pub(super) fn new(weights: &'a [f64], depth: usize, scale_depth: ScaleDepth) -> Self {
        assert!(depth >= 3);
        assert_eq!(weights.len(), EMBEDDINGS + depth * WIDTH * WIDTH);
        Self {
            weights,
            depth,
            scale_depth,
        }
    }

    fn embedding(&self, key: usize) -> &Row {
        self.weights[key * WIDTH..][..WIDTH].try_into().unwrap()
    }

    fn matrix_offset(layer: usize) -> usize {
        EMBEDDINGS + layer * WIDTH * WIDTH
    }

    fn matrix(&self, layer: usize) -> &[f64] {
        &self.weights[Self::matrix_offset(layer)..][..WIDTH * WIDTH]
    }

    fn block(&self, layer: usize, x: &Row, gain: f64) -> (Row, Block) {
        let input = Normalized::new(x);
        let mut preactivation = [0.0; WIDTH];
        for (&v, row) in input.row.iter().zip(self.matrix(layer).chunks_exact(WIDTH)) {
            add_scaled(&mut preactivation, row, v);
        }
        let pre_relu = Normalized::new(&preactivation);
        let output = std::array::from_fn(|i| input.row[i] + gain * pre_relu.row[i].max(0.0));
        (output, Block { input, pre_relu })
    }

    fn block_backward(
        &self,
        layer: usize,
        block: &Block,
        upstream: &Row,
        gradient: &mut [f64],
        gain: f64,
    ) -> Row {
        let d_activation = std::array::from_fn(|i| {
            if block.pre_relu.row[i] > 0.0 {
                gain * upstream[i]
            } else {
                0.0
            }
        });
        let d_pre = block.pre_relu.backward(&d_activation);
        let mut d_normalized = *upstream;
        let d_matrix = &mut gradient[Self::matrix_offset(layer)..][..WIDTH * WIDTH];
        for (i, (weights, grads)) in self
            .matrix(layer)
            .chunks_exact(WIDTH)
            .zip(d_matrix.chunks_exact_mut(WIDTH))
            .enumerate()
        {
            d_normalized[i] += dot(weights, &d_pre);
            add_scaled(grads, &d_pre, block.input.row[i]);
        }
        block.input.backward(&d_normalized)
    }

    fn logits(&self, normalized: &Normalized) -> [f64; P] {
        std::array::from_fn(|q| dot(&normalized.row, self.embedding(q)))
    }

    fn readout_backward(
        &self,
        normalized: &Normalized,
        target: usize,
        scale: f64,
        gradient: &mut [f64],
    ) -> (Row, f64) {
        let logits = self.logits(normalized);
        let peak = logits[argmax(&logits)];
        let unnormalized = logits.map(|z| (z - peak).exp());
        let sum = unnormalized.iter().sum::<f64>();
        let mut hidden_gradient = [0.0; WIDTH];
        for (q, (probability, word_gradient)) in unnormalized
            .into_iter()
            .zip(gradient[..EMBEDDINGS].chunks_exact_mut(WIDTH))
            .enumerate()
        {
            let dz = scale * (probability / sum - f64::from(q == target));
            add_scaled(&mut hidden_gradient, self.embedding(q), dz);
            add_scaled(word_gradient, &normalized.row, dz);
        }
        (
            normalized.backward(&hidden_gradient),
            scale * (peak - logits[target] + sum.ln()),
        )
    }

    fn forward(&self, question: &Question, count: usize, teacher_forced: bool) -> Trace {
        let gains = self.scale_depth.gains(self.depth, count);
        let (prelude, prelude_block) = self.block(0, self.embedding(question.start), gains.ffn);
        let mut passes: Vec<Pass> = Vec::with_capacity(count);
        let mut key = question.start;
        let mut x = prelude;
        for pass in 0..count {
            let value = question.read(pass, key);
            let retrieved = self.embedding(value);
            x = std::array::from_fn(|i| {
                let signed = if i % 2 == 0 {
                    -retrieved[i + 1]
                } else {
                    retrieved[i - 1]
                };
                prelude[i] + gains.injection * signed
            });
            let mut blocks = Vec::with_capacity(self.depth - 2);
            for layer in 1..self.depth - 1 {
                if let Some(previous) = passes.last() {
                    add_scaled(&mut x, &previous.output.row, gains.injection);
                }
                let (next, trace) = self.block(layer, &x, gains.ffn);
                x = next;
                blocks.push(trace);
            }
            let output = Normalized::new(&x);
            if pass + 1 < count {
                key = if teacher_forced {
                    value
                } else {
                    argmax(&self.logits(&output))
                };
            }
            passes.push(Pass {
                blocks,
                value,
                output,
            });
        }
        let (x, coda) = self.block(self.depth - 1, &x, gains.ffn);
        Trace {
            prelude: prelude_block,
            passes,
            coda,
            output: Normalized::new(&x),
            gains,
        }
    }

    pub(super) fn predict(&self, question: &Question, passes: usize) -> usize {
        let trace = self.forward(question, passes, false);
        argmax(&self.logits(&trace.output))
    }

    /// Train with the correct addresses. The middle readouts learn the next key
    /// and the final readout learns the answer after the last requested hop.
    pub(super) fn accumulate(&self, question: &Question, gradient: &mut [f64]) -> f64 {
        let hops = question.tables.len();
        let trace = self.forward(question, hops, true);
        let gains = trace.gains;
        let last_value = trace.passes.last().unwrap().value;
        let (state_gradient, mut loss) =
            self.readout_backward(&trace.output, last_value, 1.0, gradient);
        let mut d_previous = self.block_backward(
            self.depth - 1,
            &trace.coda,
            &state_gradient,
            gradient,
            gains.ffn,
        );
        let mut d_prelude = [0.0; WIDTH];
        for (index, pass) in trace.passes.iter().enumerate().rev() {
            let (d_key, hop_loss) =
                self.readout_backward(&pass.output, pass.value, 1.0 / hops as f64, gradient);
            loss += hop_loss;
            let mut d_input = d_previous;
            add_scaled(&mut d_input, &d_key, 1.0);
            let mut d_message = [0.0; WIDTH];
            for (j, block) in pass.blocks.iter().enumerate().rev() {
                d_input = self.block_backward(j + 1, block, &d_input, gradient, gains.ffn);
                add_scaled(&mut d_message, &d_input, gains.injection);
            }
            add_scaled(&mut d_prelude, &d_input, 1.0);
            let word = pass.value * WIDTH;
            for i in (0..WIDTH).step_by(2) {
                gradient[word + i] += gains.injection * d_input[i + 1];
                gradient[word + i + 1] -= gains.injection * d_input[i];
            }
            if index > 0 {
                d_previous = trace.passes[index - 1].output.backward(&d_message);
            }
        }
        let d_start = self.block_backward(0, &trace.prelude, &d_prelude, gradient, gains.ffn);
        add_scaled(
            &mut gradient[question.start * WIDTH..][..WIDTH],
            &d_start,
            1.0,
        );
        loss
    }
}
