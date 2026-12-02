//! A case of the division grid on one core of the CPU: the model of `Engine::milli_attention_norms` with the grid's
//! Fast AdamW, in FP32. A batch goes through the stack layer by layer in sub-tiles of 16 examples, whose planes keep
//! a feature in a row of 32 lanes: the first token of each example in the first 16, its second in the last 16. A
//! layer's weights stay in the core's caches while all its sub-tiles pass. Only each layer's input is kept: the
//! reverse pass computes the layer's activations again from it. The products are kernite kernels, the rest is Rust
//! that the compiler vectorizes.
//!
//! The arithmetic follows the GPU's operation by operation where that is cheap, but sums run in another order, the
//! per-head and score norms take an exact root where the GPU takes `rsqrt.approx`, the exponentials are a polynomial
//! where the GPU takes `ex2.approx`, and the rotation is computed in FP64: a case on the CPU is not the bits of the
//! same case on the GPU.
mod kernels;
mod layer;
mod ops;
#[cfg(test)]
mod reference;
#[cfg(test)]
mod tests;

use super::{Case, Device, Example, MODULUS};
use crate::engine::{
    MILLI_ATTENTION_MASKS, MILLI_JOINT_QK_NORM, MILLI_KEY_INPUT_FLIP, MILLI_KEY_NORM,
    MILLI_QUERY_INPUT_FLIP, MILLI_QUERY_NORM, MILLI_SCORE_NORM_AFTER, MILLI_SCORE_NORM_BEFORE,
    Parameters, Position, Result, Shape, adamw_corrections,
};
use crate::training::DECAY;
use kernels::{Product, product, transpose};
use layer::{Context, Gradients, Rope, Run, Scratch, Weights};
use ops::{HALF, LANES, Plane, ZERO, exp};

/// Examples in a sub-tile.
const TILE: usize = HALF;
const VOCAB: usize = MODULUS as usize;
const WIDTH: usize = 32;
const BANDS: usize = WIDTH / 2;
const SQUARE: usize = WIDTH * WIDTH;
/// Parameters of a block: Q, K and V, the output, the FFN's two.
const BLOCK: usize = 6 * SQUARE;
/// Sub-tiles of a full batch.
const TILES: usize = super::BATCH / TILE;
/// The logits of a sub-tile's second tokens, a row of 16 per token of the vocabulary.
type Logits = [[f32; HALF]; VOCAB];

/// The attention norm sites of a grid mask.
#[derive(Clone, Copy, Debug)]
pub(super) struct Flags {
    /// Q, K and V, bits 0, 1 and 2, that take the normalized residual input.
    pub parts: u32,
    pub input_norm: bool,
    pub skip: bool,
    pub write: bool,
    pub sum: bool,
    pub q: bool,
    pub k: bool,
    pub v: bool,
    pub context: bool,
    pub scaled: bool,
    pub joint: bool,
    /// The score norm, before the SSMax scale (`true`) or after it.
    pub score: Option<bool>,
}

impl Flags {
    /// The sites of `mask`, which `Engine::milli_attention_norms` accepts.
    pub fn new(mask: u16) -> Result<Flags> {
        if mask >= MILLI_ATTENTION_MASKS {
            return Err(format!(
                "expected attention norm mask 0 through {}",
                MILLI_ATTENTION_MASKS - 1
            )
            .into());
        }
        let bit = |b: u16| mask & b != 0;
        let joint = bit(MILLI_JOINT_QK_NORM);
        let (before, after) = (bit(MILLI_SCORE_NORM_BEFORE), bit(MILLI_SCORE_NORM_AFTER));
        if joint && bit(MILLI_QUERY_NORM | MILLI_KEY_NORM) {
            return Err("joint Q/K RMSNorm and separate Q/K RMSNorm are alternative modes".into());
        }
        if before && after {
            return Err("score RMSNorm can be enabled before or after SSMax scaling".into());
        }
        let parts = if bit(1) { 7 } else { 0 }
            ^ u32::from(bit(MILLI_QUERY_INPUT_FLIP))
            ^ (u32::from(bit(MILLI_KEY_INPUT_FLIP)) << 1);
        Ok(Flags {
            parts,
            input_norm: parts != 0 || bit(32),
            skip: bit(32),
            write: bit(2),
            sum: bit(4),
            q: bit(MILLI_QUERY_NORM),
            k: bit(MILLI_KEY_NORM),
            v: bit(64),
            context: bit(128),
            scaled: bit(256),
            joint,
            score: (before || after).then_some(before),
        })
    }
}

/// `out[j][i] = x[i][j]` of a matrix of `rows` rows of `columns`.
fn transposed(x: &[f32], rows: usize, columns: usize) -> Vec<f32> {
    let mut out = vec![0.0; x.len()];
    for i in 0..rows {
        for j in 0..columns {
            out[j * rows + i] = x[i * columns + j];
        }
    }
    out
}

/// The weights of the block at `at` of `values`, with its SSMax scale.
fn weights(values: &[f32], at: usize, scale: f32) -> Weights<'_> {
    let block = &values[at..at + BLOCK];
    let (qkv, rest) = block.split_at(3 * SQUARE);
    let (output, rest) = rest.split_at(SQUARE);
    let (up, down) = rest.split_at(SQUARE);
    Weights {
        qkv,
        output,
        up,
        down,
        scale,
    }
}

/// The `n` sub-tiles from `from`, and those from `to`, of the tape.
fn pair(tape: &mut [Plane], from: usize, to: usize, n: usize) -> (&[Plane], &mut [Plane]) {
    if from < to {
        let (low, high) = tape.split_at_mut(to);
        (&low[from..from + n], &mut high[..n])
    } else {
        let (low, high) = tape.split_at_mut(from);
        (&high[..n], &mut low[to..to + n])
    }
}

/// A case's model on the CPU: its parameters, Fast AdamW's moments and what a pass needs.
pub(super) struct Model {
    flags: Flags,
    runs: Vec<Run>,
    depth: usize,
    /// `1 / sqrt(2 depth)`, the gain of each residual write.
    gain: f32,
    /// The GPU's layout of the parameters, but each matrix as its output rows of 32 inputs: the token table, the
    /// frequencies from `alpha`, the blocks from `blocks`, the SSMax scales from `scales`.
    values: Vec<f32>,
    gradient: Vec<f32>,
    first: Vec<f32>,
    second: Vec<f32>,
    alpha: usize,
    blocks: usize,
    scales: usize,
    /// The token table with each row RMS-normalized, each row's mean square and inverse root, and the gradient.
    table: Vec<f32>,
    table_norms: Vec<(f32, f32)>,
    table_gradient: Vec<f32>,
    rope: Rope,
    /// The angle of each band at the second position before its learned factor.
    base: [f32; BANDS],
    scratch: Box<Scratch>,
    /// Each layer's input, sub-tile by sub-tile, then the stack's output.
    tape: Vec<Plane>,
    /// The gradient of each sub-tile's residual state.
    grads: Vec<Plane>,
    tokens: Vec<[u32; LANES]>,
    labels: Vec<[u32; TILE]>,
    logits: Box<Logits>,
    rows: Box<Plane>,
}

impl Model {
    /// The model of `mask` at `depth`, initialized as the GPU's engine of `seed` is.
    pub fn new(mask: u16, depth: usize, seed: u32) -> Result<Model> {
        let flags = Flags::new(mask)?;
        let shape = Shape {
            vocab: VOCAB,
            width: WIDTH,
            heads: 1,
            layers: depth,
            max_batch: super::BATCH,
            max_length: super::LENGTH,
            ffn_width: None,
            middle_passes: 1,
        };
        shape.validate()?;
        let (mut values, layout, alpha, absolute) =
            Parameters::initial(shape, seed, Position::LeRope, true, true)?;
        let blocks = alpha + BANDS;
        let scales = blocks + depth * BLOCK;
        if alpha != VOCAB * WIDTH || absolute.is_some() || values.len() != scales + depth {
            return Err("unexpected Capri-Milli parameter layout".into());
        }
        for (l, block) in layout.iter().enumerate() {
            let at = blocks + l * BLOCK;
            if [
                block.qkv,
                block.output,
                block.up,
                block.down,
                block.score_scales,
            ] != [
                at,
                at + 3 * SQUARE,
                at + 4 * SQUARE,
                at + 5 * SQUARE,
                scales + l,
            ] {
                return Err("unexpected Capri-Milli block layout".into());
            }
            let qkv = transposed(&values[at..at + 3 * SQUARE], WIDTH, 3 * WIDTH);
            values[at..at + 3 * SQUARE].copy_from_slice(&qkv);
            for matrix in 3..6 {
                let range = at + matrix * SQUARE..at + (matrix + 1) * SQUARE;
                let t = transposed(&values[range.clone()], WIDTH, WIDTH);
                values[range].copy_from_slice(&t);
            }
        }
        let count = values.len();
        let mut base = [0.0; BANDS];
        for (band, b) in base.iter_mut().enumerate() {
            *b = 1.0 / 10000f32.powf(2.0 * band as f32 / WIDTH as f32);
        }
        let mut model = Model {
            runs: layer::runs(&flags),
            flags,
            depth,
            gain: (2.0 * depth as f32).sqrt().recip(),
            values,
            gradient: vec![0.0; count],
            first: vec![0.0; count],
            second: vec![0.0; count],
            alpha,
            blocks,
            scales,
            table: vec![0.0; VOCAB * WIDTH],
            table_norms: vec![(1.0, 1.0); VOCAB],
            table_gradient: vec![0.0; VOCAB * WIDTH],
            rope: Rope {
                theta: [0.0; BANDS],
                cos: [1.0; BANDS],
                sin: [0.0; BANDS],
            },
            base,
            scratch: Scratch::new(),
            tape: vec![ZERO; (depth + 1).max(2) * TILES],
            grads: vec![ZERO; TILES],
            tokens: vec![[0; LANES]; TILES],
            labels: vec![[0; TILE]; TILES],
            logits: Box::new([[0.0; HALF]; VOCAB]),
            rows: Box::new(ZERO),
        };
        model.refresh();
        Ok(model)
    }

    /// The normalized table and the rotation of the present parameters.
    fn refresh(&mut self) {
        for v in 0..VOCAB {
            let row = &self.values[v * WIDTH..(v + 1) * WIDTH];
            let squares = row.iter().fold(0.0f32, |s, x| x.mul_add(*x, s));
            let sq = squares.mul_add(1.0 / WIDTH as f32, 1e-5);
            let inv = 1.0 / sq.sqrt();
            self.table_norms[v] = (sq, inv);
            for (t, x) in self.table[v * WIDTH..(v + 1) * WIDTH].iter_mut().zip(row) {
                *t = x * inv;
            }
        }
        for b in 0..BANDS {
            let a = f64::from(self.values[self.alpha + b]);
            let theta = f64::from(self.base[b]) * a.exp();
            self.rope.theta[b] = theta as f32;
            self.rope.cos[b] = theta.cos() as f32;
            self.rope.sin[b] = theta.sin() as f32;
        }
    }

    /// Puts `examples`, a positive multiple of 16 and at most a batch, in the sub-tiles' tokens and labels, and gives
    /// the number of sub-tiles.
    fn stage(&mut self, examples: &[Example]) -> usize {
        assert!(
            !examples.is_empty()
                && examples.len().is_multiple_of(TILE)
                && examples.len() <= super::BATCH
        );
        for (t, tile) in examples.chunks(TILE).enumerate() {
            for (e, &[a, b, q]) in tile.iter().enumerate() {
                assert!(a < MODULUS && b < MODULUS && q < MODULUS);
                self.tokens[t][e] = a;
                self.tokens[t][HALF + e] = b;
                self.labels[t][e] = q;
            }
        }
        examples.len() / TILE
    }

    /// The stack's forward pass over `tiles` sub-tiles, from their tokens. Each layer's input stays in the tape
    /// where `keep` says; otherwise the room of the first two layers serves in turn. Gives where the output's first
    /// sub-tile is in the tape.
    fn forward(&mut self, tiles: usize, keep: bool) -> usize {
        let Model {
            flags,
            runs,
            rope,
            gain,
            values,
            blocks,
            scales,
            depth,
            table,
            tape,
            tokens,
            scratch,
            ..
        } = self;
        for (x, tokens) in tape.iter_mut().zip(tokens.iter()).take(tiles) {
            for (l, &token) in tokens.iter().enumerate() {
                let row = &table[token as usize * WIDTH..(token as usize + 1) * WIDTH];
                for (f, &value) in row.iter().enumerate() {
                    x[f][l] = value;
                }
            }
        }
        let c = Context {
            flags,
            runs,
            rope,
            gain: *gain,
        };
        let mut input = 0;
        for l in 0..*depth {
            let output = if keep { (l + 1) * TILES } else { TILES - input };
            let (from, to) = pair(tape, input, output, tiles);
            let w = weights(values, *blocks + l * BLOCK, values[*scales + l]);
            for (x, next) in from.iter().zip(to.iter_mut()) {
                layer::forward(&c, &w, x, scratch, Some(next));
            }
            input = output;
        }
        input
    }

    /// The reverse pass of the stack over `tiles` sub-tiles kept in the tape, from the gradients of its output in
    /// `grads` to those of its input; each layer's parameters' gradients add up in `gradient`.
    fn backward(&mut self, tiles: usize) {
        let Model {
            flags,
            runs,
            rope,
            gain,
            values,
            gradient,
            alpha,
            blocks,
            scales,
            depth,
            tape,
            grads,
            scratch,
            ..
        } = self;
        let c = Context {
            flags,
            runs,
            rope,
            gain: *gain,
        };
        let (low, high) = gradient.split_at_mut(*blocks);
        let alpha: &mut [f32; BANDS] = (&mut low[*alpha..])
            .try_into()
            .expect("frequency gradients");
        let (block_gradients, scale_gradients) = high.split_at_mut(*depth * BLOCK);
        for (l, (block, scale)) in block_gradients
            .chunks_exact_mut(BLOCK)
            .zip(scale_gradients)
            .enumerate()
            .rev()
        {
            let w = weights(values, *blocks + l * BLOCK, values[*scales + l]);
            let (qkv, rest) = block.split_at_mut(3 * SQUARE);
            let (output, rest) = rest.split_at_mut(SQUARE);
            let (up, down) = rest.split_at_mut(SQUARE);
            let mut dw = Gradients {
                qkv,
                output,
                up,
                down,
                scale,
                alpha: &mut *alpha,
            };
            for (x, g) in tape[l * TILES..l * TILES + tiles]
                .iter()
                .zip(grads.iter_mut())
            {
                layer::forward(&c, &w, x, scratch, None);
                layer::backward(&c, &w, x, scratch, g, &mut dw);
            }
        }
    }

    /// The logits of the second tokens of the sub-tile whose stack output is `hidden` in the tape.
    fn head(&mut self, hidden: usize) {
        let p = Product {
            count: WIDTH,
            si: 1,
            sj: WIDTH,
            xs: LANES,
            os: HALF,
            n: VOCAB,
        };
        product(
            self.logits.as_flattened_mut(),
            &self.table,
            &self.tape[hidden].as_flattened()[HALF..],
            p,
            false,
        );
    }

    /// The loss's gradient from the logits of sub-tile `t`, whose stack output is `hidden` in the tape, back to that
    /// output, into `grads`, and to the table, added to its gradient.
    fn head_back(&mut self, t: usize, hidden: usize) {
        let Model {
            table,
            table_gradient,
            tape,
            grads,
            logits,
            rows,
            ..
        } = self;
        let g = &mut grads[t];
        for row in g.iter_mut() {
            row[..HALF].fill(0.0);
        }
        let dlogits = logits.as_flattened();
        let p = Product {
            count: VOCAB,
            si: WIDTH,
            sj: 1,
            xs: HALF,
            os: LANES,
            n: WIDTH,
        };
        product(&mut g.as_flattened_mut()[HALF..], table, dlogits, p, false);
        transpose(
            rows.as_flattened_mut(),
            &tape[hidden].as_flattened()[HALF..],
            HALF,
        );
        for group in 0..2 {
            let p = Product {
                count: HALF,
                si: 1,
                sj: HALF,
                xs: WIDTH,
                os: WIDTH,
                n: VOCAB,
            };
            let x = &rows.as_flattened()[HALF * group..];
            product(&mut table_gradient[HALF * group..], dlogits, x, p, true);
        }
    }

    /// The summed loss of the examples of sub-tile `t` from their logits, and how many it answers correctly. With
    /// `norm`, the logits become the gradient of the loss divided by `norm`. As the GPU's loss: the answer is the
    /// first class of the largest logit, and the loss is `ln(1 + other)` where the label's logit is the largest and
    /// the other classes' share is no more than its own.
    fn cross_entropy(&mut self, t: usize, norm: Option<f32>) -> (f64, usize) {
        let (logits, labels) = (&mut *self.logits, &self.labels[t]);
        let (mut max, mut best) = ([f32::NEG_INFINITY; TILE], [u32::MAX; TILE]);
        for (c, row) in logits.iter().enumerate() {
            for e in 0..TILE {
                if row[e] > max[e] {
                    max[e] = row[e];
                    best[e] = c as u32;
                }
            }
        }
        let chosen: [f32; TILE] = std::array::from_fn(|e| logits[labels[e] as usize][e]);
        let (mut total, mut other) = ([0.0f32; TILE], [0.0f32; TILE]);
        for (c, row) in logits.iter_mut().enumerate() {
            for e in 0..TILE {
                row[e] -= max[e];
            }
            exp(row);
            for e in 0..TILE {
                total[e] += row[e];
                other[e] += if labels[e] == c as u32 { 0.0 } else { row[e] };
            }
        }
        let mut loss = 0.0;
        for e in 0..TILE {
            loss += if chosen[e] == max[e] && other[e] <= 1.0 {
                f64::from(other[e]).ln_1p()
            } else {
                f64::from(total[e]).ln() + f64::from(max[e] - chosen[e])
            };
        }
        let correct = (0..TILE).filter(|&e| best[e] == labels[e]).count();
        if let Some(norm) = norm {
            for (c, row) in logits.iter_mut().enumerate() {
                for e in 0..TILE {
                    let term = if labels[e] == c as u32 {
                        -other[e]
                    } else {
                        row[e]
                    };
                    row[e] = term / total[e] / norm;
                }
            }
        }
        (loss, correct)
    }

    /// The mean loss of `batch` and, in `gradient`, the gradient of that mean.
    fn backprop(&mut self, batch: &[Example]) -> f64 {
        let tiles = self.stage(batch);
        self.gradient.fill(0.0);
        self.table_gradient.fill(0.0);
        let out = self.forward(tiles, true);
        let mut loss = 0.0;
        for t in 0..tiles {
            self.head(out + t);
            loss += self.cross_entropy(t, Some(batch.len() as f32)).0;
            self.head_back(t, out + t);
        }
        self.backward(tiles);
        for (g, tokens) in self.grads.iter().zip(&self.tokens).take(tiles) {
            for (l, &token) in tokens.iter().enumerate() {
                let row =
                    &mut self.table_gradient[token as usize * WIDTH..(token as usize + 1) * WIDTH];
                for (f, d) in row.iter_mut().enumerate() {
                    *d += g[f][l];
                }
            }
        }
        for v in 0..VOCAB {
            let row = v * WIDTH..(v + 1) * WIDTH;
            let (x, d) = (&self.values[row.clone()], &self.table_gradient[row.clone()]);
            let (sq, inv) = self.table_norms[v];
            let dot = x.iter().zip(d).fold(0.0f32, |s, (x, d)| x.mul_add(*d, s));
            let k = dot * (1.0 / WIDTH as f32) / sq;
            for ((out, x), d) in self.gradient[row].iter_mut().zip(x).zip(d) {
                *out = (-x).mul_add(k, *d) * inv;
            }
        }
        loss / batch.len() as f64
    }

    /// LeRoPE §3.1's clipping group as the GPU clips it: the FP64 norm of the frequency gradients divides them where
    /// it is finite and above one. Gives whether it is finite.
    fn clip(&mut self) -> bool {
        let gradient = &mut self.gradient[self.alpha..self.alpha + BANDS];
        let sum = gradient
            .iter()
            .fold(0.0f64, |s, &g| s + f64::from(g) * f64::from(g));
        let norm = sum.sqrt();
        let finite = norm <= f64::MAX;
        if finite && norm > 1.0 {
            let divisor = norm as f32;
            for g in gradient {
                *g /= divisor;
            }
        }
        finite
    }

    /// The Fast AdamW update `step` at `rate`, as the GPU's kernel makes it, with no decay of the frequencies.
    fn adamw(&mut self, step: u32, rate: f32) {
        let [correction1, correction2] = adamw_corrections::<true>(step);
        let frequencies = self.alpha..self.alpha + BANDS;
        for (range, decay) in [
            (0..frequencies.start, DECAY),
            (frequencies.end..self.values.len(), DECAY),
            (frequencies, 0.0),
        ] {
            let values = &mut self.values[range.clone()];
            let (first, second) = (
                &mut self.first[range.clone()],
                &mut self.second[range.clone()],
            );
            let gradient = &self.gradient[range];
            let scale = rate / correction1;
            let keep = 1.0 - rate * decay;
            for (((p, m), v), &g) in values.iter_mut().zip(first).zip(second).zip(gradient) {
                *m = 0.1f32.mul_add(g - *m, *m);
                *v = 0.02f32.mul_add(g * g, *v * 0.98);
                let denominator = v.sqrt() / correction2 + 1e-8;
                *p = *p * keep - *m * scale / denominator;
            }
        }
    }

    /// The update `step`, one-based, of `batch` at `rate`: its mean loss, and whether its frequency gradient was
    /// finite.
    pub fn update(&mut self, step: u32, batch: &[Example], rate: f32) -> (f64, bool) {
        let loss = self.backprop(batch);
        let finite = self.clip();
        self.adamw(step, rate);
        self.refresh();
        (loss, finite)
    }

    /// The held-out score: correct answers and mean loss, a batch at a time.
    pub fn score(&mut self, held_out: &[Example]) -> (usize, f64) {
        let (mut correct, mut loss) = (0, 0.0);
        for chunk in held_out.chunks(super::BATCH) {
            let tiles = self.stage(chunk);
            let out = self.forward(tiles, false);
            for t in 0..tiles {
                self.head(out + t);
                let (l, c) = self.cross_entropy(t, None);
                loss += l;
                correct += c;
            }
        }
        (correct, loss / held_out.len() as f64)
    }
}

/// A case on a core of the CPU: its updates one at a time, stopping after one that is not finite.
pub(super) struct Core {
    model: Model,
}

impl Core {
    pub fn new(case: Case) -> Result<Core> {
        Ok(Core {
            model: Model::new(case.mask, case.depth, case.seed)?,
        })
    }
}

impl Device for Core {
    fn score(&mut self, held_out: &[Example]) -> Result<(usize, f64)> {
        Ok(self.model.score(held_out))
    }

    fn updates(&mut self, first: u32, work: &[(Vec<Example>, f32)]) -> Result<Vec<(f64, bool)>> {
        let mut outcomes = Vec::with_capacity(work.len());
        for (step, (batch, rate)) in (first..).zip(work) {
            let (loss, finite) = self.model.update(step, batch, *rate);
            outcomes.push((loss, finite));
            if !loss.is_finite() || !finite {
                break;
            }
        }
        Ok(outcomes)
    }

    fn gpu(&self) -> Option<String> {
        None
    }
}
