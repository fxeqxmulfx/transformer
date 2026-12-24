//! Capri-Micro v2 and its weights. The equation `a / b` enters as `x₀ = r_a + J r_b`, where
//! `r_q = RMSNorm(E_q)` is the normalized row of token `q` and `J` turns each pair of channels a
//! quarter, `(u, v) ↦ (−v, u)`. Each of the `depth` blocks adds a normalized, scaled write,
//!
//! ```text
//! x ← x + g · RMSNorm(Down · SiLU(Up · x)),   g = 1/√(2 · depth),
//! ```
//!
//! and the logit of class `q` is `⟨x, r_q⟩`. This is mask 643 of the normalization search, mask 675
//! of Capri-Norm without the RMSNorm after the activation. Mask 647 adds bit 4, the RMSNorm of the
//! block's input: `Up · RMSNorm(x)` in place of `Up · x`. Every RMSNorm has `ε = 10⁻⁵`. The
//! weights are the table `E` (`97 × width`), then `Up` (`width × hidden`) and `Down`
//! (`hidden × width`) of each block, each row after row.

use crate::data::P;

/// The `ε` of every RMSNorm.
pub const RMS_EPS: f64 = 1e-5;

/// What a command line changes in the model beside its size: `--mask 647` and `--bound C`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Variant {
    pub input_norm: bool,
    pub bound: Option<f64>,
}

/// Width of the residual stream, number of blocks, width of the FFN, whether `Up` reads the
/// normalized state (mask 647) or the state itself (mask 643), and the bound `c` of bounded-silu, the
/// activation `c tanh(x/c) σ(x)` of Capri-Milli v3, or none for SiLU.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub width: usize,
    pub depth: usize,
    pub hidden: usize,
    pub input_norm: bool,
    pub bound: Option<f64>,
}

impl Shape {
    /// Mask 643 with SiLU.
    pub fn new(width: usize, depth: usize, hidden: usize) -> Self {
        Self { width, depth, hidden, input_norm: false, bound: None }
    }

    /// `WIDTH DEPTH HIDDEN` of a command line, with what its options change.
    pub fn parse(width: &str, depth: &str, hidden: &str, variant: Variant) -> crate::Result<Self> {
        let Variant { input_norm, bound } = variant;
        Ok(Self { input_norm, bound, ..Self::new(width.parse()?, depth.parse()?, hidden.parse()?) })
    }

    /// The activation between `Up` and `Down`.
    pub fn activate(self, value: f64) -> f64 {
        bounded(self.bound, value) / (1.0 + (-value).exp())
    }

    /// The mask of the normalization search: 643, or 647 with the block's input normalized.
    pub fn mask(self) -> u32 {
        if self.input_norm { 647 } else { 643 }
    }

    /// What `Up` reads: the state `x`, or `RMSNorm(x)` under mask 647.
    pub fn input(self, x: &[f64]) -> Vec<f64> {
        if self.input_norm { rms_norm(x) } else { x.to_vec() }
    }

    pub fn parameters(self) -> usize {
        P * self.width + 2 * self.depth * self.width * self.hidden
    }

    /// The first weight of the table, of `Up` of block `l`, and of its `Down`.
    pub fn up(self, l: usize) -> usize {
        P * self.width + 2 * l * self.width * self.hidden
    }

    pub fn down(self, l: usize) -> usize {
        self.up(l) + self.width * self.hidden
    }

    /// The residual gain, `1/√(2 · depth)`.
    pub fn gain(self) -> f64 {
        (2.0 * self.depth as f64).sqrt().recip()
    }
}

pub fn rms_norm(row: &[f64]) -> Vec<f64> {
    let mean = row.iter().map(|x| x * x).sum::<f64>() / row.len() as f64;
    let s = (mean + RMS_EPS).sqrt();
    row.iter().map(|x| x / s).collect()
}

/// The odd factor of the activation, beside `σ(x)`: `x` in SiLU, `c tanh(x/c)` in bounded-silu.
pub fn bounded(bound: Option<f64>, value: f64) -> f64 {
    bound.map_or(value, |bound| bound * (value / bound).tanh())
}

/// The 97 logits of `a / b`, in binary64: the reference the GPU kernels are checked against.
pub fn logits(w: &[f64], shape: Shape, a: u32, b: u32) -> Vec<f64> {
    let Shape { width, depth, hidden, .. } = shape;
    let row = |q: usize| rms_norm(&w[q * width..(q + 1) * width]);
    let (ra, rb) = (row(a as usize), row(b as usize));
    let mut x: Vec<f64> = (0..width).map(|c| ra[c] + if c % 2 == 0 { -rb[c + 1] } else { rb[c - 1] }).collect();
    let g = shape.gain();
    for l in 0..depth {
        let (up, down) = (&w[shape.up(l)..], &w[shape.down(l)..]);
        let input = shape.input(&x);
        let act: Vec<f64> =
            (0..hidden).map(|k| shape.activate((0..width).map(|j| input[j] * up[j * hidden + k]).sum())).collect();
        let write: Vec<f64> = (0..width).map(|j| (0..hidden).map(|k| act[k] * down[k * width + j]).sum()).collect();
        let write = rms_norm(&write);
        x.iter_mut().zip(write).for_each(|(x, v)| *x += g * v);
    }
    (0..P).map(|q| row(q).iter().zip(&x).map(|(r, x)| r * x).sum()).collect()
}

/// The mean cross-entropy of `rows`.
#[cfg(test)]
pub fn loss(w: &[f64], shape: Shape, rows: &[[u32; 3]]) -> f64 {
    let total: f64 = rows
        .iter()
        .map(|&[a, b, q]| {
            let z = logits(w, shape, a, b);
            let top = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            top - z[q as usize] + z.iter().map(|v| (v - top).exp()).sum::<f64>().ln()
        })
        .sum();
    total / rows.len() as f64
}

/// The pre-activations `Up_l · x` of every block for `a / b`, in binary64, block after block (S7l
/// of `task.md`).
pub fn preactivations(w: &[f64], shape: Shape, a: u32, b: u32) -> Vec<Vec<f64>> {
    trace(w, shape, a, b).into_iter().map(|(pre, _)| pre).collect()
}

/// One block on `a / b`: the pre-activations `Up_l · x`, the raw write `Down_l · SiLU(Up_l · x)`
/// and the scale `s` of its RMSNorm, so that the write is `raw / s` (S11 of `task.md`). Under mask
/// 647, `RMSNorm(x)` stands for `x` in both.
pub struct Block {
    pub pre: Vec<f64>,
    pub raw: Vec<f64>,
    pub scale: f64,
}

/// The input `x₀ = r_a + J r_b` and every block for `a / b`, in binary64.
pub fn blocks(w: &[f64], shape: Shape, a: u32, b: u32) -> (Vec<f64>, Vec<Block>) {
    let Shape { width, depth, hidden, .. } = shape;
    let row = |q: usize| rms_norm(&w[q * width..(q + 1) * width]);
    let (ra, rb) = (row(a as usize), row(b as usize));
    let mut x: Vec<f64> = (0..width).map(|c| ra[c] + if c % 2 == 0 { -rb[c + 1] } else { rb[c - 1] }).collect();
    let x0 = x.clone();
    let g = shape.gain();
    let mut blocks = Vec::with_capacity(depth);
    for l in 0..depth {
        let (up, down) = (&w[shape.up(l)..], &w[shape.down(l)..]);
        let input = shape.input(&x);
        let pre: Vec<f64> = (0..hidden).map(|k| (0..width).map(|j| input[j] * up[j * hidden + k]).sum()).collect();
        let raw: Vec<f64> =
            (0..width).map(|j| (0..hidden).map(|k| shape.activate(pre[k]) * down[k * width + j]).sum()).collect();
        let scale = (raw.iter().map(|v| v * v).sum::<f64>() / width as f64 + RMS_EPS).sqrt();
        x.iter_mut().zip(&raw).for_each(|(x, v)| *x += g * (v / scale));
        blocks.push(Block { pre, raw, scale });
    }
    (x0, blocks)
}

/// For each block, the pre-activations `Up_l · x` and the normalized write
/// `RMSNorm(Down_l · SiLU(Up_l · x))` for `a / b`, in binary64 (S9 of `task.md`).
pub fn trace(w: &[f64], shape: Shape, a: u32, b: u32) -> Vec<(Vec<f64>, Vec<f64>)> {
    blocks(w, shape, a, b)
        .1
        .into_iter()
        .map(|block| {
            let write = block.raw.iter().map(|v| v / block.scale).collect();
            (block.pre, write)
        })
        .collect()
}
