//! Capri-Milli v2 (`experiments/capri_milli_v2`) on the window `a, b, c`, its answer read at `c`.
//! The rows of the table are RMS-normalized and serve both lookup and readout. Each of the
//! `layers` blocks, with `γ = 1/√(2 · layers)`, is
//!
//! ```text
//! x ← x + γ · RMSNorm(Out · attention(x))
//! x ← x + γ · RMSNorm(Down · SiLU(Up · x))
//! ```
//!
//! Attention projects Q, K and V from the raw state. Each head of Q and of K gets its own RMSNorm
//! (`ε = 2⁻²³`), then split-half LeRoPE: band `j` turns at position `t` by
//! `t · 10000^(−2j/head) · e^(offset_j)`, one learned offset per band shared by every layer and head.
//! SSMax scales query `t` by `s · ln(t + e)/√head`, one learned `s` per layer and head; the
//! attention is causal. The other RMSNorms have `ε = 10⁻⁵`. The weights are the table (`tokens ×
//! width`, 97 rows of the numbers and then any others), then per block Q, K, V, Out (`width ×
//! width`, output by input), Up (`ffn × width`) and Down (`width × ffn`), then the SSMax gains
//! (`layers × heads`) and the LeRoPE offsets (`head / 2`).

/// The modulus: the number of classes, and of tokens of the window `a, b, c`.
pub const P: usize = 97;
/// The window `a, b, c`.
pub const POSITIONS: usize = 3;
/// The `ε` of the table rows and of both writes.
pub const ROW_EPS: f64 = 1e-5;
/// The `ε` of each projected Q and K head, `2⁻²³`.
pub const QK_EPS: f64 = 1.0 / 8_388_608.0;
const ROTARY_BASE: f64 = 10_000.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub width: usize,
    pub heads: usize,
    pub ffn: usize,
    pub layers: usize,
    /// The table's rows: the 97 numbers, then any other tokens.
    pub tokens: usize,
    /// The positions of a window.
    pub positions: usize,
    /// The function between Up and Down.
    pub activation: Activation,
}

impl Shape {
    /// A model of the window `a, b, c` of the 97 numbers.
    pub fn new(width: usize, heads: usize, ffn: usize, layers: usize) -> Self {
        Shape { width, heads, ffn, layers, tokens: P, positions: POSITIONS, activation: Activation::Silu }
    }

    /// This model with `activation` between Up and Down.
    pub fn with_activation(self, activation: Activation) -> Self {
        Shape { activation, ..self }
    }

    /// This model with a table of `tokens` rows, over windows of `positions`.
    pub fn window(self, tokens: usize, positions: usize) -> Self {
        Shape { tokens, positions, ..self }
    }

    pub fn head(self) -> usize {
        self.width / self.heads
    }

    pub fn bands(self) -> usize {
        self.head() / 2
    }

    fn block(self) -> usize {
        4 * self.width * self.width + 2 * self.width * self.ffn
    }

    /// The first weight of Q, K, V, Out, Up and Down of block `l`.
    pub fn q(self, l: usize) -> usize {
        self.tokens * self.width + l * self.block()
    }

    pub fn k(self, l: usize) -> usize {
        self.q(l) + self.width * self.width
    }

    pub fn v(self, l: usize) -> usize {
        self.k(l) + self.width * self.width
    }

    pub fn out(self, l: usize) -> usize {
        self.v(l) + self.width * self.width
    }

    pub fn up(self, l: usize) -> usize {
        self.out(l) + self.width * self.width
    }

    pub fn down(self, l: usize) -> usize {
        self.up(l) + self.ffn * self.width
    }

    /// The first SSMax gain, `layers × heads` of them; every weight before it decays.
    pub fn gains(self) -> usize {
        self.q(self.layers)
    }

    pub fn offsets(self) -> usize {
        self.gains() + self.layers * self.heads
    }

    pub fn parameters(self) -> usize {
        self.offsets() + self.bands()
    }

    /// `γ = 1/√(2 · layers)`.
    pub fn gamma(self) -> f64 {
        (2.0 * self.layers as f64).sqrt().recip()
    }

    /// `10000^(−2j/head)` of each band `j`.
    pub fn base(self) -> Vec<f64> {
        (0..self.bands()).map(|j| ROTARY_BASE.powf(-2.0 * j as f64 / self.head() as f64)).collect()
    }

    /// `ln(t + e)/√head` of each position `t`.
    pub fn ssmax(self) -> Vec<f64> {
        (0..self.positions).map(|t| (t as f64 + std::f64::consts::E).ln() / (self.head() as f64).sqrt()).collect()
    }

    /// Checks what the kernels assume: whole heads of even width, an FFN no narrower than the
    /// residual stream, a row of the table for each number, and a window of 2 positions or more.
    pub fn check(self) -> crate::Result<Self> {
        let Shape { width, heads, ffn, layers, tokens, positions, .. } = self;
        if heads == 0 || !width.is_multiple_of(heads) || !self.head().is_multiple_of(2) || layers == 0 || ffn < width {
            return Err(format!("{self:?}: need whole heads of even width, layers ≥ 1, ffn ≥ width").into());
        }
        if tokens < P || positions < 2 {
            return Err(format!("{self:?}: need a token for each of the {P} numbers and 2 positions or more").into());
        }
        Ok(self)
    }
}

pub fn rms_norm(row: &[f64], eps: f64) -> Vec<f64> {
    let mean = row.iter().map(|x| x * x).sum::<f64>() / row.len() as f64;
    let s = (mean + eps).sqrt();
    row.iter().map(|x| x / s).collect()
}

pub fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

/// The bound `c` of Capri-Milli v3's bounded SiLU, as `capri_milli_v3.cu` has it since commit
/// 6c5a72d26 (its recorded runs took 6.07676355567).
pub const SILU_BOUND: f64 = 6.0;

/// Capri-Milli v3's bounded SiLU, `c tanh(x / c) σ(x)`: near 0 SiLU, and never past `c`.
pub fn bounded_silu(x: f64) -> f64 {
    SILU_BOUND * (x / SILU_BOUND).tanh() / (1.0 + (-x).exp())
}

/// The function between Up and Down.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    /// `x σ(x)`, of Capri-Milli v2.
    Silu,
    /// [`bounded_silu`], of Capri-Milli v3.
    BoundedSilu,
}

impl Activation {
    /// The activation of `name`, as `--activation` and `shape.txt` write it.
    pub fn named(name: &str) -> crate::Result<Self> {
        match name {
            "silu" => Ok(Activation::Silu),
            "bounded-silu" => Ok(Activation::BoundedSilu),
            other => Err(format!("unknown activation {other}: silu or bounded-silu").into()),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Activation::Silu => "silu",
            Activation::BoundedSilu => "bounded-silu",
        }
    }

    pub fn of(self, x: f64) -> f64 {
        match self {
            Activation::Silu => silu(x),
            Activation::BoundedSilu => bounded_silu(x),
        }
    }
}

/// `m · x` for `m` stored output by input.
fn apply(m: &[f64], x: &[f64], outputs: usize) -> Vec<f64> {
    let n = x.len();
    (0..outputs).map(|o| m[o * n..(o + 1) * n].iter().zip(x).map(|(a, b)| a * b).sum()).collect()
}

/// Split-half LeRoPE of one head by the angles `theta` of its bands.
pub fn turn(x: &[f64], theta: &[f64]) -> Vec<f64> {
    let b = theta.len();
    let mut y = x.to_vec();
    for (j, &angle) in theta.iter().enumerate() {
        let (c, s) = (angle.cos(), angle.sin());
        y[j] = x[j] * c - x[j + b] * s;
        y[j + b] = x[j + b] * c + x[j] * s;
    }
    y
}

/// The states of a window in binary64: `states[i][t]` is the residual stream at position `t`
/// after `i` writes, the table's row at `i = 0`, then by turns each block's attention and FFN, and
/// `units[l][t]` the `ffn` units of block `l`, `SiLU(Up · x)`.
pub struct Trace {
    pub states: Vec<Vec<Vec<f64>>>,
    pub units: Vec<Vec<Vec<f64>>>,
}

/// The forward pass of `tokens`, the first positions of a window, keeping every state.
pub fn trace(w: &[f64], shape: Shape, tokens: &[u32]) -> Trace {
    let Shape { width: d, heads, ffn, layers, .. } = shape;
    let n = tokens.len();
    let (dh, g) = (shape.head(), shape.gamma());
    let row = |q: usize| rms_norm(&w[q * d..(q + 1) * d], ROW_EPS);
    let mut x: Vec<Vec<f64>> = tokens.iter().map(|&q| row(q as usize)).collect();
    let mut states = vec![x.clone()];
    let mut units = Vec::with_capacity(layers);
    let offsets = &w[shape.offsets()..];
    let frequency: Vec<f64> = shape.base().iter().zip(offsets).map(|(b, o)| b * o.exp()).collect();
    let ssmax = shape.ssmax();
    for l in 0..layers {
        let matrix = |at: usize, rows: usize, cols: usize| &w[at..at + rows * cols];
        let project = |at: usize, x: &[f64]| apply(matrix(at, d, d), x, d);
        let (mut q, mut k) = (vec![vec![0.0; d]; n], vec![vec![0.0; d]; n]);
        let v: Vec<Vec<f64>> = x.iter().map(|x| project(shape.v(l), x)).collect();
        for t in 0..n {
            let theta: Vec<f64> = frequency.iter().map(|f| t as f64 * f).collect();
            let (qt, kt) = (project(shape.q(l), &x[t]), project(shape.k(l), &x[t]));
            for h in 0..heads {
                let head = h * dh..(h + 1) * dh;
                let scale = w[shape.gains() + l * heads + h] * ssmax[t];
                let qh = turn(&rms_norm(&qt[head.clone()], QK_EPS), &theta);
                q[t][head.clone()].iter_mut().zip(qh).for_each(|(a, b)| *a = b * scale);
                k[t][head.clone()].copy_from_slice(&turn(&rms_norm(&kt[head], QK_EPS), &theta));
            }
        }
        let mut acts = Vec::with_capacity(n);
        for t in 0..n {
            let mut mixed = vec![0.0; d];
            for h in 0..heads {
                let head = h * dh..(h + 1) * dh;
                let dot =
                    |u: usize| q[t][head.clone()].iter().zip(&k[u][head.clone()]).map(|(a, b)| a * b).sum::<f64>();
                let scores: Vec<f64> = (0..=t).map(dot).collect();
                let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let total: f64 = scores.iter().map(|s| (s - top).exp()).sum();
                for (u, s) in scores.iter().enumerate() {
                    let p = (s - top).exp() / total;
                    mixed[head.clone()].iter_mut().zip(&v[u][head.clone()]).for_each(|(m, v)| *m += p * v);
                }
            }
            let write = rms_norm(&project(shape.out(l), &mixed), ROW_EPS);
            x[t].iter_mut().zip(write).for_each(|(x, v)| *x += g * v);
        }
        states.push(x.clone());
        for t in 0..n {
            let raised = apply(matrix(shape.up(l), ffn, d), &x[t], ffn);
            let act: Vec<f64> = raised.into_iter().map(|x| shape.activation.of(x)).collect();
            let write = rms_norm(&apply(matrix(shape.down(l), d, ffn), &act, d), ROW_EPS);
            x[t].iter_mut().zip(write).for_each(|(x, v)| *x += g * v);
            acts.push(act);
        }
        states.push(x.clone());
        units.push(acts);
    }
    Trace { states, units }
}

/// The 97 normalized rows of the numbers, which score the classes.
pub fn rows(w: &[f64], shape: Shape) -> Vec<Vec<f64>> {
    let d = shape.width;
    (0..P).map(|q| rms_norm(&w[q * d..(q + 1) * d], ROW_EPS)).collect()
}

/// The 97 scores of the classes for the state `x`, its dot products with `rows`.
pub fn scores(rows: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
    rows.iter().map(|r| r.iter().zip(x).map(|(r, x)| r * x).sum()).collect()
}

/// The 97 logits of the classes, the numbers, read at the last of `tokens`, the first positions of
/// a window, in binary64: the reference the GPU kernels are checked against. As the attention is
/// causal, they are those of that position of the whole window.
#[cfg(test)]
pub fn logits(w: &[f64], shape: Shape, tokens: &[u32]) -> Vec<f64> {
    let trace = trace(w, shape, tokens);
    let last = &trace.states[2 * shape.layers][tokens.len() - 1];
    scores(&rows(w, shape), last)
}

/// The mean cross-entropy of `rows`, `[a, b, c, q]` asked `q` at `c`, in binary64.
#[cfg(test)]
pub fn loss(w: &[f64], shape: Shape, rows: &[crate::data::Row]) -> f64 {
    let asked: Vec<_> = rows.iter().map(|&[a, b, c, q]| (vec![a, b, c], q)).collect();
    loss_of(w, shape, &asked)
}

/// The mean cross-entropy of windows asked a class at their last position, in binary64.
#[cfg(test)]
pub fn loss_of(w: &[f64], shape: Shape, asked: &[(Vec<u32>, u32)]) -> f64 {
    let total: f64 = asked
        .iter()
        .map(|(tokens, q)| {
            let z = logits(w, shape, tokens);
            let top = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            top - z[*q as usize] + z.iter().map(|v| (v - top).exp()).sum::<f64>().ln()
        })
        .sum();
    total / asked.len() as f64
}
