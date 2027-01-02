//! CAPRI Nano forward and reverse passes on a batch, in binary64.

use crate::data::{BATCH, P, Row};
use crate::kernels::{exp, gemm};

mod affine;
pub(crate) mod scalar;
mod version_two;
pub use affine::Approximation;
pub use version_two::VersionTwo;

pub const EPS: f64 = 1e-5;
/// Classes with padding to whole vectors.
pub const Q: usize = 104;

pub struct Model {
    pub d: usize,
    pub depth: usize,
    pub gain: f64,
}

/// Per-batch memory: traces of the layers, logits and the gradient of the padded table.
pub struct Scratch {
    pub n: Vec<f64>,
    pub y: Vec<f64>,
    pub inv_in: Vec<f64>,
    pub inv_br: Vec<f64>,
    pub x: Vec<f64>,
    pub h: Vec<f64>,
    pub inv_h: Vec<f64>,
    pub z: Vec<f64>,
    pub r: Vec<f64>,
    /// The one probability per row that the label subtraction overwrites.
    pub answer_probabilities: [f64; BATCH],
    u: Vec<f64>,
    t: Vec<f64>,
    tr: Vec<f64>,
    et: Vec<f64>,
    ge: Vec<f64>,
}

fn norm(src: &[f64], dst: &mut [f64], inv: &mut [f64], d: usize) {
    for ((s, o), v) in src.chunks_exact(d).zip(dst.chunks_exact_mut(d)).zip(inv) {
        let m: f64 = s.iter().map(|v| v * v).sum();
        *v = 1.0 / (EPS + m / d as f64).sqrt();
        for (o, s) in o.iter_mut().zip(s) {
            *o = *v * s;
        }
    }
}

fn norm_back(y: &[f64], g: &mut [f64], inv: &[f64], d: usize) {
    for ((y, g), inv) in y.chunks_exact(d).zip(g.chunks_exact_mut(d)).zip(inv) {
        let m: f64 = y.iter().zip(g.iter()).map(|(a, b)| a * b).sum::<f64>() / d as f64;
        for (g, y) in g.iter_mut().zip(y) {
            *g = inv * (*g - y * m);
        }
    }
}

fn tied_input(w: &[f64], rows: &[Row], input: &mut [f64], d: usize) {
    for (r, x) in rows.iter().zip(input.chunks_exact_mut(d)) {
        let (a, e) = (r[0] as usize * d, r[1] as usize * d);
        for i in (0..d).step_by(2) {
            x[i] = w[a + i] - w[e + i + 1];
            x[i + 1] = w[a + i + 1] + w[e + i];
        }
    }
}

impl Model {
    pub fn new(d: usize, depth: usize) -> Self {
        Self { d, depth, gain: 1.0 / (2.0 * depth as f64).sqrt() }
    }
    pub fn size(&self) -> usize {
        P * self.d + self.depth * self.d * self.d
    }
    pub fn scratch(&self) -> Scratch {
        let (d, l, b) = (self.d, self.depth, BATCH);
        let z = |n: usize| vec![0.0; n];
        Scratch {
            n: z(l * b * d),
            y: z(l * b * d),
            inv_in: z(l * b),
            inv_br: z(l * b),
            x: z(b * d),
            h: z(b * d),
            inv_h: z(b),
            z: z(b * Q),
            r: z(b * Q),
            answer_probabilities: [0.0; BATCH],
            u: z(b * d),
            t: z(b * d),
            tr: z(d * d),
            et: z(d * Q),
            ge: z(Q * d),
        }
    }
    /// The traces and the logits of at most `BATCH` rows, padded to a multiple of 4 with the last.
    pub fn forward(&self, w: &[f64], rows: &[Row], s: &mut Scratch) {
        self.forward_control(w, rows, s, 0);
    }

    fn forward_control(&self, w: &[f64], rows: &[Row], s: &mut Scratch, linearized: usize) {
        let (d, b) = (self.d, rows.len());
        tied_input(w, rows, &mut s.x, d);
        for l in 0..self.depth {
            let n = &mut s.n[l * BATCH * d..][..b * d];
            norm(&s.x[..b * d], n, &mut s.inv_in[l * BATCH..], d);
            s.t[..b * d].fill(0.0);
            gemm(&mut s.t, n, &w[P * d + l * d * d..], b, d, d, d, d, d, 1);
            let y = &mut s.y[l * BATCH * d..][..b * d];
            norm(&s.t[..b * d], y, &mut s.inv_br[l * BATCH..], d);
            let odd_only = linearized & (1 << l) != 0;
            for ((x, n), y) in s.x.iter_mut().zip(n).zip(y) {
                let activation = if odd_only { 0.5 * *y } else { y.max(0.0) };
                *x = *n + self.gain * activation;
            }
        }
        norm(&s.x[..b * d], &mut s.h, &mut s.inv_h, d);
        self.readout(w, b, s);
    }

    fn readout(&self, weights: &[f64], batch: usize, scratch: &mut Scratch) {
        let width = self.d;
        for token in 0..P {
            for channel in 0..width {
                scratch.et[channel * Q + token] = weights[token * width + channel];
            }
        }
        scratch.z[..batch * Q].fill(0.0);
        gemm(&mut scratch.z, &scratch.h, &scratch.et, batch, Q, width, Q, Q, width, 1);
    }
    /// The sum of the row gradients into `g`, and the sum of the row losses.
    pub fn gradient(&self, w: &[f64], rows: &[Row], s: &mut Scratch, g: &mut [f64]) -> f64 {
        self.forward(w, rows, s);
        self.cross_entropy_gradient(w, rows, s, g)
    }

    // The logits provide the loss cotangent. The trace and weights
    // supply the linear map that pulls it back to parameter space.
    fn cross_entropy_gradient(&self, w: &[f64], rows: &[Row], s: &mut Scratch, g: &mut [f64]) -> f64 {
        let loss = self.cross_entropy_cotangent(rows, s);
        self.backward(w, rows, s, g, None);
        loss
    }

    fn cross_entropy_cotangent(&self, rows: &[Row], s: &mut Scratch) -> f64 {
        let mut loss = 0.0;
        for (k, row) in rows.iter().enumerate() {
            let (z, r) = (&s.z[k * Q..][..Q], &mut s.r[k * Q..][..Q]);
            let (peak, sum) = Self::probabilities(z, r);
            s.answer_probabilities[k] = r[row[2] as usize];
            r[row[2] as usize] -= 1.0;
            loss += sum.ln() + peak - z[row[2] as usize];
        }
        loss
    }

    /// Stable softmax over the real classes. Padding contributes zero mass.
    pub fn probabilities(scores: &[f64], output: &mut [f64]) -> (f64, f64) {
        let peak = scores[..P].iter().copied().fold(f64::MIN, f64::max);
        exp(output, scores, peak);
        output[P..].fill(0.0);
        let sum: f64 = output.iter().sum();
        let inverse = 1.0 / sum;
        output.iter_mut().for_each(|probability| *probability *= inverse);
        (peak, sum)
    }

    /// Pull back the uniform-minus-label cotangent for each training row.
    pub fn uniform_label_gradient(&self, w: &[f64], rows: &[Row], s: &mut Scratch, g: &mut [f64]) {
        self.forward(w, rows, s);
        for (k, row) in rows.iter().enumerate() {
            let r = &mut s.r[k * Q..][..Q];
            r[..P].fill(1.0 / P as f64);
            r[P..].fill(0.0);
            r[row[2] as usize] -= 1.0;
        }
        self.backward(w, rows, s, g, None);
    }

    fn readout_backward(&self, weights: &[f64], batch: usize, scratch: &mut Scratch, gradient: &mut [f64]) {
        let width = self.d;
        scratch.u[..batch * width].fill(0.0);
        gemm(&mut scratch.u, &scratch.r, weights, batch, width, P, width, width, Q, 1);
        scratch.ge.fill(0.0);
        gemm(&mut scratch.ge, &scratch.r, &scratch.h, Q, width, batch, width, width, 1, Q);
        gradient[..P * width].copy_from_slice(&scratch.ge[..P * width]);
    }

    // The input gradient includes the identity path before this product adds to it.
    fn projection_backward(
        &self,
        weights: &[f64],
        layer: usize,
        batch: usize,
        scratch: &mut Scratch,
        gradient: &mut [f64],
    ) {
        let width = self.d;
        let inputs = &scratch.n[layer * BATCH * width..][..batch * width];
        let start = P * width + layer * width * width;
        let changes = &mut gradient[start..][..width * width];
        changes.fill(0.0);
        gemm(changes, inputs, &scratch.t, width, width, batch, width, width, 1, width);
        for input in 0..width {
            for output in 0..width {
                scratch.tr[output * width + input] = weights[start + input * width + output];
            }
        }
        gemm(&mut scratch.u, &scratch.t, &scratch.tr, batch, width, width, width, width, width, 1);
    }

    fn backward(&self, w: &[f64], rows: &[Row], s: &mut Scratch, g: &mut [f64], gate_trace: Option<&[f64]>) {
        let (d, b) = (self.d, rows.len());
        self.readout_backward(w, b, s, g);
        norm_back(&s.h[..b * d], &mut s.u, &s.inv_h, d);
        for l in (0..self.depth).rev() {
            let offset = l * BATCH * d;
            let y = &s.y[offset..][..b * d];
            let gates = &gate_trace.unwrap_or(&s.y)[offset..][..b * d];
            for ((t, u), gate) in s.t.iter_mut().zip(&s.u).zip(gates) {
                *t = if *gate > 0.0 { self.gain * u } else { 0.0 };
            }
            norm_back(y, &mut s.t, &s.inv_br[l * BATCH..], d);
            self.projection_backward(w, l, b, s, g);
            norm_back(&s.n[offset..][..b * d], &mut s.u, &s.inv_in[l * BATCH..], d);
        }
        self.input_backward(rows, &s.u, g);
    }

    fn input_backward(&self, rows: &[Row], incoming: &[f64], gradient: &mut [f64]) {
        for (row, change) in rows.iter().zip(incoming.chunks_exact(self.d)) {
            let numerator = row[0] as usize * self.d;
            let denominator = row[1] as usize * self.d;
            for channel in (0..self.d).step_by(2) {
                gradient[numerator + channel] += change[channel];
                gradient[numerator + channel + 1] += change[channel + 1];
                gradient[denominator + channel] += change[channel + 1];
                gradient[denominator + channel + 1] -= change[channel];
            }
        }
    }
    /// Visit batch traces after replacing selected ReLUs with their odd part.
    pub fn visit_batches(
        &self,
        w: &[f64],
        rows: &[Row],
        s: &mut Scratch,
        linearized: usize,
        mut stop: impl FnMut(&[Row], &Scratch) -> bool,
    ) {
        for part in rows.chunks(BATCH) {
            let mut padded = part.to_vec();
            while padded.len() % 4 != 0 {
                padded.push(part[0]);
            }
            self.forward_control(w, &padded, s, linearized);
            if stop(part, s) {
                return;
            }
        }
    }
    /// Visit the unpadded logits in input order, stopping when the callback returns true.
    pub fn visit_logits(&self, w: &[f64], rows: &[Row], s: &mut Scratch, mut stop: impl FnMut(Row, &[f64]) -> bool) {
        self.visit_batches(w, rows, s, 0, |part, trace| {
            part.iter().enumerate().any(|(k, &r)| stop(r, &trace.z[k * Q..][..P]))
        });
    }
    /// The gap of each row's answer over its competitors, until `stop` of one.
    pub fn gaps(&self, w: &[f64], rows: &[Row], s: &mut Scratch, mut stop: impl FnMut(f64) -> bool) {
        self.visit_logits(w, rows, s, |r, z| stop(gap(z, r[2] as usize)));
    }
    pub fn score(&self, w: &[f64], rows: &[Row], s: &mut Scratch) -> (usize, f64) {
        let (mut ok, mut worst) = (0, f64::MAX);
        self.gaps(w, rows, s, |g| {
            ok += usize::from(g > 0.0);
            worst = worst.min(g);
            false
        });
        (ok, worst)
    }
    /// Whether every row is answered correctly; stops at the first batch with a wrong one.
    pub fn perfect(&self, w: &[f64], rows: &[Row], s: &mut Scratch) -> bool {
        let mut ok = true;
        self.gaps(w, rows, s, |g| {
            ok &= g > 0.0;
            !ok
        });
        ok
    }
}

pub fn gap(scores: &[f64], answer: usize) -> f64 {
    let rival = scores.iter().enumerate().filter(|&(q, _)| q != answer).fold(f64::MIN, |m, (_, v)| m.max(*v));
    scores[answer] - rival
}
