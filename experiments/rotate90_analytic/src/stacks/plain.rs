//! A stack in plain Rust FP64, with the factors of every product rounded to BF16 as the kernels
//! round them, and the gradient of the straight-through FP64 backward pass: it takes the factors
//! unrounded. It shares no code with the kernels.
use crate::Placement;
use crate::data::{P, Row};
use kernite_cuda::bf16;

pub(super) const W: usize = 32;

/// SplitMix64, for the test data.
pub(super) struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
}

/// Equations for the tests.
pub(super) fn rows(count: usize, seed: u64) -> Vec<Row> {
    let mut rng = Rng(seed);
    (0..count)
        .map(|_| [0, 1, 2].map(|_| (rng.next() % P as u64) as u32))
        .collect()
}

/// `x` as the kernels round a factor of a product: to FP32, and then to BF16.
fn rounded(x: f64) -> f64 {
    f64::from(bf16::from_f32(x as f32).to_f32())
}

/// Exact FP64 factors are available for a central-difference check of the adjoints.
pub(super) fn factor<const BF16: bool>(x: f64) -> f64 {
    if BF16 { rounded(x) } else { x }
}

/// `x` after its RMSNorm if it is `on`, and the reciprocal RMS.
pub(super) fn norm(x: &[f64], on: bool) -> (Vec<f64>, f64) {
    if !on {
        return (x.to_vec(), 1.0);
    }
    let mean = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let inv = (mean + 1e-5).sqrt().recip();
    (x.iter().map(|v| v * inv).collect(), inv)
}

/// The gradient before a norm, from the gradient `g` at its output `y`.
pub(super) fn adjoint(g: &[f64], y: &[f64], inv: f64, on: bool) -> Vec<f64> {
    if !on {
        return g.to_vec();
    }
    let mean = g.iter().zip(y).map(|(g, y)| g * y).sum::<f64>() / y.len() as f64;
    g.iter().zip(y).map(|(g, y)| (g - y * mean) * inv).collect()
}

/// What a layer keeps for its backward pass.
struct Layer {
    /// The rows before the norm, the reciprocal RMS, and the rows that the product takes.
    x: Vec<f64>,
    inv_x: f64,
    n: Vec<f64>,
    /// The output of the product, after the pre-ReLU norm if there is one, and its reciprocal RMS.
    pre: Vec<f64>,
    inv_pre: f64,
    /// The output of the ReLU after the branch norm, and its reciprocal RMS.
    act: Vec<f64>,
    inv_act: f64,
}

/// What the readout of a row keeps for its backward pass.
pub(super) struct Head {
    pub h: Vec<f64>,
    inv_h: f64,
    /// The normalized class rows, the scores before their multiplier and the reciprocal RMS of the
    /// scores.
    keys: Vec<Vec<f64>>,
    z: Vec<f64>,
    inv_z: f64,
    /// The multiplier of the scores.
    scale: f64,
}

impl Head {
    /// The largest sum of magnitudes of the products that make a score, after the norm of the scores.
    pub fn size(&self) -> f64 {
        self.keys
            .iter()
            .map(|key| {
                let sum: f64 = self.h.iter().zip(key).map(|(h, k)| (h * k).abs()).sum();
                sum * self.inv_z * self.scale
            })
            .fold(0.0, f64::max)
    }

    /// The scores after their multiplier.
    fn scores(&self) -> Vec<f64> {
        self.z.iter().map(|v| v * self.scale).collect()
    }

    /// Loss, whether the equation is right, and the gap between its two highest scores.
    pub fn score(&self, row: Row) -> (f64, bool, f64) {
        let z = &self.scores();
        let max = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = z.iter().map(|v| (v - max).exp()).sum();
        let first = z.iter().position(|v| *v == max).unwrap();
        let mut sorted = z.clone();
        sorted.sort_by(f64::total_cmp);
        (
            max - z[row[2] as usize] + total.ln(),
            first == row[2] as usize,
            sorted[P - 1] - sorted[P - 2],
        )
    }
}

/// The activations of one row.
struct Pass {
    layers: Vec<Layer>,
    head: Head,
}

/// The weights of a mask in FP64: the rows of E, and then the layers' matrices.
pub(super) struct Plain<'a> {
    pub mask: Placement,
    weights: &'a [f32],
    depth: usize,
    width: usize,
    /// The multiplier of the scores.
    pub logit_scale: f64,
}

impl<'a> Plain<'a> {
    pub fn new(mask: Placement, weights: &'a [f32], depth: usize) -> Self {
        Self::at_width(mask, weights, depth, W)
    }

    pub fn at_width(mask: Placement, weights: &'a [f32], depth: usize, width: usize) -> Self {
        assert_eq!(weights.len(), P * width + depth * width * width);
        Self {
            mask,
            weights,
            depth,
            width,
            logit_scale: 1.0,
        }
    }

    fn on(&self, site: u16) -> bool {
        self.mask.has(site)
    }

    /// Row `q` of E.
    pub fn word(&self, q: usize) -> Vec<f64> {
        self.weights[q * self.width..(q + 1) * self.width]
            .iter()
            .map(|&v| f64::from(v))
            .collect()
    }

    /// Element `(k, j)` of the matrix of a layer.
    fn matrix(&self, layer: usize, k: usize, j: usize) -> f64 {
        f64::from(
            self.weights[P * self.width + layer * self.width * self.width + k * self.width + j],
        )
    }

    fn scale(&self) -> f64 {
        (2.0 * self.depth as f64).sqrt().recip()
    }

    /// E[b] after the rotation by J: the even channel is minus the next, the odd the previous.
    fn rotate(b: &[f64]) -> Vec<f64> {
        (0..b.len())
            .map(|i| if i % 2 == 0 { -b[i ^ 1] } else { b[i ^ 1] })
            .collect()
    }

    /// The rows of the first layer's input.
    pub fn embedding(&self, row: Row) -> Vec<f64> {
        let [a, b, _] = row.map(|v| v as usize);
        let numerator = norm(&self.word(a), self.on(Placement::NUMERATOR)).0;
        let denominator = norm(&self.word(b), self.on(Placement::DENOMINATOR)).0;
        let rotated = Self::rotate(&denominator);
        numerator.iter().zip(&rotated).map(|(a, b)| a + b).collect()
    }

    /// The scores of the last layer's output.
    pub fn head<const BF16: bool>(&self, x: &[f64]) -> Head {
        self.head_of(x, |_, v| factor::<BF16>(v), |_, v| factor::<BF16>(v))
    }

    /// The same with the factors that `hidden` makes of the output's places and `class` of the rows of E,
    /// by their place.
    pub fn head_of(
        &self,
        x: &[f64],
        hidden: impl Fn(usize, f64) -> f64,
        class: impl Fn(usize, f64) -> f64,
    ) -> Head {
        let (h, inv_h) = norm(x, self.on(Placement::HIDDEN));
        let keys: Vec<Vec<f64>> = (0..P)
            .map(|q| norm(&self.word(q), self.on(Placement::CLASS)).0)
            .collect();
        let raw: Vec<f64> = keys
            .iter()
            .enumerate()
            .map(|(q, key)| {
                h.iter()
                    .zip(key)
                    .enumerate()
                    .map(|(c, (h, k))| hidden(c, *h) * class(q * self.width + c, *k))
                    .sum()
            })
            .collect();
        let (z, inv_z) = norm(&raw, self.on(Placement::LOGITS));
        Head {
            h,
            inv_h,
            keys,
            z,
            inv_z,
            scale: self.logit_scale,
        }
    }

    /// The loss of a row in a batch and the gradient at the last layer's output. `keys` takes what
    /// the row adds to the gradient of the class rows.
    pub fn readout(
        &self,
        head: &Head,
        target: usize,
        batch: usize,
        keys: &mut [f64],
    ) -> (f64, Vec<f64>) {
        let z = head.scores();
        let max = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = z.iter().map(|v| (v - max).exp()).sum();
        let loss = (max - z[target] + total.ln()) / batch as f64;
        let mut dz: Vec<f64> = z.iter().map(|v| (v - max).exp() / total).collect();
        // The share of the target less one, which FP64 has no digits of for a share near one.
        let rest = (0..P).filter(|&q| q != target).map(|q| dz[q]).sum::<f64>();
        dz[target] = -rest;
        dz.iter_mut()
            .for_each(|v| *v = *v / batch as f64 * head.scale);
        let dz = adjoint(&dz, &head.z, head.inv_z, self.on(Placement::LOGITS));
        let mut dh = vec![0.0; self.width];
        for q in 0..P {
            for k in 0..self.width {
                dh[k] += dz[q] * head.keys[q][k];
                keys[q * self.width + k] += dz[q] * head.h[k];
            }
        }
        let g = adjoint(&dh, &head.h, head.inv_h, self.on(Placement::HIDDEN));
        (loss, g)
    }

    /// The gradient at a layer's input, from the gradient `dn` at the rows that its product takes
    /// and the gradient `g` at the skip path.
    pub fn input_adjoint(&self, g: &[f64], dn: &[f64], x: &[f64], inv_x: f64) -> Vec<f64> {
        let (ffn, skip) = (self.on(Placement::FFN_INPUT), self.on(Placement::SKIP));
        let (mut through, mut raw) = (vec![0.0; x.len()], vec![0.0; x.len()]);
        for i in 0..x.len() {
            (if ffn { &mut through } else { &mut raw })[i] += dn[i];
            (if skip { &mut through } else { &mut raw })[i] += g[i];
        }
        if !(ffn || skip) {
            return raw;
        }
        let y: Vec<f64> = x.iter().map(|v| v * inv_x).collect();
        let back = adjoint(&through, &y, inv_x, true);
        back.iter().zip(&raw).map(|(a, b)| a + b).collect()
    }

    fn forward<const BF16: bool>(&self, row: Row, scale: f64) -> Pass {
        let mut x = self.embedding(row);
        let mut layers = Vec::new();
        for layer in 0..self.depth {
            let (ffn, skip) = (self.on(Placement::FFN_INPUT), self.on(Placement::SKIP));
            let (normalized, inv_x) = norm(&x, ffn || skip);
            let n = if ffn { normalized.clone() } else { x.clone() };
            let pre: Vec<f64> = (0..self.width)
                .map(|j| {
                    (0..self.width)
                        .map(|k| factor::<BF16>(n[k]) * factor::<BF16>(self.matrix(layer, k, j)))
                        .sum()
                })
                .collect();
            let (pre, inv_pre) = norm(&pre, self.on(Placement::PRE_RELU));
            let act: Vec<f64> = pre.iter().map(|v| v.max(0.0)).collect();
            let (act, inv_act) = norm(&act, self.on(Placement::BRANCH));
            let skipped = if skip { &normalized } else { &x };
            let next = skipped
                .iter()
                .zip(&act)
                .map(|(s, v)| s + scale * v)
                .collect();
            layers.push(Layer {
                x: std::mem::replace(&mut x, next),
                inv_x,
                n,
                pre,
                inv_pre,
                act,
                inv_act,
            });
        }
        let head = self.head::<BF16>(&x);
        Pass { layers, head }
    }

    /// Loss, whether the equation is right, and the gap between its two highest scores.
    pub fn score(&self, row: Row) -> (f64, bool, f64) {
        self.score_at::<true>(row, self.scale())
    }

    pub fn score_at<const BF16: bool>(&self, row: Row, scale: f64) -> (f64, bool, f64) {
        self.forward::<BF16>(row, scale).head.score(row)
    }

    /// Unscaled FFN output propagated through the realized skip gains and final RMSNorm.
    fn propagated_response(&self, pass: &Pass) -> Vec<f64> {
        let mut response = vec![0.0; self.width];
        for layer in &pass.layers {
            let skip = if self.on(Placement::SKIP) {
                layer.inv_x
            } else {
                1.0
            };
            for (total, branch) in response.iter_mut().zip(&layer.act) {
                *total = skip * *total + branch;
            }
        }
        response.iter_mut().for_each(|v| *v *= pass.head.inv_h);
        response
    }

    /// Average the response mean square over the calibration rows and channels.
    pub fn response_energy(&self, rows: &[Row], scale: f64) -> f64 {
        rows.iter()
            .map(|&row| {
                let pass = self.forward::<true>(row, scale);
                self.propagated_response(&pass)
                    .iter()
                    .map(|v| v * v)
                    .sum::<f64>()
            })
            .sum::<f64>()
            / (rows.len() * self.width) as f64
    }

    /// The gradient of the mean cross-entropy over `batch` equations, of which `rows` are some:
    /// the matrices by layer, the rows of E that the keys are, and at the sum of the operands of
    /// each row.
    pub fn gradient(&self, rows: &[Row], batch: usize) -> Gradient {
        self.gradient_at::<true>(rows, batch, self.scale())
    }

    pub fn gradient_at<const BF16: bool>(
        &self,
        rows: &[Row],
        batch: usize,
        scale: f64,
    ) -> Gradient {
        let depth = self.depth;
        let mut gradient = Gradient {
            matrices: vec![0.0; depth * self.width * self.width],
            keys: vec![0.0; P * self.width],
            draws: Vec::with_capacity(rows.len() * self.width),
            scale: vec![0.0; depth],
            loss: 0.0,
        };
        for &row in rows {
            let pass = self.forward::<BF16>(row, scale);
            let (loss, mut g) =
                self.readout(&pass.head, row[2] as usize, batch, &mut gradient.keys);
            gradient.loss += loss;
            for layer in (0..depth).rev() {
                let kept = &pass.layers[layer];
                gradient.scale[layer] += g.iter().zip(&kept.act).map(|(g, b)| g * b).sum::<f64>();
                let mut d: Vec<f64> = g.iter().map(|v| v * scale).collect();
                d = adjoint(&d, &kept.act, kept.inv_act, self.on(Placement::BRANCH));
                for (d, pre) in d.iter_mut().zip(&kept.pre) {
                    if *pre <= 0.0 {
                        *d = 0.0;
                    }
                }
                let dpre = adjoint(&d, &kept.pre, kept.inv_pre, self.on(Placement::PRE_RELU));
                let mut dn = vec![0.0; self.width];
                for k in 0..self.width {
                    for j in 0..self.width {
                        dn[k] += dpre[j] * self.matrix(layer, k, j);
                        gradient.matrices[layer * self.width * self.width + k * self.width + j] +=
                            kept.n[k] * dpre[j];
                    }
                }
                g = self.input_adjoint(&g, &dn, &kept.x, kept.inv_x);
            }
            gradient.draws.extend(g);
        }
        gradient
    }

    /// The gradient of E, from the gradients of the keys and at the operands of `rows`: the
    /// readout takes row `q` of E as its key, and the operands of a row are E[a] and the rotated
    /// E[b]. The gradient of a normalized site comes back through the norm of its row of E.
    pub fn e_gradient(&self, rows: &[Row], gradient: &Gradient) -> Vec<f64> {
        let mut result = vec![0.0; P * self.width];
        for word in 0..P {
            let value = self.word(word);
            let norm_inv = norm(&value, true).1;
            let y: Vec<f64> = value.iter().map(|v| v * norm_inv).collect();
            let mut through = vec![0.0; self.width];
            let mut raw = vec![0.0; self.width];
            let add = |target: &mut [f64], on: bool, through: &mut [f64], raw: &mut [f64]| {
                let into = if on { through } else { raw };
                into.iter_mut().zip(target).for_each(|(a, b)| *a += *b);
            };
            for (index, row) in rows.iter().enumerate() {
                let dx = &gradient.draws[index * self.width..(index + 1) * self.width];
                if row[0] as usize == word {
                    let mut numerator = dx.to_vec();
                    add(
                        &mut numerator,
                        self.on(Placement::NUMERATOR),
                        &mut through,
                        &mut raw,
                    );
                }
                if row[1] as usize == word {
                    // The adjoint of the rotation J, at E[b].
                    let mut denominator: Vec<f64> = (0..self.width)
                        .map(|i| if i % 2 == 0 { dx[i + 1] } else { -dx[i - 1] })
                        .collect();
                    add(
                        &mut denominator,
                        self.on(Placement::DENOMINATOR),
                        &mut through,
                        &mut raw,
                    );
                }
            }
            let mut class = gradient.keys[word * self.width..(word + 1) * self.width].to_vec();
            add(
                &mut class,
                self.on(Placement::CLASS),
                &mut through,
                &mut raw,
            );
            let through = adjoint(&through, &y, norm_inv, true);
            // The norms have an adjoint only if some site of the row is normalized.
            let normalized = self.on(Placement::NUMERATOR)
                || self.on(Placement::DENOMINATOR)
                || self.on(Placement::CLASS);
            for i in 0..self.width {
                result[word * self.width + i] = raw[i] + if normalized { through[i] } else { 0.0 };
            }
        }
        result
    }
}

#[test]
fn propagated_response_recovers_the_residual_readout() {
    use crate::data::{Split, initial};
    let layers = 8;
    let weights = initial(11, W, layers);
    let split = Split::new(11);
    for mask in [Placement(28), Placement(92)] {
        let plain = Plain::new(mask, &weights, layers);
        for &row in &split.train[..8] {
            for scale in [0.044, 0.25, 0.91] {
                let pass = plain.forward::<true>(row, scale);
                let response = plain.propagated_response(&pass);
                let skip =
                    pass.layers.iter().map(|layer| layer.inv_x).product::<f64>() * pass.head.inv_h;
                for (channel, contribution) in response.into_iter().enumerate() {
                    let reconstructed = skip * pass.layers[0].x[channel] + scale * contribution;
                    assert!((pass.head.h[channel] - reconstructed).abs() < 1e-12);
                }
            }
        }
    }
}

/// What the rows of a batch contribute to a gradient.
pub(super) struct Gradient {
    pub matrices: Vec<f64>,
    pub keys: Vec<f64>,
    pub draws: Vec<f64>,
    /// Per-layer contributions to the derivative with respect to the shared FFN scale.
    pub scale: Vec<f64>,
    pub loss: f64,
}

/// The AdamW update of one weight, from its value, the moments and the gradient. `step` is the
/// number of the update, from one.
pub(super) struct Adam {
    pub rate: f64,
    pub decay: f64,
    pub step: u32,
}

impl Adam {
    /// The new value of a weight, and its moments.
    pub fn step(&self, value: f64, m: f64, v: f64, g: f64) -> (f64, f64, f64) {
        let rate = self.rate * (f64::from(self.step) / 10.0).min(1.0);
        let m = m + 0.1 * (g - m);
        let v = 0.98 * v + 0.02 * g * g;
        let step = self.step as i32;
        let (bc1, bc2) = (1.0 - 0.9f64.powi(step), 1.0 - 0.98f64.powi(step));
        let update = rate * m / bc1 / (v.sqrt() / bc2.sqrt() + 1e-8);
        (value * (1.0 - rate * self.decay) - update, m, v)
    }
}
