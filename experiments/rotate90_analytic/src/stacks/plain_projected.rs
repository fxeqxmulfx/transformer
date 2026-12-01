//! A projected stack in plain Rust FP64: `score` with four tiles and the gradients of
//! `train_projected`. The factors of every product of the forward pass are rounded to BF16, and
//! the backward pass takes them unrounded. It shares no code with the kernels.
use super::plain::{Gradient, Plain, W, adjoint, factor, norm};
use crate::Placement;
use crate::data::{P, Row};
use kernite_cuda::bf16;

/// Columns between the projections.
const H: usize = 2 * W;
/// Weights of a layer: Up, 32 by 64, and Down, 64 by 32, row by row.
const LAYER: usize = 2 * W * H;

/// What a layer keeps for its backward pass.
struct Layer {
    x: Vec<f64>,
    inv_x: f64,
    n: Vec<f64>,
    /// The inner columns before and after the activation, including the optional norms.
    pre: Vec<f64>,
    inv_pre: f64,
    act: Vec<f64>,
    inv_act: f64,
    /// The output of Down after its norm.
    write: Vec<f64>,
    inv_write: f64,
    gain: Option<(Vec<f64>, f64)>,
    post: Option<(Vec<f64>, f64)>,
}

/// The row factors of the products: of Up, of Down, and of the class rows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Kind {
    Normalized,
    Rectified,
    Hidden,
}

/// A factor of a row, by its place. The readout comes after the last layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Turn {
    layer: usize,
    kind: Kind,
    place: usize,
}

/// The weights of a mask, with the matrices row by row.
pub(super) struct Projected<'a> {
    words: Plain<'a>,
    matrices: &'a [f32],
    depth: usize,
    exact: bool,
    /// Factors that are rounded to the other side of them.
    turns: Vec<Turn>,
    /// The rounded class rows, if they are not the ones that FP64 rounds.
    classes: Option<&'a [f64]>,
}

impl<'a> Projected<'a> {
    pub fn new(mask: Placement, weights: &'a [f32], depth: usize) -> Self {
        assert_eq!(weights.len(), P * W + depth * LAYER);
        let (words, matrices) = weights.split_at(P * W);
        Self {
            words: Plain::new(mask, words, 0),
            matrices,
            depth,
            exact: false,
            turns: Vec::new(),
            classes: None,
        }
    }

    /// The products without any rounding of their factors, in FP64.
    pub fn exact(mut self) -> Self {
        self.exact = true;
        self
    }

    /// Round the factors at the turns to the BF16 number on the other side of them.
    pub fn turned(mut self, turns: &[Turn]) -> Self {
        self.turns = turns.to_vec();
        self
    }

    /// Take the kernel's rounded class rows, by class and channel.
    pub fn with_classes(mut self, classes: &'a [f64]) -> Self {
        self.classes = Some(classes);
        self
    }

    /// The factor of a row's products that is `x`, at a place that may turn.
    fn at(&self, layer: usize, kind: Kind, place: usize, x: f64) -> f64 {
        let near = self.factor(x);
        if !self.turns.contains(&Turn { layer, kind, place }) {
            return near;
        }
        // Bits next to each other are numbers next to each other, by magnitude.
        let bits = bf16::from_f32(x as f32).to_bits();
        let other = if near.abs() > x.abs() {
            bits - 1
        } else {
            bits + 1
        };
        f64::from(bf16::from_bits(other).to_f32())
    }

    fn factor(&self, x: f64) -> f64 {
        if self.exact {
            factor::<false>(x)
        } else {
            factor::<true>(x)
        }
    }

    fn head(&self, x: &[f64]) -> super::plain::Head {
        self.words.head_of(
            x,
            |c, v| self.at(self.depth, Kind::Hidden, c, v),
            |place, v| match self.classes {
                Some(classes) => classes[place],
                None => self.factor(v),
            },
        )
    }

    fn on(&self, site: u16) -> bool {
        self.words.mask.has(site)
    }

    fn up(&self, layer: usize, channel: usize, column: usize) -> f64 {
        f64::from(self.matrices[layer * LAYER + channel * H + column])
    }

    fn down(&self, layer: usize, column: usize, channel: usize) -> f64 {
        f64::from(self.matrices[layer * LAYER + W * H + column * W + channel])
    }

    fn embedding(&self, row: Row) -> (Vec<f64>, f64) {
        norm(&self.words.embedding(row), self.on(Placement::OPERAND_SUM))
    }

    fn layer(&self, layer: usize, x: &[f64], scale: f64) -> (Layer, Vec<f64>) {
        let (ffn, skip) = (self.on(Placement::FFN_INPUT), self.on(Placement::SKIP));
        let (normalized, inv_x) = norm(x, ffn || skip);
        let n = if ffn { normalized.clone() } else { x.to_vec() };
        let pre: Vec<f64> = (0..H)
            .map(|j| {
                (0..W)
                    .map(|k| {
                        self.at(layer, Kind::Normalized, k, n[k])
                            * self.factor(self.up(layer, k, j))
                    })
                    .sum()
            })
            .collect();
        let (pre, inv_pre) = norm(&pre, self.on(Placement::PRE_RELU));
        let activated: Vec<f64> = if self.on(Placement::SILU) {
            pre.iter().map(|&x| x / (1.0 + (-x).exp())).collect()
        } else {
            pre.iter().map(|v| v.max(0.0)).collect()
        };
        let (act, inv_act) = norm(&activated, self.on(Placement::BRANCH));
        let write: Vec<f64> = (0..W)
            .map(|o| {
                (0..H)
                    .map(|i| {
                        self.at(layer, Kind::Rectified, i, act[i])
                            * self.factor(self.down(layer, i, o))
                    })
                    .sum()
            })
            .collect();
        let (write, inv_write) = norm(&write, self.on(Placement::DOWN_OUTPUT));
        let gain = self.on(Placement::AFTER_GAIN).then(|| {
            let scaled: Vec<_> = write.iter().map(|w| scale * w).collect();
            norm(&scaled, true)
        });
        let (added, multiplier) = if let Some((normalized, _)) = &gain {
            (normalized, 1.0)
        } else {
            (&write, scale)
        };
        let skipped = if skip { &normalized } else { x };
        let mut next: Vec<_> = skipped
            .iter()
            .zip(added)
            .map(|(s, w)| s + multiplier * w)
            .collect();
        let post = if self.on(Placement::POST_ADD) {
            let (normalized, inverse) = norm(&next, true);
            next = normalized.clone();
            Some((normalized, inverse))
        } else {
            None
        };
        let kept = Layer {
            x: x.to_vec(),
            inv_x,
            n,
            pre,
            inv_pre,
            act,
            inv_act,
            write,
            inv_write,
            gain,
            post,
        };
        (kept, next)
    }

    /// Loss, whether the equation is right, and the gap between its two highest scores.
    pub fn score(&self, row: Row, scale: f64) -> (f64, bool, f64) {
        let mut x = self.embedding(row).0;
        for layer in 0..self.depth {
            x = self.layer(layer, &x, scale).1;
        }
        self.head(&x).score(row)
    }

    /// The gradient of the mean cross-entropy over the rows: the matrices by layer, row by row,
    /// the rows of E that the keys are, and at the sum of the operands of each row.
    pub fn gradient(&self, rows: &[Row], scale: f64) -> Gradient {
        let mut gradient = Gradient {
            matrices: vec![0.0; self.depth * LAYER],
            keys: vec![0.0; P * W],
            draws: Vec::with_capacity(rows.len() * W),
            scale: Vec::new(),
            loss: 0.0,
        };
        for &row in rows {
            let (input, inverse) = self.embedding(row);
            let mut x = input.clone();
            let mut layers = Vec::new();
            for layer in 0..self.depth {
                let (kept, next) = self.layer(layer, &x, scale);
                layers.push(kept);
                x = next;
            }
            let head = self.head(&x);
            let (loss, mut g) =
                self.words
                    .readout(&head, row[2] as usize, rows.len(), &mut gradient.keys);
            gradient.loss += loss;
            for (layer, kept) in layers.iter().enumerate().rev() {
                if let Some((normalized, inverse)) = &kept.post {
                    g = adjoint(&g, normalized, *inverse, true);
                }
                let matrices = &mut gradient.matrices[layer * LAYER..][..LAYER];
                let mut d = if let Some((normalized, inverse)) = &kept.gain {
                    adjoint(&g, normalized, *inverse, true)
                } else {
                    g.clone()
                };
                for value in &mut d {
                    *value *= scale;
                }
                let dwrite = adjoint(
                    &d,
                    &kept.write,
                    kept.inv_write,
                    self.on(Placement::DOWN_OUTPUT),
                );
                let mut dact = vec![0.0; H];
                for i in 0..H {
                    for o in 0..W {
                        dact[i] += dwrite[o] * self.down(layer, i, o);
                        matrices[W * H + i * W + o] += kept.act[i] * dwrite[o];
                    }
                }
                let mut d = adjoint(&dact, &kept.act, kept.inv_act, self.on(Placement::BRANCH));
                for (d, &x) in d.iter_mut().zip(&kept.pre) {
                    if self.on(Placement::SILU) {
                        let p = 1.0 / (1.0 + (-x).exp());
                        *d *= p * (1.0 + x * (1.0 - p));
                    } else if x <= 0.0 {
                        *d = 0.0;
                    }
                }
                let dpre = adjoint(&d, &kept.pre, kept.inv_pre, self.on(Placement::PRE_RELU));
                let mut dn = vec![0.0; W];
                for k in 0..W {
                    for j in 0..H {
                        dn[k] += dpre[j] * self.up(layer, k, j);
                        matrices[k * H + j] += kept.n[k] * dpre[j];
                    }
                }
                g = self.words.input_adjoint(&g, &dn, &kept.x, kept.inv_x);
            }
            gradient
                .draws
                .extend(adjoint(&g, &input, inverse, self.on(Placement::OPERAND_SUM)));
        }
        gradient
    }
}

impl Projected<'_> {
    /// The largest magnitude of the rows at the input of every layer and at the last output, of the
    /// widest of the kernel's intermediate values, and the loss. Nothing is rounded but the factors.
    pub fn trace(&self, row: Row, scale: f64) -> (Vec<f64>, f64, f64) {
        let top = |v: &[f64]| v.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let mut x = self.embedding(row).0;
        let mut sizes = vec![top(&x)];
        let mut widest = 0.0f64;
        for layer in 0..self.depth {
            let (kept, next) = self.layer(layer, &x, scale);
            widest = widest
                .max(top(&kept.act))
                .max(top(&kept.write))
                .max(top(&next));
            sizes.push(top(&next));
            x = next;
        }
        let loss = self.head(&x).score(row).0;
        (sizes, widest, loss)
    }
}

impl Projected<'_> {
    /// The largest magnitude at the input of any layer and at the last output, with FP64 factors.
    pub fn peak(&self, row: Row, scale: f64) -> f64 {
        self.trace(row, scale).0.into_iter().fold(0.0, f64::max)
    }

    /// The mean gradient of the batch from chunks of rows on threads, and what E gets from it.
    pub fn gradient_on_threads(
        &self,
        rows: &[Row],
        scale: f64,
        threads: usize,
    ) -> (Gradient, Vec<f64>) {
        let size = rows.len().div_ceil(threads);
        let parts: Vec<Gradient> = std::thread::scope(|scope| {
            let tasks: Vec<_> = rows
                .chunks(size)
                .map(|chunk| scope.spawn(move || self.gradient(chunk, scale)))
                .collect();
            tasks.into_iter().map(|t| t.join().unwrap()).collect()
        });
        let mut total = Gradient {
            matrices: vec![0.0; self.depth * LAYER],
            keys: vec![0.0; P * W],
            draws: Vec::new(),
            scale: Vec::new(),
            loss: 0.0,
        };
        for (chunk, part) in rows.chunks(size).zip(parts) {
            let weight = chunk.len() as f64 / rows.len() as f64;
            total.loss += part.loss * weight;
            for (t, p) in total.matrices.iter_mut().zip(part.matrices) {
                *t += p * weight;
            }
            for (t, p) in total.keys.iter_mut().zip(part.keys) {
                *t += p * weight;
            }
            total.draws.extend(part.draws.iter().map(|v| v * weight));
        }
        let e = self.words.e_gradient(rows, &total);
        (total, e)
    }
}

impl Projected<'_> {
    /// The factors of the row's products within `distance` of the number where their rounding to
    /// BF16 turns, the nearest first. The distance is a fraction of the RMS of the factors beside it,
    /// as the error of a sum in FP32 is.
    pub fn turns(&self, row: Row, scale: f64, distance: f64) -> Vec<Turn> {
        let mut near: Vec<(f64, Turn)> = Vec::new();
        let mut take = |layer: usize, kind: Kind, values: &[f64]| {
            let mean = values.iter().map(|v| v * v).sum::<f64>() / values.len() as f64;
            for (place, &v) in values.iter().enumerate() {
                if v == 0.0 {
                    continue;
                }
                let down = (v as f32).to_bits() & 0xffff_0000;
                let turn = f64::from(f32::from_bits(down | 0x8000));
                let off = (v - turn).abs() / mean.sqrt();
                if off <= distance {
                    near.push((off, Turn { layer, kind, place }));
                }
            }
        };
        let mut x = self.embedding(row).0;
        for layer in 0..self.depth {
            let (kept, next) = self.layer(layer, &x, scale);
            take(layer, Kind::Normalized, &kept.n);
            take(layer, Kind::Rectified, &kept.act);
            x = next;
        }
        take(self.depth, Kind::Hidden, &self.head(&x).h);
        near.sort_by(|a, b| a.0.total_cmp(&b.0));
        near.into_iter().map(|(_, turn)| turn).collect()
    }
}

impl Projected<'_> {
    /// The largest sum of magnitudes that makes a score of the row, which is what an error of FP32
    /// in a score is a fraction of, and the gradient of the row is as far off as a score is.
    pub fn score_size(&self, row: Row, scale: f64) -> f64 {
        let mut x = self.embedding(row).0;
        for layer in 0..self.depth {
            x = self.layer(layer, &x, scale).1;
        }
        self.head(&x).size()
    }
}

impl Projected<'_> {
    /// The class rows before the rounding to BF16, by class and channel.
    pub fn class_rows(&self) -> Vec<f64> {
        (0..P)
            .flat_map(|q| norm(&self.words.word(q), self.on(Placement::CLASS)).0)
            .collect()
    }
}
