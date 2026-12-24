//! Capri-Micro v2 on the GPU: the forward pass, its gradient and AdamW, every number an FP32 one,
//! with no `unsafe`: each kernel is one kernite proves safe, and each launch checks what the proof
//! leaves to it.

use crate::Result;
use crate::data::{HALF, P, Row};
use crate::gpu::kernels::Kernels;
use crate::model::{RMS_EPS, Shape};
use kernite_cuda::{Buffer, Cuda, Grid};

/// AdamW with a constant rate: `β₁`, `β₂` and `ε` of the original trainer, and one decay for every
/// weight.
#[derive(Clone, Copy, Debug)]
pub struct AdamW {
    pub rate: f64,
    pub decay: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub epsilon: f64,
}

/// What a checkpoint holds: the weights, Adam's first and second moments, the largest second moments
/// under AMSGrad, and the step count.
#[derive(Clone, Debug, PartialEq)]
pub struct State {
    pub params: Vec<f32>,
    pub moments: Vec<f32>,
    pub variances: Vec<f32>,
    /// The largest second moment of each weight so far; empty when no update was AMSGrad's.
    pub maxima: Vec<f32>,
    pub step: u32,
}

impl State {
    /// Little-endian: the step and the length as `u32`, then the three vectors, and the maxima when
    /// there are any.
    pub fn save(&self, path: &std::path::Path) -> Result<()> {
        let n = self.params.len();
        let mut bytes = Vec::with_capacity(8 + 12 * n + 4 * self.maxima.len());
        bytes.extend(self.step.to_le_bytes());
        bytes.extend(u32::try_from(n)?.to_le_bytes());
        for x in self.params.iter().chain(&self.moments).chain(&self.variances).chain(&self.maxima) {
            bytes.extend(x.to_le_bytes());
        }
        std::fs::write(path, bytes)?;
        Ok(())
    }

    pub fn load(path: &std::path::Path) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        let word = |i: usize| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap());
        let (step, n) = (word(0), word(1) as usize);
        let with_maxima = bytes.len() == 8 + 16 * n;
        if bytes.len() != 8 + 12 * n && !with_maxima {
            return Err(format!("{}: {} bytes for {n} weights", path.display(), bytes.len()).into());
        }
        let vector = |k: usize| (0..n).map(|i| f32::from_bits(word(2 + k * n + i))).collect::<Vec<_>>();
        let maxima = if with_maxima { vector(3) } else { Vec::new() };
        Ok(Self { params: vector(0), moments: vector(1), variances: vector(2), maxima, step })
    }

    /// What the update takes the root of, before the bias correction: the maxima under AMSGrad, the
    /// second moments under Adam.
    pub fn under_root(&self) -> &[f32] {
        if self.maxima.is_empty() { &self.variances } else { &self.maxima }
    }
}

/// The weights, their moments and gradient, and the activations of up to `HALF` equations.
pub struct Engine {
    k: Kernels,
    shape: Shape,
    params: Buffer<f32>,
    moments: Buffer<f32>,
    variances: Buffer<f32>,
    maxima: Buffer<f32>,
    /// Whether the weights have had an AMSGrad update, so that `maxima` holds something.
    amsgrad: bool,
    grads: Buffer<f32>,
    table: Buffer<f32>,
    a: Buffer<u32>,
    b: Buffer<u32>,
    labels: Buffer<u32>,
    states: Vec<Buffer<f32>>,
    /// What `Up` of each block read under mask 647, `RMSNorm` of its state; empty under 643.
    inputs: Vec<Buffer<f32>>,
    pres: Vec<Buffer<f32>>,
    acts: Vec<Buffer<f32>>,
    writes: Vec<Buffer<f32>>,
    logits: Buffer<f32>,
    dlogits: Buffer<f32>,
    dx: [Buffer<f32>; 2],
    dtmp: Buffer<f32>,
    dw: Buffer<f32>,
    dact: Buffer<f32>,
    dpre: Buffer<f32>,
    dclass: Buffer<f32>,
    dtable: Buffer<f32>,
    losses: Buffer<f32>,
    hits: Buffer<u32>,
    /// Nothing, for `without_the_path_past_the_blocks`.
    nothing: Option<Buffer<f32>>,
    /// The gain of the blocks' writes, `Shape::gain` unless `set_gain` changed it.
    gain: f32,
    step: u32,
}

/// A thread for each element of a `rows × cols` matrix: columns along x, rows along y.
fn matrix(rows: usize, cols: usize) -> Grid {
    Grid::of([cols.div_ceil(16), rows.div_ceil(16), 1], [16, 16, 1])
}

/// A thread for each of `n` elements.
fn line(n: usize) -> Grid {
    Grid::of([n.div_ceil(256), 1, 1], [256, 1, 1])
}

impl Engine {
    pub fn new(cuda: &Cuda, shape: Shape, weights: &[f32]) -> Result<Self> {
        assert_eq!(weights.len(), shape.parameters());
        assert!(shape.width % 2 == 0);
        let k = Kernels::load(cuda)?;
        let (w, h, d) = (shape.width, shape.hidden, shape.depth);
        let n = shape.parameters();
        let alloc = |len: usize| cuda.alloc::<f32>(len);
        let many =
            |count: usize, len: usize| (0..count).map(|_| alloc(len)).collect::<std::result::Result<Vec<_>, _>>();
        Ok(Self {
            params: cuda.upload(weights)?,
            moments: alloc(n)?,
            variances: alloc(n)?,
            maxima: alloc(n)?,
            amsgrad: false,
            grads: alloc(n)?,
            table: alloc(P * w)?,
            a: cuda.alloc(HALF)?,
            b: cuda.alloc(HALF)?,
            labels: cuda.alloc(HALF)?,
            states: many(d + 1, HALF * w)?,
            inputs: many(if shape.input_norm { d } else { 0 }, HALF * w)?,
            pres: many(d, HALF * h)?,
            acts: many(d, HALF * h)?,
            writes: many(d, HALF * w)?,
            logits: alloc(HALF * P)?,
            dlogits: alloc(HALF * P)?,
            dx: [alloc(HALF * w)?, alloc(HALF * w)?],
            dtmp: alloc(HALF * w)?,
            dw: alloc(HALF * w)?,
            dact: alloc(HALF * h)?,
            dpre: alloc(HALF * h)?,
            dclass: alloc(P * w)?,
            dtable: alloc(P * w)?,
            losses: alloc(HALF)?,
            hits: cuda.alloc(HALF)?,
            nothing: None,
            gain: shape.gain() as f32,
            step: 0,
            k,
            shape,
        })
    }

    /// Takes the state that enters a block out of the state that leaves it: at depth 1 the logits are
    /// `⟨g · RMSNorm(Down · f(Up · x₀)), r_q⟩`, without `⟨x₀, r_q⟩` (`waves/timeline.md`).
    pub fn without_the_path_past_the_blocks(&mut self, cuda: &Cuda) -> Result<()> {
        self.nothing = Some(cuda.alloc(HALF * self.shape.width)?);
        Ok(())
    }

    pub fn set_gain(&mut self, gain: f32) {
        self.gain = gain;
    }

    pub fn weights(&self) -> Result<Vec<f32>> {
        Ok(self.params.read()?)
    }

    /// Replace the weights, keeping Adam's moments and step.
    pub fn set_weights(&mut self, weights: &[f32]) -> Result<()> {
        assert_eq!(weights.len(), self.params.len());
        self.params.part_mut(0..weights.len())?.write(weights)?;
        Ok(())
    }

    /// The weights, Adam's two moments and the number of updates made.
    pub fn state(&self) -> Result<State> {
        Ok(State {
            params: self.params.read()?,
            moments: self.moments.read()?,
            variances: self.variances.read()?,
            maxima: if self.amsgrad { self.maxima.read()? } else { Vec::new() },
            step: self.step,
        })
    }

    /// Put back a state that `state` returned.
    pub fn restore(&mut self, state: &State) -> Result<()> {
        let n = self.params.len();
        assert!(state.params.len() == n && state.moments.len() == n && state.variances.len() == n);
        assert!(state.maxima.is_empty() || state.maxima.len() == n);
        self.params.part_mut(0..n)?.write(&state.params)?;
        self.moments.part_mut(0..n)?.write(&state.moments)?;
        self.variances.part_mut(0..n)?.write(&state.variances)?;
        self.amsgrad = !state.maxima.is_empty();
        let zeros = vec![0.0; if self.amsgrad { 0 } else { n }];
        self.maxima.part_mut(0..n)?.write(if self.amsgrad { &state.maxima } else { &zeros })?;
        self.step = state.step;
        Ok(())
    }

    /// The gradient of the last backward pass.
    pub fn gradient(&self) -> Result<Vec<f32>> {
        Ok(self.grads.read()?)
    }

    /// The logits of the last forward pass, `rows × 97`.
    pub fn read_logits(&self, rows: usize) -> Result<Vec<f32>> {
        Ok(self.logits.part(0..rows * P)?.read()?)
    }

    /// The logits of `rows`, at most `HALF` of them.
    pub fn forward(&mut self, rows: &[Row]) -> Result<()> {
        let n = rows.len();
        assert!(0 < n && n <= HALF);
        let column = |i: usize| rows.iter().map(|row| row[i]).collect::<Vec<_>>();
        self.a.part_mut(0..n)?.write(&column(0))?;
        self.b.part_mut(0..n)?.write(&column(1))?;
        self.labels.part_mut(0..n)?.write(&column(2))?;
        let Shape { width: w, depth, hidden: h, input_norm, .. } = self.shape;
        let (k, eps) = (&self.k, RMS_EPS as f32);
        k.norm_rows(matrix(P, w), &self.params.part(0..P * w)?, &mut self.table, P, w, eps)?;
        k.operands(matrix(n, w), &self.a, &self.b, &self.table, &mut self.states[0].part_mut(0..n * w)?, n, P, w)?;
        for l in 0..depth {
            let (before, after) = self.states.split_at_mut(l + 1);
            let (x, y) = (&before[l], &mut after[0]);
            let up = self.params.part(self.shape.up(l)..self.shape.down(l))?;
            let down = self.params.part(self.shape.down(l)..self.shape.down(l) + h * w)?;
            let input = if input_norm {
                k.norm_rows(matrix(n, w), &x.part(0..n * w)?, &mut self.inputs[l].part_mut(0..n * w)?, n, w, eps)?;
                self.inputs[l].part(0..n * w)?
            } else {
                x.part(0..n * w)?
            };
            k.mm_nn(matrix(n, h), &input, &up, &mut self.pres[l].part_mut(0..n * h)?, n, w, h)?;
            let (raised, mut act) = (self.pres[l].part(0..n * h)?, self.acts[l].part_mut(0..n * h)?);
            match self.shape.bound {
                None => k.silu(line(n * h), &raised, &mut act, n * h)?,
                Some(c) => k.bounded_silu(line(n * h), &raised, &mut act, n * h, c as f32, (2.0 / c) as f32)?,
            }
            k.mm_nn(
                matrix(n, w),
                &self.acts[l].part(0..n * h)?,
                &down,
                &mut self.writes[l].part_mut(0..n * w)?,
                n,
                h,
                w,
            )?;
            k.residual(
                matrix(n, w),
                &self.nothing.as_ref().unwrap_or(x).part(0..n * w)?,
                &self.writes[l].part(0..n * w)?,
                &mut y.part_mut(0..n * w)?,
                n,
                w,
                self.gain,
                eps,
            )?;
        }
        k.mm_nt(
            matrix(n, P),
            &self.states[depth].part(0..n * w)?,
            &self.table,
            &mut self.logits.part_mut(0..n * P)?,
            n,
            w,
            P,
        )?;
        Ok(())
    }

    /// The gradient of the mean cross-entropy of the `n` rows of the last forward pass.
    pub fn backward(&mut self, n: usize) -> Result<()> {
        self.k.xent(
            matrix(n, P),
            &self.logits.part(0..n * P)?,
            &self.labels.part(0..n)?,
            &mut self.dlogits.part_mut(0..n * P)?,
            n,
            P,
            (1.0 / n as f64) as f32,
        )?;
        self.backprop(n)
    }

    /// The gradient of the mean cross-entropy of the `n` rows of the last forward pass, shaped two
    /// ways (S8 of `task.md`). Labels are smoothed by `alpha`, `(1 − α) e_y + α/97`, so
    /// `∂/∂z = p − e_y + α (e_y − 1/97)`, over `n`. With `cap = Some(M)`, a row whose margin
    /// `z_y − max_{q ≠ y} z_q` is at least `M` gives no gradient. The mean stays over all `n` rows.
    pub fn backward_shaped(&mut self, n: usize, alpha: f64, cap: Option<f64>) -> Result<()> {
        if alpha == 0.0 && cap.is_none() {
            return self.backward(n);
        }
        self.k.xent(
            matrix(n, P),
            &self.logits.part(0..n * P)?,
            &self.labels.part(0..n)?,
            &mut self.dlogits.part_mut(0..n * P)?,
            n,
            P,
            (1.0 / n as f64) as f32,
        )?;
        let mut d = self.dlogits.part(0..n * P)?.read()?;
        let labels = self.labels.part(0..n)?.read()?;
        let logits = if cap.is_some() { self.logits.part(0..n * P)?.read()? } else { Vec::new() };
        let (shift, uniform) = (alpha / n as f64, alpha / (n * P) as f64);
        for (r, (row, &label)) in d.chunks_mut(P).zip(&labels).enumerate() {
            let label = label as usize;
            if let Some(cap) = cap {
                let z = &logits[r * P..(r + 1) * P];
                let rival = (0..P).filter(|&q| q != label).map(|q| z[q]).fold(f32::NEG_INFINITY, f32::max);
                if f64::from(z[label] - rival) >= cap {
                    row.fill(0.0);
                    continue;
                }
            }
            row.iter_mut().for_each(|x| *x -= uniform as f32);
            row[label] += shift as f32;
        }
        self.dlogits.part_mut(0..n * P)?.write(&d)?;
        self.backprop(n)
    }

    /// Replace the gradient of the last backward pass.
    pub fn set_gradient(&mut self, gradient: &[f32]) -> Result<()> {
        assert_eq!(gradient.len(), self.grads.len());
        self.grads.part_mut(0..gradient.len())?.write(gradient)?;
        Ok(())
    }

    /// The gradient of the margin `z_label − z_rival` of the first row of the last forward pass.
    pub fn backward_margin(&mut self, label: usize, rival: usize) -> Result<()> {
        let mut d = vec![0.0f32; P];
        d[label] = 1.0;
        d[rival] = -1.0;
        self.backward_logits(&d)
    }

    /// The gradient of `Σ_{r,q} d[r·97 + q] z_q(r)` over the first `d.len()/97` rows of the last
    /// forward pass.
    pub fn backward_logits(&mut self, d: &[f32]) -> Result<()> {
        let n = d.len() / P;
        assert!(d.len() == n * P && n <= HALF);
        self.dlogits.part_mut(0..n * P)?.write(d)?;
        self.backprop(n)
    }

    /// The gradient of every weight from the gradient of the logits of the `n` rows in `dlogits`.
    fn backprop(&mut self, n: usize) -> Result<()> {
        let Shape { width: w, depth, hidden: h, input_norm, .. } = self.shape;
        let (k, eps) = (&self.k, RMS_EPS as f32);
        let dlogits = self.dlogits.part(0..n * P)?;
        let [d0, d1] = &mut self.dx;
        k.mm_nn(matrix(n, w), &dlogits, &self.table, &mut d0.part_mut(0..n * w)?, n, P, w)?;
        k.mm_tn(matrix(P, w), &dlogits, &self.states[depth].part(0..n * w)?, &mut self.dclass, P, n, w)?;
        let (mut upstream, mut other) = (d0, d1);
        for l in (0..depth).rev() {
            let (up, down) = (self.shape.up(l), self.shape.down(l));
            k.norm_back(
                matrix(n, w),
                &self.writes[l].part(0..n * w)?,
                &upstream.part(0..n * w)?,
                &mut self.dw.part_mut(0..n * w)?,
                n,
                w,
                self.gain,
                eps,
            )?;
            let dw = self.dw.part(0..n * w)?;
            let acts = self.acts[l].part(0..n * h)?;
            k.mm_tn(matrix(h, w), &acts, &dw, &mut self.grads.part_mut(down..down + h * w)?, h, n, w)?;
            k.mm_nt(
                matrix(n, h),
                &dw,
                &self.params.part(down..down + h * w)?,
                &mut self.dact.part_mut(0..n * h)?,
                n,
                w,
                h,
            )?;
            let (raised, dact) = (self.pres[l].part(0..n * h)?, self.dact.part(0..n * h)?);
            let mut dpre = self.dpre.part_mut(0..n * h)?;
            match self.shape.bound {
                None => k.silu_back(line(n * h), &raised, &dact, &mut dpre, n * h)?,
                Some(c) => {
                    k.bounded_silu_back(line(n * h), &raised, &dact, &mut dpre, n * h, c as f32, (2.0 / c) as f32)?
                }
            }
            let dpre = self.dpre.part(0..n * h)?;
            let x = self.states[l].part(0..n * w)?;
            let input = if input_norm { self.inputs[l].part(0..n * w)? } else { self.states[l].part(0..n * w)? };
            k.mm_tn(matrix(w, h), &input, &dpre, &mut self.grads.part_mut(up..down)?, w, n, h)?;
            k.mm_nt(matrix(n, w), &dpre, &self.params.part(up..down)?, &mut self.dtmp.part_mut(0..n * w)?, n, h, w)?;
            // `dtmp` is the gradient of what `Up` read; under mask 647 carry it back through
            // `RMSNorm(x)` to `x`, into `dw`.
            let branch = if input_norm {
                let dinput = self.dtmp.part(0..n * w)?;
                k.norm_back(matrix(n, w), &x, &dinput, &mut self.dw.part_mut(0..n * w)?, n, w, 1.0, eps)?;
                self.dw.part(0..n * w)?
            } else {
                self.dtmp.part(0..n * w)?
            };
            let past = self.nothing.as_ref().unwrap_or(&*upstream).part(0..n * w)?;
            k.add(line(n * w), &past, &branch, &mut other.part_mut(0..n * w)?, n * w)?;
            std::mem::swap(&mut upstream, &mut other);
        }
        k.operand_grad(
            matrix(P, w),
            &self.a.part(0..n)?,
            &self.b.part(0..n)?,
            &upstream.part(0..n * w)?,
            &self.dclass,
            &mut self.dtable,
            n,
            P,
            w,
        )?;
        k.norm_back(
            matrix(P, w),
            &self.params.part(0..P * w)?,
            &self.dtable,
            &mut self.grads.part_mut(0..P * w)?,
            P,
            w,
            1.0,
            eps,
        )?;
        Ok(())
    }

    /// One AdamW update of every weight by the gradient of the last backward pass.
    pub fn update(&mut self, adamw: AdamW) -> Result<()> {
        assert!(!self.amsgrad, "an AMSGrad run updates with update_amsgrad");
        self.step += 1;
        let t = self.step as i32;
        let n = self.params.len();
        self.k.adamw(
            line(n),
            &mut self.params,
            &mut self.moments,
            &mut self.variances,
            &self.grads,
            n,
            (adamw.rate / (1.0 - adamw.beta1.powi(t))) as f32,
            (1.0 - adamw.rate * adamw.decay) as f32,
            (1.0 - adamw.beta2.powi(t)).sqrt() as f32,
            (1.0 - adamw.beta1) as f32,
            adamw.beta2 as f32,
            (1.0 - adamw.beta2) as f32,
            adamw.epsilon as f32,
        )?;
        Ok(())
    }

    /// `update` with AMSGrad: each weight divides by the root of the largest second moment it has had.
    pub fn update_amsgrad(&mut self, adamw: AdamW) -> Result<()> {
        assert!(self.amsgrad || self.step == 0, "the maxima of the earlier Adam updates are unknown");
        self.amsgrad = true;
        self.step += 1;
        let step = self.step as i32;
        let count = self.params.len();
        self.k.amsgradw(
            line(count),
            &mut self.params,
            &mut self.moments,
            &mut self.variances,
            &mut self.maxima,
            &self.grads,
            count,
            (adamw.rate / (1.0 - adamw.beta1.powi(step))) as f32,
            (1.0 - adamw.rate * adamw.decay) as f32,
            (1.0 - adamw.beta2.powi(step)).sqrt() as f32,
            (1.0 - adamw.beta1) as f32,
            adamw.beta2 as f32,
            (1.0 - adamw.beta2) as f32,
            adamw.epsilon as f32,
        )?;
        Ok(())
    }

    /// How many of `rows` the model answers, its first highest logit at the quotient, and their
    /// mean cross-entropy.
    pub fn score(&mut self, rows: &[Row]) -> Result<(usize, f64)> {
        self.forward(rows)?;
        let n = rows.len();
        self.k.score(
            line(n),
            &self.logits.part(0..n * P)?,
            &self.labels.part(0..n)?,
            &mut self.losses.part_mut(0..n)?,
            &mut self.hits.part_mut(0..n)?,
            n,
            P,
        )?;
        let hits = self.hits.part(0..n)?.read()?;
        let losses = self.losses.part(0..n)?.read()?;
        let loss = losses.iter().map(|&l| f64::from(l)).sum::<f64>() / n as f64;
        Ok((hits.iter().map(|&h| h as usize).sum(), loss))
    }
}
