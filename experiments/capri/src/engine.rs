//! Capri's real causal decoder and its FP32 backward pass.
mod attention;
mod kernels;
mod ssmax;

pub use crate::Result;
use crate::{base_ops, gemm, random::Random, stable_loss};
use attention::{Attention, HeadScales, Trace};
use kernite_cuda::{Buffer, Cuda, Grid, Ptr};

type F = Buffer<f32>;
type P = Ptr<f32>;

pub const MODEL: &str = "capri-real-ssmax-sqrt-d-lerope-relu-rms92";
const DECAY: f32 = 1e-4;

pub(super) fn grid(count: usize) -> Grid {
    Grid::new(count.div_ceil(256) as u32, 256)
}

#[derive(Clone, Copy)]
pub struct Shape {
    pub vocab: usize,
    pub width: usize,
    pub heads: usize,
    pub hidden: usize,
    pub layers: usize,
    pub max_batch: usize,
    pub max_length: usize,
}

impl Shape {
    fn validate(self) -> Result<()> {
        if [
            self.vocab,
            self.width,
            self.heads,
            self.hidden,
            self.layers,
            self.max_batch,
            self.max_length,
        ]
        .contains(&0)
            || !self.width.is_multiple_of(self.heads)
            || !matches!(self.head_width(), 16 | 32 | 128)
            || (self.head_width() == 16 && !self.heads.is_multiple_of(2))
        {
            return Err("expected nonzero dimensions and head width 16, 32 or 128 with paired heads at width 16".into());
        }
        let product = |dims: &[usize]| {
            dims.iter()
                .try_fold(1_usize, |size, &d| size.checked_mul(d))
        };
        let rows = product(&[self.max_batch, self.max_length]).ok_or("batch size overflow")?;
        let addresses = [
            product(&[rows, self.width, 3]),
            product(&[rows, self.hidden]),
            product(&[rows, self.vocab]),
            product(&[rows, self.heads, self.max_length]),
        ];
        if addresses
            .iter()
            .any(|n| n.is_none_or(|n| n > u32::MAX as usize))
        {
            return Err("batch dimensions exceed the kernel address range".into());
        }
        Ok(())
    }

    fn rows(self) -> usize {
        self.max_batch * self.max_length
    }
    fn head_width(self) -> usize {
        self.width / self.heads
    }
    fn attention_size(self) -> usize {
        self.rows() * self.heads * self.max_length
    }
}

#[derive(Clone, Copy)]
struct Batch {
    rows: usize,
    length: usize,
}

#[derive(Clone, Copy)]
struct BlockWeights {
    qkv: usize,
    output: usize,
    up: usize,
    down: usize,
    score_scales: usize,
}

struct Block {
    weights: BlockWeights,
    output: F,
}

// One block's internal activations. The reverse pass recreates them from the
// saved residual state at its input, using the same weights and rotary table.
struct Activations {
    attention: Trace,
    midpoint: F,
    ffn_input: F,
    preactivation: F,
    activated: F,
}

impl Activations {
    fn new(cuda: &Cuda, shape: Shape) -> Result<Self> {
        let rows = shape.rows();
        Ok(Self {
            attention: Trace::new(cuda, &shape)?,
            midpoint: cuda.alloc(rows * shape.width)?,
            ffn_input: cuda.alloc(rows * shape.width)?,
            preactivation: cuda.alloc(rows * shape.hidden)?,
            activated: cuda.alloc(rows * shape.hidden)?,
        })
    }
}

struct Parameters {
    values: F,
    gradient: F,
    first: F,
    second: F,
    alpha: usize,
}

impl Parameters {
    fn new(cuda: &Cuda, shape: Shape, seed: u32) -> Result<(Self, Vec<BlockWeights>)> {
        let w = shape.width;
        let e = shape
            .vocab
            .checked_mul(w)
            .ok_or("embedding dimensions overflow")?;
        let init = e
            .checked_add(shape.head_width() / 2)
            .ok_or("parameter dimensions overflow")?;
        let square = w.checked_mul(w).ok_or("weight dimensions overflow")?;
        let hidden = w
            .checked_mul(shape.hidden)
            .ok_or("weight dimensions overflow")?;
        let per_block = square
            .checked_mul(4)
            .and_then(|n| hidden.checked_mul(2).and_then(|h| n.checked_add(h)))
            .ok_or("weight dimensions overflow")?;
        let scale_start = per_block
            .checked_mul(shape.layers)
            .and_then(|n| n.checked_add(init))
            .ok_or("weight dimensions overflow")?;
        let count = shape
            .heads
            .checked_mul(shape.layers)
            .and_then(|n| n.checked_add(scale_start))
            .filter(|&n| n <= u32::MAX as usize)
            .ok_or("parameter dimensions exceed the kernel address range")?;
        let mut layout = Vec::with_capacity(shape.layers);
        let mut rng = Random::new(seed);
        let mut values: Vec<f32> = (0..scale_start)
            .map(|i| {
                if (e..init).contains(&i) {
                    0.0
                } else {
                    rng.gauss(0.0, 0.02) as f32
                }
            })
            .collect();
        values.resize(count, 1.0);
        let p = cuda.upload(&values)?;
        values.fill(0.0);
        let first = cuda.upload(&values)?;
        let second = cuda.upload(&values)?;
        for l in 0..shape.layers {
            let start = init + per_block * l;
            layout.push(BlockWeights {
                qkv: start,
                output: start + 3 * square,
                up: start + 4 * square,
                down: start + 4 * square + hidden,
                score_scales: scale_start + l * shape.heads,
            });
        }
        Ok((
            Self {
                values: p,
                gradient: cuda.alloc(count)?,
                first,
                second,
                alpha: e,
            },
            layout,
        ))
    }

    fn value(&self, offset: usize) -> P {
        self.values.at(offset).unwrap()
    }
    fn grad(&self, offset: usize) -> P {
        self.gradient.at(offset).unwrap()
    }
}

struct Work {
    transpose: F,
    branch: F,
    upstream: F,
    midpoint: F,
    matrix_input: F,
    activation: F,
    preactivation: F,
    qkv: F,
}

impl Work {
    fn new(cuda: &Cuda, shape: Shape) -> Result<Self> {
        let rows = shape.rows();
        let width = shape.width;
        let hidden = shape.hidden;
        let plane = rows * width;
        let transpose = (rows * shape.vocab)
            .max(plane)
            .max(rows * hidden)
            .max(shape.vocab * width)
            .max(3 * width * width)
            .max(width * hidden);
        Ok(Self {
            transpose: cuda.alloc(transpose)?,
            branch: cuda.alloc(plane)?,
            upstream: cuda.alloc(plane)?,
            midpoint: cuda.alloc(plane)?,
            matrix_input: cuda.alloc(plane)?,
            activation: cuda.alloc(rows * hidden)?,
            preactivation: cuda.alloc(rows * hidden)?,
            qkv: cuda.alloc(3 * plane)?,
        })
    }
}

pub struct Engine {
    pub config: Shape,
    pub logits: F,
    pub predictions: Buffer<u32>,
    cuda: Cuda,
    parameters: Parameters,
    attention: Attention,
    activations: Activations,
    blocks: Vec<Block>,
    work: Work,
    ops: base_ops::kernels::Kernels,
    gemm: gemm::kernels::Kernels,
    norm: kernels::device::Kernels,
    loss: stable_loss::kernels::Kernels,
    inputs: Buffer<u32>,
    labels: Buffer<u32>,
    embedded: F,
    hidden: F,
    logit_gradient: F,
    losses: F,
    scale: f32,
}

impl Engine {
    pub fn new(shape: Shape, seed: u32) -> Result<Self> {
        shape.validate()?;
        let cuda = Cuda::new()?;
        let rows = shape.rows();
        let logits = rows * shape.vocab;
        let (parameters, weights) = Parameters::new(&cuda, shape, seed)?;
        let blocks = weights
            .into_iter()
            .map(|weights| {
                Ok(Block {
                    weights,
                    output: cuda.alloc(rows * shape.width)?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            config: shape,
            logits: cuda.alloc(logits)?,
            predictions: cuda.alloc(rows)?,
            parameters,
            attention: Attention::new(&cuda, &shape)?,
            activations: Activations::new(&cuda, shape)?,
            blocks,
            work: Work::new(&cuda, shape)?,
            ops: base_ops::kernels::Kernels::load(&cuda)?,
            gemm: gemm::kernels::Kernels::load(&cuda)?,
            norm: kernels::device::Kernels::load(&cuda)?,
            loss: stable_loss::kernels::Kernels::load(&cuda)?,
            inputs: cuda.alloc(rows)?,
            labels: cuda.alloc(rows)?,
            embedded: cuda.alloc(rows * shape.width)?,
            hidden: cuda.alloc(rows * shape.width)?,
            logit_gradient: cuda.alloc(logits)?,
            losses: cuda.alloc(rows)?,
            scale: (2.0 * shape.layers as f32).sqrt().recip(),
            cuda,
        })
    }

    pub fn gpu(&self) -> &str {
        self.cuda.name()
    }

    pub fn losses(&self, rows: usize) -> Result<Vec<f32>> {
        Ok(self.losses.part(..rows).ok_or("loss capacity")?.read()?)
    }

    pub fn weights(&self) -> Result<Vec<f32>> {
        Ok(self.parameters.values.read()?)
    }

    pub fn restore(&mut self, weights: &[f32]) -> Result<()> {
        if weights.len() != self.parameters.values.len()
            || weights.iter().any(|value| !value.is_finite())
        {
            return Err("invalid Capri weights".into());
        }
        Ok(self.parameters.values.write(weights)?)
    }

    fn transpose(&self, x: P, rows: usize, columns: usize) -> Result<P> {
        let out = self.work.transpose.ptr();
        // SAFETY: the shared scratch is at least as large as the largest transpose.
        unsafe {
            self.ops
                .transpose(grid(rows * columns), out, x, rows as u32, columns as u32)?;
        }
        Ok(out)
    }

    fn mm(&self, out: P, a: P, b: P, (rows, inner, columns): (usize, usize, usize)) -> Result<()> {
        use gemm::kernels::{BM, BN, THREADS};
        let launch = Grid::new(
            (rows.div_ceil(BM) * columns.div_ceil(BN)) as u32,
            THREADS as u32,
        );
        // SAFETY: each operand and destination covers the shape given here.
        unsafe {
            let dims = (rows as u32, columns as u32, inner as u32);
            if inner.is_multiple_of(4)
                && columns.is_multiple_of(4)
                && [out, a, b].iter().all(|p| p.addr().is_multiple_of(16))
            {
                self.gemm
                    .sgemm::<true>(launch, out, a, b, dims.0, dims.1, dims.2)?;
            } else {
                self.gemm
                    .sgemm::<false>(launch, out, a, b, dims.0, dims.1, dims.2)?;
            }
        }
        Ok(())
    }

    fn linear_backward(
        &self,
        dx: P,
        dy: P,
        x: P,
        offset: usize,
        dims: (usize, usize, usize),
    ) -> Result<()> {
        let (rows, input, output) = dims;
        let transpose = self.transpose(x, rows, input)?;
        self.mm(
            self.parameters.grad(offset),
            transpose,
            dy,
            (input, rows, output),
        )?;
        let transpose = self.transpose(self.parameters.value(offset), input, output)?;
        self.mm(dx, dy, transpose, (rows, output, input))
    }

    fn activate(&self, x: P, p: BlockWeights, batch: Batch) -> Result<()> {
        let rows = batch.rows;
        let w = self.config.width;
        let hidden = self.config.hidden;
        let warp = Grid::new(rows as u32, 32);
        let a = &self.activations;
        let branch = self.work.branch.ptr();
        self.mm(
            a.attention.qkv.ptr(),
            x,
            self.parameters.value(p.qkv),
            (rows, w, 3 * w),
        )?;
        self.attention
            .forward(&a.attention, batch, self.parameters.value(p.score_scales))?;
        self.mm(
            branch,
            a.attention.output.ptr(),
            self.parameters.value(p.output),
            (rows, w, w),
        )?;
        // SAFETY: each operation writes distinct full rows, in the same stream.
        unsafe {
            self.norm.residual::<false>(
                grid(rows * w),
                a.midpoint.ptr(),
                x,
                branch,
                self.scale,
                (rows * w) as u32,
            )?;
            self.norm.rms::<false, false>(
                warp,
                a.ffn_input.ptr(),
                a.midpoint.ptr(),
                a.midpoint.ptr(),
                w as u32,
                (w as f32).recip(),
            )?;
        }
        self.mm(
            a.preactivation.ptr(),
            a.ffn_input.ptr(),
            self.parameters.value(p.up),
            (rows, w, hidden),
        )?;
        unsafe {
            self.norm.rms::<false, true>(
                warp,
                a.activated.ptr(),
                a.preactivation.ptr(),
                a.preactivation.ptr(),
                hidden as u32,
                (hidden as f32).recip(),
            )?;
        }
        Ok(())
    }

    fn forward_batch(
        &mut self,
        tokens: &[u32],
        labels: &[u32],
        batch: usize,
        length: usize,
    ) -> Result<Batch> {
        let c = self.config;
        if batch == 0
            || batch > c.max_batch
            || length == 0
            || length > c.max_length
            || tokens.len() != batch * length
            || labels.len() != tokens.len()
            || tokens.iter().any(|&token| token as usize >= c.vocab)
        {
            return Err("invalid Capri input batch".into());
        }
        let rows = tokens.len();
        let shape = Batch { rows, length };
        let w = c.width;
        let warp = Grid::new(rows as u32, 32);
        let count = (rows * w) as u32;
        let inverse_w = (w as f32).recip();
        let normalizer = labels
            .iter()
            .filter(|&&id| (id as usize) < c.vocab)
            .count()
            .max(1) as f32;
        self.inputs.part_mut(..rows).unwrap().write(tokens)?;
        self.labels.part_mut(..rows).unwrap().write(labels)?;
        self.attention
            .prepare(length, self.parameters.value(self.parameters.alpha))?;
        let mut x = self.embedded.ptr();
        let branch = self.work.branch.ptr();
        // SAFETY: token indices are validated and every row fits the indicated buffer.
        unsafe {
            self.ops.embed(
                grid(rows * w),
                x,
                self.parameters.values.ptr(),
                self.inputs.ptr(),
                w as u32,
                count,
            )?;
        }
        for l in &self.blocks {
            self.activate(x, l.weights, shape)?;
            self.mm(
                branch,
                self.activations.activated.ptr(),
                self.parameters.value(l.weights.down),
                (rows, c.hidden, w),
            )?;
            x = l.output.ptr();
            unsafe {
                self.norm.residual::<false>(
                    grid(rows * w),
                    x,
                    self.activations.ffn_input.ptr(),
                    branch,
                    self.scale,
                    count,
                )?;
            }
        }
        unsafe {
            self.norm
                .rms::<false, false>(warp, self.hidden.ptr(), x, x, w as u32, inverse_w)?;
        }
        let classifier = self.transpose(self.parameters.values.ptr(), c.vocab, w)?;
        self.mm(
            self.logits.ptr(),
            self.hidden.ptr(),
            classifier,
            (rows, w, c.vocab),
        )?;
        unsafe {
            self.loss.loss(
                Grid::new(rows.div_ceil(8) as u32, 256),
                self.logit_gradient.ptr(),
                self.losses.ptr(),
                self.predictions.ptr(),
                self.logits.ptr(),
                self.labels.ptr(),
                c.vocab as u32,
                rows as u32,
                normalizer,
            )?;
        }
        Ok(shape)
    }

    pub fn forward(
        &mut self,
        tokens: &[u32],
        labels: &[u32],
        batch: usize,
        length: usize,
    ) -> Result<()> {
        self.forward_batch(tokens, labels, batch, length)
            .map(|_| ())
    }

    fn backward(&self, shape: Batch) -> Result<()> {
        let rows = shape.rows;
        let c = self.config;
        let w = c.width;
        let count = (rows * w) as u32;
        let elementwise = grid(rows * w);
        let warp = Grid::new(rows as u32, 32);
        let inverse = (w as f32).recip();
        let work = &self.work;
        let a = &self.activations;
        let p = &self.parameters;
        let last = self.blocks.len() - 1;
        let upstream = work.upstream.ptr();
        let branch = work.branch.ptr();
        let matrix_input = work.matrix_input.ptr();
        let midpoint = work.midpoint.ptr();

        let dl = self.logit_gradient.ptr();
        let transposed = self.transpose(dl, rows, c.vocab)?;
        self.mm(
            p.gradient.ptr(),
            transposed,
            self.hidden.ptr(),
            (c.vocab, rows, w),
        )?;
        self.mm(branch, dl, p.values.ptr(), (rows, c.vocab, w))?;
        // SAFETY: normalize the readout adjoint against the final residual state.
        unsafe {
            self.norm.rms::<true, false>(
                warp,
                upstream,
                self.blocks[last].output.ptr(),
                branch,
                w as u32,
                inverse,
            )?;
        }
        for (level, l) in self.blocks.iter().enumerate().rev() {
            let weights = l.weights;
            let x = if level == 0 {
                self.embedded.ptr()
            } else {
                self.blocks[level - 1].output.ptr()
            };
            self.activate(x, weights, shape)?;
            // SAFETY: read the incoming adjoint before reusing its buffer for the next layer.
            unsafe {
                self.norm.residual::<true>(
                    elementwise,
                    branch,
                    upstream,
                    upstream,
                    self.scale,
                    count,
                )?;
            }
            self.linear_backward(
                work.activation.ptr(),
                branch,
                a.activated.ptr(),
                weights.down,
                (rows, c.hidden, w),
            )?;
            unsafe {
                self.norm.rms::<true, true>(
                    warp,
                    work.preactivation.ptr(),
                    a.preactivation.ptr(),
                    work.activation.ptr(),
                    c.hidden as u32,
                    (c.hidden as f32).recip(),
                )?;
            }
            self.linear_backward(
                matrix_input,
                work.preactivation.ptr(),
                a.ffn_input.ptr(),
                weights.up,
                (rows, w, c.hidden),
            )?;
            unsafe {
                self.ops
                    .add(elementwise, matrix_input, matrix_input, upstream, count)?;
                self.norm.rms::<true, false>(
                    warp,
                    midpoint,
                    a.midpoint.ptr(),
                    matrix_input,
                    w as u32,
                    inverse,
                )?;
                self.norm.residual::<true>(
                    elementwise,
                    branch,
                    midpoint,
                    midpoint,
                    self.scale,
                    count,
                )?;
            }
            self.linear_backward(
                matrix_input,
                branch,
                a.attention.output.ptr(),
                weights.output,
                (rows, w, w),
            )?;
            self.attention.backward(
                &a.attention,
                shape,
                matrix_input,
                work.qkv.ptr(),
                (p.grad(p.alpha), level == last),
                HeadScales {
                    values: p.value(weights.score_scales),
                    gradients: p.grad(weights.score_scales),
                },
            )?;
            self.linear_backward(upstream, work.qkv.ptr(), x, weights.qkv, (rows, w, 3 * w))?;
            unsafe {
                self.ops
                    .add(elementwise, upstream, upstream, midpoint, count)?;
            }
        }
        // SAFETY: input-lookup gradients accumulate into the tied embedding gradient.
        unsafe {
            self.ops.embed_bwd(
                grid(c.vocab * w),
                p.gradient.ptr(),
                upstream,
                self.inputs.ptr(),
                w as u32,
                c.vocab as u32,
                rows as u32,
            )?;
        }
        Ok(())
    }

    pub fn update(
        &mut self,
        tokens: &[u32],
        labels: &[u32],
        batch: usize,
        length: usize,
        step: u32,
    ) -> Result<f64> {
        if step == 0 {
            return Err("AdamW steps are one-based".into());
        }
        let shape = self.forward_batch(tokens, labels, batch, length)?;
        let loss = self.mean_loss(labels)?;
        if !loss.is_finite() {
            return Err(format!("nonfinite training loss at update {step}").into());
        }
        self.backward(shape)?;
        let p = &self.parameters;
        let count = p.values.len();
        // SAFETY: the gradient and both moments have one entry per parameter.
        unsafe {
            self.ops.adamw(
                grid(count),
                p.values.ptr(),
                p.first.ptr(),
                p.second.ptr(),
                p.gradient.ptr(),
                count as u32,
                1e-3,
                DECAY,
                (1.0 - 0.9_f64.powf(f64::from(step))) as f32,
                (1.0 - 0.98_f64.powf(f64::from(step))).sqrt() as f32,
            )?;
        }
        Ok(loss)
    }

    fn mean_loss(&self, labels: &[u32]) -> Result<f64> {
        let count = labels
            .iter()
            .filter(|&&label| (label as usize) < self.config.vocab)
            .count();
        if count == 0 {
            return Err("no supervised tokens".into());
        }
        Ok(self
            .losses(labels.len())?
            .into_iter()
            .map(f64::from)
            .sum::<f64>()
            / count as f64)
    }
}

#[cfg(test)]
mod tests;
