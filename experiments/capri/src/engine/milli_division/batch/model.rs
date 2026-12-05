//! The division model's launches for a batch: `Engine::forward_staged`, `Engine::backward_from`
//! and the replay's update, kernel for kernel, for the grid's shape (width 32, one head, FFN width
//! 32, two tokens, one middle pass, LeRoPE and SSMax). Each launch covers every case of the batch,
//! and where the engine's work depends on the mask, a launch takes the case's choice: it runs for
//! the cases whose flags have its `need`, and reads or writes the buffer that the case's flags pick.
use super::layout::{BANDS, LENGTH, Layout, Planes, VOCAB, WIDTH};
use super::step::device::{ACTIVE, Kernels as Step};
use crate::batched;
use crate::engine::{Result, grid, warps};
use kernite_cuda::{Cuda, Grid, Ptr};

type P = Ptr<f32>;
type U = Ptr<u32>;

/// The bits of a case's flags: `ACTIVE`, then what its mask makes the engine do.
pub(super) mod flag {
    /// Input RMSNorm before the QKV projections: some input parts or the skip read it.
    pub const INPUT: u32 = 1 << 1;
    /// All three projections read the normalized input.
    pub const ALL_INPUTS: u32 = 1 << 2;
    /// Some projections read the normalized input and some the raw one.
    pub const SPLIT: u32 = 1 << 3;
    /// Some projection reads the normalized input.
    pub const SOME_INPUTS: u32 = 1 << 4;
    /// The attention skip reads the normalized input (bit 32).
    pub const SKIP: u32 = 1 << 5;
    /// RMSNorm on the weighted value sum (bit 128).
    pub const CONTEXT: u32 = 1 << 6;
    /// RMSNorm on the output projection's write (bit 2).
    pub const WRITE: u32 = 1 << 7;
    /// RMSNorm on the write after its gain (bit 256).
    pub const SCALED: u32 = 1 << 8;
    /// RMSNorm on the sum before the FFN (bit 4), and its absence.
    pub const SUM: u32 = 1 << 9;
    pub const NO_SUM: u32 = 1 << 10;
    /// Projected Q/K/V RMSNorm of any kind, and the joint Q/K divisor (bit 4096).
    pub const PROJECTED: u32 = 1 << 11;
    pub const JOINT: u32 = 1 << 12;
    /// Score RMSNorm, and its absence.
    pub const SCORE: u32 = 1 << 13;
    pub const NO_SCORE: u32 = 1 << 14;
    /// Score RMSNorm before the SSMax scale, and its absence.
    pub const BEFORE: u32 = 1 << 15;
    pub const NOT_BEFORE: u32 = 1 << 16;
}

/// A pointer that a case's flags choose: `second` where they have `bit`, else `first`.
#[derive(Clone, Copy)]
struct Choice<T> {
    first: Ptr<T>,
    second: Ptr<T>,
    bit: u32,
}

fn one<T>(pointer: Ptr<T>) -> Choice<T> {
    Choice {
        first: pointer,
        second: pointer,
        bit: 0,
    }
}

/// `when` where a case's flags have `bit`, else `otherwise`.
fn pick<T>(bit: u32, when: Ptr<T>, otherwise: Ptr<T>) -> Choice<T> {
    Choice {
        first: otherwise,
        second: when,
        bit,
    }
}

pub(super) struct Kernels {
    gemm: batched::gemm::kernels::Kernels,
    weight_gemm: batched::weight_gemm::kernels::Kernels,
    ops: batched::base_ops::kernels::Kernels,
    norm: batched::kernels::kernels::Kernels,
    qk: batched::attention::kernels::Kernels,
    forward: batched::ordinary_forward::kernels::Kernels,
    backward: batched::ordinary_attention::kernels::Kernels,
    score_forward: batched::ordinary_score_forward::kernels::Kernels,
    score_backward: batched::ordinary_score_backward::kernels::Kernels,
    rotary: batched::rotary::kernels::Kernels,
    ssmax: batched::ssmax::kernels::Kernels,
    loss: batched::stable_loss::kernels::Kernels,
    pub step: Step,
}

impl Kernels {
    pub fn load(cuda: &Cuda) -> Result<Self> {
        Ok(Self {
            gemm: batched::gemm::kernels::Kernels::load(cuda)?,
            weight_gemm: batched::weight_gemm::kernels::Kernels::load(cuda)?,
            ops: batched::base_ops::kernels::Kernels::load(cuda)?,
            norm: batched::kernels::kernels::Kernels::load(cuda)?,
            qk: batched::attention::kernels::Kernels::load(cuda)?,
            forward: batched::ordinary_forward::kernels::Kernels::load(cuda)?,
            backward: batched::ordinary_attention::kernels::Kernels::load(cuda)?,
            score_forward: batched::ordinary_score_forward::kernels::Kernels::load(cuda)?,
            score_backward: batched::ordinary_score_backward::kernels::Kernels::load(cuda)?,
            rotary: batched::rotary::kernels::Kernels::load(cuda)?,
            ssmax: batched::ssmax::kernels::Kernels::load(cuda)?,
            loss: batched::stable_loss::kernels::Kernels::load(cuda)?,
            step: Step::load(cuda)?,
        })
    }
}

/// The offsets of a layer's weights among a case's parameters.
#[derive(Clone, Copy)]
pub(super) struct Block {
    pub qkv: usize,
    pub output: usize,
    pub up: usize,
    pub down: usize,
    pub score_scales: usize,
}

/// The launches of a batch of `cases` cases, whose arenas start at `base`, `layout.bytes()` apart.
pub(super) struct Model<'a> {
    pub kernels: &'a Kernels,
    pub layout: &'a Layout,
    pub blocks: &'a [Block],
    /// Where the LeRoPE log-frequency offsets begin among the parameters.
    pub alpha: usize,
    pub base: u64,
    pub cases: u32,
    pub silu: bool,
}

/// The kernel arguments every batched launch ends with.
macro_rules! tail {
    ($model:expr, $need:expr) => {
        ($model.stride(), $model.flags(), ACTIVE | $need)
    };
}

impl Model<'_> {
    fn f(&self, at: usize) -> P {
        Ptr::new(self.base + 4 * at as u64)
    }

    fn u(&self, at: usize) -> U {
        Ptr::new(self.base + 4 * at as u64)
    }

    fn value(&self, offset: usize) -> P {
        self.f(self.layout.values + offset)
    }

    fn grad(&self, offset: usize) -> P {
        self.f(self.layout.gradient + offset)
    }

    fn stride(&self) -> u32 {
        self.layout.bytes() as u32
    }

    fn flags(&self) -> U {
        self.u(self.layout.flags)
    }

    fn scalar(&self, at: usize) -> P {
        self.f(at)
    }

    fn word(&self, at: usize) -> U {
        self.u(at)
    }

    /// `grid` for every case: its blocks along x, a row of them for each case along y.
    fn cases(&self, grid: Grid) -> Grid {
        Grid {
            blocks: [grid.blocks[0], self.cases, 1],
            ..grid
        }
    }

    /// `Engine::mm`: `out = a b` for `a` of `rows` by `inner` and `b` of `inner` by `columns`.
    fn mm(
        &self,
        out: Choice<f32>,
        a: Choice<f32>,
        b: P,
        (rows, inner, columns): (usize, usize, usize),
        need: u32,
    ) -> Result<()> {
        use batched::gemm::kernels::{BM, BN, THREADS};
        let launch = self.cases(Grid::new(
            (rows.div_ceil(BM) * columns.div_ceil(BN)) as u32,
            THREADS as u32,
        ));
        let (stride, flags, need) = tail!(self, need);
        let dims = (rows as u32, columns as u32, inner as u32);
        // `WIDE` loads and stores 16 bytes where the non-`WIDE` kernel takes 4, with the same
        // chain of products for each element: either gives the bits of the engine's choice.
        let wide = inner.is_multiple_of(4)
            && columns.is_multiple_of(4)
            && [out.first, out.second, a.first, a.second, b]
                .iter()
                .all(|p| p.addr().is_multiple_of(16));
        // SAFETY: every operand covers the shape given here in each case's arena.
        unsafe {
            if wide {
                self.kernels.gemm.sgemm::<true>(
                    launch, out.first, out.second, out.bit, a.first, a.second, a.bit, b, dims.0,
                    dims.1, dims.2, stride, flags, need,
                )?;
            } else {
                self.kernels.gemm.sgemm::<false>(
                    launch, out.first, out.second, out.bit, a.first, a.second, a.bit, b, dims.0,
                    dims.1, dims.2, stride, flags, need,
                )?;
            }
        }
        Ok(())
    }

    /// `Engine::weight_gradient`: `out = xᵀ dy` for `x` of `rows` by `input` and `dy` of `rows`
    /// by `output`. The grid's products all fit the tiled kernel.
    fn weight_gradient(
        &self,
        out: P,
        x: Choice<f32>,
        dy: Choice<f32>,
        (rows, input, output): (usize, usize, usize),
        need: u32,
    ) -> Result<()> {
        use batched::weight_gemm::kernels::{THREADS, TILE};
        let launch = self.cases(Grid::new(
            (input.div_ceil(TILE) * output.div_ceil(TILE)) as u32,
            THREADS as u32,
        ));
        let (stride, flags, need) = tail!(self, need);
        // SAFETY: as in `mm`.
        unsafe {
            self.kernels.weight_gemm.sgemm_tn(
                launch,
                out,
                x.first,
                x.second,
                x.bit,
                dy.first,
                dy.second,
                dy.bit,
                input as u32,
                output as u32,
                rows as u32,
                stride,
                flags,
                need,
            )?;
        }
        Ok(())
    }

    /// `Engine::transpose` into the case's scratch.
    fn transpose(&self, x: P, rows: usize, columns: usize, need: u32) -> Result<P> {
        let out = self.f(self.layout.transpose);
        let (stride, flags, need) = tail!(self, need);
        // SAFETY: the scratch holds the largest transpose of the grid.
        unsafe {
            self.kernels.ops.transpose(
                self.cases(grid(rows * columns)),
                out,
                x,
                rows as u32,
                columns as u32,
                stride,
                flags,
                need,
            )?;
        }
        Ok(out)
    }

    /// `Engine::linear_backward` without accumulation: the weight gradient at `offset`, and
    /// `dx = dy Wᵀ`.
    fn linear_backward(
        &self,
        dx: Choice<f32>,
        dy: Choice<f32>,
        x: Choice<f32>,
        offset: usize,
        dims: (usize, usize, usize),
        need: u32,
    ) -> Result<()> {
        let (rows, input, output) = dims;
        self.weight_gradient(self.grad(offset), x, dy, dims, need)?;
        let transpose = self.transpose(self.value(offset), input, output, need)?;
        self.mm(dx, dy, transpose, (rows, output, input), need)
    }

    fn add(&self, out: P, b: Choice<f32>, count: usize, need: u32) -> Result<()> {
        let (stride, flags, need) = tail!(self, need);
        // SAFETY: both cover `count` floats of each case.
        unsafe {
            self.kernels.ops.add(
                self.cases(grid(count)),
                out,
                out,
                b.first,
                b.second,
                b.bit,
                count as u32,
                stride,
                flags,
                need,
            )?;
        }
        Ok(())
    }

    /// The RMS kernel of `Engine` with its template: backward, ReLU, after ReLU, SiLU.
    fn rms<const BACK: bool, const RELU: bool, const AFTER: bool, const SILU: bool>(
        &self,
        rows: usize,
        out: Choice<f32>,
        x: P,
        dy: P,
        need: u32,
    ) -> Result<()> {
        let (stride, flags, need) = tail!(self, need);
        // SAFETY: each covers `rows` rows of the width in each case.
        unsafe {
            self.kernels.norm.rms::<BACK, RELU, AFTER, SILU>(
                self.cases(warps(rows)),
                out.first,
                out.second,
                out.bit,
                x,
                dy,
                WIDTH as u32,
                (WIDTH as f32).recip(),
                stride,
                flags,
                need,
            )?;
        }
        Ok(())
    }

    fn norm(&self, rows: usize, out: P, x: P, need: u32) -> Result<()> {
        self.rms::<false, false, false, false>(rows, one(out), x, x, need)
    }

    fn norm_back(&self, rows: usize, out: Choice<f32>, x: P, dy: P, need: u32) -> Result<()> {
        self.rms::<true, false, false, false>(rows, out, x, dy, need)
    }

    /// `out = x + gain * branch`, or with `BACK`, `out = gain * x`, the gain the case's own at
    /// `gain`.
    fn residual<const BACK: bool>(
        &self,
        count: usize,
        out: Choice<f32>,
        x: Choice<f32>,
        branch: P,
        gain: usize,
        need: u32,
    ) -> Result<()> {
        let (stride, flags, need) = tail!(self, need);
        // SAFETY: each covers `count` floats of each case.
        unsafe {
            self.kernels.norm.residual::<BACK>(
                self.cases(grid(count)),
                out.first,
                out.second,
                out.bit,
                x.first,
                x.second,
                x.bit,
                branch,
                self.scalar(gain),
                count as u32,
                stride,
                flags,
                need,
            )?;
        }
        Ok(())
    }

    fn copy(&self, count: usize, out: P, x: P) -> Result<()> {
        self.residual::<true>(count, one(out), one(x), x, self.layout.one, 0)
    }

    /// The rotary table of the case's current frequencies: `Attention::prepare` after its first call.
    pub fn prepare(&self) -> Result<()> {
        let l = self.layout;
        let count = LENGTH * BANDS;
        let (stride, flags, need) = tail!(self, 0);
        // SAFETY: the tables hold `count` angles and twice as many components.
        unsafe {
            self.kernels.rotary.table(
                self.cases(grid(count)),
                self.f(l.rope),
                self.f(l.angles),
                self.f(l.base),
                self.f(l.base_rope),
                self.value(self.alpha),
                BANDS as u32,
                count as u32,
                stride,
                flags,
                need,
            )?;
        }
        Ok(())
    }

    /// `Engine::forward_staged` over the `rows` rows of `planes`, with the loss normalizer.
    pub fn forward(&self, planes: &Planes, rows: usize, normalizer: f32) -> Result<()> {
        let l = self.layout;
        let w = WIDTH;
        let count = rows * w;
        let embedded = self.f(planes.embedded);
        self.norm(VOCAB, self.f(l.table_rows), self.value(0), 0)?;
        let (stride, flags, need) = tail!(self, 0);
        // SAFETY: token indices are below the vocabulary and every row fits its buffer.
        unsafe {
            self.kernels.ops.embed(
                self.cases(grid(count)),
                embedded,
                self.f(l.table_rows),
                self.u(planes.inputs),
                w as u32,
                count as u32,
                stride,
                flags,
                need,
            )?;
        }
        let mut x = embedded;
        for (layer, &block) in self.blocks.iter().enumerate() {
            self.activate(planes, rows, x, block)?;
            let branch = self.f(planes.branch);
            self.mm(
                one(branch),
                one(self.f(planes.activated)),
                self.value(block.down),
                (rows, w, w),
                0,
            )?;
            x = self.f(planes.output_of(layer));
            let normalized = self.f(planes.normalized_write);
            self.norm(rows, normalized, branch, 0)?;
            self.residual::<false>(
                count,
                one(x),
                one(self.f(planes.midpoint)),
                normalized,
                l.depth_gain,
                0,
            )?;
        }
        let hidden = self.f(planes.hidden);
        self.copy(count, hidden, x)?;
        let classifier = self.transpose(self.f(l.table_rows), VOCAB, w, 0)?;
        self.mm(
            one(self.f(planes.logits)),
            one(hidden),
            classifier,
            (rows, w, VOCAB),
            0,
        )?;
        let (stride, flags, need) = tail!(self, 0);
        // SAFETY: the logits, labels and outputs cover `rows` rows.
        unsafe {
            self.kernels.loss.loss(
                self.cases(Grid::new(rows.div_ceil(8) as u32, 256)),
                self.f(planes.logit_gradient),
                self.f(planes.losses),
                self.u(planes.predictions),
                self.f(planes.logits),
                self.u(planes.labels),
                VOCAB as u32,
                rows as u32,
                normalizer,
                stride,
                flags,
                need,
            )?;
        }
        Ok(())
    }

    /// `Engine::activate` for a milli engine with the division grid's attention norms.
    fn activate(&self, planes: &Planes, rows: usize, x: P, block: Block) -> Result<()> {
        use flag::*;
        let l = self.layout;
        let w = WIDTH;
        let count = rows * w;
        let f = |at| self.f(at);
        let normalized_input = f(planes.normalized_input);
        let branch = f(planes.branch);
        self.norm(rows, normalized_input, x, INPUT)?;
        let qkv = f(planes.qkv);
        self.mm(
            one(qkv),
            pick(ALL_INPUTS, normalized_input, x),
            self.value(block.qkv),
            (rows, w, 3 * w),
            0,
        )?;
        let normalized_qkv = f(planes.normalized_qkv);
        self.mm(
            one(normalized_qkv),
            one(normalized_input),
            self.value(block.qkv),
            (rows, w, 3 * w),
            SPLIT,
        )?;
        let packed = 3 * count;
        let (stride, flags, need) = tail!(self, SPLIT);
        // SAFETY: each thread replaces only its own packed QKV element.
        unsafe {
            self.kernels.norm.qkv_inputs::<false>(
                self.cases(grid(packed)),
                qkv,
                qkv,
                normalized_qkv,
                self.word(l.input_parts),
                w as u32,
                packed as u32,
                stride,
                flags,
                need,
            )?;
        }
        self.attention_forward(planes, rows, self.value(block.score_scales))?;
        let attended = f(planes.output);
        let context = f(planes.context);
        self.norm(rows, context, attended, CONTEXT)?;
        let write = f(planes.write);
        self.mm(
            pick(WRITE, write, branch),
            pick(CONTEXT, context, attended),
            self.value(block.output),
            (rows, w, w),
            0,
        )?;
        self.norm(rows, branch, write, WRITE)?;
        let scaled = f(planes.scaled_write);
        self.residual::<true>(
            count,
            one(scaled),
            one(branch),
            branch,
            l.attention_gain,
            SCALED,
        )?;
        self.norm(rows, branch, scaled, SCALED)?;
        let sum = f(planes.sum);
        let midpoint = f(planes.midpoint);
        self.residual::<false>(
            count,
            pick(SUM, sum, midpoint),
            pick(SKIP, normalized_input, x),
            branch,
            l.sum_gain,
            0,
        )?;
        self.norm(rows, midpoint, sum, SUM)?;
        let preactivation = f(planes.preactivation);
        self.mm(
            one(preactivation),
            one(midpoint),
            self.value(block.up),
            (rows, w, w),
            0,
        )?;
        let activated = one(f(planes.activated));
        if self.silu {
            self.rms::<false, false, false, true>(rows, activated, preactivation, preactivation, 0)
        } else {
            self.rms::<false, true, true, false>(rows, activated, preactivation, preactivation, 0)
        }
    }

    /// `Attention::forward` for one head of width 32 without relative bias or a visibility mask.
    fn attention_forward(&self, planes: &Planes, rows: usize, scales: P) -> Result<()> {
        use flag::*;
        let l = self.layout;
        let f = |at| self.f(at);
        let count = rows * 3 * WIDTH;
        let launch = |n: usize| self.cases(Grid::new(n.div_ceil(4) as u32, 128));
        let run = launch(rows);
        let (qkv, attention_input, rotated) =
            (f(planes.qkv), f(planes.attention_input), f(planes.rotated));
        let normalized = pick(PROJECTED, attention_input, qkv);
        let score_input = pick(BEFORE, rotated, attention_input);
        let root_d = (WIDTH as f32).sqrt();
        let stride = self.stride();
        let flags = self.flags();
        // SAFETY: every buffer has the packed Q,K,V layout of the pinned kernels for `rows` rows.
        unsafe {
            self.kernels.qk.norm::<32>(
                launch(3 * rows),
                attention_input,
                qkv,
                1,
                (3 * rows) as u32,
                self.word(l.norm_parts),
                stride,
                flags,
                ACTIVE | PROJECTED,
            )?;
            self.kernels.norm.joint_qk::<false>(
                self.cases(warps(rows)),
                attention_input,
                qkv,
                qkv,
                1,
                WIDTH as u32,
                (2.0 * WIDTH as f32).recip(),
                stride,
                flags,
                ACTIVE | JOINT,
            )?;
            self.kernels.qk.rotate::<false>(
                self.cases(grid(count)),
                rotated,
                rotated,
                0,
                normalized.first,
                normalized.second,
                normalized.bit,
                f(l.rope),
                WIDTH as u32,
                1,
                LENGTH as u32,
                count as u32,
                stride,
                flags,
                ACTIVE,
            )?;
            self.kernels.ssmax.forward(
                self.cases(grid(count)),
                attention_input,
                rotated,
                scales,
                WIDTH as u32,
                WIDTH as u32,
                root_d,
                count as u32,
                stride,
                flags,
                ACTIVE | NOT_BEFORE,
            )?;
            self.kernels.score_forward.forward::<32>(
                run,
                f(planes.output),
                f(planes.probabilities),
                f(planes.scores),
                f(planes.score_inverse),
                self.word(l.score_order),
                scales,
                1.0,
                score_input.first,
                score_input.second,
                score_input.bit,
                1,
                LENGTH as u32,
                rows as u32,
                0,
                stride,
                flags,
                ACTIVE | SCORE,
            )?;
            self.kernels.forward.forward::<32>(
                run,
                f(planes.output),
                f(planes.probabilities),
                attention_input,
                1,
                LENGTH as u32,
                rows as u32,
                0,
                stride,
                flags,
                ACTIVE | NO_SCORE,
            )?;
        }
        Ok(())
    }

    /// `Engine::backward_from` for an update of `rows` rows, after `forward` on the update's planes.
    pub fn backward(&self, rows: usize) -> Result<()> {
        use flag::*;
        let l = self.layout;
        let (p, r) = (&l.train, &l.reverse);
        let f = |at| self.f(at);
        let w = WIDTH;
        let count = rows * w;
        let (upstream, branch, matrix_input, midpoint) = (
            f(r.upstream),
            f(p.branch),
            f(r.matrix_input),
            f(p.normalized_write),
        );
        let layers = self.blocks.len();
        let last = layers - 1;
        let table_gradient = f(l.table_gradient);
        let dl = f(p.logit_gradient);
        self.weight_gradient(
            table_gradient,
            one(dl),
            one(f(p.hidden)),
            (rows, VOCAB, w),
            0,
        )?;
        self.mm(one(branch), one(dl), f(l.table_rows), (rows, VOCAB, w), 0)?;
        let adjoints = rows * w * layers;
        let (stride, flags, need) = tail!(self, 0);
        // SAFETY: the adjoints of every layer cover the update's rows.
        unsafe {
            self.kernels.norm.clear_adjoint_rows(
                self.cases(grid(adjoints)),
                f(r.gradients()),
                adjoints as u32,
                count as u32,
                (p.rows * w) as u32,
                stride,
                flags,
                need,
            )?;
        }
        self.copy(count, f(r.gradient_of(last)), branch)?;
        for (level, &block) in self.blocks.iter().enumerate().rev() {
            let x = if level == 0 {
                f(p.embedded)
            } else {
                f(p.output_of(level - 1))
            };
            let incoming = f(r.gradient_of(level));
            self.activate(p, rows, x, block)?;
            self.residual::<true>(count, one(branch), one(incoming), incoming, l.depth_gain, 0)?;
            let activated = f(p.activated);
            self.mm(
                one(midpoint),
                one(activated),
                self.value(block.down),
                (rows, w, w),
                0,
            )?;
            self.norm_back(rows, one(upstream), midpoint, branch, 0)?;
            let activation_gradient = f(r.ffn_activation);
            self.linear_backward(
                one(activation_gradient),
                one(upstream),
                one(activated),
                block.down,
                (rows, w, w),
                0,
            )?;
            let preactivation = one(f(r.preactivation));
            if self.silu {
                self.rms::<true, false, false, true>(
                    rows,
                    preactivation,
                    f(p.preactivation),
                    activation_gradient,
                    0,
                )?;
            } else {
                self.rms::<true, true, true, false>(
                    rows,
                    preactivation,
                    f(p.preactivation),
                    activation_gradient,
                    0,
                )?;
            }
            self.linear_backward(
                one(matrix_input),
                preactivation,
                one(f(p.midpoint)),
                block.up,
                (rows, w, w),
                0,
            )?;
            self.add(matrix_input, one(incoming), count, 0)?;
            self.norm_back(rows, one(midpoint), f(p.sum), matrix_input, SUM)?;
            self.copy_where(count, midpoint, matrix_input, NO_SUM)?;
            let scaled = f(p.scaled_write);
            self.norm_back(rows, one(upstream), scaled, midpoint, SCALED)?;
            self.residual::<true>(
                count,
                one(branch),
                pick(SCALED, upstream, midpoint),
                midpoint,
                l.attention_gain,
                0,
            )?;
            self.norm_back(rows, one(upstream), f(p.write), branch, WRITE)?;
            let attended = f(p.output);
            self.linear_backward(
                one(matrix_input),
                pick(WRITE, upstream, branch),
                pick(CONTEXT, f(p.context), attended),
                block.output,
                (rows, w, w),
                0,
            )?;
            self.norm_back(rows, one(upstream), attended, matrix_input, CONTEXT)?;
            self.attention_backward(
                rows,
                pick(CONTEXT, upstream, matrix_input),
                block,
                level == last,
            )?;
            self.attention_input_backward(x, block.qkv, rows)?;
            self.norm_back(rows, one(branch), x, midpoint, SKIP)?;
            self.add(upstream, pick(SKIP, branch, midpoint), count, 0)?;
            if level > 0 {
                self.add(f(r.gradient_of(level - 1)), one(upstream), count, 0)?;
            }
        }
        let (stride, flags, need) = tail!(self, 0);
        // SAFETY: input lookups accumulate into the tied table's gradient.
        unsafe {
            self.kernels.ops.embed_bwd(
                self.cases(grid(VOCAB * w)),
                table_gradient,
                upstream,
                self.u(p.inputs),
                w as u32,
                VOCAB as u32,
                rows as u32,
                stride,
                flags,
                need,
            )?;
        }
        self.norm_back(VOCAB, one(self.grad(0)), self.value(0), table_gradient, 0)
    }

    /// `copy_plane` for the cases with `need`.
    fn copy_where(&self, count: usize, out: P, x: P, need: u32) -> Result<()> {
        self.residual::<true>(count, one(out), one(x), x, self.layout.one, need)
    }

    /// `Attention::backward` with the gradient `dy` of the attention output, into the packed
    /// QKV gradient.
    fn attention_backward(
        &self,
        rows: usize,
        dy: Choice<f32>,
        block: Block,
        reset: bool,
    ) -> Result<()> {
        use flag::*;
        let l = self.layout;
        let (p, r) = (&l.train, &l.reverse);
        let f = |at| self.f(at);
        let count = rows * 3 * WIDTH;
        let run = self.cases(Grid::new(rows.div_ceil(4) as u32, 128));
        let norm = self.cases(Grid::new((rows * 3) as u32, 32));
        let (rotated_gradient, score_gradient, anchor_gradient, value_gradient) = (
            f(r.rotated_gradient),
            f(r.score_gradient),
            f(r.anchor_gradient),
            f(r.value_gradient),
        );
        let (probabilities, attention_input, rotated, qkv) = (
            f(p.probabilities),
            f(p.attention_input),
            f(p.rotated),
            f(p.qkv),
        );
        let score_input = pick(BEFORE, rotated, attention_input);
        let scales = self.value(block.score_scales);
        let scale_gradients = self.grad(block.score_scales);
        let dx = f(r.qkv);
        let normalized_gradient = f(r.normalized_gradient);
        let rotate_output = pick(PROJECTED, normalized_gradient, dx);
        let stride = self.stride();
        let flags = self.flags();
        // SAFETY: the buffers of `attention_forward`, and the reverse pass's own, each for `rows`
        // rows; the first reverse layer resets the frequency gradient.
        unsafe {
            self.kernels.score_backward.query_backward::<32>(
                run,
                rotated_gradient,
                score_gradient,
                f(p.scores),
                f(p.score_inverse),
                self.word(l.score_order),
                scales,
                f(r.scale_gradient),
                1.0,
                anchor_gradient,
                value_gradient,
                dy.first,
                dy.second,
                dy.bit,
                probabilities,
                score_input.first,
                score_input.second,
                score_input.bit,
                1,
                LENGTH as u32,
                rows as u32,
                0,
                stride,
                flags,
                ACTIVE | SCORE,
            )?;
            self.kernels.backward.query_backward::<32>(
                run,
                rotated_gradient,
                score_gradient,
                anchor_gradient,
                value_gradient,
                dy.first,
                dy.second,
                dy.bit,
                probabilities,
                attention_input,
                1,
                LENGTH as u32,
                rows as u32,
                0,
                stride,
                flags,
                ACTIVE | NO_SCORE,
            )?;
            self.kernels.qk.key_backward::<32>(
                run,
                rotated_gradient,
                score_gradient,
                anchor_gradient,
                value_gradient,
                probabilities,
                score_input.first,
                score_input.second,
                score_input.bit,
                1,
                LENGTH as u32,
                rows as u32,
                stride,
                flags,
                ACTIVE,
            )?;
            self.kernels.norm.position_backward(
                self.cases(grid(1)),
                scale_gradients,
                f(r.scale_gradient),
                1,
                rows as u32,
                1,
                stride,
                flags,
                ACTIVE | BEFORE,
            )?;
            self.kernels.ssmax.backward::<32>(
                self.cases(Grid::new(1, batched::ssmax::kernels::THREADS as u32)),
                scale_gradients,
                rotated_gradient,
                rotated,
                scales,
                WIDTH as u32,
                (WIDTH as f32).sqrt(),
                (rows * WIDTH) as u32,
                stride,
                flags,
                ACTIVE | NOT_BEFORE,
            )?;
            self.kernels.rotary.frequency_backward(
                self.cases(Grid::new(BANDS as u32, 32)),
                self.grad(self.alpha),
                rotated,
                rotated_gradient,
                f(l.angles),
                BANDS as u32,
                1,
                LENGTH as u32,
                rows as u32,
                u32::from(reset),
                stride,
                flags,
                ACTIVE,
            )?;
            self.kernels.qk.rotate::<true>(
                self.cases(grid(count)),
                rotate_output.first,
                rotate_output.second,
                rotate_output.bit,
                rotated_gradient,
                rotated_gradient,
                0,
                f(l.rope),
                WIDTH as u32,
                1,
                LENGTH as u32,
                count as u32,
                stride,
                flags,
                ACTIVE,
            )?;
            self.kernels.qk.norm_backward::<32>(
                norm,
                dx,
                qkv,
                normalized_gradient,
                1,
                self.word(l.norm_parts),
                stride,
                flags,
                ACTIVE | PROJECTED,
            )?;
            self.kernels.norm.joint_qk::<true>(
                self.cases(warps(rows)),
                dx,
                qkv,
                normalized_gradient,
                1,
                WIDTH as u32,
                (2.0 * WIDTH as f32).recip(),
                stride,
                flags,
                ACTIVE | JOINT,
            )?;
        }
        Ok(())
    }

    /// `Engine::attention_input_backward`: the packed QKV gradient through the projections and
    /// the input norms, into `upstream`.
    fn attention_input_backward(&self, x: P, offset: usize, rows: usize) -> Result<()> {
        use flag::*;
        let l = self.layout;
        let (p, r) = (&l.train, &l.reverse);
        let f = |at| self.f(at);
        let w = WIDTH;
        let count = rows * w;
        let dims = (rows, w, 3 * w);
        let (upstream, branch, packed) = (f(r.upstream), f(p.branch), f(r.qkv));
        let normalized = f(p.normalized_input);
        let (raw, normalized_part) = (f(r.raw_qkv_gradient), f(p.normalized_qkv));
        let packed_count = 3 * count;
        let (stride, flags, need) = tail!(self, SPLIT);
        // SAFETY: both outputs cover the packed gradient and are disjoint.
        unsafe {
            self.kernels.norm.qkv_inputs::<true>(
                self.cases(grid(packed_count)),
                packed,
                raw,
                normalized_part,
                self.word(l.input_parts),
                w as u32,
                packed_count as u32,
                stride,
                flags,
                need,
            )?;
        }
        // No input norm: the raw input's product. Split: the raw part's, before the
        // normalized part's below. All three normalized: the normalized input's.
        self.linear_backward(
            pick(ALL_INPUTS, branch, upstream),
            pick(SPLIT, raw, packed),
            pick(ALL_INPUTS, normalized, x),
            offset,
            dims,
            0,
        )?;
        self.weight_gradient(
            f(l.weight_gradient),
            one(normalized),
            one(normalized_part),
            dims,
            SPLIT,
        )?;
        self.add(
            self.grad(offset),
            one(f(l.weight_gradient)),
            w * 3 * w,
            SPLIT,
        )?;
        let transpose = self.transpose(self.value(offset), w, 3 * w, SPLIT)?;
        self.mm(
            one(branch),
            one(normalized_part),
            transpose,
            (rows, 3 * w, w),
            SPLIT,
        )?;
        let matrix_input = f(r.matrix_input);
        self.norm_back(
            rows,
            pick(SPLIT, matrix_input, upstream),
            x,
            branch,
            SOME_INPUTS,
        )?;
        self.add(upstream, one(matrix_input), count, SPLIT)
    }
}
