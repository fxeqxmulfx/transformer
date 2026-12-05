//! The division model's launches for a batch: `Engine::forward_staged`, `Engine::backward_from`
//! and the replay's update for the grid's shape (width 32, one head, FFN width 32, two tokens, one
//! middle pass, LeRoPE and SSMax): the fused kernels of `fused` for the layers, and the replay's
//! own kernels, case-batched, for the rest. Each launch covers every case of the batch,
//! and where the engine's work depends on the mask, a launch takes the case's choice: it runs for
//! the cases whose flags have its `need`, and reads or writes the buffer that the case's flags pick.
use super::layout::{BANDS, LENGTH, Layout, Planes, VOCAB, WIDTH};
use super::fused::device::Kernels as Fused;
use super::step::device::{ACTIVE, Kernels as Step};
use crate::batched;
use crate::engine::{Result, grid, warps};
use kernite_cuda::{Cuda, Grid, Ptr};

type P = Ptr<f32>;
type U = Ptr<u32>;

/// The bits of a case's flags: `ACTIVE`, then what its mask makes the engine do.
pub(super) mod flag {
    pub use super::super::fused::device::{
        ALL_INPUTS, BEFORE, CONTEXT, INPUT, JOINT, NO_SCORE, NO_SUM, NOT_BEFORE, PROJECTED, SCALED,
        SCORE, SKIP, SOME_INPUTS, SPLIT, SUM, WRITE,
    };
}

const _: () = assert!(super::fused::device::ACTIVE == ACTIVE);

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

/// The SSMax kernels' `sqrt(d)`, of the head width.
fn root_d() -> f32 {
    (WIDTH as f32).sqrt()
}

pub(super) struct Kernels {
    gemm: batched::gemm::kernels::Kernels,
    weight_gemm: batched::weight_gemm::kernels::Kernels,
    ops: batched::base_ops::kernels::Kernels,
    norm: batched::kernels::kernels::Kernels,
    rotary: batched::rotary::kernels::Kernels,
    loss: batched::stable_loss::kernels::Kernels,
    fused: Fused,
    pub step: Step,
}

impl Kernels {
    pub fn load(cuda: &Cuda) -> Result<Self> {
        Ok(Self {
            gemm: batched::gemm::kernels::Kernels::load(cuda)?,
            weight_gemm: batched::weight_gemm::kernels::Kernels::load(cuda)?,
            ops: batched::base_ops::kernels::Kernels::load(cuda)?,
            norm: batched::kernels::kernels::Kernels::load(cuda)?,
            rotary: batched::rotary::kernels::Kernels::load(cuda)?,
            loss: batched::stable_loss::kernels::Kernels::load(cuda)?,
            fused: Fused::load(cuda)?,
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
    /// The maps of `fused`: where the buffers of an update and of a score lie in an arena.
    pub maps: [U; 2],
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

    /// `Engine::forward_staged` over the `rows` rows of `planes`, with the loss normalizer: the
    /// update's planes, whose layer outputs the reverse pass reads, or the score's, which keep
    /// only the last.
    pub fn forward(&self, planes: &Planes, rows: usize, normalizer: f32) -> Result<()> {
        use super::fused::device::THREADS;
        let l = self.layout;
        let w = WIDTH;
        let update = std::ptr::eq(planes, &l.train);
        let map = self.maps[usize::from(!update)];
        self.norm(VOCAB, self.f(l.table_rows), self.value(0), 0)?;
        let launch = self.cases(Grid::new(rows.div_ceil(THREADS) as u32, THREADS as u32));
        let (layers, rows_u32, root_d) = (self.blocks.len() as u32, rows as u32, root_d());
        let (arena, stride) = (self.f(0), self.stride());
        let fused = &self.kernels.fused;
        // SAFETY: the map gives each buffer of `planes` for `rows` rows and the weights of
        // every layer, all within each case's arena.
        unsafe {
            match (self.silu, update) {
                (false, false) => fused.forward::<false, false>(
                    launch, arena, map, layers, rows_u32, root_d, stride,
                ),
                (false, true) => fused.forward::<false, true>(
                    launch, arena, map, layers, rows_u32, root_d, stride,
                ),
                (true, false) => fused.forward::<true, false>(
                    launch, arena, map, layers, rows_u32, root_d, stride,
                ),
                (true, true) => fused.forward::<true, true>(
                    launch, arena, map, layers, rows_u32, root_d, stride,
                ),
            }?;
        }
        let hidden = self.f(planes.hidden);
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

    /// `Engine::activate` of layer `level` on the update's input to it at word `input`, and the
    /// FFN's down projection into the update's `normalized_write`: the planes that the reverse
    /// pass of the layer reads.
    fn planes(&self, level: usize, input: usize, rows: usize) -> Result<()> {
        use super::fused::device::THREADS;
        let launch = self.cases(Grid::new(rows.div_ceil(THREADS) as u32, THREADS as u32));
        let (map, arena, stride) = (self.maps[0], self.f(0), self.stride());
        let (level, input, rows) = (level as u32, input as u32, rows as u32);
        let fused = &self.kernels.fused;
        // SAFETY: as in `forward`, for the update's planes and layer `level`.
        unsafe {
            if self.silu {
                fused.planes::<true>(launch, arena, map, level, input, rows, root_d(), stride)
            } else {
                fused.planes::<false>(launch, arena, map, level, input, rows, root_d(), stride)
            }?;
        }
        Ok(())
    }

    /// `Engine::backward_from` for an update of `rows` rows, after `forward` on the update's
    /// planes: for each layer from the last, `planes` recomputes the layer's planes, `reverse`
    /// takes each row's gradient from the layer's output to its input, and `reduce` sums the
    /// rows into the layer's weight gradients, its score scale's and the frequency gradient.
    pub fn backward(&self, rows: usize) -> Result<()> {
        use super::fused::device::{JOBS, REDUCERS, THREADS};
        let l = self.layout;
        let (p, r) = (&l.train, &l.reverse);
        let f = |at| self.f(at);
        let w = WIDTH;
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
        self.mm(one(f(p.branch)), one(dl), f(l.table_rows), (rows, VOCAB, w), 0)?;
        if !rows.is_multiple_of(32) {
            return Err("the fused reverse pass sums rows in chunks of 32".into());
        }
        let (map, arena, stride) = (self.maps[0], self.f(0), self.stride());
        let each = self.cases(Grid::new(rows.div_ceil(THREADS) as u32, THREADS as u32));
        let jobs = self.cases(Grid::new(JOBS as u32, REDUCERS as u32));
        let fused = &self.kernels.fused;
        for level in (0..layers).rev() {
            let input = if level == 0 {
                p.embedded
            } else {
                p.output_of(level - 1)
            };
            let incoming = if level == last {
                p.branch
            } else {
                r.gradient_of(level)
            };
            let outgoing = if level == 0 {
                r.upstream
            } else {
                r.gradient_of(level - 1)
            };
            self.planes(level, input, rows)?;
            let (level, input, rows) = (level as u32, input as u32, rows as u32);
            let (incoming, outgoing) = (incoming as u32, outgoing as u32);
            let (accumulate, reset) = (u32::from(level > 0), u32::from(level as usize == last));
            // The planes of the layers' gradients are tiled, those of the replay's kernels not.
            let layouts = u32::from(level as usize != last) | accumulate << 1;
            // SAFETY: the map gives every plane of the update and of its reverse pass for `rows`
            // rows, and the weights and gradients of layer `level`, within each case's arena.
            unsafe {
                if self.silu {
                    fused.reverse::<true>(
                        each, arena, map, level, input, incoming, outgoing, accumulate, layouts,
                        rows, root_d(), stride,
                    )
                } else {
                    fused.reverse::<false>(
                        each, arena, map, level, input, incoming, outgoing, accumulate, layouts,
                        rows, root_d(), stride,
                    )
                }?;
                fused.reduce(jobs, arena, map, level, input, reset, rows, root_d(), stride)?;
            }
        }
        let (stride, flags, need) = tail!(self, 0);
        // SAFETY: input lookups accumulate into the tied table's gradient.
        unsafe {
            self.kernels.ops.embed_bwd(
                self.cases(grid(VOCAB * w)),
                table_gradient,
                f(r.upstream),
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
}
