//! Capri-Milli MNIST on the GPU, by the kernels of `capri_centi_v5`: each example one causal sequence of 789 token
//! rows, run forward and back in stacks of at most `CHUNK` sequences of one order, then AdamW.
//!
//! The products are FP16 on tensor cores with FP16 sums that go to f32 every 128 products, but for the logits, whose
//! products and sums are f32. Activations are kept FP16, the residual stream and every gradient that a kernel sums are
//! f32. The gradient is that of `Σ CE`; AdamW scales it by `1 / B`.

use crate::layout::{BLACK, Order, PIXELS, SIDE, VOCABULARY, WHITE, digit_token, snake, token_byte};
use capri_centi_v5::gpu::gemm::{self, Layout as Form, Output, Product};
use capri_centi_v5::gpu::{attention, rows};
use capri_centi_v5::model::{Config, Layout, initial_parameters};
use capri_centi_v5::random::MersenneTwister;
use kernite_cuda::{Buffer, Cuda, Error, Grid, Ptr, f16};

/// The vocabulary padded to the products' multiple of 128: the logits' columns and Ê's FP16 rows.
pub const COLUMNS: usize = 128;
/// Sequences a stack holds at most: a chunk of a batch, all of one order.
pub const CHUNK: usize = 128;
/// Updates without a retry after which the loss scale doubles.
const GROWTH: u64 = 20;
/// The smallest loss scale tried.
const LOWEST_SCALE: f32 = 1.0 / (1u32 << 24) as f32;

fn round_up(value: usize, unit: usize) -> usize {
    value.div_ceil(unit) * unit
}

fn shifted<T>(pointer: Ptr<T>, elements: usize) -> Ptr<T> {
    Ptr::new(pointer.addr() + (elements * std::mem::size_of::<T>()) as u64)
}

fn null<T>() -> Ptr<T> {
    Ptr::new(0)
}

fn as32(value: usize) -> u32 {
    u32::try_from(value).expect("a count that fits 32 bits")
}

struct Kernels {
    gemm: gemm::kernels::Kernels,
    attention: attention::kernels::Kernels,
    rows: rows::kernels::Kernels,
}

/// The rows of one pass through the stack: `sequences` of `length` rows each, row `r` of a sequence at
/// `positions[r]`, its causal index `r`.
#[derive(Clone, Copy)]
struct Geometry {
    rows: usize,
    padded: usize,
    sequences: usize,
    length: usize,
    stride: usize,
    positions: Ptr<u32>,
}

impl Geometry {
    fn new(sequences: usize, length: usize, positions: Ptr<u32>) -> Self {
        let rows = sequences * length;
        Self { rows, padded: round_up(rows, 128), sequences, length, stride: round_up(length, 16), positions }
    }

    fn heads_first(&self) -> usize {
        self.sequences * self.stride
    }
}

/// What a visit keeps for its backward pass.
struct Visit {
    input: Buffer<f16>,
    q: Buffer<f16>,
    k: Buffer<f16>,
    v: Buffer<f16>,
    inverse_q: Buffer<f32>,
    inverse_k: Buffer<f32>,
    lse: Buffer<f32>,
    attended: Buffer<f16>,
    output: Buffer<f16>,
    output_inverse: Buffer<f32>,
    middle: Buffer<f16>,
    up: Buffer<f16>,
    activated: Buffer<f16>,
    down: Buffer<f16>,
    down_inverse: Buffer<f32>,
}

impl Visit {
    fn new(cuda: &Cuda, config: &Config, padded: usize, heads_first: usize) -> Result<Self, Error> {
        let (width, inner, heads) = (config.width, config.inner, config.heads);
        Ok(Self {
            input: cuda.alloc(padded * width)?,
            q: cuda.alloc(heads * heads_first * 16)?,
            k: cuda.alloc(heads * heads_first * 16)?,
            v: cuda.alloc(heads * heads_first * 16)?,
            inverse_q: cuda.alloc(heads * heads_first)?,
            inverse_k: cuda.alloc(heads * heads_first)?,
            lse: cuda.alloc(heads * heads_first)?,
            attended: cuda.alloc(padded * width)?,
            output: cuda.alloc(padded * width)?,
            output_inverse: cuda.alloc(padded)?,
            middle: cuda.alloc(padded * width)?,
            up: cuda.alloc(padded * inner)?,
            activated: cuda.alloc(padded * inner)?,
            down: cuda.alloc(padded * width)?,
            down_inverse: cuda.alloc(padded)?,
        })
    }
}

/// The activations of every visit over a stack of rows, and their residual stream.
struct Stack {
    visits: Vec<Visit>,
    /// X_E in FP16, which the logits read.
    last: Buffer<f16>,
    stream: Buffer<f32>,
    padded: usize,
    heads_first: usize,
}

/// What the stack's passes share in turn: the products' outputs that no backward pass reads, and the gradients.
struct Scratch {
    projected: Buffer<f16>,
    logits: Buffer<f32>,
    logit_gradient: Buffer<f16>,
    gradient: Buffer<f32>,
    branch_gradient: Buffer<f16>,
    up_gradient: Buffer<f16>,
    attended_gradient: Buffer<f16>,
    query_gradient: Buffer<f16>,
    key_gradient: Buffer<f16>,
    value_gradient: Buffer<f16>,
    diagonal: Buffer<f32>,
    projected_gradient: Buffer<f16>,
    sources: Buffer<i32>,
    targets: Buffer<i32>,
}

impl Scratch {
    fn new(cuda: &Cuda, config: &Config, padded: usize, heads_first: usize) -> Result<Self, Error> {
        let (width, inner, heads) = (config.width, config.inner, config.heads);
        Ok(Self {
            projected: cuda.alloc(padded * 3 * width)?,
            logits: cuda.alloc(padded * COLUMNS)?,
            logit_gradient: cuda.alloc(padded * COLUMNS)?,
            gradient: cuda.alloc(padded * width)?,
            branch_gradient: cuda.alloc(padded * width)?,
            up_gradient: cuda.alloc(padded * inner)?,
            attended_gradient: cuda.alloc(padded * width)?,
            query_gradient: cuda.alloc(heads * heads_first * 16)?,
            key_gradient: cuda.alloc(heads * heads_first * 16)?,
            value_gradient: cuda.alloc(heads * heads_first * 16)?,
            diagonal: cuda.alloc(heads * heads_first)?,
            projected_gradient: cuda.alloc(padded * 3 * width)?,
            sources: cuda.alloc(padded)?,
            targets: cuda.alloc(padded)?,
        })
    }
}

/// What one batch gave: the sums of the cross-entropies (recognition L_text and L_img, drawing L_text and L_img), the
/// norm of the gradient of the mean, whether every entry of the gradient is finite, and the chunks run again.
pub struct Update {
    pub sums: [f64; 4],
    pub norm: f64,
    pub finite: bool,
    pub retries: usize,
}

/// FP16 copies of the weights the products read, each at a multiple of 64 elements: W_qkv, W_O, W_up, W_down.
struct Halves {
    values: Buffer<f16>,
    at: Vec<[usize; 4]>,
}

pub struct Network {
    pub config: Config,
    pub layout: Layout,
    cuda: Cuda,
    kernels: Kernels,
    pub orders: [Order; 2],
    parameters: Buffer<f32>,
    gradient: Buffer<f32>,
    first: Buffer<f32>,
    second: Buffer<f32>,
    decays: Buffer<u8>,
    halves: Halves,
    table: Buffer<f32>,
    /// Ê in FP16, `COLUMNS` rows of which those past the vocabulary stay 0.
    table_halves: Buffer<f16>,
    table_inverse: Buffer<f32>,
    table_gradient: Buffer<f32>,
    /// What one chunk adds, times its loss scale, before it is found finite: the weights' gradient and Ê's.
    chunk_gradient: Buffer<f32>,
    chunk_table_gradient: Buffer<f32>,
    /// Of each chunk, the count of the values its gradient took that are not finite.
    flags: Buffer<u32>,
    stack: Stack,
    scratch: Scratch,
    /// Of each chunk, the sums of its cross-entropies of the digit and of the rest.
    sums: Buffer<f64>,
    norms: Buffer<f64>,
    /// `(y, x)` of the rows of each order.
    positions: [Buffer<u32>; 2],
    /// AdamW's updates so far.
    pub steps: u64,
    /// The power of two that the logits' gradient is multiplied by, so that every gradient stays inside FP16's range.
    /// A chunk whose gradient is not finite is worked out again at a 16th of its scale; the scale halves after an
    /// update that needed it, and doubles, up to 1, after `GROWTH` that did not.
    pub loss_scale: f32,
    /// Updates without a retry since the loss scale last changed.
    pub clean: u64,
}

fn positions_of(cuda: &Cuda, order: &Order) -> Result<Buffer<u32>, Error> {
    let flat: Vec<u32> = order.position.iter().flat_map(|&(y, x)| [y, x]).collect();
    cuda.upload(&flat)
}

impl Network {
    pub fn new(cuda: Cuda, config: Config, seed: u32) -> Result<Self, Error> {
        if let Err(message) = config.check() {
            panic!("{message}");
        }
        assert_eq!(config.vocabulary, VOCABULARY, "the tokens of black and white digits");
        let layout = config.layout();
        let kernels = Kernels {
            gemm: gemm::kernels::Kernels::load(&cuda)?,
            attention: attention::kernels::Kernels::load(&cuda)?,
            rows: rows::kernels::Kernels::load(&cuda)?,
        };
        let orders = [Order::new(false), Order::new(true)];
        let (width, inner) = (config.width, config.inner);
        let length = orders[0].rows();
        let padded = round_up(CHUNK * length, 128);
        let heads_first = CHUNK * round_up(length, 16);
        let mut at = 0;
        let mut take = |count: usize| {
            let start = at;
            at = round_up(at + count, 64);
            start
        };
        let half_at: Vec<[usize; 4]> = (0..config.depth)
            .map(|_| [take(3 * width * width), take(width * width), take(width * inner), take(inner * width)])
            .collect();
        let decays: Vec<u8> = layout.decays(&config).into_iter().map(u8::from).collect();
        let visits: Result<Vec<Visit>, Error> =
            config.visits().iter().map(|_| Visit::new(&cuda, &config, padded, heads_first)).collect();
        Ok(Self {
            halves: Halves { values: cuda.alloc(at)?, at: half_at },
            parameters: cuda.upload(&initial_parameters(&config, seed))?,
            gradient: cuda.alloc(layout.total)?,
            first: cuda.alloc(layout.total)?,
            second: cuda.alloc(layout.total)?,
            decays: cuda.upload(&decays)?,
            table: cuda.alloc(VOCABULARY * width)?,
            table_halves: cuda.alloc(COLUMNS * width)?,
            table_inverse: cuda.alloc(VOCABULARY)?,
            table_gradient: cuda.alloc(COLUMNS * width)?,
            chunk_gradient: cuda.alloc(layout.total)?,
            chunk_table_gradient: cuda.alloc(COLUMNS * width)?,
            flags: cuda.alloc(64)?,
            stack: Stack {
                visits: visits?,
                last: cuda.alloc(padded * width)?,
                stream: cuda.alloc(padded * width)?,
                padded,
                heads_first,
            },
            scratch: Scratch::new(&cuda, &config, padded, heads_first)?,
            sums: cuda.alloc(128)?,
            norms: cuda.alloc(2)?,
            positions: [positions_of(&cuda, &orders[0])?, positions_of(&cuda, &orders[1])?],
            config,
            layout,
            kernels,
            orders,
            cuda,
            steps: 0,
            loss_scale: 1.0,
            clean: 0,
        })
    }

    pub fn cuda(&self) -> &Cuda {
        &self.cuda
    }

    pub fn parameters(&self) -> Result<Vec<f32>, Error> {
        self.parameters.read()
    }

    pub fn gradient_values(&self) -> Result<Vec<f32>, Error> {
        self.gradient.read()
    }

    /// The parameters and AdamW's moments, for a checkpoint.
    pub fn state(&self) -> Result<[Vec<f32>; 3], Error> {
        Ok([self.parameters.read()?, self.first.read()?, self.second.read()?])
    }

    pub fn restore(&mut self, state: &[Vec<f32>; 3], steps: u64) -> Result<(), Error> {
        self.parameters.write(&state[0])?;
        self.first.write(&state[1])?;
        self.second.write(&state[2])?;
        self.steps = steps;
        Ok(())
    }

    pub fn set_parameters(&mut self, values: &[f32]) -> Result<(), Error> {
        self.parameters.write(values)
    }

    #[allow(clippy::too_many_arguments)]
    fn product(
        &self,
        layout: Form,
        a: Ptr<f16>,
        lda: usize,
        b: Ptr<f16>,
        ldb: usize,
        output: Output,
        ldc: usize,
        shape: [usize; 3],
        half: bool,
    ) -> Result<(), Error> {
        let [m, n, k] = shape;
        let product = Product { layout, a, lda, b, ldb, output, ldc, m, n, k, alpha: 1.0, half };
        // SAFETY: every operand is a buffer of the network that holds the rows and columns the shapes name.
        unsafe { gemm::launch(&self.kernels.gemm, &product) }
    }

    fn weight(&self, block: usize, which: usize) -> Ptr<f16> {
        shifted(self.halves.values.ptr(), self.halves.at[block][which])
    }

    fn parameter(&self, at: usize) -> Ptr<f32> {
        shifted(self.parameters.ptr(), at)
    }

    /// Where the gradient of the parameter at `at` is added, for one chunk.
    fn gradient_at(&self, at: usize) -> Ptr<f32> {
        shifted(self.chunk_gradient.ptr(), at)
    }

    fn warps(rows: usize) -> Grid {
        Grid::new(as32(rows.div_ceil(rows::kernels::ROWS)), as32(rows::kernels::THREADS))
    }

    fn threads(count: usize) -> Grid {
        Grid::new(as32(count.div_ceil(rows::kernels::THREADS)), as32(rows::kernels::THREADS))
    }

    /// Ê = rms(Emb) and the FP16 weights, from the parameters as they are.
    fn prepare(&self) -> Result<(), Error> {
        let (width, inner) = (self.config.width, self.config.inner);
        let sizes = [3 * width * width, width * width, width * inner, inner * width];
        let kernels = &self.kernels.rows;
        // SAFETY: the table and its inverse hold VOCABULARY rows; the FP16 table and the copies are as large.
        unsafe {
            kernels.table(
                Self::warps(VOCABULARY),
                self.parameter(self.layout.embedding),
                self.table.ptr(),
                self.table_halves.ptr(),
                self.table_inverse.ptr(),
                as32(VOCABULARY),
                as32(width),
            )?;
            for block in 0..self.config.depth {
                let sources = [
                    self.layout.query_key_value[block],
                    self.layout.output[block],
                    self.layout.up[block],
                    self.layout.down[block],
                ];
                for which in 0..4 {
                    kernels.halve(
                        Self::threads(sizes[which]),
                        self.parameter(sources[which]),
                        self.weight(block, which),
                        as32(sizes[which]),
                    )?;
                }
            }
        }
        Ok(())
    }

    /// The first rows of the stack: the rows of Ê of the tokens in `scratch.sources`.
    fn gather(&self, geometry: &Geometry) -> Result<(), Error> {
        // SAFETY: the sources are tokens of Ê; the stack holds `padded` rows.
        unsafe {
            self.kernels.rows.gather(
                Self::warps(geometry.padded),
                self.scratch.sources.ptr(),
                self.table.ptr(),
                null(),
                self.stack.stream.ptr(),
                self.stack.visits[0].input.ptr(),
                as32(geometry.rows),
                as32(geometry.padded),
                as32(self.config.width),
            )
        }
    }

    /// The forward pass of every visit over the stack's first rows.
    fn forward(&self, geometry: &Geometry) -> Result<(), Error> {
        let config = &self.config;
        let (width, inner, heads) = (config.width, config.inner, config.heads);
        let gamma = config.gamma() as f32;
        let (rows, padded) = (geometry.rows, geometry.padded);
        let heads_first = geometry.heads_first();
        let stack = &self.stack;
        assert!(padded <= stack.padded && heads_first <= stack.heads_first, "a stack too small for its rows");
        let scratch = &self.scratch;
        let visits = config.visits();
        for (index, &block) in visits.iter().enumerate() {
            let visit = &stack.visits[index];
            let next = if index + 1 < visits.len() { stack.visits[index + 1].input.ptr() } else { stack.last.ptr() };
            self.product(
                Form::RowsRows,
                visit.input.ptr(),
                width,
                self.weight(block, 0),
                3 * width,
                Output::Halves(scratch.projected.ptr()),
                3 * width,
                [padded, 3 * width, width],
                true,
            )?;
            // SAFETY: the rows, heads and places of the geometry are inside the stack's buffers.
            unsafe {
                self.kernels.rows.project(
                    // Warps of 8 rows of `HEAD_GROUP` heads, the last rows' too.
                    Self::threads(round_up(rows, 8) * heads),
                    scratch.projected.ptr(),
                    geometry.positions,
                    self.parameter(self.layout.delta),
                    visit.q.ptr(),
                    visit.k.ptr(),
                    visit.v.ptr(),
                    visit.inverse_q.ptr(),
                    visit.inverse_k.ptr(),
                    as32(rows),
                    as32(geometry.length),
                    as32(geometry.length),
                    as32(geometry.stride),
                    as32(heads),
                    as32(heads_first),
                )?;
                // No prefix: of one group, no rows.
                self.kernels.attention.forward(
                    Grid::of([geometry.length.div_ceil(16), geometry.sequences, heads / 4], [32, 4, 1]),
                    visit.q.ptr(),
                    visit.k.ptr(),
                    visit.v.ptr(),
                    null(),
                    null(),
                    self.parameter(self.layout.gain[block]),
                    visit.attended.ptr(),
                    visit.lse.ptr(),
                    as32(geometry.length),
                    as32(geometry.stride),
                    as32(heads_first),
                    0,
                    0,
                    0,
                    1,
                    0,
                    0,
                    as32(width),
                )?;
            }
            self.product(
                Form::RowsRows,
                visit.attended.ptr(),
                width,
                self.weight(block, 1),
                width,
                Output::Halves(visit.output.ptr()),
                width,
                [padded, width, width],
                true,
            )?;
            // SAFETY: as above.
            unsafe {
                self.kernels.rows.residual(
                    Self::warps(rows),
                    visit.output.ptr(),
                    stack.stream.ptr(),
                    visit.middle.ptr(),
                    visit.output_inverse.ptr(),
                    gamma,
                    as32(rows),
                    as32(width),
                )?;
            }
            self.product(
                Form::RowsRows,
                visit.middle.ptr(),
                width,
                self.weight(block, 2),
                inner,
                Output::Activate(visit.up.ptr(), visit.activated.ptr()),
                inner,
                [padded, inner, width],
                true,
            )?;
            self.product(
                Form::RowsRows,
                visit.activated.ptr(),
                inner,
                self.weight(block, 3),
                width,
                Output::Halves(visit.down.ptr()),
                width,
                [padded, width, inner],
                true,
            )?;
            // SAFETY: as above.
            unsafe {
                self.kernels.rows.residual(
                    Self::warps(rows),
                    visit.down.ptr(),
                    stack.stream.ptr(),
                    next,
                    visit.down_inverse.ptr(),
                    gamma,
                    as32(rows),
                    as32(width),
                )?;
            }
        }
        Ok(())
    }

    /// The logits `X_E Êᵀ` of the stack's rows, f32, in `scratch.logits`.
    fn logits(&self, geometry: &Geometry) -> Result<(), Error> {
        let width = self.config.width;
        self.product(
            Form::RowsColumns,
            self.stack.last.ptr(),
            width,
            self.table_halves.ptr(),
            width,
            Output::Store(self.scratch.logits.ptr()),
            COLUMNS,
            [geometry.padded, COLUMNS, width],
            false,
        )
    }

    /// The cross-entropy of the logits against `scratch.targets`, its sums of the digit and of the rest added to
    /// `sums`, and the logits' gradient times `scale`.
    fn cross_entropy(&self, geometry: &Geometry, sums: Ptr<f64>, scale: f32) -> Result<(), Error> {
        // SAFETY: the logits and their gradient hold `padded` rows of COLUMNS.
        unsafe {
            self.kernels.rows.cross_entropy(
                Self::warps(geometry.padded),
                self.scratch.logits.ptr(),
                self.scratch.targets.ptr(),
                self.scratch.logit_gradient.ptr(),
                sums,
                as32(geometry.rows),
                as32(geometry.padded),
                as32(VOCABULARY),
                as32(COLUMNS),
                scale,
            )
        }
    }

    /// From the logits' gradient, Ê's, and the stream's, ∂L/∂X_E, in `scratch.gradient`.
    fn logits_back(&self, geometry: &Geometry) -> Result<(), Error> {
        let width = self.config.width;
        let scratch = &self.scratch;
        self.product(
            Form::ColumnsRows,
            scratch.logit_gradient.ptr(),
            COLUMNS,
            self.stack.last.ptr(),
            width,
            Output::Add(self.chunk_table_gradient.ptr()),
            width,
            [COLUMNS, width, geometry.padded],
            false,
        )?;
        self.product(
            Form::RowsRows,
            scratch.logit_gradient.ptr(),
            COLUMNS,
            self.table_halves.ptr(),
            width,
            Output::Store(scratch.gradient.ptr()),
            width,
            [geometry.padded, width, COLUMNS],
            false,
        )
    }

    /// The backward pass of every visit from ∂L/∂X_E in `scratch.gradient`, which it leaves ∂L/∂X_0.
    fn backward(&self, geometry: &Geometry) -> Result<(), Error> {
        let config = &self.config;
        let (width, inner, heads) = (config.width, config.inner, config.heads);
        let gamma = config.gamma() as f32;
        let (rows, padded) = (geometry.rows, geometry.padded);
        let heads_first = geometry.heads_first();
        let scratch = &self.scratch;
        let layout = &self.layout;
        let visits = config.visits();
        for (index, &block) in visits.iter().enumerate().rev() {
            let visit = &self.stack.visits[index];
            // X' = Y + γ rms(f(Y W_up) W_down)
            // SAFETY: as in `forward`.
            unsafe {
                self.kernels.rows.residual_back(
                    Self::warps(padded),
                    visit.down.ptr(),
                    visit.down_inverse.ptr(),
                    scratch.gradient.ptr(),
                    scratch.branch_gradient.ptr(),
                    gamma,
                    as32(rows),
                    as32(padded),
                    as32(width),
                )?;
            }
            self.product(
                Form::ColumnsRows,
                visit.activated.ptr(),
                inner,
                scratch.branch_gradient.ptr(),
                width,
                Output::Add(self.gradient_at(layout.down[block])),
                width,
                [inner, width, padded],
                true,
            )?;
            self.product(
                Form::RowsColumns,
                scratch.branch_gradient.ptr(),
                width,
                self.weight(block, 3),
                width,
                Output::Back(scratch.up_gradient.ptr(), visit.up.ptr()),
                inner,
                [padded, inner, width],
                true,
            )?;
            self.product(
                Form::ColumnsRows,
                visit.middle.ptr(),
                width,
                scratch.up_gradient.ptr(),
                inner,
                Output::Add(self.gradient_at(layout.up[block])),
                inner,
                [width, inner, padded],
                true,
            )?;
            self.product(
                Form::RowsColumns,
                scratch.up_gradient.ptr(),
                inner,
                self.weight(block, 2),
                inner,
                Output::Add(scratch.gradient.ptr()),
                width,
                [padded, width, inner],
                true,
            )?;
            // Y = X + γ rms(att W_O)
            // SAFETY: as above.
            unsafe {
                self.kernels.rows.residual_back(
                    Self::warps(padded),
                    visit.output.ptr(),
                    visit.output_inverse.ptr(),
                    scratch.gradient.ptr(),
                    scratch.branch_gradient.ptr(),
                    gamma,
                    as32(rows),
                    as32(padded),
                    as32(width),
                )?;
            }
            self.product(
                Form::ColumnsRows,
                visit.attended.ptr(),
                width,
                scratch.branch_gradient.ptr(),
                width,
                Output::Add(self.gradient_at(layout.output[block])),
                width,
                [width, width, padded],
                true,
            )?;
            self.product(
                Form::RowsColumns,
                scratch.branch_gradient.ptr(),
                width,
                self.weight(block, 1),
                width,
                Output::Halves(scratch.attended_gradient.ptr()),
                width,
                [padded, width, width],
                true,
            )?;
            // att = attention(q, k, v)
            let grid = Grid::of([geometry.length.div_ceil(16), geometry.sequences, heads / 4], [32, 4, 1]);
            let gain = self.parameter(layout.gain[block]);
            // SAFETY: as above; no prefix, of one group.
            unsafe {
                self.kernels.attention.queries_backward(
                    grid,
                    visit.q.ptr(),
                    visit.k.ptr(),
                    visit.v.ptr(),
                    null(),
                    null(),
                    gain,
                    visit.attended.ptr(),
                    scratch.attended_gradient.ptr(),
                    visit.lse.ptr(),
                    scratch.query_gradient.ptr(),
                    scratch.diagonal.ptr(),
                    self.gradient_at(layout.gain[block]),
                    as32(geometry.length),
                    as32(geometry.stride),
                    as32(heads_first),
                    0,
                    0,
                    0,
                    1,
                    0,
                    0,
                    as32(width),
                )?;
                self.kernels.attention.keys_backward::<0>(
                    grid,
                    visit.q.ptr(),
                    visit.k.ptr(),
                    visit.v.ptr(),
                    gain,
                    scratch.attended_gradient.ptr(),
                    visit.lse.ptr(),
                    scratch.diagonal.ptr(),
                    null(),
                    null(),
                    scratch.key_gradient.ptr(),
                    scratch.value_gradient.ptr(),
                    as32(geometry.length),
                    as32(geometry.stride),
                    as32(heads_first),
                    0,
                    1,
                    0,
                    0,
                    as32(width),
                )?;
                // q, k, v = rotate(rms(X W_qkv), θ)
                self.kernels.rows.project_back(
                    Self::threads(round_up(padded, 8) * heads),
                    scratch.query_gradient.ptr(),
                    scratch.key_gradient.ptr(),
                    scratch.value_gradient.ptr(),
                    visit.q.ptr(),
                    visit.k.ptr(),
                    visit.inverse_q.ptr(),
                    visit.inverse_k.ptr(),
                    geometry.positions,
                    self.parameter(layout.delta),
                    scratch.projected_gradient.ptr(),
                    self.gradient_at(layout.delta),
                    as32(rows),
                    as32(padded),
                    as32(geometry.length),
                    as32(geometry.length),
                    as32(geometry.stride),
                    as32(heads),
                    as32(heads_first),
                )?;
            }
            self.product(
                Form::ColumnsRows,
                visit.input.ptr(),
                width,
                scratch.projected_gradient.ptr(),
                3 * width,
                Output::Add(self.gradient_at(layout.query_key_value[block])),
                3 * width,
                [width, 3 * width, padded],
                true,
            )?;
            self.product(
                Form::RowsColumns,
                scratch.projected_gradient.ptr(),
                3 * width,
                self.weight(block, 0),
                3 * width,
                Output::Add(scratch.gradient.ptr()),
                width,
                [padded, width, 3 * width],
                true,
            )?;
        }
        Ok(())
    }

    /// Adds ∂L/∂X_0 of `rows` rows to Ê's gradient, at the tokens in `scratch.sources`.
    fn scatter(&self, rows: usize) -> Result<(), Error> {
        let width = self.config.width;
        let grid = Grid::of(
            [width.div_ceil(rows::kernels::THREADS), rows.div_ceil(rows::kernels::RUN), 1],
            [rows::kernels::THREADS, 1, 1],
        );
        // SAFETY: every source is a row of Ê.
        unsafe {
            self.kernels.rows.scatter(
                grid,
                self.scratch.sources.ptr(),
                self.scratch.gradient.ptr(),
                self.chunk_table_gradient.ptr(),
                null(),
                as32(rows),
                as32(width),
            )
        }
    }

    /// Counts the values of a chunk's gradient that are not finite into its `flag`, and if there are none, adds that
    /// gradient divided by `scale` to the batch's. Leaves the chunk's gradients zero.
    fn settle(&self, flag: usize, scale: f32) -> Result<(), Error> {
        let total = self.layout.total;
        let table = COLUMNS * self.config.width;
        let flag = shifted(self.flags.ptr(), flag);
        let strided = Grid::new(1024, as32(rows::kernels::THREADS));
        let kernels = &self.kernels.rows;
        // SAFETY: every buffer holds the count it is given.
        unsafe {
            kernels.check(strided, self.chunk_gradient.ptr(), as32(total), flag)?;
            kernels.check(strided, self.chunk_table_gradient.ptr(), as32(table), flag)?;
            kernels.combine(
                Self::threads(total.div_ceil(rows::kernels::SPREAD)),
                self.chunk_gradient.ptr(),
                self.gradient.ptr(),
                as32(total),
                flag,
                1.0 / scale,
            )?;
            kernels.combine(
                Self::threads(table.div_ceil(rows::kernels::SPREAD)),
                self.chunk_table_gradient.ptr(),
                self.table_gradient.ptr(),
                as32(table),
                flag,
                1.0 / scale,
            )?;
        }
        Ok(())
    }

    /// Runs `work` on every one of `count` chunks at the loss scale, then again at a 16th of its last scale on each
    /// whose flag says its gradient was not finite, until none does; the count of reruns.
    fn retrying(
        &mut self,
        count: usize,
        mut work: impl FnMut(&mut Self, usize, f32) -> Result<(), Error>,
    ) -> Result<usize, Error> {
        let mut scales = vec![self.loss_scale; count];
        let mut pending: Vec<usize> = (0..count).collect();
        let mut retries = 0;
        while !pending.is_empty() {
            for &chunk in &pending {
                work(self, chunk, scales[chunk])?;
            }
            let flags = self.flags.part(0..count)?.read()?;
            pending.retain(|&chunk| flags[chunk] != 0);
            for &chunk in &pending {
                scales[chunk] /= 16.0;
                if scales[chunk] < LOWEST_SCALE {
                    panic!("chunk {chunk} of {count} overflows FP16 at every loss scale down to {LOWEST_SCALE}");
                }
                self.flags.part_mut(chunk..chunk + 1)?.write(&[0])?;
            }
            retries += pending.len();
        }
        Ok(retries)
    }

    /// The examples of a batch as chunks of one order each: the even examples recognize, the odd ones draw.
    fn chunks(batch: usize) -> Vec<(usize, Vec<usize>)> {
        let mut chunks = Vec::new();
        for order in 0..2 {
            let examples: Vec<usize> = (order..batch).step_by(2).collect();
            chunks.extend(examples.chunks(CHUNK).map(|part| (order, part.to_vec())));
        }
        chunks
    }

    /// The tokens of the rows of `examples` in `order`, and their targets, one sequence after another.
    fn tokens(&self, order: usize, examples: &[usize], images: &[&[u8]], labels: &[u32]) -> (Vec<i32>, Vec<i32>) {
        let (mut sources, mut targets) = (Vec::new(), Vec::new());
        for &example in examples {
            let (row_sources, row_targets) = self.orders[order].tokens(labels[example], images[example]);
            sources.extend(row_sources);
            targets.extend(row_targets);
        }
        (sources, targets)
    }

    /// The stack of `count` sequences of `order` whose tokens and targets are written, forward; and with `scale`, back.
    fn pass(&self, order: usize, count: usize, sums: Ptr<f64>, scale: Option<f32>) -> Result<(), Error> {
        let geometry = Geometry::new(count, self.orders[order].rows(), self.positions[order].ptr());
        self.gather(&geometry)?;
        self.forward(&geometry)?;
        self.logits(&geometry)?;
        self.cross_entropy(&geometry, sums, scale.unwrap_or(1.0))?;
        if scale.is_some() {
            self.logits_back(&geometry)?;
            self.backward(&geometry)?;
            self.scatter(geometry.rows)?;
        }
        Ok(())
    }

    /// The gradient of `Σ CE` over a batch into the network's gradient; the losses' sums and the gradient's norm of
    /// the mean.
    pub fn gradient(&mut self, images: &[&[u8]], labels: &[u32]) -> Result<Update, Error> {
        let batch = images.len();
        let chunks = Self::chunks(batch);
        let tokens: Vec<(Vec<i32>, Vec<i32>)> =
            chunks.iter().map(|(order, examples)| self.tokens(*order, examples, images, labels)).collect();
        if self.flags.len() < chunks.len() || self.sums.len() < 2 * chunks.len() {
            self.flags = self.cuda.alloc(chunks.len().next_power_of_two())?;
            self.sums = self.cuda.alloc(2 * chunks.len().next_power_of_two())?;
        }
        self.prepare()?;
        self.gradient.zero()?;
        self.table_gradient.zero()?;
        self.sums.zero()?;
        self.flags.zero()?;
        let retries = self.retrying(chunks.len(), |network, chunk, scale| {
            let (order, examples) = &chunks[chunk];
            let (sources, targets) = &tokens[chunk];
            // A rerun chunk's losses are counted once.
            network.sums.part_mut(2 * chunk..2 * chunk + 2)?.write(&[0.0; 2])?;
            network.scratch.sources.part_mut(0..sources.len())?.write(sources)?;
            network.scratch.targets.part_mut(0..targets.len())?.write(targets)?;
            network.pass(*order, examples.len(), shifted(network.sums.ptr(), 2 * chunk), Some(scale))?;
            network.settle(chunk, scale)
        })?;
        // Ê = rms(Emb): Emb's gradient from Ê's.
        // SAFETY: the table and its gradient hold VOCABULARY rows.
        unsafe {
            self.kernels.rows.table_back(
                Self::warps(VOCABULARY),
                self.parameter(self.layout.embedding),
                self.table_inverse.ptr(),
                self.table_gradient.ptr(),
                shifted(self.gradient.ptr(), self.layout.embedding),
                as32(VOCABULARY),
                as32(self.config.width),
            )?;
        }
        let slots: Vec<f64> = self.sums.part(0..2 * chunks.len())?.read()?;
        let mut sums = [0.0; 4];
        for (chunk, (order, _)) in chunks.iter().enumerate() {
            sums[2 * order] += slots[2 * chunk];
            sums[2 * order + 1] += slots[2 * chunk + 1];
        }
        let (norm, finite) = self.norm(1.0 / batch as f32)?;
        if retries > 0 {
            self.loss_scale = (self.loss_scale / 2.0).max(LOWEST_SCALE);
            self.clean = 0;
        } else {
            self.clean += 1;
            if self.clean >= GROWTH && self.loss_scale < 1.0 {
                self.loss_scale *= 2.0;
                self.clean = 0;
            }
        }
        Ok(Update { sums, norm, finite, retries })
    }

    /// The sums of the cross-entropies of `images`, without a gradient: recognition L_text and L_img when every
    /// example recognizes, then drawing L_text and L_img when every one draws.
    pub fn losses(&mut self, images: &[&[u8]], labels: &[u32]) -> Result<[f64; 4], Error> {
        self.prepare()?;
        self.sums.zero()?;
        let all: Vec<usize> = (0..images.len()).collect();
        for order in 0..2 {
            for examples in all.chunks(CHUNK) {
                let (sources, targets) = self.tokens(order, examples, images, labels);
                self.scratch.sources.part_mut(0..sources.len())?.write(&sources)?;
                self.scratch.targets.part_mut(0..targets.len())?.write(&targets)?;
                self.pass(order, examples.len(), shifted(self.sums.ptr(), 2 * order), None)?;
            }
        }
        let sums = self.sums.part(0..4)?.read()?;
        Ok([sums[0], sums[1], sums[2], sums[3]])
    }

    /// The norm of the gradient times `scale`, and whether every entry is finite.
    fn norm(&mut self, scale: f32) -> Result<(f64, bool), Error> {
        self.norms.zero()?;
        // SAFETY: the gradient holds `total` entries.
        unsafe {
            self.kernels.rows.squares(
                Grid::new(1024, as32(rows::kernels::THREADS)),
                self.gradient.ptr(),
                self.norms.ptr(),
                as32(self.layout.total),
                scale,
            )?;
        }
        let norms = self.norms.read()?;
        Ok((norms[0].sqrt(), norms[1] == 0.0))
    }

    /// AdamW at `rate` on the gradient of the mean over `batch` examples, the decayed weights multiplied by
    /// `1 − weight_decay rate` first.
    pub fn adamw(&mut self, rate: f64, batch: usize, weight_decay: f64) -> Result<(), Error> {
        self.steps += 1;
        let steps = self.steps as f64;
        let bias1 = (1.0 - 0.9f64.powf(steps)) as f32;
        let bias2 = (1.0 - 0.98f64.powf(steps)).sqrt() as f32;
        let total = self.layout.total;
        // SAFETY: the parameters, the gradient and the moments hold `total` entries.
        unsafe {
            self.kernels.rows.adamw(
                Self::threads(total),
                self.parameters.ptr(),
                self.gradient.ptr(),
                self.first.ptr(),
                self.second.ptr(),
                self.decays.ptr(),
                as32(total),
                rate as f32,
                bias1,
                bias2,
                1.0 / batch as f32,
                weight_decay as f32,
            )
        }
    }

    /// The forward pass and the logits of `sequences` of the first `length` rows of `order`, whose tokens are written.
    fn run(&self, order: usize, sequences: usize, length: usize) -> Result<(), Error> {
        let geometry = Geometry::new(sequences, length, self.positions[order].ptr());
        self.gather(&geometry)?;
        self.forward(&geometry)?;
        self.logits(&geometry)
    }

    /// The log-probabilities of the ten digits at the TEXT row of recognition, of each image: the softmax over the
    /// whole vocabulary. The rows after TEXT do not reach it and are not run.
    pub fn recognize(&mut self, images: &[&[u8]]) -> Result<Vec<[f64; 10]>, Error> {
        let order = &self.orders[0];
        let length = order.text_row + 1;
        self.prepare()?;
        let mut out = Vec::with_capacity(images.len());
        for chunk in images.chunks(CHUNK) {
            let mut sources = Vec::with_capacity(chunk.len() * length);
            for image in chunk {
                sources.extend_from_slice(&order.tokens(0, image).0[..length]);
            }
            self.scratch.sources.part_mut(0..sources.len())?.write(&sources)?;
            self.run(0, chunk.len(), length)?;
            for slot in 0..chunk.len() {
                let at = (slot * length + length - 1) * COLUMNS;
                let row = self.scratch.logits.part(at..at + VOCABULARY)?.read()?;
                let most = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let total: f64 = row.iter().map(|&z| f64::from(z - most).exp()).sum();
                let lse = f64::from(most) + total.ln();
                let mut digits = [0.0; 10];
                for (digit, value) in digits.iter_mut().enumerate() {
                    *value = f64::from(row[digit_token(digit as u32) as usize]) - lse;
                }
                out.push(digits);
            }
        }
        Ok(out)
    }

    /// The log-odds of WHITE against BLACK at the last of `length` rows of each of `sequences`, after `run`.
    fn white_odds(&self, sequences: usize, length: usize) -> Result<Vec<f64>, Error> {
        (0..sequences)
            .map(|slot| {
                let at = (slot * length + length - 1) * COLUMNS + BLACK as usize;
                let pair = self.scratch.logits.part(at..at + 2)?.read()?;
                Ok(f64::from(pair[1] - pair[0]))
            })
            .collect()
    }

    /// Draws a digit of each of `digits` in the drawing order: each pixel in the snake's order, sampled by
    /// `generator` as `sampling` says from the logits of BLACK and WHITE at the row before it. The images, 0 or 255 a
    /// pixel, and the log-probability of each under the model after its digit, whatever the sampling.
    pub fn draw(
        &mut self,
        digits: &[u32],
        generator: &mut MersenneTwister,
        sampling: Sampling,
    ) -> Result<Vec<(Vec<u8>, f64)>, Error> {
        // The row of each order's first pixel: the recognition order's, whose image comes first, and the drawing
        // order's, after the digit.
        let first_pixels = [self.orders[0].image_row + 1, self.orders[1].image_row + 1];
        // The orders run: the recognition order only for guidance.
        let orders = if sampling.guidance == 1.0 { 1..2 } else { 0..2 };
        self.prepare()?;
        let blank = vec![0u8; PIXELS];
        let mut out = Vec::with_capacity(digits.len());
        for chunk in digits.chunks(CHUNK) {
            let mut rows: [Vec<Vec<i32>>; 2] =
                [0, 1].map(|order| chunk.iter().map(|&digit| self.orders[order].tokens(digit, &blank).0).collect());
            let mut log_probability = vec![0.0f64; chunk.len()];
            for step in 0..PIXELS {
                // Each order's log-odds of WHITE at the row before the pixel, which predicts it.
                let mut odds = [vec![0.0; chunk.len()], vec![0.0; chunk.len()]];
                for order in orders.clone() {
                    let length = first_pixels[order] + step;
                    let sources: Vec<i32> = rows[order].iter().flat_map(|row| row[..length].iter().copied()).collect();
                    self.scratch.sources.part_mut(0..sources.len())?.write(&sources)?;
                    self.run(order, chunk.len(), length)?;
                    odds[order] = self.white_odds(chunk.len(), length)?;
                }
                for slot in 0..chunk.len() {
                    let (alone, given) = (odds[0][slot], odds[1][slot]);
                    let steered =
                        if sampling.guidance == 1.0 { given } else { alone + sampling.guidance * (given - alone) };
                    let white = 1.0 / (1.0 + (-steered / sampling.temperature).exp());
                    let token = if f64::from(generator.canonical()) < white { WHITE } else { BLACK };
                    // ln σ(±given), as −softplus(∓given), without overflow.
                    let against = if token == WHITE { -given } else { given };
                    log_probability[slot] -= against.max(0.0) + (-against.abs()).exp().ln_1p();
                    for order in 0..2 {
                        rows[order][slot][first_pixels[order] + step] = token as i32;
                    }
                }
            }
            for (row, probability) in rows[1].iter().zip(log_probability) {
                let mut image = vec![0u8; PIXELS];
                for step in 0..PIXELS {
                    let (y, x) = snake(step);
                    image[y * SIDE + x] = token_byte(row[first_pixels[1] + step] as u32);
                }
                out.push((image, probability));
            }
        }
        Ok(out)
    }
}

/// How `Network::draw` samples each pixel from the log-odds of WHITE: `given` after the digit, in the drawing order,
/// and `alone` after the image's pixels only, in the recognition order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    /// The log-odds are divided by it before the sigmoid: below 1, a pixel goes the likelier way more often.
    pub temperature: f64,
    /// Classifier-free guidance: the log-odds `alone + guidance (given − alone)`. Above 1 they move past `given`, away
    /// from `alone`: further toward what sets the digit asked apart. At 1 they are `given`, and `alone` is not worked
    /// out; at 0 they are `alone`, and the digit asked plays no part.
    pub guidance: f64,
}

impl Sampling {
    /// The model's own distribution after the digit.
    pub const MODEL: Sampling = Sampling { temperature: 1.0, guidance: 1.0 };
}

#[cfg(test)]
mod tests {
    use super::*;
    use capri_centi_v5::reference::{Matrix, Model, Sequence};

    /// Images with a third of their pixels drawn at random over all bytes and the rest black, and their labels.
    fn images(count: usize, seed: u32) -> (Vec<Vec<u8>>, Vec<u32>) {
        let mut generator = MersenneTwister::new(seed);
        let images = (0..count)
            .map(|_| {
                (0..PIXELS)
                    .map(|_| {
                        let draw = generator.next();
                        if draw % 3 == 0 { (draw >> 8) as u8 } else { 0 }
                    })
                    .collect()
            })
            .collect();
        let labels = (0..count).map(|_| generator.next() % 10).collect();
        (images, labels)
    }

    fn small() -> Config {
        Config { width: 128, heads: 8, depth: 2, inner: 256, image_height: 28, image_width: 28, vocabulary: VOCABULARY }
    }

    /// The f64 reference's sums and gradient of `Σ CE` over the examples, the even ones recognizing.
    fn reference_gradient(
        config: &Config,
        parameters: &[f64],
        images: &[Vec<u8>],
        labels: &[u32],
    ) -> ([f64; 4], Vec<f64>) {
        let model = Model::new(*config, parameters);
        let orders = [Order::new(false), Order::new(true)];
        let width = config.width;
        let mut gradient = vec![0.0; model.layout.total];
        let mut table_gradient = Matrix::zeros(VOCABULARY, width);
        let mut sums = [0.0; 4];
        for (example, image) in images.iter().enumerate() {
            let index = example % 2;
            let order = &orders[index];
            let (sources, targets) = order.tokens(labels[example], image);
            let causal: Vec<u32> = (0..order.rows() as u32).collect();
            let sequence = Sequence { positions: &order.position, causal: &causal };
            let mut input = Matrix::zeros(order.rows(), width);
            for (row, &token) in sources.iter().enumerate() {
                input.row_mut(row).copy_from_slice(model.table.row(token as usize));
            }
            let (visits, output) = model.stack_forward(input, &sequence, None);
            let targets: Vec<u32> = targets.iter().map(|&target| target as u32).collect();
            let mut part = [0.0; 2];
            let output_gradient = model.cross_entropy(&output, &targets, 1.0, &mut part, &mut table_gradient);
            let back = model.stack_backward(&visits, output_gradient, &sequence, None, None, &mut gradient);
            for (row, &token) in sources.iter().enumerate() {
                for (sum, value) in table_gradient.row_mut(token as usize).iter_mut().zip(back.input.row(row)) {
                    *sum += value;
                }
            }
            sums[2 * index] += part[0];
            sums[2 * index + 1] += part[1];
        }
        model.embedding_gradient(&table_gradient, &mut gradient);
        (sums, gradient)
    }

    fn relative(got: &[f64], want: &[f64]) -> f64 {
        let error: f64 = got.iter().zip(want).map(|(a, b)| (a - b).powi(2)).sum::<f64>().sqrt();
        let norm: f64 = want.iter().map(|b| b * b).sum::<f64>().sqrt();
        error / norm.max(1e-30)
    }

    /// The batch gradient on the GPU against the f64 reference of the same parameters and images; the retries.
    fn check(count: usize, loss_scale: f32) -> Result<usize, Error> {
        let config = small();
        let mut network = Network::new(Cuda::new()?, config, 17)?;
        network.loss_scale = loss_scale;
        let parameters = network.parameters()?;
        let (images, labels) = images(count, 5);
        let views: Vec<&[u8]> = images.iter().map(Vec::as_slice).collect();
        let update = network.gradient(&views, &labels)?;
        let got: Vec<f64> = network.gradient_values()?.into_iter().map(f64::from).collect();
        let wide: Vec<f64> = parameters.iter().map(|&value| f64::from(value)).collect();
        let (sums, want) = reference_gradient(&config, &wide, &images, &labels);
        println!("sums {:?} against {sums:?}", update.sums);
        for (ours, theirs) in update.sums.iter().zip(&sums) {
            assert!((ours - theirs).abs() < 2e-3 * theirs.abs().max(1.0), "sums {ours} against {theirs}");
        }
        let mut offset = 0;
        let mut worst: f64 = 0.0;
        for (name, size) in config.layout().sizes(&config) {
            let error = relative(&got[offset..offset + size], &want[offset..offset + size]);
            println!("  {name}: relative error {error:.2e}");
            worst = worst.max(error);
            offset += size;
        }
        assert!(worst < 3e-2, "the gradient's worst relative error {worst}");
        // Without a gradient, the same sums when the examples keep their orders.
        let even: Vec<&[u8]> = views.iter().step_by(2).copied().collect();
        let even_labels: Vec<u32> = labels.iter().step_by(2).copied().collect();
        let losses = network.losses(&even, &even_labels)?;
        assert!((losses[0] - sums[0]).abs() < 2e-3 * sums[0].max(1.0), "{losses:?} against {sums:?}");
        assert!((losses[1] - sums[1]).abs() < 2e-3 * sums[1].max(1.0), "{losses:?} against {sums:?}");
        Ok(update.retries)
    }

    #[test]
    fn gradient_matches_reference() -> Result<(), Error> {
        assert_eq!(check(4, 1.0)?, 0);
        Ok(())
    }

    /// At a loss scale of 2^20 the logits' gradient overflows FP16 in every chunk: each is worked out again at
    /// smaller scales, and the gradient is the same.
    #[test]
    fn overflowing_chunks_are_redone() -> Result<(), Error> {
        let retries = check(4, (1u32 << 20) as f32)?;
        assert!(retries >= 2, "{retries} retries");
        Ok(())
    }

    /// Recognition reads the digit at the TEXT row as the batch's cross-entropy does, and a drawing is black and
    /// white, its log-probability finite.
    #[test]
    fn recognition_and_drawing() -> Result<(), Error> {
        let mut network = Network::new(Cuda::new()?, small(), 17)?;
        let (images, labels) = images(3, 9);
        let views: Vec<&[u8]> = images.iter().map(Vec::as_slice).collect();
        let digits = network.recognize(&views)?;
        let losses = network.losses(&views, &labels)?;
        let cross_entropy: f64 = digits.iter().zip(&labels).map(|(row, &label)| -row[label as usize]).sum();
        assert!((cross_entropy - losses[0]).abs() < 1e-3 * losses[0], "{cross_entropy} against {losses:?}");
        let drawings = network.draw(&[3, 8], &mut MersenneTwister::new(1), Sampling::MODEL)?;
        for (image, log_probability) in &drawings {
            assert!(image.iter().all(|&byte| byte == 0 || byte == 255));
            assert!(log_probability.is_finite() && *log_probability < 0.0);
        }
        // Near temperature 0 each pixel goes the likelier way, whatever the generator; at guidance 0 the digit asked
        // plays no part.
        let likeliest = Sampling { temperature: 1e-9, guidance: 0.0 };
        let first = network.draw(&[3, 8], &mut MersenneTwister::new(1), likeliest)?;
        let second = network.draw(&[3, 8], &mut MersenneTwister::new(2), likeliest)?;
        assert_eq!(first, second);
        assert_eq!(first[0].0, first[1].0);
        let guided = Sampling { temperature: 0.5, guidance: 3.0 };
        let drawings = network.draw(&[3, 8], &mut MersenneTwister::new(1), guided)?;
        assert!(drawings.iter().all(|(image, log_probability)| image.len() == PIXELS && log_probability.is_finite()));
        Ok(())
    }
}
