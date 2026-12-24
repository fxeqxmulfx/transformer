//! Capri-Centi v5 on the GPU: one update's gradient as `centi-v5` takes it, pass 1 over the distinct tiles of the
//! batch, pass 2 an example at a time (the main stream forward, its 289 forks forward and back, the main stream back),
//! pass 1 again from the tile rows' gradients, and AdamW.
//!
//! The products are FP16 on tensor cores with FP16 sums that go to f32 every 128 products, but for the logits, whose
//! products and sums are f32. Activations are kept FP16, the residual stream and every gradient that a kernel sums are
//! f32. The gradient is that of `Σ CE`; AdamW scales it by `1 / B`.

use super::gemm::{self, Layout as Form, Output, Product};
use super::{attention, rows};
use crate::layout::{Canvas, Order, PIXELS, Slot, VOCABULARY, digit_token, pixel_token};
use crate::model::{Config, Layout, Rows, initial_parameters};
use kernite_cuda::{Buffer, Cuda, Error, Grid, Ptr, f16};
use std::collections::HashMap;

/// The vocabulary padded to the products' multiple of 128: the logits' columns and Ê's FP16 rows.
pub const COLUMNS: usize = 384;
/// Rows a stack holds at most: the forks of one image, a chunk of pass 1, or the main streams of `EVALUATED` images.
const TILE_STRIDE: usize = 96;
/// The main streams a recognition runs at once.
pub const EVALUATED: usize = 64;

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

/// What a stack's rows read first: the keys and values of the main stream of one example.
#[derive(Clone, Copy)]
struct Prefix {
    /// Forks of the example, the first one's tile, and the order's size row.
    group: usize,
    first: usize,
    size_row: usize,
    /// The main stream's rows per head heads first, and per example.
    rows: usize,
    stride: usize,
}

/// The rows of one pass through a stack.
#[derive(Clone, Copy)]
struct Geometry {
    rows: usize,
    padded: usize,
    sequences: usize,
    length: usize,
    stride: usize,
    /// Row `r` sits at `positions[r mod period]`.
    period: usize,
    positions: Ptr<u32>,
    prefix: Option<Prefix>,
}

impl Geometry {
    fn new(sequences: usize, length: usize, positions: Ptr<u32>, period: usize, prefix: Option<Prefix>) -> Self {
        let rows = sequences * length;
        Self {
            rows,
            padded: round_up(rows, 128),
            sequences,
            length,
            stride: round_up(length, 16),
            period,
            positions,
            prefix,
        }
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

/// The activations of one kind of rows through every visit, and their residual stream.
struct Stack {
    visits: Vec<Visit>,
    /// X_E in FP16, which the logits read.
    last: Buffer<f16>,
    stream: Buffer<f32>,
    padded: usize,
    heads_first: usize,
}

impl Stack {
    fn new(cuda: &Cuda, config: &Config, padded: usize, heads_first: usize) -> Result<Self, Error> {
        let visits: Result<Vec<Visit>, Error> =
            config.visits().iter().map(|_| Visit::new(cuda, config, padded, heads_first)).collect();
        Ok(Self {
            visits: visits?,
            last: cuda.alloc(padded * config.width)?,
            stream: cuda.alloc(padded * config.width)?,
            padded,
            heads_first,
        })
    }
}

/// What every stack shares in turn: the products' outputs that no backward pass reads, and the gradients.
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

/// The distinct tiles of a batch: their bytes, walk by walk, walk `w` from `starts[w]` to `starts[w + 1]`, and the
/// distinct tile of each tile of each example.
pub struct Distinct {
    pub bytes: Vec<u8>,
    pub starts: [usize; 5],
    pub inverse: Vec<u32>,
}

impl Distinct {
    /// Of the tiles `[examples][tiles][PIXELS]` of a batch: a tile's row depends only on its bytes and its walk.
    pub fn new(canvas: &Canvas, tiles: &[u8], examples: usize) -> Self {
        let count = canvas.tiles;
        let mut bytes = Vec::new();
        let mut starts = [0; 5];
        let mut inverse = vec![0u32; examples * count];
        for walk in 0..4 {
            starts[walk] = bytes.len() / PIXELS;
            let mut seen: HashMap<&[u8], u32> = HashMap::new();
            for example in 0..examples {
                for tile in (0..count).filter(|&tile| canvas.walk[tile] == walk) {
                    let at = (example * count + tile) * PIXELS;
                    let key = &tiles[at..at + PIXELS];
                    let index = *seen.entry(key).or_insert_with(|| {
                        bytes.extend_from_slice(key);
                        as32(bytes.len() / PIXELS - 1)
                    });
                    inverse[example * count + tile] = index;
                }
            }
        }
        starts[4] = bytes.len() / PIXELS;
        Self { bytes, starts, inverse }
    }

    pub fn count(&self) -> usize {
        self.starts[4]
    }
}

/// What one batch gave: the sums of the cross-entropies (recognition L_text and L_img, drawing L_text and L_img), the
/// distinct tiles, the norm of the gradient of the mean, whether every entry of the gradient is finite, and the retries.
pub struct Update {
    pub sums: [f64; 4],
    pub distinct: usize,
    pub norm: f64,
    pub finite: bool,
    /// Examples of pass 2 and chunks of pass 1 worked out again at a smaller loss scale.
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
    pub canvas: Canvas,
    pub orders: [Order; 2],
    parameters: Buffer<f32>,
    gradient: Buffer<f32>,
    first: Buffer<f32>,
    second: Buffer<f32>,
    decays: Buffer<u8>,
    halves: Halves,
    table: Buffer<f32>,
    table_halves: Buffer<f16>,
    table_inverse: Buffer<f32>,
    table_gradient: Buffer<f32>,
    tile_rows: Buffer<f32>,
    tile_inverse: Buffer<f32>,
    tile_gradient: Buffer<f32>,
    /// What one example of pass 2 or one chunk of pass 1 adds, times its loss scale, before it is found finite: the
    /// weights', Ê's, and those of the tile rows of one example by their place.
    example_gradient: Buffer<f32>,
    example_table_gradient: Buffer<f32>,
    example_tile_gradient: Buffer<f32>,
    /// Of each example and chunk, the count of the values its gradient took that are not finite.
    flags: Buffer<u32>,
    /// The distinct tile of each tile of each example of the batch.
    inverse: Buffer<u32>,
    rows_stack: Stack,
    main: Stack,
    scratch: Scratch,
    main_sources: Buffer<i32>,
    /// As `main_sources`, but a tile by its place in the example.
    main_places: Buffer<i32>,
    main_targets: Buffer<i32>,
    extra_keys: Buffer<f32>,
    extra_values: Buffer<f32>,
    sums: Buffer<f64>,
    norms: Buffer<f64>,
    main_positions: [Buffer<u32>; 2],
    fork_positions: [Buffer<u32>; 2],
    tile_positions: [Buffer<u32>; 4],
    /// AdamW's updates so far.
    pub steps: u64,
    /// The power of two that the logits' gradient is multiplied by, so that every gradient stays inside FP16's range.
    /// An example or a chunk whose gradient is not finite is worked out again at a 16th of its scale; the scale halves
    /// after an update that needed it, and doubles, up to 1, after `GROWTH` that did not.
    pub loss_scale: f32,
    /// Updates without a retry since the loss scale last changed.
    pub clean: u64,
}

/// Updates without a retry after which the loss scale doubles.
const GROWTH: u64 = 20;
/// AdamW's decoupled weight decay, as `centi-v5` has it.
const WEIGHT_DECAY: f32 = 0.1;
/// The smallest loss scale tried.
const LOWEST_SCALE: f32 = 1.0 / (1u32 << 24) as f32;

fn positions_of(cuda: &Cuda, positions: &[(u32, u32)]) -> Result<Buffer<u32>, Error> {
    let flat: Vec<u32> = positions.iter().flat_map(|&(y, x)| [y, x]).collect();
    cuda.upload(&flat)
}

impl Network {
    pub fn new(cuda: Cuda, config: Config, seed: u32) -> Result<Self, Error> {
        if let Err(message) = config.check() {
            panic!("{message}");
        }
        assert_eq!(config.vocabulary, VOCABULARY, "the tokens of SD19 digits");
        let layout = config.layout();
        let kernels = Kernels {
            gemm: gemm::kernels::Kernels::load(&cuda)?,
            attention: attention::kernels::Kernels::load(&cuda)?,
            rows: rows::kernels::Kernels::load(&cuda)?,
        };
        let canvas = Canvas::new(config.image_height, config.image_width);
        let orders = [Order::new(&canvas, false), Order::new(&canvas, true)];
        let rows_of = Rows::new(&canvas, &orders);
        let (width, inner, heads) = (config.width, config.inner, config.heads);
        let main_rows = orders[0].rows();
        let main_stride = round_up(main_rows, 16);
        // The forks of one image, a chunk of pass 1 as large, or `EVALUATED` main streams.
        let fork_rows = canvas.tiles * PIXELS;
        let padded = round_up(fork_rows.max(EVALUATED * main_rows), 128);
        let heads_first = (canvas.tiles * TILE_STRIDE).max(EVALUATED * main_stride);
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
        let parameters = initial_parameters(&config, seed);
        let visits = config.visits().len();
        Ok(Self {
            halves: Halves { values: cuda.alloc(at)?, at: half_at },
            parameters: cuda.upload(&parameters)?,
            gradient: cuda.alloc(layout.total)?,
            first: cuda.alloc(layout.total)?,
            second: cuda.alloc(layout.total)?,
            decays: cuda.upload(&decays)?,
            table: cuda.alloc(VOCABULARY * width)?,
            table_halves: cuda.alloc(COLUMNS * width)?,
            table_inverse: cuda.alloc(VOCABULARY)?,
            table_gradient: cuda.alloc(COLUMNS * width)?,
            tile_rows: cuda.alloc(width)?,
            tile_inverse: cuda.alloc(1)?,
            tile_gradient: cuda.alloc(width)?,
            example_gradient: cuda.alloc(layout.total)?,
            example_table_gradient: cuda.alloc(COLUMNS * width)?,
            example_tile_gradient: cuda.alloc(canvas.tiles * width)?,
            flags: cuda.alloc(1)?,
            inverse: cuda.alloc(1)?,
            rows_stack: Stack::new(&cuda, &config, padded, heads_first)?,
            main: Stack::new(&cuda, &config, round_up(main_rows, 128), main_stride)?,
            scratch: Scratch::new(&cuda, &config, padded, heads_first)?,
            main_sources: cuda.alloc(main_rows)?,
            main_places: cuda.alloc(main_rows)?,
            main_targets: cuda.alloc(main_rows)?,
            extra_keys: cuda.alloc(visits * heads * main_stride * 16)?,
            extra_values: cuda.alloc(visits * heads * main_stride * 16)?,
            sums: cuda.alloc(4)?,
            norms: cuda.alloc(2)?,
            main_positions: [
                positions_of(&cuda, &rows_of.main_positions[0])?,
                positions_of(&cuda, &rows_of.main_positions[1])?,
            ],
            fork_positions: [
                positions_of(&cuda, &rows_of.fork_positions[0])?,
                positions_of(&cuda, &rows_of.fork_positions[1])?,
            ],
            tile_positions: [
                positions_of(&cuda, &rows_of.tile_positions[0])?,
                positions_of(&cuda, &rows_of.tile_positions[1])?,
                positions_of(&cuda, &rows_of.tile_positions[2])?,
                positions_of(&cuda, &rows_of.tile_positions[3])?,
            ],
            config,
            layout,
            kernels,
            canvas,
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

    /// Where the gradient of the parameter at `at` is added, for one example or chunk.
    fn gradient_at(&self, at: usize) -> Ptr<f32> {
        shifted(self.example_gradient.ptr(), at)
    }

    fn warps(rows: usize) -> Grid {
        Grid::new(as32(rows.div_ceil(rows::kernels::ROWS)), as32(rows::kernels::THREADS))
    }

    fn threads(count: usize) -> Grid {
        Grid::new(as32(count.div_ceil(rows::kernels::THREADS)), as32(rows::kernels::THREADS))
    }

    /// Ê = rms(Emb) and the FP16 weights, from the parameters as they are.
    fn prepare(&self) -> Result<(), Error> {
        let width = self.config.width;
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
                let sizes = self.layout_sizes();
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

    fn layout_sizes(&self) -> [usize; 4] {
        let (width, inner) = (self.config.width, self.config.inner);
        [3 * width * width, width * width, width * inner, inner * width]
    }

    /// The first rows of a stack from `sources` of `geometry.rows` rows.
    fn gather(&self, stack: &Stack, geometry: &Geometry, sources: Ptr<i32>) -> Result<(), Error> {
        // SAFETY: the sources name rows of Ê or of the tile rows; the stack holds `padded` rows.
        unsafe {
            self.kernels.rows.gather(
                Self::warps(geometry.padded),
                sources,
                self.table.ptr(),
                self.tile_rows.ptr(),
                stack.stream.ptr(),
                stack.visits[0].input.ptr(),
                as32(geometry.rows),
                as32(geometry.padded),
                as32(self.config.width),
            )
        }
    }

    /// The forward pass of every visit over a stack's first rows, reading `prefix`'s keys and values first.
    fn forward(&self, stack: &Stack, geometry: &Geometry, prefix: Option<&Stack>) -> Result<(), Error> {
        let config = &self.config;
        let (width, inner, heads) = (config.width, config.inner, config.heads);
        let gamma = config.gamma() as f32;
        let (rows, padded) = (geometry.rows, geometry.padded);
        let heads_first = geometry.heads_first();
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
                    as32(geometry.period),
                    as32(geometry.length),
                    as32(geometry.stride),
                    as32(heads),
                    as32(heads_first),
                )?;
                let (prefix_keys, prefix_values) =
                    prefix.map_or((null(), null()), |main| (main.visits[index].k.ptr(), main.visits[index].v.ptr()));
                let shape = geometry.prefix.unwrap_or(Prefix { group: 1, first: 0, size_row: 0, rows: 0, stride: 0 });
                self.kernels.attention.forward(
                    Grid::of([geometry.length.div_ceil(16), geometry.sequences, heads / 4], [32, 4, 1]),
                    visit.q.ptr(),
                    visit.k.ptr(),
                    visit.v.ptr(),
                    prefix_keys,
                    prefix_values,
                    self.parameter(self.layout.gain[block]),
                    visit.attended.ptr(),
                    visit.lse.ptr(),
                    as32(geometry.length),
                    as32(geometry.stride),
                    as32(heads_first),
                    u32::from(geometry.prefix.is_some()),
                    as32(shape.rows),
                    as32(shape.stride),
                    as32(shape.group),
                    as32(shape.first),
                    as32(shape.size_row),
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

    /// The logits of a stack's last rows, their cross-entropy against `targets` into `sums`, and from them, times `scale`,
    /// Ê's gradient and the stream's, ∂L/∂X_E in `scratch.gradient`.
    fn logits(
        &self,
        stack: &Stack,
        geometry: &Geometry,
        targets: Ptr<i32>,
        sums: Ptr<f64>,
        scale: f32,
    ) -> Result<(), Error> {
        let width = self.config.width;
        let scratch = &self.scratch;
        let padded = geometry.padded;
        self.product(
            Form::RowsColumns,
            stack.last.ptr(),
            width,
            self.table_halves.ptr(),
            width,
            Output::Store(scratch.logits.ptr()),
            COLUMNS,
            [padded, COLUMNS, width],
            false,
        )?;
        // SAFETY: the logits and their gradient hold `padded` rows of COLUMNS.
        unsafe {
            self.kernels.rows.cross_entropy(
                Self::warps(padded),
                scratch.logits.ptr(),
                targets,
                scratch.logit_gradient.ptr(),
                sums,
                as32(geometry.rows),
                as32(padded),
                as32(VOCABULARY),
                as32(COLUMNS),
                scale,
            )?;
        }
        self.product(
            Form::ColumnsRows,
            scratch.logit_gradient.ptr(),
            COLUMNS,
            stack.last.ptr(),
            width,
            Output::Add(self.example_table_gradient.ptr()),
            width,
            [COLUMNS, width, padded],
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
            [padded, width, COLUMNS],
            false,
        )
    }

    /// The backward pass of every visit of a stack from ∂L/∂X_E in `scratch.gradient`, which it leaves ∂L/∂X_0. The
    /// forks add their prefix's gradients to the extra keys and values; the main stream reads them (`extra`).
    fn backward(&self, stack: &Stack, geometry: &Geometry, prefix: Option<&Stack>, extra: bool) -> Result<(), Error> {
        let config = &self.config;
        let (width, inner, heads) = (config.width, config.inner, config.heads);
        let gamma = config.gamma() as f32;
        let (rows, padded) = (geometry.rows, geometry.padded);
        let heads_first = geometry.heads_first();
        let scratch = &self.scratch;
        let layout = &self.layout;
        let visits = config.visits();
        let main_stride = self.main.heads_first;
        let extra_size = heads * main_stride * 16;
        for (index, &block) in visits.iter().enumerate().rev() {
            let visit = &stack.visits[index];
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
            // att = attention(q, k, v, prefix)
            let shape = geometry.prefix.unwrap_or(Prefix { group: 1, first: 0, size_row: 0, rows: 0, stride: 0 });
            let (prefix_keys, prefix_values) =
                prefix.map_or((null(), null()), |main| (main.visits[index].k.ptr(), main.visits[index].v.ptr()));
            let grid = Grid::of([geometry.length.div_ceil(16), geometry.sequences, heads / 4], [32, 4, 1]);
            let extra_keys = shifted(self.extra_keys.ptr(), index * extra_size);
            let extra_values = shifted(self.extra_values.ptr(), index * extra_size);
            let gain = self.parameter(layout.gain[block]);
            // SAFETY: as above; the extra keys and values are the main stream's, heads first.
            unsafe {
                self.kernels.attention.queries_backward(
                    grid,
                    visit.q.ptr(),
                    visit.k.ptr(),
                    visit.v.ptr(),
                    prefix_keys,
                    prefix_values,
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
                    u32::from(geometry.prefix.is_some()),
                    as32(shape.rows),
                    as32(shape.stride),
                    as32(shape.group),
                    as32(shape.first),
                    as32(shape.size_row),
                    as32(width),
                )?;
                let keys_arguments = (
                    visit.q.ptr(),
                    visit.k.ptr(),
                    visit.v.ptr(),
                    gain,
                    scratch.attended_gradient.ptr(),
                    visit.lse.ptr(),
                    scratch.diagonal.ptr(),
                );
                if extra {
                    self.kernels.attention.keys_backward::<1>(
                        grid,
                        keys_arguments.0,
                        keys_arguments.1,
                        keys_arguments.2,
                        keys_arguments.3,
                        keys_arguments.4,
                        keys_arguments.5,
                        keys_arguments.6,
                        extra_keys,
                        extra_values,
                        scratch.key_gradient.ptr(),
                        scratch.value_gradient.ptr(),
                        as32(geometry.length),
                        as32(geometry.stride),
                        as32(heads_first),
                        u32::from(geometry.prefix.is_some()),
                        as32(shape.group),
                        as32(shape.first),
                        as32(shape.size_row),
                        as32(width),
                    )?;
                } else {
                    self.kernels.attention.keys_backward::<0>(
                        grid,
                        keys_arguments.0,
                        keys_arguments.1,
                        keys_arguments.2,
                        keys_arguments.3,
                        keys_arguments.4,
                        keys_arguments.5,
                        keys_arguments.6,
                        null(),
                        null(),
                        scratch.key_gradient.ptr(),
                        scratch.value_gradient.ptr(),
                        as32(geometry.length),
                        as32(geometry.stride),
                        as32(heads_first),
                        u32::from(geometry.prefix.is_some()),
                        as32(shape.group),
                        as32(shape.first),
                        as32(shape.size_row),
                        as32(width),
                    )?;
                }
                if geometry.prefix.is_some() {
                    self.kernels.attention.prefix_backward(
                        Grid::of(
                            [
                                shape.stride.div_ceil(16 * attention::kernels::KEY_TILES),
                                geometry.sequences.div_ceil(attention::kernels::FORKS),
                                heads / 4,
                            ],
                            [32, 4, 1],
                        ),
                        visit.q.ptr(),
                        prefix_keys,
                        prefix_values,
                        gain,
                        scratch.attended_gradient.ptr(),
                        visit.lse.ptr(),
                        scratch.diagonal.ptr(),
                        extra_keys,
                        extra_values,
                        as32(geometry.sequences),
                        as32(geometry.length),
                        as32(geometry.stride),
                        as32(heads_first),
                        as32(shape.rows),
                        as32(shape.stride),
                        as32(shape.group),
                        as32(shape.first),
                        as32(shape.size_row),
                        as32(width),
                    )?;
                }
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
                    as32(geometry.period),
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

    /// Adds ∂L/∂X_0 of `rows` rows to Ê's gradient, or to that of the tile row of place `-1 - s` in the example for
    /// a source `s` below 0.
    fn scatter(&self, sources: Ptr<i32>, rows: usize) -> Result<(), Error> {
        let width = self.config.width;
        let grid = Grid::of(
            [width.div_ceil(rows::kernels::THREADS), rows.div_ceil(rows::kernels::RUN), 1],
            [rows::kernels::THREADS, 1, 1],
        );
        // SAFETY: every source is a row of Ê or a tile of the example.
        unsafe {
            self.kernels.rows.scatter(
                grid,
                sources,
                self.scratch.gradient.ptr(),
                self.example_table_gradient.ptr(),
                self.example_tile_gradient.ptr(),
                as32(rows),
                as32(width),
            )
        }
    }

    /// Counts the values of an example's or a chunk's gradient that are not finite into its `flag`, and if there
    /// are none, adds that gradient divided by `scale` to the batch's: the weights', Ê's, and with `places`, the
    /// distinct tiles of the example's places, those of the tile rows. Leaves the example's gradients zero.
    fn settle(&self, flag: usize, scale: f32, places: Option<usize>) -> Result<(), Error> {
        let width = self.config.width;
        let total = self.layout.total;
        let table = COLUMNS * width;
        let tiles = self.canvas.tiles;
        let flag = shifted(self.flags.ptr(), flag);
        let strided = Grid::new(1024, as32(rows::kernels::THREADS));
        let factor = 1.0 / scale;
        let kernels = &self.kernels.rows;
        // SAFETY: every buffer holds the count it is given; the places index the tile gradients.
        unsafe {
            kernels.check(strided, self.example_gradient.ptr(), as32(total), flag)?;
            kernels.check(strided, self.example_table_gradient.ptr(), as32(table), flag)?;
            if places.is_some() {
                kernels.check(strided, self.example_tile_gradient.ptr(), as32(tiles * width), flag)?;
            }
            kernels.combine(
                Self::threads(total.div_ceil(rows::kernels::SPREAD)),
                self.example_gradient.ptr(),
                self.gradient.ptr(),
                as32(total),
                flag,
                factor,
            )?;
            kernels.combine(
                Self::threads(table.div_ceil(rows::kernels::SPREAD)),
                self.example_table_gradient.ptr(),
                self.table_gradient.ptr(),
                as32(table),
                flag,
                factor,
            )?;
            if let Some(slot) = places {
                kernels.combine_rows(
                    Self::threads(tiles * width),
                    self.example_tile_gradient.ptr(),
                    self.tile_gradient.ptr(),
                    shifted(self.inverse.ptr(), slot * tiles),
                    as32(tiles),
                    as32(width),
                    flag,
                    factor,
                )?;
            }
        }
        Ok(())
    }

    /// Room for the rows of `count` distinct tiles and their gradients.
    fn reserve_tiles(&mut self, count: usize) -> Result<(), Error> {
        let width = self.config.width;
        if self.tile_inverse.len() < count {
            let capacity = count.max(1).next_power_of_two();
            self.tile_rows = self.cuda.alloc(capacity * width)?;
            self.tile_inverse = self.cuda.alloc(capacity)?;
            self.tile_gradient = self.cuda.alloc(capacity * width)?;
        }
        Ok(())
    }

    /// Room for the flags of `batch` examples and `chunks` chunks, their sums, and the distinct tiles of the batch.
    fn reserve_batch(&mut self, batch: usize, chunks: usize) -> Result<(), Error> {
        if self.flags.len() < batch + chunks {
            self.flags = self.cuda.alloc((batch + chunks).next_power_of_two())?;
        }
        if self.sums.len() < 4 * batch {
            self.sums = self.cuda.alloc(4 * batch.next_power_of_two())?;
        }
        if self.inverse.len() < batch * self.canvas.tiles {
            self.inverse = self.cuda.alloc(batch.next_power_of_two() * self.canvas.tiles)?;
        }
        Ok(())
    }

    /// The chunks of pass 1: walk, first distinct tile and count, at most a fork batch's tiles each.
    fn chunks(&self, distinct: &Distinct) -> Vec<(usize, usize, usize)> {
        let most = self.canvas.tiles;
        let mut chunks = Vec::new();
        for walk in 0..4 {
            let mut first = distinct.starts[walk];
            while first < distinct.starts[walk + 1] {
                let count = most.min(distinct.starts[walk + 1] - first);
                chunks.push((walk, first, count));
                first += count;
            }
        }
        chunks
    }

    /// Pass 1 of one chunk, forward: its sources uploaded and its rows through every visit.
    fn encode(&mut self, distinct: &Distinct, walk: usize, first: usize, count: usize) -> Result<Geometry, Error> {
        let sources: Vec<i32> = distinct.bytes[first * PIXELS..(first + count) * PIXELS]
            .iter()
            .map(|&byte| pixel_token(byte) as i32)
            .collect();
        self.scratch.sources.part_mut(0..sources.len())?.write(&sources)?;
        let geometry = Geometry::new(count, PIXELS, self.tile_positions[walk].ptr(), PIXELS, None);
        self.gather(&self.rows_stack, &geometry, self.scratch.sources.ptr())?;
        self.forward(&self.rows_stack, &geometry, None)?;
        Ok(geometry)
    }

    /// Pass 1 of every distinct tile: their rows, rms of the last row of each.
    fn encode_all(&mut self, distinct: &Distinct) -> Result<(), Error> {
        for (walk, first, count) in self.chunks(distinct) {
            self.encode(distinct, walk, first, count)?;
            // SAFETY: the tile rows hold every distinct tile.
            unsafe {
                self.kernels.rows.last_rows(
                    Self::warps(count),
                    self.rows_stack.stream.ptr(),
                    shifted(self.tile_rows.ptr(), first * self.config.width),
                    shifted(self.tile_inverse.ptr(), first),
                    as32(count),
                    as32(PIXELS),
                    as32(self.config.width),
                )?;
            }
        }
        Ok(())
    }

    /// Pass 1 of one chunk again, from its tile rows' gradients times `scale` back to Ê's; its flag is `flag`.
    fn backward1(
        &mut self,
        distinct: &Distinct,
        chunk: (usize, usize, usize),
        scale: f32,
        flag: usize,
    ) -> Result<(), Error> {
        let (walk, first, count) = chunk;
        let geometry = self.encode(distinct, walk, first, count)?;
        // SAFETY: as in `encode_all`.
        unsafe {
            self.kernels.rows.last_rows_back(
                Self::warps(geometry.padded),
                self.rows_stack.stream.ptr(),
                shifted(self.tile_inverse.ptr(), first),
                shifted(self.tile_gradient.ptr(), first * self.config.width),
                self.scratch.gradient.ptr(),
                as32(count),
                as32(PIXELS),
                as32(geometry.padded),
                as32(self.config.width),
                scale,
            )?;
        }
        self.backward(&self.rows_stack, &geometry, None, false)?;
        self.scatter(self.scratch.sources.ptr(), geometry.rows)?;
        self.settle(flag, scale, None)
    }

    /// The sources of an example's main stream in `order`, Ê's rows, the digit, and its distinct tiles, and the same
    /// with its tiles by their place; and its targets.
    fn main_rows(order: &Order, digit: u32, bytes: &[u8], inverse: &[u32]) -> [Vec<i32>; 3] {
        let source = |slot: &Slot, tile_source: &dyn Fn(usize) -> i32| match *slot {
            Slot::Token(token) => token as i32,
            Slot::Digit => digit_token(digit) as i32,
            Slot::Tile(tile) => tile_source(tile),
        };
        let sources = order.slots.iter().map(|slot| source(slot, &|tile| -1 - inverse[tile] as i32)).collect();
        let places = order.slots.iter().map(|slot| source(slot, &|tile| -1 - tile as i32)).collect();
        let targets = (0..order.rows()).map(|row| order.target_token(row, digit, bytes) as i32).collect();
        [sources, places, targets]
    }

    /// Pass 2 of the example in `slot` of the batch, of `digit` and tiles `bytes`, forward and back at loss scale
    /// `scale`: its losses go to `sums` at `4 slot + 2 order`.
    fn pass2(
        &mut self,
        slot: usize,
        drawing: bool,
        digit: u32,
        bytes: &[u8],
        inverse: &[u32],
        scale: f32,
    ) -> Result<(), Error> {
        let index = usize::from(drawing);
        let order = &self.orders[index];
        let tiles = self.canvas.tiles;
        let [main_sources, main_places, main_targets] = Self::main_rows(order, digit, bytes, inverse);
        self.main_sources.write(&main_sources)?;
        self.main_places.write(&main_places)?;
        self.main_targets.write(&main_targets)?;
        let fork_sources: Vec<i32> = bytes.iter().map(|&byte| pixel_token(byte) as i32).collect();
        let fork_targets: Vec<i32> = (0..tiles)
            .flat_map(|tile| (0..PIXELS).map(move |pixel| (tile, pixel)))
            .map(|(tile, pixel)| order.fork_target(tiles, tile, pixel, bytes) as i32)
            .collect();
        self.scratch.sources.part_mut(0..fork_sources.len())?.write(&fork_sources)?;
        self.scratch.targets.part_mut(0..fork_targets.len())?.write(&fork_targets)?;
        let main_geometry = Geometry::new(1, order.rows(), self.main_positions[index].ptr(), order.rows(), None);
        let prefix = Prefix {
            group: tiles,
            first: 0,
            size_row: order.size_row,
            rows: self.main.heads_first,
            stride: self.main.heads_first,
        };
        let fork_geometry =
            Geometry::new(tiles, PIXELS, self.fork_positions[index].ptr(), tiles * PIXELS, Some(prefix));
        let sums = shifted(self.sums.ptr(), 4 * slot + 2 * index);
        self.gather(&self.main, &main_geometry, self.main_sources.ptr())?;
        self.forward(&self.main, &main_geometry, None)?;
        self.extra_keys.zero()?;
        self.extra_values.zero()?;
        self.gather(&self.rows_stack, &fork_geometry, self.scratch.sources.ptr())?;
        self.forward(&self.rows_stack, &fork_geometry, Some(&self.main))?;
        self.logits(&self.rows_stack, &fork_geometry, self.scratch.targets.ptr(), sums, scale)?;
        self.backward(&self.rows_stack, &fork_geometry, Some(&self.main), false)?;
        self.scatter(self.scratch.sources.ptr(), fork_geometry.rows)?;
        self.logits(&self.main, &main_geometry, self.main_targets.ptr(), sums, scale)?;
        self.backward(&self.main, &main_geometry, None, true)?;
        self.scatter(self.main_places.ptr(), main_geometry.rows)?;
        self.settle(slot, scale, Some(slot))
    }

    /// Runs `work` on every one of `count` units at the loss scale, then again at a 16th of its last scale on each
    /// whose flag (at `first + unit`) says its gradient was not finite, until none does; the count of reruns.
    fn retrying(
        &mut self,
        count: usize,
        first: usize,
        mut work: impl FnMut(&mut Self, usize, f32) -> Result<(), Error>,
    ) -> Result<usize, Error> {
        let mut scales = vec![self.loss_scale; count];
        let mut pending: Vec<usize> = (0..count).collect();
        let mut retries = 0;
        while !pending.is_empty() {
            for &unit in &pending {
                work(self, unit, scales[unit])?;
            }
            let flags = self.flags.part(first..first + count)?.read()?;
            pending.retain(|&unit| flags[unit] != 0);
            for &unit in &pending {
                scales[unit] /= 16.0;
                if scales[unit] < LOWEST_SCALE {
                    panic!("unit {unit} of {count} overflows FP16 at every loss scale down to {LOWEST_SCALE}");
                }
                self.flags.part_mut(first + unit..first + unit + 1)?.write(&[0])?;
            }
            retries += pending.len();
        }
        Ok(retries)
    }

    /// The gradient of `Σ CE` over a batch, the even examples recognizing and the odd ones drawing, into the
    /// network's gradient; the losses' sums and the gradient's norm of the mean.
    pub fn gradient(&mut self, images: &[&[u8]], labels: &[u32]) -> Result<Update, Error> {
        let batch = images.len();
        let tiles = self.canvas.tiles;
        // `centi-v5` takes the recognizing examples first, then the drawing ones.
        let order: Vec<usize> = (0..batch).step_by(2).chain((1..batch).step_by(2)).collect();
        let mut bytes = vec![0u8; batch * tiles * PIXELS];
        for (slot, &example) in order.iter().enumerate() {
            self.canvas.tiles_of(images[example], &mut bytes[slot * tiles * PIXELS..(slot + 1) * tiles * PIXELS]);
        }
        let distinct = Distinct::new(&self.canvas, &bytes, batch);
        let chunks = self.chunks(&distinct);
        self.reserve_tiles(distinct.count())?;
        self.reserve_batch(batch, chunks.len())?;
        self.inverse.part_mut(0..batch * tiles)?.write(&distinct.inverse)?;
        self.prepare()?;
        self.gradient.zero()?;
        self.table_gradient.zero()?;
        self.tile_gradient.zero()?;
        self.sums.zero()?;
        self.flags.zero()?;
        self.encode_all(&distinct)?;
        let mut retries = self.retrying(batch, 0, |network, slot, scale| {
            let range = slot * tiles * PIXELS..(slot + 1) * tiles * PIXELS;
            let inverse = &distinct.inverse[slot * tiles..(slot + 1) * tiles];
            // A rerun example's losses are counted once.
            network.sums.part_mut(4 * slot..4 * slot + 4)?.write(&[0.0; 4])?;
            let example = order[slot];
            network.pass2(slot, example % 2 == 1, labels[example], &bytes[range], inverse, scale)
        })?;
        retries += self.retrying(chunks.len(), batch, |network, chunk, scale| {
            network.backward1(&distinct, chunks[chunk], scale, batch + chunk)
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
        let slots: Vec<f64> = self.sums.part(0..4 * batch)?.read()?;
        let mut sums = [0.0; 4];
        for (at, value) in slots.into_iter().enumerate() {
            sums[at % 4] += value;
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
        Ok(Update { sums, distinct: distinct.count(), norm, finite, retries })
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

    /// AdamW at `rate` on the gradient of the mean over `batch` examples.
    pub fn adamw(&mut self, rate: f64, batch: usize) -> Result<(), Error> {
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
                WEIGHT_DECAY,
            )
        }
    }

    /// The log-probabilities of the ten digits at the TEXT row of recognition, of each image.
    pub fn recognize(&mut self, images: &[&[u8]]) -> Result<Vec<[f64; 10]>, Error> {
        let tiles = self.canvas.tiles;
        let order_rows = self.orders[0].rows();
        let text_row = self.orders[0].text_row;
        self.prepare()?;
        let mut out = Vec::with_capacity(images.len());
        for chunk in images.chunks(EVALUATED) {
            let count = chunk.len();
            let mut bytes = vec![0u8; count * tiles * PIXELS];
            for (slot, image) in chunk.iter().enumerate() {
                self.canvas.tiles_of(image, &mut bytes[slot * tiles * PIXELS..(slot + 1) * tiles * PIXELS]);
            }
            let distinct = Distinct::new(&self.canvas, &bytes, count);
            self.reserve_tiles(distinct.count())?;
            self.encode_all(&distinct)?;
            // The rows after TEXT, the digit among them, do not reach the TEXT row: any digit does.
            let mut sources = Vec::with_capacity(count * order_rows);
            for slot in 0..count {
                let range = slot * tiles * PIXELS..(slot + 1) * tiles * PIXELS;
                let inverse = &distinct.inverse[slot * tiles..(slot + 1) * tiles];
                let [main_sources, _, _] = Self::main_rows(&self.orders[0], 0, &bytes[range], inverse);
                sources.extend(main_sources);
            }
            self.scratch.sources.part_mut(0..sources.len())?.write(&sources)?;
            let geometry = Geometry::new(count, order_rows, self.main_positions[0].ptr(), order_rows, None);
            self.gather(&self.rows_stack, &geometry, self.scratch.sources.ptr())?;
            self.forward(&self.rows_stack, &geometry, None)?;
            let width = self.config.width;
            self.product(
                Form::RowsColumns,
                self.rows_stack.last.ptr(),
                width,
                self.table_halves.ptr(),
                width,
                Output::Store(self.scratch.logits.ptr()),
                COLUMNS,
                [geometry.padded, COLUMNS, width],
                false,
            )?;
            let logits = self.scratch.logits.part(0..geometry.rows * COLUMNS)?.read()?;
            for slot in 0..count {
                let row = &logits[(slot * order_rows + text_row) * COLUMNS..][..VOCABULARY];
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::MersenneTwister;
    use crate::reference;

    /// Images of white with a third of their pixels drawn at random, so that some tiles repeat.
    fn images(config: &Config, count: usize, seed: u32) -> (Vec<Vec<u8>>, Vec<u32>) {
        let mut generator = MersenneTwister::new(seed);
        let pixels = config.image_height * config.image_width;
        let images = (0..count)
            .map(|example| {
                (0..pixels)
                    .map(|pixel| {
                        let draw = generator.next();
                        // The first example's right half is white, which repeats its tiles.
                        if example == 0 && pixel % config.image_width >= config.image_width / 2 {
                            return 255;
                        }
                        if draw % 3 == 0 { (draw >> 8) as u8 } else { 255 }
                    })
                    .collect()
            })
            .collect();
        let labels = (0..count).map(|_| generator.next() % 10).collect();
        (images, labels)
    }

    fn relative(got: &[f64], want: &[f64]) -> f64 {
        let error: f64 = got.iter().zip(want).map(|(a, b)| (a - b).powi(2)).sum::<f64>().sqrt();
        let norm: f64 = want.iter().map(|b| b * b).sum::<f64>().sqrt();
        error / norm.max(1e-30)
    }

    /// The batch gradient on the GPU against the f64 reference of the same parameters and images.
    fn check(config: Config, count: usize, bound: f64, loss_scale: f32) -> Result<usize, Error> {
        let mut network = Network::new(Cuda::new()?, config, 17)?;
        network.loss_scale = loss_scale;
        let parameters = network.parameters()?;
        let (images, labels) = images(&config, count, 5);
        let views: Vec<&[u8]> = images.iter().map(Vec::as_slice).collect();
        let update = network.gradient(&views, &labels)?;
        // The network's gradient is of `Σ CE`, the reference's of `Σ CE / B`.
        let got: Vec<f64> =
            network.gradient_values()?.into_iter().map(|value| f64::from(value) / count as f64).collect();
        let wide: Vec<f64> = parameters.iter().map(|&value| f64::from(value)).collect();
        let want = reference::gradient(&config, &wide, &images, &labels);
        println!("sums {:?} against {:?}, {} distinct tiles", update.sums, want.sums, update.distinct);
        for (ours, theirs) in update.sums.iter().zip(&want.sums) {
            assert!((ours - theirs).abs() < 2e-3 * theirs.abs().max(1.0), "sums {ours} against {theirs}");
        }
        let mut offset = 0;
        let mut worst: f64 = 0.0;
        for (name, size) in config.layout().sizes(&config) {
            let error = relative(&got[offset..offset + size], &want.gradient[offset..offset + size]);
            println!("  {name}: relative error {error:.2e}");
            worst = worst.max(error);
            offset += size;
        }
        assert!(worst < bound, "the gradient's worst relative error {worst}");
        Ok(update.retries)
    }

    fn small() -> Config {
        Config { width: 128, heads: 8, depth: 2, inner: 256, image_height: 20, image_width: 27, vocabulary: VOCABULARY }
    }

    #[test]
    fn gradient_matches_reference() -> Result<(), Error> {
        assert_eq!(check(small(), 4, 3e-2, 1.0)?, 0);
        Ok(())
    }

    /// At a loss scale of 2^20 the logits' gradient overflows FP16 in every example and every chunk: each is worked
    /// out again at smaller scales, and the gradient is the same.
    #[test]
    fn overflowing_examples_are_redone() -> Result<(), Error> {
        let retries = check(small(), 4, 3e-2, (1u32 << 20) as f32)?;
        println!("retries {retries}");
        assert!(retries >= 4, "{retries} retries");
        Ok(())
    }
}
