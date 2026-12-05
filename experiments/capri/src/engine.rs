//! Capri's real causal decoder and its FP32 backward pass.
mod attention;
mod axial;
mod conditioned;
pub(crate) mod diffcapri;
pub(crate) mod image_tiles;
mod kernels;
pub(crate) mod milli_division;
pub(crate) mod milli_probe;
mod relative;
mod schedule;
mod ssmax;
pub(crate) mod volume_choice;
mod weight_gemm;
mod yarn;

pub use crate::Result;
use crate::{base_ops, gemm, random::Random, stable_loss, training};
use attention::{Attention, HeadScales, Trace};
pub use axial::Point;
use kernite_cuda::{Buffer, Cuda, Grid, Ptr};
use schedule::Execution;
use std::num::NonZeroUsize;
pub use yarn::{AxialYarn, Yarn};

type F = Buffer<f32>;
type P = Ptr<f32>;

pub const MODEL: &str = "capri-real-ssmax-sqrt-d-lerope-relu-rms92-configurable-v1";
pub const DEFAULT_MIDDLE_PASSES: usize = 3;
pub const SQUARE_FFN_BUILD: &str = "3b290dddc";
const SQUARE_MODEL: &str = "capri-real-ssmax-sqrt-d-lerope-square-relu-rms92";
const SQUARE_LOOP_MODEL: &str = "capri-real-ssmax-sqrt-d-lerope-square-relu-rms92-additive-replay3";
const EXPANDED_MODEL: &str = "capri-real-ssmax-sqrt-d-lerope-relu-rms92";
const EXPANDED_LOOP_MODEL: &str = "capri-real-ssmax-sqrt-d-lerope-relu-rms92-additive-replay3";
const GATED_LOOP_MODEL: &str = "capri-real-ssmax-sqrt-d-lerope-relu-rms92-middle-replay3";
const MILLI_QUERY_NORM: u16 = 8;
const MILLI_KEY_NORM: u16 = 16;
const MILLI_QUERY_INPUT_FLIP: u16 = 512;
const MILLI_KEY_INPUT_FLIP: u16 = 1024;
const MILLI_SCORE_NORM_AFTER: u16 = 2048;
const MILLI_JOINT_QK_NORM: u16 = 4096;
const MILLI_SCORE_NORM_BEFORE: u16 = 8192;
const MILLI_NO_ATTENTION_DEPTH_GAIN: u16 = 16384;
const MILLI_SCORE_NORM_BOTH: u16 = 32768;
const MILLI_SCORE_MODES: u16 =
    MILLI_SCORE_NORM_BEFORE | MILLI_SCORE_NORM_AFTER | MILLI_SCORE_NORM_BOTH;
const MILLI_ATTENTION_MASK_BITS: u8 = u16::BITS as u8;

/// Discriminants are also the order codes in the generated CUDA kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
enum ScoreNormOrder {
    After = 0,
    Before = 1,
    Both = 2,
}

impl ScoreNormOrder {
    fn from_mask(mask: u16) -> Option<Self> {
        match mask & MILLI_SCORE_MODES {
            0 => None,
            MILLI_SCORE_NORM_AFTER => Some(Self::After),
            MILLI_SCORE_NORM_BEFORE => Some(Self::Before),
            _ => Some(Self::Both),
        }
    }

    fn before_scale(self) -> bool {
        matches!(self, Self::Before | Self::Both)
    }
}

#[derive(Clone, Copy)]
struct ResidualGains {
    /// Gain of the attention output before the optional post-gain RMSNorm.
    attention: f32,
    /// Depth gain for the FFN output and any middle-pass replay.
    depth: f32,
}

impl ResidualGains {
    fn new(mask: u16, layers: usize) -> Self {
        let depth = (2.0 * layers as f32).sqrt().recip();
        let attention = if mask & MILLI_NO_ATTENTION_DEPTH_GAIN != 0 {
            1.0
        } else {
            depth
        };
        Self { attention, depth }
    }
}

#[derive(Clone, Copy)]
enum RotaryContext<'a, const D: usize = 2> {
    Linear,
    Axial(&'a [Point<D>]),
    AxialYarn(&'a [Point<D>], AxialYarn<D>),
    Yarn(Yarn),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Position {
    Capri,
    NoPe,
    Rope,
    PartialRope,
    LeRope,
    Absolute,
    InklingBias,
}

impl Position {
    fn learns_frequencies(self) -> bool {
        matches!(self, Self::Capri | Self::LeRope)
    }
}

/// AdamW's bias corrections at the one-based `step`, as its kernel takes them: the first moment's,
/// and the square root of the second's.
fn adamw_corrections<const FAST: bool>(step: u32) -> [f32; 2] {
    let beta2 = if FAST { 0.98 } else { training::BETA2 };
    [
        (1.0 - training::BETA1.powf(f64::from(step))) as f32,
        (1.0 - beta2.powf(f64::from(step))).sqrt() as f32,
    ]
}

pub(super) fn grid(count: usize) -> Grid {
    Grid::new(count.div_ceil(256) as u32, 256)
}

/// A warp for each of `rows` rows, the RMS kernel's grid: up to 8 rows to a block, as
/// many as divide `rows`, so that no block holds a row past the input.
fn warps(rows: usize) -> Grid {
    let per = [8, 4, 2, 1]
        .into_iter()
        .find(|per| rows.is_multiple_of(*per));
    let per = per.unwrap_or(1);
    Grid::new((rows / per) as u32, 32 * per as u32)
}

#[derive(Clone, Copy)]
pub struct Shape {
    pub vocab: usize,
    pub width: usize,
    pub heads: usize,
    pub layers: usize,
    pub max_batch: usize,
    pub max_length: usize,
    /// The inner width defaults to the residual width.
    pub ffn_width: Option<NonZeroUsize>,
    pub middle_passes: usize,
}

impl Shape {
    pub fn checkpoint_build(self, model: &str) -> Option<&'static str> {
        match model {
            SQUARE_MODEL | SQUARE_LOOP_MODEL => Some(SQUARE_FFN_BUILD),
            GATED_LOOP_MODEL => Some("be286aa2"),
            EXPANDED_MODEL if self.layers >= 3 => Some("a81faf46"),
            EXPANDED_MODEL | EXPANDED_LOOP_MODEL => Some("7f938a90"),
            _ => None,
        }
    }

    pub fn depth(self) -> usize {
        schedule::applications(self.layers, self.middle_passes).expect("validated unroll")
    }

    fn validate(self) -> Result<()> {
        if [
            self.vocab,
            self.width,
            self.heads,
            self.layers,
            self.max_batch,
            self.max_length,
            self.middle_passes,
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
            product(&[rows, self.inner_width()]),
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
    pub fn inner_width(self) -> usize {
        self.ffn_width.map_or(self.width, NonZeroUsize::get)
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
    relative: Option<relative::Weights>,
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
            preactivation: cuda.alloc(rows * shape.inner_width())?,
            activated: cuda.alloc(rows * shape.inner_width())?,
        })
    }
}

struct Parameters {
    values: F,
    gradient: F,
    first: F,
    second: F,
    alpha: usize,
    absolute: Option<usize>,
}

/// The initial parameters on the host: their values, each block's offsets, where the
/// frequencies begin, and the absolute position table, if any.
type Initial = (Vec<f32>, Vec<BlockWeights>, usize, Option<usize>);

impl Parameters {
    fn new(
        cuda: &Cuda,
        shape: Shape,
        seed: u32,
        position: Position,
        milli: bool,
        attention_fan_in: bool,
    ) -> Result<(Self, Vec<BlockWeights>)> {
        let (mut values, layout, e, absolute) =
            Self::initial(shape, seed, position, milli, attention_fan_in)?;
        let count = values.len();
        let p = cuda.upload(&values)?;
        values.fill(0.0);
        let first = cuda.upload(&values)?;
        let second = cuda.upload(&values)?;
        Ok((
            Self {
                values: p,
                gradient: cuda.alloc(count)?,
                first,
                second,
                alpha: e,
                absolute,
            },
            layout,
        ))
    }

    fn initial(
        shape: Shape,
        seed: u32,
        position: Position,
        milli: bool,
        attention_fan_in: bool,
    ) -> Result<Initial> {
        let w = shape.width;
        let e = shape
            .vocab
            .checked_mul(w)
            .ok_or("embedding dimensions overflow")?;
        let init = e
            .checked_add(shape.head_width() / 2)
            .ok_or("parameter dimensions overflow")?;
        let square = w.checked_mul(w).ok_or("weight dimensions overflow")?;
        let projection = w
            .checked_mul(shape.inner_width())
            .ok_or("FFN dimensions overflow")?;
        let per_block = square
            .checked_mul(4)
            .and_then(|n| n.checked_add(projection.checked_mul(2)?))
            .ok_or("weight dimensions overflow")?;
        let scale_start = per_block
            .checked_mul(shape.layers)
            .and_then(|n| n.checked_add(init))
            .ok_or("weight dimensions overflow")?;
        let shared_count = shape
            .heads
            .checked_mul(shape.layers)
            .and_then(|n| n.checked_add(scale_start))
            .filter(|&n| n <= u32::MAX as usize)
            .ok_or("parameter dimensions exceed the kernel address range")?;
        let relative_columns = shape.heads * relative::CHANNELS;
        let bank = relative::CHANNELS * relative::extent(shape);
        let count = if position == Position::InklingBias {
            relative_columns
                .checked_mul(w + 1)
                .and_then(|size| size.checked_add(bank))
                .and_then(|size| size.checked_mul(shape.layers))
                .and_then(|size| size.checked_add(shared_count))
                .filter(|&size| size <= u32::MAX as usize)
                .ok_or("relative bias parameters exceed the kernel address range")?
        } else if position == Position::Absolute {
            shared_count
                .checked_add(shape.max_length * w)
                .filter(|&size| size <= u32::MAX as usize)
                .ok_or("absolute position table exceeds the kernel address range")?
        } else {
            shared_count
        };
        let mut layout = Vec::with_capacity(shape.layers);
        let mut rng = Random::new(seed);
        let variance_gain = if milli { 1.0 } else { 2.0 };
        let row_std = (variance_gain / w as f64).sqrt();
        let down_std = (variance_gain / shape.inner_width() as f64).sqrt();
        let attention_std = if attention_fan_in { row_std } else { 0.02 };
        let mut values = Vec::with_capacity(count);
        values.extend((0..e).map(|_| rng.gauss(0.0, row_std) as f32));
        values.resize(init, 0.0);
        for l in 0..shape.layers {
            let start = values.len();
            let up = start + 4 * square;
            layout.push(BlockWeights {
                qkv: start,
                output: start + 3 * square,
                up,
                down: up + projection,
                score_scales: scale_start + l * shape.heads,
                relative: None,
            });
            values.extend((0..4 * square).map(|_| rng.gauss(0.0, attention_std) as f32));
            values.extend((0..projection).map(|_| rng.gauss(0.0, row_std) as f32));
            values.extend((0..projection).map(|_| rng.gauss(0.0, down_std) as f32));
        }
        values.resize(shared_count, 1.0);
        if position == Position::InklingBias {
            for block in &mut layout {
                let projection = values.len();
                values.extend((0..w * relative_columns).map(|_| rng.gauss(0.0, 0.02) as f32));
                let scales = values.len();
                values.resize(scales + relative_columns, 1.0);
                let bank_start = values.len();
                values.extend((0..bank).map(|_| rng.gauss(0.0, 0.02) as f32));
                block.relative = Some(relative::Weights {
                    projection,
                    scales,
                    bank: bank_start,
                });
            }
        }
        let absolute = (position == Position::Absolute).then_some(shared_count);
        if absolute.is_some() {
            values.extend((shared_count..count).map(|_| rng.gauss(0.0, 0.02) as f32));
        }
        Ok((values, layout, e, absolute))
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
    weight_grad: F,
    branch: F,
    upstream: F,
    midpoint: F,
    matrix_input: F,
    preactivation: F,
    ffn_activation: F,
    qkv: F,
}

impl Work {
    fn new(cuda: &Cuda, shape: Shape, position: Position) -> Result<Self> {
        let rows = shape.rows();
        let width = shape.width;
        let plane = rows * width;
        let inner = shape.inner_width();
        let inner_plane = rows * inner;
        let mut weight_scratch = (3 * width * width).max(width * inner);
        if position == Position::InklingBias {
            weight_scratch = weight_scratch.max(relative::CHANNELS * relative::extent(shape));
        }
        let transpose = (rows * shape.vocab)
            .max(plane)
            .max(inner_plane)
            .max(shape.vocab * width)
            .max(weight_scratch);
        Ok(Self {
            transpose: cuda.alloc(transpose)?,
            weight_grad: cuda.alloc(weight_scratch)?,
            branch: cuda.alloc(plane)?,
            upstream: cuda.alloc(plane)?,
            midpoint: cuda.alloc(plane)?,
            matrix_input: cuda.alloc(plane)?,
            preactivation: cuda.alloc(inner_plane)?,
            ffn_activation: cuda.alloc(inner_plane)?,
            qkv: cuda.alloc(3 * plane)?,
        })
    }
}

struct MilliTable {
    rows: F,
    gradient: F,
}

#[derive(Default)]
struct AttentionNorms {
    input: Option<F>,
    input_parts: u32,
    split_qkv: Option<(F, F)>,
    skip: bool,
    context: Option<F>,
    write: Option<F>,
    scaled_write: Option<F>,
    sum: Option<F>,
}

pub struct Engine {
    pub config: Shape,
    pub logits: F,
    pub predictions: Buffer<u32>,
    cuda: Cuda,
    parameters: Parameters,
    milli: Option<MilliTable>,
    silu: bool,
    position: Position,
    attention: Attention,
    attention_norms: AttentionNorms,
    relative: Option<relative::Relative>,
    activations: Activations,
    blocks: Vec<BlockWeights>,
    execution: Execution,
    replay_input: Option<F>,
    work: Work,
    ops: base_ops::kernels::Kernels,
    gemm: gemm::kernels::Kernels,
    weight_gemm: weight_gemm::device::Kernels,
    norm: kernels::device::Kernels,
    loss: stable_loss::kernels::Kernels,
    inputs: Buffer<u32>,
    labels: Buffer<u32>,
    embedded: F,
    hidden: F,
    logit_gradient: F,
    losses: F,
    gains: ResidualGains,
}

impl Engine {
    pub fn new(shape: Shape, seed: u32) -> Result<Self> {
        Self::with_position(shape, seed, Position::Capri)
    }

    pub fn with_position(shape: Shape, seed: u32, position: Position) -> Result<Self> {
        Self::with_visibility(shape, seed, position, None)
    }

    pub fn with_visibility(
        shape: Shape,
        seed: u32,
        position: Position,
        visible: Option<&[Vec<usize>]>,
    ) -> Result<Self> {
        Self::build(shape, seed, position, visible, None, false)
    }

    pub fn milli(
        shape: Shape,
        seed: u32,
        position: Position,
        visible: Option<&[Vec<usize>]>,
        qk_norm: bool,
        ssmax: bool,
    ) -> Result<Self> {
        if position == Position::InklingBias {
            return Err("Capri-Milli uses rotary attention".into());
        }
        Self::build(
            shape,
            seed,
            position,
            visible,
            Some(([qk_norm; 2], ssmax)),
            false,
        )
    }

    fn milli_attention_norms(shape: Shape, seed: u32, mask: u16) -> Result<Self> {
        let score_order = ScoreNormOrder::from_mask(mask);
        let joint_qk = mask & MILLI_JOINT_QK_NORM != 0;
        if joint_qk && mask & (MILLI_QUERY_NORM | MILLI_KEY_NORM) != 0 {
            return Err("joint Q/K RMSNorm and separate Q/K RMSNorm are alternative modes".into());
        }
        let qk_norm = [mask & MILLI_QUERY_NORM != 0, mask & MILLI_KEY_NORM != 0];
        let mut engine = Self::build(
            shape,
            seed,
            Position::LeRope,
            None,
            Some((qk_norm, true)),
            true,
        )?;
        let norm_buffer = |bit| {
            (mask & bit != 0)
                .then(|| engine.cuda.alloc(shape.rows() * shape.width))
                .transpose()
        };
        let input_parts = if mask & 1 != 0 { 7 } else { 0 }
            ^ u32::from(mask & MILLI_QUERY_INPUT_FLIP != 0)
            ^ (u32::from(mask & MILLI_KEY_INPUT_FLIP != 0) << 1);
        let skip = mask & 32 != 0;
        let split_qkv = if input_parts != 0 && input_parts != 7 {
            let count = 3 * shape.rows() * shape.width;
            Some((engine.cuda.alloc(count)?, engine.cuda.alloc(count)?))
        } else {
            None
        };
        engine.attention_norms = AttentionNorms {
            input: if input_parts != 0 || skip {
                Some(engine.cuda.alloc(shape.rows() * shape.width)?)
            } else {
                None
            },
            input_parts,
            split_qkv,
            skip,
            context: norm_buffer(128)?,
            write: norm_buffer(2)?,
            scaled_write: norm_buffer(256)?,
            sum: norm_buffer(4)?,
        };
        engine.attention.projected_norm[2] = mask & 64 != 0;
        if joint_qk {
            engine.attention.enable_joint_qk(&engine.cuda)?;
        }
        engine.gains = ResidualGains::new(mask, shape.layers);
        if let Some(order) = score_order {
            engine
                .attention
                .enable_score_norm(&engine.cuda, shape, order)?;
        }
        Ok(engine)
    }

    fn build(
        shape: Shape,
        seed: u32,
        position: Position,
        visible: Option<&[Vec<usize>]>,
        milli: Option<([bool; 2], bool)>,
        attention_fan_in: bool,
    ) -> Result<Self> {
        shape.validate()?;
        let cuda = Cuda::new()?;
        let rows = shape.rows();
        let logits = rows * shape.vocab;
        let execution =
            Execution::new(&cuda, shape.layers, shape.middle_passes, rows * shape.width)?;
        let (parameters, blocks) = Parameters::new(
            &cuda,
            shape,
            seed,
            position,
            milli.is_some(),
            attention_fan_in,
        )?;
        let (qk_norm, ssmax) = milli.unwrap_or(([true; 2], true));
        Ok(Self {
            config: shape,
            logits: cuda.alloc(logits)?,
            predictions: cuda.alloc(rows)?,
            parameters,
            milli: if milli.is_some() {
                Some(MilliTable {
                    rows: cuda.alloc(shape.vocab * shape.width)?,
                    gradient: cuda.alloc(shape.vocab * shape.width)?,
                })
            } else {
                None
            },
            position,
            attention: Attention::new(&cuda, &shape, position, visible, qk_norm, ssmax)?,
            attention_norms: AttentionNorms::default(),
            relative: (position == Position::InklingBias)
                .then(|| relative::Relative::new(&cuda, shape))
                .transpose()?,
            silu: false,
            activations: Activations::new(&cuda, shape)?,
            blocks,
            execution,
            replay_input: (shape.layers >= 3)
                .then(|| cuda.alloc(rows * shape.width))
                .transpose()?,
            work: Work::new(&cuda, shape, position)?,
            ops: base_ops::kernels::Kernels::load(&cuda)?,
            gemm: gemm::kernels::Kernels::load(&cuda)?,
            weight_gemm: weight_gemm::device::Kernels::load(&cuda)?,
            norm: kernels::device::Kernels::load(&cuda)?,
            loss: stable_loss::kernels::Kernels::load(&cuda)?,
            inputs: cuda.alloc(rows)?,
            labels: cuda.alloc(rows)?,
            embedded: cuda.alloc(rows * shape.width)?,
            hidden: cuda.alloc(rows * shape.width)?,
            logit_gradient: cuda.alloc(logits)?,
            losses: cuda.alloc(rows)?,
            gains: ResidualGains::new(0, shape.layers),
            cuda,
        })
    }

    pub fn gpu(&self) -> &str {
        self.cuda.name()
    }

    pub fn set_middle_passes(&mut self, passes: usize) -> Result<()> {
        self.execution.set_middle_passes(self.config.layers, passes)
    }

    pub fn losses(&self, rows: usize) -> Result<Vec<f32>> {
        Ok(self.losses.part(..rows).ok_or("loss capacity")?.read()?)
    }

    pub fn weights(&self) -> Result<Vec<f32>> {
        Ok(self.parameters.values.read()?)
    }

    pub(crate) fn frequency_offsets(&self) -> std::ops::Range<usize> {
        let first = self.parameters.alpha;
        first..first + self.config.head_width() / 2
    }

    pub fn log_frequencies(&self) -> Result<Vec<f32>> {
        Ok(self
            .parameters
            .values
            .part(self.frequency_offsets())
            .unwrap()
            .read()?)
    }

    pub fn restore(&mut self, weights: &[f32]) -> Result<()> {
        if weights.len() != self.parameters.values.len()
            || weights.iter().any(|value| !value.is_finite())
            || (!self.position.learns_frequencies()
                && weights[self.frequency_offsets()]
                    .iter()
                    .any(|&value| value != 0.0))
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

    /// `out = xᵀ dy` for `x` of `rows` by `input` and `dy` of `rows` by `output`, with the bits
    /// of `mm` on the transpose. A product that `mm` gives to one block of 128 by 128 is split
    /// into tiles of 32 by 32 that read `x` as it lies.
    fn weight_gradient(
        &self,
        out: P,
        x: P,
        dy: P,
        (rows, input, output): (usize, usize, usize),
    ) -> Result<()> {
        use gemm::kernels::{BM, BN};
        if input > BM || output > BN {
            let transpose = self.transpose(x, rows, input)?;
            return self.mm(out, transpose, dy, (input, rows, output));
        }
        use weight_gemm::device::{THREADS, TILE};
        let launch = Grid::new(
            (input.div_ceil(TILE) * output.div_ceil(TILE)) as u32,
            THREADS as u32,
        );
        // SAFETY: each operand and destination covers the shape given here.
        unsafe {
            self.weight_gemm.sgemm_tn(
                launch,
                out,
                x,
                dy,
                input as u32,
                output as u32,
                rows as u32,
            )?;
        }
        Ok(())
    }

    fn linear_backward(
        &self,
        dx: P,
        dy: P,
        x: P,
        (offset, accumulate): (usize, bool),
        dims: (usize, usize, usize),
    ) -> Result<()> {
        let (rows, input, output) = dims;
        self.weight_gradient(self.parameter_gradient(offset, accumulate), x, dy, dims)?;
        self.finish_gradient(offset, input * output, accumulate)?;
        let transpose = self.transpose(self.parameters.value(offset), input, output)?;
        self.mm(dx, dy, transpose, (rows, output, input))
    }

    fn parameter_gradient(&self, offset: usize, accumulate: bool) -> P {
        if accumulate {
            self.work.weight_grad.ptr()
        } else {
            self.parameters.grad(offset)
        }
    }

    fn add_gradient(&self, dst: P, contribution: P, count: usize) -> Result<()> {
        // SAFETY: the destination and the contribution each cover count floats.
        unsafe {
            self.ops
                .add(grid(count), dst, dst, contribution, count as u32)?;
        }
        Ok(())
    }

    fn finish_gradient(&self, offset: usize, count: usize, accumulate: bool) -> Result<()> {
        if accumulate {
            self.add_gradient(
                self.parameters.grad(offset),
                self.work.weight_grad.ptr(),
                count,
            )?;
        }
        Ok(())
    }

    fn application_input(&self, step: schedule::Application, batch: Batch) -> Result<P> {
        let x = step
            .input
            .map_or(self.embedded.ptr(), |i| self.execution.output(i));
        let Some(message) = step.message else {
            return Ok(x);
        };
        let width = self.config.width;
        let count = batch.rows * width;
        let previous = self.execution.output(message);
        let output = self.replay_input.as_ref().unwrap().ptr();
        // SAFETY: all buffers cover the active residual rows.
        unsafe {
            let message = if self.milli.is_some() {
                previous
            } else {
                let normalized = self.activations.midpoint.ptr();
                self.norm.rms::<false, false, false, false>(
                    warps(batch.rows),
                    normalized,
                    previous,
                    previous,
                    width as u32,
                    (width as f32).recip(),
                )?;
                normalized
            };
            self.norm.residual::<false>(
                grid(count),
                output,
                x,
                message,
                self.gains.depth,
                count as u32,
            )?;
        }
        Ok(output)
    }

    fn ffn_input(&self) -> P {
        if self.milli.is_some() {
            self.activations.midpoint.ptr()
        } else {
            self.activations.ffn_input.ptr()
        }
    }

    fn embedding(&self) -> P {
        self.milli
            .as_ref()
            .map_or(self.parameters.values.ptr(), |table| table.rows.ptr())
    }

    fn copy_plane(&self, dst: P, src: P, count: u32) -> Result<()> {
        // SAFETY: the caller supplies distinct buffers covering this plane.
        unsafe {
            self.norm
                .residual::<true>(grid(count as usize), dst, src, src, 1.0, count)?;
        }
        Ok(())
    }

    fn attention_context(&self) -> P {
        self.attention_norms
            .context
            .as_ref()
            .map_or_else(|| self.activations.attention.output.ptr(), F::ptr)
    }

    fn activate(&self, x: P, p: BlockWeights, batch: Batch) -> Result<()> {
        let rows = batch.rows;
        let w = self.config.width;
        let inner = self.config.inner_width();
        let warp = warps(rows);
        let a = &self.activations;
        let branch = self.work.branch.ptr();
        let norms = &self.attention_norms;
        let inverse = (w as f32).recip();
        let normalized_input = if let Some(input) = &norms.input {
            let normalized = input.ptr();
            // SAFETY: the input and destination cover the active rows.
            unsafe {
                self.norm
                    .rms::<false, false, false, false>(warp, normalized, x, x, w as u32, inverse)?;
            }
            normalized
        } else {
            x
        };
        self.mm(
            a.attention.qkv.ptr(),
            if norms.input_parts == 7 {
                normalized_input
            } else {
                x
            },
            self.parameters.value(p.qkv),
            (rows, w, 3 * w),
        )?;
        if let Some((_, normalized_qkv)) = &norms.split_qkv {
            let packed = 3 * rows * w;
            self.mm(
                normalized_qkv.ptr(),
                normalized_input,
                self.parameters.value(p.qkv),
                (rows, w, 3 * w),
            )?;
            // SAFETY: each thread replaces only its own packed QKV element.
            unsafe {
                self.norm.qkv_inputs::<false>(
                    grid(packed),
                    a.attention.qkv.ptr(),
                    a.attention.qkv.ptr(),
                    normalized_qkv.ptr(),
                    norms.input_parts,
                    w as u32,
                    packed as u32,
                )?;
            }
        }
        let bias = self
            .relative
            .as_ref()
            .zip(p.relative)
            .map(|(relative, weights)| relative.forward(self, x, weights, batch))
            .transpose()?;
        self.attention.forward(
            &a.attention,
            batch,
            self.parameters.value(p.score_scales),
            bias,
        )?;
        if let Some(context) = &norms.context {
            let attended = a.attention.output.ptr();
            // SAFETY: the source and destination cover the attention context rows.
            unsafe {
                self.norm.rms::<false, false, false, false>(
                    warp,
                    context.ptr(),
                    attended,
                    attended,
                    w as u32,
                    inverse,
                )?;
            }
        }
        let attention_write = norms.write.as_ref().map_or(branch, F::ptr);
        self.mm(
            attention_write,
            self.attention_context(),
            self.parameters.value(p.output),
            (rows, w, w),
        )?;
        // SAFETY: each operation writes distinct full rows, in the same stream.
        unsafe {
            if norms.write.is_some() {
                self.norm.rms::<false, false, false, false>(
                    warp,
                    branch,
                    attention_write,
                    attention_write,
                    w as u32,
                    inverse,
                )?;
            }
            let mut gain = self.gains.attention;
            if let Some(scaled) = &norms.scaled_write {
                self.norm.residual::<true>(
                    grid(rows * w),
                    scaled.ptr(),
                    branch,
                    branch,
                    gain,
                    (rows * w) as u32,
                )?;
                self.norm.rms::<false, false, false, false>(
                    warp,
                    branch,
                    scaled.ptr(),
                    scaled.ptr(),
                    w as u32,
                    inverse,
                )?;
                gain = 1.0;
            }
            let sum = norms.sum.as_ref().map_or_else(|| a.midpoint.ptr(), F::ptr);
            self.norm.residual::<false>(
                grid(rows * w),
                sum,
                if norms.skip { normalized_input } else { x },
                branch,
                gain,
                (rows * w) as u32,
            )?;
            if norms.sum.is_some() {
                self.norm.rms::<false, false, false, false>(
                    warp,
                    a.midpoint.ptr(),
                    sum,
                    sum,
                    w as u32,
                    inverse,
                )?;
            }
            if self.milli.is_none() {
                self.norm.rms::<false, false, false, false>(
                    warp,
                    a.ffn_input.ptr(),
                    a.midpoint.ptr(),
                    a.midpoint.ptr(),
                    w as u32,
                    (w as f32).recip(),
                )?;
            }
        }
        self.mm(
            a.preactivation.ptr(),
            self.ffn_input(),
            self.parameters.value(p.up),
            (rows, w, inner),
        )?;
        unsafe {
            let rms = if self.silu {
                kernels::device::Kernels::rms::<false, false, false, true>
            } else if self.milli.is_some() {
                kernels::device::Kernels::rms::<false, true, true, false>
            } else {
                kernels::device::Kernels::rms::<false, true, false, false>
            };
            rms(
                &self.norm,
                warp,
                a.activated.ptr(),
                a.preactivation.ptr(),
                a.preactivation.ptr(),
                inner as u32,
                (inner as f32).recip(),
            )?;
        }
        Ok(())
    }

    fn attention_input_backward(
        &self,
        x: P,
        offset: usize,
        accumulate: bool,
        rows: usize,
    ) -> Result<()> {
        let norms = &self.attention_norms;
        let work = &self.work;
        let width = self.config.width;
        let dims = (rows, width, 3 * width);
        let upstream = work.upstream.ptr();
        let branch = work.branch.ptr();
        let packed = work.qkv.ptr();
        if norms.input_parts == 0 {
            return self.linear_backward(upstream, packed, x, (offset, accumulate), dims);
        }
        let normalized = norms.input.as_ref().unwrap().ptr();
        let (normalized_gradient, output) = if let Some((raw_grad, norm_grad)) = &norms.split_qkv {
            let count = rows * 3 * width;
            // SAFETY: both outputs cover the packed gradient and are disjoint.
            unsafe {
                self.norm.qkv_inputs::<true>(
                    grid(count),
                    packed,
                    raw_grad.ptr(),
                    norm_grad.ptr(),
                    norms.input_parts,
                    width as u32,
                    count as u32,
                )?;
            }
            self.linear_backward(upstream, raw_grad.ptr(), x, (offset, accumulate), dims)?;
            self.linear_backward(branch, norm_grad.ptr(), normalized, (offset, true), dims)?;
            (branch, work.matrix_input.ptr())
        } else {
            self.linear_backward(branch, packed, normalized, (offset, accumulate), dims)?;
            (branch, upstream)
        };
        // SAFETY: each buffer covers the active residual rows.
        unsafe {
            self.norm.rms::<true, false, false, false>(
                warps(rows),
                output,
                x,
                normalized_gradient,
                width as u32,
                (width as f32).recip(),
            )?;
        }
        if norms.split_qkv.is_some() {
            self.add_gradient(upstream, output, rows * width)?;
        }
        Ok(())
    }

    fn forward_batch<const D: usize>(
        &mut self,
        tokens: &[u32],
        labels: &[u32],
        batch: usize,
        length: usize,
        rotary: RotaryContext<'_, D>,
    ) -> Result<Batch> {
        self.forward_conditioned(tokens, labels, batch, (length, rotary), None)
    }

    fn forward_conditioned<const D: usize>(
        &mut self,
        tokens: &[u32],
        labels: &[u32],
        batch: usize,
        (length, rotary): (usize, RotaryContext<'_, D>),
        additions: Option<&[f32]>,
    ) -> Result<Batch> {
        let c = self.config;
        if batch == 0
            || batch > c.max_batch
            || length == 0
            || length > c.max_length
            || tokens.len() != batch * length
            || labels.len() != tokens.len()
            || additions.is_some_and(|values| values.len() != tokens.len() * c.width)
            || tokens.iter().any(|&token| token as usize >= c.vocab)
        {
            return Err("invalid Capri input batch".into());
        }
        let rows = tokens.len();
        let shape = Batch { rows, length };
        let normalizer = labels
            .iter()
            .filter(|&&id| (id as usize) < c.vocab)
            .count()
            .max(1) as f32;
        self.inputs.part_mut(..rows).unwrap().write(tokens)?;
        self.labels.part_mut(..rows).unwrap().write(labels)?;
        let frequencies = self.parameters.value(self.parameters.alpha);
        match rotary {
            RotaryContext::AxialYarn(points, yarn) if yarn.extends() => {
                let offsets = self.log_frequencies()?;
                self.attention.prepare_scaled(
                    length,
                    &yarn.table(points, &offsets),
                    yarn.logit_gain(),
                )?;
            }
            RotaryContext::Axial(points) | RotaryContext::AxialYarn(points, _) => {
                self.attention.prepare(length, frequencies, Some(points))?
            }
            RotaryContext::Yarn(yarn) if length > yarn.training_length.get() => {
                let offsets = self.log_frequencies()?;
                self.attention.prepare_scaled(
                    length,
                    &yarn.table(length, &offsets),
                    yarn.logit_gain(length),
                )?;
            }
            _ => self.attention.prepare::<D>(length, frequencies, None)?,
        }
        self.forward_staged(shape, normalizer, additions)?;
        Ok(shape)
    }

    /// The forward pass after the tokens, the labels and the rotary table are on the GPU: kernels
    /// and copies on the current stream alone, which a graph can capture where `additions` is
    /// `None`.
    fn forward_staged(
        &mut self,
        shape: Batch,
        normalizer: f32,
        additions: Option<&[f32]>,
    ) -> Result<()> {
        let c = self.config;
        let Batch { rows, .. } = shape;
        let w = c.width;
        let warp = warps(rows);
        let count = (rows * w) as u32;
        let inverse_w = (w as f32).recip();
        let length = shape.length;
        let mut x = self.embedded.ptr();
        // SAFETY: token indices are validated and every row fits the indicated buffer.
        unsafe {
            if let Some(table) = &self.milli {
                self.norm.rms::<false, false, false, false>(
                    warps(c.vocab),
                    table.rows.ptr(),
                    self.parameters.values.ptr(),
                    self.parameters.values.ptr(),
                    w as u32,
                    inverse_w,
                )?;
            }
            self.ops.embed(
                grid(rows * w),
                x,
                self.embedding(),
                self.inputs.ptr(),
                w as u32,
                count,
            )?;
            if let Some(absolute) = self.parameters.absolute {
                self.norm.add_position(
                    grid(rows * w),
                    x,
                    self.parameters.value(absolute),
                    (length * w) as u32,
                    count,
                )?;
            }
        }
        if let Some(values) = additions {
            self.work
                .branch
                .part_mut(..values.len())
                .unwrap()
                .write(values)?;
            self.add_gradient(x, self.work.branch.ptr(), values.len())?;
        }
        for (i, &step) in self.execution.steps.iter().enumerate() {
            let input = self.application_input(step, shape)?;
            let weights = self.blocks[step.layer];
            self.activate(input, weights, shape)?;
            let write = self.work.branch.ptr();
            self.mm(
                write,
                self.activations.activated.ptr(),
                self.parameters.value(weights.down),
                (rows, c.inner_width(), w),
            )?;
            x = self.execution.output(i);
            unsafe {
                let write = if self.milli.is_some() {
                    let normalized = self.work.midpoint.ptr();
                    self.norm.rms::<false, false, false, false>(
                        warp, normalized, write, write, w as u32, inverse_w,
                    )?;
                    normalized
                } else {
                    write
                };
                self.norm.residual::<false>(
                    grid(rows * w),
                    x,
                    self.ffn_input(),
                    write,
                    self.gains.depth,
                    count,
                )?;
            }
        }
        if self.milli.is_some() {
            self.copy_plane(self.hidden.ptr(), x, count)?;
        } else {
            unsafe {
                self.norm.rms::<false, false, false, false>(
                    warp,
                    self.hidden.ptr(),
                    x,
                    x,
                    w as u32,
                    inverse_w,
                )?;
            }
        }
        let classifier = self.transpose(self.embedding(), c.vocab, w)?;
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
        Ok(())
    }

    pub fn forward(
        &mut self,
        tokens: &[u32],
        labels: &[u32],
        batch: usize,
        length: usize,
    ) -> Result<()> {
        self.forward_batch(tokens, labels, batch, length, RotaryContext::<2>::Linear)
            .map(|_| ())
    }

    pub fn forward_axial<const D: usize>(
        &mut self,
        tokens: &[u32],
        labels: &[u32],
        batch: usize,
        points: &[Point<D>],
    ) -> Result<()> {
        self.check_axial_mode::<D>()?;
        self.forward_batch(
            tokens,
            labels,
            batch,
            points.len(),
            RotaryContext::Axial(points),
        )
        .map(|_| ())
    }

    fn check_axial_mode<const D: usize>(&self) -> Result<()> {
        if self.position != Position::LeRope {
            return Err("axial learned rotation requires the LeRoPE optimizer".into());
        }
        if D == 0 || D > self.config.head_width() / 2 {
            return Err("axial rotation needs at least one frequency band per axis".into());
        }
        Ok(())
    }

    pub fn forward_axial_yarn<const D: usize>(
        &mut self,
        tokens: &[u32],
        labels: &[u32],
        batch: usize,
        points: &[Point<D>],
        yarn: AxialYarn<D>,
    ) -> Result<()> {
        self.check_axial_mode::<D>()?;
        if !yarn.temperature_coefficient.is_finite()
            || yarn.temperature_coefficient < 0.0
            || !yarn.logit_gain().is_finite()
        {
            return Err("expected a finite nonnegative axial YaRN coefficient".into());
        }
        self.forward_batch(
            tokens,
            labels,
            batch,
            points.len(),
            RotaryContext::AxialYarn(points, yarn),
        )
        .map(|_| ())
    }

    pub fn forward_yarn(
        &mut self,
        tokens: &[u32],
        labels: &[u32],
        batch: usize,
        length: usize,
        yarn: Yarn,
    ) -> Result<()> {
        if !(self.position.learns_frequencies() || self.position == Position::Rope)
            || !yarn.temperature_coefficient.is_finite()
            || yarn.temperature_coefficient < 0.0
            || !yarn.logit_gain(length).is_finite()
        {
            return Err(
                "expected full 1D rotary frequencies and a finite nonnegative YaRN coefficient"
                    .into(),
            );
        }
        self.forward_batch(
            tokens,
            labels,
            batch,
            length,
            RotaryContext::<2>::Yarn(yarn),
        )
        .map(|_| ())
    }

    fn backward(&self, shape: Batch) -> Result<()> {
        self.backward_from(shape, None)
    }

    fn backward_from(&self, shape: Batch, hidden_gradient: Option<P>) -> Result<()> {
        let rows = shape.rows;
        let c = self.config;
        let w = c.width;
        let inner = c.inner_width();
        let count = (rows * w) as u32;
        let elementwise = grid(rows * w);
        let warp = warps(rows);
        let inverse = (w as f32).recip();
        let work = &self.work;
        let a = &self.activations;
        let p = &self.parameters;
        let last = self.execution.steps.len() - 1;
        let upstream = work.upstream.ptr();
        let branch = work.branch.ptr();
        let matrix_input = work.matrix_input.ptr();
        let midpoint = work.midpoint.ptr();

        let table_gradient = self
            .milli
            .as_ref()
            .map_or(p.gradient.ptr(), |table| table.gradient.ptr());
        let dl = self.logit_gradient.ptr();
        self.weight_gradient(table_gradient, dl, self.hidden.ptr(), (rows, c.vocab, w))?;
        self.mm(branch, dl, self.embedding(), (rows, c.vocab, w))?;
        if let Some(gradient) = hidden_gradient {
            self.add_gradient(branch, gradient, rows * w)?;
        }
        // SAFETY: normalize the readout adjoint against the final residual state.
        unsafe {
            let adjoints = rows * w * self.execution.steps.len();
            self.norm.clear_adjoint_rows(
                grid(adjoints),
                self.execution.gradients.ptr(),
                adjoints as u32,
                count,
                (c.rows() * w) as u32,
            )?;
            if self.milli.is_some() {
                self.copy_plane(self.execution.gradient(last), branch, count)?;
            } else {
                self.norm.rms::<true, false, false, false>(
                    warp,
                    self.execution.gradient(last),
                    self.execution.output(last),
                    branch,
                    w as u32,
                    inverse,
                )?;
            }
        }
        for (level, &step) in self.execution.steps.iter().enumerate().rev() {
            let weights = self.blocks[step.layer];
            let x = self.application_input(step, shape)?;
            let incoming = self.execution.gradient(level);
            self.activate(x, weights, shape)?;
            // SAFETY: the accumulated incoming adjoint covers this application's full batch.
            unsafe {
                self.norm.residual::<true>(
                    elementwise,
                    branch,
                    incoming,
                    incoming,
                    self.gains.depth,
                    count,
                )?;
            }
            let down_gradient = if self.milli.is_some() {
                self.mm(
                    midpoint,
                    a.activated.ptr(),
                    p.value(weights.down),
                    (rows, inner, w),
                )?;
                // SAFETY: all three buffers cover the active residual rows.
                unsafe {
                    self.norm.rms::<true, false, false, false>(
                        warp, upstream, midpoint, branch, w as u32, inverse,
                    )?;
                }
                upstream
            } else {
                branch
            };
            let activation_gradient = work.ffn_activation.ptr();
            self.linear_backward(
                activation_gradient,
                down_gradient,
                a.activated.ptr(),
                (weights.down, step.accumulate),
                (rows, inner, w),
            )?;
            unsafe {
                let rms = if self.silu {
                    kernels::device::Kernels::rms::<true, false, false, true>
                } else if self.milli.is_some() {
                    kernels::device::Kernels::rms::<true, true, true, false>
                } else {
                    kernels::device::Kernels::rms::<true, true, false, false>
                };
                rms(
                    &self.norm,
                    warp,
                    work.preactivation.ptr(),
                    a.preactivation.ptr(),
                    activation_gradient,
                    inner as u32,
                    (inner as f32).recip(),
                )?;
            }
            self.linear_backward(
                matrix_input,
                work.preactivation.ptr(),
                self.ffn_input(),
                (weights.up, step.accumulate),
                (rows, w, inner),
            )?;
            unsafe {
                self.ops
                    .add(elementwise, matrix_input, matrix_input, incoming, count)?;
                if let Some(sum) = &self.attention_norms.sum {
                    self.norm.rms::<true, false, false, false>(
                        warp,
                        midpoint,
                        sum.ptr(),
                        matrix_input,
                        w as u32,
                        inverse,
                    )?;
                } else if self.milli.is_some() {
                    self.copy_plane(midpoint, matrix_input, count)?;
                } else {
                    self.norm.rms::<true, false, false, false>(
                        warp,
                        midpoint,
                        a.midpoint.ptr(),
                        matrix_input,
                        w as u32,
                        inverse,
                    )?;
                }
                let attention_sum_grad = if let Some(scaled) = &self.attention_norms.scaled_write {
                    self.norm.rms::<true, false, false, false>(
                        warp,
                        upstream,
                        scaled.ptr(),
                        midpoint,
                        w as u32,
                        inverse,
                    )?;
                    upstream
                } else {
                    midpoint
                };
                self.norm.residual::<true>(
                    elementwise,
                    branch,
                    attention_sum_grad,
                    attention_sum_grad,
                    self.gains.attention,
                    count,
                )?;
            }
            let attention_gradient = if let Some(write) = &self.attention_norms.write {
                // SAFETY: the saved raw write and both gradient buffers cover every row.
                unsafe {
                    self.norm.rms::<true, false, false, false>(
                        warp,
                        upstream,
                        write.ptr(),
                        branch,
                        w as u32,
                        inverse,
                    )?;
                }
                upstream
            } else {
                branch
            };
            self.linear_backward(
                matrix_input,
                attention_gradient,
                self.attention_context(),
                (weights.output, step.accumulate),
                (rows, w, w),
            )?;
            let context_gradient = if self.attention_norms.context.is_some() {
                // SAFETY: the attention output and both gradients cover the active rows.
                unsafe {
                    self.norm.rms::<true, false, false, false>(
                        warp,
                        upstream,
                        a.attention.output.ptr(),
                        matrix_input,
                        w as u32,
                        inverse,
                    )?;
                }
                upstream
            } else {
                matrix_input
            };
            self.attention.backward(
                &a.attention,
                shape,
                context_gradient,
                work.qkv.ptr(),
                self.position
                    .learns_frequencies()
                    .then(|| (p.grad(p.alpha), level == last)),
                HeadScales {
                    values: p.value(weights.score_scales),
                    gradients: self.parameter_gradient(weights.score_scales, step.accumulate),
                },
            )?;
            self.finish_gradient(weights.score_scales, c.heads, step.accumulate)?;
            self.attention_input_backward(x, weights.qkv, step.accumulate, rows)?;
            if let Some((relative, weights)) = self.relative.as_ref().zip(weights.relative) {
                let dx = relative.backward(
                    self,
                    x,
                    weights,
                    shape,
                    self.attention.content_score_gradient(),
                    step.accumulate,
                )?;
                self.add_gradient(upstream, dx, rows * w)?;
            }
            let skip_gradient = if self.attention_norms.skip {
                // SAFETY: the input and both gradient buffers cover the active rows.
                unsafe {
                    self.norm.rms::<true, false, false, false>(
                        warp, branch, x, midpoint, w as u32, inverse,
                    )?;
                }
                branch
            } else {
                midpoint
            };
            self.add_gradient(upstream, skip_gradient, rows * w)?;
            if let Some(input) = step.input {
                self.add_gradient(self.execution.gradient(input), upstream, rows * w)?;
            }
            if let Some(message) = step.message {
                // SAFETY: upstream and both scratch buffers cover all rows.
                unsafe {
                    self.norm.residual::<true>(
                        elementwise,
                        branch,
                        upstream,
                        upstream,
                        self.gains.depth,
                        count,
                    )?;
                    if self.milli.is_none() {
                        self.norm.rms::<true, false, false, false>(
                            warp,
                            midpoint,
                            self.execution.output(message),
                            branch,
                            w as u32,
                            inverse,
                        )?;
                    }
                }
                let message_gradient = if self.milli.is_some() {
                    branch
                } else {
                    midpoint
                };
                self.add_gradient(self.execution.gradient(message), message_gradient, rows * w)?;
            }
        }
        // SAFETY: input-lookup gradients accumulate into the tied embedding gradient.
        unsafe {
            self.ops.embed_bwd(
                grid(c.vocab * w),
                table_gradient,
                upstream,
                self.inputs.ptr(),
                w as u32,
                c.vocab as u32,
                rows as u32,
            )?;
            if self.milli.is_some() {
                self.norm.rms::<true, false, false, false>(
                    warps(c.vocab),
                    p.gradient.ptr(),
                    p.values.ptr(),
                    table_gradient,
                    w as u32,
                    inverse,
                )?;
            }
            if let Some(absolute) = p.absolute {
                let parameters = c.max_length * w;
                self.norm.position_backward(
                    grid(parameters),
                    p.grad(absolute),
                    upstream,
                    (shape.length * w) as u32,
                    count,
                    parameters as u32,
                )?;
            }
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
        budget: u32,
    ) -> Result<f64> {
        self.update_with_rotary(
            tokens,
            labels,
            batch,
            length,
            (step, budget),
            RotaryContext::<2>::Linear,
        )
    }

    pub fn update_axial<const D: usize>(
        &mut self,
        tokens: &[u32],
        labels: &[u32],
        batch: usize,
        points: &[Point<D>],
        step: u32,
        budget: u32,
    ) -> Result<f64> {
        self.check_axial_mode::<D>()?;
        self.update_with_rotary(
            tokens,
            labels,
            batch,
            points.len(),
            (step, budget),
            RotaryContext::Axial(points),
        )
    }

    fn update_with_rotary<const D: usize>(
        &mut self,
        tokens: &[u32],
        labels: &[u32],
        batch: usize,
        length: usize,
        (step, budget): (u32, u32),
        rotary: RotaryContext<'_, D>,
    ) -> Result<f64> {
        if step == 0 || step > budget {
            return Err("AdamW step must be within the one-based update budget".into());
        }
        let shape = self.forward_batch(tokens, labels, batch, length, rotary)?;
        let loss = self.mean_loss(labels)?;
        if !loss.is_finite() {
            return Err(format!("nonfinite training loss at update {step}").into());
        }
        self.backward(shape)?;
        self.adamw(step, training::rate(step, budget) as f32)?;
        Ok(loss)
    }

    fn adamw(&mut self, step: u32, rate: f32) -> Result<()> {
        if self.adamw_with_profile::<false>(step, rate)? {
            Ok(())
        } else {
            Err(format!("nonfinite frequency gradient at update {step}").into())
        }
    }

    /// Return false before modifying the weights if the frequency gradient is nonfinite.
    fn adamw_with_profile<const FAST: bool>(&mut self, step: u32, rate: f32) -> Result<bool> {
        let alpha = self.frequency_offsets();
        if self.position == Position::LeRope {
            // LeRoPE §3.1 uses a separate clipping group without weight decay.
            let mut buffer = self.parameters.gradient.part_mut(alpha.clone()).unwrap();
            let mut gradient = buffer.read()?;
            let norm = gradient
                .iter()
                .map(|&g| f64::from(g).powi(2))
                .sum::<f64>()
                .sqrt();
            if !norm.is_finite() {
                return Ok(false);
            }
            if norm > 1.0 {
                gradient.iter_mut().for_each(|g| *g /= norm as f32);
                buffer.write(&gradient)?;
            }
        }
        let p = &self.parameters;
        let count = p.values.len();
        let [correction1, correction2] = adamw_corrections::<FAST>(step);
        let update = |range: std::ops::Range<usize>, decay| -> Result<()> {
            // SAFETY: the parameter, gradient and moment slices have equal length.
            unsafe {
                self.norm.adamw::<FAST>(
                    grid(range.len()),
                    p.value(range.start),
                    p.first.at(range.start).unwrap(),
                    p.second.at(range.start).unwrap(),
                    p.grad(range.start),
                    range.len() as u32,
                    rate,
                    decay,
                    correction1,
                    correction2,
                )?;
            }
            Ok(())
        };
        if self.position == Position::Capri {
            update(0..count, training::DECAY)?;
            return Ok(true);
        }
        update(0..alpha.start, training::DECAY)?;
        update(alpha.end..count, training::DECAY)?;
        if self.position == Position::LeRope {
            update(alpha, 0.0)?;
        }
        Ok(true)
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
