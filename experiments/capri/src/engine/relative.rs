//! Hidden-state-conditioned relative position bias from Inkling 2 Mini.
//! Source: Inkling2LoopRelativePositionBias (Transformers 046bdb8cc2ce).
mod kernels;

use super::{Batch, Engine, F, P, Result, Shape, grid};
use kernite_cuda::{Cuda, Grid};

pub(super) const CHANNELS: usize = 16;

pub(super) fn extent(shape: Shape) -> usize {
    shape.max_length.min(1024)
}

#[derive(Clone, Copy)]
pub(super) struct Weights {
    pub projection: usize,
    pub scales: usize,
    pub bank: usize,
}

#[derive(Clone, Copy)]
pub(super) struct Scores {
    pub values: P,
    pub extent: u32,
}

pub(super) struct Relative {
    kernels: kernels::device::Kernels,
    projected: F,
    clipped: F,
    scores: F,
    d_scores: F,
    d_clipped: F,
    d_projected: F,
    d_scale_rows: F,
    d_input: F,
    extent: usize,
}

impl Relative {
    pub fn new(cuda: &Cuda, shape: Shape) -> Result<Self> {
        let rows = shape.rows();
        let queries = rows * shape.heads;
        let features = queries * CHANNELS;
        let extent = extent(shape);
        Ok(Self {
            kernels: kernels::device::Kernels::load(cuda)?,
            projected: cuda.alloc(features)?,
            clipped: cuda.alloc(features)?,
            scores: cuda.alloc(queries * extent)?,
            d_scores: cuda.alloc(queries * extent)?,
            d_clipped: cuda.alloc(features)?,
            d_projected: cuda.alloc(features)?,
            d_scale_rows: cuda.alloc(features)?,
            d_input: cuda.alloc(rows * shape.width)?,
            extent,
        })
    }

    pub fn forward(
        &self,
        engine: &Engine,
        input: P,
        weights: Weights,
        batch: Batch,
    ) -> Result<Scores> {
        let c = engine.config;
        let p = &engine.parameters;
        let columns = c.heads * CHANNELS;
        let queries = batch.rows * c.heads;
        engine.mm(
            self.projected.ptr(),
            input,
            p.value(weights.projection),
            (batch.rows, c.width, columns),
        )?;
        // SAFETY: a warp reads one 16-component relative query and its head's scales.
        unsafe {
            self.kernels.clip::<false>(
                Grid::new(queries as u32, 32),
                self.clipped.ptr(),
                self.d_scale_rows.ptr(),
                self.projected.ptr(),
                p.value(weights.scales),
                self.d_clipped.ptr(),
                c.heads as u32,
            )?;
        }
        engine.mm(
            self.scores.ptr(),
            self.clipped.ptr(),
            p.value(weights.bank),
            (queries, CHANNELS, self.extent),
        )?;
        Ok(Scores {
            values: self.scores.ptr(),
            extent: self.extent as u32,
        })
    }

    pub fn backward(
        &self,
        engine: &Engine,
        input: P,
        weights: Weights,
        batch: Batch,
        content_score_gradient: P,
        accumulate: bool,
    ) -> Result<P> {
        let c = engine.config;
        let p = &engine.parameters;
        let columns = c.heads * CHANNELS;
        let queries = batch.rows * c.heads;
        let count = queries * self.extent;
        // SAFETY: the input uses the pinned score layout. The dense output has
        // a slot for each lag, including zero gradients for unavailable lags.
        unsafe {
            self.kernels.score_gradient(
                grid(count),
                self.d_scores.ptr(),
                content_score_gradient,
                batch.length as u32,
                c.heads as u32,
                self.extent as u32,
                (std::f64::consts::LN_2 / c.head_width() as f64) as f32,
                count as u32,
            )?;
        }
        engine.linear_backward(
            self.d_clipped.ptr(),
            self.d_scores.ptr(),
            self.clipped.ptr(),
            (weights.bank, accumulate),
            (queries, CHANNELS, self.extent),
        )?;
        // SAFETY: the feature adjoints have the same shape as the forward features.
        unsafe {
            self.kernels.clip::<true>(
                Grid::new(queries as u32, 32),
                self.d_projected.ptr(),
                self.d_scale_rows.ptr(),
                self.projected.ptr(),
                p.value(weights.scales),
                self.d_clipped.ptr(),
                c.heads as u32,
            )?;
            self.kernels.scale_gradient(
                Grid::new(columns as u32, 32),
                engine.parameter_gradient(weights.scales, accumulate),
                self.d_scale_rows.ptr(),
                batch.rows as u32,
                columns as u32,
            )?;
        }
        engine.finish_gradient(weights.scales, columns, accumulate)?;
        engine.linear_backward(
            self.d_input.ptr(),
            self.d_projected.ptr(),
            input,
            (weights.projection, accumulate),
            (batch.rows, c.width, columns),
        )?;
        Ok(self.d_input.ptr())
    }
}
