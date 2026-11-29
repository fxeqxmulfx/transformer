//! The weights of a stack, its optimizer, what a batch leaves for the sums over its rows, and
//! what the updates scored.
use super::{gpu, launch_score, mean};
use crate::Result;
use crate::batch::{Batch, Scalars};
use crate::data::{BATCH, HALF, P};
use kernite_cuda::{Buffer, Cuda, Grid};

/// Updates whose launches are queued before the host reads what they scored.
pub(crate) const CHUNK: u32 = 100;

pub(crate) struct Stack {
    pub(crate) cuda: Cuda,
    kernels: gpu::Kernels,
    depth: usize,
    scale: f32,
    /// E, then the layers' matrices, each row by row.
    pub(crate) params: Buffer<f32>,
    /// A transposed copy of every matrix.
    transposed: Buffer<f32>,
    /// E by channel and then class.
    pub(super) classes: Buffer<f32>,
    pub(super) moments: Buffer<f32>,
    pub(super) variances: Buffer<f32>,
    /// Written by the probing update only.
    pub(super) gradients: Buffer<f32>,
    pub(super) rows: Rows,
    /// Losses of the rows that `score` read, and the right answers among them.
    pub(super) losses: Buffer<f32>,
    pub(super) hits: Buffer<u32>,
    /// What `finish` logs: for each update of a chunk, the sum of the losses and the right answers.
    pub(super) totals: Buffer<f64>,
    pub(super) counts: Buffer<u32>,
    /// Nonzero once an update has scored every equation or a loss that is not finite. Later
    /// updates are skipped.
    pub(super) done: Buffer<u32>,
}

/// What the backward pass of a batch leaves for the sums over its rows, for every layer and for
/// 512 rows.
pub(super) struct Rows {
    /// The normalized input of each layer.
    pub(super) normals: Buffer<f32>,
    /// Its reciprocal RMS and the signs of the preactivation, in pairs.
    pub(super) marks: Buffer<u32>,
    /// The gradient of each preactivation.
    pub(super) dpres: Buffer<f32>,
    /// The normalized output of the last layer, the gradient of the scores and the gradient of
    /// the sum of the operands.
    pub(super) hidden: Buffer<f32>,
    pub(super) dlogits: Buffer<f32>,
    pub(super) draw: Buffer<f32>,
}

impl Stack {
    /// A stack of a depth with weights `E, A_0, ..., A_{depth - 1}`, before any update.
    pub(crate) fn new(cuda: Cuda, scale: f32, params: &[f32]) -> Result<Self> {
        let depth = (params.len() - gpu::E) / (gpu::W * gpu::W);
        assert_eq!(params.len(), gpu::E + depth * gpu::W * gpu::W);
        let mut transposed = vec![0.0; params.len() - gpu::E];
        let (matrices, _) = params[gpu::E..].as_chunks::<{ gpu::W * gpu::W }>();
        let (copies, _) = transposed.as_chunks_mut::<{ gpu::W * gpu::W }>();
        for (matrix, into) in matrices.iter().zip(copies) {
            for k in 0..gpu::W {
                for j in 0..gpu::W {
                    into[j * gpu::W + k] = matrix[k * gpu::W + j];
                }
            }
        }
        let mut classes = vec![0.0; gpu::CLASS_STRIDE * gpu::W];
        for word in 0..P {
            for channel in 0..gpu::W {
                classes[channel * gpu::CLASS_STRIDE + word] = params[word * gpu::W + channel];
            }
        }
        let mut result = Self {
            kernels: gpu::Kernels::load(&cuda)?,
            depth,
            scale,
            params: cuda.upload(params)?,
            transposed: cuda.upload(&transposed)?,
            classes: cuda.upload(&classes)?,
            moments: cuda.alloc(params.len())?,
            variances: cuda.alloc(params.len())?,
            gradients: cuda.alloc(if cfg!(test) { params.len() } else { 4 })?,
            rows: Rows {
                normals: cuda.alloc(depth * BATCH * gpu::W)?,
                marks: cuda.alloc(depth * BATCH * 2)?,
                dpres: cuda.alloc(depth * BATCH * gpu::W)?,
                hidden: cuda.alloc(BATCH * gpu::W)?,
                dlogits: cuda.alloc(BATCH * gpu::CLASS_ROW)?,
                draw: cuda.alloc(BATCH * gpu::W)?,
            },
            losses: cuda.alloc(HALF.next_multiple_of(32))?,
            hits: cuda.alloc(1)?,
            totals: cuda.alloc(CHUNK as usize)?,
            counts: cuda.alloc(CHUNK as usize)?,
            done: cuda.alloc(1)?,
            cuda,
        };
        result.moments.zero()?;
        result.variances.zero()?;
        result.hits.zero()?;
        result.done.zero()?;
        Ok(result)
    }

    /// Forward and backward over the rows of a batch, without the sums over rows.
    pub(super) fn train(&self, batch: Batch) -> Result<()> {
        let grid = Grid::new(batch.count.div_ceil(32), 32);
        unsafe {
            self.kernels.train(
                grid,
                self.rows.normals.ptr(),
                self.rows.marks.ptr(),
                self.rows.dpres.ptr(),
                self.rows.hidden.ptr(),
                self.rows.dlogits.ptr(),
                self.rows.draw.ptr(),
                self.params.ptr(),
                self.transposed.ptr(),
                self.classes.ptr(),
                batch.tokens,
                batch.count,
                self.depth as u32,
                self.scale,
            )?;
        }
        Ok(())
    }

    /// Sum the batch that `train` left, and move every weight by the update of `scalars`.
    pub(super) fn update<const PROBE: bool>(&self, batch: Batch, scalars: &Scalars) -> Result<()> {
        unsafe {
            self.kernels.update_embedding::<PROBE>(
                Grid::new(gpu::EMBEDDING_BLOCKS as u32, gpu::EMBEDDING_THREADS as u32),
                self.params.ptr(),
                self.classes.ptr(),
                self.moments.ptr(),
                self.variances.ptr(),
                self.gradients.ptr(),
                self.rows.hidden.ptr(),
                self.rows.dlogits.ptr(),
                self.rows.draw.ptr(),
                batch.offsets,
                batch.entries,
                self.done.ptr(),
                batch.count,
                scalars.rate,
                scalars.decay,
                scalars.bc1,
                scalars.bc2root,
            )?;
            self.kernels.update_matrices::<PROBE>(
                Grid::new(self.depth as u32, gpu::MATRIX_THREADS as u32),
                self.params.ptr(),
                self.transposed.ptr(),
                self.moments.ptr(),
                self.variances.ptr(),
                self.gradients.ptr(),
                self.rows.normals.ptr(),
                self.rows.dpres.ptr(),
                self.done.ptr(),
                batch.count,
                scalars.rate,
                scalars.decay,
                scalars.bc1,
                scalars.bc2root,
            )?;
        }
        Ok(())
    }

    /// Losses and right answers of the first `count` of `tokens`, which are padded.
    pub(super) fn score(&self, tokens: &Buffer<u32>, count: usize) -> Result<()> {
        launch_score(
            &self.kernels,
            (&self.losses, &self.hits),
            (&self.params, &self.classes),
            (tokens, count),
            (self.depth as u32, self.scale),
        )
    }

    /// Log what `score` left as a column, and stop later updates if the run is done.
    pub(super) fn finish(&self, count: usize, column: u32) -> Result<()> {
        // The losses are added four at a time.
        assert!(count.is_multiple_of(4) && column < CHUNK);
        unsafe {
            self.kernels.finish(
                Grid::new(1, gpu::FINISH_THREADS as u32),
                self.totals.ptr(),
                self.counts.ptr(),
                self.done.ptr(),
                self.hits.ptr(),
                self.losses.ptr(),
                count as u32,
                column,
            )?;
        }
        Ok(())
    }

    /// The right answers and the sum of the losses of the first updates of a chunk, once they
    /// have finished.
    pub(super) fn log(&self, updates: usize) -> Result<(Vec<u32>, Vec<f64>)> {
        let counts = self.counts.part(..updates).unwrap().read()?;
        let totals = self.totals.part(..updates).unwrap().read()?;
        Ok((counts, totals))
    }

    /// Right answers and mean loss of the first `count` of `tokens`. No update may be running.
    pub(super) fn evaluate(&mut self, tokens: &Buffer<u32>, count: usize) -> Result<(usize, f64)> {
        self.hits.zero()?;
        self.score(tokens, count)?;
        let correct = self.hits.read()?[0] as usize;
        let mean = mean(&self.losses.part(..count).unwrap().read()?);
        self.hits.zero()?;
        if !mean.is_finite() {
            return Err("nonfinite evaluation loss".into());
        }
        Ok((correct, mean))
    }
}
