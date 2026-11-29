//! The weights of a stack, its optimizer, and the rows of the batch it trains on.
use super::gpu;
use crate::Result;
use crate::batch::{Batch, Scalars};
use crate::data::{BATCH, P};
use kernite_cuda::{Buffer, Cuda, Grid};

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
    moments: Buffer<f32>,
    variances: Buffer<f32>,
    /// Written by the probing update only.
    pub(super) gradients: Buffer<f32>,
    pub(super) rows: Rows,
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
            cuda,
        };
        result.moments.zero()?;
        result.variances.zero()?;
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
                Grid::new(1, gpu::EMBEDDING_THREADS as u32),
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
                batch.count,
                scalars.rate,
                scalars.decay,
                scalars.bc1,
                scalars.bc2root,
            )?;
        }
        Ok(())
    }
}
