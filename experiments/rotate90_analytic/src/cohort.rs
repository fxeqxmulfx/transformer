//! One engine that advances many W32 sweep masks in lock step.
use crate::data::{HALF, P, Row};
use crate::{Placement, Result};
use kernite_cuda::{Buffer, Cuda, Grid};

#[cfg(test)]
mod plain;
mod program;
#[cfg(test)]
mod tests;
use program::kernels as gpu;

/// Rows of a padded list of equations: whole chunks of 32.
const PADDED: usize = HALF.next_multiple_of(32);

/// Equations as `a | b << 8 | target << 16`, padded to whole chunks of 32.
fn pack(rows: &[Row]) -> Vec<u32> {
    let mut packed: Vec<_> = rows.iter().map(|&[a, b, q]| a | b << 8 | q << 16).collect();
    packed.resize(rows.len().next_multiple_of(32), 0);
    packed
}

/// The rows of the current batch, for every slot.
struct Rows {
    /// What the hidden matrix multiplies, and what the readout multiplies.
    inputs: Buffer<f32>,
    hidden: Buffer<f32>,
    /// Gradients of the scores, of the preactivation and of the sum of the operands.
    dlogits: Buffer<f32>,
    dpre: Buffer<f32>,
    draw: Buffer<f32>,
    /// The preactivation itself, which the backward pass reads again.
    spill: Buffer<f32>,
}

pub struct Cohort {
    pub cuda: Cuda,
    kernels: gpu::Kernels,
    slots: usize,
    masks: Buffer<u32>,
    params: Buffer<f32>,
    unit: Buffer<f32>,
    rows: Rows,
    losses: Buffer<f32>,
    hits: Buffer<u32>,
}

impl Cohort {
    pub fn new(masks: &[Placement]) -> Result<Self> {
        let cuda = Cuda::new()?;
        let slots = masks.len();
        let masks: Vec<_> = masks.iter().map(|mask| u32::from(mask.0)).collect();
        let channels = || cuda.alloc(slots * gpu::TRAIN_ROWS * gpu::W);
        Ok(Self {
            kernels: gpu::Kernels::load(&cuda)?,
            slots,
            masks: cuda.upload(&masks)?,
            params: cuda.alloc(slots * gpu::PARAMETERS)?,
            unit: cuda.alloc(slots * P * gpu::W)?,
            rows: Rows {
                inputs: channels()?,
                hidden: channels()?,
                dlogits: cuda.alloc(slots * gpu::TRAIN_ROWS * gpu::CLASS_ROW)?,
                dpre: channels()?,
                draw: channels()?,
                spill: channels()?,
            },
            losses: cuda.alloc(slots * PADDED)?,
            hits: cuda.alloc(slots)?,
            cuda,
        })
    }

    fn unit(&self) -> Result<()> {
        unsafe {
            self.kernels.unit(
                Grid::new(self.slots as u32, P as u32),
                self.unit.ptr(),
                self.params.ptr(),
            )?;
        }
        Ok(())
    }

    /// Forward and backward over the rows of a batch, without the sums over rows.
    fn train(&self, tokens: &Buffer<u32>, count: usize) -> Result<()> {
        let grid = Grid::new(self.slots as u32, gpu::TRAIN_THREADS as u32)
            .with_shared(gpu::TRAIN_SHARED as u32);
        unsafe {
            self.kernels.train(
                grid,
                self.rows.inputs.ptr(),
                self.rows.hidden.ptr(),
                self.rows.dlogits.ptr(),
                self.rows.dpre.ptr(),
                self.rows.draw.ptr(),
                self.rows.spill.ptr(),
                self.params.ptr(),
                self.unit.ptr(),
                self.masks.ptr(),
                tokens.ptr(),
                count as u32,
            )?;
        }
        Ok(())
    }

    fn score(&self, tokens: &Buffer<u32>, count: usize) -> Result<()> {
        let grid = Grid::new(self.slots as u32, gpu::SCORE_THREADS as u32)
            .with_shared((gpu::SCORE_WARPS * gpu::EXCHANGE) as u32);
        unsafe {
            self.kernels.score(
                grid,
                self.losses.ptr(),
                self.hits.ptr(),
                self.params.ptr(),
                self.unit.ptr(),
                self.masks.ptr(),
                tokens.ptr(),
                count as u32,
                PADDED as u32,
            )?;
        }
        Ok(())
    }
}
