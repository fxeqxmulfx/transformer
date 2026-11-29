//! One engine that advances many W32 sweep masks in lock step.
use crate::data::{HALF, P, Row};
use crate::{AdamW, Placement, Result};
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

/// The equations of a batch that look up each word. `entries[offsets[w]..offsets[w + 1]]` are
/// twice the row, plus one where the word is the denominator, in row order.
fn lookups(rows: &[Row]) -> (Vec<u32>, Vec<u32>) {
    let mut words = vec![Vec::new(); P];
    for (row, &[a, b, _]) in (0u32..).zip(rows) {
        words[a as usize].push(2 * row);
        words[b as usize].push(2 * row + 1);
    }
    let mut offsets = vec![0];
    for entries in &words {
        offsets.push(offsets[offsets.len() - 1] + entries.len() as u32);
    }
    (offsets, words.concat())
}

/// The constants of one AdamW update, rounded as `Engine::update` rounds them.
struct Scalars {
    rate: f32,
    decay: f32,
    bc1: f32,
    bc2root: f32,
}

impl Scalars {
    fn new(step: u32, optimizer: AdamW) -> Self {
        assert!(optimizer.embedding_decay == optimizer.weight_decay);
        let rate = optimizer.learning_rate * (f64::from(step) / 10.0).min(1.0);
        Self {
            rate: rate as f32,
            decay: optimizer.weight_decay,
            bc1: (1.0 - 0.9_f64.powi(step as i32)) as f32,
            bc2root: (1.0 - 0.98_f64.powi(step as i32)).sqrt() as f32,
        }
    }
}

/// The equations of one update, for the two training kernels.
struct Batch {
    count: usize,
    tokens: Buffer<u32>,
    offsets: Buffer<u32>,
    entries: Buffer<u32>,
}

impl Batch {
    fn new(cuda: &Cuda, rows: &[Row]) -> Result<Self> {
        // The update takes the rows four at a time.
        assert!(rows.len() <= gpu::TRAIN_ROWS && rows.len().is_multiple_of(4));
        let (offsets, entries) = lookups(rows);
        Ok(Self {
            count: rows.len(),
            tokens: cuda.upload(&pack(rows))?,
            offsets: cuda.upload(&offsets)?,
            entries: cuda.upload(&entries)?,
        })
    }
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
    moments: Buffer<f32>,
    variances: Buffer<f32>,
    unit: Buffer<f32>,
    /// Written by the probing update only.
    gradients: Buffer<f32>,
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
        let mut result = Self {
            kernels: gpu::Kernels::load(&cuda)?,
            slots,
            masks: cuda.upload(&masks)?,
            params: cuda.alloc(slots * gpu::PARAMETERS)?,
            moments: cuda.alloc(slots * gpu::PARAMETERS)?,
            variances: cuda.alloc(slots * gpu::PARAMETERS)?,
            unit: cuda.alloc(slots * P * gpu::W)?,
            gradients: cuda.alloc(if cfg!(test) {
                slots * gpu::PARAMETERS
            } else {
                4
            })?,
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
        };
        result.moments.zero()?;
        result.variances.zero()?;
        Ok(result)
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
    fn train(&self, batch: &Batch) -> Result<()> {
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
                batch.tokens.ptr(),
                batch.count as u32,
            )?;
        }
        Ok(())
    }

    /// Sum the batch that `train` left, and move every parameter by the `step`-th update.
    fn update<const PROBE: bool>(&self, batch: &Batch, scalars: &Scalars) -> Result<()> {
        let grid = Grid::new(self.slots as u32, gpu::UPDATE_THREADS as u32);
        unsafe {
            self.kernels.update::<PROBE>(
                grid,
                self.params.ptr(),
                self.moments.ptr(),
                self.variances.ptr(),
                self.unit.ptr(),
                self.gradients.ptr(),
                self.rows.inputs.ptr(),
                self.rows.hidden.ptr(),
                self.rows.dlogits.ptr(),
                self.rows.dpre.ptr(),
                self.rows.draw.ptr(),
                self.masks.ptr(),
                batch.offsets.ptr(),
                batch.entries.ptr(),
                batch.count as u32,
                scalars.rate,
                scalars.decay,
                scalars.bc1,
                scalars.bc2root,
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
