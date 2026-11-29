//! One engine that advances many W32 sweep masks in lock step.
use crate::data::{HALF, P, Row};
use crate::{AdamW, Placement, Result};
use kernite_cuda::{Buffer, Cuda, Grid, Ptr};

#[cfg(test)]
mod plain;
mod program;
mod run;
#[cfg(test)]
mod tests;
use program::kernels as gpu;
pub use run::{CHUNK, Trainer};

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

/// The batches of consecutive updates, for the two training kernels.
struct Batches {
    counts: Vec<u32>,
    tokens: Buffer<u32>,
    offsets: Buffer<u32>,
    entries: Buffer<u32>,
}

/// One of them.
#[derive(Clone, Copy)]
struct Batch {
    count: u32,
    tokens: Ptr<u32>,
    offsets: Ptr<u32>,
    entries: Ptr<u32>,
}

impl Batches {
    fn new(cuda: &Cuda, batches: &[Vec<Row>]) -> Result<Self> {
        let mut counts = Vec::new();
        let (mut tokens, mut offsets, mut entries) = (Vec::new(), Vec::new(), Vec::new());
        for (index, rows) in batches.iter().enumerate() {
            // The update takes the rows four at a time.
            assert!(rows.len() <= gpu::TRAIN_ROWS && rows.len().is_multiple_of(4));
            counts.push(rows.len() as u32);
            tokens.extend(pack(rows));
            tokens.resize((index + 1) * gpu::TRAIN_ROWS, 0);
            let (bounds, list) = lookups(rows);
            offsets.extend(bounds);
            entries.extend(list);
            entries.resize((index + 1) * 2 * gpu::TRAIN_ROWS, 0);
        }
        Ok(Self {
            counts,
            tokens: cuda.upload(&tokens)?,
            offsets: cuda.upload(&offsets)?,
            entries: cuda.upload(&entries)?,
        })
    }

    fn at(&self, index: usize) -> Batch {
        Batch {
            count: self.counts[index],
            tokens: self.tokens.at(index * gpu::TRAIN_ROWS).unwrap(),
            offsets: self.offsets.at(index * (P + 1)).unwrap(),
            entries: self.entries.at(index * 2 * gpu::TRAIN_ROWS).unwrap(),
        }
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
    capacity: usize,
    /// Masks in use, at most the capacity.
    slots: usize,
    masks: Buffer<u32>,
    /// The masks, with a mark on those that have finished.
    live: Buffer<u32>,
    params: Buffer<f32>,
    moments: Buffer<f32>,
    variances: Buffer<f32>,
    unit: Buffer<f32>,
    /// Weights of the update with the most right answers, and one more than that number.
    best: Buffer<f32>,
    peaks: Buffer<u32>,
    /// Written by the probing update only.
    gradients: Buffer<f32>,
    rows: Rows,
    losses: Buffer<f32>,
    hits: Buffer<u32>,
    /// What `finish` logs: `CHUNK` updates of every slot.
    totals: Buffer<f64>,
    counts: Buffer<u32>,
}

impl Cohort {
    /// Room for the masks, whose weights are to be written.
    pub fn new(masks: &[Placement]) -> Result<Self> {
        let cuda = Cuda::new()?;
        let slots = masks.len();
        let list: Vec<_> = masks.iter().map(|mask| u32::from(mask.0)).collect();
        let channels = || cuda.alloc(slots * gpu::TRAIN_ROWS * gpu::W);
        let weights = || cuda.alloc(slots * gpu::PARAMETERS);
        let mut result = Self {
            kernels: gpu::Kernels::load(&cuda)?,
            capacity: slots,
            slots,
            masks: cuda.upload(&list)?,
            live: cuda.upload(&list)?,
            params: weights()?,
            moments: weights()?,
            variances: weights()?,
            unit: cuda.alloc(slots * P * gpu::W)?,
            best: weights()?,
            peaks: cuda.alloc(slots)?,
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
            totals: cuda.alloc(slots * CHUNK as usize)?,
            counts: cuda.alloc(slots * CHUNK as usize)?,
            cuda,
        };
        result.moments.zero()?;
        result.variances.zero()?;
        result.peaks.zero()?;
        result.hits.zero()?;
        Ok(result)
    }

    /// Put masks into the first slots, all with the same weights and before any update.
    fn restart(&mut self, masks: &[Placement], initial: &[f32]) -> Result<()> {
        assert!(masks.len() <= self.capacity);
        self.slots = masks.len();
        let list: Vec<_> = masks.iter().map(|mask| u32::from(mask.0)).collect();
        for buffer in [&mut self.masks, &mut self.live] {
            buffer.part_mut(..masks.len()).unwrap().write(&list)?;
        }
        let weights = self.params.part_mut(..masks.len() * gpu::PARAMETERS);
        weights.unwrap().write(&initial.repeat(masks.len()))?;
        self.moments.zero()?;
        self.variances.zero()?;
        self.peaks.zero()?;
        self.hits.zero()?;
        self.unit()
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
    fn train(&self, batch: Batch) -> Result<()> {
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
                self.live.ptr(),
                batch.tokens,
                batch.count,
            )?;
        }
        Ok(())
    }

    /// Sum the batch that `train` left, and move every parameter by the update of `scalars`.
    fn update<const PROBE: bool>(&self, batch: Batch, scalars: &Scalars) -> Result<()> {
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
                self.live.ptr(),
                batch.offsets,
                batch.entries,
                batch.count,
                scalars.rate,
                scalars.decay,
                scalars.bc1,
                scalars.bc2root,
            )?;
        }
        Ok(())
    }

    /// Losses and the number of right answers of a list, for the slots whose `masks` are live.
    fn score(&self, masks: &Buffer<u32>, tokens: &Buffer<u32>, count: usize) -> Result<()> {
        let grid = Grid::new(self.slots as u32, gpu::SCORE_THREADS as u32)
            .with_shared((gpu::SCORE_WARPS * gpu::EXCHANGE) as u32);
        unsafe {
            self.kernels.score(
                grid,
                self.losses.ptr(),
                self.hits.ptr(),
                self.params.ptr(),
                self.unit.ptr(),
                masks.ptr(),
                tokens.ptr(),
                count as u32,
                PADDED as u32,
            )?;
        }
        Ok(())
    }

    /// Log what `score` left as a column, and keep the weights that have the most right answers.
    fn finish(&self, count: usize, column: u32) -> Result<()> {
        // The losses are added four at a time.
        assert!(count.is_multiple_of(4));
        unsafe {
            self.kernels.finish(
                Grid::new(self.slots as u32, gpu::FINISH_THREADS as u32),
                self.totals.ptr(),
                self.counts.ptr(),
                self.best.ptr(),
                self.peaks.ptr(),
                self.live.ptr(),
                self.hits.ptr(),
                self.losses.ptr(),
                self.params.ptr(),
                count as u32,
                PADDED as u32,
                column,
                CHUNK,
            )?;
        }
        Ok(())
    }
}
