//! Many masks of the depth sweep at once, each in a slot of the GPU with its own weights, its own
//! state of AdamW and its own place in the queue of batches. `program` has the kernels, `run` the
//! schedule of slots.
//!
//! The forward pass of a product takes its factors in BF16 on the tensor cores and adds up in FP32;
//! the norms, the residual sums and the loss are in FP32. The backward pass is all in FP32, and
//! takes the factors of the products unrounded.
use crate::activations::Activation;
use crate::adamw_plan::AdamWPlan;
use crate::batch::{Batches, Scalars, pack};
use crate::data::{HALF, P, Row};
use crate::{AdamW, Placement, Result};
use kernite_cuda::{Buffer, Cuda, Grid};

#[cfg(test)]
mod energy_calibration;
mod layout;
#[cfg(test)]
mod plain;
#[cfg(test)]
mod plain_projected;
mod program;
#[cfg(test)]
mod reference;
mod run;
#[cfg(test)]
mod scale_gradient;
#[cfg(test)]
mod tests;
mod width;
pub(crate) use layout::Layout;
pub(crate) use program::kernels as gpu;
pub(crate) use run::{Cases, Shape, TrainingOptions, run};
pub(crate) use width::Width;

/// Columns of the log: updates of a chunk between which the host does not look at the GPU. A slot
/// is refilled after a whole chunk.
pub(crate) const CHUNK: u32 = 100;
/// Blocks of `score` for the equations of a slot.
const PER_SLOT: u32 = HALF.div_ceil(gpu::SCORE_ROWS) as u32;
/// Partial sums that `score` leaves for a slot.
const PARTIALS: u32 = PER_SLOT * gpu::SCORE_WARPS as u32;
/// Equations in the list that `score` reads, with the padding of the last block.
const SCORE_LIST: usize = PER_SLOT as usize * gpu::SCORE_ROWS;

/// The tokens of a list of equations, padded to whole score blocks.
fn padded(rows: &[Row]) -> Vec<u32> {
    let mut packed = pack(rows);
    packed.resize(SCORE_LIST, 0);
    packed
}

#[derive(Clone, Copy)]
pub(crate) enum Update {
    AdamW(AdamWPlan),
    Sgd,
}

impl Update {
    pub(crate) fn stop_at_perfect(self) -> bool {
        match self {
            Self::AdamW(plan) => plan.stop_at_perfect(),
            Self::Sgd => true,
        }
    }
}

/// The batches, update coefficients, and held-out equations on the GPU.
pub(crate) struct Schedule {
    cap: u32,
    update: Update,
    /// AdamW's first-moment update fraction, second-moment decay and its update fraction.
    moments: [f32; 3],
    epsilon: f32,
    embedding_decay: f32,
    batches: Batches,
    /// What each kernel reads by the index of the update.
    counts: Buffer<u32>,
    scalars: Buffer<f32>,
    heldout: Buffer<u32>,
}

impl Schedule {
    pub(crate) fn new(
        cuda: &Cuda,
        batches: &[Vec<Row>],
        heldout: &[Row],
        optimizer: AdamW,
        update: Update,
    ) -> Result<Self> {
        let packed = Batches::new(cuda, batches)?;
        let cap = batches.len() as u32;
        let (scalars, moments, epsilon) = match update {
            Update::AdamW(plan) => {
                let mut scalars = Vec::with_capacity(4 * batches.len());
                for step in 1..=cap {
                    let s = Scalars::with_plan(step, cap, optimizer, plan);
                    scalars.extend([s.rate, s.decay, s.bc1, s.bc2root]);
                }
                let moments = [
                    (1.0 - plan.beta1) as f32,
                    plan.beta2 as f32,
                    (1.0 - plan.beta2) as f32,
                ];
                (scalars, moments, plan.epsilon)
            }
            Update::Sgd => (vec![optimizer.learning_rate as f32], [0.0; 3], 0.0),
        };
        let counts: Vec<u32> = batches.iter().map(|rows| rows.len() as u32).collect();
        Ok(Self {
            cap,
            update,
            moments,
            epsilon,
            embedding_decay: optimizer.embedding_decay,
            counts: cuda.upload(&counts)?,
            scalars: cuda.upload(&scalars)?,
            heldout: cuda.upload(&padded(heldout))?,
            batches: packed,
        })
    }
}

/// The state and the scratch memory of `slots` masks that train a stack of `depth` layers.
pub(crate) struct Stacks {
    pub(crate) cuda: Cuda,
    kernels: gpu::Kernels,
    slots: usize,
    depth: usize,
    layout: Layout,
    /// Floats of the weights of a slot: E, then the matrices.
    length: usize,
    scale: f32,
    channel_mean: f32,
    activation: Activation,
    params: Buffer<f32>,
    moments: Buffer<f32>,
    variances: Buffer<f32>,
    /// The weights of the column of each slot with the most right answers, and that number.
    best: Buffer<f32>,
    best_correct: Buffer<u32>,
    /// A mask of each slot, and the mark of a slot that has finished.
    masks: Buffer<u32>,
    /// Whether a slot has a mask of ReLU, and of SiLU. The pointwise projected layouts have kernels
    /// of each.
    present: [bool; 2],
    /// Updates that a slot had before the chunk, and the slots to score before any update.
    bases: Buffer<u32>,
    fresh: Buffer<u32>,
    /// What the kernels read of the weights: the operand tables, the class keys in BF16, the same
    /// keys and the matrices in FP32, and the matrices in BF16.
    tables: Buffer<f32>,
    keys: Buffer<u32>,
    class_tiles: Buffer<f32>,
    matrix_tiles: Buffer<f32>,
    fragments: Buffer<u32>,
    /// The gradients of the matrices, of the keys, and at the operands of each row of a batch. The
    /// projected layouts have no matrices here: `train_projected` keeps a layer's in `sums`.
    grads: Buffer<f32>,
    dkeys: Buffer<f32>,
    draws: Buffer<f32>,
    /// The activations that the backward pass reads again.
    activations: Buffer<f32>,
    /// The gradient at the rows between two layers of a projected slot, and those of the matrices of
    /// a layer.
    held: Buffer<f32>,
    sums: Buffer<f32>,
    /// What `score` leaves per warp, and the log of the columns of a chunk.
    losses: Buffer<f64>,
    hits: Buffer<u32>,
    log_counts: Buffer<u32>,
    log_totals: Buffer<f64>,
    /// Written by the kernels of a probing update only.
    gradients: Buffer<f32>,
}

impl Stacks {
    /// Room for `slots` masks of a stack of `depth` layers, whose branches are added with `scale`.
    fn new(cuda: Cuda, slots: usize, depth: usize, scale: f32, layout: Layout) -> Result<Self> {
        let kernels = gpu::Kernels::load(&cuda)?;
        let matrices = depth * layout.tiles();
        let length = layout.parameters(depth);
        let log = slots * (CHUNK as usize + 1);
        let mut result = Self {
            kernels,
            slots,
            depth,
            layout,
            length,
            scale,
            channel_mean: Width::FULL.channel_mean(),
            activation: Activation::RELU,
            params: cuda.alloc(slots * length)?,
            moments: cuda.alloc(slots * length)?,
            variances: cuda.alloc(slots * length)?,
            best: cuda.alloc(slots * length)?,
            best_correct: cuda.alloc(slots)?,
            masks: cuda.upload(&vec![gpu::DONE; slots])?,
            present: [false; 2],
            bases: cuda.alloc(slots)?,
            fresh: cuda.alloc(slots)?,
            tables: cuda.alloc(slots * gpu::TABLE)?,
            keys: cuda.alloc(slots * gpu::KEY_WORDS)?,
            class_tiles: cuda.alloc(slots * 128 * gpu::W)?,
            matrix_tiles: cuda.alloc(match layout {
                Layout::Square => slots * matrices * gpu::W * gpu::W,
                _ => 4,
            })?,
            fragments: cuda.alloc(slots * matrices * gpu::LAYER_WORDS)?,
            grads: cuda.alloc(match layout {
                Layout::Square => 2 * slots * length,
                _ => 4,
            })?,
            dkeys: cuda.alloc(2 * slots * P * gpu::W)?,
            draws: cuda.alloc(slots * gpu::BATCH_ROWS * gpu::W)?,
            activations: cuda.alloc(2 * slots * depth * gpu::TRAIN_WARPS * 1024)?,
            held: cuda.alloc(match layout {
                Layout::Square => 4,
                _ => 2 * slots * gpu::TRAIN_WARPS * 1024,
            })?,
            sums: cuda.alloc(match layout {
                Layout::Square => 4,
                _ => slots * layout.tiles() * gpu::W * gpu::W,
            })?,
            losses: cuda.alloc(slots * PARTIALS as usize)?,
            hits: cuda.alloc(slots * PARTIALS as usize)?,
            log_counts: cuda.alloc(log)?,
            log_totals: cuda.alloc(log)?,
            gradients: cuda.alloc(if cfg!(test) { slots * length } else { 4 })?,
            cuda,
        };
        for buffer in [
            &mut result.moments,
            &mut result.variances,
            &mut result.best,
            &mut result.grads,
            &mut result.draws,
            &mut result.dkeys,
        ] {
            buffer.zero()?;
        }
        result.keys.zero()?;
        result.class_tiles.zero()?;
        result.best_correct.zero()?;
        result.bases.zero()?;
        result.fresh.zero()?;
        Ok(result)
    }

    /// Floats of the weights of a slot.
    pub(crate) fn length(&self) -> usize {
        self.length
    }

    /// Bytes of the weights of a slot.
    fn stride(&self) -> u32 {
        (4 * self.length()) as u32
    }

    /// Give a slot a mask's weights, before any update.
    fn restart(&mut self, slot: usize, initial: &[f32]) -> Result<()> {
        assert_eq!(initial.len(), self.length);
        let range = slot * self.length..(slot + 1) * self.length;
        let zeros = vec![0.0; self.length];
        self.params
            .part_mut(range.clone())
            .unwrap()
            .write(initial)?;
        self.moments
            .part_mut(range.clone())
            .unwrap()
            .write(&zeros)?;
        self.variances
            .part_mut(range)
            .unwrap()
            .write(&zeros)
            .map_err(Into::into)
    }

    /// The weights of the slot's best column.
    pub(crate) fn best(&self, slot: usize) -> Result<Vec<f32>> {
        let range = slot * self.length..(slot + 1) * self.length;
        Ok(self.best.part(range).unwrap().read()?)
    }

    /// Put the mask of each slot, the updates it has had, and whether it is to be scored before
    /// its first.
    fn begin(&mut self, masks: &[u32], bases: &[u32], fresh: &[u32]) -> Result<()> {
        self.present = [false, true].map(|silu| {
            masks.iter().any(|&mask| {
                mask & gpu::DONE == 0 && (mask & u32::from(Placement::SILU) != 0) == silu
            })
        });
        self.masks.write(masks)?;
        self.bases.write(bases)?;
        self.fresh.write(fresh)?;
        Ok(())
    }

    /// The operand tables and keys, and the weights of the layers, from the parameters.
    fn refresh(&self) -> Result<()> {
        self.refresh_words()?;
        let matrices = (self.depth * self.layout.tiles()) as u32;
        let grid = Grid::new(self.slots as u32 * matrices, 128);
        unsafe {
            match self.layout {
                Layout::Square => {
                    self.kernels.weights(
                        grid,
                        self.fragments.ptr(),
                        self.params.ptr(),
                        self.stride(),
                        matrices,
                    )?;
                    self.kernels.tiles(
                        grid,
                        self.matrix_tiles.ptr(),
                        self.params.ptr(),
                        self.stride(),
                        matrices,
                    )?;
                }
                _ => self.kernels.tile_fragments(
                    grid,
                    self.fragments.ptr(),
                    self.params.ptr(),
                    self.stride(),
                    matrices,
                )?,
            }
        }
        Ok(())
    }

    /// The operand tables and keys.
    fn refresh_words(&self) -> Result<()> {
        unsafe {
            self.kernels.tables(
                Grid::new(self.slots as u32, P as u32),
                self.tables.ptr(),
                self.keys.ptr(),
                self.class_tiles.ptr(),
                self.params.ptr(),
                self.masks.ptr(),
                self.stride(),
                self.channel_mean,
            )?;
        }
        Ok(())
    }

    /// Train a column of each slot, and bring what the kernels read of the weights up to date.
    /// A probing step also writes the gradients.
    fn step<const PROBE: bool>(&self, schedule: &Schedule, column: u32) -> Result<()> {
        match self.layout {
            Layout::Square => {
                self.train(schedule, column)?;
                self.update::<PROBE>(schedule, column)?;
                self.refresh()
            }
            _ => {
                self.train_projected::<PROBE>(schedule, column)?;
                self.update_words::<PROBE, false>(schedule, column)?;
                self.refresh_words()
            }
        }
    }

    /// Forward, and then backward and AdamW of the projected matrices for the batches of this
    /// column. They are two kernels, which hand the rows and their gradients over in global memory.
    fn train_projected<const PROBE: bool>(&self, schedule: &Schedule, column: u32) -> Result<()> {
        self.projected_half::<false, 1>(schedule, column)?;
        self.projected_half::<PROBE, 2>(schedule, column)
    }

    /// One of the two kernels, with the instances of the activations that the slots have.
    fn projected_half<const PROBE: bool, const PHASE: u32>(
        &self,
        schedule: &Schedule,
        column: u32,
    ) -> Result<()> {
        match self.layout {
            Layout::Square => unreachable!(),
            Layout::Projected32 => self.pointwise_phase::<PROBE, PHASE, 1>(schedule, column),
            Layout::Projected64 => self.pointwise_phase::<PROBE, PHASE, 2>(schedule, column),
            Layout::Projected128 => self.pointwise_phase::<PROBE, PHASE, 4>(schedule, column),
            Layout::SwiGlu96 => {
                self.projected_phase::<PROBE, PHASE, true, 2, 3>(schedule, column)
            }
        }
    }

    fn pointwise_phase<const PROBE: bool, const PHASE: u32, const H: usize>(
        &self,
        schedule: &Schedule,
        column: u32,
    ) -> Result<()> {
        if self.present[0] {
            self.projected_phase::<PROBE, PHASE, false, 1, H>(schedule, column)?;
        }
        if self.present[1] {
            self.projected_phase::<PROBE, PHASE, true, 1, H>(schedule, column)?;
        }
        Ok(())
    }

    fn projected_phase<
        const PROBE: bool,
        const PHASE: u32,
        const SILU: bool,
        const UPS: usize,
        const H: usize,
    >(
        &self,
        schedule: &Schedule,
        column: u32,
    ) -> Result<()> {
        if !matches!(schedule.update, Update::AdamW(_)) {
            return Err("the projected layout trains with AdamW".into());
        }
        let grid = Grid::new(self.slots as u32, gpu::TRAIN_THREADS as u32)
            .with_shared((gpu::LAYER_AT + 4 * gpu::W * gpu::W * ((UPS + 1) * H).min(8)) as u32);
        let [first_mix, beta2, second_mix] = schedule.moments;
        unsafe {
            self.kernels.train_projected::<PROBE, PHASE, SILU, UPS, H>(
                grid,
                self.params.ptr(),
                self.moments.ptr(),
                self.variances.ptr(),
                self.fragments.ptr(),
                self.gradients.ptr(),
                self.dkeys.ptr(),
                self.draws.ptr(),
                self.activations.ptr(),
                self.held.ptr(),
                self.sums.ptr(),
                self.tables.ptr(),
                self.keys.ptr(),
                self.class_tiles.ptr(),
                self.masks.ptr(),
                schedule.batches.at(0).tokens,
                self.bases.ptr(),
                schedule.counts.ptr(),
                schedule.scalars.ptr(),
                self.stride(),
                self.depth as u32,
                column,
                schedule.cap,
                self.scale,
                self.channel_mean,
                first_mix,
                beta2,
                second_mix,
                schedule.epsilon,
            )?;
        }
        Ok(())
    }

    /// Forward and backward of the batches that the slots take in this column.
    fn train(&self, schedule: &Schedule, column: u32) -> Result<()> {
        let grid = Grid::new(2 * self.slots as u32, gpu::TRAIN_THREADS as u32)
            .with_shared(gpu::TRAIN_SHARED as u32);
        unsafe {
            self.kernels.train(
                grid,
                self.grads.ptr(),
                self.dkeys.ptr(),
                self.draws.ptr(),
                self.activations.ptr(),
                self.tables.ptr(),
                self.keys.ptr(),
                self.fragments.ptr(),
                self.matrix_tiles.ptr(),
                self.class_tiles.ptr(),
                self.masks.ptr(),
                schedule.batches.at(0).tokens,
                self.bases.ptr(),
                schedule.counts.ptr(),
                self.stride(),
                self.depth as u32,
                column,
                schedule.cap,
                self.scale,
                self.activation.0,
                self.channel_mean,
            )?;
        }
        Ok(())
    }

    /// Update every weight from the gradients that `train` left.
    fn update<const PROBE: bool>(&self, schedule: &Schedule, column: u32) -> Result<()> {
        match schedule.update {
            Update::AdamW(_) => self.apply_update::<PROBE, false>(schedule, column),
            Update::Sgd => self.apply_update::<PROBE, true>(schedule, column),
        }
    }

    /// Update the words of E from the gradients at the keys and the operands.
    fn update_words<const PROBE: bool, const SGD: bool>(
        &self,
        schedule: &Schedule,
        column: u32,
    ) -> Result<()> {
        let first = schedule.batches.at(0);
        let [first_mix, beta2, second_mix] = schedule.moments;
        unsafe {
            self.kernels.update_words::<PROBE, SGD>(
                Grid::new(self.slots as u32, P as u32),
                self.params.ptr(),
                self.moments.ptr(),
                self.variances.ptr(),
                self.gradients.ptr(),
                self.dkeys.ptr(),
                self.draws.ptr(),
                self.masks.ptr(),
                self.bases.ptr(),
                schedule.counts.ptr(),
                schedule.scalars.ptr(),
                first.offsets,
                first.entries,
                self.stride(),
                column,
                schedule.cap,
                first_mix,
                beta2,
                second_mix,
                schedule.epsilon,
                schedule.embedding_decay,
                self.channel_mean,
            )?;
        }
        Ok(())
    }

    fn apply_update<const PROBE: bool, const SGD: bool>(
        &self,
        schedule: &Schedule,
        column: u32,
    ) -> Result<()> {
        self.update_words::<PROBE, SGD>(schedule, column)?;
        let matrices = self.depth as u32;
        let [first_mix, beta2, second_mix] = schedule.moments;
        unsafe {
            self.kernels.update_matrices::<PROBE, SGD>(
                Grid::new(self.slots as u32 * matrices, 128),
                self.params.ptr(),
                self.moments.ptr(),
                self.variances.ptr(),
                self.gradients.ptr(),
                self.grads.ptr(),
                self.masks.ptr(),
                self.bases.ptr(),
                schedule.counts.ptr(),
                schedule.scalars.ptr(),
                self.stride(),
                matrices,
                column,
                schedule.cap,
                first_mix,
                beta2,
                second_mix,
                schedule.epsilon,
            )?;
        }
        Ok(())
    }

    /// Score the held-out equations, a column of each slot, or with `init` the slots that are
    /// fresh before their first update.
    fn score(&self, schedule: &Schedule, column: u32, init: bool) -> Result<()> {
        match self.layout {
            Layout::Square => self.score_layout::<false, 1, 0>(schedule, column, init),
            Layout::Projected32 => self.score_pointwise::<1>(schedule, column, init),
            Layout::Projected64 => self.score_pointwise::<2>(schedule, column, init),
            Layout::Projected128 => self.score_pointwise::<4>(schedule, column, init),
            Layout::SwiGlu96 => self.score_layout::<true, 2, 3>(schedule, column, init),
        }
    }

    fn score_pointwise<const H: usize>(
        &self,
        schedule: &Schedule,
        column: u32,
        init: bool,
    ) -> Result<()> {
        if self.present[0] {
            self.score_layout::<false, 1, H>(schedule, column, init)?;
        }
        if self.present[1] {
            self.score_layout::<true, 1, H>(schedule, column, init)?;
        }
        Ok(())
    }

    fn score_layout<const SILU: bool, const UPS: usize, const H: usize>(
        &self,
        schedule: &Schedule,
        column: u32,
        init: bool,
    ) -> Result<()> {
        let grid = Grid::new(self.slots as u32 * PER_SLOT, gpu::SCORE_ROWS as u32);
        // The probing pointers are not read by the instances that score runs do.
        let none = kernite_cuda::Ptr::new(0);
        unsafe {
            self.kernels.score::<false, SILU, UPS, H>(
                grid,
                self.losses.ptr(),
                self.hits.ptr(),
                none,
                kernite_cuda::Ptr::new(0),
                self.tables.ptr(),
                self.keys.ptr(),
                self.fragments.ptr(),
                self.masks.ptr(),
                self.bases.ptr(),
                schedule.heldout.ptr(),
                HALF as u32,
                self.depth as u32,
                PER_SLOT,
                column,
                schedule.cap,
                self.layout.score_every(),
                u32::from(init),
                self.scale,
                self.activation.0,
                self.channel_mean,
            )?;
        }
        Ok(())
    }

    /// Close a column of the log.
    fn finish(&self, column: u32, schedule: &Schedule, init: bool) -> Result<()> {
        unsafe {
            self.kernels.finish(
                Grid::new(self.slots as u32, 128),
                self.log_counts.ptr(),
                self.log_totals.ptr(),
                self.best.ptr(),
                self.best_correct.ptr(),
                self.params.ptr(),
                self.masks.ptr(),
                self.losses.ptr(),
                self.hits.ptr(),
                self.bases.ptr(),
                self.fresh.ptr(),
                CHUNK + 1,
                column,
                schedule.cap,
                self.layout.score_every(),
                u32::from(schedule.update.stop_at_perfect()),
                u32::from(init),
                PARTIALS,
                HALF as u32,
                self.stride(),
                self.length as u32,
            )?;
        }
        Ok(())
    }
}

/// What the stacks scored in each column of a chunk, and before their first update in the last.
struct Log {
    counts: Vec<u32>,
    totals: Vec<f64>,
    columns: usize,
}

impl Log {
    /// Right answers and the mean loss of a slot.
    fn get(&self, slot: usize, column: usize) -> (usize, f64) {
        let at = slot * self.columns + column;
        (self.counts[at] as usize, self.totals[at] / HALF as f64)
    }
}

impl Stacks {
    fn read_log(&self, slots: usize) -> Result<Log> {
        let columns = CHUNK as usize + 1;
        Ok(Log {
            counts: self.log_counts.part(..slots * columns).unwrap().read()?,
            totals: self.log_totals.part(..slots * columns).unwrap().read()?,
            columns,
        })
    }
}

/// The masks of a queue, in the order that their slots take them.
pub(crate) type Pending = std::collections::VecDeque<Placement>;
