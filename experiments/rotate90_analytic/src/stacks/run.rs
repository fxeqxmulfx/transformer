//! The schedule of slots. A mask trains in one slot from its first update to its last, and when it
//! stops, the next mask of the queue takes the slot: no slot is without work while the queue has
//! masks.
use super::{CHUNK, Layout, Pending, Schedule, Stacks, Update, Width, gpu};
use crate::activations::Activation;
use crate::adamw_plan::AdamWPlan;
use crate::data::{HALF, P, Row, Sampler, Split};
use crate::initialization::Initialization;
use crate::{AdamW, Placement, Result};
use kernite_cuda::{Cuda, Event, Timed};

/// Bytes of GPU memory that the slots may take.
const BUDGET: usize = 2_400_000_000;

/// What the queue is told of the masks as they train.
pub(crate) trait Cases {
    /// Whether a completed case needs its best weights on the host.
    fn save_checkpoints(&self) -> bool {
        true
    }

    /// A step of a mask whose loss is finite, in the order of its steps. `seconds` is since the
    /// first chunk of the mask.
    fn observe(
        &mut self,
        mask: Placement,
        step: u32,
        correct: usize,
        loss: f64,
        seconds: f64,
    ) -> Result<()>;
    /// The loss of a mask was not finite at a step, which is its last.
    fn nonfinite(&mut self, mask: Placement, step: u32) -> Result<()>;
    /// A mask has stopped. `best` is the weights of its best step, if one of its steps has a loss.
    fn finished(&mut self, mask: Placement, best: Option<Vec<f32>>) -> Result<()>;
    /// The masks have trained a chunk of updates, which `observe` has been told all of.
    fn chunk(&mut self) -> Result<()>;
    /// Inspect the current weights at a chunk boundary or the final finite update.
    #[cfg(test)]
    fn checkpoint(
        &mut self,
        _mask: Placement,
        _step: u32,
        _finished: bool,
        _weights: impl FnOnce() -> Result<Vec<f32>>,
    ) -> Result<()> {
        Ok(())
    }
}

/// A mask in a slot.
struct Slot {
    mask: Placement,
    /// Updates it has had before the next chunk.
    base: u32,
    /// Seconds from the start of the queue to the start of its first chunk.
    started: f64,
    /// Whether a step of it has a finite loss.
    scored: bool,
}

/// Slots that fit the GPU's memory for a stack of `depth` layers, at most `wanted`. The GPU has
/// `sms` multiprocessors.
pub(super) fn slots_that_fit(wanted: usize, depth: usize, layout: Layout, sms: usize) -> usize {
    let w = gpu::W;
    let length = layout.parameters(depth);
    let matrices = depth * layout.tiles();
    let floats = match layout {
        // the weights, their moments, the best ones and two gradients, and the matrices in FP32
        Layout::Square => 6 * length + matrices * w * w,
        // the gradients are in shared memory
        Layout::Projected64 | Layout::Projected64Extended => 4 * length,
    } + 2 * 3 * P * w // the operand tables, the keys and the sums of the keys' gradients
        + gpu::BATCH_ROWS * w // the gradients at the operands
        + 128 * w // the keys in FP32
        + matrices * gpu::LAYER_WORDS // the matrices in BF16
        + 2 * depth * gpu::TRAIN_WARPS * 1024; // the activations
    let logged = super::PARTIALS as usize + CHUNK as usize + 1;
    let fits = BUDGET / (4 * floats + 12 * logged);
    match layout {
        Layout::Square => wanted.min(fits).max(1),
        // A slot is a block that fills an SM, so a last round of few blocks costs a whole one.
        Layout::Projected64 | Layout::Projected64Extended => {
            let whole = fits / sms * sms;
            wanted.min(if whole > 0 { whole } else { fits }).max(1)
        }
    }
}

/// The layer count and the common FFN multiplier.
#[derive(Clone, Copy)]
pub(crate) struct Shape {
    pub depth: usize,
    pub width: Width,
    pub layout: Layout,
    pub scale: f32,
    pub activation: Activation,
    pub initialization: Initialization,
    pub update: Update,
    pub training: TrainingOptions,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct TrainingOptions {
    pub seed: Option<u32>,
    pub rows: Option<usize>,
}

impl Shape {
    pub(crate) fn at_depth(depth: usize) -> Self {
        Self::at_scale_depth(depth, depth)
    }

    pub(crate) fn at_scale_depth(depth: usize, scale_depth: usize) -> Self {
        Self {
            depth,
            width: Width::FULL,
            layout: Layout::Square,
            scale: (2.0 * scale_depth as f32).sqrt().recip(),
            activation: Activation::RELU,
            initialization: Initialization::BASELINE,
            update: Update::AdamW(AdamWPlan::FAST),
            training: TrainingOptions::default(),
        }
    }
}

/// Train the masks of a queue, as many at a time as fit the GPU, and tell `cases` what each does.
/// Initialization and batch order use the training seed, which defaults to the split seed.
/// A mask's trajectory is independent of the other slots and its starting time.
pub(crate) fn run(
    shape: Shape,
    seed: u32,
    cap: u32,
    optimizer: AdamW,
    pending: Pending,
    capacity: usize,
    cases: &mut impl Cases,
) -> Result<()> {
    let weight_seed = shape.training.seed.unwrap_or(seed);
    let weights = match shape.layout {
        Layout::Square => {
            let weights =
                shape
                    .initialization
                    .weights(weight_seed, shape.width.get(), shape.depth)?;
            shape.width.pad(weights, shape.depth)
        }
        Layout::Projected64 | Layout::Projected64Extended => Layout::pack_projected(&crate::engine::projected_initial(
            weight_seed,
            shape.depth,
            64,
        )),
    };
    run_from(
        &weights, shape, seed, cap, optimizer, pending, capacity, cases,
    )
}

/// `run`, where the weights of the masks before any update are `weights`.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_from(
    weights: &[f32],
    shape: Shape,
    seed: u32,
    cap: u32,
    optimizer: AdamW,
    mut pending: Pending,
    capacity: usize,
    cases: &mut impl Cases,
) -> Result<()> {
    if pending.is_empty() {
        return Ok(());
    }
    let cuda = Cuda::new()?;
    let mut split = Split::new(seed);
    split.train.truncate(shape.training.rows.unwrap_or(HALF));
    let mut sampler = Sampler::with_rows(shape.training.seed.unwrap_or(seed), split.train.len());
    let batches: Vec<Vec<Row>> = (0..cap)
        .map(|_| sampler.next().iter().map(|&i| split.train[i]).collect())
        .collect();
    let Shape {
        depth,
        scale,
        activation,
        ..
    } = shape;
    let slots = slots_that_fit(
        capacity.min(pending.len()),
        depth,
        shape.layout,
        cuda.multiprocessors() as usize,
    );
    let mut stacks = Stacks::new(cuda, slots, depth, scale, shape.layout)?;
    stacks.activation = activation;
    stacks.channel_mean = shape.width.channel_mean();
    let schedule = Schedule::new(
        &stacks.cuda,
        &batches,
        &split.heldout,
        optimizer,
        shape.update,
    )?;
    drop(batches);
    let width = match shape.layout {
        Layout::Square => shape.width.get().to_string(),
        Layout::Projected64 | Layout::Projected64Extended => "32 with FFN width 64".to_owned(),
    };
    let parameters = match shape.layout {
        Layout::Square => shape.width.parameters(depth),
        Layout::Projected64 | Layout::Projected64Extended => shape.layout.parameters(depth),
    };
    println!(
        "Depth {depth}, width {}, FFN multiplier {scale}: {} masks on {}, {slots} at a time, {} weights each, lr {}, decay {}",
        width,
        pending.len(),
        stacks.cuda.name(),
        parameters,
        optimizer.learning_rate,
        optimizer.weight_decay
    );
    let begin = stacks.cuda.timed_event()?;
    let marks: Vec<Event<Timed>> = (0..=CHUNK)
        .map(|_| Ok(stacks.cuda.timed_event()?))
        .collect::<Result<_>>()?;
    begin.record()?;

    let mut taken: Vec<Option<Slot>> = (0..slots).map(|_| None).collect();
    let mut fresh = vec![0u32; slots];
    loop {
        // Give the free slots the next masks of the queue.
        for (slot, busy) in taken.iter_mut().enumerate() {
            fresh[slot] = 0;
            if busy.is_none()
                && let Some(mask) = pending.pop_front()
            {
                stacks.restart(slot, weights)?;
                *busy = Some(Slot {
                    mask,
                    base: 0,
                    started: 0.0,
                    scored: false,
                });
                fresh[slot] = 1;
            }
        }
        let Some(columns) = taken.iter().flatten().map(|slot| cap - slot.base).max() else {
            return Ok(());
        };
        let columns = columns.min(CHUNK);
        let masks: Vec<_> = taken
            .iter()
            .map(|busy| match busy {
                Some(slot) => u32::from(slot.mask.0),
                None => gpu::DONE,
            })
            .collect();
        let bases: Vec<_> = taken
            .iter()
            .map(|busy| busy.as_ref().map_or(0, |slot| slot.base))
            .collect();

        // Launch the chunk, and read what the masks scored.
        marks[0].record()?;
        stacks.begin(&masks, &bases, &fresh)?;
        if fresh.contains(&1) {
            stacks.refresh()?;
            stacks.score(&schedule, 0, true)?;
            stacks.finish(0, &schedule, true)?;
        }
        for column in 0..columns {
            stacks.step::<false>(&schedule, column)?;
            if taken.iter().flatten().any(|slot| {
                let step = slot.base + column + 1;
                step <= cap && shape.layout.scores(step, cap)
            }) {
                stacks.score(&schedule, column, false)?;
                stacks.finish(column, &schedule, false)?;
            }
            marks[column as usize + 1].record()?;
        }
        let log = stacks.read_log(slots)?;
        let since =
            |mark: &Event<Timed>| -> Result<f64> { Ok(mark.duration_since(&begin)?.as_secs_f64()) };
        let chunk_start = since(&marks[0])?;
        let ends = marks[1..=columns as usize]
            .iter()
            .map(since)
            .collect::<Result<Vec<_>>>()?;

        // Tell the cases, and free the slots whose masks have stopped.
        for slot in 0..slots {
            let Some(busy) = taken[slot].as_mut() else {
                continue;
            };
            if fresh[slot] == 1 {
                busy.started = chunk_start;
            }
            let (mask, base, started) = (busy.mask, busy.base, busy.started);
            let mut stopped = false;
            let initial = (fresh[slot] == 1).then(|| (0, log.get(slot, CHUNK as usize), 0.0));
            let updates = (0..columns).map(|column| {
                let seconds = ends[column as usize] - started;
                (base + column + 1, log.get(slot, column as usize), seconds)
            });
            for (step, (correct, loss), seconds) in initial.into_iter().chain(updates) {
                if step > cap {
                    break;
                }
                if !shape.layout.scores(step, cap) {
                    continue;
                }
                if !loss.is_finite() {
                    cases.nonfinite(mask, step)?;
                    stopped = true;
                    break;
                }
                cases.observe(mask, step, correct, loss, seconds)?;
                busy.scored = true;
                let finished = (shape.update.stop_at_perfect() && correct == HALF) || step == cap;
                #[cfg(test)]
                if finished || step == base + columns {
                    cases.checkpoint(mask, step, finished, || {
                        let first = slot * stacks.length();
                        Ok(stacks
                            .params
                            .part(first..first + stacks.length())
                            .unwrap()
                            .read()?)
                    })?;
                }
                if finished {
                    stopped = true;
                    break;
                }
            }
            if stopped {
                let best = (busy.scored && cases.save_checkpoints())
                    .then(|| match shape.layout {
                        Layout::Square => shape.width.compact(stacks.best(slot)?, depth),
                        Layout::Projected64 | Layout::Projected64Extended => {
                            Ok(Layout::unpack_projected(stacks.best(slot)?))
                        }
                    })
                    .transpose()?;
                taken[slot] = None;
                cases.finished(mask, best)?;
            } else {
                busy.base = (base + columns).min(cap);
            }
        }
        cases.chunk()?;
    }
}
