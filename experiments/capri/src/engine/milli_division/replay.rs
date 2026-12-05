//! A case of the division grid as CUDA graphs on a stream of its own: an update of a full batch,
//! an update of the last batch of an epoch, and the held-out score. The host stages up to ten
//! updates in page-locked memory, launches them, and looks at the GPU once for all of them, so
//! that many cases share the GPU without waiting for the host.
use super::step::device as kernels;
use super::{BATCH, Case, Device, Example, LENGTH, MODULUS, split};
use crate::engine::{Batch, Engine, Position, Result, Shape, adamw_corrections, grid};
use crate::training;
use kernite_cuda::{Buffer, Event, Graph, Grid, Stream, Unified};
use std::{thread, time::Duration};

/// How long the host sleeps between looks at a stream it waits for: a few percent of an update of the shallowest
/// case, and a thread that sleeps leaves its core to the CPU's cases.
const POLL: Duration = Duration::from_micros(250);

/// Updates staged at once: the held-out score comes every ten.
pub(super) const SLOTS: usize = 10;
/// Rows of a slot of the batch ring, the rows of a full batch.
const STRIDE: usize = BATCH * LENGTH;

pub(super) struct Replay {
    kernels: kernels::Kernels,
    /// Updates done since the replay began.
    clock: Buffer<u32>,
    /// The slot of the running update, and its AdamW rate and corrections.
    now: Buffer<u32>,
    coefficients: Buffer<f32>,
    /// Per slot: the tokens, then the labels, of `STRIDE` rows.
    ring: Unified<'static, u32>,
    /// Per slot: the rate and the two corrections.
    schedule: Unified<'static, f32>,
    /// Per slot: the per-row losses and the flag of a nonfinite frequency gradient.
    losses: Unified<'static, f32>,
    flags: Unified<'static, u32>,
    rows: [usize; SLOTS],
    /// The held-out tokens, then labels, and what the score leaves for them.
    held_out: Unified<'static, u32>,
    predictions: Unified<'static, u32>,
    held_out_losses: Unified<'static, f32>,
    graphs: Vec<(usize, Graph)>,
    score: Option<Graph>,
    /// Recorded after work that the host waits for.
    done: Event,
}

impl Replay {
    /// Captures the case's graphs on `stream`, for updates of each of `batch_rows` rows. The
    /// engine was built on the null stream, and the stream waits for that work.
    pub(super) fn new(
        engine: &mut Engine,
        stream: &Stream,
        held_out: &[Example],
        batch_rows: &[usize],
    ) -> Result<Self> {
        if engine.position != Position::LeRope || engine.config.max_batch != BATCH {
            return Err("the division replay expects the grid's LeRoPE engine".into());
        }
        let cuda = &engine.cuda;
        let total = held_out.len() * LENGTH;
        let mut replay = Self {
            kernels: kernels::Kernels::load(cuda)?,
            clock: cuda.alloc(1)?,
            now: cuda.alloc(1)?,
            coefficients: cuda.alloc(3)?,
            ring: cuda.pinned(SLOTS * 2 * STRIDE)?,
            schedule: cuda.pinned(SLOTS * 3)?,
            losses: cuda.pinned(SLOTS * STRIDE)?,
            flags: cuda.pinned(SLOTS)?,
            rows: [0; SLOTS],
            held_out: cuda.pinned(2 * total)?,
            predictions: cuda.pinned(total)?,
            held_out_losses: cuda.pinned(total)?,
            graphs: Vec::new(),
            score: None,
            done: cuda.event()?,
        };
        // SAFETY: no work reaches the page-locked memory that was only now made.
        let staged = unsafe { replay.held_out.host_now_mut() };
        let (tokens, labels) = staged.split_at_mut(total);
        for (i, &[a, b, q]) in held_out.iter().enumerate() {
            tokens[LENGTH * i..LENGTH * (i + 1)].copy_from_slice(&[a, b]);
            labels[LENGTH * i..LENGTH * (i + 1)].copy_from_slice(&[u32::MAX, q]);
        }
        // The first rotary table writes its base from the host; the graphs only refresh it.
        let frequencies = engine.parameters.value(engine.parameters.alpha);
        engine.attention.prepare::<2>(LENGTH, frequencies, None)?;
        let ready = engine.cuda.event()?;
        ready.record()?;
        // SAFETY: the stream only waits here.
        unsafe { stream.run(|| ready.wait()) }?;
        for &rows in batch_rows {
            let graph = capture(stream, || replay.update(engine, rows))?;
            replay.graphs.push((rows, graph));
        }
        replay.score = Some(capture(stream, || {
            replay.score_work(engine, held_out.len())
        })?);
        Ok(replay)
    }

    /// Stages the update `step`, one-based, of `batch` at `rate`, in its slot. The stream has
    /// no work queued that reaches the slot.
    pub(super) fn stage(&mut self, step: u32, batch: &[Example], rate: f32) {
        let slot = (step as usize - 1) % SLOTS;
        // SAFETY: the caller's: the stream was synchronized, and only its graphs reach the ring.
        let ring = unsafe { self.ring.host_now_mut() };
        let (tokens, labels) =
            ring[2 * STRIDE * slot..2 * STRIDE * (slot + 1)].split_at_mut(STRIDE);
        for (i, &[a, b, q]) in batch.iter().enumerate() {
            tokens[LENGTH * i..LENGTH * (i + 1)].copy_from_slice(&[a, b]);
            labels[LENGTH * i..LENGTH * (i + 1)].copy_from_slice(&[u32::MAX, q]);
        }
        let [correction1, correction2] = adamw_corrections::<true>(step);
        // SAFETY: as for the ring.
        let schedule = unsafe { self.schedule.host_now_mut() };
        schedule[3 * slot..3 * (slot + 1)].copy_from_slice(&[rate, correction1, correction2]);
        self.rows[slot] = batch.len() * LENGTH;
    }

    /// Launches the staged update `step` on `stream`.
    pub(super) fn launch(&self, stream: &Stream, step: u32) -> Result<()> {
        let rows = self.rows[(step as usize - 1) % SLOTS];
        let (_, graph) = self
            .graphs
            .iter()
            .find(|(captured, _)| *captured == rows)
            .ok_or("no graph for this batch size")?;
        // SAFETY: the graph reaches the engine and this replay, which outlive the launch, and
        // only this case's stream reaches them.
        unsafe { stream.run(|| graph.launch()) }?;
        Ok(())
    }

    /// Waits for the work queued on `stream`, looking every `POLL` and sleeping in between, where
    /// `Stream::sync` would spin on the CPU, and says whether it failed.
    pub(super) fn finish(&self, stream: &Stream) -> Result<()> {
        // SAFETY: a record reaches no memory.
        unsafe { stream.run(|| self.done.record()) }?;
        while !self.done.done()? {
            thread::sleep(POLL);
        }
        Ok(())
    }

    /// The mean loss of the finished update `step` as `Engine::mean_loss` gives it, and whether
    /// its frequency gradient was finite. The stream was synchronized after the update.
    pub(super) fn outcome(&self, step: u32) -> (f64, bool) {
        let slot = (step as usize - 1) % SLOTS;
        let rows = self.rows[slot];
        // SAFETY: the stream was synchronized, and no work is queued that writes the slot.
        let (losses, flags) = unsafe { (self.losses.host_now(), self.flags.host_now()) };
        let sum = losses[STRIDE * slot..STRIDE * slot + rows]
            .iter()
            .copied()
            .map(f64::from)
            .sum::<f64>();
        (sum / (rows / LENGTH) as f64, flags[slot] == 0)
    }

    /// The held-out score on `stream`: correct answers and mean loss, in the chunks of `BATCH`
    /// in which `evaluate` added them up.
    pub(super) fn score(&self, stream: &Stream, held_out: &[Example]) -> Result<(usize, f64)> {
        let graph = self.score.as_ref().ok_or("no score graph")?;
        // SAFETY: as in `launch`.
        unsafe { stream.run(|| graph.launch()) }?;
        self.finish(stream)?;
        // SAFETY: the stream was synchronized, and no work is queued that writes these.
        let (predictions, losses) =
            unsafe { (self.predictions.host_now(), self.held_out_losses.host_now()) };
        let mut correct = 0;
        let mut loss = 0.0;
        for (chunk, batch) in held_out.chunks(BATCH).enumerate() {
            let at = chunk * STRIDE;
            let rows = batch.len() * LENGTH;
            correct += predictions[at..at + rows]
                .as_chunks::<LENGTH>()
                .0
                .iter()
                .zip(batch)
                .filter(|(prediction, row)| prediction[1] == row[2])
                .count();
            loss += losses[at..at + rows]
                .iter()
                .copied()
                .map(f64::from)
                .sum::<f64>();
        }
        Ok((correct, loss / held_out.len() as f64))
    }

    /// The work of an update of `rows` rows, for a capture.
    fn update(&self, engine: &mut Engine, rows: usize) -> Result<()> {
        let k = &self.kernels;
        let (now, coefficients) = (self.now.ptr(), self.coefficients.ptr());
        // SAFETY: each pointer covers what its kernel reaches for `rows` rows and `SLOTS` slots.
        unsafe {
            k.gather(
                grid(rows),
                engine.inputs.ptr(),
                engine.labels.ptr(),
                now,
                coefficients,
                self.ring.ptr(),
                self.schedule.ptr(),
                self.clock.ptr(),
                SLOTS as u32,
                STRIDE as u32,
                rows as u32,
            )?;
        }
        let frequencies = engine.parameters.value(engine.parameters.alpha);
        engine.attention.prepare::<2>(LENGTH, frequencies, None)?;
        let shape = Batch {
            rows,
            length: LENGTH,
        };
        engine.forward_staged(shape, (rows / LENGTH) as f32, None)?;
        // SAFETY: as above.
        unsafe {
            let (losses, rows) = (engine.losses.ptr(), rows as u32);
            k.keep(
                grid(STRIDE),
                self.losses.ptr(),
                losses,
                now,
                STRIDE as u32,
                rows,
            )?;
        }
        engine.backward(shape)?;
        let alpha = engine.frequency_offsets();
        let p = &engine.parameters;
        // SAFETY: as above; the AdamW ranges are those of `adamw_with_profile` for LeRoPE.
        unsafe {
            let bands = alpha.len() as u32;
            k.clip(
                Grid::new(1, 1),
                p.grad(alpha.start),
                self.flags.ptr(),
                now,
                bands,
            )?;
            for (range, decay) in [
                (0..alpha.start, training::DECAY),
                (alpha.end..p.values.len(), training::DECAY),
                (alpha, 0.0),
            ] {
                k.adamw(
                    grid(range.len()),
                    p.value(range.start),
                    p.first.at(range.start).ok_or("moment range")?,
                    p.second.at(range.start).ok_or("moment range")?,
                    p.grad(range.start),
                    coefficients,
                    range.len() as u32,
                    decay,
                )?;
            }
            k.advance(Grid::new(1, 1), self.clock.ptr())?;
        }
        Ok(())
    }

    /// The work of the held-out score of `examples` staged examples, for a capture.
    fn score_work(&self, engine: &mut Engine, examples: usize) -> Result<()> {
        let total = examples * LENGTH;
        let frequencies = engine.parameters.value(engine.parameters.alpha);
        engine.attention.prepare::<2>(LENGTH, frequencies, None)?;
        for start in (0..examples).step_by(BATCH) {
            let batch = (examples - start).min(BATCH);
            let (at, rows) = (start * LENGTH, batch * LENGTH);
            let held_out = |offset: usize| self.held_out.at(offset).ok_or("held-out range");
            // SAFETY: each copy covers `rows` elements of its buffer, which last as long as the
            // graph, and only this case's stream reaches them.
            unsafe {
                engine
                    .cuda
                    .copy_at(engine.inputs.ptr(), held_out(at)?, rows)?;
                engine
                    .cuda
                    .copy_at(engine.labels.ptr(), held_out(total + at)?, rows)?;
            }
            engine.forward_staged(
                Batch {
                    rows,
                    length: LENGTH,
                },
                batch as f32,
                None,
            )?;
            let predictions = self.predictions.at(at).ok_or("held-out range")?;
            let losses = self.held_out_losses.at(at).ok_or("held-out range")?;
            // SAFETY: as above.
            unsafe {
                engine
                    .cuda
                    .copy_at(predictions, engine.predictions.ptr(), rows)?;
                engine.cuda.copy_at(losses, engine.losses.ptr(), rows)?;
            }
        }
        Ok(())
    }
}

/// Captures the work of `work` on `stream`. The capture takes the driver's errors alone, so an
/// error of the engine is kept and given after it.
fn capture(stream: &Stream, work: impl FnOnce() -> Result<()>) -> Result<Graph> {
    let mut failed = None;
    let graph = stream.capture(|| {
        if let Err(error) = work() {
            failed.get_or_insert(error.to_string());
        }
        Ok(())
    });
    match failed {
        Some(error) => Err(error.into()),
        None => Ok(graph?),
    }
}

#[cfg(test)]
mod tests;

/// A case on a stream of the GPU: the engine of its mask, and the replay of its updates.
pub(super) struct Gpu<'a> {
    engine: Engine,
    replay: Replay,
    stream: &'a Stream,
}

impl<'a> Gpu<'a> {
    /// The case's parameters now, for tests.
    #[cfg(test)]
    pub(super) fn weights(&self) -> Result<Vec<f32>> {
        self.engine.weights()
    }

    pub(super) fn with_activation(case: Case, stream: &'a Stream, silu: bool) -> Result<Self> {
        let shape = Shape {
            vocab: MODULUS as usize,
            width: 32,
            heads: 1,
            layers: case.depth,
            max_batch: BATCH,
            max_length: LENGTH,
            ffn_width: None,
            middle_passes: 1,
        };
        // Built on the null stream: `alloc` zeroes a buffer on the current stream without
        // waiting, and the initial weights are then copied in by the host, which waits for
        // the null stream's zeros but would not wait for those of a stream apart. The replay
        // makes the stream wait for this work.
        let mut engine = Engine::milli_attention_norms(shape, case.seed, case.mask)?;
        engine.silu = silu;
        let (train, held_out) = split(case.seed);
        let mut batch_rows = vec![BATCH * LENGTH];
        if !train.len().is_multiple_of(BATCH) {
            batch_rows.push(train.len() % BATCH * LENGTH);
        }
        let replay = Replay::new(&mut engine, stream, &held_out, &batch_rows)?;
        Ok(Self {
            engine,
            replay,
            stream,
        })
    }
}

/// Ten updates go to the GPU at once, as graphs, and the host reads their losses and checks after
/// them in order, so that the curve and the summary are those of an update at a time.
impl Device for Gpu<'_> {
    fn score(&mut self, held_out: &[Example]) -> Result<(usize, f64)> {
        self.replay.score(self.stream, held_out)
    }

    fn updates(&mut self, first: u32, work: &[(Vec<Example>, f32)]) -> Result<Vec<(f64, bool)>> {
        let steps = first..first + work.len() as u32;
        for (step, (batch, rate)) in steps.clone().zip(work) {
            self.replay.stage(step, batch, *rate);
        }
        for step in steps.clone() {
            self.replay.launch(self.stream, step)?;
        }
        self.replay.finish(self.stream)?;
        Ok(steps.map(|step| self.replay.outcome(step)).collect())
    }

    fn gpu(&self) -> Option<String> {
        Some(self.engine.gpu().to_string())
    }

    fn activation(&self) -> &'static str {
        if self.engine.silu { "silu" } else { "relu" }
    }
}
