//! Many cases of the division grid of one depth, trained together on one stream: each launch of
//! the replay's graphs does the work of every case, a case to each `ctaid.y` with an arena of its
//! own, so that the GPU's blocks are full where one case alone would leave most of them idle.
//!
//! The launches are those of `replay::Replay` for one case, kernel for kernel, with the same
//! arithmetic in each case: `model` mirrors the engine, and a case's flags make each launch do
//! the engine's work for that case's mask. The cases start at a common block of ten updates, so
//! that each update of a block has the same number of rows in every case: an epoch is nine full
//! batches and one of 48 examples, ten updates.
//!
//! A held-out score reads all 4,656 examples as one batch of rows. Each row of the forward pass is
//! the same function of its own two tokens whatever the batch, so its loss and prediction have the
//! bits of the replay's ten chunks; the host adds them up in the replay's chunks.
mod fused;
mod layout;
mod model;
mod step;

use super::replay::SLOTS;
use super::{BATCH, Case, Example, LENGTH as TOKENS, MODULUS, split};
use crate::engine::{
    MILLI_JOINT_QK_NORM, MILLI_KEY_INPUT_FLIP, MILLI_KEY_NORM, MILLI_QUERY_INPUT_FLIP,
    MILLI_QUERY_NORM, Parameters, Position, ResidualGains, Result, ScoreNormOrder, Shape,
    adamw_corrections, grid,
};
use crate::training;
use kernite_cuda::{Buffer, Cuda, Event, Graph, Grid, Stream, Unified};
use layout::{BANDS, LENGTH, Layout, VOCAB, WIDTH};
use model::{Block, Kernels, Model, flag};
use std::{thread, time::Duration};

/// Rows of a full batch of an update.
const TRAIN_ROWS: usize = BATCH * TOKENS;
/// Held-out examples, half of the divisions, and their rows.
const HELD_OUT: usize = ((MODULUS - 1) * MODULUS / 2) as usize;
const HELD_ROWS: usize = HELD_OUT * TOKENS;
/// How long the host sleeps between looks at the stream it waits for.
const POLL: Duration = Duration::from_micros(250);

const _: () = assert!(LENGTH == TOKENS && WIDTH == 32 && VOCAB == MODULUS as usize);

/// The shape of a case of `layers` layers.
pub(super) fn shape(layers: usize) -> Shape {
    Shape {
        vocab: VOCAB,
        width: WIDTH,
        heads: 1,
        layers,
        max_batch: BATCH,
        max_length: LENGTH,
        ffn_width: None,
        middle_passes: 1,
    }
}

/// What a case's mask makes the engine do: `Engine::milli_attention_norms`, as flags and the
/// case's own scalars.
struct Settings {
    flags: u32,
    norm_parts: u32,
    input_parts: u32,
    score_order: u32,
    attention_gain: f32,
    sum_gain: f32,
    depth_gain: f32,
}

fn settings(mask: u16, layers: usize) -> Result<Settings> {
    use flag::*;
    let joint = mask & MILLI_JOINT_QK_NORM != 0;
    if joint && mask & (MILLI_QUERY_NORM | MILLI_KEY_NORM) != 0 {
        return Err("joint Q/K RMSNorm and separate Q/K RMSNorm are alternative modes".into());
    }
    let input_parts = if mask & 1 != 0 { 7 } else { 0 }
        ^ u32::from(mask & MILLI_QUERY_INPUT_FLIP != 0)
        ^ (u32::from(mask & MILLI_KEY_INPUT_FLIP != 0) << 1);
    let skip = mask & 32 != 0;
    let norm_parts = u32::from(mask & MILLI_QUERY_NORM != 0)
        | (u32::from(mask & MILLI_KEY_NORM != 0) << 1)
        | (u32::from(mask & 64 != 0) << 2);
    let order = ScoreNormOrder::from_mask(mask);
    let gains = ResidualGains::new(mask, layers);
    let scaled = mask & 256 != 0;
    let mut flags = 0;
    let mut set = |on: bool, bit: u32| {
        if on {
            flags |= bit;
        }
    };
    set(input_parts != 0 || skip, INPUT);
    set(input_parts == 7, ALL_INPUTS);
    set(input_parts != 0 && input_parts != 7, SPLIT);
    set(input_parts != 0, SOME_INPUTS);
    set(skip, SKIP);
    set(mask & 128 != 0, CONTEXT);
    set(mask & 2 != 0, WRITE);
    set(scaled, SCALED);
    set(mask & 4 != 0, SUM);
    set(mask & 4 == 0, NO_SUM);
    set(norm_parts != 0 || joint, PROJECTED);
    set(joint, JOINT);
    set(order.is_some(), SCORE);
    set(order.is_none(), NO_SCORE);
    let before = order.is_some_and(ScoreNormOrder::before_scale);
    set(before, BEFORE);
    set(!before, NOT_BEFORE);
    Ok(Settings {
        flags,
        norm_parts,
        input_parts,
        score_order: order.map_or(0, |order| order as u32),
        attention_gain: gains.attention,
        sum_gain: if scaled { 1.0 } else { gains.attention },
        depth_gain: gains.depth,
    })
}

/// The cases of one depth on one stream, in `cases` places of the batch.
pub(super) struct Batch<'s> {
    stream: &'s Stream,
    cuda: Cuda,
    depth: usize,
    cases: usize,
    silu: bool,
    layout: Layout,
    blocks: Vec<Block>,
    alpha: usize,
    kernels: Kernels,
    arena: Buffer<f32>,
    /// Update launches since the batch began, as the GPU counts them, and as the host does.
    clock: Buffer<u32>,
    launches: usize,
    /// Per case: the tokens, then the labels, of each ring slot.
    ring: Unified<'static, u32>,
    /// Per case: the rate and both corrections of each ring slot.
    schedule: Unified<'static, f32>,
    /// Per case: whether it trains in each ring slot, and whether the next score is its.
    active: Unified<'static, u32>,
    due: Unified<'static, u32>,
    /// Per case: the per-row losses and the frequency flag of each ring slot.
    losses: Unified<'static, f32>,
    flags: Unified<'static, u32>,
    /// Rows of each ring slot's update.
    rows: [usize; SLOTS],
    /// Per case: the held-out predictions and losses.
    predictions: Unified<'static, u32>,
    held_out_losses: Unified<'static, f32>,
    graphs: Vec<(usize, Graph)>,
    score: Option<Graph>,
    done: Event,
    /// The maps of the fused kernels, of an update and of a score, one after the other.
    maps: Buffer<u32>,
}

impl<'s> Batch<'s> {
    /// The memory a case of `layers` layers takes, in bytes.
    pub fn case_bytes(layers: usize) -> Result<usize> {
        let (values, ..) = Parameters::initial(shape(layers), 0, Position::LeRope, true, true)?;
        Ok(Layout::new(layers, values.len())?.bytes())
    }

    /// A batch of `cases` places for cases of `depth` layers, its graphs captured on `stream`.
    pub fn new(stream: &'s Stream, depth: usize, cases: usize, silu: bool) -> Result<Self> {
        if cases == 0 {
            return Err("a batch needs a place for a case".into());
        }
        let cuda = Cuda::new()?;
        let (values, weights, alpha, _) =
            Parameters::initial(shape(depth), 0, Position::LeRope, true, true)?;
        let layout = Layout::new(depth, values.len())?;
        let blocks: Vec<Block> = weights
            .iter()
            .map(|b| Block {
                qkv: b.qkv,
                output: b.output,
                up: b.up,
                down: b.down,
                score_scales: b.score_scales,
            })
            .collect();
        let train = fused::map(&layout, &layout.train, &blocks, alpha)?;
        let score = fused::map(&layout, &layout.score, &blocks, alpha)?;
        let maps = cuda.upload(&[train, score].concat())?;
        let mut batch = Self {
            stream,
            depth,
            cases,
            silu,
            blocks,
            alpha,
            kernels: Kernels::load(&cuda)?,
            arena: cuda.alloc(cases * layout.words)?,
            clock: cuda.alloc(1)?,
            launches: 0,
            ring: cuda.pinned(cases * SLOTS * 2 * TRAIN_ROWS)?,
            schedule: cuda.pinned(cases * SLOTS * 3)?,
            active: cuda.pinned(cases * SLOTS)?,
            due: cuda.pinned(cases)?,
            losses: cuda.pinned(cases * SLOTS * TRAIN_ROWS)?,
            flags: cuda.pinned(cases * SLOTS)?,
            rows: [0; SLOTS],
            predictions: cuda.pinned(cases * HELD_ROWS)?,
            held_out_losses: cuda.pinned(cases * HELD_ROWS)?,
            graphs: Vec::new(),
            score: None,
            done: cuda.event()?,
            maps,
            layout,
            cuda,
        };
        batch.ready()?;
        let short = HELD_OUT % BATCH * TOKENS;
        for rows in [TRAIN_ROWS, short] {
            let graph = capture(stream, || batch.update(rows))?;
            batch.graphs.push((rows, graph));
        }
        batch.score = Some(capture(stream, || batch.score_work())?);
        Ok(batch)
    }

    pub fn depth(&self) -> usize {
        self.depth
    }

    pub fn cases(&self) -> usize {
        self.cases
    }

    pub fn gpu(&self) -> &str {
        self.cuda.name()
    }

    pub fn silu(&self) -> bool {
        self.silu
    }

    /// Update launches since the batch began: the launch of the next staged update.
    pub fn launches(&self) -> usize {
        self.launches
    }

    /// The address of word `offset` of the first case's arena.
    fn at<T>(&self, offset: usize) -> kernite_cuda::Ptr<T> {
        kernite_cuda::Ptr::new(self.arena.ptr().addr() + 4 * offset as u64)
    }

    fn model(&self) -> Model<'_> {
        Model {
            kernels: &self.kernels,
            layout: &self.layout,
            blocks: &self.blocks,
            alpha: self.alpha,
            base: self.arena.ptr().addr(),
            cases: self.cases as u32,
            silu: self.silu,
            maps: [0, self.maps.len() / 2].map(|at| {
                kernite_cuda::Ptr::new(self.maps.ptr().addr() + 4 * at as u64)
            }),
        }
    }

    /// Makes the stream wait for the work and copies of the null stream so far: the zeros of the
    /// arena, and the cases that `load` wrote.
    pub fn ready(&self) -> Result<()> {
        let ready = self.cuda.event()?;
        ready.record()?;
        // SAFETY: the stream only waits here.
        unsafe { self.stream.run(|| ready.wait()) }?;
        Ok(())
    }

    /// Puts `case` in place `place` from its initial state: the engine's initial parameters,
    /// zero moments, the mask's flags and scalars, the rotary base and the held-out examples. The
    /// stream has no work queued; `ready` orders the write before the next launch.
    pub fn load(&mut self, place: usize, case: Case) -> Result<()> {
        if case.depth != self.depth {
            return Err("a case of another depth than the batch's".into());
        }
        let l = &self.layout;
        let (values, ..) =
            Parameters::initial(shape(self.depth), case.seed, Position::LeRope, true, true)?;
        if values.len() != l.parameters {
            return Err("the case's parameters do not fit the batch's arena".into());
        }
        let s = settings(case.mask, self.depth)?;
        let mut image = vec![0f32; l.words];
        let word = |value: u32| f32::from_bits(value);
        image[l.flags] = word(s.flags);
        image[l.base_flags] = word(s.flags);
        image[l.norm_parts] = word(s.norm_parts);
        image[l.input_parts] = word(s.input_parts);
        image[l.score_order] = word(s.score_order);
        image[l.attention_gain] = s.attention_gain;
        image[l.sum_gain] = s.sum_gain;
        image[l.depth_gain] = s.depth_gain;
        image[l.one] = 1.0;
        image[l.values..l.values + values.len()].copy_from_slice(&values);
        let (base, rope) = crate::rotary::base_tables(LENGTH, WIDTH, false);
        image[l.base..l.base + base.len()].copy_from_slice(&base);
        image[l.base_rope..l.base_rope + rope.len()].copy_from_slice(&rope);
        let (_, held_out) = split(case.seed);
        if held_out.len() != HELD_OUT {
            return Err("an unexpected held-out split".into());
        }
        for (i, &[a, b, q]) in held_out.iter().enumerate() {
            let at = TOKENS * i;
            image[l.held_out_tokens + at] = word(a);
            image[l.held_out_tokens + at + 1] = word(b);
            image[l.held_out_labels + at] = word(u32::MAX);
            image[l.held_out_labels + at + 1] = word(q);
        }
        let start = place * l.words;
        self.arena
            .part_mut(start..start + l.words)
            .ok_or("no such place")?
            .write(&image)?;
        Ok(())
    }

    /// Stages update `step`, one-based, of the case in `place`, of `batch` at `rate`, for launch
    /// `launch` of the batch. Every case of a launch has as many rows.
    pub fn stage(
        &mut self,
        place: usize,
        launch: usize,
        step: u32,
        batch: &[Example],
        rate: f32,
    ) -> Result<()> {
        let slot = launch % SLOTS;
        let rows = batch.len() * TOKENS;
        if rows != self.rows[slot] && self.active_in(slot) {
            return Err("the cases of a launch have batches of different sizes".into());
        }
        self.rows[slot] = rows;
        let stride = 2 * TRAIN_ROWS;
        let at = (place * SLOTS + slot) * stride;
        // SAFETY: the stream was synchronized, and only its graphs reach the ring.
        let ring = unsafe { self.ring.host_now_mut() };
        let (tokens, labels) = ring[at..at + stride].split_at_mut(TRAIN_ROWS);
        for (i, &[a, b, q]) in batch.iter().enumerate() {
            tokens[TOKENS * i..TOKENS * (i + 1)].copy_from_slice(&[a, b]);
            labels[TOKENS * i..TOKENS * (i + 1)].copy_from_slice(&[u32::MAX, q]);
        }
        let [correction1, correction2] = adamw_corrections::<true>(step);
        // SAFETY: as for the ring.
        let schedule = unsafe { self.schedule.host_now_mut() };
        let at = (place * SLOTS + slot) * 3;
        schedule[at..at + 3].copy_from_slice(&[rate, correction1, correction2]);
        // SAFETY: as for the ring.
        let active = unsafe { self.active.host_now_mut() };
        active[place * SLOTS + slot] = 1;
        Ok(())
    }

    fn active_in(&self, slot: usize) -> bool {
        // SAFETY: the stream was synchronized, and the GPU only reads these words.
        let active = unsafe { self.active.host_now() };
        (0..self.cases).any(|place| active[place * SLOTS + slot] != 0)
    }

    /// Clears every case's staged updates, before the next block is staged.
    pub fn clear(&mut self) {
        // SAFETY: the stream was synchronized, and the GPU only reads these words.
        unsafe { self.active.host_now_mut() }.fill(0);
    }

    /// Launches the next `count` updates of the staged block, then waits for them.
    pub fn run(&mut self, count: usize) -> Result<()> {
        for _ in 0..count {
            let rows = self.rows[self.launches % SLOTS];
            let (_, graph) = self
                .graphs
                .iter()
                .find(|(captured, _)| *captured == rows)
                .ok_or("no graph for this batch size")?;
            // SAFETY: the graph reaches the arena and page-locked memory, which outlive it, and
            // only this stream reaches them.
            unsafe { self.stream.run(|| graph.launch()) }?;
            self.launches += 1;
        }
        self.finish()
    }

    /// The mean loss of the case in `place` at launch `launch` and whether its frequency gradient
    /// was finite, as `Replay::outcome` gives them.
    pub fn outcome(&self, place: usize, launch: usize) -> (f64, bool) {
        let slot = launch % SLOTS;
        let rows = self.rows[slot];
        // SAFETY: the stream was synchronized, and no work is queued that writes the slot.
        let (losses, flags) = unsafe { (self.losses.host_now(), self.flags.host_now()) };
        let at = (place * SLOTS + slot) * TRAIN_ROWS;
        let sum = losses[at..at + rows]
            .iter()
            .copied()
            .map(f64::from)
            .sum::<f64>();
        (
            sum / (rows / TOKENS) as f64,
            flags[place * SLOTS + slot] == 0,
        )
    }

    /// Scores the cases in the places `places` on their held-out examples, and gives for each its
    /// correct answers and mean loss, added up in `Replay::score`'s chunks.
    pub fn score(&mut self, places: &[(usize, &[Example])]) -> Result<Vec<(usize, f64)>> {
        {
            // SAFETY: the stream was synchronized, and the GPU only reads these words.
            let due = unsafe { self.due.host_now_mut() };
            due.fill(0);
            for &(place, _) in places {
                due[place] = 1;
            }
        }
        let graph = self.score.as_ref().ok_or("no score graph")?;
        // SAFETY: as in `run`.
        unsafe { self.stream.run(|| graph.launch()) }?;
        self.finish()?;
        // SAFETY: the stream was synchronized, and no work is queued that writes these.
        let (predictions, losses) =
            unsafe { (self.predictions.host_now(), self.held_out_losses.host_now()) };
        Ok(places
            .iter()
            .map(|&(place, held_out)| {
                let base = place * HELD_ROWS;
                let mut correct = 0;
                let mut loss = 0.0;
                for (chunk, batch) in held_out.chunks(BATCH).enumerate() {
                    let at = base + chunk * TRAIN_ROWS;
                    let rows = batch.len() * TOKENS;
                    correct += predictions[at..at + rows]
                        .as_chunks::<TOKENS>()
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
                (correct, loss / held_out.len() as f64)
            })
            .collect())
    }

    /// Waits for the stream, looking every `POLL` and sleeping in between.
    fn finish(&self) -> Result<()> {
        // SAFETY: a record reaches no memory.
        unsafe { self.stream.run(|| self.done.record()) }?;
        while !self.done.done()? {
            thread::sleep(POLL);
        }
        Ok(())
    }

    /// The final parameters of the case in `place`, for tests.
    #[cfg(test)]
    pub fn weights(&self, place: usize) -> Result<Vec<f32>> {
        let start = place * self.layout.words + self.layout.values;
        Ok(self
            .arena
            .part(start..start + self.layout.parameters)
            .ok_or("no such place")?
            .read()?)
    }

    /// The work of an update of `rows` rows, for a capture.
    fn update(&self, rows: usize) -> Result<()> {
        let model = self.model();
        let l = &self.layout;
        let k = &self.kernels.step;
        let stride = l.bytes() as u32;
        let cases = self.cases as u32;
        let per_case = |grid: Grid| Grid {
            blocks: [grid.blocks[0], cases, 1],
            ..grid
        };
        // SAFETY: each pointer covers what its kernel reaches for `rows` rows, `SLOTS` slots and
        // `cases` cases.
        unsafe {
            k.arm(
                per_case(Grid::new(1, 1)),
                self.at(l.flags),
                self.at(l.base_flags),
                self.active.ptr(),
                self.clock.ptr(),
                SLOTS as u32,
                stride,
            )?;
            k.gather(
                per_case(grid(rows)),
                self.at(l.train.inputs),
                self.at(l.train.labels),
                self.at(l.now),
                self.at(l.coefficients),
                self.ring.ptr(),
                self.schedule.ptr(),
                self.clock.ptr(),
                SLOTS as u32,
                TRAIN_ROWS as u32,
                rows as u32,
                stride,
            )?;
        }
        model.prepare()?;
        model.forward(&l.train, rows, (rows / TOKENS) as f32)?;
        // SAFETY: as above.
        unsafe {
            k.keep(
                per_case(grid(TRAIN_ROWS)),
                self.losses.ptr(),
                self.at(l.train.losses),
                self.at(l.now),
                self.at(l.flags),
                SLOTS as u32,
                TRAIN_ROWS as u32,
                rows as u32,
                stride,
            )?;
        }
        model.backward(rows)?;
        let count = l.parameters;
        let alpha = self.alpha..self.alpha + BANDS;
        // SAFETY: as above; the AdamW ranges are those of `adamw_with_profile` for LeRoPE.
        unsafe {
            k.clip(
                per_case(Grid::new(1, 1)),
                self.at(l.gradient + alpha.start),
                self.flags.ptr(),
                self.at(l.now),
                self.at(l.flags),
                SLOTS as u32,
                BANDS as u32,
                stride,
            )?;
            for (range, decay) in [
                (0..alpha.start, training::DECAY),
                (alpha.end..count, training::DECAY),
                (alpha, 0.0),
            ] {
                k.adamw(
                    per_case(grid(range.len())),
                    self.at(l.values + range.start),
                    self.at(l.first + range.start),
                    self.at(l.second + range.start),
                    self.at(l.gradient + range.start),
                    self.at(l.coefficients),
                    self.at(l.flags),
                    range.len() as u32,
                    decay,
                    stride,
                )?;
            }
            k.advance(Grid::new(1, 1), self.clock.ptr())?;
        }
        Ok(())
    }

    /// The work of a held-out score of the due cases, for a capture.
    fn score_work(&self) -> Result<()> {
        let model = self.model();
        let l = &self.layout;
        let k = &self.kernels.step;
        let stride = l.bytes() as u32;
        let cases = self.cases as u32;
        let per_case = |grid: Grid| Grid {
            blocks: [grid.blocks[0], cases, 1],
            ..grid
        };
        let s = &l.score;
        // SAFETY: each pointer covers the held-out rows of each case.
        unsafe {
            k.arm(
                per_case(Grid::new(1, 1)),
                self.at(l.flags),
                self.at(l.base_flags),
                self.due.ptr(),
                self.clock.ptr(),
                1,
                stride,
            )?;
            for (to, from) in [(s.inputs, l.held_out_tokens), (s.labels, l.held_out_labels)] {
                k.copy(
                    per_case(grid(HELD_ROWS)),
                    self.at(to),
                    self.at(from),
                    self.at(l.flags),
                    HELD_ROWS as u32,
                    stride,
                )?;
            }
        }
        model.prepare()?;
        model.forward(s, HELD_ROWS, BATCH as f32)?;
        // SAFETY: as above.
        unsafe {
            k.export(
                per_case(grid(HELD_ROWS)),
                self.predictions.ptr(),
                self.held_out_losses.ptr(),
                self.at(s.predictions),
                self.at(s.losses),
                self.at(l.flags),
                HELD_ROWS as u32,
                stride,
            )?;
        }
        Ok(())
    }
}

/// Captures the work of `work` on `stream`, keeping an error of the work for after the capture.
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
