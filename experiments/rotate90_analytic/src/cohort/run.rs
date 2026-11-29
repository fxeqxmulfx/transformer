//! Lock-step training: every mask of a cohort takes the same update of the same batch.
use super::{Batches, Cohort, Scalars, gpu, pack};
use crate::data::{BATCH, HALF, Row, Sampler, Split, initial};
use crate::{AdamW, Placement, Result};
use kernite_cuda::{Buffer, Event, Timed};

/// Updates launched before the host reads their scores.
pub const CHUNK: u32 = 100;

/// What the slots scored after each of some consecutive updates.
pub struct Scores {
    counts: Vec<u32>,
    totals: Vec<f64>,
    seconds: Vec<f64>,
}

impl Scores {
    /// Right answers and mean loss of a slot after the update of a column.
    pub fn get(&self, slot: usize, column: usize) -> (usize, f64) {
        let at = slot * CHUNK as usize + column;
        (self.counts[at] as usize, self.totals[at] / HALF as f64)
    }

    /// Seconds from the start of the cohort's first update to the end of a column's.
    pub fn seconds(&self, column: usize) -> f64 {
        self.seconds[column]
    }
}

pub struct Trainer {
    pub(super) cohort: Cohort,
    pub(super) batches: Batches,
    pub(super) scalars: Vec<Scalars>,
    initial: Vec<f32>,
    pub(super) heldout: Buffer<u32>,
    training: Buffer<u32>,
    start: Event<Timed>,
    marks: Vec<Event<Timed>>,
}

impl Trainer {
    /// `cap` updates of a seed, for at most `capacity` masks at a time.
    pub fn new(seed: u32, cap: u32, capacity: usize, optimizer: AdamW) -> Result<Self> {
        let cohort = Cohort::new(&vec![Placement(0); capacity])?;
        let cuda = &cohort.cuda;
        let split = Split::new(seed);
        let mut sampler = Sampler::new(seed);
        let batches: Vec<Vec<Row>> = (0..cap)
            .map(|_| sampler.next().iter().map(|&i| split.train[i]).collect())
            .collect();
        Ok(Self {
            batches: Batches::new(cuda, &batches)?,
            scalars: (1..=cap).map(|s| Scalars::new(s, optimizer)).collect(),
            initial: initial(seed, gpu::W, 1),
            heldout: cuda.upload(&pack(&split.heldout))?,
            training: cuda.upload(&pack(&split.train))?,
            start: cuda.timed_event()?,
            marks: (0..CHUNK)
                .map(|_| Ok(cuda.timed_event()?))
                .collect::<Result<_>>()?,
            cohort,
        })
    }

    pub fn name(&self) -> &str {
        self.cohort.cuda.name()
    }

    /// Start masks at the seed's weights and score them, before any update.
    pub fn begin(&mut self, masks: &[Placement]) -> Result<Scores> {
        self.cohort.restart(masks, &self.initial)?;
        self.cohort.score(&self.cohort.live, &self.heldout, HALF)?;
        self.cohort.finish(HALF, 0)?;
        let scores = self.read(0)?;
        self.start.record()?;
        Ok(scores)
    }

    /// Take updates `first..=last`, at most `CHUNK`, of the masks that have not finished.
    pub fn advance(&mut self, first: u32, last: u32) -> Result<Scores> {
        assert!(first <= last && last - first < CHUNK);
        for (column, step) in (first..=last).enumerate() {
            let batch = self.batches.at(step as usize - 1);
            self.cohort.train(batch)?;
            self.cohort
                .update::<false>(batch, &self.scalars[step as usize - 1])?;
            self.cohort.score(&self.cohort.live, &self.heldout, HALF)?;
            self.cohort.finish(HALF, column as u32)?;
            self.marks[column].record()?;
        }
        self.read((last - first + 1) as usize)
    }

    /// Read the log, and the times of its first `columns` updates.
    fn read(&self, columns: usize) -> Result<Scores> {
        let length = self.cohort.slots * CHUNK as usize;
        let counts = self.cohort.counts.part(..length).unwrap().read()?;
        let totals = self.cohort.totals.part(..length).unwrap().read()?;
        let seconds = self.marks[..columns]
            .iter()
            .map(|mark| Ok(mark.duration_since(&self.start)?.as_secs_f64()))
            .collect::<Result<_>>()?;
        Ok(Scores {
            counts,
            totals,
            seconds,
        })
    }

    /// The weights of a slot after its update with the most right answers.
    pub fn best(&self, slot: usize) -> Result<Vec<f32>> {
        let range = slot * gpu::PARAMETERS..(slot + 1) * gpu::PARAMETERS;
        Ok(self.cohort.best.part(range).unwrap().read()?)
    }

    /// Right answers and mean loss of the slots on the half they are trained on.
    pub fn training_half(&mut self) -> Result<Vec<(usize, f64)>> {
        let cohort = &mut self.cohort;
        cohort.hits.zero()?;
        cohort.score(&cohort.masks, &self.training, HALF)?;
        let hits = cohort.hits.part(..cohort.slots).unwrap().read()?;
        let losses = cohort.losses.part(..cohort.slots * super::PADDED);
        let losses = losses.unwrap().read()?;
        cohort.hits.zero()?;
        Ok(hits
            .iter()
            .zip(losses.chunks(super::PADDED))
            .map(|(&hits, losses)| (hits as usize, mean(&losses[..HALF])))
            .collect())
    }
}

/// The mean of row losses, added as `Engine::score` adds them.
pub(super) fn mean(losses: &[f32]) -> f64 {
    let mut total = 0.0;
    for batch in losses.chunks(BATCH) {
        total += batch.iter().map(|&v| f64::from(v)).sum::<f64>();
    }
    total / losses.len() as f64
}
