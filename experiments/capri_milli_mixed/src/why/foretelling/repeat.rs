//! A run gone on with from one of its saved models, on the batches of another order, until the event waited for.

use super::reading::rows_by_character;
use super::record::{OUT, Report, SWITCHED};
use crate::data::{self, Divide};
use crate::model::Shape;
use crate::recipe::{Recipe, Trainer};
use crate::{EVERY, Result, Run, SAMPLE, SCORE_WINDOWS, Then, answered, asked};
use kernite_cuda::Cuda;

/// The recipe of the cohort: 2,000 epochs of 2,048 windows, the rate and the decay 0.01.
const BATCH: usize = 2048;
const UPDATES: usize = 441_047;
const RATE: f64 = 1e-2;
const DECAY: f64 = 1e-2;

/// What a repeat waits for.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Event {
    Exit,
    Switch,
}

impl Event {
    pub fn named(name: &str) -> Result<Self> {
        match name {
            "exit" => Ok(Event::Exit),
            "switch" => Ok(Event::Switch),
            other => Err(format!("why foretelling: no event {other}: exit or switch").into()),
        }
    }

    pub fn came(self, report: &Report) -> bool {
        match self {
            Event::Exit => report.right[1] >= OUT,
            Event::Switch => report.right[2] >= SWITCHED,
        }
    }
}

/// The run of the cohort of seed `seed` after `update` updates, drawing its batches by `order`, with fresh moments.
pub fn cohort_run(seed: u64, order: u64, update: usize) -> Run {
    Run {
        seed,
        batch: BATCH,
        updates: UPDATES,
        longer: 0,
        warmup: None,
        rate: RATE,
        decay: DECAY,
        decay_until: usize::MAX,
        then: Then::Nothing,
        fewer: None,
        order,
        from: update,
        trainer: Trainer::Fused,
    }
}

pub fn model(cuda: &Cuda, shape: Shape, weights: &[f32]) -> Result<Recipe> {
    Ok(Recipe::new(cuda, shape, weights, BATCH, SCORE_WINDOWS, EVERY)?.with_trainer(Trainer::Fused))
}

/// Trains `count` updates, 250 at most, after `update`.
pub fn train(model: &mut Recipe, run: &Run, data: &Divide, update: usize, count: usize) -> Result<()> {
    let (tokens, targets, hyper) = run.windows(data.seen.len(), |i| asked(data.seen[i], false), update, count);
    model.load(&tokens, &targets, &hyper)?;
    (0..count).try_for_each(|slot| model.update(slot))
}

/// The report of `recipe` at `update`, on the same triples, its numbers rounded as in the log.
pub fn report(model: &mut Recipe, data: &Divide, update: usize) -> Result<Report> {
    let others = data.held.len() - data.hidden.len();
    let sets = [&data.seen[..SAMPLE], &data.held[..SAMPLE.min(others)], &data.hidden[..SAMPLE.min(data.hidden.len())]];
    let (mut losses, mut right) = ([0.0; 3], [0.0; 3]);
    for (set, rows) in sets.into_iter().enumerate() {
        let (loss, share) = answered(model, rows, false)?;
        (losses[set], right[set]) = ((loss * 1e4).round() / 1e4, (share * 1e4).round() / 1e4);
    }
    Ok(Report { update, losses, right })
}

/// The weights of update 0 of `seed`, or those saved.
pub fn start(shape: Shape, seed: u64, dir: &std::path::Path, update: usize) -> Result<Vec<f32>> {
    if update == 0 { Ok(data::initial(seed as u32, shape)) } else { crate::drift::saved(dir, shape, update) }
}

/// The reports of the run of `model` until `event`, or until `last`, each with the characters of the table's rows.
pub fn repeat(model: &mut Recipe, run: &Run, shape: Shape, data: &Divide, event: Event, last: usize) -> Result<Vec<(Report, Vec<f64>)>> {
    let mut reports = Vec::new();
    let mut update = run.from;
    while update < last {
        train(model, run, data, update, EVERY)?;
        update += EVERY;
        let one = report(model, data, update)?;
        reports.push((one, rows_by_character(&model.weights()?, shape)));
        if event.came(&one) {
            break;
        }
    }
    Ok(reports)
}
