//! Runs of the recipe out of the standstill: from a model on, on batches of any order, until the held-out loss falls.

use super::reading::{Lift, distances};
use super::{Result, editing};
use crate::data::Divide;
use crate::drift;
use crate::model::Shape;
use crate::recipe::{Recipe, Trainer};
use crate::{EVERY, Run, SAMPLE, SCORE_WINDOWS, Then, answered, asked};
use kernite_cuda::Cuda;
use serde_json::{Value, json};

/// Updates of the recipe's schedule, 2,000 epochs of 2,048 windows an update.
const SCHEDULE: usize = 441_047;
/// The held-out loss under which a run has left the standstill. Knowing `c` and which pairs are hidden, and nothing of `x` but
/// whether it is 0, leaves 4.463.
pub const LEFT: f64 = 4.3;

/// How a run goes on.
pub struct Course {
    /// The update of its first weights, the seed that draws its batches and the last update that it may take.
    pub from: usize,
    pub order: u64,
    pub until: usize,
    /// Updates between two readings of the lift, a multiple of 250, or 0 for none.
    pub every: usize,
    /// Updates that it goes on after it has left.
    pub after: usize,
    /// The group of weights that it holds, if any.
    pub held: Option<String>,
}

/// Trains `weights` by `course` on the halves of `data`, and gives the update of the first report under [`LEFT`], the
/// reports' losses and the lifts read.
pub fn train(cuda: &Cuda, shape: Shape, weights: &[f32], data: &Divide, course: &Course) -> Result<Value> {
    let run = Run {
        seed: course.order,
        batch: 2048,
        updates: SCHEDULE,
        longer: 0,
        warmup: None,
        rate: 1e-2,
        decay: 1e-2,
        decay_until: usize::MAX,
        then: Then::Nothing,
        fewer: None,
        order: course.order,
        from: course.from,
        trainer: Trainer::Fused,
    };
    let mut model = Recipe::new(cuda, shape, weights, run.batch, SCORE_WINDOWS, EVERY)?.with_trainer(run.trainer);
    if let Some(name) = &course.held {
        let groups = drift::groups(shape);
        let (_, range) = groups.iter().find(|group| group.0 == *name).ok_or(format!("no group {name}"))?;
        model.freeze(range.clone());
    }
    let (mut losses, mut lifts, mut left) = (Vec::new(), Vec::new(), None::<usize>);
    let mut step = course.from;
    while step < course.until && left.is_none_or(|left| step < left + course.after) {
        let (tokens, targets, hyper) = run.windows(data.seen.len(), |i| asked(data.seen[i], false), step, EVERY);
        model.load(&tokens, &targets, &hyper)?;
        (0..EVERY).try_for_each(|slot| model.update(slot))?;
        step += EVERY;
        let train = model.train_loss()? / (EVERY * run.batch) as f64;
        let held = answered(&mut model, &data.held[..SAMPLE], false)?;
        losses.push(json!([step, train, held.0, held.1]));
        if held.0 < LEFT && left.is_none() {
            left = Some(step);
        }
        if course.every > 0 && step % course.every == 0 {
            let lift = Lift::of(&distances(&mut model)?);
            lifts.push(json!({"update": step, "reading": lift.value()}));
        }
    }
    // What it knows at its end.
    let end = Lift::of(&editing::distances_of(cuda, shape, &model.weights()?)?);
    Ok(json!({"left": left, "losses": losses, "lifts": lifts, "end": end.value()}))
}
