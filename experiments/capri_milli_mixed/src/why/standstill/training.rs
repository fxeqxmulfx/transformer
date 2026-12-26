//! Runs of the recipe out of the standstill: from a model on, on batches of any order, until the held-out loss falls.

use super::editing::{Bench, matrices};
use super::reading::{Survey, kinds, rows_of_table};
use super::{Result, threads};
use crate::data::{Divide, Random};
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
    /// The rate at its peak.
    pub rate: f64,
    /// The weights that it holds as they are, if any.
    pub held: Option<std::ops::Range<usize>>,
    /// Times the variance of the walk that independent steps of the rate make, which it adds to every weight of the table and the matrices after
    /// each report, keeping the size of each matrix. It then goes on with fresh moments, also when it adds 0 of them.
    pub walk: Option<(f64, Walkers)>,
}

/// The recorded recipe's run after its update `step`, of the seed `order`'s batches and moments that start at 0 there.
fn recorded(step: usize, order: u64, rate: f64) -> Run {
    Run {
        seed: order,
        batch: 2048,
        updates: SCHEDULE,
        longer: 0,
        warmup: None,
        rate,
        decay: 1e-2,
        decay_until: usize::MAX,
        then: Then::Nothing,
        fewer: None,
        order,
        from: step,
        trainer: Trainer::Fused,
    }
}

/// `weights` after `count` more updates from update `step` on, on the batches of `order`.
pub fn updated(
    cuda: &Cuda,
    shape: Shape,
    weights: &[f32],
    data: &Divide,
    [step, count]: [usize; 2],
    order: u64,
) -> Result<Vec<f32>> {
    let run = recorded(step, order, 1e-2);
    let mut model = Recipe::new(cuda, shape, weights, run.batch, 64, count)?.with_trainer(run.trainer);
    let (tokens, targets, hyper) = run.windows(data.seen.len(), |i| asked(data.seen[i], false), step, count);
    model.load(&tokens, &targets, &hyper)?;
    (0..count).try_for_each(|slot| model.update(slot))?;
    model.weights()
}

/// The weights that a walk by hand moves: the table and all matrices, the table's rows alone, or the matrices alone.
#[derive(Clone, Copy, PartialEq)]
pub enum Walkers {
    All,
    Rows,
    Rest,
}

impl Walkers {
    pub fn named(name: &str) -> Result<Self> {
        match name {
            "all" => Ok(Self::All),
            "rows" => Ok(Self::Rows),
            "rest" => Ok(Self::Rest),
            other => Err(format!("why standstill: no walkers {other}").into()),
        }
    }

    /// Whether the weight `at` is one of them.
    pub fn take(self, shape: Shape, at: usize) -> bool {
        match self {
            Self::All => at < shape.gains(),
            Self::Rows => at < shape.q(0),
            Self::Rest => (shape.q(0)..shape.gains()).contains(&at),
        }
    }
}

/// Trains `weights` by `course` on the halves of `data`, and gives the update of the first report under [`LEFT`], the
/// reports' losses and the lifts read.
pub fn train(cuda: &Cuda, shape: Shape, weights: &[f32], data: &Divide, course: &Course) -> Result<Value> {
    let mut run = recorded(course.from, course.order, course.rate);
    let mut model = Recipe::new(cuda, shape, weights, run.batch, SCORE_WINDOWS, EVERY)?.with_trainer(run.trainer);
    let bench = Bench { cuda, shape, kinds: kinds(data) };
    let mut random = Random(course.order ^ 0x77616c6b);
    if let Some(held) = &course.held {
        model.freeze(held.clone());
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
        if let Some((times, walkers)) = course.walk {
            let size = run.rate * (times * EVERY as f64).sqrt();
            let walked = walked(shape, &model.weights()?, size, walkers, &mut random);
            model = Recipe::new(cuda, shape, &walked, run.batch, SCORE_WINDOWS, EVERY)?.with_trainer(run.trainer);
            run.from = step;
        }
        if held.0 < LEFT && left.is_none() {
            left = Some(step);
        }
        if course.every > 0 && step % course.every == 0 {
            let reading = Survey::of(&mut model, &bench.kinds, threads())?.value();
            lifts.push(json!({"update": step, "reading": reading}));
        }
    }
    // What it knows at its end.
    let last = model.weights()?;
    let end = bench.survey(&last)?;
    Ok(json!({"left": left, "losses": losses, "lifts": lifts, "end": end.value(), "rows": rows_of_table(&last, shape)}))
}

/// `weights` with a normal draw of deviation `size` added to each of the table and the matrices, each matrix then scaled back to the size it had.
fn walked(shape: Shape, weights: &[f32], size: f64, walkers: Walkers, random: &mut Random) -> Vec<f32> {
    let mut out = weights.to_vec();
    let square = |weights: &[f32]| weights.iter().map(|&weight| f64::from(weight).powi(2)).sum::<f64>();
    for range in matrices(shape).into_iter().filter(|range| walkers.take(shape, range.start)) {
        let steps = random.normals(range.len(), size);
        out[range.clone()].iter_mut().zip(steps).for_each(|(weight, step)| *weight += step);
        let back = (square(&weights[range.clone()]) / square(&out[range.clone()])).sqrt() as f32;
        out[range].iter_mut().for_each(|weight| *weight *= back);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The walk turns each matrix by the angle that its steps make against its size, and leaves its size, the gains and the offsets.
    #[test]
    fn the_walk_turns_each_matrix_and_keeps_its_size() {
        let shape = Shape::new(128, 4, 128, 2);
        let weights = crate::data::initial(4, shape);
        let after = walked(shape, &weights, 0.05, Walkers::All, &mut Random(1));
        let product = |one: &[f32], other: &[f32]| one.iter().zip(other).map(|(a, b)| f64::from(a * b)).sum::<f64>();
        for range in matrices(shape) {
            let (one, other) = (&weights[range.clone()], &after[range]);
            let own = product(one, one);
            assert!((product(other, other) / own - 1.0).abs() < 1e-4);
            // Of sizes 0.0884 and 0.05, the cosine is 1 / √(1 + 0.05² · 128).
            assert!((product(one, other) / own - 1.0 / 1.32f64.sqrt()).abs() < 0.02);
        }
        assert_eq!(weights[shape.gains()..], after[shape.gains()..]);
    }
}
