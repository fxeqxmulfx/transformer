//! Training of the product model in binary64: gradient descent or the network's AdamW, whole batches or drawn ones.

use super::network::{GROUPS, Loss, Shape, Start, backward, forward, of_batch, slope};
use super::parts::{Parts, right};
use super::plant::Wave;
use super::task::{PARTS, Task};
use crate::data::Random;
use serde_json::{Value, json};
use std::io::Write;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Optimizer {
    /// `weight ← weight − rate · (gradient + decay · weight)`.
    Descent,
    /// The network's: `β = (0.9, 0.98)`, `ε = 10⁻⁸`, and the shrink `1 − rate · decay` apart from the gradient.
    Adam,
}

#[derive(Clone, Copy, Debug)]
pub struct Setting {
    pub zero: bool,
    pub hidden: usize,
    /// The share of the triples of the other pairs that is trained on.
    pub share: f64,
    pub shape: Shape,
    pub start: Start,
    pub loss: Loss,
    pub optimizer: Optimizer,
    pub rate: f64,
    pub decay: f64,
    /// Triples of a batch, drawn with replacement; 0 for all triples trained on.
    pub batch: usize,
    pub warmup: usize,
    pub updates: usize,
    pub report: usize,
    /// After this update the rate and the decay are `then_rate` and `then_decay`.
    pub then: Option<(usize, f64, f64)>,
    /// The units of the sum are 0 up to this update, at which they get their first weights.
    pub implant: usize,
    /// Keep the weights of this update.
    pub snapshot: usize,
    /// Stop at the first report with every hidden triple right for this many reports.
    pub hold: usize,
    /// The standstill ends at the first of two reports in a row with this share of the held-out triples right.
    pub exit: f64,
    /// At this update, if it is not 0, a wave of the size `plant_size` is put into `plant_count` products of the division each,
    /// see [`super::plant`]; with `sham` waves that the loss does not push.
    pub plant: usize,
    pub plant_size: f64,
    pub plant_count: usize,
    pub sham: bool,
}

/// The shares of right answers whose first report the summary names.
pub const MARKS: [f64; 5] = [0.1, 0.5, 0.9, 0.99, 1.0];

/// The state of the optimizer.
pub struct Steps {
    optimizer: Optimizer,
    mean: Vec<f64>,
    square: Vec<f64>,
    updates: i32,
}

impl Steps {
    pub fn new(optimizer: Optimizer, weights: usize) -> Self {
        let size = if optimizer == Optimizer::Adam { weights } else { 0 };
        Self { optimizer, mean: vec![0.0; size], square: vec![0.0; size], updates: 0 }
    }

    pub fn update(&mut self, weights: &mut [f64], gradient: &[f64], rate: f64, decay: f64) {
        self.updates += 1;
        let shrink = 1.0 - rate * decay;
        if self.optimizer == Optimizer::Descent {
            weights.iter_mut().zip(gradient).for_each(|(weight, push)| *weight = shrink * *weight - rate * push);
            return;
        }
        let step = rate / (1.0 - 0.9f64.powi(self.updates));
        let root = 1.0 / (1.0 - 0.98f64.powi(self.updates)).sqrt();
        for (((weight, push), mean), square) in
            weights.iter_mut().zip(gradient).zip(&mut self.mean).zip(&mut self.square)
        {
            *mean = 0.9 * *mean + 0.1 * push;
            *square = 0.98 * *square + 0.02 * push * push;
            *weight = shrink * *weight - step * *mean / (square.sqrt() * root + 1e-8);
        }
    }
}

/// A run: its first and last weights, a line for each report, and a summary.
pub struct Run {
    /// The first weights, and those of the report that `Setting::snapshot` names.
    pub kept: Vec<(usize, Vec<f64>)>,
    pub reports: Vec<Value>,
    pub summary: Value,
}

pub fn train(setting: &Setting, seed: u64, order: u64, out: Option<&mut dyn Write>) -> Run {
    let shape = setting.shape;
    let task = Task::new(shape.prime, setting.zero, setting.hidden, setting.share, seed);
    let mut weights = shape.initial(setting.start, seed);
    let mut steps = Steps::new(setting.optimizer, weights.len());
    let mut random = Random(order ^ 0x736d616c6c000003);
    let mut counts = vec![0.0; task.part.len()];
    task.trained.iter().for_each(|&triple| counts[triple] = 1.0 / task.trained.len() as f64);
    let (mut reports, mut out) = (Vec::new(), out);
    let mut first = vec![[None; MARKS.len()]; PARTS.len()];
    let mut held = 0;
    // The first of the reports in a row above `Setting::exit`, and how many they are.
    let mut above = (0, 0);
    let mut standstill = None;
    let count = if setting.plant > 0 { setting.plant_count } else { 0 };
    let waves = Wave::several(&shape, seed, setting.sham, count);
    // Units of 0 have no gradient, so they stay 0.
    let units = shape.ranges()[3].start..weights.len();
    let mut waiting = Vec::new();
    if setting.implant > 0 {
        waiting = weights[units.clone()].to_vec();
        weights[units.clone()].fill(0.0);
    }
    let mut kept = vec![(0, weights.clone())];
    for update in 0..=setting.updates {
        if update == setting.implant && update > 0 {
            weights[units.clone()].copy_from_slice(&waiting);
        }
        if update == setting.snapshot && update > 0 {
            kept.push((update, weights.clone()));
        }
        if update == setting.plant {
            waves.iter().for_each(|wave| wave.put(&mut weights, setting.plant_size));
        }
        if update % setting.report == 0 {
            let pass = forward(&shape, &task, &weights);
            let mut line = report(&shape, &task, &weights, &pass, update, setting.loss);
            if !waves.is_empty() {
                line["planted"] = json!(waves.iter().map(|wave| wave.sizes(&weights)).collect::<Vec<_>>());
            }
            if line["held"].as_f64().unwrap_or(-1.0) < setting.exit || update <= setting.plant {
                above = (0, 0);
            } else {
                above = (if above.1 == 0 { update } else { above.0 }, above.1 + 1);
            }
            if above.1 == 2 && standstill.is_none() {
                standstill = Some(above.0);
            }
            for (first, name) in first.iter_mut().zip(["trained", "held", "hidden"]) {
                let share = line[name].as_f64().unwrap_or(-1.0);
                for (first, mark) in first.iter_mut().zip(MARKS) {
                    if share >= mark && first.is_none() {
                        *first = Some(update);
                    }
                }
            }
            held = if line["hidden"].as_f64() == Some(1.0) && line["trained"].as_f64() == Some(1.0) {
                held + 1
            } else {
                0
            };
            if let Some(out) = out.as_deref_mut() {
                writeln!(out, "{line}").unwrap();
            }
            reports.push(line);
            let last = reports.last().unwrap()["loss"].as_f64();
            if (setting.hold > 0 && held >= setting.hold) || last.is_none_or(|loss| !loss.is_finite()) {
                break;
            }
        }
        if update == setting.updates {
            break;
        }
        let gradient = if setting.batch > 0 {
            let draw = |_| task.trained[random.below(task.trained.len())];
            of_batch(setting.loss, &shape, &task, &weights, &(0..setting.batch).map(draw).collect::<Vec<_>>())
        } else {
            let mut pass = forward(&shape, &task, &weights);
            let mut scores = std::mem::take(&mut pass.scores);
            slope(setting.loss, &task, &mut scores, &counts);
            backward(&shape, &task, &weights, &pass, &scores)
        };
        let (rate, decay) = match setting.then {
            Some((after, rate, decay)) if update >= after => (rate, decay),
            _ => (setting.rate, setting.decay),
        };
        let warm = if setting.warmup == 0 { 1.0 } else { ((update + 1) as f64 / setting.warmup as f64).min(1.0) };
        steps.update(&mut weights, &gradient, rate * warm, decay);
    }
    let summary = json!({
        "seed": seed, "order": order,
        "marks": MARKS, "trained": first[0], "held": first[1], "hidden": first[2], "standstill": standstill,
        "last": reports.last(),
    });
    Run { kept, reports, summary }
}

fn report(
    shape: &Shape,
    task: &Task,
    weights: &[f64],
    pass: &super::network::Forward,
    update: usize,
    loss: Loss,
) -> Value {
    let shares = PARTS.map(|part| right(task, &pass.scores, part));
    let mut counts = vec![0.0; task.part.len()];
    task.trained.iter().for_each(|&triple| counts[triple] = 1.0 / task.trained.len() as f64);
    let loss = slope(loss, task, &mut pass.scores.clone(), &counts);
    let parts = Parts::of(shape, task, pass);
    // The length of each unit of the sum.
    let [reader, shift, writer] = [3, 4, 5].map(|group| &weights[shape.ranges()[group].clone()]);
    let square = |row: &[f64]| row.iter().map(|weight| weight * weight).sum::<f64>();
    let rows =
        reader.chunks_exact(shape.division).zip(shift.chunks_exact(shape.prime)).zip(writer.chunks_exact(shape.prime));
    let units: Vec<f64> =
        rows.map(|((reader, shift), writer)| (square(reader) + square(shift) + square(writer)).sqrt()).collect();
    let sizes: serde_json::Map<String, Value> = GROUPS
        .iter()
        .zip(shape.ranges())
        .filter(|(_, range)| !range.is_empty())
        .map(|(name, range)| {
            let size = range.len() as f64;
            (name.to_string(), json!((weights[range].iter().map(|weight| weight * weight).sum::<f64>() / size).sqrt()))
        })
        .collect();
    json!({
        "update": update, "loss": loss,
        "trained": shares[0], "held": shares[1], "hidden": shares[2],
        "table": parts.table, "clock": parts.clock, "tableWaves": parts.table_waves, "clockWaves": parts.clock_waves,
        "shape": parts.shape, "rest": parts.rest, "wrong": parts.wrong, "pairs": parts.pairs, "quotient": parts.quotient, "sizes": sizes, "units": units,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The first step of AdamW is the rate against each gradient's sign, after the shrink.
    #[test]
    fn the_first_step_is_the_rate() {
        let mut steps = Steps::new(Optimizer::Adam, 2);
        let mut weights = vec![1.0, -2.0];
        steps.update(&mut weights, &[3.0, -0.5], 0.01, 0.1);
        assert!((weights[0] - (0.999 - 0.01)).abs() < 1e-9 && (weights[1] - (-1.998 + 0.01)).abs() < 1e-9);
    }
}
