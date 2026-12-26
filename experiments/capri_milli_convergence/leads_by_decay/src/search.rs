//! The layer of least weight decay that leads by 1 at every seen pair: a search by descent from random starts.
//!
//! The constraints are put into the function by numbers that are raised after each descent (an augmented Lagrangian).
//! What it returns is scaled to a least lead of exactly 1, so its weight decay is one that a layer has, up to rounding.
//! That no layer has less is not shown: the function has many local minima.

use crate::descent::descend;
use crate::layer::Layer;

/// Which pairs `(x, c)` are seen, `x` times the order plus `c`.
#[derive(Clone)]
pub struct Task {
    pub order: usize,
    pub seen: Vec<bool>,
}

impl Task {
    pub fn hiding(order: usize, hidden: &[(usize, usize)]) -> Task {
        let mut seen = vec![true; order * order];
        hidden.iter().for_each(|(first, second)| seen[first * order + second] = false);
        Task { order, seen }
    }

    pub fn answer(&self, pair: usize) -> usize {
        (pair / self.order + pair % self.order) % self.order
    }

    /// The least lead of the answer over another candidate at one pair.
    pub fn lead(&self, scores: &[f64], pair: usize) -> f64 {
        let row = &scores[pair * self.order..][..self.order];
        let answer = self.answer(pair);
        let best = (0..self.order).filter(|candidate| *candidate != answer).map(|candidate| row[candidate]);
        row[answer] - best.fold(f64::NEG_INFINITY, f64::max)
    }

    pub fn least_seen_lead(&self, scores: &[f64]) -> f64 {
        let seen = (0..self.seen.len()).filter(|pair| self.seen[*pair]);
        seen.map(|pair| self.lead(scores, pair)).fold(f64::INFINITY, f64::min)
    }

    /// The leads at the hidden pairs.
    pub fn hidden_leads(&self, scores: &[f64]) -> Vec<f64> {
        (0..self.seen.len()).filter(|pair| !self.seen[*pair]).map(|pair| self.lead(scores, pair)).collect()
    }
}

/// Lowers the weight decay of `layer` with the leads held at 1. `rounds` descents of `steps` steps.
pub fn lower(task: &Task, hidden_aim: Option<f64>, layer: &mut Layer, rounds: usize, steps: usize) {
    let order = task.order;
    let aims: Vec<(usize, f64)> = (0..task.seen.len())
        .filter_map(|pair| if task.seen[pair] { Some((pair, 1.0)) } else { hidden_aim.map(|aim| (pair, aim)) })
        .collect();
    let mut pulls = vec![0.0; order * order * order];
    let mut stiffness = 4.0;
    let mut scores = vec![0.0; order * order * order];
    let mut weighing = vec![0.0; order * order * order];
    let mut last_miss = f64::INFINITY;
    for round in 0..rounds {
        let mut point = std::mem::take(&mut layer.weights);
        let mut held = layer.clone();
        let tolerance = 1e-3 * 0.3f64.powi(round as i32).max(1e-7);
        descend(&mut point, steps, tolerance, |weights, slope| {
            held.weights.clear();
            held.weights.extend_from_slice(weights);
            held.scores(&mut scores);
            let mut value = held.decay();
            weighing.fill(0.0);
            for &(pair, aim) in &aims {
                let answer = pair * order + task.answer(pair);
                for other in pair * order..(pair + 1) * order {
                    if other == answer {
                        continue;
                    }
                    let pull = pulls[other] + stiffness * (aim - scores[answer] + scores[other]);
                    if pull > 0.0 {
                        value += pull * pull / (2.0 * stiffness);
                        weighing[other] += pull;
                        weighing[answer] -= pull;
                    }
                }
            }
            slope.iter_mut().zip(weights).for_each(|(slot, weight)| *slot = 2.0 * weight);
            held.add_slope(&weighing, slope);
            value
        });
        layer.weights = point;
        layer.scores(&mut scores);
        let mut miss = 0.0f64;
        for &(pair, aim) in &aims {
            let answer = pair * order + task.answer(pair);
            for other in pair * order..(pair + 1) * order {
                if other != answer {
                    let short = aim - scores[answer] + scores[other];
                    let before = pulls[other];
                    pulls[other] = (before + stiffness * short).max(0.0);
                    miss = miss.max((pulls[other] - before).abs() / stiffness);
                }
            }
        }
        if miss < 1e-10 {
            break;
        }
        if miss > 0.3 * last_miss {
            stiffness = (stiffness * 3.0).min(1e5);
        }
        last_miss = miss;
    }
}

/// Lowers the mean cross-entropy at the seen pairs plus `coefficient` times the squares of all weights.
pub fn lower_entropy(task: &Task, coefficient: f64, layer: &mut Layer, steps: usize) {
    let mut scores = vec![0.0; task.order.pow(3)];
    let mut weighing = vec![0.0; task.order.pow(3)];
    let mut held = layer.clone();
    descend(&mut layer.weights, steps, 1e-9 * coefficient, |weights, slope| {
        held.weights.clear();
        held.weights.extend_from_slice(weights);
        held.scores(&mut scores);
        let entropy = mean_entropy(task, &scores, &mut weighing);
        slope.iter_mut().zip(weights).for_each(|(slot, weight)| *slot = 2.0 * coefficient * weight);
        held.add_slope(&weighing, slope);
        entropy + coefficient * held.decay()
    });
}

/// The mean cross-entropy at the seen pairs, and in `weighing` its slope in the scores.
fn mean_entropy(task: &Task, scores: &[f64], weighing: &mut [f64]) -> f64 {
    let order = task.order;
    let share = 1.0 / task.seen.iter().filter(|seen| **seen).count() as f64;
    weighing.fill(0.0);
    let mut entropy = 0.0;
    for pair in (0..task.seen.len()).filter(|pair| task.seen[*pair]) {
        let answer = pair * order + task.answer(pair);
        let others = (pair * order..(pair + 1) * order).filter(|other| *other != answer);
        let odds = |other: usize| (scores[other] - scores[answer]).min(700.0).exp();
        let wrong: f64 = others.clone().map(odds).sum();
        entropy += share * wrong.ln_1p();
        others.for_each(|other| weighing[other] = share * odds(other) / (1.0 + wrong));
        weighing[answer] = -share * wrong / (1.0 + wrong);
    }
    entropy
}

/// A layer that a search ended at. `value` is what the search lowered.
pub struct Found {
    pub layer: Layer,
    pub value: f64,
    pub scores: Vec<f64>,
}

impl Found {
    /// The weight decay of the layer when its weights are scaled to a least seen lead of exactly 1.
    pub fn decay_for_lead_one(&self, task: &Task) -> f64 {
        self.layer.least_decay() / task.least_seen_lead(&self.scores).cbrt().powi(2)
    }
}

/// The layer scaled to a least lead of exactly 1, with its weight decay, or nothing if a seen pair is wrong.
pub fn finish(task: &Task, layer: Layer) -> Option<Found> {
    let mut scores = vec![0.0; task.order.pow(3)];
    layer.scores(&mut scores);
    let lead = task.least_seen_lead(&scores);
    if !(lead > 1e-6) {
        return None;
    }
    let layer = layer.scaled(lead.cbrt().recip());
    scores.iter_mut().for_each(|score| *score /= lead);
    Some(Found { value: layer.least_decay(), layer, scores })
}

/// The layer as it is, with its cross-entropy and penalty, or nothing if a seen pair is wrong.
pub fn finish_entropy(task: &Task, coefficient: f64, layer: Layer) -> Option<Found> {
    let mut scores = vec![0.0; task.order.pow(3)];
    layer.scores(&mut scores);
    if !(task.least_seen_lead(&scores) > 0.0) {
        return None;
    }
    let value = mean_entropy(task, &scores, &mut vec![0.0; task.order.pow(3)]) + coefficient * layer.decay();
    Some(Found { value, layer, scores })
}
