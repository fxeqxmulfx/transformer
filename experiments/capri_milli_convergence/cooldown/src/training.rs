//! AdamW of `../capri_milli_v2/capri_milli_v2.cu` on the processor from a weight file and with empty moments:
//! `β = (0.9, 0.98)`, `ε = 10⁻⁸`, the decay of the table and the matrices, the gradient of the offsets capped at 1. The gradient is made in
//! FP32 (`batch`), all else in binary64.

use crate::batch::{PACK, Pass};
use crate::measure::{DECAY, readings, share_out};
use crate::network::{BANDS, DECAYED, Network, PARAMETERS};
use crate::random::Random;
use crate::task::Triple;

const WINDOWS: usize = 2048;
const FIRST_KEPT: f64 = 0.9;
const SECOND_KEPT: f64 = 0.98;
const EPSILON: f64 = 1e-8;

/// The weights and moments of a training.
#[derive(Clone)]
pub struct Training {
    pub weights: Vec<f64>,
    first: Vec<f64>,
    second: Vec<f64>,
    updates: i32,
}

impl Training {
    pub fn new(weights: Vec<f64>) -> Self {
        Self { weights, first: vec![0.0; PARAMETERS], second: vec![0.0; PARAMETERS], updates: 0 }
    }

    /// One update on `WINDOWS` triples drawn from `triples` with replacement.
    pub fn update(&mut self, triples: &[Triple], rate: f64, random: &mut Random, threads: usize) {
        let batch: Vec<Triple> = (0..WINDOWS).map(|_| triples[random.below(triples.len())]).collect();
        let network = Network::new(std::mem::take(&mut self.weights));
        let pass = Pass::new(&network);
        let parts = share_out(WINDOWS / PACK, threads, |packs| {
            let mut sum = vec![0f32; PARAMETERS];
            packs.into_iter().for_each(|pack| pass.add_gradient(&batch[pack * PACK..(pack + 1) * PACK], &mut sum));
            sum
        });
        self.weights = network.weights;
        let slope = |at: usize| parts.iter().map(|part| f64::from(part[at])).sum::<f64>() / WINDOWS as f64;
        let mut slopes: Vec<f64> = (0..PARAMETERS).map(slope).collect();
        let offsets = &mut slopes[PARAMETERS - BANDS..];
        let norm = offsets.iter().map(|slope| slope * slope).sum::<f64>().sqrt();
        offsets.iter_mut().for_each(|slope| *slope /= norm.max(1.0));
        self.updates += 1;
        let first_full = 1.0 - FIRST_KEPT.powi(self.updates);
        let second_full = 1.0 - SECOND_KEPT.powi(self.updates);
        for (at, &slope) in slopes.iter().enumerate() {
            self.first[at] += (1.0 - FIRST_KEPT) * (slope - self.first[at]);
            self.second[at] += (1.0 - SECOND_KEPT) * (slope * slope - self.second[at]);
            if at < DECAYED {
                self.weights[at] *= 1.0 - rate * DECAY;
            }
            let root = (self.second[at] / second_full).sqrt() + EPSILON;
            self.weights[at] -= rate * self.first[at] / first_full / root;
        }
    }

    /// How many of `triples` are answered wrong, and their mean loss.
    pub fn score(&self, triples: &[Triple], threads: usize) -> (usize, f64) {
        let read = readings(&Network::new(self.weights.clone()), triples, threads);
        let loss: f64 = read.iter().map(|reading| reading.loss).sum();
        (read.iter().filter(|reading| reading.margin <= 0.0).count(), loss / triples.len() as f64)
    }
}
