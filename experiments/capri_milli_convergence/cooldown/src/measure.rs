//! What one weight file says of the seen triples.

use crate::network::{DECAYED, Network, Trace, WIDTH};
use crate::task::{PRIME, Triple};

/// The windows of an update.
pub const BATCH: f64 = 2048.0;
pub const DECAY: f64 = 0.01;

/// Splits `0..count` among `threads` threads and gathers what they return.
pub fn share_out<Part: Send>(count: usize, threads: usize, work: impl Fn(Vec<usize>) -> Part + Sync) -> Vec<Part> {
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|thread| {
                let work = &work;
                scope.spawn(move || work((thread..count).step_by(threads).collect()))
            })
            .collect();
        handles.into_iter().map(|handle| handle.join().expect("a thread stopped")).collect()
    })
}

/// The class with the largest score but for the answer, and by how much the answer leads it.
fn lead(scores: &[f64; PRIME], answer: usize) -> (usize, f64) {
    let rivals = (0..PRIME).filter(|&class| class != answer);
    let rival = rivals.max_by(|&one, &other| scores[one].total_cmp(&scores[other])).expect("97 classes");
    (rival, scores[answer] - scores[rival])
}

/// The margin of a triple, its residual `1 - p` for the probability `p` of the answer, and its loss `-log p`.
#[derive(Clone, Copy, Default)]
pub struct Reading {
    pub margin: f64,
    pub residual: f64,
    pub loss: f64,
}

pub fn readings(network: &Network, triples: &[Triple], threads: usize) -> Vec<Reading> {
    let parts = share_out(triples.len(), threads, |indices| {
        let mut trace = Trace::new();
        let read = |index: usize| {
            let [a, b, c, answer] = triples[index];
            network.forward([a, b, c], &mut trace);
            let right = trace.scores[answer];
            let others = (0..PRIME).filter(|&class| class != answer);
            let odds: f64 = others.map(|class| (trace.scores[class] - right).exp()).sum();
            let margin = lead(&trace.scores, answer).1;
            (index, Reading { margin, residual: odds / (1.0 + odds), loss: odds.ln_1p() })
        };
        indices.into_iter().map(read).collect::<Vec<_>>()
    });
    let mut all = vec![Reading::default(); triples.len()];
    parts.into_iter().flatten().for_each(|(index, reading)| all[index] = reading);
    all
}

/// The gradient of the loss of a triple, or of its margin.
pub fn gradient(network: &Network, triple: Triple, of_loss: bool, trace: &mut Trace, written: &mut [f64]) {
    let [a, b, c, answer] = triple;
    network.forward([a, b, c], trace);
    let mut slopes = [0.0; PRIME];
    if of_loss {
        let top = trace.scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = trace.scores.iter().map(|score| (score - top).exp()).sum();
        for (slope, score) in slopes.iter_mut().zip(&trace.scores) {
            *slope = (score - top).exp() / total;
        }
        slopes[answer] = 0.0;
        slopes[answer] = -slopes.iter().sum::<f64>();
    } else {
        slopes[lead(&trace.scores, answer).0] = -1.0;
        slopes[answer] = 1.0;
    }
    network.backward([a, b, c], trace, &slopes, written);
}

/// The mean squares of the decayed numbers: of the table and of the 24 matrices.
pub fn squares(network: &Network) -> Vec<f64> {
    let square = |part: &[f64]| part.iter().map(|number| number * number).sum::<f64>() / part.len() as f64;
    let table = PRIME * WIDTH;
    let mut parts = vec![square(&network.weights[..table])];
    parts.extend(network.weights[table..DECAYED].chunks_exact(WIDTH * WIDTH).map(square));
    parts
}

/// The values below which the shares `at` of `values` lie.
pub fn quantiles(values: impl Iterator<Item = f64>, at: &[f64]) -> Vec<f64> {
    let mut sorted: Vec<f64> = values.collect();
    sorted.sort_by(f64::total_cmp);
    at.iter().map(|share| sorted[((sorted.len() - 1) as f64 * share) as usize]).collect()
}
