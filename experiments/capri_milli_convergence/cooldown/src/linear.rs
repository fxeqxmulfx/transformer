//! The linear theory of the noise in the margins, from one weight file. AdamW steps by `rate * slope / root`, with `root` the
//! root mean square of the slopes of batches of 2,048 seen triples. A margin with the gradient `g` is then kicked at each
//! update with the variance `rate² g·D C D g / 2048`, for `D = 1 / root` and `C` the second moment of the gradients of single
//! triples. The bend of the loss pulls it back by the share `rate · pull`, with `pull = g·D H D g / g·D g`. `H` is the second
//! derivative of the loss for a linear network and two classes, the answer and the rest.

use crate::measure::{BATCH, DECAY, Reading, gradient, share_out};
use crate::network::{Network, PARAMETERS, Trace};
use crate::task::{HALF, Triple};

const EPSILON: f64 = 1e-8;

/// What the theory says of one margin.
#[derive(Clone, Copy)]
pub struct Motion {
    /// The standard deviation of its change in one update, over the rate.
    pub kick: f64,
    pub pull: f64,
}

impl Motion {
    /// Its standard deviation at rest.
    pub fn spread(&self, rate: f64) -> f64 {
        self.kick * (rate / (2.0 * (self.pull + DECAY))).sqrt()
    }
}

/// The share of `chosen`, in the order of their residuals, that carries `share` of the sum of the residuals.
pub fn heaviest(readings: &[Reading], share: f64, most: usize) -> (Vec<usize>, f64) {
    let mut order: Vec<usize> = (0..readings.len()).collect();
    order.sort_by(|&one, &other| readings[other].residual.total_cmp(&readings[one].residual));
    let total: f64 = readings.iter().map(|reading| reading.residual).sum();
    let mut carried = 0.0;
    let mut count = 0;
    while count < most.min(order.len()) && carried < share * total {
        carried += readings[order[count]].residual;
        count += 1;
    }
    order.truncate(count);
    (order, carried / total)
}

/// The root mean square of the slope of a batch in each number.
fn roots(network: &Network, triples: &[Triple], chosen: &[usize], threads: usize) -> Vec<f64> {
    let parts = share_out(chosen.len(), threads, |indices| {
        let mut trace = Trace::new();
        let mut written = vec![0.0; PARAMETERS];
        let (mut mean, mut square) = (vec![0.0; PARAMETERS], vec![0.0; PARAMETERS]);
        for index in indices {
            gradient(network, triples[chosen[index]], true, &mut trace, &mut written);
            for ((mean, square), slope) in mean.iter_mut().zip(&mut square).zip(&written) {
                *mean += slope / HALF as f64;
                *square += slope * slope / HALF as f64;
            }
        }
        (mean, square)
    });
    let sum = |at: usize| parts.iter().fold((0.0, 0.0), |sum, part| (sum.0 + part.0[at], sum.1 + part.1[at]));
    (0..PARAMETERS).map(sum).map(|(mean, square)| (mean * mean + square / BATCH).sqrt() + EPSILON).collect()
}

fn single(left: &[f32], right: &[f32]) -> f64 {
    const LANES: usize = 32;
    let mut sums = [0f32; LANES];
    for (left, right) in left.chunks_exact(LANES).zip(right.chunks_exact(LANES)) {
        for lane in 0..LANES {
            sums[lane] = left[lane].mul_add(right[lane], sums[lane]);
        }
    }
    sums.iter().map(|&sum| f64::from(sum)).sum()
}

/// The motions of the margins of the triples `asked`. The gradients of the loss are read of the triples `chosen` alone.
pub fn motions(
    network: &Network,
    triples: &[Triple],
    readings: &[Reading],
    chosen: &[usize],
    asked: &[usize],
    threads: usize,
) -> Vec<Motion> {
    let roots = roots(network, triples, chosen, threads);
    let mut slopes: Vec<(usize, Vec<f32>, f64)> = share_out(asked.len(), threads, |indices| {
        let mut trace = Trace::new();
        let mut written = vec![0.0; PARAMETERS];
        let one = |index: usize| {
            gradient(network, triples[asked[index]], false, &mut trace, &mut written);
            let steps: Vec<f32> = written.iter().zip(&roots).map(|(slope, root)| (slope / root) as f32).collect();
            let own = written.iter().zip(&roots).map(|(slope, root)| slope * slope / root).sum::<f64>();
            (index, steps, own)
        };
        indices.into_iter().map(one).collect::<Vec<_>>()
    })
    .into_iter()
    .flatten()
    .collect();
    slopes.sort_by_key(|slope| slope.0);
    let sums = share_out(chosen.len(), threads, |indices| {
        let mut trace = Trace::new();
        let mut written = vec![0.0; PARAMETERS];
        let mut sums = vec![(0.0, 0.0); asked.len()];
        for index in indices {
            let residual = readings[chosen[index]].residual;
            gradient(network, triples[chosen[index]], true, &mut trace, &mut written);
            let narrow: Vec<f32> = written.iter().map(|&slope| slope as f32).collect();
            for (sum, (_, steps, _)) in sums.iter_mut().zip(&slopes) {
                let square = single(&narrow, steps).powi(2) / HALF as f64;
                sum.0 += square / BATCH;
                sum.1 += square * (1.0 - residual) / residual;
            }
        }
        sums
    });
    let total = |index: usize| sums.iter().fold((0.0, 0.0), |sum, part| (sum.0 + part[index].0, sum.1 + part[index].1));
    (0..asked.len())
        .map(|index| {
            let (kick, bend) = total(index);
            Motion { kick: kick.sqrt(), pull: bend / slopes[index].2 }
        })
        .collect()
}
