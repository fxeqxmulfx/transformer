//! The table of `q = (a / b + c) mod 97`, its random halves, the minibatches and the initial
//! weights. SplitMix64 and the shuffle are those of `experiments/capri_micro_v2/src/data.rs`.

use crate::model::{P, Shape};

/// Triples in each half of the table: `97 · 96 · 97 / 2`.
pub const HALF: usize = P * (P - 1) * P / 2;
/// Triples in a minibatch.
pub const BATCH: usize = 512;

/// A triple `a, b, c` and its answer `q = (a / b + c) mod 97`, as `[a, b, c, q]`.
pub type Row = [u32; 4];

/// SplitMix64.
pub struct Random(pub u64);

impl Random {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    pub fn unit(&mut self) -> f64 {
        (self.next() >> 40) as f64 / 16777216.0
    }

    /// A uniform draw below `bound`, without the bias of a plain remainder.
    pub fn below(&mut self, bound: usize) -> usize {
        let bound = bound as u64;
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let value = self.next();
            if value >= threshold {
                return (value % bound) as usize;
            }
        }
    }

    pub fn shuffle<T>(&mut self, values: &mut [T]) {
        for end in (1..values.len()).rev() {
            let j = self.below(end + 1);
            values.swap(end, j);
        }
    }

    /// `count` draws of a centered Gaussian of deviation `deviation`, by Box–Muller, rounded to
    /// FP32.
    pub fn normals(&mut self, count: usize, deviation: f64) -> Vec<f32> {
        let mut out = Vec::with_capacity(count + 1);
        while out.len() < count {
            let radius = (-2.0 * (1.0 - self.unit()).ln()).sqrt();
            let angle = std::f64::consts::TAU * self.unit();
            out.push((deviation * radius * angle.cos()) as f32);
            out.push((deviation * radius * angle.sin()) as f32);
        }
        out.truncate(count);
        out
    }
}

/// The inverse of each residue modulo 97, and 0 for 0.
pub fn inverses() -> Vec<u32> {
    let p = P as u32;
    (0..p).map(|b| (1..p).find(|i| b * i % p == 1).unwrap_or(0)).collect()
}

/// The `97 · 96 · 97` triples with a nonzero `b`, shuffled by the seed and cut in two halves.
pub struct Split {
    pub train: Vec<Row>,
    pub heldout: Vec<Row>,
}

impl Split {
    pub fn new(seed: u32) -> Self {
        let (p, inverse) = (P as u32, inverses());
        let mut rows = Vec::with_capacity(2 * HALF);
        for a in 0..p {
            for b in 1..p {
                for c in 0..p {
                    rows.push([a, b, c, (a * inverse[b as usize] + c) % p]);
                }
            }
        }
        Random(u64::from(seed) ^ 0x6d69786564000001).shuffle(&mut rows);
        let heldout = rows.split_off(HALF);
        Self { train: rows, heldout }
    }
}

/// The minibatches of a run: `BATCH` triples of the training half per update, drawn uniformly and
/// with replacement, from a generator of their own.
pub struct Batches(Random);

impl Batches {
    pub fn new(seed: u32) -> Self {
        Self(Random(u64::from(seed) ^ 0x6d69786564000002))
    }

    pub fn draw(&mut self, train: &[Row]) -> Vec<Row> {
        (0..BATCH).map(|_| train[self.0.below(train.len())]).collect()
    }
}

/// Capri Initialization v1: the table, Q, K, V, the output projection and Up from `N(0, 1/width)`,
/// Down from `N(0, 1/ffn)`, the SSMax gains 1 and the LeRoPE offsets 0, in the order of `Shape`.
pub fn initial(seed: u32, shape: Shape) -> Vec<f32> {
    let Shape { width: w, ffn: h, layers, heads } = shape;
    let mut random = Random(u64::from(seed) ^ 0x6d69786564000003);
    let (wide, hidden) = (1.0 / (w as f64).sqrt(), 1.0 / (h as f64).sqrt());
    let mut weights = random.normals(P * w, wide);
    for _ in 0..layers {
        weights.extend(random.normals(4 * w * w + h * w, wide));
        weights.extend(random.normals(w * h, hidden));
    }
    weights.extend(std::iter::repeat_n(1.0, layers * heads));
    weights.extend(std::iter::repeat_n(0.0, shape.bands()));
    assert_eq!(weights.len(), shape.parameters());
    weights
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    /// Each triple with a nonzero `b` is in exactly one half, with its right answer.
    #[test]
    fn the_halves_split_the_table() {
        let split = Split::new(0);
        assert_eq!((split.train.len(), split.heldout.len()), (HALF, HALF));
        let p = P as u32;
        let all: HashSet<_> = split.train.iter().chain(&split.heldout).copied().collect();
        assert_eq!(all.len(), 2 * HALF);
        for &[a, b, c, q] in &all {
            assert!(a < p && 0 < b && b < p && c < p);
            assert_eq!((b * ((q + p - c) % p)) % p, a, "{a} / {b} + {c} = {q}");
        }
        assert_ne!(Split::new(1).train[..8], split.train[..8]);
    }

    /// The weights fall in the order and with the scales of `Shape`.
    #[test]
    fn initial_weights_follow_the_shape() {
        let shape = Shape { width: 32, heads: 2, ffn: 64, layers: 2 };
        let w = initial(3, shape);
        let rms = |range: std::ops::Range<usize>| {
            (w[range.clone()].iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / range.len() as f64).sqrt()
        };
        assert!((rms(shape.up(1)..shape.down(1)) * 32f64.sqrt() - 1.0).abs() < 0.05);
        assert!((rms(shape.down(1)..shape.gains()) * 64f64.sqrt() - 1.0).abs() < 0.05);
        assert!(w[shape.gains()..shape.offsets()].iter().all(|&g| g == 1.0));
        assert!(w[shape.offsets()..].iter().all(|&o| o == 0.0));
    }
}
