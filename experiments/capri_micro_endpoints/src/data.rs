//! The seeded task of `src/Transformer/Rotate90/Reference/FirstHit.lean` (after
//! `experiments/capri_nano/src/data.rs`): the SplitMix64 split, the minibatch order and the
//! Box–Muller draws of `CapriMini.Projected.initialWeights`.

use crate::model::{SHAPE, VOCAB};

pub const HALF: usize = 4656;
pub const BATCH: usize = 512;

#[derive(Clone)]
pub struct Random(pub u64);

impl Random {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    /// `Reference.drawIndex`: reject the words below `2^64 mod bound`.
    fn index(&mut self, bound: u64) -> usize {
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let w = self.next();
            if w >= threshold {
                return (w % bound) as usize;
            }
        }
    }
    /// `Reference.shuffle`: descending Fisher–Yates swaps.
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for last in (1..v.len()).rev() {
            let j = self.index(last as u64 + 1);
            v.swap(last, j);
        }
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 40) as f64 / 16777216.0
    }
    /// `Reference.normalEntry` for offsets `0, …, n - 1`.
    pub fn normals(&mut self, n: usize, sd: f64) -> Vec<f64> {
        let mut out = Vec::with_capacity(n + 1);
        while out.len() < n {
            let (u, v) = (self.unit(), self.unit());
            let r = sd * (-2.0 * (1.0 - u).ln()).sqrt();
            let a = 2.0 * std::f64::consts::PI * v;
            out.push(r * a.cos());
            out.push(r * a.sin());
        }
        out.truncate(n);
        out
    }
}

/// A numerator, a nonzero denominator and their quotient.
pub type Row = [usize; 3];

/// Slot `96 a + b - 1` holds `a / b`, as `Reference.operands`.
pub fn table() -> Vec<Row> {
    let mut rows = Vec::new();
    for a in 0..VOCAB {
        for b in 1..VOCAB {
            rows.push([a, b, crate::model::label(a, b)]);
        }
    }
    rows
}

/// `Reference.splitOrder`: the first half of the shuffled table trains, the rest is held out.
pub fn split(seed: u32) -> (Vec<Row>, Vec<Row>) {
    let mut rows = table();
    Random(u64::from(seed) ^ 0x73706c6974730002).shuffle(&mut rows);
    let heldout = rows.split_off(HALF);
    (rows, heldout)
}

/// `Reference.firstEpoch` and `CapriMini.scheduledBatch`: reshuffle at each epoch boundary,
/// then nine batches of 512 and one of 48.
pub struct Sampler {
    rng: Random,
    order: Vec<usize>,
    next: usize,
}

impl Sampler {
    pub fn new(seed: u32, rows: usize) -> Self {
        Self { rng: Random(u64::from(seed) ^ 0x6261746368657303), order: (0..rows).collect(), next: rows }
    }
    pub fn next(&mut self) -> &[usize] {
        let n = self.order.len();
        if self.next == n {
            self.rng.shuffle(&mut self.order);
            self.next = 0;
        }
        let start = self.next;
        self.next = (start + BATCH).min(n);
        &self.order[start..self.next]
    }
}

/// `initialWeights 8 16 4 seed`: every variance of W16/D4/FFN16 is `2 / 16`.
pub fn initial(seed: u32) -> Vec<f64> {
    Random(u64::from(seed) ^ 0x73696d706c650004).normals(SHAPE.len(), (2.0 / 16.0f64).sqrt())
}
