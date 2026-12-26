//! The table of `q = (a / b + c) mod 97`, its random halves, the minibatches and the initial
//! weights. SplitMix64 and the shuffle are those of `experiments/capri_micro_v2/src/data.rs`.

use crate::model::{P, Shape};

/// Triples in each half of the table: `97 · 96 · 97 / 2`.
pub const HALF: usize = P * (P - 1) * P / 2;
/// Triples in a minibatch.
pub const BATCH: usize = 512;

/// A triple `a, b, c` and its answer `q = (a / b + c) mod 97`, as `[a, b, c, q]`.
pub type Row = [u32; 4];

/// The tokens past the 97 numbers of the windows `BOS a op b q EOS` of `recipe --quotient-and-sum`,
/// whose table has `TOKENS` rows and which have `OP_POSITIONS` positions.
pub const BOS: u32 = 97;
pub const EOS: u32 = 98;
pub const OVER: u32 = 99;
pub const PLUS: u32 = 100;
pub const TOKENS: usize = 101;
pub const OP_POSITIONS: usize = 6;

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

/// `mix64` of `capri_milli_v2.cu`: SplitMix64's step from `z`.
pub fn mix64(z: u64) -> u64 {
    Random(z).next()
}

/// The table of `capri_milli_v2.cu --divide` and its halves, as that program makes them from its
/// seed: the triples by `a`, then `b` from 1, then `c`, shuffled by Fisher–Yates with
/// `mix64(++state)`, `state` the seed xor `0x6469766964650001`, the first half seen in training
/// and the second held out; and the 9,312 pairs `(a, b)` as triples `(a, b, 0, a / b)`.
pub struct Divide {
    pub seen: Vec<Row>,
    pub held: Vec<Row>,
    pub pairs: Vec<Row>,
    /// The triples of the pairs `(x, c)` that [`Divide::hiding`] hides whole, the end of `held`;
    /// empty otherwise.
    pub hidden: Vec<Row>,
}

impl Divide {
    pub fn new(seed: u64) -> Self {
        let (p, inverse) = (P as u32, inverses());
        let (mut triples, mut pairs) = (Vec::with_capacity(2 * HALF), Vec::new());
        for a in 0..p {
            for b in 1..p {
                pairs.push([a, b, 0, a * inverse[b as usize] % p]);
                for c in 0..p {
                    triples.push([a, b, c, (a * inverse[b as usize] + c) % p]);
                }
            }
        }
        let mut state = seed ^ 0x6469766964650001;
        for i in (1..triples.len()).rev() {
            state = state.wrapping_add(1);
            triples.swap(i, (mix64(state) % (i as u64 + 1)) as usize);
        }
        let held = triples.split_off(HALF);
        Self { seen: triples, held, pairs, hidden: Vec::new() }
    }

    /// The halves of [`Divide::new`] with every triple of `count` pairs `(x, c)` of quotient and
    /// shift held out: the pairs are the first `count` of the 9,409 shuffled by the seed, their
    /// triples of the seen half move to the held-out one, and as many held-out triples of the
    /// other pairs, from its end, move to the seen half in their place. The halves keep their
    /// size; the held-out half keeps its other triples first, in their order, and ends with
    /// `hidden`, the triples of the hidden pairs, shuffled.
    pub fn hiding(seed: u64, count: usize) -> Self {
        // The pair of a triple `(a, b, c, q)`: `x = q − c` and `c`.
        Self::hiding_by(seed, count, |&[_, _, c, q]| (q as usize + P - c as usize) % P * P + c as usize)
    }

    /// [`Divide::hiding`] with other pairs, a triple's by its number `pair` below `97 · 97`.
    pub fn hiding_by(seed: u64, count: usize, pair: impl Fn(&Row) -> usize) -> Self {
        let mut data = Self::new(seed);
        if count == 0 {
            return data;
        }
        let mut order: Vec<usize> = (0..P * P).collect();
        Random(seed ^ 0x6869646570616972).shuffle(&mut order);
        let mut chosen = vec![false; P * P];
        order[..count].iter().for_each(|&i| chosen[i] = true);
        let hidden = |row: &Row| chosen[pair(row)];
        let (moved, kept): (Vec<Row>, Vec<Row>) = data.seen.into_iter().partition(hidden);
        let (mut away, mut others): (Vec<Row>, Vec<Row>) = data.held.into_iter().partition(hidden);
        let back = others.split_off(others.len() - moved.len());
        away.extend(moved);
        Random(seed ^ 0x6869646570616973).shuffle(&mut away);
        data.seen = kept.into_iter().chain(back).collect();
        data.held = others.into_iter().chain(away.iter().copied()).collect();
        data.hidden = away;
        data
    }
}

/// The pairs of `Divide`, `(a, b, 0, a / b)`, shuffled by the seed and cut in two halves: the
/// first trained on, the second held out.
pub fn pair_halves(pairs: &[Row], seed: u64) -> (Vec<Row>, Vec<Row>) {
    let mut rows = pairs.to_vec();
    Random(seed ^ 0x7061697273000001).shuffle(&mut rows);
    let held = rows.split_off(rows.len() / 2);
    (rows, held)
}

/// The index in the seen half of window `w` of update `step`, counted from 0, of `windows` an
/// update, as `triple_windows` of `capri_milli_v2.cu` draws it.
pub fn drawn(seed: u64, step: u64, windows: usize, w: usize, count: usize) -> usize {
    (mix64(seed ^ mix64(step * windows as u64 + w as u64)) % count as u64) as usize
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
    let Shape { width: w, ffn: h, layers, heads, tokens, .. } = shape;
    let mut random = Random(u64::from(seed) ^ 0x6d69786564000003);
    let (wide, hidden) = (1.0 / (w as f64).sqrt(), 1.0 / (h as f64).sqrt());
    let mut weights = random.normals(tokens * w, wide);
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

    /// The halves of `capri_milli_v2.cu --divide` split the table, the pairs answer `a / b` and split
    /// in two halves, and the draws fall in the seen half and change with the update.
    #[test]
    fn the_cuda_halves_split_the_table() {
        let data = Divide::new(0);
        assert_eq!((data.seen.len(), data.held.len(), data.pairs.len()), (HALF, HALF, P * (P - 1)));
        let all: HashSet<_> = data.seen.iter().chain(&data.held).copied().collect();
        assert_eq!(all, Split::new(0).train.iter().chain(&Split::new(0).heldout).copied().collect());
        let p = P as u32;
        assert!(data.pairs.iter().all(|&[a, b, c, q]| c == 0 && b * q % p == a));
        assert_ne!(Divide::new(1).seen[..8], data.seen[..8]);
        let (trained, held) = pair_halves(&data.pairs, 0);
        assert_eq!((trained.len(), held.len()), (P * (P - 1) / 2, P * (P - 1) / 2));
        let both: HashSet<_> = trained.iter().chain(&held).copied().collect();
        assert_eq!(both, data.pairs.iter().copied().collect());
        assert_ne!(pair_halves(&data.pairs, 1).0[..8], trained[..8]);
        let first: Vec<_> = (0..8).map(|w| drawn(0, 0, 512, w, HALF)).collect();
        assert!(first.iter().all(|&i| i < HALF));
        assert_ne!(first, (0..8).map(|w| drawn(0, 1, 512, w, HALF)).collect::<Vec<_>>());
    }

    /// The weights fall in the order and with the scales of `Shape`.
    #[test]
    fn initial_weights_follow_the_shape() {
        let shape = Shape::new(32, 2, 64, 2);
        let w = initial(3, shape);
        let rms = |range: std::ops::Range<usize>| {
            (w[range.clone()].iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / range.len() as f64).sqrt()
        };
        assert!((rms(shape.up(1)..shape.down(1)) * 32f64.sqrt() - 1.0).abs() < 0.05);
        assert!((rms(shape.down(1)..shape.gains()) * 64f64.sqrt() - 1.0).abs() < 0.05);
        assert!(w[shape.gains()..shape.offsets()].iter().all(|&g| g == 1.0));
        assert!(w[shape.offsets()..].iter().all(|&o| o == 0.0));
    }

    #[test]
    fn hiding_holds_out_whole_pairs_and_keeps_the_halves() {
        let (plain, hiding) = (Divide::new(3), Divide::hiding(3, 500));
        assert_eq!((hiding.seen.len(), hiding.held.len()), (HALF, HALF));
        assert_eq!(hiding.hidden.len(), 500 * 96);
        let pair = |&[_, _, c, q]: &Row| (q as usize + P - c as usize) % P * P + c as usize;
        let mut hidden = vec![false; P * P];
        hiding.hidden.iter().for_each(|r| hidden[pair(r)] = true);
        assert_eq!(hidden.iter().filter(|&&h| h).count(), 500);
        assert!(hiding.seen.iter().all(|r| !hidden[pair(r)]));
        assert_eq!(&hiding.held[HALF - hiding.hidden.len()..], &hiding.hidden[..]);
        // The other held-out triples keep their order: a prefix of those of the plain split.
        let others: Vec<Row> = plain.held.iter().copied().filter(|r| !hidden[pair(r)]).collect();
        assert_eq!(&hiding.held[..HALF - hiding.hidden.len()], &others[..HALF - hiding.hidden.len()]);
        // Every triple is in one half.
        let mut all: Vec<Row> = hiding.seen.iter().chain(&hiding.held).copied().collect();
        all.sort_unstable();
        all.dedup();
        assert_eq!(all.len(), 2 * HALF);
        assert_eq!(Divide::hiding(3, 0).held, plain.held);
    }
}
