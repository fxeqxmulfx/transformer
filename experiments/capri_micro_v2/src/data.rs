//! Division modulo 97: the split, the minibatches and the initial weights of
//! `experiments/rotate90_analytic` (`data.rs`, `micro.rs`), draw for draw, so that a run here and
//! one of `rotate90-analytic capri-micro-v2` start from the same weights and see the same batches.
//! SplitMix64 and the shuffle are those that file ports from the grokking repository.

/// The modulus, and the number of tokens and classes.
pub const P: usize = 97;
/// Equations in each half of the table.
pub const HALF: usize = 4656;
/// Equations in a minibatch: an epoch is nine of them and one of 48.
pub const BATCH: usize = 512;

/// An equation `a / b = q (mod 97)`, as `[a, b, q]`.
pub type Row = [u32; 3];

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

    pub fn shuffle<T>(&mut self, values: &mut [T]) {
        for end in (1..values.len()).rev() {
            let bound = (end + 1) as u64;
            let threshold = bound.wrapping_neg() % bound;
            let j = loop {
                let value = self.next();
                if value >= threshold {
                    break (value % bound) as usize;
                }
            };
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

/// The 9,312 equations with a nonzero divisor, shuffled by the seed and cut in two halves.
pub struct Split {
    pub train: Vec<Row>,
    pub heldout: Vec<Row>,
}

impl Split {
    pub fn new(seed: u32) -> Self {
        let prime = P as u32;
        let inverses: Vec<_> = (1..prime).map(|b| (1..prime).find(|i| (b * i) % prime == 1).unwrap()).collect();
        let mut rows = Vec::with_capacity(2 * HALF);
        for a in 0..prime {
            for (i, inv) in inverses.iter().enumerate() {
                rows.push([a, i as u32 + 1, a * inv % prime]);
            }
        }
        Random(u64::from(seed) ^ 0x73706c6974730002).shuffle(&mut rows);
        let heldout = rows.split_off(HALF);
        Self { train: rows, heldout }
    }
}

/// The minibatches: each epoch a new order of the training half, cut in runs of `BATCH`.
pub struct Sampler {
    rng: Random,
    order: Vec<usize>,
    next: usize,
}

impl Sampler {
    pub fn new(seed: u32, rows: usize) -> Self {
        assert!(rows > 0);
        Self { rng: Random(u64::from(seed) ^ 0x6261746368657303), order: (0..rows).collect(), next: rows }
    }

    pub fn next(&mut self) -> &[usize] {
        let rows = self.order.len();
        if self.next == rows {
            self.rng.shuffle(&mut self.order);
            self.next = 0;
        }
        let start = self.next;
        self.next = (start + BATCH).min(rows);
        &self.order[start..self.next]
    }
}

/// Capri Initialization v1 (`initial_v1` of `rotate90_analytic/src/micro.rs`): the table and each
/// `Up` of variance `1/width`, each `Down` of variance `1/hidden`, drawn in that order.
pub fn initial(seed: u32, width: usize, depth: usize, hidden: usize) -> Vec<f32> {
    let mut rng = Random(u64::from(seed) ^ 0x73696d706c650004);
    let residual = (1.0 / width as f64).sqrt();
    let inner = (1.0 / hidden as f64).sqrt();
    let mut weights = rng.normals(P * width, residual);
    for _ in 0..depth {
        weights.extend(rng.normals(width * hidden, residual));
        weights.extend(rng.normals(width * hidden, inner));
    }
    weights
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_holds_every_quotient_once() {
        let split = Split::new(11);
        assert_eq!((split.train.len(), split.heldout.len()), (HALF, HALF));
        let mut all: Vec<_> = split.train.iter().chain(&split.heldout).copied().collect();
        assert!(all.iter().all(|&[a, b, q]| (b * q) % 97 == a && b != 0));
        all.sort_unstable();
        all.dedup();
        assert_eq!(all.len(), 2 * HALF);
    }

    /// The condition of `powerKernel_minimum_iff` (Lean, `FeatureCodes/PoweredDivision.lean`) on
    /// the training halves of seeds 11 and 29: the cells with `a, b ≠ 0` connect the 96 rows with
    /// the 96 columns (search from row 1) and hold the graph of a permutation (augmenting paths).
    /// So M returns `[χ(a/b)]` on the units from both halves, the drifting seed 29 included.
    #[test]
    fn training_halves_meet_the_character_recovery_condition() {
        for seed in [11, 29] {
            let mut adjacent = vec![vec![false; 97]; 97];
            for &[a, b, _] in Split::new(seed).train.iter().filter(|r| r[0] != 0) {
                adjacent[a as usize][b as usize] = true;
            }
            // Vertices: row a is a, column b is 97 + b; units only.
            let (mut seen, mut stack) = (vec![false; 194], vec![1]);
            seen[1] = true;
            while let Some(x) = stack.pop() {
                let next: Vec<usize> = if x < 97 {
                    (1..97).filter(|&b| adjacent[x][b]).map(|b| 97 + b).collect()
                } else {
                    (1..97).filter(|&a| adjacent[a][x - 97]).collect()
                };
                for y in next {
                    if !seen[y] {
                        seen[y] = true;
                        stack.push(y);
                    }
                }
            }
            assert!((1..97).all(|v| seen[v] && seen[97 + v]), "seed {seed}: not connected");
            fn augment(a: usize, adjacent: &[Vec<bool>], used: &mut [bool], owner: &mut [usize]) -> bool {
                for b in 1..97 {
                    if adjacent[a][b] && !used[b] {
                        used[b] = true;
                        if owner[b] == 0 || augment(owner[b], adjacent, used, owner) {
                            owner[b] = a;
                            return true;
                        }
                    }
                }
                false
            }
            let mut owner = vec![0; 97];
            let matched = (1..97).filter(|&a| augment(a, &adjacent, &mut vec![false; 97], &mut owner)).count();
            assert_eq!(matched, 96, "seed {seed}: no perfect matching");
        }
    }

    #[test]
    fn epochs_cover_the_training_half_in_ten_batches() {
        let mut sampler = Sampler::new(17, HALF);
        let mut seen = Vec::new();
        for _ in 0..10 {
            seen.extend_from_slice(sampler.next());
        }
        seen.sort_unstable();
        assert!(seen.into_iter().eq(0..HALF));
    }
}
