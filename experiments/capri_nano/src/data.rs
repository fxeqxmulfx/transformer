//! The seeded task of `src/Transformer/Rotate90/Reference/FirstHit.lean`: split,
//! minibatch order and Box–Muller draws from SplitMix64.

pub const P: usize = 97;
pub const HALF: usize = 4656;
pub const BATCH: usize = 512;

#[derive(Clone)]
pub struct Random(pub u64);

pub const RANDOM_INCREMENT: u64 = 0x9e3779b97f4a7c15;
pub const FIRST_MULTIPLIER: u64 = 0xbf58476d1ce4e5b9;
pub const SECOND_MULTIPLIER: u64 = 0x94d049bb133111eb;
pub const SPLIT_KEY: u64 = 0x73706c6974730002;

impl Random {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(RANDOM_INCREMENT);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(FIRST_MULTIPLIER);
        let z = (z ^ (z >> 27)).wrapping_mul(SECOND_MULTIPLIER);
        z ^ (z >> 31)
    }
    fn index(&mut self, bound: u64) -> usize {
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let w = self.next();
            if w >= threshold {
                return (w % bound) as usize;
            }
        }
    }
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for last in (1..v.len()).rev() {
            let j = self.index(last as u64 + 1);
            v.swap(last, j);
        }
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 40) as f64 / 16777216.0
    }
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

pub type Row = [u32; 3];

pub fn table() -> Vec<Row> {
    let p = P as u32;
    let mut rows = Vec::new();
    for a in 0..p {
        for b in 1..p {
            let inv = (1..p).find(|i| b * i % p == 1).unwrap();
            rows.push([a, b, a * inv % p]);
        }
    }
    rows
}

/// The first half of the shuffled table trains, the second half is held out.
pub fn split(seed: u32) -> (Vec<Row>, Vec<Row>) {
    Task::Division.split(seed)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Task {
    Division,
    Addition,
}

impl Task {
    pub fn split(self, seed: u32) -> (Vec<Row>, Vec<Row>) {
        let mut rows = match self {
            Self::Division => table(),
            Self::Addition => {
                let modulus = P as u32;
                (0..modulus)
                    .flat_map(|left| (0..modulus).map(move |right| [left, right, (left + right) % modulus]))
                    .collect()
            }
        };
        Random(u64::from(seed) ^ SPLIT_KEY).shuffle(&mut rows);
        // The odd row of the addition table goes to the held-out split.
        let heldout = rows.split_off(rows.len() / 2);
        (rows, heldout)
    }
}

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

pub fn initial(seed: u32, d: usize, depth: usize) -> Vec<f64> {
    initial_with_variance(seed, P * d + depth * d * d, 2.0 / d as f64)
}

pub fn initial_with_variance(seed: u32, parameters: usize, variance: f64) -> Vec<f64> {
    initial_stream(seed).normals(parameters, variance.sqrt())
}

pub fn initial_stream(seed: u32) -> Random {
    Random(u64::from(seed) ^ 0x73696d706c650004)
}
