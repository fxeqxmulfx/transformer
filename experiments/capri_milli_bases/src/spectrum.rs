//! A function of a number modulo 97, read in two bases, as `capri_milli_mixed/src/analysis.rs` reads it:
//!
//! - the additive waves `exp(2πi k v / 97)` of `v` from 0 to 96;
//! - the Dirichlet characters `exp(2πi k log v / 96)` of `v` from 1 to 96, `log` to the base 5.
//!
//! The function takes vectors as values. Its share at the frequency `k`, from 1 to 48, is the part of its variance
//! that the wave or character `k` holds together with its mirror `97 - k` or `96 - k`; the shares of a basis add up
//! to 1. A character says nothing at 0, so the shares of the characters are of the variance over `v ≠ 0`, and
//! `Reading::zero` is what that leaves out.
//!
//! Only the products `g(u) · g(v)` of the values enter, so a function is given by their matrix, its Gram matrix. A
//! relabelling of the values permutes the rows and columns of the matrix.
//!
//! Each spectrum has several nulls beside it. In the first the values of the function are dealt out to the numbers at
//! random. It asks whether *this function* is uneven, and an initial network can pass it, because a mean over the pairs
//! `(a, b)` of one quotient leans to characters by itself. Those of `renamed.rs` have that lean too.

use crate::split::MODULUS;
use std::{borrow::Borrow, f64::consts::TAU};

/// The order of the group of the numbers from 1 to 96 under multiplication.
pub const ORDER: usize = MODULUS - 1;
/// The frequencies of either basis, each with its mirror.
pub const FREQUENCIES: usize = ORDER / 2;
/// The random relabellings that make up a null.
pub const RELABELLINGS: usize = 100;

/// The products `g(u) · g(v)` of the values of a function, summed over whatever else it depends on.
#[derive(Clone)]
pub struct Gram(pub Vec<f64>);

/// What the largest share and the number for 90% are after a random relabelling.
#[derive(Clone, Copy)]
pub struct Null {
    /// The mean over the relabellings, and the most extreme of them.
    pub largest: [f64; 2],
    pub ninety: [f64; 2],
}

pub struct Spectrum {
    /// The share at each frequency from 1 on.
    pub shares: Vec<f64>,
    /// With the values of the function dealt out to the numbers at random, and then those of [`Reading::compare`].
    pub nulls: Vec<Null>,
}

pub struct Reading {
    pub characters: Spectrum,
    pub waves: Spectrum,
    /// The share of the function's variance over all 97 numbers that is the contrast of its value at 0 with its mean
    /// over the others.
    pub zero: f64,
    /// The mean and the largest spread under the renamings that the function was compared with.
    pub spreads: Vec<[f64; 2]>,
}

/// A function under many relabellings of the network that it is of.
pub struct Relabelled {
    spread: [f64; 2],
    characters: Null,
    waves: Null,
}

/// `log v` to the base 5 modulo 97, for `v` from 1 on, and 0 for 0.
pub fn logarithms() -> Vec<usize> {
    let mut logarithms = vec![0; MODULUS];
    let mut value = 1;
    for exponent in 0..ORDER {
        logarithms[value] = exponent;
        value = value * 5 % MODULUS;
    }
    logarithms
}

impl Null {
    fn new(all: &[Vec<f64>]) -> Self {
        let mut null = Self { largest: [0.0; 2], ninety: [0.0, f64::INFINITY] };
        for shares in all {
            let (largest, ninety) = (largest(shares), ninety(shares) as f64);
            null.largest = [null.largest[0] + largest / all.len() as f64, null.largest[1].max(largest)];
            null.ninety = [null.ninety[0] + ninety / all.len() as f64, null.ninety[1].min(ninety)];
        }
        null
    }
}

pub fn mean_and_most(values: impl Iterator<Item = f64>) -> [f64; 2] {
    let values = Vec::from_iter(values);
    [values.iter().sum::<f64>() / values.len() as f64, values.into_iter().fold(f64::NEG_INFINITY, f64::max)]
}

impl Relabelled {
    pub fn new(grams: impl Iterator<Item = impl Borrow<Gram>>) -> Self {
        let (mut spreads, mut characters, mut waves) = (Vec::new(), Vec::new(), Vec::new());
        for gram in grams {
            let [in_characters, in_waves] = gram.borrow().shares();
            spreads.push(gram.borrow().spread());
            characters.push(in_characters);
            waves.push(in_waves);
        }
        Self {
            spread: mean_and_most(spreads.into_iter()),
            characters: Null::new(&characters),
            waves: Null::new(&waves),
        }
    }
}

impl Reading {
    pub fn compare(&mut self, relabelled: &Relabelled) {
        self.characters.nulls.push(relabelled.characters);
        self.waves.nulls.push(relabelled.waves);
        self.spreads.push(relabelled.spread);
    }
}

impl Gram {
    /// Of a function given by `width` entries for each of the 97 numbers.
    pub fn new(values: &[f64], width: usize) -> Self {
        let mut gram = Self(vec![0.0; MODULUS * MODULUS]);
        gram.add(values, width);
        gram
    }

    /// Adds the products of further entries.
    pub fn add(&mut self, values: &[f64], width: usize) {
        assert_eq!(values.len(), MODULUS * width);
        for (place, left) in values.chunks_exact(width).enumerate() {
            for (other, right) in values.chunks_exact(width).enumerate().take(place + 1) {
                let product = product(left, right);
                self.0[place * MODULUS + other] += product;
                if other < place {
                    self.0[other * MODULUS + place] += product;
                }
            }
        }
    }

    /// Adds the products of further entries, given by their own matrix.
    pub fn join(&mut self, other: &Self) {
        self.0.iter_mut().zip(&other.0).for_each(|(sum, value)| *sum += value);
    }

    /// Of the function whose value at each number is this one's at the number's name.
    pub fn renamed(&self, names: &[usize]) -> Self {
        let rows = names.iter().map(|name| &self.0[name * MODULUS..(name + 1) * MODULUS]);
        Self(rows.flat_map(|row| names.iter().map(|&name| row[name])).collect())
    }

    /// The products of the function less its mean over `numbers`, by their places in `numbers`.
    fn centered(&self, numbers: &[usize]) -> Vec<f64> {
        let count = numbers.len();
        let at = |left: usize, right: usize| self.0[numbers[left] * MODULUS + numbers[right]];
        let means: Vec<f64> =
            (0..count).map(|left| (0..count).map(|right| at(left, right)).sum::<f64>() / count as f64).collect();
        let mean = means.iter().sum::<f64>() / count as f64;
        (0..count * count)
            .map(|place| at(place / count, place % count) - means[place / count] - means[place % count] + mean)
            .collect()
    }

    /// The sum of squares of the function less its mean.
    pub fn spread(&self) -> f64 {
        let all = Vec::from_iter(0..MODULUS);
        self.centered(&all).iter().step_by(MODULUS + 1).sum()
    }

    /// The matrix less the means, and the turns of its numbers, for the characters and for the waves.
    fn bases(&self) -> [(Vec<f64>, Vec<usize>); 2] {
        let (all, others) = (Vec::from_iter(0..MODULUS), Vec::from_iter(1..MODULUS));
        [(self.centered(&others), logarithms().split_off(1)), (self.centered(&all), all)]
    }

    /// The shares of the characters and of the waves.
    pub fn shares(&self) -> [Vec<f64>; 2] {
        self.bases().map(|(gram, turns)| shares(&gram, &turns, &cosines(turns.len())))
    }

    pub fn read(&self) -> Reading {
        let others = Vec::from_iter(1..MODULUS);
        let spread = self.spread();
        let mean_beside_zero = others.iter().map(|&number| self.0[number]).sum::<f64>() / ORDER as f64;
        let mean_square = {
            let sum = |left: usize| others.iter().map(|&right| self.0[left * MODULUS + right]).sum::<f64>();
            others.iter().map(|&left| sum(left)).sum::<f64>() / (ORDER * ORDER) as f64
        };
        let contrast = self.0[0] - 2.0 * mean_beside_zero + mean_square;
        let [characters, waves] = self.bases().map(|(gram, turns)| Spectrum::new(&gram, &turns));
        Reading { characters, waves, zero: contrast * ORDER as f64 / MODULUS as f64 / spread, spreads: Vec::new() }
    }
}

fn product(left: &[f64], right: &[f64]) -> f64 {
    let (left, left_rest) = left.as_chunks::<8>();
    let (right, right_rest) = right.as_chunks::<8>();
    let mut sums = [0.0; 8];
    for (left, right) in left.iter().zip(right) {
        for lane in 0..8 {
            sums[lane] = left[lane].mul_add(right[lane], sums[lane]);
        }
    }
    let rest = left_rest.iter().zip(right_rest).map(|(left, right)| left * right).sum::<f64>();
    sums.iter().sum::<f64>() + rest
}

fn cosines(period: usize) -> Vec<f64> {
    (0..period).map(|step| (TAU * step as f64 / period as f64).cos()).collect()
}

/// The shares of a centered function whose value number `place` stands at `turns[place]` steps of a full turn.
fn shares(gram: &[f64], turns: &[usize], cosines: &[f64]) -> Vec<f64> {
    let period = turns.len();
    let total: f64 = gram.iter().step_by(period + 1).sum();
    if total <= 0.0 {
        return vec![0.0; FREQUENCIES];
    }
    // The products by the difference of their turns: the function's autocorrelation.
    let mut correlation = vec![0.0; period];
    for (row, &left) in gram.chunks_exact(period).zip(turns) {
        for (value, &right) in row.iter().zip(turns) {
            correlation[if left >= right { left - right } else { left + period - right }] += value;
        }
    }
    (1..=FREQUENCIES)
        .map(|frequency| {
            let power: f64 =
                correlation.iter().enumerate().map(|(step, value)| value * cosines[frequency * step % period]).sum();
            let mirrors = if 2 * frequency == period { 1.0 } else { 2.0 };
            mirrors * power / (total * period as f64)
        })
        .collect()
}

pub fn largest(shares: &[f64]) -> f64 {
    shares.iter().copied().fold(0.0, f64::max)
}

/// The smallest number of frequencies that hold 90%.
pub fn ninety(shares: &[f64]) -> usize {
    let mut ordered = shares.to_vec();
    ordered.sort_by(|left, right| right.total_cmp(left));
    let mut left = 0.9;
    let short = ordered.iter().take_while(|&share| {
        let short = left > 0.0;
        left -= share;
        short
    });
    short.count()
}

impl Spectrum {
    fn new(gram: &[f64], turns: &[usize]) -> Self {
        let cosines = cosines(turns.len());
        let mut random = Random(1);
        let dealt = (0..RELABELLINGS).map(|_| {
            let mut relabelled = turns.to_vec();
            random.shuffle(&mut relabelled);
            shares(gram, &relabelled, &cosines)
        });
        let nulls = vec![Null::new(&Vec::from_iter(dealt))];
        Self { shares: shares(gram, turns, &cosines), nulls }
    }

    /// Whether the largest share is above that of every relabelling of every null.
    pub fn stands_out(&self) -> bool {
        self.nulls.iter().all(|null| largest(&self.shares) > null.largest[1])
    }

    /// The frequencies of the largest shares, the largest first.
    pub fn leaders(&self, count: usize) -> Vec<usize> {
        let mut order = Vec::from_iter(1..=FREQUENCIES);
        order.sort_by(|&left, &right| self.shares[right - 1].total_cmp(&self.shares[left - 1]));
        order.truncate(count);
        order
    }
}

/// SplitMix64, with the draws of `capri_milli_mixed/src/data.rs`.
pub struct Random(pub u64);

impl Random {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut state = self.0;
        state = (state ^ (state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        state = (state ^ (state >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        state ^ (state >> 31)
    }

    pub fn shuffle<Item>(&mut self, items: &mut [Item]) {
        for last in (1..items.len()).rev() {
            items.swap(last, (self.next() % (last as u64 + 1)) as usize);
        }
    }

    /// A number from 0 to 1 with 24 bits.
    pub fn unit(&mut self) -> f64 {
        (self.next() >> 40) as f64 / 16_777_216.0
    }

    /// `count` draws from a normal distribution of mean 0, by Box and Muller.
    pub fn normals(&mut self, count: usize, deviation: f64) -> Vec<f32> {
        let mut draws = Vec::with_capacity(count + 1);
        while draws.len() < count {
            let radius = (-2.0 * (1.0 - self.unit()).ln()).sqrt();
            let angle = TAU * self.unit();
            draws.push((deviation * radius * angle.cos()) as f32);
            draws.push((deviation * radius * angle.sin()) as f32);
        }
        draws.truncate(count);
        draws
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn angle(turns: usize, period: usize) -> f64 {
        TAU * (turns % period) as f64 / period as f64
    }

    /// Cosine and sine of the wave 5, all its values: one wave of 48, and every character alike, 2/95 a pair.
    #[test]
    fn a_wave() {
        let values = Vec::from_iter((0..MODULUS).flat_map(|value| {
            let angle = angle(5 * value, MODULUS);
            [angle.cos(), angle.sin()]
        }));
        let reading = Gram::new(&values, 2).read();
        assert!((reading.waves.shares[4] - 1.0).abs() < 1e-12 && ninety(&reading.waves.shares) == 1);
        for (place, share) in reading.characters.shares.iter().enumerate() {
            let expected = if place + 1 == 48 { 1.0 / 95.0 } else { 2.0 / 95.0 };
            assert!((share - expected).abs() < 1e-12, "{}: {share}", place + 1);
        }
        assert_eq!(ninety(&reading.characters.shares), 43);
        // The cosine alone is even: 23 pairs of even characters and the quadratic one share it.
        let cosines = Vec::from_iter((0..MODULUS).map(|value| angle(5 * value, MODULUS).cos()));
        let reading = Gram::new(&cosines, 1).read();
        assert!((largest(&reading.characters.shares) - 2.0 / 47.0).abs() < 1e-12);
        assert_eq!(ninety(&reading.characters.shares), 22);
    }

    /// Cosine and sine of the character 7, all its values: one character of 48, and every wave alike, 1/48 a pair.
    #[test]
    fn a_character() {
        let logarithms = logarithms();
        let values = Vec::from_iter((0..MODULUS).flat_map(|value| {
            let (sine, cosine) = angle(7 * logarithms[value], ORDER).sin_cos();
            if value == 0 { [0.0, 0.0] } else { [cosine, sine] }
        }));
        let reading = Gram::new(&values, 2).read();
        assert!((reading.characters.shares[6] - 1.0).abs() < 1e-12 && ninety(&reading.characters.shares) == 1);
        assert!(reading.waves.shares.iter().all(|share| (share - 1.0 / 48.0).abs() < 1e-12));
        assert_eq!(ninety(&reading.waves.shares), 44);
        assert!(reading.zero.abs() < 1e-12);
        // Its relabellings are no character: the null of a function of two entries.
        assert!(reading.characters.nulls[0].largest[1] < 0.25 && reading.characters.nulls[0].ninety[1] > 20.0);
    }

    /// Random values: no basis stands out, and the function lies where its own relabellings do. With one entry the
    /// largest of 48 shares is H₄₈ / 48 = 9.3% on average; with 128 entries it is near the equal share, 2.1%.
    #[test]
    fn a_random_function() {
        let mut random = Random(7);
        let mut mean = [0.0; 2];
        for _ in 0..200 {
            let values = Vec::from_iter(random.normals(MODULUS, 1.0).into_iter().map(f64::from));
            let reading = Gram::new(&values, 1).read();
            mean[0] += largest(&reading.waves.shares) / 200.0;
            mean[1] += largest(&reading.characters.shares) / 200.0;
        }
        assert!(mean.iter().all(|mean| (mean - 0.093).abs() < 0.006), "{mean:?}");
        let values = Vec::from_iter(random.normals(MODULUS * 128, 1.0).into_iter().map(f64::from));
        let reading = Gram::new(&values, 128).read();
        for spectrum in [&reading.waves, &reading.characters] {
            assert!((spectrum.shares.iter().sum::<f64>() - 1.0).abs() < 1e-9);
            let found = largest(&spectrum.shares);
            assert!(found < 0.03 && found < 1.1 * spectrum.nulls[0].largest[1] && ninety(&spectrum.shares) > 40);
        }
    }

    #[test]
    fn logarithms_add() {
        let logarithms = logarithms();
        for left in 1..MODULUS {
            for right in 1..MODULUS {
                assert_eq!(logarithms[left * right % MODULUS], (logarithms[left] + logarithms[right]) % ORDER);
            }
        }
    }

    /// The value at 0 alone: all of it is the contrast at 0, and every wave has 1/48 of it.
    #[test]
    fn the_value_at_zero() {
        let values = Vec::from_iter((0..MODULUS).map(|value| f64::from(value == 0)));
        let gram = Gram::new(&values, 1);
        let reading = gram.read();
        assert!((reading.zero - 1.0).abs() < 1e-12);
        assert!(reading.waves.shares.iter().all(|share| (share - 1.0 / 48.0).abs() < 1e-12));
    }
}
