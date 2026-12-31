//! The set of the waves, and what the formula of the notes says of the units beside it.

use crate::{
    network::Reading,
    spectrum::{FREQUENCIES, ORDER, Random, logarithms},
};
use std::f64::consts::TAU;

/// The least share of the clock's power with which a wave counts.
const LEAST_SHARE: f64 = 0.05;
pub const DRAWS: usize = 1000;
/// The character that is the Legendre symbol.
const LEGENDRE: usize = ORDER / 2;

/// The waves of a clock, each with its mirror.
pub struct Waves {
    pub frequencies: Vec<usize>,
    /// `|mean_W(θ)|` for each character `θ` from `0` to `95`.
    pub means: Vec<f64>,
}

pub fn greatest_common_divisor(left: usize, right: usize) -> usize {
    if right == 0 { left } else { greatest_common_divisor(right, left % right) }
}

/// Quotient variance attributed to each conjugate pair, before normalizing across units.
pub fn character_powers(units: &[crate::network::Unit]) -> [f64; FREQUENCIES] {
    let mut powers = [0.0; FREQUENCIES];
    for unit in units {
        let size = unit.size();
        for (power, share) in powers.iter_mut().zip(unit.shares()) {
            *power += size * share;
        }
    }
    powers
}

impl Waves {
    pub fn new(frequencies: Vec<usize>) -> Self {
        let logarithms = logarithms();
        let mean = |character: usize| {
            // A wave and its mirror: their logarithms are 48 apart.
            if character % 2 == 1 {
                return 0.0;
            }
            let (mut cosine, mut sine) = (0.0, 0.0);
            for &wave in &frequencies {
                let angle = TAU * (character * logarithms[wave] % ORDER) as f64 / ORDER as f64;
                cosine += angle.cos();
                sine += angle.sin();
            }
            (cosine * cosine + sine * sine).sqrt() / frequencies.len() as f64
        };
        let means = (0..ORDER).map(mean).collect();
        Self { frequencies, means }
    }

    pub fn of(reading: &Reading) -> Self {
        Self::new((1..=FREQUENCIES).filter(|wave| reading.waves[wave - 1] >= LEAST_SHARE).collect())
    }

    /// The index of the group that the ratios generate, `1` for all residues.
    pub fn index(&self) -> usize {
        let logarithms = logarithms();
        let first = logarithms[self.frequencies[0]];
        let ratios = self.frequencies.iter().map(|&wave| (logarithms[wave] + ORDER - first) % ORDER);
        ratios.fold(ORDER / 2, greatest_common_divisor)
    }

    /// The largest `|mean_W(θ)|` over the characters that are not constant on the waves.
    pub fn blur(&self) -> f64 {
        self.means.iter().copied().filter(|mean| *mean < 1.0 - 1e-9).fold(0.0, f64::max)
    }

    pub fn balance(&self) -> f64 {
        self.means[LEGENDRE]
    }

    /// What two characters in one unit can gain from each other.
    fn gain(&self, first: usize, second: usize) -> f64 {
        self.means[first.abs_diff(second)] + self.means[(first + second) % ORDER]
    }
}

/// The units of a network, each with its share of what all of them write of the quotient, and its characters.
pub struct Units {
    pub sizes: Vec<f64>,
    pub shares: Vec<Vec<f64>>,
}

impl Units {
    /// With `equal` each unit whose function of the quotient is not 0 counts the same.
    pub fn of(reading: &Reading, equal: bool) -> Self {
        let size = |size: f64| if equal { f64::from(size > 0.0) } else { size };
        let sizes: Vec<f64> = reading.units.iter().map(|unit| size(unit.size())).collect();
        let total: f64 = sizes.iter().sum();
        Self {
            sizes: sizes.iter().map(|size| size / total).collect(),
            shares: reading.units.iter().map(|unit| unit.shares()).collect(),
        }
    }

    /// The mean over the units, each with its size.
    fn mean(&self, value: impl Fn(&[f64]) -> f64) -> f64 {
        self.sizes.iter().zip(&self.shares).map(|(size, shares)| size * value(shares)).sum()
    }

    pub fn single(&self) -> f64 {
        self.mean(|shares| shares.iter().copied().fold(0.0, f64::max))
    }

    /// The mean of the largest share of a pair; `partner` has the other frequency of each, from `1` on.
    pub fn paired(&self, partner: &[usize]) -> f64 {
        let both = |shares: &[f64], place: usize| {
            let other = partner[place] - 1;
            shares[place] + if other == place { 0.0 } else { shares[other] }
        };
        self.mean(|shares| (0..FREQUENCIES).map(|place| both(shares, place)).fold(0.0, f64::max))
    }

    /// The mean share of the best pair of a character and its product with the Legendre symbol, the mean over random
    /// pairings of the same frequencies, and the rank among them. With `parity` even characters are paired with even
    /// ones and odd with odd, as the Legendre symbol does.
    pub fn legendre_pairs(&self, parity: bool, random: &mut Random) -> [f64; 3] {
        let own = self.paired(&legendre_partners());
        let free = (1..LEGENDRE).filter(|character| 2 * character != LEGENDRE);
        let (even, odd): (Vec<usize>, Vec<usize>) = free.partition(|character| character % 2 == 0);
        let mut parts = if parity { vec![even, odd] } else { vec![[even, odd].concat()] };
        let draws: Vec<f64> = (0..DRAWS)
            .map(|_| {
                let mut partner: Vec<usize> = (1..=FREQUENCIES).collect();
                for part in &mut parts {
                    random.shuffle(part);
                    for pair in part.chunks_exact(2) {
                        (partner[pair[0] - 1], partner[pair[1] - 1]) = (pair[1], pair[0]);
                    }
                }
                self.paired(&partner)
            })
            .collect();
        [own, draws.iter().sum::<f64>() / DRAWS as f64, rank(own, &draws)]
    }

    /// The mean of the larger one of the shares of the two halves of the characters.
    fn purity(&self, half: &[usize]) -> f64 {
        self.mean(|shares| {
            let total: f64 = shares.iter().sum();
            let part: f64 = half.iter().map(|character| shares[character - 1]).sum();
            part.max(total - part)
        })
    }

    /// The purity of the parity, the mean over random halvings, and the rank among them.
    pub fn parity(&self, random: &mut Random) -> [f64; 3] {
        let even: Vec<usize> = (1..=FREQUENCIES).filter(|character| character % 2 == 0).collect();
        let own = self.purity(&even);
        let mut all: Vec<usize> = (1..=FREQUENCIES).collect();
        let draws: Vec<f64> = (0..DRAWS)
            .map(|_| {
                random.shuffle(&mut all);
                self.purity(&all[..FREQUENCIES / 2])
            })
            .collect();
        [own, draws.iter().sum::<f64>() / DRAWS as f64, rank(own, &draws)]
    }

    /// The sum of `p(k) p(k')` over the units, each with its size, by `k` and `k'`.
    fn together(&self) -> Vec<f64> {
        let mut sums = vec![0.0; FREQUENCIES * FREQUENCIES];
        for (size, shares) in self.sizes.iter().zip(&self.shares) {
            for (row, first) in sums.chunks_exact_mut(FREQUENCIES).zip(shares) {
                row.iter_mut().zip(shares).for_each(|(sum, second)| *sum += size * first * second);
            }
        }
        sums
    }
}

/// `k` and `48 - k`, a character and its product with the Legendre symbol, up to conjugation; 24 and 48 stay alone.
pub fn legendre_partners() -> Vec<usize> {
    (1..=FREQUENCIES).map(|character| if character == LEGENDRE { character } else { LEGENDRE - character }).collect()
}

/// The share of `draws` that are below a value.
pub fn rank(value: f64, draws: &[f64]) -> f64 {
    draws.iter().filter(|draw| **draw < value).count() as f64 / draws.len() as f64
}

/// What a clock says for the units of a network.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Reward {
    /// The mixtures `k ≠ k'` in the units, by `|mean_W(k - k')| + |mean_W(k + k')|`.
    Mixtures,
    /// The characters `k`, by `|mean_W(2 k)|`: a real unit with one of them has its conjugate too.
    Characters,
    /// The characters `k`, by `|mean_W(k)|²`: what the waves of the clock themselves hold of them.
    Waves,
}

/// The rewards of the units of each network, one row, by the clock of each network, one column.
pub fn rewards(reward: Reward, networks: &[Units], clocks: &[Waves]) -> Vec<Vec<f64>> {
    let row = |units: &Units| {
        let together = units.together();
        let value = |clock: &Waves| match reward {
            Reward::Mixtures => {
                let (mut gained, mut total) = (0.0, 0.0);
                for first in 0..FREQUENCIES {
                    for second in (0..FREQUENCIES).filter(|second| *second != first) {
                        let weight = together[first * FREQUENCIES + second];
                        gained += weight * clock.gain(first + 1, second + 1);
                        total += weight;
                    }
                }
                gained / total
            }
            Reward::Characters => units.mean(|shares| {
                shares.iter().enumerate().map(|(place, share)| share * clock.means[2 * (place + 1) % ORDER]).sum()
            }),
            Reward::Waves => units.mean(|shares| {
                shares.iter().enumerate().map(|(place, share)| share * clock.means[place + 1].powi(2)).sum()
            }),
        };
        clocks.iter().map(value).collect()
    };
    networks.iter().map(row).collect()
}

/// The mean over the networks of the rank of the own clock, the one at the network's place, among the others, and the share
/// of random assignments of different clocks to the networks with a mean rank at least as high.
pub fn mean_rank(rewards: &[Vec<f64>], random: &mut Random) -> [f64; 2] {
    let (count, others) = (rewards.len(), rewards[0].len() - 1);
    let ranks: Vec<Vec<f64>> = rewards
        .iter()
        .map(|row| row.iter().map(|value| row.iter().filter(|other| *other < value).count() as f64 / others as f64))
        .map(Iterator::collect)
        .collect();
    let mean = |clocks: &[usize]| -> f64 {
        ranks.iter().zip(clocks).map(|(row, &clock)| row[clock]).sum::<f64>() / count as f64
    };
    let mut clocks: Vec<usize> = (0..=others).collect();
    let own = mean(&clocks);
    let draws = 100 * DRAWS;
    let above = (0..draws).filter(|_| {
        random.shuffle(&mut clocks);
        mean(&clocks) >= own - 1e-12
    });
    [own, above.count() as f64 / draws as f64]
}

/// The mean over the units and over the waves of the clock, or over the other waves, of how well a unit serves a wave.
pub fn service(reading: &Reading, sizes: &[f64], waves: &Waves, own: bool, zero: bool) -> f64 {
    let chosen: Vec<usize> = (1..=FREQUENCIES).filter(|wave| waves.frequencies.contains(wave) == own).collect();
    let mean = |service: Vec<f64>| chosen.iter().map(|wave| service[wave - 1]).sum::<f64>() / chosen.len() as f64;
    reading.units.iter().zip(sizes).map(|(unit, size)| size * mean(unit.service(zero))).sum()
}
