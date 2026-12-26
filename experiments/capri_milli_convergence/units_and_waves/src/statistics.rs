//! The set of the waves, and what the formula of the notes says of the units beside it.

use crate::{
    network::{Reading, Unit},
    spectrum::{FREQUENCIES, ORDER, Random, logarithms},
};
use std::f64::consts::TAU;

/// The least share of the clock's power with which a wave counts.
const LEAST_SHARE: f64 = 0.05;
const DRAWS: usize = 1000;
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

/// The mean over the units, each with its size.
pub fn mean(units: &[Unit], value: impl Fn(&Unit) -> f64) -> f64 {
    let total: f64 = units.iter().map(|unit| unit.size).sum();
    units.iter().map(|unit| unit.size * value(unit)).sum::<f64>() / total
}

pub fn single(units: &[Unit]) -> f64 {
    mean(units, |unit| unit.shares.iter().copied().fold(0.0, f64::max))
}

/// The mean of the largest share of a pair; `partner` has the other frequency of each, from `1` on.
pub fn paired(units: &[Unit], partner: &[usize]) -> f64 {
    let both = |unit: &Unit, place: usize| {
        let other = partner[place] - 1;
        unit.shares[place] + if other == place { 0.0 } else { unit.shares[other] }
    };
    mean(units, |unit| (0..FREQUENCIES).map(|place| both(unit, place)).fold(0.0, f64::max))
}

/// `k` and `48 - k`, a character and its product with the Legendre symbol, up to conjugation; 24 and 48 stay alone.
pub fn legendre_partners() -> Vec<usize> {
    (1..=FREQUENCIES).map(|character| if character == LEGENDRE { character } else { LEGENDRE - character }).collect()
}

/// The share of `draws` that are below a value.
pub fn rank(value: f64, draws: &[f64]) -> f64 {
    draws.iter().filter(|draw| **draw < value).count() as f64 / draws.len() as f64
}

/// The mean share of the best pair of a character and its product with the Legendre symbol, the mean over random
/// pairings of the same frequencies, and the rank among them.
pub fn legendre_pairs(units: &[Unit], random: &mut Random) -> [f64; 3] {
    let own = paired(units, &legendre_partners());
    let mut free: Vec<usize> = (1..LEGENDRE).filter(|character| 2 * character != LEGENDRE).collect();
    let draws: Vec<f64> = (0..DRAWS)
        .map(|_| {
            random.shuffle(&mut free);
            let mut partner: Vec<usize> = (1..=FREQUENCIES).collect();
            for pair in free.chunks_exact(2) {
                (partner[pair[0] - 1], partner[pair[1] - 1]) = (pair[1], pair[0]);
            }
            paired(units, &partner)
        })
        .collect();
    [own, draws.iter().sum::<f64>() / DRAWS as f64, rank(own, &draws)]
}

/// The mean of the larger one of the shares of the two halves of the characters.
fn purity(units: &[Unit], half: &[usize]) -> f64 {
    mean(units, |unit| {
        let total: f64 = unit.shares.iter().sum();
        let part: f64 = half.iter().map(|character| unit.shares[character - 1]).sum();
        part.max(total - part)
    })
}

/// The purity of the parity, the mean over random halvings, and the rank among them.
pub fn parity(units: &[Unit], random: &mut Random) -> [f64; 3] {
    let even: Vec<usize> = (1..=FREQUENCIES).filter(|character| character % 2 == 0).collect();
    let own = purity(units, &even);
    let mut all: Vec<usize> = (1..=FREQUENCIES).collect();
    let draws: Vec<f64> = (0..DRAWS)
        .map(|_| {
            random.shuffle(&mut all);
            purity(units, &all[..FREQUENCIES / 2])
        })
        .collect();
    [own, draws.iter().sum::<f64>() / DRAWS as f64, rank(own, &draws)]
}

/// What the waves say for the mixtures in the units.
pub fn mixtures(units: &[Unit], waves: &Waves) -> f64 {
    let gains: Vec<f64> = (0..FREQUENCIES * FREQUENCIES)
        .map(|place| waves.gain(place / FREQUENCIES + 1, place % FREQUENCIES + 1))
        .collect();
    let (mut gained, mut total) = (0.0, 0.0);
    for unit in units {
        for (first, share) in unit.shares.iter().enumerate() {
            for (second, other) in unit.shares.iter().enumerate().filter(|(second, _)| *second != first) {
                gained += unit.size * share * other * gains[first * FREQUENCIES + second];
                total += unit.size * share * other;
            }
        }
    }
    gained / total
}

/// What the waves say for the characters that the units hold: a real unit with one character has its conjugate too.
pub fn characters(units: &[Unit], waves: &Waves) -> f64 {
    mean(units, |unit| {
        unit.shares.iter().enumerate().map(|(place, share)| share * waves.means[2 * (place + 1) % ORDER]).sum()
    })
}

/// The mean service over the waves of the clock, or over the other ones.
pub fn service(units: &[Unit], waves: &Waves, own: bool) -> f64 {
    let chosen: Vec<usize> = (1..=FREQUENCIES).filter(|wave| waves.frequencies.contains(wave) == own).collect();
    mean(units, |unit| chosen.iter().map(|wave| unit.service[wave - 1]).sum::<f64>() / chosen.len() as f64)
}
