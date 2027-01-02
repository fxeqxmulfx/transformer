//! The 48 conjugate pairs of nonconstant additive characters of Z/97Z.
use super::{PAIRS, Profile, WIDTH};
use crate::data::P;
use std::f64::consts::TAU;

#[derive(Default, Clone, Copy)]
pub(super) struct Coefficient {
    pub(super) real: f64,
    pub(super) imaginary: f64,
}

impl Coefficient {
    pub(super) fn power(self) -> f64 {
        2.0 * (self.real * self.real + self.imaginary * self.imaginary)
    }
}

pub(super) struct Wave {
    pub(super) frequency: usize,
    pub(super) cosine: Profile,
    pub(super) sine: Profile,
}

impl Wave {
    pub(super) fn new(frequency: usize) -> Self {
        let angle = |offset: usize| TAU * ((frequency * offset) % P) as f64 / P as f64;
        Self {
            frequency,
            cosine: std::array::from_fn(|offset| angle(offset).cos()),
            sine: std::array::from_fn(|offset| angle(offset).sin()),
        }
    }

    pub(super) fn transform(&self, row: &Profile) -> Coefficient {
        let mut real = 0.0;
        let mut imaginary = 0.0;
        for ((value, cosine), sine) in row.iter().zip(&self.cosine).zip(&self.sine) {
            real += value * cosine;
            imaginary -= value * sine;
        }
        Coefficient { real: real / P as f64, imaginary: imaginary / P as f64 }
    }

    pub(super) fn add(&self, coefficient: Coefficient, row: &mut Profile) {
        for ((value, cosine), sine) in row.iter_mut().zip(&self.cosine).zip(&self.sine) {
            *value += 2.0 * (coefficient.real * cosine - coefficient.imaginary * sine);
        }
    }
}

pub(super) struct Mode {
    pub(super) wave: Wave,
    pub(super) fit: Coefficient,
    pub(super) average: Coefficient,
    pub(super) readout_power: f64,
}

pub(super) fn ranked_modes(training: &Profile, full: &Profile, readout: &[Profile; WIDTH]) -> Vec<Mode> {
    let mut modes: Vec<_> = (1..=PAIRS)
        .map(|frequency| {
            let wave = Wave::new(frequency);
            let fit = wave.transform(training);
            let average = wave.transform(full);
            let readout_power = readout.iter().map(|column| wave.transform(column).power()).sum();
            Mode { wave, fit, average, readout_power }
        })
        .collect();
    modes.sort_by(|left, right| right.fit.power().total_cmp(&left.fit.power()));
    modes
}

pub(super) fn mean(rows: &[Profile]) -> Profile {
    let mut result = [0.0; P];
    for row in rows {
        for (sum, value) in result.iter_mut().zip(row) {
            *sum += value;
        }
    }
    result.map(|sum| sum / rows.len() as f64)
}

pub(super) fn mean_square(row: &Profile) -> f64 {
    row.iter().map(|value| value * value).sum::<f64>() / P as f64
}

pub(super) fn margin(row: &Profile) -> f64 {
    row[0] - row[1..].iter().copied().fold(f64::NEG_INFINITY, f64::max)
}

pub(super) fn oscillation(row: &Profile, profile: &Profile) -> f64 {
    let mut lower = f64::INFINITY;
    let mut upper = f64::NEG_INFINITY;
    for (value, reference) in row.iter().zip(profile) {
        let noise = value - reference;
        lower = lower.min(noise);
        upper = upper.max(noise);
    }
    upper - lower
}

/// Pair each nonzero offset with its negative. The smaller of their two
/// margins is the even gap minus the absolute odd component.
pub(super) fn parity_bound(rows: &[Profile]) -> f64 {
    let mut even = [f64::INFINITY; PAIRS];
    let mut odd = [0.0_f64; PAIRS];
    for row in rows {
        for offset in 1..=PAIRS {
            let positive = row[offset];
            let negative = row[P - offset];
            even[offset - 1] = even[offset - 1].min(row[0] - 0.5 * (positive + negative));
            odd[offset - 1] = odd[offset - 1].max(0.5 * (positive - negative).abs());
        }
    }
    even.into_iter().zip(odd).map(|(gap, disturbance)| gap - disturbance).fold(f64::INFINITY, f64::min)
}
