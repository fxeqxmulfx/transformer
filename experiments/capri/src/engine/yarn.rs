//! LeRoPE Appendix D.2: inference-only NTK-by-parts and attention temperature.
use std::{f64::consts::TAU, num::NonZeroUsize};

use super::Point;

fn extension(training: NonZeroUsize, document: usize) -> f64 {
    (document as f64 / training.get() as f64).max(1.0)
}

fn logit_gain(coefficient: f64, extension: f64) -> f32 {
    (1.0 + coefficient * extension.ln()).powi(2) as f32
}

fn frequency(learned: f64, training: NonZeroUsize, document: usize) -> f64 {
    let rotations = training.get() as f64 * learned / TAU;
    let weight = ((rotations - 1.0) / 31.0).clamp(0.0, 1.0);
    let interpolation = extension(training, document).recip();
    learned * (interpolation + weight * (1.0 - interpolation))
}

fn scaled_table(
    length: usize,
    offsets: &[f32],
    interpolate: impl Fn(usize, f64) -> f64,
    coordinate: impl Fn(usize, usize) -> f64,
) -> Vec<f32> {
    let bands = offsets.len();
    let count = length * bands;
    let mut table = vec![0.0; 2 * count];
    for (band, &offset) in offsets.iter().enumerate() {
        let learned = 10000_f64.powf(-(band as f64) / bands as f64) * f64::from(offset).exp();
        let frequency = interpolate(band, learned);
        for position in 0..length {
            let (sin, cos) = (coordinate(position, band) * frequency).sin_cos();
            let i = position * bands + band;
            table[i] = cos as f32;
            table[count + i] = sin as f32;
        }
    }
    table
}

#[derive(Clone, Copy)]
pub struct Yarn {
    pub training_length: NonZeroUsize,
    pub temperature_coefficient: f64,
}

impl Yarn {
    pub(super) fn logit_gain(self, length: usize) -> f32 {
        logit_gain(
            self.temperature_coefficient,
            extension(self.training_length, length),
        )
    }

    pub(super) fn table(self, length: usize, offsets: &[f32]) -> Vec<f32> {
        scaled_table(
            length,
            offsets,
            |_, learned| frequency(learned, self.training_length, length),
            |position, _| position as f64,
        )
    }
}

/// Axial adaptation of D.2. Each band uses its own axis extent for the ramp;
/// the single attention temperature uses the extension in logical grid volume.
#[derive(Clone, Copy)]
pub struct AxialYarn<const D: usize = 2> {
    pub training_extent: [NonZeroUsize; D],
    pub document_extent: [NonZeroUsize; D],
    pub temperature_coefficient: f64,
}

impl<const D: usize> AxialYarn<D> {
    pub(super) fn extends(self) -> bool {
        (0..D).any(|axis| self.document_extent[axis] > self.training_extent[axis])
    }

    pub(super) fn logit_gain(self) -> f32 {
        let ratio = |axis: usize| {
            self.document_extent[axis].get() as f64 / self.training_extent[axis].get() as f64
        };
        logit_gain(
            self.temperature_coefficient,
            (0..D).map(ratio).product::<f64>().max(1.0),
        )
    }

    pub(super) fn table(self, points: &[Point<D>], offsets: &[f32]) -> Vec<f32> {
        scaled_table(
            points.len(),
            offsets,
            |band, learned| {
                let axis = band % D;
                frequency(
                    learned,
                    self.training_extent[axis],
                    self.document_extent[axis].get(),
                )
            },
            |position, band| f64::from(points[position][band % D]),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interpolation_uses_learned_rotation_counts() {
        let yarn = Yarn {
            training_length: NonZeroUsize::new(16).unwrap(),
            temperature_coefficient: 0.1,
        };
        for (turns, multiplier) in [(0.5, 0.25), (16.5, 0.625), (40.0, 1.0)] {
            let frequency = turns * TAU / 16.0;
            assert_eq!(
                super::frequency(frequency, yarn.training_length, 16),
                frequency
            );
            assert!(
                (super::frequency(frequency, yarn.training_length, 64) / frequency - multiplier)
                    .abs()
                    < 1e-12
            );
        }
        assert_eq!(yarn.logit_gain(16), 1.0);
        assert!((yarn.logit_gain(64) - 1.2964765).abs() < 1e-6);
        let base = yarn.table(16, &[-1.0]);
        let extended = yarn.table(64, &[-1.0]);
        for position in 0..16 {
            assert_eq!(base[position], extended[4 * position]);
            assert_eq!(base[16 + position], extended[64 + 4 * position]);
        }
    }

    #[test]
    fn axial_interpolation_uses_each_axis_and_the_grid_area() {
        let extent = |s: [usize; 2]| s.map(|n| NonZeroUsize::new(n).unwrap());
        let yarn = AxialYarn {
            training_extent: extent([4, 4]),
            document_extent: extent([8, 16]),
            temperature_coefficient: 0.1,
        };
        let short = AxialYarn {
            document_extent: yarn.training_extent,
            ..yarn
        };
        assert!(!short.extends());
        assert_eq!(short.logit_gain(), 1.0);
        assert!(yarn.extends());
        assert!((yarn.logit_gain() - (1.0 + 0.1 * 8.0_f32.ln()).powi(2)).abs() < 1e-6);
        let points = [[-1, 2], [2, -3]];
        let stretched = points.map(|[row, col]| [2 * row, 4 * col]);
        assert_eq!(
            short.table(&points, &[-1.0, -1.0]),
            yarn.table(&stretched, &[-1.0, -1.0])
        );
    }
}
