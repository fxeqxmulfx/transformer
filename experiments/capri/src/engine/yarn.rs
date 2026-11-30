//! LeRoPE Appendix D.2: inference-only NTK-by-parts and attention temperature.
use std::{f64::consts::TAU, num::NonZeroUsize};

#[derive(Clone, Copy)]
pub struct Yarn {
    pub training_length: NonZeroUsize,
    pub temperature_coefficient: f64,
}

impl Yarn {
    fn extension(self, length: usize) -> f64 {
        (length as f64 / self.training_length.get() as f64).max(1.0)
    }

    pub(super) fn logit_gain(self, length: usize) -> f32 {
        (1.0 + self.temperature_coefficient * self.extension(length).ln()).powi(2) as f32
    }

    fn frequency(self, learned: f64, length: usize) -> f64 {
        let rotations = self.training_length.get() as f64 * learned / TAU;
        let weight = ((rotations - 1.0) / 31.0).clamp(0.0, 1.0);
        let interpolation = self.extension(length).recip();
        learned * (interpolation + weight * (1.0 - interpolation))
    }

    pub(super) fn table(self, length: usize, offsets: &[f32]) -> Vec<f32> {
        let bands = offsets.len();
        let count = length * bands;
        let mut table = vec![0.0; 2 * count];
        for (band, &offset) in offsets.iter().enumerate() {
            let learned = 10000_f64.powf(-(band as f64) / bands as f64) * f64::from(offset).exp();
            let frequency = self.frequency(learned, length);
            for position in 0..length {
                let (sin, cos) = (position as f64 * frequency).sin_cos();
                let i = position * bands + band;
                table[i] = cos as f32;
                table[count + i] = sin as f32;
            }
        }
        table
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
            assert_eq!(yarn.frequency(frequency, 16), frequency);
            assert!((yarn.frequency(frequency, 64) / frequency - multiplier).abs() < 1e-12);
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
}
