//! The capri-mini AdamW WSD profile from rotate90_analytic (acd5959b).
//! Capri uses its decoder peak rate with the same warmup and decay fractions.
use std::f64::consts::PI;

pub const PEAK_RATE: f64 = 1e-3;
pub const BETA1: f64 = 0.9;
pub const BETA2: f64 = 0.95;
pub const DECAY: f32 = 1e-4;

pub fn rate(step: u32, budget: u32) -> f64 {
    let cooldown = budget - budget / 5;
    if step > cooldown {
        let progress = f64::from(step - cooldown) / f64::from(budget - cooldown);
        PEAK_RATE * 0.5 * (1.0 + (PI * progress).cos())
    } else {
        let warmup = (budget / 50).max(1);
        PEAK_RATE * (f64::from(step) / f64::from(warmup)).min(1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capri_mini_wsd_has_the_same_phase_boundaries() {
        assert_eq!(rate(1, 3000), PEAK_RATE / 60.0);
        assert_eq!(rate(60, 3000), PEAK_RATE);
        assert_eq!(rate(2400, 3000), PEAK_RATE);
        assert!(rate(2401, 3000) < PEAK_RATE);
        assert!((rate(2700, 3000) - PEAK_RATE / 2.0).abs() < 1e-15);
        assert_eq!(rate(3000, 3000), 0.0);
        assert_eq!(rate(1, 1), PEAK_RATE);
    }
}
