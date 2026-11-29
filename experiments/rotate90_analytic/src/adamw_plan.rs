//! Rate and moment settings for the fused Rotate90 stack.
use std::f64::consts::PI;

#[derive(Clone, Copy)]
pub(crate) enum AdamWPlan {
    Fast,
    Wsd,
}

impl AdamWPlan {
    pub const BETA1: f64 = 0.9;

    pub fn beta2(self) -> f64 {
        match self {
            Self::Fast => 0.98,
            Self::Wsd => 0.95,
        }
    }

    pub fn warmup(self, budget: u32) -> u32 {
        match self {
            Self::Fast => 10,
            Self::Wsd => (budget / 50).max(1),
        }
    }

    /// The update at the plateau's last rate. Cosine decay starts on the next one.
    pub fn cooldown_start(self, budget: u32) -> u32 {
        match self {
            Self::Fast => budget,
            Self::Wsd => budget - budget / 5,
        }
    }

    pub fn rate(self, peak: f64, step: u32, budget: u32) -> f64 {
        let cooldown_start = self.cooldown_start(budget);
        if cooldown_start < budget && step > cooldown_start {
            let progress = f64::from(step - cooldown_start) / f64::from(budget - cooldown_start);
            peak * 0.5 * (1.0 + (PI * progress).cos())
        } else {
            peak * (f64::from(step) / f64::from(self.warmup(budget))).min(1.0)
        }
    }

    pub fn stop_at_perfect(self) -> bool {
        matches!(self, Self::Fast)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AdamW, batch::Scalars};

    #[test]
    fn wsd_rates_and_bias_correction_use_the_selected_plan() {
        let plan = AdamWPlan::Wsd;
        let optimizer = AdamW::ABMOD32_FAST;
        let peak = optimizer.learning_rate;
        let budget = 3000;
        let rate = |step| plan.rate(peak, step, budget);
        assert_eq!(AdamWPlan::BETA1, 0.9);
        assert_eq!(plan.beta2(), 0.95);
        assert_eq!(plan.warmup(budget), 60);
        assert_eq!(plan.cooldown_start(budget), 2400);
        assert_eq!(rate(1), peak * (1.0 / 60.0));
        assert_eq!(rate(60), peak);
        assert_eq!(rate(2400), peak);
        assert!(rate(2401) < peak);
        assert!((rate(2700) - peak / 2.0).abs() < 1e-14);
        assert_eq!(rate(3000), 0.0);
        let first = Scalars::with_plan(1, budget, optimizer, plan);
        assert_eq!(first.bc1, 0.1);
        assert_eq!(first.bc2root, 0.05_f64.sqrt() as f32);
        assert!(!plan.stop_at_perfect());
    }
}
