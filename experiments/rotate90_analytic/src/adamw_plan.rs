//! Rate and moment settings for the fused Rotate90 stack.
use crate::Result;
use std::f64::consts::PI;

#[derive(Clone, Copy, PartialEq)]
enum Schedule {
    Fast,
    Wsd,
    Constant,
    WarmupConstant,
    FlatCosine,
    Cosine,
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) struct AdamWPlan {
    schedule: Schedule,
    pub beta1: f64,
    pub beta2: f64,
    pub epsilon: f32,
}

impl AdamWPlan {
    pub const FAST: Self = Self {
        schedule: Schedule::Fast,
        beta1: 0.9,
        beta2: 0.98,
        epsilon: 1e-8,
    };

    pub const WSD: Self = Self {
        schedule: Schedule::Wsd,
        beta2: 0.95,
        ..Self::FAST
    };

    pub fn trial(schedule: &str, beta1: f64, beta2: f64, epsilon: f32) -> Result<Self> {
        let schedule = match schedule {
            "wsd" => Schedule::Wsd,
            "constant" => Schedule::Constant,
            "warmup-constant" => Schedule::WarmupConstant,
            "flat-cosine" => Schedule::FlatCosine,
            "cosine" => Schedule::Cosine,
            _ => {
                return Err(
                    "schedule must be wsd, constant, warmup-constant, flat-cosine or cosine".into(),
                );
            }
        };
        if !(0.0..1.0).contains(&beta1) || !(0.0..1.0).contains(&beta2) {
            return Err("AdamW betas must be finite and in [0, 1)".into());
        }
        if !epsilon.is_finite() || epsilon <= 0.0 {
            return Err("AdamW epsilon must be finite and positive".into());
        }
        Ok(Self {
            schedule,
            beta1,
            beta2,
            epsilon,
        })
    }

    pub fn name(self) -> &'static str {
        match self.schedule {
            Schedule::Fast => "fast",
            Schedule::Wsd => "wsd",
            Schedule::Constant => "constant",
            Schedule::WarmupConstant => "warmup-constant",
            Schedule::FlatCosine => "flat-cosine",
            Schedule::Cosine => "cosine",
        }
    }

    pub fn warmup(self, budget: u32) -> u32 {
        match self.schedule {
            Schedule::Fast => 10,
            Schedule::Constant | Schedule::FlatCosine => 0,
            _ => (budget / 50).max(1),
        }
    }

    /// The update at the plateau's last rate. Cosine decay starts on the next one.
    pub fn cooldown_start(self, budget: u32) -> u32 {
        match self.schedule {
            Schedule::Wsd | Schedule::FlatCosine => budget - budget / 5,
            Schedule::Cosine => self.warmup(budget),
            _ => budget,
        }
    }

    pub fn rate(self, peak: f64, step: u32, budget: u32) -> f64 {
        let cooldown_start = self.cooldown_start(budget);
        if cooldown_start < budget && step > cooldown_start {
            let progress = f64::from(step - cooldown_start) / f64::from(budget - cooldown_start);
            peak * 0.5 * (1.0 + (PI * progress).cos())
        } else {
            peak * (f64::from(step) / f64::from(self.warmup(budget).max(1))).min(1.0)
        }
    }

    pub fn stop_at_perfect(self) -> bool {
        self.schedule == Schedule::Fast
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AdamW, batch::Scalars};

    #[test]
    fn wsd_rates_and_bias_correction_use_the_selected_plan() {
        let plan = AdamWPlan::WSD;
        let optimizer = AdamW::ABMOD32_FAST;
        let peak = optimizer.learning_rate;
        let budget = 3000;
        let rate = |step| plan.rate(peak, step, budget);
        assert_eq!(plan.beta1, 0.9);
        assert_eq!(plan.beta2, 0.95);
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

    #[test]
    fn custom_schedule_and_bias_correction_are_independent() -> Result<()> {
        let optimizer = AdamW::ABMOD32_FAST;
        let cosine = AdamWPlan::trial("cosine", 0.8, 0.99, 1e-4)?;
        assert_eq!(cosine.cooldown_start(3000), 60);
        assert!((cosine.rate(0.1, 1530, 3000) - 0.05).abs() < 1e-14);
        assert_eq!(cosine.rate(0.1, 3000, 3000), 0.0);
        let constant = AdamWPlan::trial("constant", 0.8, 0.99, 1e-4)?;
        let first = Scalars::with_plan(1, 3000, optimizer, constant);
        assert_eq!(first.rate, 0.1);
        assert_eq!(first.bc1, 0.2);
        assert_eq!(first.bc2root, 0.1);
        assert_eq!(constant.epsilon, 1e-4);
        let flat_cosine = AdamWPlan::trial("flat-cosine", 0.8, 0.99, 1e-4)?;
        assert_eq!(flat_cosine.rate(0.1, 1, 3000), 0.1);
        assert_eq!(flat_cosine.rate(0.1, 2400, 3000), 0.1);
        assert!(flat_cosine.rate(0.1, 2401, 3000) < 0.1);
        assert_eq!(flat_cosine.rate(0.1, 3000, 3000), 0.0);
        Ok(())
    }
}
