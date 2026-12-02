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
    WsdPolish {
        prefix: u32,
        ratio: f64,
    },
    /// A linear warmup of the given updates, then a constant rate and the given cooldown.
    Timed {
        warmup: u32,
        cooldown: Cooldown,
    },
}

/// The end of a timed schedule.
#[derive(Clone, Copy, PartialEq)]
enum Cooldown {
    /// The rate stays at its peak.
    None,
    /// A cosine to zero at the budget from the end of the warmup.
    AfterWarmup,
    /// A cosine to zero at the budget over its last updates.
    Last(u32),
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
            _ => match schedule.split_once(':') {
                Some(("hold", warmup)) => Schedule::Timed {
                    warmup: warmup.parse()?,
                    cooldown: Cooldown::None,
                },
                Some(("anneal", warmup)) => Schedule::Timed {
                    warmup: warmup.parse()?,
                    cooldown: Cooldown::AfterWarmup,
                },
                Some(("wsd", times)) => {
                    let (warmup, cooldown) = times
                        .split_once(':')
                        .ok_or("expected wsd:WARMUP:COOLDOWN")?;
                    Schedule::Timed {
                        warmup: warmup.parse()?,
                        cooldown: Cooldown::Last(cooldown.parse()?),
                    }
                }
                _ => Self::parse_polish(schedule)?,
            },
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

    fn parse_polish(schedule: &str) -> Result<Schedule> {
        let Some((prefix, ratio)) = schedule
            .strip_prefix("wsd-polish:")
            .and_then(|arguments| arguments.split_once(':'))
        else {
            return Err("expected wsd, constant, warmup-constant, flat-cosine, cosine, wsd-polish:PREFIX:RATIO, hold:WARMUP, anneal:WARMUP or wsd:WARMUP:COOLDOWN".into());
        };
        let prefix = prefix.parse()?;
        let ratio = ratio.parse()?;
        if prefix == 0 || !(0.0 < ratio && ratio <= 1.0) {
            return Err("polish needs a positive prefix and a rate ratio in (0, 1]".into());
        }
        Ok(Schedule::WsdPolish { prefix, ratio })
    }

    pub fn polish(self) -> Option<(u32, f64)> {
        match self.schedule {
            Schedule::WsdPolish { prefix, ratio } => Some((prefix, ratio)),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self.schedule {
            Schedule::Fast => "fast",
            Schedule::Wsd => "wsd",
            Schedule::Constant => "constant",
            Schedule::WarmupConstant => "warmup-constant",
            Schedule::FlatCosine => "flat-cosine",
            Schedule::Cosine => "cosine",
            Schedule::WsdPolish { .. } => "wsd-polish",
            Schedule::Timed { cooldown, .. } => match cooldown {
                Cooldown::None => "hold",
                Cooldown::AfterWarmup => "anneal",
                Cooldown::Last(_) => "wsd-updates",
            },
        }
    }

    pub fn warmup(self, budget: u32) -> u32 {
        match self.schedule {
            Schedule::Fast => 10,
            Schedule::Constant | Schedule::FlatCosine => 0,
            Schedule::Timed { warmup, .. } => warmup,
            Schedule::WsdPolish { prefix, .. } => (prefix / 50).max(1),
            _ => (budget / 50).max(1),
        }
    }

    /// The update at the plateau's last rate. Cosine decay starts on the next one.
    pub fn cooldown_start(self, budget: u32) -> u32 {
        match self.schedule {
            Schedule::Wsd | Schedule::FlatCosine => budget - budget / 5,
            Schedule::WsdPolish { prefix, .. } => prefix - prefix / 5,
            Schedule::Cosine => self.warmup(budget),
            Schedule::Timed {
                warmup,
                cooldown: Cooldown::AfterWarmup,
            } => warmup,
            Schedule::Timed {
                cooldown: Cooldown::Last(updates),
                ..
            } => budget.saturating_sub(updates),
            _ => budget,
        }
    }

    pub fn rate(self, peak: f64, step: u32, budget: u32) -> f64 {
        let budget = if let Some((prefix, ratio)) = self.polish() {
            if step > prefix {
                return peak * ratio;
            }
            prefix
        } else {
            budget
        };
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

    #[test]
    fn timed_schedules_warm_up_over_the_given_updates() -> Result<()> {
        let hold = AdamWPlan::trial("hold:4", 0.9, 0.98, 1e-8)?;
        let rates: Vec<_> = (1..=6).map(|step| hold.rate(1.0, step, 6)).collect();
        assert_eq!(rates, [0.25, 0.5, 0.75, 1.0, 1.0, 1.0]);
        let at_once = AdamWPlan::trial("hold:0", 0.9, 0.98, 1e-8)?;
        assert_eq!(at_once.rate(1.0, 1, 6), 1.0);
        let anneal = AdamWPlan::trial("anneal:4", 0.9, 0.98, 1e-8)?;
        assert_eq!(anneal.rate(1.0, 2, 24), 0.5);
        assert_eq!(anneal.rate(1.0, 4, 24), 1.0);
        assert!((anneal.rate(1.0, 14, 24) - 0.5).abs() < 1e-14);
        assert_eq!(anneal.rate(1.0, 24, 24), 0.0);
        let wsd = AdamWPlan::trial("wsd:4:10", 0.9, 0.98, 1e-8)?;
        assert_eq!((wsd.warmup(50), wsd.cooldown_start(50)), (4, 40));
        assert_eq!(wsd.rate(1.0, 2, 50), 0.5);
        assert_eq!(wsd.rate(1.0, 40, 50), 1.0);
        assert!((wsd.rate(1.0, 45, 50) - 0.5).abs() < 1e-14);
        assert_eq!(wsd.rate(1.0, 50, 50), 0.0);
        assert!(AdamWPlan::trial("wsd:4", 0.9, 0.98, 1e-8).is_err());
        assert!(AdamWPlan::trial("hold:", 0.9, 0.98, 1e-8).is_err());
        assert!(AdamWPlan::trial("rest:4", 0.9, 0.98, 1e-8).is_err());
        Ok(())
    }

    #[test]
    fn polish_preserves_the_prefix_and_keeps_a_positive_rate() -> Result<()> {
        let plan = AdamWPlan::trial("wsd-polish:3000:0.05", 0.9, 0.95, 1e-8)?;
        assert_eq!(plan.warmup(6000), 60);
        assert_eq!(plan.cooldown_start(6000), 2400);
        for step in 1..=3000 {
            assert_eq!(
                plan.rate(0.06, step, 6000),
                AdamWPlan::WSD.rate(0.06, step, 3000)
            );
        }
        assert_eq!(plan.rate(0.06, 3001, 6000), 0.003);
        assert_eq!(plan.rate(0.06, 6000, 6000), 0.003);
        Ok(())
    }
}
