//! S8 of `task.md`: recipe changes meant to keep the held-out cells after the solve. From the
//! solve on, training is the gradient flow of the train loss (S7h), and only the loss, the
//! regularizer or the schedule can change that flow. A recipe is the fourth field of a trial,
//! `LR:WD:EPS:RECIPE`, its changes joined by `+`:
//!
//! - `ls=A`: cross-entropy against labels smoothed by `A`, which has a minimum at finite margins;
//! - `up=L`: `L·θ` added to the gradient of every `Up` weight, an ℓ² penalty on `Up` alone;
//! - `cap=M`: no gradient from a cell whose margin is at least `M`, so the run stops by itself once
//!   every training margin reaches `M`;
//! - `freeze=E`: no gradient to `Up` from epoch `E` on;
//! - `wsd=S-E`: the rate constant to epoch `S`, then falling linearly to 0 at epoch `E`, 0 after.
//! - `sharpness=T`: the cross-entropy of `T` times the logits, and at `T = 0` its limit, the linear loss
//!   `mean_q z_q − z_y` that no answer ever satisfies (`waves/count.md`).
//!
//! `amsgrad` alone, with no value, divides by the root of the largest second moment so far instead of
//! the current one.

use crate::Result;
use crate::data::{self, Row};
use crate::engine::{AdamW, Engine};
use crate::model::Shape;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Recipe {
    pub smooth: f64,
    pub cap: Option<f64>,
    pub up_decay: f64,
    pub freeze_up: Option<usize>,
    pub wsd: Option<(usize, usize)>,
    pub amsgrad: bool,
    pub sharpness: Option<f64>,
}

/// `p − e_y` over the rows, `p` the softmax of `sharpness` times the logits. It is the gradient of the
/// mean cross-entropy of the sharpened logits over `sharpness`, a factor that AdamW does not see.
fn sharp_residual(logits: &[f32], rows: &[Row], sharpness: f32) -> Vec<f32> {
    let mut residual = Vec::with_capacity(logits.len());
    let scale = 1.0 / rows.len() as f32;
    for (row, &[_, _, label]) in logits.chunks(data::P).zip(rows) {
        let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f32> = row.iter().map(|logit| (sharpness * (logit - top)).exp()).collect();
        let total: f32 = weights.iter().sum();
        residual.extend(
            weights
                .iter()
                .zip(0..)
                .map(|(weight, candidate)| scale * (weight / total - if candidate == label { 1.0 } else { 0.0 })),
        );
    }
    residual
}

impl Recipe {
    /// The recipe in the fourth `:` field of `trial`, the plain one when there is none.
    pub fn parse(trial: &str) -> Result<Self> {
        let mut recipe = Self::default();
        let Some(field) = trial.split(':').nth(3) else {
            return Ok(recipe);
        };
        for change in field.split('+').filter(|c| !c.is_empty()) {
            if change == "amsgrad" {
                recipe.amsgrad = true;
                continue;
            }
            let (name, value) = change.split_once('=').ok_or("a change is NAME=VALUE")?;
            match name {
                "ls" => recipe.smooth = value.parse()?,
                "cap" => recipe.cap = Some(value.parse()?),
                "sharpness" => recipe.sharpness = Some(value.parse()?),
                "up" => recipe.up_decay = value.parse()?,
                "freeze" => recipe.freeze_up = Some(value.parse()?),
                "wsd" => {
                    let (s, e) = value.split_once('-').ok_or("wsd=START-END")?;
                    recipe.wsd = Some((s.parse()?, e.parse()?));
                }
                _ => return Err(format!("unknown change {name}").into()),
            }
        }
        Ok(recipe)
    }

    /// The rate during `epoch` (counted from 1) for the base rate `rate`.
    pub fn rate(&self, rate: f64, epoch: usize) -> f64 {
        match self.wsd {
            Some((start, end)) if epoch > start => rate * end.saturating_sub(epoch) as f64 / (end - start) as f64,
            _ => rate,
        }
    }

    /// One update on `rows` during `epoch`.
    pub fn step(&self, engine: &mut Engine, shape: Shape, rows: &[Row], adamw: AdamW, epoch: usize) -> Result<()> {
        engine.forward(rows)?;
        match self.sharpness {
            Some(sharpness) => {
                let logits = engine.read_logits(rows.len())?;
                engine.backward_logits(&sharp_residual(&logits, rows, sharpness as f32))?;
            }
            None => engine.backward_shaped(rows.len(), self.smooth, self.cap)?,
        }
        let frozen = self.freeze_up.is_some_and(|e| epoch >= e);
        if frozen || self.up_decay > 0.0 {
            let (mut g, w) = (engine.gradient()?, engine.weights()?);
            for l in 0..shape.depth {
                for i in shape.up(l)..shape.down(l) {
                    g[i] = if frozen { 0.0 } else { g[i] + (self.up_decay * f64::from(w[i])) as f32 };
                }
            }
            engine.set_gradient(&g)?;
        }
        let adamw = AdamW { rate: self.rate(adamw.rate, epoch), ..adamw };
        if self.amsgrad { engine.update_amsgrad(adamw) } else { engine.update(adamw) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recipes_parse_and_schedule() -> Result<()> {
        assert_eq!(Recipe::parse("0.1:0:3e-4")?, Recipe::default());
        let r = Recipe::parse("0.1:0:3e-4:ls=0.01+cap=6+up=1e-4+freeze=1250+wsd=600-1200+amsgrad")?;
        assert_eq!(
            r,
            Recipe {
                smooth: 0.01,
                cap: Some(6.0),
                up_decay: 1e-4,
                freeze_up: Some(1250),
                wsd: Some((600, 1200)),
                amsgrad: true,
                sharpness: None
            }
        );
        assert_eq!((r.rate(0.1, 600), r.rate(0.1, 900), r.rate(0.1, 1200), r.rate(0.1, 5000)), (0.1, 0.05, 0.0, 0.0));
        Ok(())
    }
}

#[cfg(test)]
mod sharpness_tests {
    use super::*;

    /// At sharpness 0 every candidate pulls alike; at any sharpness a row's residual adds up to 0, and at 1
    /// it is the softmax less the label.
    #[test]
    fn the_residual_is_that_of_the_sharpened_softmax() {
        let mut logits = vec![0.0f32; data::P];
        logits[3] = 2.0;
        let rows = [[3, 1, 3]];
        let flat = sharp_residual(&logits, &rows, 0.0);
        assert!((flat[0] - 1.0 / 97.0).abs() < 1e-7 && (flat[3] - (1.0 / 97.0 - 1.0)).abs() < 1e-7);
        let plain = sharp_residual(&logits, &rows, 1.0);
        let total = 96.0 + 2.0f32.exp();
        assert!((plain[0] - 1.0 / total).abs() < 1e-7 && plain.iter().sum::<f32>().abs() < 1e-5);
    }
}

#[cfg(test)]
mod gpu_tests {
    use super::*;
    use crate::data::{self, P};
    use crate::model;
    use kernite_cuda::Cuda;

    /// The GPU's gradient of the label-smoothed cross-entropy matches central differences of the
    /// binary64 loss along a fixed direction of every weight.
    #[test]
    #[ignore = "requires NVIDIA CUDA"]
    fn smoothed_gradient_matches_the_binary64_reference() -> Result<()> {
        let shape = Shape::new(16, 4, 16);
        let weights = data::initial(11, shape.width, shape.depth, shape.hidden);
        let mut engine = Engine::new(&Cuda::new()?, shape, &weights)?;
        let rows = [[92, 1, 92], [7, 7, 1], [0, 9, 0], [96, 95, 50], [5, 1, 5]];
        let alpha = 0.1;
        engine.forward(&rows)?;
        engine.backward_shaped(rows.len(), alpha, None)?;
        let grad = engine.gradient()?;
        let w: Vec<f64> = weights.iter().map(|&x| f64::from(x)).collect();
        let loss = |w: &[f64]| {
            let total: f64 = rows
                .iter()
                .map(|&[a, b, q]| {
                    let z = model::logits(w, shape, a, b);
                    let top = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let lse = top + z.iter().map(|v| (v - top).exp()).sum::<f64>().ln();
                    let target = |k: usize| alpha / P as f64 + if k == q as usize { 1.0 - alpha } else { 0.0 };
                    (0..P).map(|k| target(k) * (lse - z[k])).sum::<f64>()
                })
                .sum();
            total / rows.len() as f64
        };
        let direction = |i: usize| (((i * 17 + 5) % 23) as f64 - 11.0) / 11.0;
        let h = 1e-6;
        let at = |s: f64| w.iter().enumerate().map(|(i, x)| x + s * direction(i)).collect::<Vec<_>>();
        let numerical = (loss(&at(h)) - loss(&at(-h))) / (2.0 * h);
        let analytic: f64 = grad.iter().enumerate().map(|(i, &g)| f64::from(g) * direction(i)).sum();
        assert!((analytic - numerical).abs() < 1e-3 * numerical.abs().max(1.0), "GPU {analytic}, binary64 {numerical}");
        Ok(())
    }
}

#[cfg(test)]
mod cap_tests {
    use super::*;
    use crate::data;
    use kernite_cuda::Cuda;

    /// A cap below every margin silences every row, and a cap above every margin changes nothing.
    #[test]
    #[ignore = "requires NVIDIA CUDA"]
    fn cap_silences_exactly_the_rows_past_it() -> Result<()> {
        let shape = Shape::new(16, 4, 16);
        let mut engine = Engine::new(&Cuda::new()?, shape, &data::initial(11, 16, 4, 16))?;
        let rows = [[92, 1, 92], [7, 7, 1], [0, 9, 0], [96, 95, 50], [5, 1, 5]];
        let mut gradient = |cap: Option<f64>| -> Result<Vec<f32>> {
            engine.forward(&rows)?;
            engine.backward_shaped(rows.len(), 0.0, cap)?;
            engine.gradient()
        };
        let plain = gradient(None)?;
        assert!(gradient(Some(f64::NEG_INFINITY))?.iter().all(|&g| g == 0.0));
        let above = gradient(Some(1e6))?;
        assert!(plain.iter().zip(&above).all(|(a, b)| (a - b).abs() <= 1e-6 * a.abs().max(1e-3)));
        Ok(())
    }
}
