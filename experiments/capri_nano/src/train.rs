//! Plain gradient descent and AdamW with optional AMSGrad.
//! The schedules follow `src/Transformer/Rotate90/CapriMini/Training.lean`.

use crate::data::*;
use crate::model::*;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Optimizer {
    #[default]
    AdamWithWeightDecay,
    Amsgrad,
    StochasticGradientDescent,
}

#[derive(Clone, Debug, Default)]
pub struct Cfg {
    pub d: usize,
    pub depth: usize,
    pub split: u32,
    pub seed: u32,
    pub budget: usize,
    pub schedule: String,
    pub optimizer: Optimizer,
    pub peak: f64,
    pub b1: f64,
    pub b2: f64,
    pub eps: f64,
    pub wde: f64,
    pub wdf: f64,
}

impl Cfg {
    /// Width-32 Fast configuration shared by the seed search and affine forecast.
    pub fn fast(depth: usize, seed: u32) -> Self {
        Self {
            d: 32,
            depth,
            split: seed,
            seed,
            budget: 20_000,
            schedule: "fast".into(),
            optimizer: Optimizer::AdamWithWeightDecay,
            peak: 0.1,
            b1: 0.9,
            b2: 0.98,
            eps: 1e-8,
            wde: 1e-4,
            wdf: 1e-4,
        }
    }

    pub fn rate(&self, step: usize) -> f64 {
        let n = self.budget;
        let warmup = match self.schedule.as_str() {
            "flat-cosine" | "constant" => 0,
            "fast" => 10,
            "wsd" | "cosine" => (n / 50).max(1),
            other => panic!("unknown schedule {other}"),
        };
        let start = match self.schedule.as_str() {
            "cosine" => warmup,
            "fast" | "constant" => n,
            _ => n - n / 5,
        };
        if start < n && start < step {
            let t = (step.min(n) - start) as f64 / (n - start) as f64;
            self.peak / 2.0 * (1.0 + (std::f64::consts::PI * t).cos())
        } else {
            self.peak * (step as f64 / warmup.max(1) as f64).min(1.0)
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Architecture {
    Original,
    Tied,
    Separate,
}

pub struct Run {
    pub model: Model,
    pub w: Vec<f64>,
    pub m: Vec<f64>,
    pub v: Vec<f64>,
    maximum_second_moment: Option<Vec<f64>>,
    pub t: usize,
    pub g: Vec<f64>,
    pub train: Vec<Row>,
    pub heldout: Vec<Row>,
    sampler: Sampler,
    s: Scratch,
    pub loss: f64,
    rows: Vec<Row>,
    p1: f64,
    p2: f64,
    cfg: Cfg,
}

impl Run {
    pub fn new(cfg: &Cfg) -> Self {
        Self::for_task(cfg, Task::Division, Architecture::Original)
    }

    pub fn for_task(configuration: &Cfg, task: Task, architecture: Architecture) -> Self {
        let model = Model::new(configuration.d, configuration.depth);
        // Append the untied classifier so the input and block draws stay identical.
        let parameters = model.size() + usize::from(architecture == Architecture::Separate) * P * model.d;
        let weights = if architecture != Architecture::Original {
            initial_with_variance(configuration.seed, parameters, 1.0 / configuration.d as f64)
        } else {
            initial(configuration.seed, configuration.d, configuration.depth)
        };
        let (train, heldout) = task.split(configuration.split);
        let moments = if configuration.optimizer == Optimizer::StochasticGradientDescent { 0 } else { parameters };
        Run {
            w: weights,
            m: vec![0.0; moments],
            v: vec![0.0; moments],
            maximum_second_moment: (configuration.optimizer == Optimizer::Amsgrad).then(|| vec![0.0; parameters]),
            g: vec![0.0; parameters],
            t: 0,
            sampler: Sampler::new(configuration.seed, train.len()),
            s: model.scratch(),
            model,
            train,
            heldout,
            loss: 0.0,
            rows: vec![],
            p1: 1.0,
            p2: 1.0,
            cfg: configuration.clone(),
        }
    }
    /// The traces of the last batch.
    pub fn trace(&self) -> &Scratch {
        &self.s
    }
    /// The last rate with the bias corrections.
    pub fn last(&self) -> (f64, f64, f64, &Cfg) {
        (self.cfg.rate(self.t), 1.0 - self.p1, 1.0 - self.p2, &self.cfg)
    }
    /// One update; returns the rows of its batch.
    pub fn step_rows(&mut self) -> Vec<Row> {
        self.loss = self.step();
        std::mem::take(&mut self.rows)
    }
    /// One update; returns the batch loss.
    pub fn step(&mut self) -> f64 {
        self.step_with_gradient(Model::gradient, None)
    }

    /// Reuse the same sampler, moments and bias corrections with an affine logit model.
    pub fn step_affine(&mut self, anchor: &[f64], approximation: Approximation) -> f64 {
        self.step_affine_with_trial(anchor, approximation, None)
    }

    /// Advance the surrogate and write the exact-gradient trial weights from
    /// the same starting weights, moment buffers and batch.
    pub fn step_affine_with_trial(
        &mut self,
        anchor: &[f64],
        approximation: Approximation,
        trial: Option<&mut [f64]>,
    ) -> f64 {
        self.step_with_gradient(
            |model, w, rows, scratch, g| model.affine_gradient(anchor, w, rows, scratch, g, approximation),
            trial,
        )
    }

    pub(crate) fn step_with_gradient(
        &mut self,
        gradient: impl FnOnce(&Model, &[f64], &[Row], &mut Scratch, &mut [f64]) -> f64,
        trial: Option<&mut [f64]>,
    ) -> f64 {
        self.try_step_with_gradient(
            |model, weights, rows, scratch, output| Ok(gradient(model, weights, rows, scratch, output)),
            trial,
        )
        .expect("the supplied gradient is infallible")
    }

    pub(crate) fn try_step_with_gradient(
        &mut self,
        gradient: impl FnOnce(&Model, &[f64], &[Row], &mut Scratch, &mut [f64]) -> Result<f64, String>,
        mut trial: Option<&mut [f64]>,
    ) -> Result<f64, String> {
        self.g.fill(0.0);
        let batch = self.sampler.next();
        let mut rows = Vec::with_capacity(BATCH);
        rows.extend(batch.iter().map(|&i| self.train[i]));
        if let Some(trial) = &mut trial {
            trial.fill(0.0);
            self.model.gradient(&self.w, &rows, &mut self.s, trial);
        }
        let loss = gradient(&self.model, &self.w, &rows, &mut self.s, &mut self.g)?;
        self.rows = rows;
        Ok(self.apply_gradient(loss, self.rows.len(), trial))
    }

    /// Sum the unaveraged gradients at fixed weights, including the short final chunk.
    pub(crate) fn step_full_batch(
        &mut self,
        partial: &mut [f64],
        mut gradient: impl FnMut(&Model, &[f64], &[Row], &mut Scratch, &mut [f64]) -> Result<f64, String>,
    ) -> Result<f64, String> {
        assert_eq!(partial.len(), self.g.len());
        self.g.fill(0.0);
        let mut loss = 0.0;
        for rows in self.train.chunks(BATCH) {
            partial.fill(0.0);
            loss += gradient(&self.model, &self.w, rows, &mut self.s, partial)?;
            for (total, contribution) in self.g.iter_mut().zip(partial.iter()) {
                *total += contribution;
            }
        }
        Ok(self.apply_gradient(loss, self.train.len(), None))
    }

    fn apply_gradient(&mut self, loss: f64, count: usize, mut trial: Option<&mut [f64]>) -> f64 {
        self.t += 1;
        let c = &self.cfg;
        let k = 1.0 / count as f64;
        let lr = c.rate(self.t);
        if c.optimizer == Optimizer::StochasticGradientDescent {
            for (index, (weight, gradient)) in self.w.iter_mut().zip(&mut self.g).enumerate() {
                *gradient *= k;
                let decay = if index < P * c.d { c.wde } else { c.wdf };
                let retained = (1.0 - lr * decay) * *weight;
                if let Some(alternative) = &mut trial {
                    alternative[index] = retained - lr * (k * alternative[index]);
                }
                *weight = retained - lr * *gradient;
            }
            return loss * k;
        }
        self.p1 *= c.b1;
        self.p2 *= c.b2;
        let (f1, f2) = (1.0 / (1.0 - self.p1), 1.0 / (1.0 - self.p2));
        let te = P * c.d;
        let update = |w, m, v, g, wd, previous_maximum: Option<f64>| {
            let m = c.b1 * m + (1.0 - c.b1) * g;
            let v: f64 = c.b2 * v + (1.0 - c.b2) * g * g;
            // Take the coordinatewise maximum before bias correction. Keep v for the next recurrence.
            let maximum = previous_maximum.map_or(v, |previous| previous.max(v));
            let w = (1.0 - lr * wd) * w - lr * f1 * m / ((f2 * maximum).sqrt() + c.eps);
            (w, m, v, maximum)
        };
        for i in 0..self.w.len() {
            let g = k * self.g[i];
            self.g[i] = g;
            let wd = if i < te { c.wde } else { c.wdf };
            let previous = self.maximum_second_moment.as_ref().map(|values| values[i]);
            if let Some(trial) = &mut trial {
                trial[i] = update(self.w[i], self.m[i], self.v[i], k * trial[i], wd, previous).0;
            }
            let maximum;
            (self.w[i], self.m[i], self.v[i], maximum) = update(self.w[i], self.m[i], self.v[i], g, wd, previous);
            if let Some(values) = &mut self.maximum_second_moment {
                values[i] = maximum;
            }
        }
        loss * k
    }
    /// Total correct over both halves, with the smallest margin.
    pub fn score(&mut self) -> (usize, usize, f64) {
        let (a, x) = self.model.score(&self.w, &self.train, &mut self.s);
        let (b, y) = self.model.score(&self.w, &self.heldout, &mut self.s);
        (a, b, x.min(y))
    }
}

impl Run {
    /// The held-out half is answered perfectly by the current weights.
    pub fn perfect(&mut self) -> bool {
        self.model.perfect(&self.w, &self.heldout, &mut self.s)
    }
    /// Smallest held-out gap of the answer over a competitor.
    pub fn margin(&mut self) -> f64 {
        self.model.score(&self.w, &self.heldout, &mut self.s).1
    }
}

impl Run {
    /// The first update with a perfect held-out score, while `go(update, smoothed loss)` holds.
    pub fn first_perfect(&mut self, go: impl Fn(usize, f64) -> bool) -> Option<usize> {
        let mut loss = 9.0;
        for t in 1..=self.cfg.budget {
            loss = 0.8 * loss + 0.2 * self.step();
            if !loss.is_finite() || !go(t, loss) {
                return None;
            }
            if loss < 1.0 && self.perfect() {
                return Some(t);
            }
        }
        None
    }
}

impl std::fmt::Display for Cfg {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(
            f,
            "d={} depth={} seed={} budget={} schedule={} peak={}",
            self.d, self.depth, self.seed, self.budget, self.schedule, self.peak
        )?;
        if self.optimizer == Optimizer::StochasticGradientDescent {
            write!(f, " momentum=0")?;
        } else {
            write!(f, " b1={} b2={} eps={:e}", self.b1, self.b2, self.eps)?;
        }
        write!(f, " wd={} wde={}", self.wdf, self.wde)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn amsgrad_takes_each_maximum_before_bias_correction() {
        let mut configuration = Cfg::fast(4, 421);
        configuration.optimizer = Optimizer::Amsgrad;
        configuration.schedule = "constant".into();
        let mut run = Run::for_task(&configuration, Task::Addition, Architecture::Tied);
        let mut partial = vec![0.0; run.w.len()];
        let coordinates = [0, P * configuration.d];
        let mut expected = coordinates.map(|index| run.w[index]);
        let mut first = [0.0; 2];
        let mut second = [0.0; 2];
        let mut maximum = [0.0_f64; 2];
        // The table and projection peak at different times, followed by shrinking moments.
        for gradients in [[2.0, -1.0], [0.0, 3.0], [0.0, 0.0], [1.0, 0.0]] {
            run.step_full_batch(&mut partial, |_, _, rows, _, output| {
                for (index, gradient) in coordinates.into_iter().zip(gradients) {
                    output[index] = rows.len() as f64 * gradient;
                }
                Ok(0.0)
            })
            .unwrap();
            let step = run.t as i32;
            for (slot, index) in coordinates.into_iter().enumerate() {
                let gradient = gradients[slot];
                first[slot] = 0.9 * first[slot] + 0.1 * gradient;
                second[slot] = 0.98 * second[slot] + 0.02 * gradient * gradient;
                maximum[slot] = maximum[slot].max(second[slot]);
                let numerator = first[slot] / (1.0 - 0.9_f64.powi(step));
                let denominator = (maximum[slot] / (1.0 - 0.98_f64.powi(step))).sqrt() + 1e-8;
                expected[slot] = 0.99999 * expected[slot] - 0.1 * numerator / denominator;
                assert!((run.v[index] - second[slot]).abs() < 1e-14);
                assert!((run.maximum_second_moment.as_ref().unwrap()[index] - maximum[slot]).abs() < 1e-14);
                assert!((run.w[index] - expected[slot]).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn trial_matches_full_update_from_surrogate_moments() {
        let cfg = Cfg::fast(4, 421);
        let mut reference = Run::new(&cfg);
        let mut surrogate = Run::new(&cfg);
        let mut with_trial = Run::new(&cfg);
        let anchor = surrogate.w.clone();
        let mut weights = vec![0.0; anchor.len()];
        for _ in 0..4 {
            reference.w.copy_from_slice(&surrogate.w);
            reference.m.copy_from_slice(&surrogate.m);
            reference.v.copy_from_slice(&surrogate.v);
            reference.step();
            surrogate.step_affine(&anchor, Approximation::Masks);
            with_trial.step_affine_with_trial(&anchor, Approximation::Masks, Some(&mut weights));
            assert_eq!(weights, reference.w);
            assert_eq!(with_trial.w, surrogate.w);
            assert_eq!(with_trial.m, surrogate.m);
            assert_eq!(with_trial.v, surrogate.v);
        }
        assert_ne!(weights, surrogate.w);
    }
}
