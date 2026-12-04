//! The short search of “The smallest capri-micro that divides modulo 97” in
//! `experiments/rotate90_analytic/README.md`, for W16/D4/FFN16 in binary64. Each seed draws its
//! own split, minibatch order and weights, as there; every epoch scores the held-out half with
//! the exact forward pass, and a run stops at its first epoch without a mistake.

use crate::data::{self, Row, Sampler};
use crate::model::{self, SHAPE, VOCAB};
use crate::{Result, bf16_forward, save, triples};
use std::sync::Mutex;

/// `anneal:WARMUP,EPOCHS,LR,WD`: a linear warmup over `WARMUP` updates, then a cosine to zero at
/// the last of the `10 · EPOCHS` updates; betas 0.9 and 0.98, epsilon `10⁻⁸`, and the decay on
/// every weight.
#[derive(Clone, Debug)]
pub struct Trial {
    pub warmup: usize,
    pub epochs: usize,
    pub lr: f64,
    pub wd: f64,
}

impl Trial {
    pub fn parse(text: &str) -> Result<Trial> {
        let rest = text.strip_prefix("anneal:").ok_or("expected anneal:WARMUP,EPOCHS,LR,WD")?;
        let fields: Vec<&str> = rest.split(',').collect();
        let [warmup, epochs, lr, wd] = fields[..] else {
            return Err("expected anneal:WARMUP,EPOCHS,LR,WD".into());
        };
        Ok(Trial { warmup: warmup.parse()?, epochs: epochs.parse()?, lr: lr.parse()?, wd: wd.parse()? })
    }

    /// The rate of `AdamWPlan::rate` for `anneal` at the one-based update `step`.
    pub fn rate(&self, step: usize) -> f64 {
        let budget = 10 * self.epochs;
        if self.warmup < budget && step > self.warmup {
            let progress = (step - self.warmup) as f64 / (budget - self.warmup) as f64;
            self.lr * 0.5 * (1.0 + (std::f64::consts::PI * progress).cos())
        } else {
            self.lr * (step as f64 / self.warmup.max(1) as f64).min(1.0)
        }
    }

    pub fn name(&self) -> String {
        format!("anneal:{},{},{},{}", self.warmup, self.epochs, self.lr, self.wd)
    }
}

/// Held-out answers with a positive margin under the exact forward pass.
pub fn heldout_correct(w: &[f64], heldout: &[Row]) -> usize {
    let r = model::rows(SHAPE, w);
    heldout
        .iter()
        .filter(|&&[a, b, y]| {
            let z = model::logits(SHAPE, w, &r, a, b);
            (0..VOCAB).all(|q| q == y || z[q] < z[y])
        })
        .count()
}

/// Train one seed under one trial; return the first perfect epoch, the best count and its epoch,
/// and the count after every epoch. The weights of the first perfect epoch go to `out`.
fn run(trial: &Trial, seed: u32, out: &str) -> Result<(Option<usize>, usize, usize, Vec<usize>)> {
    let (train, heldout) = data::split(seed);
    let rows = triples(&train);
    let mut sampler = Sampler::new(seed, train.len());
    let mut w = data::initial(seed);
    let (mut m, mut v) = (vec![0.0; w.len()], vec![0.0; w.len()]);
    let (b1, b2, eps) = (0.9f64, 0.98f64, 1e-8);
    let (mut best, mut best_epoch, mut curve) = (heldout_correct(&w, &heldout), 0, vec![]);
    curve.push(best);
    for epoch in 1..=trial.epochs {
        for step in 10 * (epoch - 1) + 1..=10 * epoch {
            let batch: Vec<_> = sampler.next().iter().map(|&i| rows[i]).collect();
            let (_, g) = model::gradient(&w, &batch, 1, bf16_forward());
            let rate = trial.rate(step);
            let (f1, f2) = (1.0 - b1.powi(step as i32), 1.0 - b2.powi(step as i32));
            for k in 0..w.len() {
                m[k] = b1 * m[k] + (1.0 - b1) * g[k];
                v[k] = b2 * v[k] + (1.0 - b2) * g[k] * g[k];
                w[k] = (1.0 - rate * trial.wd) * w[k] - rate * (m[k] / f1) / ((v[k] / f2).sqrt() + eps);
            }
        }
        let correct = heldout_correct(&w, &heldout);
        curve.push(correct);
        if correct > best {
            (best, best_epoch) = (correct, epoch);
        }
        if correct == heldout.len() {
            save(&format!("{out}/s{seed}-{}.txt", trial.name()), &w)?;
            return Ok((Some(epoch), best, best_epoch, curve));
        }
    }
    Ok((None, best, best_epoch, curve))
}

/// Run every trial on every seed with `workers` threads and write one row per run to `table`.
pub fn search(table: &str, seeds: &[u32], trials: &[Trial], workers: usize) -> Result<()> {
    let out = std::path::Path::new(table).with_extension("weights");
    let out = out.to_str().ok_or("path")?.to_owned();
    std::fs::create_dir_all(&out)?;
    let jobs: Vec<(Trial, u32)> = trials.iter().flat_map(|t| seeds.iter().map(move |&s| (t.clone(), s))).collect();
    let next = Mutex::new(0usize);
    let rows = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                loop {
                    let job = {
                        let mut n = next.lock().unwrap();
                        let job = jobs.get(*n).cloned();
                        *n += 1;
                        job
                    };
                    let Some((trial, seed)) = job else { break };
                    let line = match run(&trial, seed, &out) {
                        Ok((first, best, at, curve)) => {
                            let first = first.map_or(String::new(), |e| e.to_string());
                            let curve: Vec<String> = curve.iter().map(usize::to_string).collect();
                            format!("\"{}\",{seed},{first},{best},{at},{}", trial.name(), curve.join(" "))
                        }
                        Err(e) => format!("\"{}\",{seed},error {e},,,", trial.name()),
                    };
                    println!("{}", line.rsplit_once(',').map_or(line.as_str(), |(head, _)| head));
                    rows.lock().unwrap().push(line);
                }
            });
        }
    });
    let mut rows = rows.into_inner().unwrap();
    rows.sort();
    let text = format!("trial,seed,first100,best,best_epoch,curve\n{}\n", rows.join("\n"));
    Ok(std::fs::write(table, text)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anneal_matches_the_lean_rate() {
        let t = Trial::parse("anneal:40,400,0.02,0.03").unwrap();
        for step in [1, 7, 40, 41, 1000, 3999, 4000] {
            assert!((t.rate(step) - crate::adamw_rate(step)).abs() < 1e-15, "update {step}");
        }
    }
}
