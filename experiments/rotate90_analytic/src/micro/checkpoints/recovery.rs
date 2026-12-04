//! The joint character and nonzero-mass probe of each native softmax row.
use super::spectrum::{Complex, Matchings, excess_bracket};
use crate::Result;
use crate::data::{BATCH, P, Split};
use crate::engine::Engine;
use std::f64::consts::TAU;

pub(super) struct Codes {
    phases: [Complex; P],
    normals: [Complex; P - 1],
    supports: [[f64; P - 1]; P],
}

impl Codes {
    pub fn new() -> Self {
        let step = TAU / (P - 1) as f64;
        let normals = std::array::from_fn(|j| Complex::phase((j as f64 + 0.5) * step));
        let mut phases = [Complex::default(); P];
        let mut token = 1;
        for j in 0..P - 1 {
            phases[token] = Complex::phase(j as f64 * step);
            token = token * 5 % P;
        }
        let supports = std::array::from_fn(|q| std::array::from_fn(|j| normals[j].dot(phases[q])));
        Self {
            phases,
            normals,
            supports,
        }
    }

    /// The smaller of the two exact nonzero-label scalar gaps from Lean.
    fn nonzero_gap(&self, q: usize, x: Complex, m: f64) -> f64 {
        let angle = TAU / (P - 1) as f64;
        let alignment = self.phases[q].dot(x);
        let quadrature = self.phases[q].cross(x);
        let l = (alignment - angle.cos() * m) / (1.0 - angle.cos());
        (l - (1.0 - m)).min(3.0 * l - m - quadrature.abs() / angle.sin())
    }

    /// For each wrong label the comparison hull is a pyramid over the
    /// nonzero polygon at level one, with tip (phase(q)/2, 1/2).
    fn zero_gap(&self, x: Complex, m: f64) -> f64 {
        let scale = (2.0 * m - 1.0) * (TAU / (2 * (P - 1)) as f64).cos();
        let projections = self.normals.map(|normal| normal.dot(x));
        self.supports[1..]
            .iter()
            .map(|support| {
                projections
                    .iter()
                    .zip(support)
                    .map(|(projection, current)| projection - (1.0 - m) * current - scale)
                    .fold(0.5 - m, f64::max)
            })
            .fold(f64::INFINITY, f64::min)
    }
}

pub(super) struct Metrics {
    correct: usize,
    margin: f64,
    train_correct: usize,
    train_margin: f64,
    train_error: f64,
    train_nonzero_alignment: f64,
    excess: (f64, f64),
    nonzero_recovery: f64,
    zero_recovery: f64,
}

impl Metrics {
    pub fn csv(&self) -> String {
        format!(
            "{},{:.9},{},{:.9},{:.9},{:.9},{:.9},{:.9},{:.9},{:.9}",
            self.correct,
            self.margin,
            self.train_correct,
            self.train_margin,
            self.train_error,
            self.train_nonzero_alignment,
            self.excess.0,
            self.excess.1,
            self.nonzero_recovery,
            self.zero_recovery,
        )
    }
}

pub(super) fn measure(
    gpu: &mut Engine,
    split: &Split,
    codes: &Codes,
    matchings: &Matchings,
) -> Result<Metrics> {
    let mut metrics = Metrics {
        correct: 0,
        margin: f64::INFINITY,
        train_correct: 0,
        train_margin: f64::INFINITY,
        train_error: 0.0,
        train_nonzero_alignment: 0.0,
        excess: (0.0, 0.0),
        nonzero_recovery: f64::INFINITY,
        zero_recovery: f64::INFINITY,
    };
    // Column-major layout for LAPACK: cell (a,b) is at (b - 1)*P + a.
    let mut features = vec![Complex::default(); P * (P - 1)];
    let mut ideal = features.clone();
    let mut observed = vec![false; features.len()];
    let mut train_nonzero = 0;
    for (seen, rows) in [(true, &split.train), (false, &split.heldout)] {
        for batch in rows.chunks(BATCH) {
            gpu.forward(batch)?;
            let logits = gpu.read_logits(batch.len())?;
            for (&[a, b, q], logits) in batch.iter().zip(logits.chunks_exact(P)) {
                let [a, b, q] = [a as usize, b as usize, q as usize];
                let highest = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let competing = logits
                    .iter()
                    .enumerate()
                    .filter(|(k, _)| *k != q)
                    .map(|(_, &z)| z)
                    .fold(f32::NEG_INFINITY, f32::max);
                if logits.iter().any(|z| !z.is_finite()) {
                    return Err("nonfinite native logits at monitored checkpoint".into());
                }
                let mut x = Complex::default();
                let mut total = 0.0;
                let mut nonzero_mass = 0.0;
                for (k, &z) in logits.iter().enumerate() {
                    let weight = (f64::from(z) - f64::from(highest)).exp();
                    total += weight;
                    if k != 0 {
                        x.add_scaled(codes.phases[k], weight);
                        nonzero_mass += weight;
                    }
                }
                let cell = (b - 1) * P + a;
                let x = x.scaled(total.recip());
                let m = nonzero_mass / total;
                features[cell] = x;
                ideal[cell] = codes.phases[q];
                observed[cell] = seen;
                let margin = f64::from(logits[q]) - f64::from(competing);
                if seen {
                    metrics.train_correct += usize::from(margin > 0.0);
                    metrics.train_margin = metrics.train_margin.min(margin);
                    if q != 0 {
                        train_nonzero += 1;
                        metrics.train_nonzero_alignment += x.dot(ideal[cell]);
                    }
                    metrics.train_error += x.minus(ideal[cell]).norm_squared();
                } else {
                    metrics.margin = metrics.margin.min(margin);
                    metrics.correct += usize::from(margin > 0.0);
                    if q == 0 {
                        metrics.zero_recovery = metrics.zero_recovery.min(codes.zero_gap(x, m));
                    } else {
                        metrics.nonzero_recovery =
                            metrics.nonzero_recovery.min(codes.nonzero_gap(q, x, m));
                    }
                }
            }
        }
    }
    metrics.train_nonzero_alignment /= f64::from(train_nonzero);
    metrics.excess = excess_bracket(&features, &ideal, &observed, matchings)?;
    Ok(metrics)
}

#[test]
fn probe_slack_agrees_on_codes_and_midpoints() {
    let codes = Codes::new();
    let correct = codes.phases[1];
    let neighbor = codes.phases[5];
    let mut midpoint = correct.scaled(0.5);
    midpoint.add_scaled(neighbor, 0.5);
    assert!(codes.nonzero_gap(1, correct, 1.0) > 0.0);
    assert!(codes.nonzero_gap(1, midpoint, 1.0).abs() < 1e-11);
    assert!(codes.zero_gap(Complex::default(), 0.0) > 0.0);
    assert!(codes.zero_gap(neighbor.scaled(0.5), 0.5).abs() < 1e-12);
    assert!(codes.zero_gap(neighbor, 1.0).abs() < 1e-12);
}
