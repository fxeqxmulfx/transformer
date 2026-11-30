//! Multiplicative character projections of the tied logits of saved CAPRI Nano
//! states. Uses the division character code of review/flat_spectrum.md, with
//! binary64 checkpoint evaluation and the original logit for class zero.

use crate::Outcome;
use crate::cert::{DEPTH, read_state, weights};
use crate::data::{P, Row, split};
use crate::grid::D;
use crate::model::{Model, gap};
use std::f64::consts::TAU;

const UNITS: usize = P - 1;
const NYQUIST: usize = UNITS / 2;
pub(crate) type Phase = [f64; 2];
pub(crate) type Basis = [[Phase; P]; NYQUIST + 1];

/// The 96 units in order of their logarithm to base 5, a generator modulo 97.
pub(crate) fn basis() -> Basis {
    let mut units = [0; UNITS];
    let mut q = 1;
    for unit in &mut units {
        *unit = q;
        q = q * 5 % P;
    }
    std::array::from_fn(|k| {
        let mut mode = [[0.0; 2]; P];
        for (j, &q) in units.iter().enumerate() {
            let (sin, cos) = (TAU * ((k * j) % UNITS) as f64 / UNITS as f64).sin_cos();
            mode[q] = [cos, sin];
        }
        mode
    })
}

struct Sample {
    target: usize,
    logits: [f64; P],
    modes: [Phase; NYQUIST + 1],
}

fn forward(model: &Model, weights: &[f64], rows: &[Row], basis: &Basis) -> Vec<Sample> {
    let mut result = Vec::with_capacity(rows.len());
    model.visit_logits(weights, rows, &mut model.scratch(), |row, logits| {
        let modes = std::array::from_fn(|k| {
            let [re, im] = logits
                .iter()
                .zip(&basis[k])
                .fold([0.0, 0.0], |[re, im], (&s, [cos, sin])| [re + s * cos, im - s * sin]);
            [re / UNITS as f64, im / UNITS as f64]
        });
        result.push(Sample { target: row[2] as usize, logits: logits.try_into().unwrap(), modes });
        false
    });
    result
}

fn aligned(sample: &Sample, k: usize, basis: &Basis) -> Phase {
    let [re, im] = sample.modes[k];
    let [cos, sin] = basis[k][sample.target];
    [re * cos - im * sin, re * sin + im * cos]
}

/// Fit one complex scale per mode using only training rows with nonzero quotient.
fn fit(train: &[Sample], basis: &Basis) -> [Phase; NYQUIST + 1] {
    let count = train.iter().filter(|s| s.target != 0).count() as f64;
    std::array::from_fn(|k| {
        let [re, im] = train.iter().filter(|s| s.target != 0).fold([0.0, 0.0], |[re, im], s| {
            let [x, y] = aligned(s, k, basis);
            [re + x, im + y]
        });
        [re / count, im / count]
    })
}

pub(crate) fn norm_sq([re, im]: Phase) -> f64 {
    re * re + im * im
}

fn multiplicity(k: usize) -> f64 {
    if k == 0 || k == NYQUIST { 1.0 } else { 2.0 }
}

/// Add a real mode and its conjugate to the nonzero-class scores.
pub(crate) fn add_mode(scores: &mut [f64; P], mode: usize, [re, im]: Phase, basis: &Basis) {
    let weight = multiplicity(mode);
    for (score, [cos, sin]) in scores[1..].iter_mut().zip(basis[mode][1..].iter().copied()) {
        *score += weight * (re * cos - im * sin);
    }
}

struct ResultAt {
    correct: usize,
    units_correct: usize,
    margin: f64,
    units_margin: f64,
    energy: f64,
    residual: f64,
}

impl Default for ResultAt {
    fn default() -> Self {
        Self {
            correct: 0,
            units_correct: 0,
            margin: f64::INFINITY,
            units_margin: f64::INFINITY,
            energy: 0.0,
            residual: 0.0,
        }
    }
}

impl ResultAt {
    fn record(&mut self, scores: &[f64], target: usize) {
        let gap = gap(scores, target);
        self.correct += usize::from(gap > 0.0);
        self.margin = self.margin.min(gap);
        if target != 0 {
            self.units_correct += usize::from(gap > 0.0);
            self.units_margin = self.units_margin.min(gap);
        }
    }
}

fn sweep(samples: &[Sample], basis: &Basis, order: &[usize], fit: &[Phase; NYQUIST + 1]) -> OutcomeWithScores {
    let mut full = ResultAt::default();
    let mut prefixes: [ResultAt; NYQUIST + 1] = std::array::from_fn(|_| ResultAt::default());
    let mut reconstruction_error: f64 = 0.0;
    for sample in samples {
        full.record(&sample.logits, sample.target);
        let mut scores = [sample.modes[0][0]; P];
        scores[0] = sample.logits[0];
        prefixes[0].record(&scores, sample.target);
        let (mut energy, mut residual) = (0.0, 0.0);
        for (i, &k) in order.iter().enumerate() {
            add_mode(&mut scores, k, sample.modes[k], basis);
            let prefix = &mut prefixes[i + 1];
            prefix.record(&scores, sample.target);
            if sample.target != 0 {
                let weight = multiplicity(k);
                let [x, y] = aligned(sample, k, basis);
                let [fx, fy] = fit[k];
                energy += weight * norm_sq(sample.modes[k]);
                residual += weight * norm_sq([x - fx, y - fy]);
                prefix.energy += energy;
                prefix.residual += residual;
            }
        }
        for (projected, original) in scores.iter().zip(sample.logits) {
            reconstruction_error = reconstruction_error.max((projected - original).abs());
        }
    }
    if reconstruction_error > 1e-10 || prefixes[NYQUIST].correct != full.correct {
        return Err(
            format!("full harmonic bank failed to reconstruct logits (max error {reconstruction_error:e})").into()
        );
    }
    Ok((full, prefixes))
}

type OutcomeWithScores = Result<(ResultAt, [ResultAt; NYQUIST + 1]), Box<dyn std::error::Error + Send + Sync>>;

pub fn run(seed: u32, dir: &str, select: usize, steps: &[usize]) -> Outcome {
    let basis = basis();
    let (train, held) = split(seed);
    let model = Model::new(D, DEPTH);
    let load = |t| read_state(&format!("{dir}/state_{t}.bin"), t).map(|state| weights(&state));
    let reference = forward(&model, &load(select)?, &train, &basis);
    let reference_fit = fit(&reference, &basis);
    let mut order: Vec<_> = (1..=NYQUIST).collect();
    order.sort_by(|&a, &b| {
        (multiplicity(b) * norm_sq(reference_fit[b])).total_cmp(&(multiplicity(a) * norm_sq(reference_fit[a])))
    });
    let units_held = held.iter().filter(|r| r[2] != 0).count();
    println!("# seed={seed} select={select} train={} held={} held_units={units_held}", train.len(), held.len());
    println!(
        "step,modes,last_mode,train_correct,held_correct,held_units_correct,held_margin,held_units_margin,held_phase_r2,held_energy_fraction"
    );
    for &t in steps {
        let weights = load(t)?;
        let train_samples = if t == select { None } else { Some(forward(&model, &weights, &train, &basis)) };
        let train_samples = train_samples.as_deref().unwrap_or(&reference);
        let held_samples = forward(&model, &weights, &held, &basis);
        let fit = fit(train_samples, &basis);
        let (train_full, train_prefixes) = sweep(train_samples, &basis, &order, &fit)?;
        let (held_full, held_prefixes) = sweep(&held_samples, &basis, &order, &fit)?;
        println!(
            "{t},raw,,{},{},{},{:.9},{:.9},,",
            train_full.correct, held_full.correct, held_full.units_correct, held_full.margin, held_full.units_margin
        );
        for (k, (train, held)) in train_prefixes.iter().zip(&held_prefixes).enumerate() {
            let last_mode = k.checked_sub(1).map_or(0, |i| order[i]);
            let alignment = if held.energy == 0.0 { f64::NAN } else { 1.0 - held.residual / held.energy };
            let fraction = held.energy / held_prefixes[NYQUIST].energy;
            println!(
                "{t},{k},{last_mode},{},{},{},{:.9},{:.9},{alignment:.6},{fraction:.6}",
                train.correct, held.correct, held.units_correct, held.margin, held.units_margin
            );
        }
    }
    Ok(())
}
