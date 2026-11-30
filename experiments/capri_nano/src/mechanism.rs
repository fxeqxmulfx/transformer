//! Locate quotient phases in CAPRI Nano's residual stream and test their
//! dependence on the even part of ReLU and on the final harmonic readout.

use crate::Outcome;
use crate::cert::{DEPTH, rate, read_state, weights};
use crate::data::{BATCH, P, Row, split};
use crate::grid::D;
use crate::harmonics::{Basis, Phase, add_mode, basis, norm_sq};
use crate::model::{Model, Q, gap};

const MODES: [usize; 4] = [31, 29, 14, 34];
const N: usize = MODES.len();
type Coefficients = [Phase; N];
type Directions = [[Phase; D]; N];

/// Fourier transform the fixed tied readout across its nonzero class rows.
fn directions(w: &[f64], basis: &Basis) -> Directions {
    MODES.map(|k| {
        std::array::from_fn(|i| {
            let mut sum = [0.0; 2];
            for q in 1..P {
                let [cos, sin] = basis[k][q];
                sum[0] += w[q * D + i] * cos;
                sum[1] -= w[q * D + i] * sin;
            }
            sum.map(|x| x / (P - 1) as f64)
        })
    })
}

fn coefficients(h: &[f64], directions: &Directions) -> Coefficients {
    std::array::from_fn(|i| {
        h.iter().zip(&directions[i]).fold([0.0; 2], |[re, im], (x, [u, v])| [re + x * u, im + x * v])
    })
}

#[derive(Default)]
struct PhaseStats {
    aligned: Coefficients,
    power: f64,
    rows: usize,
}

impl PhaseStats {
    fn record(&mut self, q: usize, z: Coefficients, basis: &Basis) {
        if q == 0 {
            return;
        }
        for (i, ([re, im], &k)) in z.into_iter().zip(&MODES).enumerate() {
            let [cos, sin] = basis[k][q];
            self.aligned[i][0] += re * cos - im * sin;
            self.aligned[i][1] += re * sin + im * cos;
            self.power += norm_sq([re, im]);
        }
        self.rows += 1;
    }

    fn mean(&self) -> Coefficients {
        self.aligned.map(|a| a.map(|x| x / self.rows as f64))
    }

    fn fitted_power(&self) -> f64 {
        2.0 * self.mean().into_iter().map(norm_sq).sum::<f64>()
    }

    /// Energy in the training-fitted quotient phases, and explained held-out energy.
    fn alignment(&self, train: &Self) -> (f64, f64) {
        let fitted = train.mean();
        let implied_power: f64 = fitted.into_iter().map(norm_sq).sum();
        let cross: f64 = self.mean().into_iter().zip(fitted).map(|([x, y], [u, v])| x * u + y * v).sum();
        (2.0 * implied_power, (2.0 * cross - implied_power) / (self.power / self.rows as f64))
    }
}

struct Score {
    correct: usize,
    unit_correct: usize,
    minimum: f64,
}

impl Score {
    const EMPTY: Self = Self { correct: 0, unit_correct: 0, minimum: f64::INFINITY };

    fn record(&mut self, q: usize, logits: &[f64]) {
        let margin = gap(logits, q);
        self.minimum = self.minimum.min(margin);
        self.correct += usize::from(margin > 0.0);
        self.unit_correct += usize::from(q != 0 && margin > 0.0);
    }
}

struct Readout<'a> {
    basis: &'a Basis,
    directions: Directions,
}

impl Readout<'_> {
    fn trace(
        &self,
        model: &Model,
        w: &[f64],
        rows: &[Row],
        mask: usize,
        mut evaluate: impl FnMut(Row, &[f64], Coefficients),
    ) -> [PhaseStats; DEPTH + 1] {
        let mut stages = std::array::from_fn(|_| PhaseStats::default());
        model.visit_batches(w, rows, &mut model.scratch(), mask, |part, scratch| {
            for (i, &row) in part.iter().enumerate() {
                for (block, stage) in stages[..DEPTH].iter_mut().enumerate() {
                    let h = &scratch.n[(block * BATCH + i) * D..][..D];
                    stage.record(row[2] as usize, coefficients(h, &self.directions), self.basis);
                }
                let z = coefficients(&scratch.h[i * D..][..D], &self.directions);
                stages[DEPTH].record(row[2] as usize, z, self.basis);
                evaluate(row, &scratch.z[i * Q..][..P], z);
            }
            false
        });
        stages
    }

    fn projections(&self, logits: &[f64], z: Coefficients) -> ([f64; P], [f64; P]) {
        let mut signal = [0.0; P];
        for (k, value) in MODES.into_iter().zip(z) {
            add_mode(&mut signal, k, value, self.basis);
        }
        let mean = logits[1..].iter().sum::<f64>() / (P - 1) as f64;
        let mut retained = signal.map(|s| mean + s);
        retained[0] = logits[0];
        let residual = std::array::from_fn(|q| logits[q] - signal[q]);
        (retained, residual)
    }
}

/// Measure which actual coordinate updates change the training-fitted phase
/// power under a fixed readout, with no additional optimizer steps.
fn update_power(fixed: &Readout<'_>, model: &Model, train: &[Row], t: usize, w: &[f64], next: &[f64], before: f64) {
    let power = |candidate: &[f64]| fixed.trace(model, candidate, train, 0, |_, _, _| {})[DEPTH].fitted_power();
    let print = |case: &str, value: f64| println!("power,{t},0,{DEPTH},{case},,,,{value:.9e},");
    print("before_update", before);
    print("whole_update", power(next));
    let shrink = 1.0 - rate(t) as f64 / 1_000_000.0;
    let decayed: Vec<_> = w.iter().map(|x| shrink * x).collect();
    print("decay_only", power(&decayed));

    let mut restored = next.to_vec();
    let table = 0..P * D;
    restored[table.clone()].copy_from_slice(&w[table.clone()]);
    print("hold_embedding", power(&restored));
    restored[table.clone()].copy_from_slice(&next[table]);
    for l in 0..DEPTH {
        let start = P * D + l * D * D;
        let block = start..start + D * D;
        restored[block.clone()].copy_from_slice(&w[block.clone()]);
        print(&format!("hold_block_{}", l + 1), power(&restored));
        restored[block.clone()].copy_from_slice(&next[block]);
    }
}

pub fn run(seed: u32, dir: &str, steps: &[usize], reference: usize, controls: bool, updates: bool) -> Outcome {
    let basis = basis();
    let (train, held) = split(seed);
    let model = Model::new(D, DEPTH);
    let masks = std::iter::once(0)
        .chain((0..DEPTH).map(|i| 1 << i))
        .chain([(1 << DEPTH) - 1])
        .filter(|&mask| controls || mask == 0);
    let load = |t| read_state(&format!("{dir}/state_{t}.bin"), t).map(|state| weights(&state));
    let fixed = Readout { basis: &basis, directions: directions(&load(reference)?, &basis) };
    println!("# seed={seed} modes={MODES:?} held={} fixed_readout={reference}", held.len());
    println!("kind,step,odd_relu_mask,stage,readout,correct,nonzero_correct,min_margin,phase_power,phase_explained");
    for &step in steps {
        let w = load(step)?;
        let readout = Readout { basis: &basis, directions: directions(&w, &basis) };
        for mask in masks.clone() {
            let train_stats = readout.trace(&model, &w, &train, mask, |_, _, _| {});
            let mut scores = [Score::EMPTY, Score::EMPTY, Score::EMPTY];
            let held_stats = readout.trace(&model, &w, &held, mask, |row, logits, z| {
                let q = row[2] as usize;
                let (retained, residual) = readout.projections(logits, z);
                scores[0].record(q, logits);
                scores[1].record(q, &retained);
                scores[2].record(q, &residual);
            });
            for (l, (test, train)) in held_stats.iter().zip(&train_stats).enumerate() {
                let (power, explained) = test.alignment(train);
                println!("phase,{step},{mask},{l},native,,,,{power:.9e},{explained:.9}");
            }
            for (score, kind) in scores.iter().zip(["raw", "four", "without_four"]) {
                println!(
                    "score,{step},{mask},{DEPTH},{kind},{},{},{:.9},,",
                    score.correct, score.unit_correct, score.minimum
                );
            }
        }
        let train_stats = fixed.trace(&model, &w, &train, 0, |_, _, _| {});
        let held_stats = fixed.trace(&model, &w, &held, 0, |_, _, _| {});
        for (l, (test, train)) in held_stats.iter().zip(&train_stats).enumerate() {
            let (power, explained) = test.alignment(train);
            println!("phase,{step},0,{l},fixed,,,,{power:.9e},{explained:.9}");
        }
        if updates {
            let next = load(step + 1)?;
            update_power(&fixed, &model, &train, step, &w, &next, train_stats[DEPTH].fitted_power());
        }
    }
    Ok(())
}
