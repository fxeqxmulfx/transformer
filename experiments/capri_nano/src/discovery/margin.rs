//! Compare the signed discovery margin after two AdamW updates starting
//! from the same surrogate state. Saved checkpoints only score the forecast.

pub(in crate::discovery) mod transport;

use super::{Aligned, RelativeClasses, affine, measure};
use crate::Outcome;
use crate::cert::{DEPTH, read_state, weights};
use crate::data::Row;
use crate::model::{Approximation, Model};
use crate::train::{Cfg, Run};
use std::ops::RangeInclusive;

#[derive(Clone, Copy)]
struct Score {
    projection: f64,
    energy: f64,
}

impl Score {
    fn margin(self) -> f64 {
        2.0 * self.projection.powi(2) - self.energy
    }
}

fn score(model: &Model, w: &[f64], rows: &[Row], classes: &RelativeClasses, direction: &Aligned) -> Score {
    let output = measure(model, w, rows, classes);
    Score {
        projection: output.mean.iter().zip(direction).map(|(x, v)| x * v).sum(),
        energy: output.coherent + output.residual,
    }
}

fn direction(seed: u32, witness: usize, rows: &[Row], classes: &RelativeClasses) -> Result<Aligned, &'static str> {
    let mut direction = affine::checkpoint_witness(seed, witness, rows, classes);
    let norm = direction.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm <= 0.0 || !norm.is_finite() {
        return Err("the forecast witness must have finite, positive norm");
    }
    for x in &mut direction {
        *x /= norm;
    }
    Ok(direction)
}

pub(super) fn run(
    dir: &str,
    steps: RangeInclusive<usize>,
    seed: u32,
    witness: usize,
    validate: bool,
    rows: &[Row],
    classes: &RelativeClasses,
) -> Outcome {
    let direction = direction(seed, witness, rows, classes)?;

    let mut run = Run::new(&Cfg::fast(DEPTH, seed));
    let mut anchor = run.w.clone();
    let mut trial_weights = vec![0.0; run.w.len()];
    let mut surrogate = score(&run.model, &run.w, rows, classes, &direction);
    let (mut local_projection, mut local_energy, mut local_margin) = (0.0, 0.0, 0.0);
    let (mut sum_projection, mut sum_energy, mut sum_margin) = (0.0, 0.0, 0.0);
    println!(concat!(
        "step,surrogate_projection,surrogate_energy,surrogate_margin,",
        "local_projection,local_energy,local_margin,",
        "corrected_margin,corrected_projection,corrected_energy,joint_corrected_margin,",
        "checkpoint_projection,checkpoint_energy,checkpoint_margin,",
        "remaining_projection,remaining_energy,remaining_margin"
    ));
    for t in 0..=*steps.end() {
        if steps.contains(&t) {
            let corrected =
                Score { projection: surrogate.projection + sum_projection, energy: surrogate.energy + sum_energy };
            let corrected_margin = surrogate.margin() + sum_margin;
            print!(
                concat!("{},{:.12e},{:.12e},{:.12e},{:.12e},{:.12e},{:.12e},", "{:.12e},{:.12e},{:.12e},{:.12e}"),
                t,
                surrogate.projection,
                surrogate.energy,
                surrogate.margin(),
                local_projection,
                local_energy,
                local_margin,
                corrected_margin,
                corrected.projection,
                corrected.energy,
                corrected.margin()
            );
            if validate {
                let w = weights(&read_state(&format!("{dir}/state_{t}.bin"), t)?);
                let checkpoint = score(&run.model, &w, rows, classes, &direction);
                println!(
                    ",{:.12e},{:.12e},{:.12e},{:.12e},{:.12e},{:.12e}",
                    checkpoint.projection,
                    checkpoint.energy,
                    checkpoint.margin(),
                    checkpoint.projection - corrected.projection,
                    checkpoint.energy - corrected.energy,
                    checkpoint.margin() - corrected_margin
                );
            } else {
                println!(",,,,,,");
            }
        }
        if t == *steps.end() {
            break;
        }
        affine::refresh_anchor(&run, &mut anchor, 2);
        run.step_affine_with_trial(&anchor, Approximation::Masks, Some(&mut trial_weights));
        let trial = score(&run.model, &trial_weights, rows, classes, &direction);
        surrogate = score(&run.model, &run.w, rows, classes, &direction);
        local_projection = trial.projection - surrogate.projection;
        local_energy = trial.energy - surrogate.energy;
        local_margin = trial.margin() - surrogate.margin();
        sum_projection += local_projection;
        sum_energy += local_energy;
        sum_margin += local_margin;
    }
    Ok(())
}
