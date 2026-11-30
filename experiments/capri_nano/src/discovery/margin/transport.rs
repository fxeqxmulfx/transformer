//! Propagate AdamW defects by a fractional secant of the full update at
//! the independently generated anchored-mask states.

use super::{RelativeClasses, affine, direction, score};
use crate::Outcome;
use crate::cert::{DEPTH, read_state, weights};
use crate::data::Row;
use crate::model::Approximation;
use crate::train::{Cfg, Run};
use std::ops::RangeInclusive;

pub struct Options {
    pub seed: u32,
    pub witness: usize,
    pub fraction: f64,
    pub validate: bool,
}

#[derive(Clone, Copy, Default)]
struct Error {
    weight: f64,
    moment: f64,
    root: f64,
}

fn advance(
    surrogate: &mut Run,
    anchor: &mut [f64],
    trial: &mut Run,
    shifted_trial: &mut Run,
    correction: &mut [Error],
    fraction: f64,
) {
    // These buffers share the surrogate's sampling clock. Replace the
    // numerical state before each trial, so neither trial is a trajectory.
    trial.w.copy_from_slice(&surrogate.w);
    trial.m.copy_from_slice(&surrogate.m);
    trial.v.copy_from_slice(&surrogate.v);
    for (i, e) in correction.iter().enumerate() {
        shifted_trial.w[i] = surrogate.w[i] + fraction * e.weight;
        shifted_trial.m[i] = surrogate.m[i] + fraction * e.moment;
        shifted_trial.v[i] =
            if e.root == 0.0 { surrogate.v[i] } else { (surrogate.v[i].sqrt() + fraction * e.root).powi(2) };
    }
    trial.step();
    shifted_trial.step();
    affine::refresh_anchor(surrogate, anchor, 2);
    surrogate.step_affine(anchor, Approximation::Masks);
    for (i, e) in correction.iter_mut().enumerate() {
        let root = trial.v[i].sqrt();
        *e = Error {
            weight: trial.w[i] - surrogate.w[i] + (shifted_trial.w[i] - trial.w[i]) / fraction,
            moment: trial.m[i] - surrogate.m[i] + (shifted_trial.m[i] - trial.m[i]) / fraction,
            root: root - surrogate.v[i].sqrt() + (shifted_trial.v[i].sqrt() - root) / fraction,
        };
    }
}

pub(in crate::discovery) fn run(
    dir: &str,
    steps: RangeInclusive<usize>,
    options: &Options,
    rows: &[Row],
    classes: &RelativeClasses,
) -> Outcome {
    let fraction = options.fraction;
    if !(0.0 < fraction && fraction < 1.0) {
        return Err("the transport fraction must be between zero and one".into());
    }
    let direction = direction(options.seed, options.witness, rows, classes)?;
    let cfg = Cfg::fast(DEPTH, options.seed);
    let mut surrogate = Run::new(&cfg);
    let mut trial = Run::new(&cfg);
    let mut shifted_trial = Run::new(&cfg);
    let mut anchor = surrogate.w.clone();
    let mut correction = vec![Error::default(); anchor.len()];
    let mut predicted_weights = anchor.clone();
    println!(concat!(
        "step,surrogate_margin,predicted_projection,predicted_energy,predicted_margin,weight_correction_max,",
        "checkpoint_projection,checkpoint_energy,checkpoint_margin"
    ));
    for t in 0..=*steps.end() {
        if steps.contains(&t) {
            for (i, e) in correction.iter().enumerate() {
                predicted_weights[i] = surrogate.w[i] + e.weight;
            }
            let base = score(&surrogate.model, &surrogate.w, rows, classes, &direction);
            let prediction = score(&surrogate.model, &predicted_weights, rows, classes, &direction);
            let max = correction.iter().map(|e| e.weight.abs()).fold(0.0, f64::max);
            print!(
                "{t},{:.12e},{:.12e},{:.12e},{:.12e},{max:.12e}",
                base.margin(),
                prediction.projection,
                prediction.energy,
                prediction.margin()
            );
            if options.validate {
                let w = weights(&read_state(&format!("{dir}/state_{t}.bin"), t)?);
                let checkpoint = score(&surrogate.model, &w, rows, classes, &direction);
                println!(",{:.12e},{:.12e},{:.12e}", checkpoint.projection, checkpoint.energy, checkpoint.margin());
            } else {
                println!(",,,");
            }
        }
        if t == *steps.end() {
            break;
        }
        advance(&mut surrogate, &mut anchor, &mut trial, &mut shifted_trial, &mut correction, fraction);
        if correction.iter().any(|e| !e.weight.is_finite() || !e.moment.is_finite() || !e.root.is_finite()) {
            return Err(format!("non-finite transport at update {}", t + 1).into());
        }
    }
    Ok(())
}
