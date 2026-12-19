//! S7e of `task.md`: the averaged dynamics. Training is replayed update by update from a
//! checkpoint, in windows of `N` updates, and each replayed epoch is checked bit for bit against
//! the saved one. A window's center is the mean `θ̄` of the weights at its updates; the centers'
//! motion is the slow motion. Three models predict it, with `P = 1/(√v̂ + ε)` from Adam's second
//! moments and `P̄` its mean over the window:
//! - snapshot: `−N·lr·P₀ ∇L(θ₀)`, the full-batch gradient at the window's first weights;
//! - center: `−N·lr·P̄ ∇L(θ̄)`, the full-batch gradient at the center;
//! - time: `−lr Σ_t P_t ∇L(θ_t)`, the full-batch gradient averaged over the window's weights.
//!
//! Each adds `−N·lr·wd·θ` for the decay. The time model minus the center model is what the
//! oscillation adds to the slow motion. A model's step from center `w` to center `w + 1` is the
//! mean of its steps in both windows. The steps are compared with the actual one in the weights,
//! in `K̂` through `χ_1`, and through the first order of the effective rank `r` of `K̂`, whose
//! gradient is the mean of those at both centers.

use crate::Result;
use crate::data::{BATCH, P, Row, Sampler, Split};
use crate::drift::weight_groups;
use crate::engine::{AdamW, Engine, State};
use crate::flow::{gradient_of, index, kernel, read};
use crate::spectrum::{C, Readout, discrete_log};
use crate::sphere::{Tracker, Units};

pub const HEADER: &str = "epoch,swing,step,reff,reff_end,actual,fo_actual,fo_center,fo_oscillation,fo_snapshot,\
cos_center,ratio_center,cos_time,ratio_time,cos_snapshot,ratio_snapshot,kcos_center,kratio_center,kcos_time,\
kratio_time,kcos_snapshot,kratio_snapshot,share_train,kratio_center_train,kratio_center_heldout";

/// What one window of the replay leaves.
struct Window {
    /// The epoch at the window's end.
    epoch: usize,
    center: Vec<f64>,
    /// The root mean square distance of the window's weights from the center.
    swing: f64,
    time: Vec<f64>,
    snapshot: Vec<f64>,
    precondition: Vec<f64>,
    /// `r` at the window's last weights, a checkpoint.
    reff_end: f64,
    spheres: Tracker,
}

/// What `rows` returns: the lines of `HEADER`, of `group_header` and of the spheres' header, one
/// per pair of consecutive windows, and how many replayed epochs had a checkpoint and how many of
/// those differed from it.
pub struct Output {
    pub lines: Vec<String>,
    pub groups: Vec<String>,
    pub spheres: Vec<String>,
    pub checked: usize,
    pub differed: usize,
}

/// What the analysis needs at a window's center.
struct Center {
    k: Vec<C>,
    reff: f64,
    /// The gradient of `r` in the weights.
    gradient: Vec<f64>,
    /// The center model's step.
    step: Vec<f64>,
}

fn full_gradient(engine: &mut Engine, split: &Split) -> Result<Vec<f32>> {
    engine.forward(&split.train)?;
    engine.backward(split.train.len())?;
    engine.gradient()
}

fn precondition(state: &State, adamw: AdamW) -> Vec<f64> {
    let bc2 = 1.0 - adamw.beta2.powi(state.step as i32);
    state.under_root().iter().map(|&v| 1.0 / ((f64::from(v) / bc2).sqrt() + adamw.epsilon)).collect()
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

/// The cosine of `x` and `y` and the ratio of their norms.
fn compare(x: &[f64], y: &[f64]) -> (f64, f64) {
    let (xx, yy) = (dot(x, x).sqrt(), dot(y, y).sqrt());
    (dot(x, y) / (xx * yy), xx / yy)
}

fn as_f32(x: &[f64]) -> Vec<f32> {
    x.iter().map(|&v| v as f32).collect()
}

/// Replays `windows` windows of `epochs` epochs each from `start`, the checkpoint of epoch
/// `from` in `dir`, with `sampler` already at that epoch.
pub fn rows(
    engine: &mut Engine,
    (split, adamw, sampler): (&Split, AdamW, &mut Sampler),
    (dir, from, start): (&std::path::Path, usize, &State),
    (shape, windows, epochs): (crate::model::Shape, usize, usize),
) -> Result<Output> {
    let (groups, mut group_lines, mut sphere_lines) = (weight_groups(shape), Vec::new(), Vec::new());
    let units = &Units::new(shape);
    let (_, log) = discrete_log();
    let chi = Readout::Mul(1).values(&log);
    let updates = split.train.len().div_ceil(BATCH);
    let (n, len) = (epochs * updates, start.params.len());
    let (mut epoch, mut checked, mut differed) = (from, 0, 0);
    engine.restore(start)?;
    let mut list = Vec::new();
    for _ in 0..windows {
        let (mut sum, mut squares, mut time, mut mean_p) = (vec![0.0; len], 0.0, vec![0.0; len], vec![0.0; len]);
        let (mut snapshot, mut spheres) = (Vec::new(), Tracker::new(units));
        for t in 0..n {
            let state = engine.state()?;
            let g = full_gradient(engine, split)?;
            let p = precondition(&state, adamw);
            for j in 0..len {
                let x = f64::from(state.params[j]);
                sum[j] += x;
                squares += x * x;
                time[j] -= adamw.rate * (p[j] * f64::from(g[j]) + adamw.decay * x);
                mean_p[j] += p[j] / n as f64;
            }
            if t == 0 {
                snapshot = time.iter().map(|s| s * n as f64).collect();
            }
            let batch: Vec<Row> = sampler.next().iter().map(|&i| split.train[i]).collect();
            engine.forward(&batch)?;
            engine.backward(batch.len())?;
            engine.update(adamw)?;
            spheres.step(units, &state.params, &engine.weights()?);
            if (t + 1) % updates == 0 {
                epoch += 1;
                let path = dir.join(format!("e{epoch:05}.bin"));
                if path.exists() {
                    checked += 1;
                    differed += usize::from(engine.state()? != State::load(&path)?);
                }
            }
        }
        let center: Vec<f64> = sum.iter().map(|s| s / n as f64).collect();
        let swing = (squares / n as f64 - dot(&center, &center)).max(0.0).sqrt();
        let (end, _) = read(engine, split, &chi)?;
        list.push(Window { epoch, center, swing, time, snapshot, precondition: mean_p, reff_end: end.reff, spheres });
    }
    let mut centers = Vec::new();
    for w in &list {
        engine.set_weights(&as_f32(&w.center))?;
        let (table, probs) = read(engine, split, &chi)?;
        let train = gradient_of(engine, &split.train, &probs[0], &table.w, &chi)?;
        let heldout = gradient_of(engine, &split.heldout, &probs[1], &table.w, &chi)?;
        let gradient = train.iter().zip(&heldout).map(|(a, b)| f64::from(*a) + f64::from(*b)).collect();
        let g = full_gradient(engine, split)?;
        let step = (0..len)
            .map(|j| -(n as f64) * adamw.rate * (w.precondition[j] * f64::from(g[j]) + adamw.decay * w.center[j]))
            .collect();
        centers.push(Center { k: table.k, reff: table.reff, gradient, step });
    }
    let mut training = vec![false; P * (P - 1)];
    split.train.iter().for_each(|row| training[index(row)] = true);
    let mut lines = Vec::new();
    for i in 0..list.len().saturating_sub(1) {
        let (w, c, d) = (&list[i], &centers[i], &centers[i + 1]);
        let mean = |x: &[f64], y: &[f64]| -> Vec<f64> { x.iter().zip(y).map(|(a, b)| (a + b) / 2.0).collect() };
        let actual: Vec<f64> = list[i + 1].center.iter().zip(&w.center).map(|(a, b)| a - b).collect();
        let by_center = mean(&c.step, &d.step);
        let by_time = mean(&w.time, &list[i + 1].time);
        let by_snapshot = mean(&w.snapshot, &list[i + 1].snapshot);
        let oscillation: Vec<f64> = by_time.iter().zip(&by_center).map(|(a, b)| a - b).collect();
        let gradient = mean(&c.gradient, &d.gradient);
        let mut fields = vec![
            w.epoch.to_string(),
            format!("{:.4e}", w.swing),
            format!("{:.4e}", dot(&actual, &actual).sqrt()),
            format!("{:.6}", c.reff),
            format!("{:.6}", w.reff_end),
            format!("{:.4e}", d.reff - c.reff),
        ];
        for step in [&actual, &by_center, &oscillation, &by_snapshot] {
            fields.push(format!("{:.4e}", dot(&gradient, step)));
        }
        for step in [&by_center, &by_time, &by_snapshot] {
            let (cos, ratio) = compare(step, &actual);
            fields.push(format!("{cos:.4}"));
            fields.push(format!("{ratio:.4}"));
        }
        let flat = |k: &[C], base: &[C]| -> Vec<f64> {
            k.iter().zip(base).flat_map(|(a, b)| [a.0 - b.0, a.1 - b.1]).collect()
        };
        let moved = flat(&d.k, &c.k);
        // The squared norm of a flattened change of `K̂` over the training cells and the held-out ones.
        let halves = |x: &[f64]| -> (f64, f64) {
            x.chunks(2).zip(&training).fold((0.0, 0.0), |(t, h), (z, &is)| {
                let s = z[0] * z[0] + z[1] * z[1];
                if is { (t + s, h) } else { (t, h + s) }
            })
        };
        let (actual_train, actual_heldout) = halves(&moved);
        let mut split_center = (0.0, 0.0);
        for (m, step) in [&by_center, &by_time, &by_snapshot].into_iter().enumerate() {
            let weights: Vec<f64> = w.center.iter().zip(step).map(|(a, b)| a + b).collect();
            engine.set_weights(&as_f32(&weights))?;
            let change = flat(&kernel(engine, split, &chi)?, &c.k);
            if m == 0 {
                let (t, h) = halves(&change);
                split_center = ((t / actual_train).sqrt(), (h / actual_heldout).sqrt());
            }
            let (cos, ratio) = compare(&change, &moved);
            fields.push(format!("{cos:.4}"));
            fields.push(format!("{ratio:.4}"));
        }
        fields.push(format!("{:.4}", actual_train / (actual_train + actual_heldout)));
        fields.push(format!("{:.4}", split_center.0));
        fields.push(format!("{:.4}", split_center.1));
        lines.push(fields.join(","));
        // Each group's part of the actual step and of the center model's, alone from the center.
        let scale = dot(&moved, &moved).sqrt();
        let mut parts = vec![w.epoch.to_string()];
        let mut sums = [vec![0.0; moved.len()], vec![0.0; moved.len()]];
        for (_, range) in &groups {
            for (sum, step) in sums.iter_mut().zip([&actual, &by_center]) {
                let mut weights = w.center.clone();
                range.clone().for_each(|j| weights[j] += step[j]);
                engine.set_weights(&as_f32(&weights))?;
                let change = flat(&kernel(engine, split, &chi)?, &c.k);
                sum.iter_mut().zip(&change).for_each(|(s, x)| *s += x);
                parts.push(format!("{:.4}", dot(&change, &change).sqrt() / scale));
            }
        }
        let gap = |sum: &[f64]| -> f64 {
            let d: Vec<f64> = sum.iter().zip(&moved).map(|(a, b)| a - b).collect();
            dot(&d, &d).sqrt() / scale
        };
        parts.push(format!("{:.4}", gap(&sums[0])));
        parts.push(format!("{:.4}", dot(&sums[1], &sums[1]).sqrt() / scale));
        group_lines.push(parts.join(","));
        sphere_lines.push(w.spheres.fields(units, w.epoch, &w.center, &list[i + 1].center, &by_center));
    }
    Ok(Output { lines, groups: group_lines, spheres: sphere_lines, checked, differed })
}

/// The header of the lines per group: for each weight group, the norm of the change of `K̂` that
/// its part of the actual step and of the center model's step make alone, over the norm of the
/// actual change; then the distance of the sum of the groups' actual changes from the actual
/// change, and the norm of the sum of the center model's, on the same scale.
pub fn group_header(shape: crate::model::Shape) -> String {
    let names: Vec<String> = weight_groups(shape)
        .into_iter()
        .flat_map(|(name, _)| [format!("{name}_actual"), format!("{name}_center")])
        .collect();
    format!("epoch,{},sum_gap_actual,sum_center", names.join(","))
}
