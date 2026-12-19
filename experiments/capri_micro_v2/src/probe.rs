//! Metrics of a checkpoint, for `task.md`: S1, the regime of the optimizer (the share of weights
//! in Adam's gradient regime and the sharpness of the training loss, plain and preconditioned),
//! and S2, the margins and the size of the next step against the norm of each group of weights.

use crate::Result;
use crate::data::{HALF, P, Row, Split};
use crate::engine::{AdamW, Engine, State};
use crate::model::Shape;

/// The gradient of the mean cross-entropy of `rows` at `weights`.
fn gradient(engine: &mut Engine, rows: &[Row], weights: &[f32]) -> Result<Vec<f64>> {
    engine.set_weights(weights)?;
    engine.forward(rows)?;
    engine.backward(rows.len())?;
    Ok(engine.gradient()?.into_iter().map(f64::from).collect())
}

/// The largest eigenvalue in modulus of `D H D`, `H` the Hessian of the training loss at `theta`
/// and `D` the diagonal `scale`, by 30 rounds of power iteration. Each product `H w` is a central
/// difference of two gradients, `θ ± h w` rounded to FP32, with `‖h w‖ = relative · ‖θ‖`.
fn top_eigenvalue(engine: &mut Engine, train: &[Row], theta: &[f32], scale: &[f64], relative: f64) -> Result<f64> {
    let n = theta.len();
    let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let theta_norm = norm(&theta.iter().map(|&x| f64::from(x)).collect::<Vec<_>>());
    let mut u: Vec<f64> = (0..n).map(|i| (((i * 7919 + 13) % 101) as f64 - 50.0) / 50.0).collect();
    let mut lambda = 0.0;
    for _ in 0..30 {
        let un = norm(&u);
        u.iter_mut().for_each(|x| *x /= un);
        let w: Vec<f64> = u.iter().zip(scale).map(|(x, s)| x * s).collect();
        let h = relative * theta_norm / norm(&w);
        let shifted = |sign: f64| -> Vec<f32> {
            theta.iter().zip(&w).map(|(&t, x)| (f64::from(t) + sign * h * x) as f32).collect()
        };
        let (plus, minus) = (shifted(1.0), shifted(-1.0));
        let (gp, gm) = (gradient(engine, train, &plus)?, gradient(engine, train, &minus)?);
        let hw: Vec<f64> = gp.iter().zip(&gm).map(|(a, b)| (a - b) / (2.0 * h)).collect();
        let au: Vec<f64> = hw.iter().zip(scale).map(|(x, s)| x * s).collect();
        lambda = au.iter().zip(&u).map(|(a, b)| a * b).sum();
        u = au;
    }
    engine.set_weights(theta)?;
    Ok(lambda)
}

/// Mean cross-entropy, hits and the margin `z_label − max_{q ≠ label} z_q` of each row.
pub fn margins(engine: &mut Engine, rows: &[Row]) -> Result<(f64, usize, Vec<f64>)> {
    engine.forward(rows)?;
    let logits = engine.read_logits(rows.len())?;
    let (mut loss, mut hits, mut margins) = (0.0, 0, Vec::with_capacity(rows.len()));
    for (row, z) in rows.iter().zip(logits.chunks(P)) {
        let z: Vec<f64> = z.iter().map(|&x| f64::from(x)).collect();
        let label = row[2] as usize;
        let top = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let lse = top + z.iter().map(|x| (x - top).exp()).sum::<f64>().ln();
        loss += lse - z[label];
        let rival =
            z.iter().enumerate().filter(|&(q, _)| q != label).map(|(_, &x)| x).fold(f64::NEG_INFINITY, f64::max);
        margins.push(z[label] - rival);
        hits += usize::from(z[label] > rival);
    }
    Ok((loss / rows.len() as f64, hits, margins))
}

pub const HEADER: &str = "epoch,step,train_loss,heldout_loss,train_hits,heldout_hits,train_min_margin,\
heldout_min_margin,margin_bound,gd_fraction,lr_lambda_pre,lambda_plain,norm_e,norm_up,norm_down,\
angle_e,angle_up,angle_down,worst_heldout,batch_max_lr_lambda_pre,short_lr_lambda_pre,linf,grad_l1,grad_dot_theta";

/// One CSV row of S1 and S2 metrics for the checkpoint `state` taken after `epoch` epochs.
/// `batches` are the minibatches of the next epoch: the sharpness of each one's loss, through
/// the same preconditioner, gives the largest over the full ones and the value of the short last.
pub fn row(
    engine: &mut Engine,
    shape: Shape,
    split: &Split,
    adamw: AdamW,
    epoch: usize,
    state: &State,
    batches: &[Vec<Row>],
) -> Result<String> {
    engine.restore(state)?;
    let (train_loss, train_hits, train_m) = margins(engine, &split.train)?;
    let (heldout_loss, heldout_hits, heldout_m) = margins(engine, &split.heldout)?;
    let min = |m: &[f64]| m.iter().cloned().fold(f64::INFINITY, f64::min);
    let Shape { width: w, depth, hidden: h, .. } = shape;
    let bound = w as f64 * (2.0 + (depth as f64 / 2.0).sqrt());

    // S1: Adam's denominator √v̂ + ε, the share of weights where ε dominates it, and the sharpness.
    let t = state.step as i32;
    let (bc1, bc2) = (1.0 - adamw.beta1.powi(t), 1.0 - adamw.beta2.powi(t));
    let root: Vec<f64> = state.under_root().iter().map(|&v| (f64::from(v) / bc2).sqrt()).collect();
    let gd = root.iter().filter(|&&r| r < adamw.epsilon).count() as f64 / root.len() as f64;
    let pre: Vec<f64> = root.iter().map(|r| 1.0 / (r + adamw.epsilon).sqrt()).collect();
    let ones = vec![1.0; root.len()];
    let lambda_pre = top_eigenvalue(engine, &split.train, &state.params, &pre, 1e-5)?;
    let lambda_plain = top_eigenvalue(engine, &split.train, &state.params, &ones, 1e-5)?;
    // S5: the full-batch gradient against the ℓ∞ ball of AdamW (arXiv:2404.04454): the Frank–Wolfe
    // gap of `min L` over `‖x‖_∞ ≤ 1/λ` is `⟨g, θ⟩ + ‖g‖₁/λ`.
    let g = gradient(engine, &split.train, &state.params)?;
    engine.set_weights(&state.params)?;
    let linf = state.params.iter().fold(0f64, |m, &x| m.max(f64::from(x).abs()));
    let grad_l1: f64 = g.iter().map(|x| x.abs()).sum();
    let grad_dot: f64 = g.iter().zip(&state.params).map(|(a, &b)| a * f64::from(b)).sum();
    let (mut batch_max, mut short) = (f64::NAN, f64::NAN);
    for batch in batches {
        let lambda = adamw.rate * top_eigenvalue(engine, batch, &state.params, &pre, 1e-5)?;
        if batch.len() == crate::data::BATCH {
            batch_max = if batch_max.is_nan() { lambda } else { batch_max.max(lambda) };
        } else {
            short = lambda;
        }
    }

    // S2: group norms and the size of the momentum step lr·m̂/(√v̂ + ε) against them.
    let step: Vec<f64> =
        state.moments.iter().zip(&root).map(|(&m, r)| adamw.rate * f64::from(m) / bc1 / (r + adamw.epsilon)).collect();
    let theta: Vec<f64> = state.params.iter().map(|&x| f64::from(x)).collect();
    let sq = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>();
    let e_rows = (0..P).map(|q| q * w..(q + 1) * w);
    let angle_e = e_rows.map(|r| (sq(&step[r.clone()]) / sq(&theta[r])).sqrt()).sum::<f64>() / P as f64;
    let (mut up, mut down, mut up_step, mut down_step) = (0.0, 0.0, 0.0, 0.0);
    for l in 0..depth {
        let (u, d) = (shape.up(l)..shape.down(l), shape.down(l)..shape.down(l) + h * w);
        (up, up_step) = (up + sq(&theta[u.clone()]), up_step + sq(&step[u]));
        (down, down_step) = (down + sq(&theta[d.clone()]), down_step + sq(&step[d]));
    }
    let mut order: Vec<usize> = (0..heldout_m.len()).collect();
    order.sort_by(|&i, &j| heldout_m[i].total_cmp(&heldout_m[j]));
    let worst: Vec<String> = order[..3]
        .iter()
        .map(|&i| format!("{}/{}:{:.3}", split.heldout[i][0], split.heldout[i][1], heldout_m[i]))
        .collect();
    Ok(format!(
        "{epoch},{},{train_loss:.6e},{heldout_loss:.6e},{train_hits},{heldout_hits},{:.4},{:.4},{bound:.2},{gd:.4},\
         {:.3},{lambda_plain:.4e},{:.4},{:.4},{:.4},{angle_e:.3e},{:.3e},{:.3e},{},{batch_max:.3},{short:.3},{linf:.4},{grad_l1:.4e},{grad_dot:.4e}",
        state.step,
        min(&train_m),
        min(&heldout_m),
        adamw.rate * lambda_pre,
        sq(&theta[..P * w]).sqrt(),
        up.sqrt(),
        down.sqrt(),
        (up_step / up).sqrt(),
        (down_step / down).sqrt(),
        worst.join(" ")
    ))
}

/// The softmax of the logits of each of `cells`, `HALF` at a time.
pub fn probabilities(engine: &mut Engine, cells: &[Row]) -> Result<Vec<Vec<f64>>> {
    let mut out = Vec::with_capacity(cells.len());
    for chunk in cells.chunks(HALF) {
        engine.forward(chunk)?;
        for z in engine.read_logits(chunk.len())?.chunks(P) {
            let top = z.iter().map(|&x| f64::from(x)).fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = z.iter().map(|&x| (f64::from(x) - top).exp()).collect();
            let sum: f64 = e.iter().sum();
            out.push(e.into_iter().map(|x| x / sum).collect());
        }
    }
    Ok(out)
}

/// The rows `r_q = RMSNorm(E_q)` of the table, as the model reads them.
pub fn normalized_table(params: &[f32], width: usize) -> Vec<f64> {
    params[..P * width]
        .chunks(width)
        .flat_map(|row| {
            let ms = row.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / width as f64;
            let scale = 1.0 / (ms + crate::model::RMS_EPS).sqrt();
            row.iter().map(move |&x| f64::from(x) * scale)
        })
        .collect()
}

pub const MARGINS_HEADER: &str = "epoch,train_loss,train_min,train_q01,train_median,heldout_loss,heldout_min,\
heldout_q01,heldout_median,heldout_hits,heldout_below_train_min";

/// S7j: the margins of both halves at one checkpoint, their minimum, 1% quantile and median, and
/// how many held-out cells lie below the least training margin.
pub fn margin_row(engine: &mut Engine, split: &Split, epoch: usize) -> Result<String> {
    let quantiles = |mut m: Vec<f64>| {
        m.sort_by(f64::total_cmp);
        let at = |q: f64| m[((m.len() - 1) as f64 * q).round() as usize];
        (at(0.0), at(0.01), at(0.5), m)
    };
    let (train_loss, _, train) = margins(engine, &split.train)?;
    let (heldout_loss, hits, heldout) = margins(engine, &split.heldout)?;
    let (t0, t1, t50, _) = quantiles(train);
    let (h0, h1, h50, sorted) = quantiles(heldout);
    let below = sorted.iter().filter(|&&m| m < t0).count();
    Ok(format!(
        "{epoch},{train_loss:.6e},{t0:.4},{t1:.4},{t50:.4},{heldout_loss:.6e},{h0:.4},{h1:.4},{h50:.4},{hits},{below}"
    ))
}
