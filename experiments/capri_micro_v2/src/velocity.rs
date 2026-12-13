//! S7k of `task.md`: the margins' velocity in loss time. Under the flow `dθ/dτ = −∇L/ε` of the
//! train loss `L`, the loss time `s = −log L` advances by `ds/dτ = ‖∇L‖²/(εL)`, so each cell's
//! margin `m_c = z_label − z_rival` moves by `dm_c/ds = v_c = ⟨∇m_c, G⟩/‖G‖²`, `G = −∇L/L`, for
//! any constant preconditioner. `J·G` comes from `lazy::jvp`; the rival is the one at the
//! checkpoint. Weighted by their shares of `L`, the training cells' velocities average to about 1
//! when every cell's loss is near `Σ_q e^{−(z_label − z_q)}`.

use crate::Result;
use crate::data::{P, Row, Split};
use crate::engine::Engine;
use crate::lazy::jvp;

pub const HEADER: &str = "epoch,s,g_norm,train_v_min,train_v_median,train_v_weighted,heldout_v_min,\
heldout_v_min_cell,heldout_v_median,heldout_negative,weakest_cell,weakest_margin,weakest_v";

/// The logits of `rows` at the engine's weights.
fn logits(engine: &mut Engine, rows: &[Row]) -> Result<Vec<f64>> {
    engine.forward(rows)?;
    Ok(engine.read_logits(rows.len())?.into_iter().map(f64::from).collect())
}

/// For each of `rows`: its loss, its margin against its rival, and `dz_label − dz_rival` of `dz`.
fn cells(rows: &[Row], z: &[f64], dz: &[f64]) -> Vec<(f64, f64, f64)> {
    rows.iter()
        .zip(z.chunks(P).zip(dz.chunks(P)))
        .map(|(row, (z, dz))| {
            let label = row[2] as usize;
            let rival = (0..P).filter(|&q| q != label).max_by(|&p, &q| z[p].total_cmp(&z[q])).unwrap_or(0);
            let top = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let lse = top + z.iter().map(|x| (x - top).exp()).sum::<f64>().ln();
            (lse - z[label], z[label] - z[rival], dz[label] - dz[rival])
        })
        .collect()
}

fn median(mut x: Vec<f64>) -> f64 {
    x.sort_by(f64::total_cmp);
    x[x.len() / 2]
}

/// One CSV row of velocities at the checkpoint `weights` of `epoch`. The central difference has
/// step `10⁻³ ‖θ‖`, as in S7i.
pub fn row(engine: &mut Engine, split: &Split, epoch: usize, weights: &[f32]) -> Result<String> {
    engine.set_weights(weights)?;
    let z_train = logits(engine, &split.train)?;
    engine.backward(split.train.len())?;
    let gradient = engine.gradient()?;
    let z_heldout = logits(engine, &split.heldout)?;
    let loss = cells(&split.train, &z_train, &z_train).iter().map(|c| c.0).sum::<f64>() / split.train.len() as f64;
    let g: Vec<f64> = gradient.iter().map(|&x| -f64::from(x) / loss).collect();
    let g2 = g.iter().map(|x| x * x).sum::<f64>();
    let theta: Vec<f64> = weights.iter().map(|&x| f64::from(x)).collect();
    let h = 1e-3 * theta.iter().map(|x| x * x).sum::<f64>().sqrt();
    let train = cells(&split.train, &z_train, &jvp(engine, &theta, &g, &split.train, h)?);
    let heldout = cells(&split.heldout, &z_heldout, &jvp(engine, &theta, &g, &split.heldout, h)?);
    engine.set_weights(weights)?;
    let v = |c: &(f64, f64, f64)| c.2 / g2;
    let total = train.iter().map(|c| c.0).sum::<f64>();
    let weighted = train.iter().map(|c| c.0 / total * v(c)).sum::<f64>();
    let train_v: Vec<f64> = train.iter().map(v).collect();
    let heldout_v: Vec<f64> = heldout.iter().map(v).collect();
    let argmin = |x: &[f64]| (0..x.len()).min_by(|&p, &q| x[p].total_cmp(&x[q])).unwrap_or(0);
    let (slow, weak) = (argmin(&heldout_v), argmin(&heldout.iter().map(|c| c.1).collect::<Vec<_>>()));
    let name = |i: usize| format!("{}:{}", split.heldout[i][0], split.heldout[i][1]);
    Ok(format!(
        "{epoch},{:.6},{:.4e},{:.4},{:.4},{weighted:.4},{:.4},{},{:.4},{},{},{:.4},{:.4}",
        -loss.ln(),
        g2.sqrt(),
        train_v.iter().cloned().fold(f64::INFINITY, f64::min),
        median(train_v.clone()),
        heldout_v[slow],
        name(slow),
        median(heldout_v.clone()),
        heldout_v.iter().filter(|&&x| x < 0.0).count(),
        name(weak),
        heldout[weak].1,
        heldout_v[weak],
    ))
}
