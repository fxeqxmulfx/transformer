//! S7i of `task.md`: is the late phase lazy? The logits move from `θ₀` to `θ₁` by `Δz`; the
//! model linearized at `θ₀` moves them by `J(θ₀)·δ`, `δ = θ₁ − θ₀`, and at the midpoint by
//! `J((θ₀ + θ₁)/2)·δ`, which is exact to third order. `J·δ` is a central difference along
//! `δ/‖δ‖`. Logits are compared after subtracting each cell's mean over the classes, which the
//! softmax ignores.

use crate::Result;
use crate::data::{P, Row, Split};
use crate::drift::correlation;
use crate::engine::Engine;

pub const HEADER: &str = "from,to,step,delta_over_theta,train_rel_start,train_rel_mid,heldout_rel_start,\
heldout_rel_mid,margin_corr_start,margin_corr_mid,worst_cell,worst_actual,worst_start,worst_mid";

/// The logits of `rows` at `weights`, each cell's mean over the classes subtracted.
fn logits(engine: &mut Engine, weights: &[f32], rows: &[Row]) -> Result<Vec<f64>> {
    engine.set_weights(weights)?;
    engine.forward(rows)?;
    let mut z: Vec<f64> = engine.read_logits(rows.len())?.into_iter().map(f64::from).collect();
    for cell in z.chunks_mut(P) {
        let mean = cell.iter().sum::<f64>() / P as f64;
        cell.iter_mut().for_each(|x| *x -= mean);
    }
    Ok(z)
}

/// `J(θ)·δ` on `rows`, by a central difference of step `h` along `δ/‖δ‖`.
pub(crate) fn jvp(engine: &mut Engine, theta: &[f64], delta: &[f64], rows: &[Row], h: f64) -> Result<Vec<f64>> {
    let norm = delta.iter().map(|d| d * d).sum::<f64>().sqrt();
    let at = |s: f64| theta.iter().zip(delta).map(|(t, d)| (t + s * d / norm) as f32).collect::<Vec<_>>();
    let (plus, minus) = (logits(engine, &at(h), rows)?, logits(engine, &at(-h), rows)?);
    Ok(plus.iter().zip(&minus).map(|(p, m)| (p - m) / (2.0 * h) * norm).collect())
}

fn norm(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// `‖a − b‖ / ‖b‖`.
fn relative(a: &[f64], b: &[f64]) -> f64 {
    let d: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    norm(&d) / norm(b)
}

/// The margin `z_label − z_rival` of each cell against the rival it has at `end`.
fn fixed_margins(rows: &[Row], end: &[f64], z: &[f64]) -> Vec<f64> {
    rows.iter()
        .zip(end.chunks(P).zip(z.chunks(P)))
        .map(|(row, (e, z))| {
            let label = row[2] as usize;
            let rival = (0..P).filter(|&q| q != label).max_by(|&p, &q| e[p].total_cmp(&e[q])).unwrap_or(0);
            z[label] - z[rival]
        })
        .collect()
}

/// One CSV row comparing `Δz` from `start` to `end` with the two linearizations, the step of the
/// central difference being `step·‖θ₀‖`.
pub fn row(
    engine: &mut Engine,
    split: &Split,
    (from, to): (usize, usize),
    (start, end): (&[f32], &[f32]),
    step: f64,
) -> Result<String> {
    let theta: Vec<f64> = start.iter().map(|&x| f64::from(x)).collect();
    let delta: Vec<f64> = end.iter().zip(start).map(|(&b, &a)| f64::from(b) - f64::from(a)).collect();
    let mid: Vec<f64> = theta.iter().zip(&delta).map(|(t, d)| t + d / 2.0).collect();
    let h = step * norm(&theta);
    let mut fields = vec![format!("{from},{to},{step:e},{:.4e}", norm(&delta) / norm(&theta))];
    let mut margins = Vec::new();
    for rows in [&split.train, &split.heldout] {
        let (z0, z1) = (logits(engine, start, rows)?, logits(engine, end, rows)?);
        let actual: Vec<f64> = z1.iter().zip(&z0).map(|(b, a)| b - a).collect();
        let (j0, jm) = (jvp(engine, &theta, &delta, rows, h)?, jvp(engine, &mid, &delta, rows, h)?);
        fields.push(format!("{:.4e},{:.4e}", relative(&j0, &actual), relative(&jm, &actual)));
        let delta_m = |dz: &[f64]| fixed_margins(rows, &z1, dz);
        margins = vec![delta_m(&actual), delta_m(&j0), delta_m(&jm), fixed_margins(rows, &z1, &z1)];
    }
    let [actual, start_m, mid_m, end_m] = &margins[..] else { unreachable!() };
    let cells: Vec<usize> = (0..split.heldout.len()).collect();
    fields.push(format!("{:.4},{:.4}", correlation(start_m, actual, &cells), correlation(mid_m, actual, &cells)));
    let worst = (0..end_m.len()).min_by(|&p, &q| end_m[p].total_cmp(&end_m[q])).unwrap_or(0);
    let [a, b, _] = split.heldout[worst];
    fields.push(format!("{a}:{b},{:.4},{:.4},{:.4}", actual[worst], start_m[worst], mid_m[worst]));
    Ok(fields.join(","))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data;
    use crate::model::{self, Shape};
    use kernite_cuda::Cuda;

    /// The GPU's central difference `J(θ)·δ` matches the binary64 directional derivative of the
    /// centered logits to 1% of their scale.
    #[test]
    #[ignore = "requires NVIDIA CUDA"]
    fn jvp_matches_the_binary64_reference() -> Result<()> {
        let shape = Shape { width: 16, depth: 4, hidden: 16 };
        let weights = data::initial(11, shape.width, shape.depth, shape.hidden);
        let mut engine = Engine::new(&Cuda::new()?, shape, &weights)?;
        let theta: Vec<f64> = weights.iter().map(|&x| f64::from(x)).collect();
        let delta: Vec<f64> = (0..theta.len()).map(|i| (((i * 17 + 5) % 23) as f64 - 11.0) / 110.0).collect();
        let rows = [[92, 1, 92], [7, 7, 1], [0, 9, 0], [96, 95, 50]];
        let gpu = jvp(&mut engine, &theta, &delta, &rows, 1e-3 * norm(&theta))?;
        let centered = |w: &[f64], a: u32, b: u32| {
            let z = model::logits(w, shape, a, b);
            let mean = z.iter().sum::<f64>() / P as f64;
            z.into_iter().map(move |x| x - mean)
        };
        let t = 1e-6;
        let at = |s: f64| theta.iter().zip(&delta).map(|(x, d)| x + s * d).collect::<Vec<_>>();
        let (plus, minus) = (at(t), at(-t));
        let exact: Vec<f64> = rows
            .iter()
            .flat_map(|&[a, b, _]| centered(&plus, a, b).zip(centered(&minus, a, b)).map(|(p, m)| (p - m) / (2.0 * t)))
            .collect();
        let scale = norm(&exact) / (exact.len() as f64).sqrt();
        for (g, e) in gpu.iter().zip(&exact) {
            assert!((g - e).abs() < 1e-2 * scale, "GPU {g}, binary64 {e}, scale {scale}");
        }
        Ok(())
    }
}
