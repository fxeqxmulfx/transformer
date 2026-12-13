//! S7d of `task.md`: why the table through `χ_1` goes to rank one. With `σ_i` the singular values of
//! `K̂`, `S₁ = Σ σ_i`, `S₂² = Σ σ_i² = ‖K̂‖²` and the polar factor `Q = U V*`, the effective rank
//! `r = S₁²/S₂²` changes as `dr = Re Σ_c conj(W_c) dK̂_c` with `W = (2S₁/S₂²)(Q − (S₁/S₂²) K̂)`,
//! since `dσ_i = Re ⟨u_i v_i*, dK̂⟩`. So `r` grows along `Q`, which lifts every singular value
//! alike, and falls along `K̂`, which lifts each by its size. Between consecutive checkpoints the
//! actual change of `r` is set against two first-order ones:
//! - along the actual change of `K̂`, split into training and held-out cells;
//! - along the step `−S·lr·g/(√v̂ + ε)` of the full-batch training gradient `g` under Adam's
//!   preconditioner, as in S7c, split by the cells where `K̂` changes.
//!
//! `V = 1 − σ₁²/S₂²`, the share of power outside the best rank-one fit, is given beside `r` for
//! comparison: S3's defects measure it cell by cell.

use crate::Result;
use crate::data::{P, Row, Split};
use crate::engine::{AdamW, Engine, State};
use crate::probe::probabilities;
use crate::spectrum::{C, Readout, discrete_log, polar};

pub const HEADER: &str = "epoch,next,reff,v,actual,first_order_train,first_order_heldout,predicted,\
predicted_train,predicted_heldout,decay,cos_p,dk_ratio,dk_cos,predicted_nonlinear";

/// The table through `χ_1` at one checkpoint: `K̂` on the `97 × 96` cells, `r`, `V`, and the
/// weights `W`.
pub(crate) struct Table {
    pub(crate) k: Vec<C>,
    pub(crate) reff: f64,
    v: f64,
    pub(crate) w: Vec<C>,
}

/// `r`, `V` and `W` of a complex `97 × 96` matrix.
fn effective_rank_and_weights(k: &[C]) -> (f64, f64, Vec<C>) {
    let (sigma, q) = polar(k, P, P - 1);
    let s1: f64 = sigma.iter().sum();
    let s2: f64 = sigma.iter().map(|x| x * x).sum();
    let (scale, shrink) = (2.0 * s1 / s2, s1 / s2);
    let w = q.iter().zip(k).map(|(q, x)| (scale * (q.0 - shrink * x.0), scale * (q.1 - shrink * x.1))).collect();
    (s1 * s1 / s2, 1.0 - sigma[0] * sigma[0] / s2, w)
}

fn table(probabilities: &[Vec<f64>], chi: &[C]) -> Table {
    let k: Vec<C> = probabilities
        .iter()
        .map(|p| p.iter().zip(chi).fold((0.0, 0.0), |s, (x, f)| (s.0 + x * f.0, s.1 + x * f.1)))
        .collect();
    let (reff, v, w) = effective_rank_and_weights(&k);
    Table { k, reff, v, w }
}

/// The cell of `row` in the `97 × 96` table.
pub(crate) fn index(row: &Row) -> usize {
    row[0] as usize * (P - 1) + row[1] as usize - 1
}

/// The probabilities of each half and the table over both, at `state`.
fn look(engine: &mut Engine, split: &Split, state: &State, chi: &[C]) -> Result<(Table, [Vec<Vec<f64>>; 2])> {
    engine.restore(state)?;
    read(engine, split, chi)
}

/// The probabilities of each half and the table over both, at the engine's weights.
pub(crate) fn read(engine: &mut Engine, split: &Split, chi: &[C]) -> Result<(Table, [Vec<Vec<f64>>; 2])> {
    let halves = [probabilities(engine, &split.train)?, probabilities(engine, &split.heldout)?];
    let mut all = vec![Vec::new(); P * (P - 1)];
    for (rows, p) in [&split.train, &split.heldout].into_iter().zip(&halves) {
        for (row, q) in rows.iter().zip(p) {
            all[index(row)].clone_from(q);
        }
    }
    Ok((table(&all, chi), halves))
}

/// `K̂` alone, at the engine's weights.
pub(crate) fn kernel(engine: &mut Engine, split: &Split, chi: &[C]) -> Result<Vec<C>> {
    let mut k = vec![(0.0, 0.0); P * (P - 1)];
    for rows in [&split.train, &split.heldout] {
        for (row, p) in rows.iter().zip(probabilities(engine, rows)?) {
            k[index(row)] = p.iter().zip(chi).fold((0.0, 0.0), |s, (x, f)| (s.0 + x * f.0, s.1 + x * f.1));
        }
    }
    Ok(k)
}

/// The gradient of `Re Σ_c conj(W_c) K̂_c` over `rows`, at the weights of the last `look`:
/// `∂K̂_c/∂z_q = p_q (χ(q) − K̂_c)`.
pub(crate) fn gradient_of(engine: &mut Engine, rows: &[Row], p: &[Vec<f64>], w: &[C], chi: &[C]) -> Result<Vec<f32>> {
    let mut d = Vec::with_capacity(rows.len() * P);
    for (row, p) in rows.iter().zip(p) {
        let wc = w[index(row)];
        let wq: Vec<f64> = chi.iter().map(|f| wc.0 * f.0 + wc.1 * f.1).collect();
        let mean: f64 = p.iter().zip(&wq).map(|(a, b)| a * b).sum();
        d.extend(p.iter().zip(&wq).map(|(a, b)| (a * (b - mean)) as f32));
    }
    engine.forward(rows)?;
    engine.backward_logits(&d)?;
    engine.gradient()
}

/// One line of `HEADER` per pair of consecutive checkpoints in `checkpoints`.
pub fn rows(
    engine: &mut Engine,
    split: &Split,
    adamw: AdamW,
    checkpoints: &[(usize, std::path::PathBuf)],
) -> Result<Vec<String>> {
    let (_, log) = discrete_log();
    let chi = Readout::Mul(1).values(&log);
    let (mut state, mut lines) = (State::load(&checkpoints[0].1)?, Vec::new());
    let (mut this, mut probs) = look(engine, split, &state, &chi)?;
    for window in checkpoints.windows(2) {
        let [(epoch, _), (next_epoch, next_path)] = window else { unreachable!() };
        engine.restore(&state)?;
        let train = gradient_of(engine, &split.train, &probs[0], &this.w, &chi)?;
        let heldout = gradient_of(engine, &split.heldout, &probs[1], &this.w, &chi)?;
        engine.forward(&split.train)?;
        engine.backward(split.train.len())?;
        let g = engine.gradient()?;
        let next = State::load(next_path)?;
        let (steps, bc2) = (f64::from(next.step - state.step), 1.0 - adamw.beta2.powi(state.step as i32));
        let precondition: Vec<f64> =
            state.variances.iter().map(|&v| 1.0 / ((f64::from(v) / bc2).sqrt() + adamw.epsilon)).collect();
        let dot = |x: &[f32], y: &[f32], scale: &dyn Fn(usize) -> f64| -> f64 {
            x.iter().zip(y).enumerate().map(|(j, (a, b))| f64::from(*a) * f64::from(*b) * scale(j)).sum()
        };
        let p = |j: usize| precondition[j];
        let rate = -steps * adamw.rate;
        let (predicted_train, predicted_heldout) = (rate * dot(&train, &g, &p), rate * dot(&heldout, &g, &p));
        let both: Vec<f32> = train.iter().zip(&heldout).map(|(a, b)| a + b).collect();
        let decay = rate * adamw.decay * dot(&both, &state.params, &|_| 1.0);
        let cos_p = dot(&both, &g, &p) / (dot(&both, &both, &p) * dot(&g, &g, &p)).sqrt();
        // The table after the predicted step itself, not its first order.
        let stepped: Vec<f32> = state
            .params
            .iter()
            .zip(&g)
            .zip(&precondition)
            .map(|((&x, &g), &pc)| {
                let x = f64::from(x);
                (x + rate * (pc * f64::from(g) + adamw.decay * x)) as f32
            })
            .collect();
        engine.set_weights(&stepped)?;
        let (moved, _) = read(engine, split, &chi)?;
        let (after, after_probs) = look(engine, split, &next, &chi)?;
        let change = |t: &Table| -> Vec<C> { t.k.iter().zip(&this.k).map(|(a, b)| (a.0 - b.0, a.1 - b.1)).collect() };
        let (dk_moved, dk_after) = (change(&moved), change(&after));
        let norm = |m: &[C]| m.iter().map(|x| x.0 * x.0 + x.1 * x.1).sum::<f64>().sqrt();
        let inner: f64 = dk_moved.iter().zip(&dk_after).map(|(a, b)| a.0 * b.0 + a.1 * b.1).sum();
        let (dk_ratio, dk_cos) = (norm(&dk_moved) / norm(&dk_after), inner / (norm(&dk_moved) * norm(&dk_after)));
        let first_order = |rows: &[Row]| -> f64 {
            rows.iter()
                .map(|row| {
                    let c = index(row);
                    this.w[c].0 * (after.k[c].0 - this.k[c].0) + this.w[c].1 * (after.k[c].1 - this.k[c].1)
                })
                .sum()
        };
        lines.push(format!(
            "{epoch},{next_epoch},{:.6},{:.6e},{:.4e},{:.4e},{:.4e},{:.4e},{:.4e},{:.4e},{decay:.4e},{cos_p:.4},\
{dk_ratio:.4},{dk_cos:.4},{:.4e}",
            this.reff,
            this.v,
            after.reff - this.reff,
            first_order(&split.train),
            first_order(&split.heldout),
            predicted_train + predicted_heldout,
            predicted_train,
            predicted_heldout,
            moved.reff - this.reff,
        ));
        (state, this, probs) = (next, after, after_probs);
    }
    Ok(lines)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::Random;

    /// On a matrix near rank one: `polar` gives the singular values of `singular_values`, and
    /// `dr = Re Σ conj(W) dK` matches central differences of `r = S₁²/S₂²`.
    #[test]
    fn effective_rank_has_the_stated_gradient() {
        let mut random = Random(5);
        let cols = P - 1;
        let mut unit = || (random.unit() - 0.5, random.unit() - 0.5);
        let (u, v): (Vec<C>, Vec<C>) = ((0..P).map(|_| unit()).collect(), (0..cols).map(|_| unit()).collect());
        let k: Vec<C> = (0..P * cols)
            .map(|c| {
                let (x, y, e) = (u[c / cols], v[c % cols], unit());
                (x.0 * y.0 + x.1 * y.1 + 0.05 * e.0, x.1 * y.0 - x.0 * y.1 + 0.05 * e.1)
            })
            .collect();
        let dk: Vec<C> = (0..P * cols).map(|_| unit()).collect();
        let (sigma, _) = polar(&k, P, cols);
        for (a, b) in sigma.iter().zip(crate::spectrum::singular_values(&k, P, cols)) {
            assert!((a - b).abs() < 1e-9 * sigma[0], "{a} versus {b}");
        }
        let (r, v0, w) = effective_rank_and_weights(&k);
        assert!((r - crate::spectrum::effective_rank(&k, P, cols)).abs() < 1e-9);
        let h = 1e-5;
        let moved = |s: f64| -> Vec<C> { k.iter().zip(&dk).map(|(x, d)| (x.0 + s * d.0, x.1 + s * d.1)).collect() };
        let numerical =
            (effective_rank_and_weights(&moved(h)).0 - effective_rank_and_weights(&moved(-h)).0) / (2.0 * h);
        let analytic: f64 = w.iter().zip(&dk).map(|(w, d)| w.0 * d.0 + w.1 * d.1).sum();
        assert!(1.0 < r && r < 30.0 && 0.0 < v0 && v0 < 0.1, "r = {r}, V = {v0}");
        assert!((analytic - numerical).abs() < 1e-6 * numerical.abs().max(1e-3), "{analytic} versus {numerical}");
    }

    /// The GPU gradient of `Re Σ_c conj(W_c) K̂_c` over a few cells matches central differences of
    /// the binary64 model along a fixed direction of all weights.
    #[test]
    #[ignore = "requires NVIDIA CUDA"]
    fn table_gradient_matches_the_binary64_reference() -> Result<()> {
        use crate::model::{Shape, logits};
        let shape = Shape { width: 16, depth: 4, hidden: 16 };
        let weights = crate::data::initial(11, shape.width, shape.depth, shape.hidden);
        let mut engine = Engine::new(&kernite_cuda::Cuda::new()?, shape, &weights)?;
        let rows: Vec<Row> = vec![[7, 7, 1], [0, 9, 0], [6, 3, 2], [96, 95, 50], [5, 1, 5]];
        let (_, log) = discrete_log();
        let chi = Readout::Mul(1).values(&log);
        let mut random = Random(3);
        let w: Vec<C> = (0..P * (P - 1)).map(|_| (random.unit() - 0.5, random.unit() - 0.5)).collect();
        let p = probabilities(&mut engine, &rows)?;
        let grad = gradient_of(&mut engine, &rows, &p, &w, &chi)?;
        let objective = |theta: &[f64]| -> f64 {
            rows.iter()
                .map(|row| {
                    let z = logits(theta, shape, row[0], row[1]);
                    let top = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let e: Vec<f64> = z.iter().map(|x| (x - top).exp()).collect();
                    let sum: f64 = e.iter().sum();
                    let k = e.iter().zip(&chi).fold((0.0, 0.0), |s, (x, f)| (s.0 + x / sum * f.0, s.1 + x / sum * f.1));
                    let wc = w[index(row)];
                    wc.0 * k.0 + wc.1 * k.1
                })
                .sum()
        };
        let theta: Vec<f64> = weights.iter().map(|&x| f64::from(x)).collect();
        let direction: Vec<f64> = (0..theta.len()).map(|i| (((i * 17 + 5) % 23) as f64 - 11.0) / 11.0).collect();
        let h = 1e-6;
        let moved = |s: f64| -> Vec<f64> { theta.iter().zip(&direction).map(|(x, d)| x + s * d).collect() };
        let numerical = (objective(&moved(h)) - objective(&moved(-h))) / (2.0 * h);
        let analytic: f64 = grad.iter().zip(&direction).map(|(g, d)| f64::from(*g) * d).sum();
        assert!(
            (analytic - numerical).abs() < 1e-3 * numerical.abs().max(1e-3),
            "GPU {analytic}, binary64 {numerical}"
        );
        Ok(())
    }
}
