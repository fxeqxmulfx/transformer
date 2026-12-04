//! First-order growth of a provable error radius along a minibatch AdamW run: the bound of
//! `experiments/capri_nano/src/radius.rs`, ported to the capri-norm block. There is one
//! Euclidean radius for each embedding row and each `Up` and `Down` matrix, for the weights,
//! for `m` and for `√v`.
//!
//! An embedding row's radius `ρ_E` gives its normalized row `r_q` the radius `ρ_E/σ_q`.
//! Through `x ↦ x/σ(x)` a radius is multiplied by `1/σ`, through ReLU by one. The ReLU
//! pattern of the row is held fixed: the growth is first order. The cotangent through a
//! normalization, `v ↦ (v − y⟨y, v⟩/n)/σ`, gains `(r_v + 2 r_y ‖y‖‖v‖/n)/σ` from its inputs
//! and `‖v'‖ r_s/(σ√n)` from `σ`. Each group's AdamW step divides by the least denominator
//! of the group, as `cert::drop` of capri-nano does.

use crate::model::{EPS, SHAPE, VOCAB, rows as normalized};

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn l2(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

fn rms(v: &[f64]) -> f64 {
    (EPS + dot(v, v) / v.len() as f64).sqrt()
}

/// Largest singular value of a row-major `rows × cols` matrix, by power iteration on `AᵀA`.
fn opnorm(a: &[f64], rows: usize, cols: usize) -> f64 {
    let mut x = vec![1.0; cols];
    let mut s = 0.0;
    for _ in 0..80 {
        let y: Vec<f64> = (0..rows).map(|i| dot(&a[i * cols..(i + 1) * cols], &x)).collect();
        let mut z = vec![0.0; cols];
        for i in 0..rows {
            for j in 0..cols {
                z[j] += a[i * cols + j] * y[i];
            }
        }
        s = (l2(&z) / l2(&x)).sqrt();
        let k = 1.0 / l2(&z);
        x = z.iter().map(|v| v * k).collect();
    }
    s
}

/// Moves the cotangent `v` of `y = s/σ(s)`, `inv = 1/σ`, to `s`; returns its radius from the
/// radii `ry` of `y`, `rs` of `s` and `rv` of `v`.
fn back(y: &[f64], v: &mut [f64], inv: f64, ry: f64, rs: f64, rv: f64) -> f64 {
    let n = y.len() as f64;
    let nv = l2(v);
    let m = dot(y, v) / n;
    v.iter_mut().zip(y).for_each(|(v, y)| *v = inv * (*v - y * m));
    (rv + 2.0 * ry * nv * l2(y) / n) * inv + l2(v) * rs * inv / n.sqrt()
}

/// The group of a weight: the embedding row, then `Up` and `Down` of each layer in turn.
pub fn group(i: usize) -> usize {
    let (width, hidden) = (SHAPE.width, SHAPE.hidden);
    if i < VOCAB * width { i / width } else { VOCAB + (i - VOCAB * width) / (width * hidden) }
}

pub fn groups() -> usize {
    VOCAB + 2 * SHAPE.depth
}

/// One row's forward values: the residual stream into each layer, its `Up` product, the
/// normalized activation and its scale, the `Down` product and its scale, and the output.
struct Trace {
    xs: Vec<Vec<f64>>,
    us: Vec<Vec<f64>>,
    ns: Vec<Vec<f64>>,
    ts: Vec<f64>,
    ds: Vec<Vec<f64>>,
    taus: Vec<f64>,
    x: Vec<f64>,
}

fn forward(w: &[f64], r: &[f64], a: usize, b: usize) -> Trace {
    let (width, hidden, g) = (SHAPE.width, SHAPE.hidden, SHAPE.gain());
    let mut x = vec![0.0; width];
    for k in 0..width / 2 {
        x[2 * k] = r[a * width + 2 * k] - r[b * width + 2 * k + 1];
        x[2 * k + 1] = r[a * width + 2 * k + 1] + r[b * width + 2 * k];
    }
    let mut tr = Trace { xs: vec![], us: vec![], ns: vec![], ts: vec![], ds: vec![], taus: vec![], x: vec![] };
    for l in 0..SHAPE.depth {
        let (up, down) = (&w[SHAPE.up(l)..SHAPE.down(l)], &w[SHAPE.down(l)..SHAPE.down(l) + width * hidden]);
        let mut u = vec![0.0; hidden];
        for i in 0..width {
            for j in 0..hidden {
                u[j] += x[i] * up[i * hidden + j];
            }
        }
        let h: Vec<f64> = u.iter().map(|&v| v.max(0.0)).collect();
        let t = rms(&h);
        let n: Vec<f64> = h.iter().map(|v| v / t).collect();
        let mut d = vec![0.0; width];
        for j in 0..hidden {
            for i in 0..width {
                d[i] += n[j] * down[j * width + i];
            }
        }
        let tau = rms(&d);
        tr.xs.push(x.clone());
        for i in 0..width {
            x[i] += g * d[i] / tau;
        }
        tr.us.push(u);
        tr.ns.push(n);
        tr.ts.push(t);
        tr.ds.push(d);
        tr.taus.push(tau);
    }
    tr.x = x;
    tr
}

/// The radii of each group's summed gradient over `batch` when each group of the weights may
/// be off by `radius[group]`, to first order; also the largest forward growth of a row.
pub fn gradient_radii(w: &[f64], radius: &[f64], batch: &[(usize, usize, usize)]) -> (Vec<f64>, f64) {
    let (width, hidden, depth, g) = (SHAPE.width, SHAPE.hidden, SHAPE.depth, SHAPE.gain());
    let r = normalized(SHAPE, w);
    let inv: Vec<f64> = (0..VOCAB).map(|q| 1.0 / rms(&w[q * width..(q + 1) * width])).collect();
    let rho: Vec<f64> = (0..VOCAB).map(|q| radius[q] * inv[q]).collect();
    let rho_max = rho.iter().cloned().fold(0f64, f64::max);
    let row = |q: usize| &r[q * width..(q + 1) * width];
    let mut dmax = 0f64;
    for q in 0..VOCAB {
        for t in 0..q {
            dmax = dmax.max(row(q).iter().zip(row(t)).map(|(a, b)| (a - b) * (a - b)).sum::<f64>().sqrt());
        }
    }
    let up = |l: usize| &w[SHAPE.up(l)..SHAPE.down(l)];
    let down = |l: usize| &w[SHAPE.down(l)..SHAPE.down(l) + width * hidden];
    let (op_up, op_down): (Vec<f64>, Vec<f64>) =
        (0..depth).map(|l| (opnorm(up(l), width, hidden), opnorm(down(l), hidden, width))).unzip();
    let (r_up, r_down) = (|l: usize| radius[VOCAB + 2 * l], |l: usize| radius[VOCAB + 2 * l + 1]);
    let mut out = vec![0.0; groups()];
    // The summed cotangent of each normalized row and its radius.
    let (mut gr, mut rgr) = (vec![0.0; VOCAB * width], vec![0.0; VOCAB]);
    let mut worst = 0f64;
    for &(a, b, y) in batch {
        let tr = forward(w, &r, a, b);
        let mut rx = rho[a] + rho[b];
        let start = rx;
        let (mut rxs, mut rus, mut rns, mut rds, mut rys) = (vec![], vec![], vec![], vec![], vec![]);
        for l in 0..depth {
            let ru = op_up[l] * rx + l2(&tr.xs[l]) * r_up(l);
            let rn = ru / tr.ts[l];
            let rd = op_down[l] * rn + l2(&tr.ns[l]) * r_down(l);
            let ry = rd / tr.taus[l];
            rxs.push(rx);
            rus.push(ru);
            rns.push(rn);
            rds.push(rd);
            rys.push(ry);
            rx += g * ry;
        }
        worst = worst.max(rx / start);
        let x = &tr.x;
        let z: Vec<f64> = (0..VOCAB).map(|q| dot(x, row(q))).collect();
        let peak = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = z.iter().map(|v| (v - peak).exp()).collect();
        let sum: f64 = e.iter().sum();
        let res: Vec<f64> = (0..VOCAB).map(|q| e[q] / sum - if q == y { 1.0 } else { 0.0 }).collect();
        let pi = -res[y];
        // A bound on the error of every logit gap `z_q − z_y`.
        let zeta = rx * dmax + 2.0 * l2(x) * rho_max;
        let mut dx = vec![0.0; width];
        for q in 0..VOCAB {
            let e = res[q].abs();
            rgr[q] += if q == y { pi * zeta * l2(x) + pi * rx } else { 2.0 * e * zeta * l2(x) + e * rx };
            for i in 0..width {
                gr[q * width + i] += res[q] * x[i];
                dx[i] += res[q] * r[q * width + i];
            }
        }
        let mut rdx = 2.0 * pi * zeta * dmax + 2.0 * pi * rho_max;
        for l in (0..depth).rev() {
            let mut dd: Vec<f64> = dx.iter().map(|v| g * v).collect();
            let yl: Vec<f64> = tr.ds[l].iter().map(|v| v / tr.taus[l]).collect();
            let rdd = back(&yl, &mut dd, 1.0 / tr.taus[l], rys[l], rds[l], g * rdx);
            out[VOCAB + 2 * l + 1] += rns[l] * l2(&dd) + l2(&tr.ns[l]) * rdd;
            let dw = down(l);
            let mut dh: Vec<f64> = (0..hidden).map(|j| dot(&dw[j * width..(j + 1) * width], &dd)).collect();
            let rdn = op_down[l] * rdd + r_down(l) * l2(&dd);
            let rdh = back(&tr.ns[l], &mut dh, 1.0 / tr.ts[l], rns[l], rus[l], rdn);
            for j in 0..hidden {
                if tr.us[l][j] <= 0.0 {
                    dh[j] = 0.0;
                }
            }
            out[VOCAB + 2 * l] += rxs[l] * l2(&dh) + l2(&tr.xs[l]) * rdh;
            let uw = up(l);
            for i in 0..width {
                dx[i] += dot(&uw[i * hidden..(i + 1) * hidden], &dh);
            }
            rdx += op_up[l] * rdh + r_up(l) * l2(&dh);
        }
        for k in 0..width / 2 {
            gr[a * width + 2 * k] += dx[2 * k];
            gr[a * width + 2 * k + 1] += dx[2 * k + 1];
            gr[b * width + 2 * k] += dx[2 * k + 1];
            gr[b * width + 2 * k + 1] -= dx[2 * k];
        }
        rgr[a] += rdx;
        rgr[b] += rdx;
    }
    for q in 0..VOCAB {
        let v = &mut gr[q * width..(q + 1) * width];
        out[q] = back(row(q), v, inv[q], rho[q], radius[q], rgr[q]);
    }
    (out, worst)
}

/// For each layer, the largest over the batch of `1/σ` of the activation and of the `Down`
/// product, the operator norms of `Up` and `Down`, and the largest residual stream norm.
pub fn scales(w: &[f64], batch: &[(usize, usize, usize)]) -> Vec<(f64, f64, f64, f64, f64)> {
    let (width, hidden) = (SHAPE.width, SHAPE.hidden);
    let r = normalized(SHAPE, w);
    let traces: Vec<Trace> = batch.iter().map(|&(a, b, _)| forward(w, &r, a, b)).collect();
    (0..SHAPE.depth)
        .map(|l| {
            let t = traces.iter().map(|tr| 1.0 / tr.ts[l]).fold(0f64, f64::max);
            let tau = traces.iter().map(|tr| 1.0 / tr.taus[l]).fold(0f64, f64::max);
            let x = traces.iter().map(|tr| l2(&tr.xs[l])).fold(0f64, f64::max);
            let up = opnorm(&w[SHAPE.up(l)..SHAPE.down(l)], width, hidden);
            let down = opnorm(&w[SHAPE.down(l)..SHAPE.down(l) + width * hidden], hidden, width);
            (t, tau, up, down, x)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{gradient, label};

    /// To first order no perturbation within the radii moves a group's gradient further than
    /// the group's gradient radius.
    #[test]
    fn radii_bound_the_gradient_change() {
        let w = crate::data::initial(11);
        let batch: Vec<_> =
            (0..64).map(|k| (k % VOCAB, 1 + (k * 7) % (VOCAB - 1), 0)).map(|(a, b, _)| (a, b, label(a, b))).collect();
        let radius: Vec<f64> = (0..groups()).map(|b| 1.0 + (b % 5) as f64).collect();
        let (bound, _) = gradient_radii(&w, &radius, &batch);
        let (_, g0) = gradient(&w, &batch, 1, false);
        let eps = 1e-8;
        let mut worst = 0f64;
        for trial in 0..20u64 {
            let mut dir: Vec<f64> =
                (0..w.len()).map(|i| (((i as u64 + 1) * (trial + 7) * 2654435761) % 1000) as f64 - 499.5).collect();
            let mut norms = vec![0.0; groups()];
            dir.iter().enumerate().for_each(|(i, v)| norms[group(i)] += v * v);
            dir.iter_mut().enumerate().for_each(|(i, v)| *v *= eps * radius[group(i)] / norms[group(i)].sqrt());
            let x: Vec<f64> = w.iter().zip(&dir).map(|(a, b)| a + b).collect();
            let (_, g1) = gradient(&x, &batch, 1, false);
            let mut moved = vec![0.0; groups()];
            (0..w.len()).for_each(|i| moved[group(i)] += (g1[i] - g0[i]).powi(2));
            for b in 0..groups() {
                let actual = moved[b].sqrt() * batch.len() as f64;
                worst = worst.max(actual / (eps * bound[b]));
                assert!(actual <= 1.05 * eps * bound[b], "group {b}: {actual} > {}", eps * bound[b]);
            }
        }
        eprintln!("largest share of a bound reached: {worst:.3e}");
    }
}
