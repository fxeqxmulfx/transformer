//! Whether an error bound made update by update can follow AdamW's contraction, in binary64.
//!
//! Linearized around the run, with the update's denominators `D` held fixed and the
//! second moment's response left out, an update moves a weight error `δw` and a momentum
//! error `δm` as follows. Put `z = D^{1/2}δw`, `μ = ηk₁D^{−1/2}δm`, `S = D^{−1/2}GD^{−1/2}`
//! and `c = ηk₁(1 − β₁)`. Then `μ' = β₁μ + cSz` and `z' = z − μ'`: in each eigendirection
//! of `cS`, with eigenvalue `x`, the pair `(z, μ)` is multiplied by `[[1 − x, −β₁], [x, β₁]]`.
//! Its eigenvalues have product `β₁`; they have modulus `√β₁` for `(1 − √β₁)² < x < (1 + √β₁)²`
//! and leave the unit disc only for `x < 0` or `x > 2(1 + β₁)`.
//!
//! A bound that holds for each update separately certifies at least the spectral radius of
//! the worst map its information allows, and at least one, since flat directions keep their
//! errors. `edge` gives that floor for two kinds of information.
//! Hessian-vector products at every update, it is the growth that knowing `cS` exactly would
//! still cost. With the mean over the rows of `‖cS_r‖`, at the updates `rows`, it is the floor
//! of any bound assembled row by row, however tight each row's part.

use crate::data::*;
use crate::model::Scratch;
use crate::train::*;

thread_local! {
    /// The norm of the central differences' perturbation; `EDGE_STEP` overrides it.
    static STEP: f64 = std::env::var("EDGE_STEP").ok().and_then(|v| v.parse().ok()).unwrap_or(1e-7);
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The spectral radius of `[[1 − x, −b], [x, b]]`.
pub fn modulus(x: f64, b: f64) -> f64 {
    let tr = 1.0 + b - x;
    let disc = tr * tr - 4.0 * b;
    if disc < 0.0 { b.sqrt() } else { (tr.abs() + disc.sqrt()) / 2.0 }
}

/// The number of eigenvalues below `x` of the tridiagonal matrix with diagonal `a` and
/// off-diagonal `b`, by Sturm's sequence.
fn below(a: &[f64], b: &[f64], x: f64) -> usize {
    let mut q = a[0] - x;
    let mut count = (q < 0.0) as usize;
    for i in 1..a.len() {
        let p = if q.abs() < 1e-300 { 1e-300 } else { q };
        q = a[i] - x - b[i - 1] * b[i - 1] / p;
        count += (q < 0.0) as usize;
    }
    count
}

/// The least and the largest eigenvalue of a symmetric tridiagonal matrix, by bisection.
fn extremes(a: &[f64], b: &[f64]) -> (f64, f64) {
    let k = a.len();
    let off = |i: usize| if i < b.len() { b[i].abs() } else { 0.0 };
    let r = (0..k).map(|i| a[i].abs() + off(i) + if i > 0 { off(i - 1) } else { 0.0 }).fold(0f64, f64::max) * 1.01;
    let find = |count: usize| {
        let (mut lo, mut hi) = (-r - 1e-300, r + 1e-300);
        for _ in 0..200 {
            let mid = (lo + hi) / 2.0;
            if below(a, b, mid) >= count { hi = mid } else { lo = mid }
        }
        hi
    };
    (find(1), find(k))
}

/// The extreme Ritz values of a symmetric map after `k` Lanczos steps from `start`, with full
/// reorthogonalization; they lie inside the spectrum.
pub(crate) fn lanczos(k: usize, start: &[f64], mut apply: impl FnMut(&[f64]) -> Vec<f64>) -> (f64, f64) {
    let s = dot(start, start).sqrt();
    let mut q: Vec<Vec<f64>> = vec![start.iter().map(|a| a / s).collect()];
    let (mut al, mut be) = (vec![], vec![]);
    for j in 0..k {
        let mut w = apply(&q[j]);
        al.push(dot(&w, &q[j]));
        for _ in 0..2 {
            for qi in &q {
                let p = dot(&w, qi);
                w.iter_mut().zip(qi).for_each(|(a, b)| *a -= p * b);
            }
        }
        let b = dot(&w, &w).sqrt();
        if j + 1 == k || b < 1e-12 * al.iter().fold(0f64, |m, a| m.max(a.abs())) {
            break;
        }
        be.push(b);
        q.push(w.iter().map(|a| a / b).collect());
    }
    extremes(&al, &be)
}

/// The batch's mean gradient at `x`, its rows split over the scratches' threads.
fn gradient(r: &Run, x: &[f64], rows: &[Row], scratch: &mut [Scratch]) -> Vec<f64> {
    let n = x.len();
    let per = (rows.len() / 4).div_ceil(scratch.len()) * 4;
    let sums: Vec<Vec<f64>> = std::thread::scope(|sc| {
        let handles: Vec<_> = rows
            .chunks(per)
            .zip(scratch.iter_mut())
            .map(|(chunk, s)| {
                sc.spawn(move || {
                    let mut g = vec![0.0; n];
                    r.model.gradient(x, chunk, s, &mut g);
                    g
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let k = 1.0 / rows.len() as f64;
    (0..n).map(|i| sums.iter().map(|g| g[i]).sum::<f64>() * k).collect()
}

/// `‖T(x)‖_P` for `T(x) = [[1 − x, −β], [x, β]]` and `P = [[1, ρ√b], [ρ√b, b]]`: the largest
/// singular value of `LTL⁻¹`, where `P = LᵀL`, `L = [[1, ρ√b], [0, √(b(1 − ρ²))]]`.
fn p_norm(x: f64, beta: f64, b: f64, rho: f64) -> f64 {
    let (l12, l22) = (rho * b.sqrt(), (b * (1.0 - rho * rho)).sqrt());
    let lt = [[1.0 - x + l12 * x, -beta + l12 * beta], [l22 * x, l22 * beta]];
    let m = [[lt[0][0], (lt[0][1] - lt[0][0] * l12) / l22], [lt[1][0], (lt[1][1] - lt[1][0] * l12) / l22]];
    let f = m.iter().flatten().map(|a| a * a).sum::<f64>();
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    ((f + (f * f - 4.0 * det * det).max(0.0).sqrt()) / 2.0).sqrt()
}

/// The least over `P` of the largest `‖T(x)‖_P` for `x` in `[lo, hi]`: the growth that a
/// norm `P ⊗ I` on `(z, μ)` certifies for every symmetric `cS` with its spectrum in `[lo, hi]`.
pub fn uniform(lo: f64, hi: f64, beta: f64) -> f64 {
    let xs: Vec<f64> = (0..=400).map(|i| lo + (hi - lo) * i as f64 / 400.0).collect();
    let worst = |lb: f64, rho: f64| xs.iter().map(|&x| p_norm(x, beta, 2f64.powf(lb), rho)).fold(0f64, f64::max);
    let (mut best, mut at) = (f64::MAX, (0.0, 0.0));
    for i in 0..=96 {
        for j in 0..=80 {
            let (lb, rho) = (-12.0 + 0.25 * i as f64, -0.99 + 0.02475 * j as f64);
            let v = worst(lb, rho);
            if v < best {
                (best, at) = (v, (lb, rho));
            }
        }
    }
    let (mut dl, mut dr) = (0.125, 0.0125);
    for _ in 0..60 {
        let mut moved = false;
        for (a, b) in [(dl, 0.0), (-dl, 0.0), (0.0, dr), (0.0, -dr)] {
            let (lb, rho) = (at.0 + a, (at.1 + b).clamp(-0.9999, 0.9999));
            let v = worst(lb, rho);
            if v < best {
                (best, at, moved) = (v, (lb, rho), true);
            }
        }
        if !moved {
            (dl, dr) = (dl / 2.0, dr / 2.0);
        }
    }
    best
}

/// Print, for each update to `until`, the ends of the spectrum of `cS` and three floors of a
/// bound that knows them: the spectral radius, the norm `P ⊗ I`, and that norm with the cost
/// of moving to the next update's `D` and `ηk₁`. At the updates `rows`, also the norm floor
/// when the top end is the mean over the rows of `‖cS_r‖`.
pub fn report(c: &Cfg, until: usize, k: usize, rows_at: &[usize]) {
    let mut r = Run::new(c);
    let threads = std::thread::available_parallelism().map_or(8, |t| t.get()).min(32);
    let mut scratch: Vec<Scratch> = (0..threads).map(|_| r.model.scratch()).collect();
    let (mut radius, mut norm, mut moved, mut lows) = (0.0, 0.0, 0.0, vec![]);
    let mut previous: Option<(Vec<f64>, f64)> = None;
    println!("update,rate,lambda_min,lambda_max,log2_radius,log2_norm,log2_change,rows_bound,log2_rows_norm");
    for t in 1..=until {
        let (w, v) = (r.w.clone(), r.v.clone());
        let rows = r.step_rows();
        let (lr, q1, q2, cfg) = r.last();
        let (b1, b2, eps) = (cfg.b1, cfg.b2, cfg.eps);
        let n = w.len();
        let g = gradient(&r, &w, &rows, &mut scratch);
        let scale: Vec<f64> =
            (0..n).map(|i| 1.0 / ((b2 * v[i] + (1.0 - b2) * g[i] * g[i]).sqrt() / q2.sqrt() + eps).sqrt()).collect();
        let cc = lr / q1 * (1.0 - b1);
        let start: Vec<f64> = (0..n).map(|i| 1.0 + ((i * 7919 + t) % 13) as f64 / 13.0).collect();
        let (lo, hi) = lanczos(k, &start, |z| {
            let p: Vec<f64> = z.iter().zip(&scale).map(|(a, s)| a * s).collect();
            let h = STEP.with(|s| *s) / dot(&p, &p).sqrt();
            let up: Vec<f64> = w.iter().zip(&p).map(|(a, b)| a + h * b).collect();
            let down: Vec<f64> = w.iter().zip(&p).map(|(a, b)| a - h * b).collect();
            let (gu, gd) = (gradient(&r, &up, &rows, &mut scratch), gradient(&r, &down, &rows, &mut scratch));
            (0..n).map(|i| cc * scale[i] * (gu[i] - gd[i]) / (2.0 * h)).collect()
        });
        let spectral = modulus(lo, b1).max(modulus(hi, b1)).max(1.0).log2();
        let held = uniform(lo, hi, b1).max(1.0).log2();
        // From the previous update's coordinates: z by √(d/d_prev), μ by (a/a_prev)√(d_prev/d).
        let a = lr / q1;
        let change = previous.as_ref().map_or(0.0, |(s0, a0)| {
            (0..n).map(|i| (s0[i] / scale[i]).max(a / a0 * scale[i] / s0[i])).fold(0f64, f64::max).log2()
        });
        (radius, norm, moved) = (radius + spectral, norm + held, moved + held + change);
        let mut line = format!("{t},{lr:.4},{lo:.4},{hi:.4},{spectral:.3},{held:.3},{change:.3}");
        if rows_at.contains(&t) {
            let bound = cc * crate::sensitivity::row_mean(&r, &w, &rows, &scale, STEP.with(|s| *s));
            let low = uniform(lo, bound, b1).log2();
            lows.push(low);
            line += &format!(",{bound:.2},{low:.2}");
        } else {
            line += ",,";
        }
        println!("{line}");
        previous = Some((scale, a));
    }
    let mean = lows.iter().sum::<f64>() / lows.len().max(1) as f64;
    println!(
        "totals: radius={radius:.1} norm={norm:.1} norm+change={moved:.1} bits; rows norm mean={mean:.2} bits per update"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_norm_is_the_largest_singular_value() {
        // T(0.5) = [[0.5, -0.9], [0.5, 0.9]] has TᵀT = [[0.5, 0], [0, 1.62]].
        assert!((p_norm(0.5, 0.9, 1.0, 0.0) - 1.62f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn uniform_norm_lies_between_radius_and_identity_norm() {
        for (lo, hi) in [(0.0, 0.0), (0.1, 3.0), (-0.5, 2.0), (-0.2, 10.0)] {
            let u = uniform(lo, hi, 0.9);
            let radius = [lo, hi].iter().map(|&x| modulus(x, 0.9)).fold(0f64, f64::max);
            let identity =
                (0..=100).map(|i| p_norm(lo + (hi - lo) * i as f64 / 100.0, 0.9, 1.0, 0.0)).fold(0f64, f64::max);
            assert!(u >= radius - 1e-9 && u <= identity + 1e-9, "{lo} {hi}: {radius} {u} {identity}");
        }
    }
}
