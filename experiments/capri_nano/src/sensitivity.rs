//! How much one AdamW update can amplify an error in the state, in binary64.
//!
//! At the updates `at`, the batch Hessian `G = ∂g/∂w` of the mean gradient comes from central
//! differences, column by column. The state is `(w, m, u)` with `u = √v`, and the update is
//! `m' = β₁m + (1 − β₁)g(w)`, `u' = √(β₂u² + (1 − β₂)g(w)²)` and
//! `w' = (1 − ηλ)w − ηk₁m' / (√k₂ u' + ε)`. The report compares three amplification factors of
//! a weight error into the step: the grouped bound of `cert::drop`, which divides by the least
//! denominator of a group, the same map with each coordinate's own denominator, and the
//! operator norm of the exact one-step Jacobian of the state, with the `m` and `u` blocks
//! rescaled by the best power of two on a grid.

use crate::data::*;
use crate::train::*;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Largest singular value of a linear map from its products with a vector and with the transpose.
fn top(n: usize, apply: impl Fn(&[f64]) -> Vec<f64>, adjoint: impl Fn(&[f64]) -> Vec<f64>) -> f64 {
    let mut x: Vec<f64> = (0..n).map(|i| 1.0 + ((i * 7919) % 13) as f64 / 13.0).collect();
    let mut sigma = 0.0;
    for _ in 0..200 {
        let y = apply(&x);
        let z = adjoint(&y);
        let nx = x.iter().map(|v| v * v).sum::<f64>().sqrt();
        let nz = z.iter().map(|v| v * v).sum::<f64>().sqrt();
        sigma = (nz / nx).sqrt();
        x = z.iter().map(|v| v / nz).collect();
    }
    sigma
}

/// The mean gradient of the batch at `w`.
fn mean_gradient(r: &Run, w: &[f64], rows: &[Row], scratch: &mut crate::model::Scratch, g: &mut [f64]) {
    g.fill(0.0);
    r.model.gradient(w, rows, scratch, g);
    let k = 1.0 / rows.len() as f64;
    g.iter_mut().for_each(|v| *v *= k);
}

/// `G` by columns: `G[j * n + i] = ∂g_i/∂w_j`.
fn hessian(r: &Run, w: &[f64], rows: &[Row]) -> Vec<f64> {
    let n = w.len();
    let mut out = vec![0.0; n * n];
    let next = AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(8, |t| t.get());
    let parts: Vec<&mut [f64]> = out.chunks_mut(n).collect();
    let parts: Vec<std::sync::Mutex<&mut [f64]>> = parts.into_iter().map(std::sync::Mutex::new).collect();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut scratch = r.model.scratch();
                let (mut up, mut down, mut x) = (vec![0.0; n], vec![0.0; n], w.to_vec());
                loop {
                    let j = next.fetch_add(1, Ordering::Relaxed);
                    if j >= n {
                        break;
                    }
                    let h = 1e-5 * w[j].abs().max(1.0);
                    x[j] = w[j] + h;
                    mean_gradient(r, &x, rows, &mut scratch, &mut up);
                    x[j] = w[j] - h;
                    mean_gradient(r, &x, rows, &mut scratch, &mut down);
                    x[j] = w[j];
                    let mut col = parts[j].lock().unwrap();
                    for i in 0..n {
                        col[i] = (up[i] - down[i]) / (2.0 * h);
                    }
                }
            });
        }
    });
    out
}

/// The mean over the rows of the batch of the spectral norm of `diag(scale) H_r diag(scale)`,
/// `H_r` each row's Hessian, by power iteration on central-difference Hessian-vector products
/// of the row's gradient, each perturbing the weights by a vector of norm `step`.
pub fn row_mean(r: &Run, w: &[f64], rows: &[Row], scale: &[f64], step: f64) -> f64 {
    let n = w.len();
    let next = AtomicUsize::new(0);
    let total = std::sync::Mutex::new(0.0);
    let threads = std::thread::available_parallelism().map_or(8, |t| t.get());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut scratch = r.model.scratch();
                let (mut up, mut down, mut x) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
                let mut mine = 0.0;
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    if k >= rows.len() {
                        break;
                    }
                    // The kernels take rows in fours; four copies have the row's own mean gradient.
                    let four = [rows[k]; 4];
                    let row = &four[..];
                    let mut v: Vec<f64> = (0..n).map(|i| 1.0 + ((i * 7919 + k) % 13) as f64 / 13.0).collect();
                    let mut sigma = 0.0;
                    for _ in 0..30 {
                        let nv = v.iter().map(|a| a * a).sum::<f64>().sqrt();
                        v.iter_mut().for_each(|a| *a /= nv);
                        let h = step / (0..n).map(|i| (scale[i] * v[i]).powi(2)).sum::<f64>().sqrt();
                        (0..n).for_each(|i| x[i] = w[i] + h * scale[i] * v[i]);
                        mean_gradient(r, &x, row, &mut scratch, &mut up);
                        (0..n).for_each(|i| x[i] = w[i] - h * scale[i] * v[i]);
                        mean_gradient(r, &x, row, &mut scratch, &mut down);
                        (0..n).for_each(|i| v[i] = scale[i] * (up[i] - down[i]) / (2.0 * h));
                        sigma = v.iter().map(|a| a * a).sum::<f64>().sqrt();
                    }
                    mine += sigma;
                }
                *total.lock().unwrap() += mine;
            });
        }
    });
    total.into_inner().unwrap() / rows.len() as f64
}

fn times(g: &[f64], n: usize, x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; n];
    for (j, &xj) in x.iter().enumerate() {
        if xj != 0.0 {
            let col = &g[j * n..(j + 1) * n];
            y.iter_mut().zip(col).for_each(|(a, b)| *a += b * xj);
        }
    }
    y
}

fn times_transpose(g: &[f64], n: usize, y: &[f64]) -> Vec<f64> {
    (0..n).map(|j| g[j * n..(j + 1) * n].iter().zip(y).map(|(a, b)| a * b).sum()).collect()
}

/// Print the factors at each update of `at`, as base-2 logarithms.
pub fn report(c: &Cfg, at: &[usize]) {
    let mut r = Run::new(c);
    let groups = |i: usize| if i < P * c.d { i / c.d } else { P + (i - P * c.d) / (c.d * c.d) };
    println!("update,rate,sigma_G,row_mean,symmetry,dmin,grouped,paired,exact_w,exact_state,scale_m,scale_u");
    for &t in at {
        while r.t + 1 < t {
            r.step();
        }
        let (w, m, u): (Vec<f64>, Vec<f64>, Vec<f64>) =
            (r.w.clone(), r.m.clone(), r.v.iter().map(|v| v.sqrt()).collect());
        let rows = r.step_rows();
        let (lr, q1, q2, cfg) = r.last();
        let (k1, k2) = (1.0 / q1, 1.0 / q2);
        let (b1, b2, eps) = (cfg.b1, cfg.b2, cfg.eps);
        let n = w.len();
        let mut scratch = r.model.scratch();
        let mut g = vec![0.0; n];
        mean_gradient(&r, &w, &rows, &mut scratch, &mut g);
        let hess = hessian(&r, &w, &rows);
        let sym = {
            let (mut num, mut den) = (0.0, 0.0);
            for i in 0..n {
                for j in 0..i {
                    num += (hess[j * n + i] - hess[i * n + j]).powi(2);
                    den += hess[j * n + i].powi(2);
                }
            }
            (num / den).sqrt()
        };
        let m1: Vec<f64> = (0..n).map(|i| b1 * m[i] + (1.0 - b1) * g[i]).collect();
        let u1: Vec<f64> = (0..n).map(|i| (b2 * u[i] * u[i] + (1.0 - b2) * g[i] * g[i]).sqrt()).collect();
        let den: Vec<f64> = u1.iter().map(|x| k2.sqrt() * x + eps).collect();
        let wd = |i: usize| if i < P * c.d { cfg.wde } else { cfg.wdf };
        let sigma = top(n, |x| times(&hess, n, x), |y| times_transpose(&hess, n, y));
        let rows_sigma = row_mean(&r, &w, &rows, &vec![1.0; n], 1e-5);
        // The grouped factor: the error of a group's gradient over the group's least denominator.
        let mut least = vec![f64::MAX; P + c.depth];
        (0..n).for_each(|i| least[groups(i)] = least[groups(i)].min(den[i]));
        let dmin = least.iter().cloned().fold(f64::MAX, f64::min);
        let grouped = lr * k1 * (1.0 - b1) * sigma / dmin;
        let a = lr * k1 * (1.0 - b1);
        let paired = top(
            n,
            |x| times(&hess, n, x).iter().zip(&den).map(|(v, d)| a * v / d).collect(),
            |y| times_transpose(&hess, n, &y.iter().zip(&den).map(|(v, d)| a * v / d).collect::<Vec<_>>()),
        );
        // ∂u'/∂w = diag(cu) G and ∂u'/∂u = diag(du); ∂w'/∂m' = −ηk₁/den, ∂w'/∂u' = ηk₁m'√k₂/den².
        let cu: Vec<f64> = (0..n).map(|i| if u1[i] > 0.0 { (1.0 - b2) * g[i] / u1[i] } else { 0.0 }).collect();
        let du: Vec<f64> = (0..n).map(|i| if u1[i] > 0.0 { b2 * u[i] / u1[i] } else { 0.0 }).collect();
        let pm: Vec<f64> = (0..n).map(|i| -lr * k1 / den[i]).collect();
        let pu: Vec<f64> = (0..n).map(|i| lr * k1 * m1[i] * k2.sqrt() / (den[i] * den[i])).collect();
        // Row weights of G in ∂w'/∂w: (1 − β₁)pm + pu·cu.
        let rw: Vec<f64> = (0..n).map(|i| (1.0 - b1) * pm[i] + pu[i] * cu[i]).collect();
        let exact_w = top(
            n,
            |x| times(&hess, n, x).iter().enumerate().map(|(i, v)| (1.0 - lr * wd(i)) * x[i] + rw[i] * v).collect(),
            |y| {
                let z: Vec<f64> = y.iter().zip(&rw).map(|(a, b)| a * b).collect();
                times_transpose(&hess, n, &z).iter().enumerate().map(|(i, v)| (1.0 - lr * wd(i)) * y[i] + v).collect()
            },
        );
        // The state map with m scaled by α and u by β: x = (w, αm, βu).
        let state = |al: f64, be: f64| {
            let apply = |x: &[f64]| -> Vec<f64> {
                let (xw, xm, xu) = (&x[..n], &x[n..2 * n], &x[2 * n..]);
                let gx = times(&hess, n, xw);
                let mut y = vec![0.0; 3 * n];
                for i in 0..n {
                    let (mm, uu) = (xm[i] / al, xu[i] / be);
                    let dm = b1 * mm + (1.0 - b1) * gx[i];
                    let du1 = du[i] * uu + cu[i] * gx[i];
                    y[i] = (1.0 - lr * wd(i)) * xw[i] + pm[i] * dm + pu[i] * du1;
                    y[n + i] = al * dm;
                    y[2 * n + i] = be * du1;
                }
                y
            };
            let adjoint = |y: &[f64]| -> Vec<f64> {
                let (yw, ym, yu) = (&y[..n], &y[n..2 * n], &y[2 * n..]);
                let mut x = vec![0.0; 3 * n];
                // Cotangents of dm and du1.
                let cm: Vec<f64> = (0..n).map(|i| pm[i] * yw[i] + al * ym[i]).collect();
                let cuu: Vec<f64> = (0..n).map(|i| pu[i] * yw[i] + be * yu[i]).collect();
                let z: Vec<f64> = (0..n).map(|i| (1.0 - b1) * cm[i] + cu[i] * cuu[i]).collect();
                let gz = times_transpose(&hess, n, &z);
                for i in 0..n {
                    x[i] = (1.0 - lr * wd(i)) * yw[i] + gz[i];
                    x[n + i] = b1 * cm[i] / al;
                    x[2 * n + i] = du[i] * cuu[i] / be;
                }
                x
            };
            top(3 * n, apply, adjoint)
        };
        let grid: Vec<(i32, i32)> =
            [-8, -4, 0, 4, 8, 12].iter().flat_map(|&a| [-8, -4, 0, 4, 8, 12].map(|b| (a, b))).collect();
        let found: Vec<(f64, i32, i32)> = std::thread::scope(|s| {
            let handles: Vec<_> = grid
                .iter()
                .map(|&(ea, eb)| {
                    let state = &state;
                    s.spawn(move || (state(2f64.powi(ea), 2f64.powi(eb)), ea, eb))
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let best = found.into_iter().fold((f64::MAX, 0, 0), |b, x| if x.0 < b.0 { x } else { b });
        println!(
            "{t},{lr:.4},{:.2},{:.2},{sym:.1e},{:.2},{:.2},{:.2},{:.2},{:.2},{},{}",
            sigma.log2(),
            rows_sigma.log2(),
            dmin.log2(),
            grouped.log2(),
            paired.log2(),
            exact_w.log2(),
            best.0.log2(),
            best.1,
            best.2
        );
    }
}
