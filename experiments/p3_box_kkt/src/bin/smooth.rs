//! AdamW with ε > 0: columns at X = c K and the distance of K from the cone of their products.
//!
//! Usage: smooth [a,b ...] [--fill] [--from μ0] [--to μ1] [--points N] [--starts S]
//!
//! WD13: a limit of AdamW with weight decay λ and ε > 0 has λθ = −g/(|g| + ε) in every
//! coordinate. At X = c K the gradient is g = −κ(c) (K_Ω V, K_Ωᴴ U) with
//! κ(c) = 3e^{−3c/2}/(1 + 2e^{−3c/2}) (`ceLoss` sums over the seen cells). With ũ = λu, ṽ = λv
//! every column satisfies
//!     ũ = ψ(μ K_Ω ṽ),  ṽ = ψ(μ K_Ωᴴ ũ),  ψ(t) = t/(1 + |t|),  μ = κ(c)/(λε),
//! and U Vᴴ = Σ ũṽᴴ/λ². The columns are the critical points of
//! H(ũ) + H(ṽ) − μ Re(ũᴴ K_Ω ṽ) with H′ = ψ⁻¹, isolated for each μ.
//!
//! For N values of μ, log-spaced from μ0 to μ1, the program finds them by Newton's method from:
//! - S random starts;
//! - the 729 sign vectors;
//! - the u-vertices of the ε = 0 cells.
//!
//! It closes the set under the symmetries, then continues it up and down the grid until no set
//! grows. Two Newton forms are used: one on b = μ K_Ωᴴ ũ, and the interior-point form in (ũ, ṽ),
//! which stays well conditioned as ψ saturates.
//!
//! For each μ it prints d(μ) = min over w ≥ 0 of ‖Σ w_p p − K‖₁ / ‖K‖₁, over the products p of
//! the columns found, on the asked cells.
//! - If d(μ) > 0, every limit at this μ has ‖U Vᴴ/t − K‖₁ ≥ d(μ)‖K‖₁ for every t > 0, at every
//!   width.
//! - The search is not exhaustive. A missed column can only make d(μ) too large, so d(μ) = 0 is
//!   certain (the weights are explicit), while d(μ) > 0 rests on the search being complete.
use good_lp::{Expression, Solution, SolverModel, constraint, default_solver, variable, variables};
use p3_box_kkt::cells::{Setting, Symmetry, cells, kernel, kernel_vector, maps, product, symmetries};
use std::collections::BTreeMap;

type V6 = [f64; 6];

fn psi(x: f64) -> f64 {
    x / (1.0 + x.abs())
}

fn dpsi(x: f64) -> f64 {
    1.0 / ((1.0 + x.abs()) * (1.0 + x.abs()))
}

fn apply(a: &[[f64; 6]; 6], x: &V6) -> V6 {
    let mut y = [0.0; 6];
    for r in 0..6 {
        y[r] = (0..6).map(|c| a[r][c] * x[c]).sum();
    }
    y
}

fn solve6(mut m: [[f64; 6]; 6], mut r: V6) -> Option<V6> {
    for c in 0..6 {
        let p = (c..6).max_by(|&i, &j| m[i][c].abs().partial_cmp(&m[j][c].abs()).unwrap())?;
        if m[p][c].abs() < 1e-14 {
            return None;
        }
        m.swap(c, p);
        r.swap(c, p);
        for i in 0..6 {
            if i != c {
                let f = m[i][c] / m[c][c];
                for l in c..6 {
                    m[i][l] -= f * m[c][l];
                }
                r[i] -= f * r[c];
            }
        }
    }
    Some(std::array::from_fn(|i| r[i] / m[i][i]))
}

/// Newton's method on F(b) = μ Mᵀ ψ(μ M ψ(b)) − b; returns (ũ, ṽ) on convergence.
fn newton(mu: f64, aw: &[[f64; 6]; 6], aq: &[[f64; 6]; 6], mut b: V6) -> Option<(V6, V6)> {
    let resid = |b: &V6| -> (V6, V6, V6) {
        let v = b.map(psi);
        let a = apply(aw, &v).map(|x| mu * x);
        let u = a.map(psi);
        let f = apply(aq, &u).map(|x| mu * x);
        (std::array::from_fn(|i| f[i] - b[i]), a, u)
    };
    let norm = |x: &V6| x.iter().fold(0.0f64, |m, y| m.max(y.abs()));
    for _ in 0..200 {
        let (f, a, _) = resid(&b);
        let nb = norm(&b);
        if nb > 1e-8 && norm(&f) < 1e-12 * nb {
            let v = b.map(psi);
            let u = apply(aw, &v).map(|x| psi(mu * x));
            return Some((u, v));
        }
        // J = μ Mᵀ D(a) μ M D(b) − I
        let mut j = [[0.0; 6]; 6];
        for r in 0..6 {
            for c in 0..6 {
                let mut s = 0.0;
                for k in 0..6 {
                    s += aq[r][k] * dpsi(a[k]) * aw[k][c];
                }
                j[r][c] = mu * mu * s * dpsi(b[c]) - if r == c { 1.0 } else { 0.0 };
            }
        }
        let step = solve6(j, f.map(|x| -x))?;
        let mut t = 1.0;
        let f0 = norm(&f);
        loop {
            let nb: V6 = std::array::from_fn(|i| b[i] + t * step[i]);
            if norm(&resid(&nb).0) < f0 || t < 1e-4 {
                b = nb;
                break;
            }
            t *= 0.5;
        }
    }
    None
}

fn solve12(mut m: Vec<Vec<f64>>, mut r: Vec<f64>) -> Option<Vec<f64>> {
    let n = r.len();
    for c in 0..n {
        let p = (c..n).max_by(|&i, &j| m[i][c].abs().partial_cmp(&m[j][c].abs()).unwrap())?;
        if m[p][c].abs() < 1e-300 {
            return None;
        }
        m.swap(c, p);
        r.swap(c, p);
        for i in 0..n {
            if i != c {
                let f = m[i][c] / m[c][c];
                if f != 0.0 {
                    for l in c..n {
                        m[i][l] -= f * m[c][l];
                    }
                    r[i] -= f * r[c];
                }
            }
        }
    }
    Some((0..n).map(|i| r[i] / m[i][i]).collect())
}

/// Newton's method in the box variables, the interior-point form of the same equations:
/// ψ⁻¹(u)/μ = M v and ψ⁻¹(v)/μ = Mᵀ u, with ψ⁻¹(y) = y/(1 − |y|), keeping |u|, |v| < 1.
/// Well conditioned when ψ saturates (large μ).
fn newton_uv(mu: f64, aw: &[[f64; 6]; 6], aq: &[[f64; 6]; 6], mut u: V6, mut v: V6) -> Option<(V6, V6)> {
    let inv = |y: f64| y / (1.0 - y.abs());
    let dinv = |y: f64| 1.0 / ((1.0 - y.abs()) * (1.0 - y.abs()));
    let resid = |u: &V6, v: &V6| -> Vec<f64> {
        let mv = apply(aw, v);
        let mu_ = apply(aq, u);
        (0..6).map(|i| inv(u[i]) / mu - mv[i]).chain((0..6).map(|i| inv(v[i]) / mu - mu_[i])).collect()
    };
    let norm = |x: &[f64]| x.iter().fold(0.0f64, |m, y| m.max(y.abs()));
    for _ in 0..300 {
        let r = resid(&u, &v);
        let scale = 1.0f64.max(norm(&apply(aw, &v))).max(norm(&apply(aq, &u)));
        if norm(&r) < 1e-12 * scale {
            return Some((u, v));
        }
        let mut j = vec![vec![0.0; 12]; 12];
        for i in 0..6 {
            j[i][i] = dinv(u[i]) / mu;
            j[6 + i][6 + i] = dinv(v[i]) / mu;
            for c in 0..6 {
                j[i][6 + c] = -aw[i][c];
                j[6 + i][c] = -aq[i][c];
            }
        }
        let step = solve12(j, r.iter().map(|x| -x).collect())?;
        // fraction to the boundary
        let mut t: f64 = 1.0;
        for i in 0..12 {
            let (y, s) = if i < 6 { (u[i], step[i]) } else { (v[i - 6], step[i]) };
            if s > 0.0 {
                t = t.min(0.99 * (1.0 - y) / s);
            } else if s < 0.0 {
                t = t.min(0.99 * (-1.0 - y) / s);
            }
        }
        let r0 = norm(&r);
        loop {
            let nu: V6 = std::array::from_fn(|i| u[i] + t * step[i]);
            let nv: V6 = std::array::from_fn(|i| v[i] + t * step[6 + i]);
            if norm(&resid(&nu, &nv)) < r0 || t < 1e-6 {
                u = nu;
                v = nv;
                break;
            }
            t *= 0.5;
        }
    }
    None
}

type Col = (V6, V6);

fn key(u: &V6, v: &V6) -> Vec<i64> {
    u.iter().chain(v.iter()).map(|x| (x * 1e7).round() as i64).collect()
}

/// Close a set of columns under the symmetries (A u, B v).
fn close(cols: &mut BTreeMap<Vec<i64>, Col>, group: &[Symmetry]) {
    let base: Vec<Col> = cols.values().cloned().collect();
    for (u, v) in base {
        for (a, b) in group {
            let (gu, gv) = (apply(a, &u), apply(b, &v));
            cols.entry(key(&gu, &gv)).or_insert((gu, gv));
        }
    }
}

/// Distinct products u vᴴ of the columns, on the asked coordinates.
fn products(cols: &BTreeMap<Vec<i64>, Col>, coords: &[usize]) -> Vec<Vec<f64>> {
    let mut prods: BTreeMap<Vec<i64>, Vec<f64>> = BTreeMap::new();
    for (u, v) in cols.values() {
        let p = product(u, v);
        let pc: Vec<f64> = coords.iter().map(|&i| p[i]).collect();
        prods.entry(pc.iter().map(|x| (x * 1e7).round() as i64).collect()).or_insert(pc);
    }
    prods.into_values().collect()
}

/// min over w ≥ 0 of ‖Σ w_p p − K‖₁, relative to ‖K‖₁ on the asked coordinates.
fn cone_distance(prods: &[Vec<f64>], kp: &[f64]) -> f64 {
    let kl1: f64 = kp.iter().map(|x| x.abs()).sum();
    if prods.is_empty() {
        return 1.0;
    }
    let mut vars = variables!();
    let w: Vec<_> = prods.iter().map(|_| vars.add(variable().min(0.0))).collect();
    let rp: Vec<_> = kp.iter().map(|_| vars.add(variable().min(0.0))).collect();
    let rm: Vec<_> = kp.iter().map(|_| vars.add(variable().min(0.0))).collect();
    let obj: Expression = rp.iter().chain(rm.iter()).map(|&x| Expression::from(x)).sum();
    let mut model = vars.minimise(obj).using(default_solver);
    model.set_verbose(false);
    for c in 0..kp.len() {
        let e: Expression = prods.iter().zip(&w).map(|(p, &x)| p[c] * x).sum();
        model = model.with(constraint!(e - kp[c] == rp[c] - rm[c]));
    }
    let sol = model.solve().expect("distance LP");
    rp.iter().chain(rm.iter()).map(|&x| sol.value(x)).sum::<f64>() / kl1
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let st = Setting::from_args(&args);
    let flag = |name: &str| args.iter().position(|a| a == name).map(|i| args[i + 1].parse::<f64>().expect("number"));
    let starts = flag("--starts").unwrap_or(20000.0) as usize;
    let points = flag("--points").unwrap_or(61.0) as usize;
    let (mu_lo, mu_hi) = (flag("--from").unwrap_or(0.3), flag("--to").unwrap_or(1e4));
    let mus: Vec<f64> =
        (0..points).map(|i| mu_lo * (mu_hi / mu_lo).powf(i as f64 / (points - 1) as f64)).collect();
    let k = kernel();
    let kv = kernel_vector(&k);
    let (aw, aq) = maps(&k, &st.seen);
    let coords = st.coords();
    let kp: Vec<f64> = coords.iter().map(|&i| kv[i]).collect();
    let group = symmetries(&aw);
    println!("{}; {} symmetries; {starts} random starts per μ", st.describe(), group.len());
    // fixed seeds: sign vectors and the u-vertices of the ε = 0 cells
    let mut fixed_seeds: Vec<V6> = vec![];
    for n in 0..729usize {
        let mut s = [0.0; 6];
        let mut m = n;
        for x in s.iter_mut() {
            *x = (m % 3) as f64 - 1.0;
            m /= 3;
        }
        fixed_seeds.push(s);
    }
    for cell in cells(&aw, &aq) {
        fixed_seeds.extend(cell.us.iter().cloned());
    }
    let mut seed = 0x9e3779b97f4a7c15u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let run = |mu: f64, seeds: &[V6], into: &mut BTreeMap<Vec<i64>, Col>| {
        for u0 in seeds {
            let b0 = apply(&aq, u0).map(|x| mu * x);
            let v1 = b0.map(psi);
            let u1 = apply(&aw, &v1).map(|x| psi(mu * x));
            for (u, v) in [newton(mu, &aw, &aq, b0), newton_uv(mu, &aw, &aq, u1, v1)].into_iter().flatten() {
                if u.iter().any(|x| x.abs() > 1e-6) {
                    into.entry(key(&u, &v)).or_insert((u, v));
                }
            }
        }
    };
    let mut sets: Vec<BTreeMap<Vec<i64>, Col>> = vec![BTreeMap::new(); mus.len()];
    for (i, &mu) in mus.iter().enumerate() {
        let mut seeds = fixed_seeds.clone();
        for _ in 0..starts {
            let r = rnd();
            seeds.push(std::array::from_fn(|_| (2.0 * rnd() - 1.0) * r));
        }
        run(mu, &seeds, &mut sets[i]);
        close(&mut sets[i], &group);
    }
    // continuation sweeps, up and down, until no set grows
    for sweep in 0..8 {
        let before: usize = sets.iter().map(|s| s.len()).sum();
        let order: Vec<usize> =
            if sweep % 2 == 0 { (1..mus.len()).collect() } else { (0..mus.len() - 1).rev().collect() };
        for i in order {
            let from = if sweep % 2 == 0 { i - 1 } else { i + 1 };
            let seeds: Vec<V6> = sets[from].values().map(|(u, _)| *u).collect();
            let mut s = std::mem::take(&mut sets[i]);
            run(mus[i], &seeds, &mut s);
            close(&mut s, &group);
            sets[i] = s;
        }
        let after: usize = sets.iter().map(|s| s.len()).sum();
        println!("sweep {sweep}: columns over all μ {before} -> {after}");
        if after == before {
            break;
        }
    }
    for (i, &mu) in mus.iter().enumerate() {
        let prods = products(&sets[i], &coords);
        let d = cone_distance(&prods, &kp);
        println!("μ = {mu:>10.4}: columns {:>5}, products {:>4}, d = {d:.6}", sets[i].len(), prods.len());
    }
}
