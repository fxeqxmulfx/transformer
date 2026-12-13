//! The four-variable estimate for `a² + a b + b²` (`review/flat_spectrum.md`, XS5).
//!
//! For centered `h`, `‖G‖² ≤ ‖g‖² (Σ_{a,a'} |M(a, a')|²)^{1/2}` with
//! `M(a, a') = Σ_{f(a, b) = f(a', b')} h(b) conj h(b')`, and
//! `Σ |M|² = Σ_{b,d,b',d'} h(b) conj h(d) conj h(b') h(d') N(b, d, b', d')`, where `N` counts the
//! `(a, a')` with `f(a, b) = f(a', b')` and `f(a, d) = f(a', d')`. Lean bounds `Σ |M|²` by
//! `(8p + √7 p^{7/4}) ‖h‖⁴` (`sum_sum_norm_sq_taskCorr_quad_le`); a bound `O(p) ‖h‖⁴` would give
//! `C(a² + a b + b², p) = O(√p)`. The program measures two things.
//!
//! 1. The largest `Σ |M|² / ‖h‖⁴` that an ascent over centered `h` reaches: a lower bound on the
//!    best constant of the estimate.
//! 2. Lower bounds on the norms of the matrices of `N`, on `p × p` arrays with zero row and column
//!    sums (where `h ⊗ conj h` lies), for the three ways of pairing the four variables:
//!    - `(b, d) | (b', d')`: `N` itself, and its generic part `A` (`N − 1` off the pairs with
//!      `(b − d)² = (b' − d')²`, 0 on them; Lean's `quadCycleGeneric`);
//!    - `(b, b') | (d, d')`;
//!    - `(b, d') | (d, b')`.
//!
//!    A norm `O(p)` for any of them would prove the estimate for all `h` at once. All norms come
//!    from power iteration, so they are lower bounds.
//!
//! `cargo run --release --bin four_cycles -- 29 61 101` writes `runs/four_cycles/p<p>.md`. The
//! third pairing costs `O(p⁴)` per step and is measured only for `p ≤ 61`.
use num_complex::Complex64 as C;
use rayon::prelude::*;
use std::fmt::Write as _;

const RANDOM_STARTS: u64 = 16;
const ASCENT_STEPS: usize = 150;
const POWER_STEPS: usize = 300;
const PAIRING_THREE_MAX_P: usize = 61;

fn f(a: usize, b: usize, p: usize) -> usize {
    (a * a + a * b + b * b) % p
}

/// A uniform point of `[−1/2, 1/2)²` per entry, from a 64-bit linear congruential generator.
fn random(n: usize, seed: u64) -> Vec<C> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = || {
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    (0..n).map(|_| C::new(next(), next())).collect()
}

/// Subtracts the mean and divides by the norm.
fn center_normalize(h: &mut [C]) {
    let mean = h.iter().sum::<C>() / h.len() as f64;
    h.iter_mut().for_each(|v| *v -= mean);
    let n = h.iter().map(C::norm_sqr).sum::<f64>().sqrt();
    h.iter_mut().for_each(|v| *v /= n);
}

/// `Σ_{a,a'} |M(a, a')|²` and its gradient in `conj h`, `2 Σ_{a,a'} M(a, a') H_{a'}(f(a, β))`,
/// where `H_a(c) = Σ_{f(a, b) = c} h(b)` and `M(a, a') = Σ_c H_a(c) conj H_{a'}(c)`.
fn energy(h: &[C], p: usize, table: &[usize]) -> (f64, Vec<C>) {
    let mut hh = vec![C::new(0.0, 0.0); p * p];
    for a in 0..p {
        for b in 0..p {
            hh[a * p + table[a * p + b]] += h[b];
        }
    }
    let m: Vec<C> = (0..p * p)
        .into_par_iter()
        .map(|i| (0..p).map(|c| hh[(i / p) * p + c] * hh[(i % p) * p + c].conj()).sum())
        .collect();
    let value = m.iter().map(C::norm_sqr).sum();
    let grad = (0..p)
        .into_par_iter()
        .map(|beta| {
            let mut s = C::new(0.0, 0.0);
            for a in 0..p {
                let c = table[a * p + beta];
                for a2 in 0..p {
                    s += m[a * p + a2] * hh[a2 * p + c];
                }
            }
            2.0 * s
        })
        .collect();
    (value, grad)
}

/// The largest `Σ |M|² / ‖h‖⁴` reached from `h` by the shifted power step
/// `h ← centered, normalized (∇ + 4 value · h)`; every iterate is a centered unit `h`.
fn ascend(mut h: Vec<C>, p: usize, table: &[usize]) -> f64 {
    center_normalize(&mut h);
    let mut best = 0.0f64;
    for _ in 0..ASCENT_STEPS {
        let (value, grad) = energy(&h, p, table);
        best = best.max(value);
        h = grad.iter().zip(&h).map(|(g, x)| g + 4.0 * value * x).collect();
        center_normalize(&mut h);
    }
    best
}

/// The best value over random starts and the structured starts `[x = 0]`, `ψ(c x²)` (`c = 1, 2, 3`)
/// and the indicator of `[0, p/2)`, with the name of the start that reached it.
fn rank_one(p: usize, table: &[usize]) -> (f64, String) {
    let tau = 2.0 * std::f64::consts::PI / p as f64;
    let mut starts: Vec<(String, Vec<C>)> =
        vec![("[x = 0]".into(), (0..p).map(|x| C::new(f64::from(u8::from(x == 0)), 0.0)).collect())];
    for c in 1..4 {
        starts.push((format!("ψ({c} x²)"), (0..p).map(|x| C::from_polar(1.0, tau * ((c * x * x) % p) as f64)).collect()));
    }
    starts.push(("[x < p/2]".into(), (0..p).map(|x| C::new(f64::from(u8::from(x < p / 2)), 0.0)).collect()));
    for s in 0..RANDOM_STARTS {
        starts.push((format!("random {s}"), random(p, 7_919 * (s + 1) + p as u64)));
    }
    starts
        .into_iter()
        .map(|(name, h)| (ascend(h, p, table), name))
        .fold((0.0, String::new()), |x, y| if y.0 > x.0 { y } else { x })
}

/// Projects a `p × p` array onto the arrays with zero row and column sums.
fn project(v: &mut [f64], p: usize) {
    let (mut row, mut col, mut tot) = (vec![0.0; p], vec![0.0; p], 0.0);
    for i in 0..p {
        for j in 0..p {
            row[i] += v[i * p + j];
            col[j] += v[i * p + j];
            tot += v[i * p + j];
        }
    }
    let pf = p as f64;
    for i in 0..p {
        for j in 0..p {
            v[i * p + j] -= row[i] / pf + col[j] / pf - tot / (pf * pf);
        }
    }
}

/// A lower bound on the largest `|λ|` of `P T P` (`P` the projection above), from power iteration
/// on `(P T P)²`; for a positive semidefinite `T` this is its largest eigenvalue on the subspace.
fn norm_on_subspace(apply: impl Fn(&[f64]) -> Vec<f64>, p: usize) -> f64 {
    let mut v: Vec<f64> = random(p * p, 31 + p as u64).iter().map(|z| z.re).collect();
    project(&mut v, p);
    let mut value = 0.0;
    for _ in 0..POWER_STEPS {
        let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        v.iter_mut().for_each(|x| *x /= n);
        let mut w = apply(&v);
        project(&mut w, p);
        let mut w2 = apply(&w);
        project(&mut w2, p);
        value = v.iter().zip(&w2).map(|(x, y)| x * y).sum::<f64>().sqrt();
        v = w2;
    }
    value
}

struct Norms {
    n: f64,
    generic: f64,
    pairing_two: f64,
    pairing_three: Option<f64>,
}

fn norms(p: usize, table: &[usize]) -> Norms {
    let n = p * p;
    // roots[a * p + c] = { b : f(a, b) = c }; pts[x] = { (f(a, b), f(a, d)) : a } for x = (b, d).
    let mut roots = vec![Vec::new(); n];
    for a in 0..p {
        for b in 0..p {
            roots[a * p + table[a * p + b]].push(b);
        }
    }
    let pts: Vec<Vec<usize>> =
        (0..n).map(|x| (0..p).map(|a| table[a * p + x / p] * p + table[a * p + x % p]).collect()).collect();
    let apply_n = |v: &[f64]| -> Vec<f64> {
        let mut w = vec![0.0; n];
        for x in 0..n {
            for &z in &pts[x] {
                w[z] += v[x];
            }
        }
        (0..n).into_par_iter().map(|x| pts[x].iter().map(|&z| w[z]).sum()).collect()
    };
    // N − 1 on the pairs with (b − d)² = (b' − d')², for the generic part A = N − J − that.
    let sq = |t: usize| t * t % p;
    let residual: Vec<Vec<(usize, f64)>> = (0..n)
        .into_par_iter()
        .map(|x| {
            let mut mark = vec![0u32; n];
            pts[x].iter().for_each(|&z| mark[z] += 1);
            let u = sq((x / p + p - x % p) % p);
            (0..n)
                .filter(|&y| sq((y / p + p - y % p) % p) == u)
                .map(|y| (y, f64::from(pts[y].iter().map(|&z| mark[z]).sum::<u32>()) - 1.0))
                .collect()
        })
        .collect();
    let apply_generic = |v: &[f64]| -> Vec<f64> {
        let total: f64 = v.iter().sum();
        let nv = apply_n(v);
        (0..n).into_par_iter().map(|x| nv[x] - total - residual[x].iter().map(|&(y, c)| c * v[y]).sum::<f64>()).collect()
    };
    // (b, b') | (d, d'): Σ_{a,a'} K_{aa'} K_{aa'}ᵀ, K_{aa'}(b, b') = [f(a, b) = f(a', b')].
    let apply_two = |v: &[f64]| -> Vec<f64> {
        let kt: Vec<f64> = (0..n)
            .into_par_iter()
            .map(|i| {
                let (a, a2) = (i / p, i % p);
                (0..p).map(|b| roots[a2 * p + table[a * p + b]].iter().map(|&b2| v[b * p + b2]).sum::<f64>()).sum()
            })
            .collect();
        let mut out = vec![0.0; n];
        for (i, &c) in kt.iter().enumerate() {
            let (a, a2) = (i / p, i % p);
            for b in 0..p {
                for &b2 in &roots[a2 * p + table[a * p + b]] {
                    out[b * p + b2] += c;
                }
            }
        }
        out
    };
    // (b, d') | (d, b'): (N Ψ)(b, d') = Σ_{a,a'} Σ_{f(a',b') = f(a,b)} Σ_{f(a,d) = f(a',d')} Ψ(d, b').
    let apply_three = |v: &[f64]| -> Vec<f64> {
        (0..n)
            .into_par_iter()
            .map(|i| {
                let (b, d2) = (i / p, i % p);
                let mut s = 0.0;
                for a in 0..p {
                    for a2 in 0..p {
                        for &b2 in &roots[a2 * p + table[a * p + b]] {
                            for &d in &roots[a * p + table[a2 * p + d2]] {
                                s += v[d * p + b2];
                            }
                        }
                    }
                }
                s
            })
            .collect()
    };
    Norms {
        n: norm_on_subspace(apply_n, p),
        generic: norm_on_subspace(apply_generic, p),
        pairing_two: norm_on_subspace(apply_two, p),
        pairing_three: (p <= PAIRING_THREE_MAX_P).then(|| norm_on_subspace(apply_three, p)),
    }
}

fn main() {
    let primes: Vec<usize> = std::env::args().skip(1).map(|s| s.parse().expect("a prime")).collect();
    std::fs::create_dir_all("runs/four_cycles").unwrap();
    for p in if primes.is_empty() { vec![29] } else { primes } {
        let table: Vec<usize> = (0..p * p).map(|i| f(i / p, i % p, p)).collect();
        let (best, start) = rank_one(p, &table);
        let nm = norms(p, &table);
        let pf = p as f64;
        let mut out = format!("# p = {p}\n\n| Quantity | Value | / p |\n| --- | ---: | ---: |\n");
        writeln!(out, "| largest Σ \\|M\\|² / ‖h‖⁴ found, centered `h` (start: {start}) | {best:.2} | {:.3} |", best / pf).unwrap();
        writeln!(out, "| norm of `N`, `(b, d) \\| (b', d')` | {:.2} | {:.3} |", nm.n, nm.n / pf).unwrap();
        writeln!(out, "| norm of its generic part `A` | {:.2} | {:.3} |", nm.generic, nm.generic / pf).unwrap();
        writeln!(out, "| norm, `(b, b') \\| (d, d')` | {:.2} | {:.3} |", nm.pairing_two, nm.pairing_two / pf).unwrap();
        if let Some(t) = nm.pairing_three {
            writeln!(out, "| norm, `(b, d') \\| (d, b')` | {t:.2} | {:.3} |", t / pf).unwrap();
        }
        std::fs::write(format!("runs/four_cycles/p{p}.md"), &out).unwrap();
        println!("{out}");
    }
}
