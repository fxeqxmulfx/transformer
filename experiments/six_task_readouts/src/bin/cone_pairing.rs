//! The scaling blocks of `η(Δ)` for `a² + a b + b²` through a pairing of two conics
//! (`review/flat_spectrum.md`, XS5).
//!
//! In `u = b − d`, `s = b + d`, `Δ(x, y) = q(φ(y) − φ(x))` with `φ(u, s) = (u s, 3 s² + 4 u², u²)`,
//! a map onto a quadric cone, and `q(z) = 9 z₁² + z₂ z₃`. Expanding `η ∘ q` in Gauss sums predicts,
//! for `χ = θ²`, that the `χ`-block of `[η(Δ)]` on the `p + 1` lines through `0` is
//! `T_θ* T_θ + T_{θη}* T_{θη} − 2p`, up to a diagonal unitary, where `T_θ(L*, L) = θ(c(L*, L))`,
//! `c(a, b; u, s) = 3 (a s + b u)² + 4 u² (a² − b²)` pairs the lines `(a : b)` of the cone `q* = 0`
//! with the lines `(u : s)` of the image of `φ`. If so, every block is at least `−2p`, and its
//! norm is `O(p)` exactly when `‖T_θ‖ = O(√p)`.
//!
//! The program checks the prediction through `tr(B^k)` for `k = 1, …, 4`, compares the extreme
//! eigenvalues of the blocks with `−2p`, and measures `‖T_θ‖² / p` and the moments of `T_θ* T_θ`
//! (Marchenko–Pastur for a random unimodular matrix: `‖T‖² ≈ 4n`, moments 2, 5, 14).
//!
//! `cargo run --release --bin cone_pairing -- 31 61 101` writes `runs/cone_pairing/p<p>.md`.
use num_complex::Complex64 as C;
use rayon::prelude::*;
use std::fmt::Write as _;

const POWER_STEPS: usize = 400;

fn pow_mod(mut b: usize, mut e: usize, p: usize) -> usize {
    let mut r = 1;
    b %= p;
    while e > 0 {
        if e & 1 == 1 {
            r = r * b % p;
        }
        b = b * b % p;
        e >>= 1;
    }
    r
}

fn primitive_root(p: usize) -> usize {
    let mut factors = Vec::new();
    let (mut m, mut q) = (p - 1, 2);
    while q * q <= m {
        if m.is_multiple_of(q) {
            factors.push(q);
            while m.is_multiple_of(q) {
                m /= q;
            }
        }
        q += 1;
    }
    if m > 1 {
        factors.push(m);
    }
    (2..p).find(|&g| factors.iter().all(|&q| pow_mod(g, (p - 1) / q, p) != 1)).unwrap()
}

type Mat = Vec<C>;

fn mul(a: &Mat, b: &Mat, n: usize) -> Mat {
    (0..n * n).into_par_iter().map(|i| (0..n).map(|k| a[(i / n) * n + k] * b[k * n + i % n]).sum()).collect()
}

fn adjoint(a: &Mat, n: usize) -> Mat {
    (0..n * n).map(|i| a[(i % n) * n + i / n].conj()).collect()
}

fn trace(a: &Mat, n: usize) -> f64 {
    (0..n).map(|i| a[i * n + i].re).sum()
}

/// The largest eigenvalue of the Hermitian `h + shift` minus `shift`, by power iteration.
fn top(h: &Mat, n: usize, shift: f64) -> f64 {
    let mut v: Vec<C> = (0..n).map(|i| C::new(1.0 + (i % 7) as f64, (i % 5) as f64)).collect();
    let mut lambda = 0.0;
    for _ in 0..POWER_STEPS {
        let w: Vec<C> = (0..n).map(|i| (0..n).map(|k| h[i * n + k] * v[k]).sum::<C>() + shift * v[i]).collect();
        let nv = v.iter().map(C::norm_sqr).sum::<f64>();
        lambda = w.iter().zip(&v).map(|(a, b)| (a * b.conj()).re).sum::<f64>() / nv;
        let nw = w.iter().map(C::norm_sqr).sum::<f64>().sqrt();
        v = w.iter().map(|z| z / nw).collect();
    }
    lambda - shift
}

fn main() {
    let primes: Vec<usize> = std::env::args().skip(1).map(|s| s.parse().expect("a prime")).collect();
    std::fs::create_dir_all("runs/cone_pairing").unwrap();
    for p in if primes.is_empty() { vec![31] } else { primes } {
        let mut leg = vec![-1i8; p];
        leg[0] = 0;
        for t in 1..p {
            leg[t * t % p] = 1;
        }
        let g = primitive_root(p);
        let q = p - 1;
        let mut dlog = vec![0usize; p];
        let mut c = 1;
        for k in 0..q {
            dlog[c] = k;
            c = c * g % p;
        }
        let n = p + 1;
        let rep = |l: usize| if l < p { (1, l) } else { (0, 1) };
        let root: Vec<C> =
            (0..q).map(|m| C::from_polar(1.0, 2.0 * std::f64::consts::PI * m as f64 / q as f64)).collect();
        let chr = |j: usize, z: usize| if z == 0 { C::new(0.0, 0.0) } else { root[j * dlog[z] % q] };
        // The pairing c((a : b), (u : s)), and the blocks of η(Δ) in (u, s) coordinates.
        let pairing: Vec<usize> = (0..n * n)
            .map(|i| {
                let ((a, b), (u, s)) = (rep(i / n), rep(i % n));
                let l = (a * s + b * u) % p;
                (3 * l * l + 4 * (u * u % p) * ((a * a + p * p - b * b) % p)) % p
            })
            .collect();
        let eta_delta = |x: (usize, usize), y: (usize, usize)| -> f64 {
            let ((u, s), (u2, s2)) = (x, y);
            let m = 3 * ((u2 * s2 % p + p - u * s % p) % p) % p;
            let k = (3 * (s2 * s2 % p) + 4 * (u2 * u2 % p) + 2 * p * p - 3 * (s * s % p) - 4 * (u * u % p)) % p;
            let e = (u * u % p + p - u2 * u2 % p) % p;
            f64::from(leg[(m * m % p + p - k * e % p) % p])
        };
        let blocks: Vec<Vec<C>> = (0..n * n)
            .into_par_iter()
            .map(|i| {
                let (x, y) = (rep(i / n), rep(i % n));
                let vals: Vec<f64> = (0..q)
                    .map(|k| {
                        let nu = pow_mod(g, k, p);
                        eta_delta(x, (nu * y.0 % p, nu * y.1 % p))
                    })
                    .collect();
                (0..q).map(|j| (0..q).map(|k| root[j * k % q] * vals[k]).sum()).collect()
            })
            .collect();
        let pf = p as f64;
        let mut out = format!("# p = {p}\n\n");
        out += "| `χ = θ²` (`j`) | tr B^k / tr K^k, k = 1…4 | λ_min(B) / p | λ_max(B) / p | ‖T_θ‖² / p | ‖T_θη‖² / p | MP moments of T_θ* T_θ |\n| --- | --- | ---: | ---: | ---: | ---: | --- |\n";
        let mut worst_t: f64 = 0.0;
        let mut worst_ratio: f64 = 0.0;
        let mut min_lambda = f64::INFINITY;
        let mut max_lambda: f64 = 0.0;
        let grams: Vec<(Mat, f64)> = (0..q)
            .into_par_iter()
            .map(|j| {
                let t: Mat = (0..n * n).map(|i| chr(j, pairing[i])).collect();
                let gram = mul(&adjoint(&t, n), &t, n);
                let norm2 = top(&gram, n, 0.0);
                (gram, norm2)
            })
            .collect();
        for jc in (2..q).step_by(2) {
            let b: Mat = (0..n * n).map(|i| blocks[i][jc]).collect();
            let (j1, j2) = (jc / 2, jc / 2 + q / 2);
            let k: Mat = (0..n * n)
                .map(|i| {
                    grams[j1].0[i] + grams[j2].0[i]
                        - if i / n == i % n { C::new(2.0 * pf, 0.0) } else { C::new(0.0, 0.0) }
                })
                .collect();
            let (b2, k2) = (mul(&b, &b, n), mul(&k, &k, n));
            let ratios = [
                trace(&b, n) / trace(&k, n),
                trace(&b2, n) / trace(&k2, n),
                trace(&mul(&b2, &b, n), n) / trace(&mul(&k2, &k, n), n),
                trace(&mul(&b2, &b2, n), n) / trace(&mul(&k2, &k2, n), n),
            ];
            let lmax = top(&b, n, 4.0 * pf);
            let lmin = -top(&b.iter().map(|z| -z).collect(), n, 4.0 * pf);
            let gram = &grams[j1].0;
            let s = trace(gram, n) / n as f64;
            let g2 = mul(gram, gram, n);
            let m = [
                trace(&g2, n) / (n as f64 * s * s),
                trace(&mul(&g2, gram, n), n) / (n as f64 * s.powi(3)),
                trace(&mul(&g2, &g2, n), n) / (n as f64 * s.powi(4)),
            ];
            worst_t = worst_t.max(grams[j1].1 / pf).max(grams[j2].1 / pf);
            worst_ratio = worst_ratio.max(ratios.iter().map(|r| (r - 1.0).abs()).fold(0.0, f64::max));
            min_lambda = min_lambda.min(lmin / pf);
            max_lambda = max_lambda.max(lmax / pf);
            writeln!(
                out,
                "| {jc} | {:.4} {:.4} {:.4} {:.4} | {:.3} | {:.3} | {:.3} | {:.3} | {:.2} {:.2} {:.2} |",
                ratios[0],
                ratios[1],
                ratios[2],
                ratios[3],
                lmin / pf,
                lmax / pf,
                grams[j1].1 / pf,
                grams[j2].1 / pf,
                m[0],
                m[1],
                m[2]
            )
            .unwrap();
        }
        let head = format!(
            "Over the nontrivial even `χ`: largest |tr B^k / tr K^k − 1| = {worst_ratio:.2e}; λ_min(B) / p ≥ {min_lambda:.3}; λ_max(B) / p ≤ {max_lambda:.3}; largest ‖T_θ‖² / p = {worst_t:.3}.\n\n"
        );
        out.insert_str(out.find('|').unwrap(), &head);
        std::fs::write(format!("runs/cone_pairing/p{p}.md"), &out).unwrap();
        println!("{}", out.lines().take(3).collect::<Vec<_>>().join("\n"));
    }
}
