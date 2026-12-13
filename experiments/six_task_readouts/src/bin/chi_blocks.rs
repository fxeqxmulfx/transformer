//! The scaling blocks of the generic four-cycle matrix of `a² + a b + b²`
//! (`review/flat_spectrum.md`, XS5).
//!
//! `A(x, y) = [u² ≠ u'²] η(Δ(x, y))` on `x = (b, d)`, `y = (b', d')`, `u = b − d`, is invariant
//! under scaling, and the characters `χ_j(g^k) = exp(2πi j k / (p − 1))` of `𝔽_p^×` split it into
//! blocks: on the `p + 1` lines through `0`, with representatives `(1, t)` and `(0, 1)`,
//! `M_j(L, L') = Σ_ν χ_j(ν) A(x_L, ν x_L')`. `‖A‖` is at most the largest `‖M_j‖`, and Lean proves
//! `‖A‖ ≤ (9 √p + 7) p` (`norm_sum_quadCycleGeneric_le_blocks`). `‖A‖ = O(p)` needs every
//! `‖M_j‖ = O(p)`. The program asks whether the blocks have an exact structure (all singular
//! values alike, as for a multiple of a unitary) or behave like random matrices.
//!
//! For each block, with `n = p + 1`, `H = M M*` and `σ² = tr H / n²` (the mean `|M(L, L')|²`), it
//! reports `‖M‖` from power iteration on `H` (a lower bound) and the moments
//! `m_k = tr (H / (n σ²))^k / n`, `k = 2, 3, 4`. A multiple of a unitary has `m_k = 1`; a random
//! matrix with independent entries has the Marchenko–Pastur values 2, 5 and 14 and
//! `‖M‖ ≈ 2 σ √n`. Blocks with `χ_j(−1) = −1` vanish, which the program checks.
//!
//! `cargo run --release --bin chi_blocks -- 31 61 101` writes `runs/chi_blocks/p<p>.md`.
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

/// The least primitive root modulo the prime `p`.
fn primitive_root(p: usize) -> usize {
    let mut factors = Vec::new();
    let mut m = p - 1;
    let mut q = 2;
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

/// `A(x, y)`, with `Δ = (3 (u' s' − u s))² − (3 s'² + 4 u'² − 3 s² − 4 u²)(u² − u'²)`.
fn generic(x: (usize, usize), y: (usize, usize), p: usize, leg: &[i8]) -> f64 {
    let (u, s) = ((x.0 + p - x.1) % p, (x.0 + x.1) % p);
    let (u2, s2) = ((y.0 + p - y.1) % p, (y.0 + y.1) % p);
    let (uu, uu2) = (u * u % p, u2 * u2 % p);
    if uu == uu2 {
        return 0.0;
    }
    let m = 3 * ((u2 * s2 % p + p - u * s % p) % p) % p;
    let k = (3 * (s2 * s2 % p) + 4 * uu2 + 2 * p * p - 3 * (s * s % p) - 4 * uu) % p;
    let delta = (m * m % p + p - k * ((uu + p - uu2) % p) % p) % p;
    f64::from(leg[delta])
}

struct Block {
    j: usize,
    norm: f64,
    sigma2: f64,
    moments: [f64; 3],
}

fn block_stats(j: usize, m: &[C], n: usize) -> Block {
    let h: Vec<C> = (0..n * n)
        .into_par_iter()
        .map(|i| (0..n).map(|k| m[(i / n) * n + k] * m[(i % n) * n + k].conj()).sum())
        .collect();
    let h2: Vec<C> =
        (0..n * n).into_par_iter().map(|i| (0..n).map(|k| h[(i / n) * n + k] * h[k * n + i % n]).sum()).collect();
    let t1: f64 = (0..n).map(|i| h[i * n + i].re).sum();
    let t2: f64 = h.iter().map(C::norm_sqr).sum();
    let t3: f64 = (0..n * n).map(|i| (h2[i] * h[(i % n) * n + i / n]).re).sum();
    let t4: f64 = h2.iter().map(C::norm_sqr).sum();
    let sigma2 = t1 / (n * n) as f64;
    let scale = n as f64 * sigma2;
    let nf = n as f64;
    let moments = [t2 / (nf * scale.powi(2)), t3 / (nf * scale.powi(3)), t4 / (nf * scale.powi(4))];
    let mut v: Vec<C> = (0..n).map(|i| C::new(1.0 + (i % 7) as f64, (i % 5) as f64)).collect();
    let mut lambda = 0.0;
    for _ in 0..POWER_STEPS {
        let w: Vec<C> = (0..n).map(|i| (0..n).map(|k| h[i * n + k] * v[k]).sum()).collect();
        let nw = w.iter().map(C::norm_sqr).sum::<f64>().sqrt();
        let nv = v.iter().map(C::norm_sqr).sum::<f64>().sqrt();
        lambda = nw / nv;
        v = w.iter().map(|z| z / nw).collect();
    }
    Block { j, norm: lambda.sqrt(), sigma2, moments }
}

fn main() {
    let primes: Vec<usize> = std::env::args().skip(1).map(|s| s.parse().expect("a prime")).collect();
    std::fs::create_dir_all("runs/chi_blocks").unwrap();
    for p in if primes.is_empty() { vec![31] } else { primes } {
        let mut leg = vec![-1i8; p];
        leg[0] = 0;
        for t in 1..p {
            leg[t * t % p] = 1;
        }
        let g = primitive_root(p);
        let pw: Vec<usize> = (0..p - 1)
            .scan(1, |c, _| {
                let r = *c;
                *c = *c * g % p;
                Some(r)
            })
            .collect();
        let n = p + 1;
        let rep = |l: usize| if l < p { (1, l) } else { (0, 1) };
        let q = p - 1;
        let root: Vec<C> =
            (0..q).map(|m| C::from_polar(1.0, 2.0 * std::f64::consts::PI * m as f64 / q as f64)).collect();
        // dft[(L n + L') q + j] = M_j(L, L').
        let dft: Vec<Vec<C>> = (0..n * n)
            .into_par_iter()
            .map(|i| {
                let (x, y) = (rep(i / n), rep(i % n));
                let vals: Vec<f64> = pw.iter().map(|&nu| generic(x, (nu * y.0 % p, nu * y.1 % p), p, &leg)).collect();
                (0..q).map(|j| (0..q).map(|k| root[j * k % q] * vals[k]).sum()).collect()
            })
            .collect();
        let odd_max = (0..n * n)
            .flat_map(|i| (1..q).step_by(2).map(move |j| (i, j)))
            .map(|(i, j)| dft[i][j].norm())
            .fold(0.0, f64::max);
        let blocks: Vec<Block> =
            (0..q).step_by(2).map(|j| block_stats(j, &(0..n * n).map(|i| dft[i][j]).collect::<Vec<_>>(), n)).collect();
        let pf = p as f64;
        let worst = blocks.iter().skip(1).max_by(|a, b| a.norm.total_cmp(&b.norm)).unwrap();
        let rest = &blocks[1..];
        let avg = |f: &dyn Fn(&Block) -> f64| rest.iter().map(f).sum::<f64>() / rest.len() as f64;
        let range = |f: &dyn Fn(&Block) -> f64| {
            let v: Vec<f64> = rest.iter().map(f).collect();
            (v.iter().copied().fold(f64::INFINITY, f64::min), v.iter().copied().fold(0.0, f64::max))
        };
        let mut out =
            format!("# p = {p}\n\nGenerator {g}; largest entry of a block with χ(−1) = −1: {odd_max:.2e}.\n\n");
        out += "| Block | ‖M‖ / p | ‖M‖ / (2σ√n) | σ² / p | m₂ | m₃ | m₄ |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n";
        let row = |name: String, b: &Block| {
            format!(
                "| {name} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} |\n",
                b.norm / pf,
                b.norm / (2.0 * (b.sigma2 * n as f64).sqrt()),
                b.sigma2 / pf,
                b.moments[0],
                b.moments[1],
                b.moments[2]
            )
        };
        out += &row("trivial `χ`".into(), &blocks[0]);
        out += &row(format!("largest, `j = {}`", worst.j), worst);
        let (lo, hi) = range(&|b| b.norm / pf);
        let (m2lo, m2hi) = range(&|b| b.moments[0]);
        writeln!(
            out,
            "| mean of the {} other even `χ` | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} |",
            rest.len(),
            avg(&|b| b.norm / pf),
            avg(&|b| b.norm / (2.0 * (b.sigma2 * n as f64).sqrt())),
            avg(&|b| b.sigma2 / pf),
            avg(&|b| b.moments[0]),
            avg(&|b| b.moments[1]),
            avg(&|b| b.moments[2])
        )
        .unwrap();
        writeln!(out, "\nOver those `χ`: ‖M‖ / p from {lo:.3} to {hi:.3}, m₂ from {m2lo:.3} to {m2hi:.3}.").unwrap();
        std::fs::write(format!("runs/chi_blocks/p{p}.md"), &out).unwrap();
        println!("{out}");
    }
}
