//! Effective ranks of the six tasks of Xu (2026, §2.1) through three families of readouts.
//!
//! For a task `f` on `ℤ/p` and a readout `φ`, the kernel is the `p × p` table `K = [φ(f(a, b))]`
//! and its effective rank is `r_eff = (Σ σᵢ)² / Σ σᵢ²` (`review/flat_spectrum.md`, Setting).
//! The readouts are every nontrivial additive character `ψ_r`, every nontrivial multiplicative
//! character `χ^j` with `χ(0) = 0`, and every one-hot readout `[x = c]`.
//!
//! `cargo run --release -- 97 89 101` writes `runs/p<p>/readouts.csv` (one row per kernel) and
//! prints, per prime, the summary table and the closed forms proved in Lean beside the numbers.
use num_complex::Complex64 as C;
use rayon::prelude::*;
use std::f64::consts::PI;
use std::fmt::Write as _;

const SWEEPS: usize = 60;
/// Columns count as orthogonal below this cosine.
const ORTHOGONAL: f64 = 1e-14;
/// A singular value below this fraction of the largest counts as zero.
const RANK_TOLERANCE: f64 = 1e-9;

/// The singular values of an `n × n` column-major matrix by one-sided Jacobi, largest first.
/// After `experiments/code_dimensions/src/spectral.rs`, which also returns `U` and `V`.
fn singular_values(mut a: Vec<C>, n: usize) -> Vec<f64> {
    let scale: f64 = a.iter().map(C::norm_sqr).sum();
    for _ in 0..SWEEPS {
        let mut rotated = false;
        for j in 1..n {
            let (left, right) = a.split_at_mut(j * n);
            for i in 0..j {
                let x = &mut left[i * n..(i + 1) * n];
                let y = &mut right[..n];
                let (mut alpha, mut beta, mut gamma) = (0.0, 0.0, C::new(0.0, 0.0));
                for (xi, yi) in x.iter().zip(y.iter()) {
                    alpha += xi.norm_sqr();
                    beta += yi.norm_sqr();
                    gamma += xi.conj() * yi;
                }
                let g = gamma.norm();
                if alpha.min(beta) <= 1e-26 * scale || g <= ORTHOGONAL * (alpha * beta).sqrt() {
                    continue;
                }
                rotated = true;
                let zeta = (beta - alpha) / (2.0 * g);
                let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;
                let w = gamma.conj() / g;
                for (xi, yi) in x.iter_mut().zip(y.iter_mut()) {
                    let turned = *yi * w;
                    let new_x = *xi * c - turned * s;
                    *yi = *xi * s + turned * c;
                    *xi = new_x;
                }
            }
        }
        if !rotated {
            break;
        }
    }
    let mut sigma: Vec<f64> =
        a.chunks_exact(n).map(|col| col.iter().map(C::norm_sqr).sum::<f64>().sqrt()).collect();
    sigma.sort_unstable_by(|x, y| y.total_cmp(x));
    sigma
}

/// The six tasks of Xu (2026, §2.1), in its order; the first four grok there.
const TASKS: [(&str, fn(usize, usize, usize) -> usize); 6] = [
    ("a + b", |a, b, p| (a + b) % p),
    ("a − b", |a, b, p| (a + p - b) % p),
    ("a b", |a, b, p| a * b % p),
    ("a² + b²", |a, b, p| (a * a + b * b) % p),
    ("a² + a b + b²", |a, b, p| (a * a + a * b + b * b) % p),
    ("a³ + a b", |a, b, p| (a * a % p * a + a * b) % p),
];
const FAMILIES: [&str; 3] = ["ψ", "χ", "one-hot"];

struct Kernel {
    task: usize,
    family: usize,
    /// `r` for `ψ_r`, `j` for `χ^j`, `c` for `[x = c]`.
    index: usize,
    sigma: Vec<f64>,
    rank: usize,
    /// `‖K‖²_S2 = Σ σᵢ²`, the number of cells for a one-hot readout.
    frobenius: f64,
    r_eff: f64,
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

fn primitive_root(p: usize) -> usize {
    (2..p)
        .find(|&g| {
            let (mut x, mut order) = (g, 1);
            while x != 1 {
                x = x * g % p;
                order += 1;
            }
            order == p - 1
        })
        .expect("p is a prime above 2")
}

fn kernels(p: usize) -> Vec<Kernel> {
    let g = primitive_root(p);
    let mut log = vec![0; p];
    let mut x = 1;
    for k in 0..p - 1 {
        log[x] = k;
        x = x * g % p;
    }
    let readout = |family: usize, index: usize, x: usize| -> C {
        match family {
            0 => C::from_polar(1.0, 2.0 * PI * ((index * x) % p) as f64 / p as f64),
            1 if x == 0 => C::new(0.0, 0.0),
            1 => C::from_polar(1.0, 2.0 * PI * ((index * log[x]) % (p - 1)) as f64 / (p - 1) as f64),
            _ => C::new(if x == index { 1.0 } else { 0.0 }, 0.0),
        }
    };
    let mut jobs = Vec::new();
    for task in 0..TASKS.len() {
        jobs.extend((1..p).map(|r| (task, 0, r)));
        jobs.extend((1..p - 1).map(|j| (task, 1, j)));
        jobs.extend((0..p).map(|c| (task, 2, c)));
    }
    jobs.into_par_iter()
        .map(|(task, family, index)| {
            let f = TASKS[task].1;
            let mut a = vec![C::new(0.0, 0.0); p * p];
            for b in 0..p {
                for row in 0..p {
                    a[b * p + row] = readout(family, index, f(row, b, p));
                }
            }
            let sigma = singular_values(a, p);
            let rank = sigma.iter().take_while(|&&s| s > RANK_TOLERANCE * sigma[0]).count();
            let (s1, s2): (f64, f64) = (sigma.iter().sum(), sigma.iter().map(|s| s * s).sum());
            Kernel { task, family, index, sigma, rank, frobenius: s2, r_eff: s1 * s1 / s2 }
        })
        .collect()
}

/// The largest deviation of `value(k)` from `target` over the kernels of one task and family.
fn deviation(ks: &[Kernel], task: usize, family: usize, value: impl Fn(&Kernel) -> f64, target: f64) -> f64 {
    ks.iter()
        .filter(|k| k.task == task && k.family == family)
        .map(|k| (value(k) - target).abs())
        .fold(0.0, f64::max)
}

fn report(p: usize, ks: &[Kernel]) -> String {
    let mut out = String::new();
    let pf = p as f64;
    writeln!(out, "## p = {p} (p mod 3 = {}, p mod 4 = {})\n", p % 3, p % 4).unwrap();
    writeln!(out, "| task | readout | least r_eff | where | ‖K‖²_S2 there | least / p | largest r_eff | ranks |").unwrap();
    writeln!(out, "| --- | --- | ---: | --- | ---: | ---: | ---: | --- |").unwrap();
    for (t, (name, _)) in TASKS.iter().enumerate() {
        for (fam, fam_name) in FAMILIES.iter().enumerate() {
            let group: Vec<&Kernel> = ks.iter().filter(|k| k.task == t && k.family == fam).collect();
            let least = group.iter().min_by(|x, y| x.r_eff.total_cmp(&y.r_eff)).unwrap();
            let largest = group.iter().map(|k| k.r_eff).fold(0.0, f64::max);
            let (lo, hi) = (group.iter().map(|k| k.rank).min().unwrap(), group.iter().map(|k| k.rank).max().unwrap());
            let at = match fam {
                0 => format!("r = {}", least.index),
                1 => format!("order {}", (p - 1) / gcd(least.index, p - 1)),
                _ => format!("c = {}", least.index),
            };
            let ranks = if lo == hi { format!("{lo}") } else { format!("{lo}–{hi}") };
            writeln!(out, "| `{name}` | {fam_name} | {:.2} | {at} | {:.0} | {:.3} | {largest:.2} | {ranks} |",
                least.r_eff, least.frobenius, least.r_eff / pf).unwrap();
        }
    }
    let flat = |k: &Kernel| k.sigma.iter().map(|s| (s - pf.sqrt()).abs()).fold(0.0, f64::max);
    let cubic = ((pf + 1.0).sqrt() + (pf - 3.0) / 2.0 * (2.0 * pf).sqrt()).powi(2) / (pf - 1.0).powi(2);
    let rank = |k: &Kernel| k.rank as f64;
    let r_eff = |k: &Kernel| k.r_eff;
    let checks = [
        ("rank_taskKernel_separable: ψ_r(a + b), ψ_r(a − b), ψ_r(a² + b²) have rank 1",
            (0..2).chain([3]).map(|t| deviation(ks, t, 0, rank, 1.0)).fold(0.0, f64::max)),
        ("isFlat_taskKernel_coupled: every σ of ψ_r(a b), ψ_r(a² + a b + b²), ψ_r(a³ + a b) is √p",
            [2, 4, 5].iter().map(|&t| deviation(ks, t, 0, flat, 0.0)).fold(0.0, f64::max)),
        ("effectiveRank_taskKernel_add: r_eff χ(a + b) = p − 1", deviation(ks, 0, 1, r_eff, pf - 1.0)),
        ("rank_taskKernel_mul_mulChar: χ(a b) has rank 1", deviation(ks, 2, 1, rank, 1.0)),
        ("rank_cubicKernelMulChar: χ(a³ + a b) has rank (p − 1)/2", deviation(ks, 5, 1, rank, (pf - 1.0) / 2.0)),
        ("effectiveRank_cubicKernelMulChar: r_eff χ(a³ + a b) = (√(p+1) + (p−3)/2 √(2p))² / (p−1)²",
            deviation(ks, 5, 1, r_eff, cubic)),
    ];
    writeln!(out, "\nLargest deviation from the closed forms proved in Lean:\n").unwrap();
    for (what, dev) in checks {
        writeln!(out, "- {what}: {dev:.1e}").unwrap();
    }
    out
}

fn main() {
    let primes: Vec<usize> = std::env::args().skip(1).map(|s| s.parse().expect("a prime")).collect();
    for p in if primes.is_empty() { vec![97] } else { primes } {
        let ks = kernels(p);
        let dir = format!("runs/p{p}");
        std::fs::create_dir_all(&dir).unwrap();
        let mut csv = String::from("task,readout,index,rank,r_eff\n");
        for k in &ks {
            writeln!(csv, "{},{},{},{},{:.6}", TASKS[k.task].0, FAMILIES[k.family], k.index, k.rank, k.r_eff).unwrap();
        }
        std::fs::write(format!("{dir}/readouts.csv"), csv).unwrap();
        let summary = report(p, &ks);
        std::fs::write(format!("{dir}/summary.md"), &summary).unwrap();
        println!("{summary}");
    }
}
