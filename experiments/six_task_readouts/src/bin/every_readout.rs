//! Lower bounds on the constant of a readout-free bound, for the six tasks of Xu (2026, §2.1).
//!
//! For a task `f` on `ℤ/p`, `C(f, p)` is the least `C` with
//! `|Σ_{a,b} ρ(f(a, b)) g(a) h(b)|² ≤ C ‖ρ‖² ‖g‖² ‖h‖²` for all `ρ, g, h : ℤ/p → ℂ` with `Σ h = 0`
//! (`review/flat_spectrum.md`, XS3). Each step below maximizes the left side over one of `ρ`, `g`,
//! `h` with the other two fixed, so the value never decreases, and every value reached is a lower
//! bound on `C(f, p)`.
//!
//! `cargo run --release --bin every_readout -- 31 61 97` writes `runs/every_readout/p<p>.md`.
use num_complex::Complex64 as C;
use rayon::prelude::*;
use six_task_readouts::TASKS;
use std::f64::consts::PI;
use std::fmt::Write as _;

const RANDOM_STARTS: u64 = 64;
/// Steps with `ρ` fixed before all three move, so a structured `ρ` keeps its shape at first.
const WARMUP: usize = 30;
const MAX_STEPS: usize = 3000;
/// A step that raises the value by less than this fraction ends the ascent.
const TOLERANCE: f64 = 1e-12;

/// `x / ‖x‖` and `‖x‖`.
fn normalize(x: &mut [C]) -> f64 {
    let n = x.iter().map(C::norm_sqr).sum::<f64>().sqrt();
    x.iter_mut().for_each(|v| *v /= n);
    n
}

/// A uniform point of `[−1/2, 1/2)²` per entry, from a 64-bit linear congruential generator.
fn random(p: usize, seed: u64) -> Vec<C> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = || {
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    (0..p).map(|_| C::new(next(), next())).collect()
}

/// The largest value of `|Σ ρ(f) g h|²` that the ascent from `ρ` reaches, with `‖ρ‖ = ‖g‖ = ‖h‖ = 1`.
fn ascend(table: &[usize], p: usize, mut rho: Vec<C>, seed: u64) -> f64 {
    normalize(&mut rho);
    let mut h = random(p, seed);
    let mean = h.iter().sum::<C>() / p as f64;
    h.iter_mut().for_each(|v| *v -= mean);
    normalize(&mut h);
    let mut g = vec![C::new(0.0, 0.0); p];
    let mut value = 0.0;
    for step in 0..MAX_STEPS {
        // g ← conj(Σ_b ρ(f(a, b)) h(b)), the best g for this ρ and h.
        for (a, ga) in g.iter_mut().enumerate() {
            *ga = (0..p).map(|b| rho[table[a * p + b]] * h[b]).sum::<C>().conj();
        }
        normalize(&mut g);
        // h ← the centered part of conj(Σ_a ρ(f(a, b)) g(a)), the best centered h.
        for (b, hb) in h.iter_mut().enumerate() {
            *hb = (0..p).map(|a| rho[table[a * p + b]] * g[a]).sum::<C>().conj();
        }
        let mean = h.iter().sum::<C>() / p as f64;
        h.iter_mut().for_each(|v| *v -= mean);
        let mut reached = normalize(&mut h);
        if step >= WARMUP {
            // ρ ← conj(G), G(c) = Σ_{f(a,b) = c} g(a) h(b), the best ρ for this g and h.
            let mut push = vec![C::new(0.0, 0.0); p];
            for a in 0..p {
                for b in 0..p {
                    push[table[a * p + b]] += g[a] * h[b];
                }
            }
            push.iter_mut().for_each(|v| *v = v.conj());
            reached = normalize(&mut push);
            rho = push;
        }
        let new = reached * reached;
        if step > WARMUP && new - value <= TOLERANCE * new {
            return new.max(value);
        }
        value = new;
    }
    value
}

struct Best {
    value: f64,
    start: String,
}

/// The best value over the structured starts (every `ψ_r`, every `χ^j`, every `[x = c]`) and
/// `RANDOM_STARTS` random ones.
fn best(task: usize, p: usize) -> Best {
    let f = TASKS[task].1;
    let table: Vec<usize> = (0..p * p).map(|i| f(i / p, i % p, p)).collect();
    let g = (2..p).find(|&g| (1..p - 1).all(|k| (0..k).fold(1, |x, _| x * g % p) != 1)).unwrap();
    let mut log = vec![0; p];
    let mut x = 1;
    for k in 0..p - 1 {
        log[x] = k;
        x = x * g % p;
    }
    let mut starts: Vec<(String, Vec<C>)> = Vec::new();
    for r in 1..p {
        let rho = (0..p).map(|x| C::from_polar(1.0, 2.0 * PI * ((r * x) % p) as f64 / p as f64));
        starts.push((format!("ψ_{r}"), rho.collect()));
    }
    for j in 1..p - 1 {
        let chi = |x: usize| {
            if x == 0 { C::new(0.0, 0.0) } else { C::from_polar(1.0, 2.0 * PI * ((j * log[x]) % (p - 1)) as f64 / (p - 1) as f64) }
        };
        starts.push((format!("χ^{j}"), (0..p).map(chi).collect()));
    }
    for c in 0..p {
        starts.push((format!("[x = {c}]"), (0..p).map(|x| C::new(if x == c { 1.0 } else { 0.0 }, 0.0)).collect()));
    }
    for s in 0..RANDOM_STARTS {
        starts.push((format!("random {s}"), random(p, 1_000_003 * (s + 1))));
    }
    starts
        .into_par_iter()
        .enumerate()
        .map(|(i, (start, rho))| Best { value: ascend(&table, p, rho, i as u64 + 7), start })
        .reduce(|| Best { value: 0.0, start: String::new() }, |x, y| if y.value > x.value { y } else { x })
}

fn main() {
    let primes: Vec<usize> = std::env::args().skip(1).map(|s| s.parse().expect("a prime")).collect();
    std::fs::create_dir_all("runs/every_readout").unwrap();
    for p in if primes.is_empty() { vec![31] } else { primes } {
        let pf = p as f64;
        let mut out = format!("# p = {p}\n\n");
        out += "| Task | Largest value found | Start | / √p | / p |\n| --- | ---: | --- | ---: | ---: |\n";
        let mut cubic = 0.0;
        for (task, (name, _)) in TASKS.iter().enumerate() {
            let b = best(task, p);
            if task == 5 {
                cubic = b.value;
            }
            writeln!(out, "| `{name}` | {:.3} | {} | {:.3} | {:.3} |", b.value, b.start, b.value / pf.sqrt(), b.value / pf).unwrap();
        }
        // `sum_norm_sq_sum_poly_add_mul_le` with `P = X³`: C(a³ + a b, p) ≤ 1 + √(2 (2p − 1)).
        let lean = 1.0 + (2.0 * (2.0 * pf - 1.0)).sqrt();
        writeln!(out, "\n`a³ + a b`: {cubic:.3} against the bound {lean:.3} proved in Lean (`sum_norm_sq_sum_poly_add_mul_le`).").unwrap();
        assert!(cubic <= lean * (1.0 + 1e-9), "a value above a proved bound");
        std::fs::write(format!("runs/every_readout/p{p}.md"), &out).unwrap();
        println!("{out}");
    }
}
