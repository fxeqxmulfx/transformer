//! S9 of `task.md`: the hidden units read through products of characters. On the units
//! `a, b ≠ 0` a unit's signal `u(a, b)` is a function on `(ℤ/97)^× × (ℤ/97)^×`. With `g` the
//! least primitive root, `i = log_g a` and `j = log_g b`, its Fourier transform
//!
//! ```text
//! F(k₁, k₂) = 96⁻² Σ_{i,j} u(g^i, g^j) e^{−2πi (k₁ i + k₂ j)/96}
//! ```
//!
//! gives its power `|F(k₁, k₂)|²` on the product `χ_{k₁}(a) χ_{k₂}(b)`; the powers sum to the mean
//! of `u²`. A product without the constant `(0, 0)` falls in one of five classes:
//! - `a` alone (`k₂ = 0`);
//! - `b` alone (`k₁ = 0`);
//! - the quotient (`k₁ + k₂ ≡ 0`), a function of `a / b`, which the task needs;
//! - the product (`k₁ = k₂`), a function of `a b`;
//! - the rest.
//!
//! `χ_48` is real, so `(48, 48)` counts as a quotient. As a control the same signal on all
//! `97 × 97` cells is read through additive characters `ψ_{r₁}(a) ψ_{r₂}(b)`.

use crate::data::P;
use crate::model::{self, Shape};
use crate::spectrum::{discrete_log, readout_geometry};

/// The order of the unit group.
const N: usize = P - 1;

/// What one power spectrum says, in shares of the power without the constant.
#[derive(Clone, Debug)]
pub struct Reading {
    /// The power without the constant: the variance of the signal over the units.
    pub power: f64,
    /// The power of the constant, the squared mean.
    pub dc: f64,
    /// The share of each class: a, b, quotient, product, other.
    pub classes: [f64; 5],
    /// The share of the products whose two frequencies, folded to `k ≤ 48`, are key or 0.
    pub key: f64,
    /// The share of the 8 strongest products, through multiplicative and through additive characters.
    pub top8: f64,
    pub add_top8: f64,
    /// The strongest product `(k₁, k₂)`.
    pub top: (usize, usize),
}

/// `|F|²` of a real `n × n` grid, row after row, with `F(k₁, k₂) = n⁻² Σ x_{ij} e^{−2πi(k₁ i + k₂ j)/n}`.
pub fn power2(grid: &[f64], n: usize) -> Vec<f64> {
    let tw: Vec<(f64, f64)> = (0..n)
        .map(|t| {
            let x = -std::f64::consts::TAU * t as f64 / n as f64;
            (x.cos(), x.sin())
        })
        .collect();
    // Along the rows: g[i][k₂] = Σ_j x_{ij} e^{−2πi k₂ j/n}.
    let mut g = vec![(0.0, 0.0); n * n];
    for i in 0..n {
        for k in 0..n {
            let (mut s, mut t) = ((0.0, 0.0), 0);
            for x in &grid[i * n..(i + 1) * n] {
                s = (s.0 + x * tw[t].0, s.1 + x * tw[t].1);
                t += k;
                if t >= n {
                    t -= n;
                }
            }
            g[i * n + k] = s;
        }
    }
    // Along the columns, k₁ after k₁.
    let scale = ((n * n) as f64).powi(2);
    let mut power = vec![0.0; n * n];
    let mut acc = vec![(0.0, 0.0); n];
    for k1 in 0..n {
        acc.fill((0.0, 0.0));
        let mut t = 0;
        for i in 0..n {
            let z = tw[t];
            for (s, x) in acc.iter_mut().zip(&g[i * n..(i + 1) * n]) {
                *s = (s.0 + x.0 * z.0 - x.1 * z.1, s.1 + x.0 * z.1 + x.1 * z.0);
            }
            t += k1;
            if t >= n {
                t -= n;
            }
        }
        for (k2, s) in acc.iter().enumerate() {
            power[k1 * n + k2] = (s.0 * s.0 + s.1 * s.1) / scale;
        }
    }
    power
}

/// A frequency folded to `0..=48`.
pub fn fold(k: usize) -> usize {
    k.min(N - k)
}

/// A frequency as a signed number, `−47..=48`.
fn signed(k: usize) -> i64 {
    if k > N / 2 { k as i64 - N as i64 } else { k as i64 }
}

fn class(k1: usize, k2: usize) -> usize {
    match (k1, k2) {
        (_, 0) => 0,
        (0, _) => 1,
        _ if (k1 + k2).is_multiple_of(N) => 2,
        _ if k1 == k2 => 3,
        _ => 4,
    }
}

/// The two power spectra of a signal on the `97 × 97` cells, `grid[a · 97 + b]`: through
/// multiplicative characters on the units, at `k₁ · 96 + k₂`, and through additive ones on all
/// cells, at `r₁ · 97 + r₂`.
pub fn spectra(grid: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let (_, log) = discrete_log();
    let mut by_log = vec![0; N];
    for q in 1..P {
        by_log[log[q]] = q;
    }
    let units: Vec<f64> = (0..N * N).map(|c| grid[by_log[c / N] * P + by_log[c % N]]).collect();
    (power2(&units, N), power2(grid, P))
}

fn top8(power: &[f64]) -> f64 {
    let mut v = power[1..].to_vec();
    v.sort_by(|x, y| y.total_cmp(x));
    v[..8].iter().sum::<f64>() / v.iter().sum::<f64>()
}

/// Reads the spectra of `spectra`, with `key` the key frequencies folded to `1..=48`.
pub fn read(mul: &[f64], add: &[f64], key: &[usize]) -> Reading {
    let power = mul.iter().sum::<f64>() - mul[0];
    let in_key = |k: usize| k == 0 || key.contains(&fold(k));
    let (mut classes, mut key_power) = ([0.0; 5], 0.0);
    for k1 in 0..N {
        for k2 in 0..N {
            if (k1, k2) == (0, 0) {
                continue;
            }
            let p = mul[k1 * N + k2];
            classes[class(k1, k2)] += p;
            if in_key(k1) && in_key(k2) {
                key_power += p;
            }
        }
    }
    let top = (1..N * N).max_by(|&i, &j| mul[i].total_cmp(&mul[j])).unwrap();
    Reading {
        power,
        dc: mul[0],
        classes: classes.map(|c| c / power),
        key: key_power / power,
        top8: top8(mul),
        add_top8: top8(add),
        top: (top / N, top % N),
    }
}

/// The 4 multiplicative frequencies `k ≤ 48` that carry most of the normalized table's power.
pub fn key_frequencies(table: &[f64], width: usize) -> Vec<usize> {
    let (_, p) = readout_geometry(table, width);
    let folded = |k: usize| if k == N / 2 { p[k] } else { p[k] + p[N - k] };
    let mut order: Vec<usize> = (1..=N / 2).collect();
    order.sort_by(|&i, &j| folded(j).total_cmp(&folded(i)));
    order.truncate(4);
    order
}

/// Every signal of the model on the `97 × 97` cells, `grid[a · 97 + b]`: block, kind and index of
/// each pre-activation (`pre`), its SiLU (`act`) and each channel of the normalized write (`write`).
pub fn signals(w: &[f64], shape: Shape) -> Vec<(usize, &'static str, usize, Vec<f64>)> {
    let traces: Vec<_> = (0..P * P).map(|c| model::trace(w, shape, (c / P) as u32, (c % P) as u32)).collect();
    let mut out = Vec::new();
    for l in 0..shape.depth {
        for k in 0..shape.hidden {
            out.push((l, "pre", k, traces.iter().map(|t| t[l].0[k]).collect()));
        }
        for k in 0..shape.hidden {
            out.push((l, "act", k, traces.iter().map(|t| model::silu(t[l].0[k])).collect()));
        }
        for c in 0..shape.width {
            out.push((l, "write", c, traces.iter().map(|t| t[l].1[c]).collect()));
        }
    }
    out
}

pub const HEADER: &str = "epoch,block,signal,unit,key,power,dc,a,b,quotient,product,other,key_share,top8,add_top8,top";

fn row(epoch: usize, l: usize, kind: &str, unit: &str, key: &str, r: &Reading) -> String {
    let c = r.classes;
    format!(
        "{epoch},{l},{kind},{unit},{key},{:.4e},{:.4e},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{}:{}",
        r.power,
        r.dc,
        c[0],
        c[1],
        c[2],
        c[3],
        c[4],
        r.key,
        r.top8,
        r.add_top8,
        signed(r.top.0),
        signed(r.top.1)
    )
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// The rows of `HEADER` for one checkpoint: each signal, then each block and kind as a whole
/// (`unit` = `all`, read from the summed spectra), and one summary line per block and kind.
pub fn checkpoint(epoch: usize, params: &[f32], shape: Shape) -> (Vec<String>, Vec<String>) {
    let w: Vec<f64> = params.iter().copied().map(f64::from).collect();
    let key = key_frequencies(&crate::probe::normalized_table(params, shape.width), shape.width);
    let key_text = key.iter().map(usize::to_string).collect::<Vec<_>>().join(" ");
    let (mut rows, mut summary) = (Vec::new(), Vec::new());
    let signals = signals(&w, shape);
    for l in 0..shape.depth {
        for kind in ["pre", "act", "write"] {
            let (mut mul_sum, mut add_sum, mut unit_top8, mut unit_add) =
                (vec![0.0; N * N], vec![0.0; P * P], vec![], vec![]);
            for (_, _, k, grid) in signals.iter().filter(|s| s.0 == l && s.1 == kind) {
                let (mul, add) = spectra(grid);
                let r = read(&mul, &add, &key);
                rows.push(row(epoch, l, kind, &k.to_string(), &key_text, &r));
                mul_sum.iter_mut().zip(&mul).for_each(|(s, x)| *s += x);
                add_sum.iter_mut().zip(&add).for_each(|(s, x)| *s += x);
                unit_top8.push(r.top8);
                unit_add.push(r.add_top8);
            }
            let r = read(&mul_sum, &add_sum, &key);
            rows.push(row(epoch, l, kind, "all", &key_text, &r));
            let c = r.classes;
            summary.push(format!(
                "e{epoch} block {l} {kind:5} key [{key_text}]: a {:.3} b {:.3} quot {:.3} prod {:.3} other {:.3} \
                 | key {:.3} | unit top8 {:.3} (additive {:.3}) | top {}:{}",
                c[0],
                c[1],
                c[2],
                c[3],
                c[4],
                r.key,
                median(unit_top8),
                median(unit_add),
                signed(r.top.0),
                signed(r.top.1)
            ));
        }
    }
    (rows, summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    fn reading(u: impl Fn(usize, usize) -> f64, key: &[usize]) -> Reading {
        let grid: Vec<f64> = (0..P * P).map(|c| u(c / P, c % P)).collect();
        let (mul, add) = spectra(&grid);
        read(&mul, &add, key)
    }

    #[test]
    fn characters_land_in_their_class() {
        let (_, log) = discrete_log();
        let inverse = |b: usize| (1..P).find(|i| b * i % P == 1).unwrap();
        let chi = |k: usize, x: usize| (TAU * (k * log[x]) as f64 / N as f64).cos();
        let unit = |f: &dyn Fn(usize, usize) -> f64, a: usize, b: usize| if a * b == 0 { 0.0 } else { f(a, b) };
        let close = |x: f64, y: f64| (x - y).abs() < 1e-12;
        // Re χ_19(a / b), computed with the modular inverse, not the logarithm.
        let r = reading(|a, b| unit(&|a, b| chi(19, a * inverse(b) % P), a, b), &[19]);
        assert!(close(r.classes[2], 1.0) && close(r.key, 1.0) && close(r.top8, 1.0), "{r:?}");
        assert!(fold(r.top.0) == 19 && (r.top.0 + r.top.1) % N == 0, "{r:?}");
        // Re χ_7(a b) is a product, off the key.
        let r = reading(|a, b| unit(&|a, b| chi(7, a * b % P), a, b), &[19]);
        assert!(close(r.classes[3], 1.0) && close(r.key, 0.0), "{r:?}");
        // 3 + Re χ_5(a): the constant apart, all in `a`; the powers sum to the mean square.
        let r = reading(|a, b| unit(&|a, _| 3.0 + chi(5, a), a, b), &[]);
        assert!(close(r.classes[0], 1.0) && close(r.dc, 9.0) && close(r.power, 0.5), "{r:?}");
        // Re ψ_3(a − b) is one additive pair and spreads over the multiplicative products.
        let r = reading(|a, b| (TAU * (3 * ((a + P - b) % P)) as f64 / P as f64).cos(), &[]);
        assert!(close(r.add_top8, 1.0) && r.top8 < 0.05, "{r:?}");
    }

    #[test]
    fn first_block_preactivations_are_sums() {
        // `Up₀ · x₀ = Up₀ r_a + Up₀ J r_b`, so block 0's pre-activations hold no product of two
        // nonzero frequencies; block 1's do.
        let shape = Shape { width: 8, depth: 2, hidden: 4 };
        let w: Vec<f64> = crate::data::initial(3, 8, 2, 4).into_iter().map(f64::from).collect();
        for (l, kind, _, grid) in signals(&w, shape).iter().filter(|s| s.1 == "pre") {
            let (mul, add) = spectra(grid);
            let r = read(&mul, &add, &[]);
            let mixed = r.classes[2] + r.classes[3] + r.classes[4];
            assert!(if *l == 0 { mixed < 1e-20 } else { mixed > 1e-6 }, "block {l} {kind}: {r:?}");
        }
    }
}
