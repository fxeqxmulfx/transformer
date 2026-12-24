//! S14 of `task.md`: are the hidden units the max-margin neurons of Morwani et al. (arXiv
//! 2311.07568, Theorem `thm:cyclic` of §4)? For one hidden layer `(u_a + v_b)² w` trained on the
//! whole table of a cyclic group, every network of maximal `L_{2,3}` margin has neurons with one
//! frequency `ζ`, `u = cos(θ_u + 2πζ a/p)` and likewise `v`, `w`, phases `θ_u + θ_v = θ_w`, and
//! uses every frequency. On the units, `a / b` is subtraction in `ℤ/96` through the discrete log,
//! so the frequencies are the Dirichlet characters `χ_k`.
//!
//! Unit `k` of block 0 reads `Up_k · x₀ = u(a) + v(b)` with `u(a) = Up_k · r_a` and
//! `v(b) = Up_k · J r_b`, exactly (`first_block_preactivations_are_sums` of S9). Its write reaches
//! logit `q` through `w(q) = Down_k · r_q`, exactly at depth 1, where the logits are
//! `⟨x₀, r_q⟩ + (g/s) Σ_k SiLU(u(a) + v(b)) w(q)` with `s` the cell's RMSNorm scale. The quadratic
//! part of SiLU, `x²/4`, carries `u(a) v(b) w(q) / 2`; on `u = A cos(kα + φ_u)`, `v`, `w` alike
//! (`α = 2π log a/96`) its part in `a / (b q)` is `(ABC/8) cos(k(α − β − γ) + φ_u − φ_v − φ_w)`.
//! So a unit helps the label by `cos(φ_u − φ_v − φ_w)`, its alignment, read at the dominant
//! frequency of `u`. The signals are indexed by the discrete log, so their DFT over `ℤ/96` gives
//! their power on each `χ_k`; `k` and `96 − k` are folded.

use crate::data::P;
use crate::model::{self, Shape};
use crate::spectrum::discrete_log;
use std::f64::consts::TAU;

/// The order of the unit group.
const N: usize = P - 1;

/// One hidden unit read through characters, for `u`, `v` and `w` in that order.
#[derive(Clone, Debug)]
pub struct Neuron {
    /// `rms(u) · rms(v) · rms(w)`, the size of its trilinear term.
    pub strength: f64,
    /// The dominant folded frequency `1..=48`.
    pub k: [usize; 3],
    /// Its share of the power without the constant.
    pub conc: [f64; 3],
    /// The constant's share of the power.
    pub dc: [f64; 3],
    /// `cos(φ_u − φ_v − φ_w)` at the dominant frequency of `u`.
    pub align: f64,
}

/// `X(m) = Σ_t x_t e^{−2πi m t/96}` for `m = 0..96`, as `(re, im)`.
fn dft(x: &[f64]) -> Vec<(f64, f64)> {
    (0..N)
        .map(|m| {
            x.iter().enumerate().fold((0.0, 0.0), |s, (t, v)| {
                let angle = -TAU * ((m * t) % N) as f64 / N as f64;
                (s.0 + v * angle.cos(), s.1 + v * angle.sin())
            })
        })
        .collect()
}

/// The dominant folded frequency of `x`, its share of the power without the constant, the
/// constant's share, and the phase of `X(k)`.
fn dominant(x: &[f64]) -> (usize, f64, f64, f64) {
    let f = dft(x);
    let power = |m: usize| f[m].0 * f[m].0 + f[m].1 * f[m].1;
    let folded = |k: usize| if k == N / 2 { power(k) } else { power(k) + power(N - k) };
    let ac: f64 = (1..N).map(power).sum();
    let k = (1..=N / 2).max_by(|&x, &y| folded(x).total_cmp(&folded(y))).unwrap();
    let total = ac + power(0);
    (k, folded(k) / ac, power(0) / total, f[k].1.atan2(f[k].0))
}

/// Reads one unit from `u`, `v` and `w` indexed by the discrete log.
pub fn read(u: &[f64], v: &[f64], w: &[f64]) -> Neuron {
    let rms = |x: &[f64]| (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64).sqrt();
    let (ku, cu, du, pu) = dominant(u);
    let (kv, cv, dv, _) = dominant(v);
    let (kw, cw, dw, _) = dominant(w);
    // The phases at `ku`, whatever `v` and `w` peak at.
    let phase = |x: &[f64]| {
        let f = dft(x);
        f[ku].1.atan2(f[ku].0)
    };
    Neuron {
        strength: rms(u) * rms(v) * rms(w),
        k: [ku, kv, kw],
        conc: [cu, cv, cw],
        dc: [du, dv, dw],
        align: (pu - phase(v) - phase(w)).cos(),
    }
}

/// `u`, `v` and `w` of every unit of block 0, indexed by the discrete log of `a`, `b` and `q`.
pub fn signals(w: &[f64], shape: Shape) -> Vec<[Vec<f64>; 3]> {
    let Shape { width, hidden, .. } = shape;
    let (_, log) = discrete_log();
    let mut by_log = vec![0; N];
    for x in 1..P {
        by_log[log[x]] = x;
    }
    let row = |q: usize| model::rms_norm(&w[q * width..(q + 1) * width]);
    let turned =
        |r: &[f64]| -> Vec<f64> { (0..width).map(|c| if c % 2 == 0 { -r[c + 1] } else { r[c - 1] }).collect() };
    let rows: Vec<Vec<f64>> = by_log.iter().map(|&x| row(x)).collect();
    let (up, down) = (&w[shape.up(0)..], &w[shape.down(0)..]);
    (0..hidden)
        .map(|k| {
            let read_up = |r: &[f64]| (0..width).map(|j| r[j] * up[j * hidden + k]).sum::<f64>();
            let u = rows.iter().map(|r| read_up(r)).collect();
            let v = rows.iter().map(|r| read_up(&turned(r))).collect();
            let out = rows.iter().map(|r| (0..width).map(|j| down[k * width + j] * r[j]).sum()).collect();
            [u, v, out]
        })
        .collect()
}

pub const HEADER: &str = "epoch,unit,strength,k_u,k_v,k_w,conc_u,conc_v,conc_w,dc_u,dc_v,dc_w,align";

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// What a checkpoint's units have in common.
pub struct Summary {
    /// The median concentration of `u`, `v` and `w`.
    pub conc: [f64; 3],
    /// The share of strength in units whose three dominant frequencies agree.
    pub same_k: f64,
    /// The median alignment and its strength-weighted mean.
    pub align_median: f64,
    pub align_weighted: f64,
    /// The frequencies of `u` that carry at least 1% of the strength, with their shares, largest first.
    pub frequencies: Vec<(usize, f64)>,
}

/// The units of block 0 of a checkpoint, read through characters.
pub fn units(params: &[f32], shape: Shape) -> Vec<Neuron> {
    let w: Vec<f64> = params.iter().copied().map(f64::from).collect();
    signals(&w, shape).iter().map(|[u, v, o]| read(u, v, o)).collect()
}

pub fn summarize(units: &[Neuron]) -> Summary {
    let total: f64 = units.iter().map(|n| n.strength).sum();
    let agree: f64 = units.iter().filter(|n| n.k[0] == n.k[1] && n.k[1] == n.k[2]).map(|n| n.strength).sum();
    let mut by_k = vec![0.0; N / 2 + 1];
    for n in units {
        by_k[n.k[0]] += n.strength / total;
    }
    let mut frequencies: Vec<(usize, f64)> = (1..=N / 2).map(|k| (k, by_k[k])).filter(|&(_, s)| s >= 0.01).collect();
    frequencies.sort_by(|x, y| y.1.total_cmp(&x.1));
    let conc = |c: usize| median(units.iter().map(|n| n.conc[c]).collect());
    Summary {
        conc: [conc(0), conc(1), conc(2)],
        same_k: agree / total,
        align_median: median(units.iter().map(|n| n.align).collect()),
        align_weighted: units.iter().map(|n| n.strength * n.align).sum::<f64>() / total,
        frequencies,
    }
}

/// One CSV row per unit and a summary line (`Summary`).
pub fn checkpoint(epoch: usize, params: &[f32], shape: Shape) -> (Vec<String>, String) {
    let units = units(params, shape);
    let rows = units
        .iter()
        .enumerate()
        .map(|(i, n)| {
            format!(
                "{epoch},{i},{:.6e},{},{},{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4}",
                n.strength, n.k[0], n.k[1], n.k[2], n.conc[0], n.conc[1], n.conc[2], n.dc[0], n.dc[1], n.dc[2], n.align
            )
        })
        .collect();
    let s = summarize(&units);
    let list: Vec<String> = s.frequencies.iter().map(|(k, x)| format!("{k}:{x:.2}")).collect();
    let summary = format!(
        "e{epoch} conc u/v/w {:.3}/{:.3}/{:.3} | same k {:.3} | align median {:.3} weighted {:.3} \
         | {} frequencies ≥ 1%: {}",
        s.conc[0],
        s.conc[1],
        s.conc[2],
        s.same_k,
        s.align_median,
        s.align_weighted,
        s.frequencies.len(),
        list.join(" "),
    );
    (rows, summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data;

    #[test]
    fn single_frequencies_and_their_alignment_are_read() {
        let wave = |k: usize, a: f64, phase: f64| -> Vec<f64> {
            (0..N).map(|t| a * (TAU * (k * t) as f64 / N as f64 + phase).cos()).collect()
        };
        let n = read(&wave(5, 2.0, 0.3), &wave(5, 1.0, -0.4), &wave(5, 3.0, 0.7));
        assert_eq!(n.k, [5, 5, 5]);
        assert!(n.conc.iter().all(|&c| (c - 1.0).abs() < 1e-12), "{n:?}");
        assert!((n.align - 1.0).abs() < 1e-12, "{n:?}");
        // Frequency 91 is 5 with the phase reversed; the alignment is cos(0.3 − (−0.4) − 1.2).
        let n = read(&wave(5, 1.0, 0.3), &wave(91, 1.0, 0.4), &wave(5, 1.0, 1.2));
        assert_eq!(n.k, [5, 5, 5]);
        assert!((n.align - (0.3_f64 + 0.4 - 1.2).cos()).abs() < 1e-12, "{n:?}");
        // A constant shifts nothing but the constant's share.
        let shifted: Vec<f64> = wave(7, 1.0, 0.0).iter().map(|x| x + 1.0).collect();
        let n = read(&shifted, &wave(7, 1.0, 0.0), &wave(7, 1.0, 0.0));
        assert!((n.conc[0] - 1.0).abs() < 1e-12 && (n.dc[0] - 2.0 / 3.0).abs() < 1e-12, "{n:?}");
    }

    /// `u(a) + v(b)` is block 0's pre-activation, and at depth 1 the units' writes through `w` give
    /// the logits less `⟨x₀, r_q⟩`, both exactly.
    #[test]
    fn signals_rebuild_the_model() {
        let shape = Shape::new(12, 1, 16);
        let w: Vec<f64> = data::initial(11, 12, 1, 16).iter().map(|&x| f64::from(x)).collect();
        let (_, log) = discrete_log();
        let s = signals(&w, shape);
        let row = |q: usize| model::rms_norm(&w[q * 12..(q + 1) * 12]);
        for (a, b) in [(3, 5), (96, 1), (17, 40)] {
            let (x0, blocks) = model::blocks(&w, shape, a, b);
            let block = &blocks[0];
            let z = model::logits(&w, shape, a, b);
            for (k, [u, v, _]) in s.iter().enumerate() {
                let sum = u[log[a as usize]] + v[log[b as usize]];
                assert!((sum - block.pre[k]).abs() < 1e-12, "{sum} against {}", block.pre[k]);
            }
            for q in 1..P {
                let direct: f64 = row(q).iter().zip(&x0).map(|(r, x)| r * x).sum();
                let units: f64 = s.iter().zip(&block.pre).map(|([_, _, o], &p)| shape.activate(p) * o[log[q]]).sum();
                let rebuilt = direct + shape.gain() / block.scale * units;
                assert!((rebuilt - z[q]).abs() < 1e-12, "q {q}: {rebuilt} against {}", z[q]);
            }
        }
    }
}
