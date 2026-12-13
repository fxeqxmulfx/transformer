//! Row 0 and candidate 0, which the clock leaves out: the remark on row 0 of the Field Notes article
//! “Capri-Micro divides with Dirichlet clocks”. The score `z_q = ⟨x, r_q⟩` of
//! `x = r_a + J r_b + g Σ_l w_l`, `w_l = RMSNorm(Down_l · SiLU(Up_l · x))`, is the sum of three
//! terms: the a term `⟨r_a, r_q⟩`, the b term `⟨J r_b, r_q⟩` and the block term `g Σ_l ⟨w_l, r_q⟩`.
//! Over every cell `b ≠ 0` of a checkpoint it reads:
//! - row 0, whose answer is 0: the smallest margin, and the mean over `b` of the lead of candidate
//!   0 over the cell's strongest rival in each term;
//! - the identity vote: over the cells with `a ≠ 0` and `b ≠ 1`, the mean of
//!   `s(a) − mean_{q≠0} s(q)` in each term `s`;
//! - the axis: `|m|² / width` for the mean `m` of the nonzero rows `r_q`, their mean pairwise
//!   cosine, and `cos(r_0, m)`;
//! - the circle: the share of `r_0`'s power in the span of `C_k = Σ_q cos(2πk·log q/96) r_q` and
//!   `S_k = Σ_q sin(2πk·log q/96) r_q` over the frequencies `k ≥ 1` that carry at least 5% of the
//!   nonzero rows' power without the constant, and the dimension of that span, whose share for a
//!   random direction is `dimension / width` on average;
//! - the other rows: the smallest `z_answer − z_0`, and the number of cells where 0 is the
//!   strongest rival.

use crate::data::P;
use crate::model::{self, Shape};
use crate::spectrum::discrete_log;

const N: usize = P - 1;

/// What `read` finds on one checkpoint; the terms are ordered a, b, block.
pub struct RowZero {
    pub margin: f64,
    pub lead: [f64; 3],
    pub vote: [f64; 3],
    pub axis: f64,
    pub cosine: f64,
    pub zero_cos: f64,
    pub frequencies: Vec<usize>,
    pub dimension: usize,
    pub share: f64,
    pub below: f64,
    pub zero_rival: usize,
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(x, y)| x * y).sum()
}

/// The a, b and block terms of the scores of `a / b`, each over the 97 candidates; `rows` are the
/// normalized embeddings.
pub fn terms(w: &[f64], shape: Shape, rows: &[Vec<f64>], a: usize, b: usize) -> [Vec<f64>; 3] {
    let width = shape.width;
    let (_, blocks) = model::blocks(w, shape, a as u32, b as u32);
    let rb = &rows[b];
    let turned: Vec<f64> = (0..width).map(|c| if c % 2 == 0 { -rb[c + 1] } else { rb[c - 1] }).collect();
    let mut write = vec![0.0; width];
    for block in &blocks {
        write.iter_mut().zip(&block.raw).for_each(|(x, v)| *x += shape.gain() * v / block.scale);
    }
    [&rows[a], &turned, &write].map(|v| rows.iter().map(|r| dot(v, r)).collect())
}

/// The share of `v`'s power in the span of `vectors`, and the dimension of the span. A vector adds a
/// direction when what is left of it after the earlier ones exceeds `10⁻⁹` times the longest of
/// `vectors`: rounding noise in a vector that is 0 in exact arithmetic adds none.
fn span_share(vectors: &[Vec<f64>], v: &[f64]) -> (f64, usize) {
    let scale = vectors.iter().map(|u| dot(u, u).sqrt()).fold(0.0, f64::max);
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for u in vectors {
        let mut r = u.clone();
        for e in &basis {
            let c = dot(&r, e);
            r.iter_mut().zip(e).for_each(|(x, y)| *x -= c * y);
        }
        let norm = dot(&r, &r).sqrt();
        if norm > 1e-9 * scale {
            basis.push(r.iter().map(|x| x / norm).collect());
        }
    }
    (basis.iter().map(|e| dot(v, e).powi(2)).sum::<f64>() / dot(v, v), basis.len())
}

/// The circle of the nonzero rows `rows[1..]`: the frequencies `k ≥ 1` that carry at least 5% of
/// their power without the constant, the dimension of the span of those frequencies' waves, and
/// `rows[0]`'s share of power in it. Frequency 48 has only the wave `C_48`: its sine is
/// `sin(π · log q) = 0` for every `q`.
fn circle(rows: &[Vec<f64>]) -> (Vec<usize>, usize, f64) {
    let width = rows[0].len();
    let (_, log) = discrete_log();
    let wave = |k: usize, f: fn(f64) -> f64| -> Vec<f64> {
        let mut v = vec![0.0; width];
        for q in 1..P {
            let c = f(std::f64::consts::TAU * (k * log[q]) as f64 / N as f64);
            v.iter_mut().zip(&rows[q]).for_each(|(x, r)| *x += c * r);
        }
        v
    };
    let waves: Vec<Vec<Vec<f64>>> = (1..=N / 2)
        .map(|k| if k == N / 2 { vec![wave(k, f64::cos)] } else { vec![wave(k, f64::cos), wave(k, f64::sin)] })
        .collect();
    let power: Vec<f64> = (1..=N / 2)
        .map(|k| (if k == N / 2 { 1.0 } else { 2.0 }) * waves[k - 1].iter().map(|v| dot(v, v)).sum::<f64>())
        .collect();
    let total: f64 = power.iter().sum();
    let frequencies: Vec<usize> = (1..=N / 2).filter(|&k| power[k - 1] >= 0.05 * total).collect();
    let vectors: Vec<Vec<f64>> = frequencies.iter().flat_map(|&k| waves[k - 1].clone()).collect();
    let (share, dimension) = span_share(&vectors, &rows[0]);
    (frequencies, dimension, share)
}

/// Row 0, the identity vote, the axis, the circle and candidate 0 on the other rows, in binary64.
pub fn read(params: &[f32], shape: Shape) -> RowZero {
    let w: Vec<f64> = params.iter().copied().map(f64::from).collect();
    let width = shape.width;
    let rows: Vec<Vec<f64>> = (0..P).map(|q| model::rms_norm(&w[q * width..(q + 1) * width])).collect();
    let inverse: Vec<usize> = (0..P).map(|b| (1..P).find(|i| b * i % P == 1).unwrap_or(0)).collect();
    let (mut margin, mut lead, mut vote, mut votes) = (f64::INFINITY, [0.0; 3], [0.0; 3], 0usize);
    let (mut below, mut zero_rival) = (f64::INFINITY, 0);
    for a in 0..P {
        for (b, inverse) in inverse.iter().enumerate().skip(1) {
            let t = terms(&w, shape, &rows, a, b);
            let z: Vec<f64> = (0..P).map(|q| t.iter().map(|s| s[q]).sum()).collect();
            let label = a * inverse % P;
            let rival = (0..P).filter(|&q| q != label).max_by(|&x, &y| z[x].total_cmp(&z[y])).unwrap();
            if a == 0 {
                margin = margin.min(z[0] - z[rival]);
                for (l, s) in lead.iter_mut().zip(&t) {
                    *l += (s[0] - s[rival]) / N as f64;
                }
                continue;
            }
            below = below.min(z[label] - z[0]);
            zero_rival += usize::from(rival == 0);
            if b != 1 {
                for (v, s) in vote.iter_mut().zip(&t) {
                    *v += s[a] - s[1..].iter().sum::<f64>() / N as f64;
                }
                votes += 1;
            }
        }
    }
    vote.iter_mut().for_each(|v| *v /= votes as f64);
    let mean: Vec<f64> = (0..width).map(|c| rows[1..].iter().map(|r| r[c]).sum::<f64>() / N as f64).collect();
    let cos = |x: &[f64], y: &[f64]| dot(x, y) / (dot(x, x) * dot(y, y)).sqrt();
    let pairs: f64 = (1..P)
        .flat_map(|p| (1..P).filter(move |&q| q != p).map(move |q| (p, q)))
        .map(|(p, q)| cos(&rows[p], &rows[q]))
        .sum();
    let (frequencies, dimension, share) = circle(&rows);
    RowZero {
        margin,
        lead,
        vote,
        axis: dot(&mean, &mean) / width as f64,
        cosine: pairs / (N * (N - 1)) as f64,
        zero_cos: cos(&rows[0], &mean),
        frequencies,
        dimension,
        share,
        below,
        zero_rival,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::initial;

    #[test]
    fn terms_add_up_to_the_scores() {
        let shape = Shape::new(16, 1, 16);
        let w: Vec<f64> = initial(3, 16, 1, 16).into_iter().map(f64::from).collect();
        let rows: Vec<Vec<f64>> = (0..P).map(|q| model::rms_norm(&w[q * 16..(q + 1) * 16])).collect();
        for (a, b) in [(0, 1), (5, 7), (68, 52), (96, 96)] {
            let t = terms(&w, shape, &rows, a, b);
            let z = model::logits(&w, shape, a as u32, b as u32);
            for q in 0..P {
                assert!((t[0][q] + t[1][q] + t[2][q] - z[q]).abs() < 1e-12, "{a}/{b} at {q}");
            }
        }
    }

    #[test]
    fn a_span_holds_its_own_vectors_and_misses_their_complement() {
        let e = |i: usize| (0..4).map(|c| f64::from(u8::from(c == i))).collect::<Vec<f64>>();
        let vectors = [vec![1.0, 1.0, 0.0, 0.0], vec![2.0, 2.0, 0.0, 0.0], e(2)];
        assert_eq!(span_share(&vectors, &[3.0, 3.0, 4.0, 0.0]), (1.0, 2));
        assert_eq!(span_share(&vectors, &e(3)).0, 0.0);
    }

    /// Rows on frequencies 3 and 48 of the logarithm, plus a little noise: frequency 48 has one wave,
    /// so the span has dimension 3, not 4, though its sine wave is rounding noise, not exactly 0.
    #[test]
    fn frequency_48_adds_one_direction() {
        let (_, log) = discrete_log();
        let noise = initial(5, 8, 1, 8);
        let rows: Vec<Vec<f64>> = (0..P)
            .map(|q| {
                let t = std::f64::consts::TAU * log[q] as f64 / N as f64;
                let tone = if q == 0 { [0.0; 3] } else { [(3.0 * t).cos(), (3.0 * t).sin(), (48.0 * t).cos()] };
                (0..8).map(|c| tone.get(c).copied().unwrap_or(0.0) + 0.01 * f64::from(noise[q * 8 + c])).collect()
            })
            .collect();
        let (frequencies, dimension, share) = circle(&rows);
        assert_eq!(frequencies, vec![3, 48]);
        assert_eq!(dimension, 2 * frequencies.len() - 1);
        let first3: f64 = rows[0][..3].iter().map(|x| x * x).sum::<f64>() / dot(&rows[0], &rows[0]);
        assert!((share - first3).abs() < 1e-3, "{share} {first3}");
    }

    /// Seed 11's stop checkpoint in `runs/hold`, when it is there: its main frequencies include 48,
    /// whose single wave makes the span `2 · 9 − 1 = 17`-dimensional, and `r_0` has 13.0% of its
    /// power in it.
    #[test]
    #[ignore]
    fn seed_11_circle_counts_48_once() {
        let dir = "runs/hold/ckpt/w128-d1-h128-s11-0.001_0_1e-8/e008064.bin";
        let params = crate::engine::State::load(std::path::Path::new(dir)).unwrap().params;
        let w: Vec<f64> = params.iter().copied().map(f64::from).collect();
        let rows: Vec<Vec<f64>> = (0..P).map(|q| model::rms_norm(&w[q * 128..(q + 1) * 128])).collect();
        let (frequencies, dimension, share) = circle(&rows);
        assert!(frequencies.contains(&48));
        assert_eq!(dimension, 2 * frequencies.len() - 1);
        assert_eq!(dimension, 17);
        assert!((share - 0.130).abs() < 5e-4, "{share}");
    }

    /// The stop checkpoint of seed 11 in `runs/hold`, when it is there: its weakest held-out cell
    /// (68, 52) keeps the margin 0.5681 that the figures report.
    #[test]
    #[ignore]
    fn seed_11_keeps_its_weakest_margin() {
        let shape = Shape::new(128, 1, 128);
        let dir = "runs/hold/ckpt/w128-d1-h128-s11-0.001_0_1e-8/e008064.bin";
        let params = crate::engine::State::load(std::path::Path::new(dir)).unwrap().params;
        let w: Vec<f64> = params.iter().copied().map(f64::from).collect();
        let rows: Vec<Vec<f64>> = (0..P).map(|q| model::rms_norm(&w[q * 128..(q + 1) * 128])).collect();
        let t = terms(&w, shape, &rows, 68, 52);
        let z: Vec<f64> = (0..P).map(|q| t.iter().map(|s| s[q]).sum()).collect();
        let label = (1..P).find(|&q| q * 52 % P == 68).unwrap();
        let rival = (0..P).filter(|&q| q != label).map(|q| z[q]).fold(f64::NEG_INFINITY, f64::max);
        assert_eq!(label, 61);
        assert!((z[label] - rival - 0.5681).abs() < 5e-5, "{}", z[label] - rival);
    }
}
