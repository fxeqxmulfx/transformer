//! S11 of `task.md`: where the rest of the logits (S10) comes from. The logits are exactly
//!
//! ```text
//! z(a, b, q) = ⟨x₀, r_q⟩ + g Σ_l ⟨v_l / s_l, r_q⟩,   x₀ = r_a + J r_b,
//! ```
//!
//! with `v_l = Down_l · SiLU(Up_l · x_l)` the raw write of block `l` and `s_l` its RMS. The rest is
//! linear, so it splits exactly between sources:
//! - `x₀`, a function of `(a, q)` plus one of `(b, q)`, which has no rest;
//! - in each block, the write at a fixed scale, `v_l / s̄_l` with `1/s̄_l` the mean of `1/s_l` over
//!   the units. It is split by the class of each channel's character products `χ_k1(a) χ_k2(b)`
//!   (S9): `ab` (`k₁ = 0` or `k₂ = 0`, no rest), quotient (`k₁ + k₂ ≡ 0`), product (`k₁ = k₂`) and
//!   other;
//! - in each block, the normalization's modulation `v_l (1/s_l − 1/s̄_l)`.
//!
//! Apart from that, the rest also splits between the readout's character part `r^χ_q` and its
//! residual `r^⊥_q`. The character part is the projection of the rows `r_q`, ordered by `log q`,
//! on the mean and on the characters the task part uses. Each source gets:
//! - its share `⟨R_s, R⟩/‖R‖²`; the shares sum to 1;
//! - its own power;
//! - its part of a chosen cell's margin.
//!
//! The 3D Fourier transform of the rest gives its power on each `χ_k1(a) χ_k2(b) χ_k3(q)`.

use crate::data::P;
use crate::decompose::Parts;
use crate::model::{self, Shape};
use crate::spectrum::discrete_log;
use std::f64::consts::TAU;

type C = (f64, f64);
const N: usize = P - 1;

fn twiddles(sign: f64) -> Vec<C> {
    (0..N)
        .map(|t| {
            let x = sign * TAU * t as f64 / N as f64;
            (x.cos(), x.sin())
        })
        .collect()
}

fn mul_add(s: &mut C, x: C, z: C) {
    s.0 += x.0 * z.0 - x.1 * z.1;
    s.1 += x.0 * z.1 + x.1 * z.0;
}

/// `X(k₁, k₂) = Σ_{i,j} x_{ij} e^{−2πi(k₁ i + k₂ j)/96}` of a real `96 × 96` grid.
fn dft2(grid: &[f64]) -> Vec<C> {
    let tw = twiddles(-1.0);
    let mut rows = vec![(0.0, 0.0); N * N];
    for i in 0..N {
        for k in 0..N {
            let (mut s, mut t) = ((0.0, 0.0), 0);
            for j in 0..N {
                mul_add(&mut s, (grid[i * N + j], 0.0), tw[t]);
                t = (t + k) % N;
            }
            rows[i * N + k] = s;
        }
    }
    let mut out = vec![(0.0, 0.0); N * N];
    for k1 in 0..N {
        let mut t = 0;
        for i in 0..N {
            let z = tw[t];
            for k2 in 0..N {
                mul_add(&mut out[k1 * N + k2], rows[i * N + k2], z);
            }
            t = (t + k1) % N;
        }
    }
    out
}

/// The real grid whose transform is `X` where `keep(k₁, k₂)` and 0 elsewhere.
fn filtered(spectrum: &[C], keep: impl Fn(usize, usize) -> bool) -> Vec<f64> {
    let tw = twiddles(1.0);
    let mut half = vec![(0.0, 0.0); N * N];
    for k1 in 0..N {
        for j in 0..N {
            let (mut s, mut t) = ((0.0, 0.0), 0);
            for k2 in 0..N {
                if keep(k1, k2) {
                    mul_add(&mut s, spectrum[k1 * N + k2], tw[t]);
                }
                t = (t + j) % N;
            }
            half[k1 * N + j] = s;
        }
    }
    let mut out = vec![0.0; N * N];
    for i in 0..N {
        let mut t = 0;
        for k1 in 0..N {
            let z = tw[t];
            for j in 0..N {
                let x = half[k1 * N + j];
                out[i * N + j] += x.0 * z.0 - x.1 * z.1;
            }
            t = (t + i) % N;
        }
    }
    out.iter_mut().for_each(|x| *x /= (N * N) as f64);
    out
}

/// The class of a product `χ_k1(a) χ_k2(b)`: 0 for `a` or `b` alone or the constant, 1 for the
/// quotient, 2 for the product, 3 for the rest.
fn class(k1: usize, k2: usize) -> usize {
    match (k1, k2) {
        (0, _) | (_, 0) => 0,
        _ if (k1 + k2).is_multiple_of(N) => 1,
        _ if k1 == k2 => 2,
        _ => 3,
    }
}

const CLASSES: [&str; 4] = ["ab", "quotient", "product", "other"];

/// A product `(k₁, k₂, k₃)`, signed, with its share of the power.
pub type Product = ((i64, i64, i64), f64);

/// The rest (S10) of a tensor on the units, `t[(i·96 + j)·96 + l]`, after each cell's mean over `q`
/// is taken out.
pub fn rest_of(t: &[f64]) -> Vec<f64> {
    let mut z = t.to_vec();
    for cell in z.chunks_mut(N) {
        let m = cell.iter().sum::<f64>() / N as f64;
        cell.iter_mut().for_each(|x| *x -= m);
    }
    let parts = Parts::of(&z);
    for i in 0..N {
        for j in 0..N {
            for l in 0..N {
                z[(i * N + j) * N + l] -= parts.at(i, j, l).iter().sum::<f64>();
            }
        }
    }
    z
}

/// `|T|²` of a real `96 × 96 × 96` tensor, normalized to sum to its mean square.
pub fn power3(t: &[f64]) -> Vec<f64> {
    let tw = twiddles(-1.0);
    let mut a = vec![(0.0, 0.0); N * N * N];
    for cell in 0..N * N {
        for k in 0..N {
            let (mut s, mut tt) = ((0.0, 0.0), 0);
            for l in 0..N {
                mul_add(&mut s, (t[cell * N + l], 0.0), tw[tt]);
                tt = (tt + k) % N;
            }
            a[cell * N + k] = s;
        }
    }
    // Along j, then along i: each pass sums N slices with one twiddle per slice.
    let mut b = vec![(0.0, 0.0); N * N * N];
    for i in 0..N {
        for k2 in 0..N {
            let mut tt = 0;
            for j in 0..N {
                let z = tw[tt];
                for k3 in 0..N {
                    mul_add(&mut b[(i * N + k2) * N + k3], a[(i * N + j) * N + k3], z);
                }
                tt = (tt + k2) % N;
            }
        }
    }
    a.fill((0.0, 0.0));
    for k1 in 0..N {
        let mut tt = 0;
        for i in 0..N {
            let z = tw[tt];
            for rest in 0..N * N {
                mul_add(&mut a[k1 * N * N + rest], b[i * N * N + rest], z);
            }
            tt = (tt + k1) % N;
        }
    }
    let scale = ((N * N * N) as f64).powi(2);
    a.iter().map(|x| (x.0 * x.0 + x.1 * x.1) / scale).collect()
}

/// One source of the rest.
pub struct Source {
    pub name: String,
    /// `⟨R_s, R⟩/‖R‖²` and `‖R_s‖²/‖R‖²`.
    pub share: f64,
    pub power: f64,
    /// `R_s` at the chosen cell's label less at its rival.
    pub cell: f64,
    /// The same for the rest's column-modulated clock and its other part (`Modulations`,
    /// `other_of`): the share `⟨X_s, X⟩/‖X‖²` and the part of the cell's margin.
    pub column_share: f64,
    pub other_share: f64,
    pub cell_column: f64,
    pub cell_other: f64,
}

/// The fields `x₀`, `v_l` (raw writes) and `s_l` of every unit cell, at `(i·96 + j)·width`.
struct Fields {
    x0: Vec<f64>,
    raw: Vec<Vec<f64>>,
    scale: Vec<Vec<f64>>,
}

fn fields(w: &[f64], shape: Shape) -> Fields {
    let (_, log) = discrete_log();
    let width = shape.width;
    let mut f = Fields {
        x0: vec![0.0; N * N * width],
        raw: vec![vec![0.0; N * N * width]; shape.depth],
        scale: vec![vec![0.0; N * N]; shape.depth],
    };
    for a in 1..P {
        for b in 1..P {
            let cell = log[a] * N + log[b];
            let (x0, blocks) = model::blocks(w, shape, a as u32, b as u32);
            f.x0[cell * width..(cell + 1) * width].copy_from_slice(&x0);
            for (l, block) in blocks.iter().enumerate() {
                f.raw[l][cell * width..(cell + 1) * width].copy_from_slice(&block.raw);
                f.scale[l][cell] = block.scale;
            }
        }
    }
    f
}

/// `T[(cell)·96 + l] = ⟨field(cell), readout_l⟩`, with `readout` the rows of the units by `log q`.
fn read_out(field: &[f64], readout: &[f64], width: usize) -> Vec<f64> {
    let mut t = vec![0.0; N * N * N];
    for cell in 0..N * N {
        let x = &field[cell * width..(cell + 1) * width];
        for l in 0..N {
            t[cell * N + l] = x.iter().zip(&readout[l * width..(l + 1) * width]).map(|(u, v)| u * v).sum();
        }
    }
    t
}

/// The readout rows of the units by `log q`, and their projection on the mean and on the
/// characters `keep` (folded to `1..=48`) and its residual.
fn readouts(w: &[f64], width: usize, keep: &[usize]) -> [Vec<f64>; 3] {
    let (_, log) = discrete_log();
    let mut by_log = vec![0; N];
    for q in 1..P {
        by_log[log[q]] = q;
    }
    let rows: Vec<f64> = (0..N).flat_map(|l| model::rms_norm(&w[by_log[l] * width..(by_log[l] + 1) * width])).collect();
    let fwd = twiddles(-1.0);
    let mut chi = vec![0.0; N * width];
    for c in 0..width {
        for k in (0..N).filter(|&k| k == 0 || keep.contains(&k.min(N - k))) {
            let mut s = (0.0, 0.0);
            for l in 0..N {
                mul_add(&mut s, (rows[l * width + c], 0.0), fwd[k * l % N]);
            }
            for l in 0..N {
                // + (s / N) e^{2πi k l/N}, real part.
                let z = fwd[(N - k * l % N) % N];
                chi[l * width + c] += (s.0 * z.0 - s.1 * z.1) / N as f64;
            }
        }
    }
    let perp = rows.iter().zip(&chi).map(|(r, x)| r - x).collect();
    [rows, chi, perp]
}

/// What `sources` finds for one checkpoint.
pub struct Report {
    pub sources: Vec<Source>,
    /// The rest's mean square, and the rest itself.
    pub mean_square: f64,
    pub rest: Vec<f64>,
    /// The largest gap between the sum of the block sources' rests and the rest.
    pub gap: f64,
    /// The task part `f(d)` (S10).
    pub task: Vec<f64>,
}

/// The rest of a checkpoint's logits split between its sources. `cell` is `(a, b, rival)`.
pub fn sources(w: &[f64], shape: Shape, cell: Option<(usize, usize, usize)>) -> Report {
    let (_, log) = discrete_log();
    let width = shape.width;
    let g = shape.gain();
    let f = fields(w, shape);
    let mut x_d = f.x0.clone();
    for l in 0..shape.depth {
        for cell in 0..N * N {
            for c in 0..width {
                x_d[cell * width + c] += g * f.raw[l][cell * width + c] / f.scale[l][cell];
            }
        }
    }
    let [rows, _, _] = readouts(w, width, &[]);
    let total = rest_of(&read_out(&x_d, &rows, width));
    let norm = total.iter().map(|x| x * x).sum::<f64>();
    // The characters the task part uses: amplitude ≥ 5% of the largest.
    let z = {
        let mut z = read_out(&x_d, &rows, width);
        for cell in z.chunks_mut(N) {
            let m = cell.iter().sum::<f64>() / N as f64;
            cell.iter_mut().for_each(|x| *x -= m);
        }
        z
    };
    let parts = Parts::of(&z);
    let amplitudes = parts.amplitudes();
    let top = amplitudes.iter().map(|a| a.0).fold(0.0, f64::max);
    let keep: Vec<usize> = (1..=N / 2).filter(|&k| amplitudes[k - 1].0 >= 0.05 * top).collect();
    let at = cell.map(|(a, b, rival)| {
        let label = a * (1..P).find(|i| b * i % P == 1).unwrap() % P;
        ((log[a] * N + log[b]) * N + log[label], (log[a] * N + log[b]) * N + log[rival])
    });
    let mut out = Vec::new();
    let mut sum = vec![0.0; total.len()];
    let modulations = Modulations::of(&total);
    let other = other_of(&total, &modulations);
    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(u, v)| u * v).sum::<f64>();
    let (column_norm, other_norm) = (dot(&modulations.column, &modulations.column), dot(&other, &other));
    let offset = cell.map(|(a, b, rival)| {
        let label = a * (1..P).find(|i| b * i % P == 1).unwrap() % P;
        (log[a], log[b], (log[label] + N - log[rival]) % N)
    });
    let mut push = |name: String, tensor: Vec<f64>, add: bool| {
        let r = rest_of(&tensor);
        let m = Modulations::of(&r);
        let o = other_of(&r, &m);
        let share = dot(&r, &total) / norm;
        let power = dot(&r, &r) / norm;
        let cell = at.map_or(0.0, |(x, y)| r[x] - r[y]);
        let (cell_column, cell_other) = match (at, offset) {
            (Some((x, y)), Some((i, j, d))) => (m.at(i, j, d)[0], o[x] - o[y]),
            _ => (0.0, 0.0),
        };
        if add {
            sum.iter_mut().zip(&r).for_each(|(s, x)| *s += x);
        }
        out.push(Source {
            name,
            share,
            power,
            cell,
            column_share: dot(&m.column, &modulations.column) / column_norm,
            other_share: dot(&o, &other) / other_norm,
            cell_column,
            cell_other,
        });
    };
    push("x0".into(), read_out(&f.x0, &rows, width), true);
    for l in 0..shape.depth {
        let inverse_mean = f.scale[l].iter().map(|s| 1.0 / s).sum::<f64>() / (N * N) as f64;
        let mut classes = vec![vec![0.0; N * N * width]; CLASSES.len()];
        for c in 0..width {
            let grid: Vec<f64> = (0..N * N).map(|cell| f.raw[l][cell * width + c]).collect();
            let spectrum = dft2(&grid);
            for (k, field) in classes.iter_mut().enumerate() {
                let part = filtered(&spectrum, |k1, k2| class(k1, k2) == k);
                for cell in 0..N * N {
                    field[cell * width + c] = g * inverse_mean * part[cell];
                }
            }
        }
        for (k, field) in classes.iter().enumerate() {
            push(format!("{l}:{}", CLASSES[k]), read_out(field, &rows, width), true);
        }
        let modulation: Vec<f64> =
            (0..N * N * width).map(|i| g * f.raw[l][i] * (1.0 / f.scale[l][i / width] - inverse_mean)).collect();
        push(format!("{l}:norm"), read_out(&modulation, &rows, width), true);
    }
    let [_, chi, perp] = readouts(w, width, &keep);
    let keep_text = keep.iter().map(usize::to_string).collect::<Vec<_>>().join(" ");
    push(format!("readout χ [{keep_text}]"), read_out(&x_d, &chi, width), false);
    push("readout ⊥".into(), read_out(&x_d, &perp, width), false);
    let gap = sum.iter().zip(&total).map(|(s, t)| (s - t).abs()).fold(0.0, f64::max);
    Report { sources: out, mean_square: norm / total.len() as f64, rest: total, gap, task: parts.f }
}

/// The rest's power by class of `(k₁, k₂, k₃)`. Writing a product as the clock `χ_k(a / (b q))`
/// times a leftover, the classes are:
/// - the clock modulated by the label (`k₁ + k₂ ≡ 0`): cross-talk, the clock read at another
///   frequency;
/// - modulated by the row (`k₂ ≡ k₃`);
/// - modulated by the column (`k₁ + k₃ ≡ 0`);
/// - other;
/// - any leak onto the other parts.
///
/// Also its strongest products, one of each conjugate pair, with their share.
pub fn spectrum(rest: &[f64]) -> ([f64; 5], Vec<Product>) {
    let p = power3(rest);
    let total: f64 = p.iter().sum();
    let mut classes = [0.0; 5];
    for (idx, x) in p.iter().enumerate() {
        let (k1, k2, k3) = (idx / (N * N), idx / N % N, idx % N);
        let task = (k1 + k2).is_multiple_of(N) && (k1 + k3).is_multiple_of(N);
        let c = if k1 == 0 || k2 == 0 || k3 == 0 || task {
            4
        } else if (k1 + k2).is_multiple_of(N) {
            0
        } else if k2 == k3 {
            1
        } else if (k1 + k3).is_multiple_of(N) {
            2
        } else {
            3
        };
        classes[c] += x / total;
    }
    let signed = |k: usize| if k > N / 2 { k as i64 - N as i64 } else { k as i64 };
    let mut order: Vec<usize> = (0..p.len()).collect();
    order.sort_by(|&x, &y| p[y].total_cmp(&p[x]));
    let mut top = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for idx in order {
        let (k1, k2, k3) = (idx / (N * N), idx / N % N, idx % N);
        let conjugate = ((N - k1) % N, (N - k2) % N, (N - k3) % N);
        if !seen.insert((k1, k2, k3).min(conjugate)) {
            continue;
        }
        let pair = if (k1, k2, k3) == conjugate { p[idx] } else { 2.0 * p[idx] };
        top.push(((signed(k1), signed(k2), signed(k3)), pair / total));
        if top.len() == 12 {
            break;
        }
    }
    (classes, top)
}

/// The rest's projections on the clock modulated by the column, by the row and by the label. On
/// cell `(a, b)` the class at offset `d` from the label is `q = (a/b) g^{−d}`, so `a/q = b g^d`,
/// `b q = a g^{−d}` and `a/b` is the label. A function of `(b, a/q)` is then one of `(b, d)`, and
/// so on. Each is the mean of the rest over the cells that share the index, at each offset:
/// `column[log b · 96 + d]`, `row[log a · 96 + d]`, `label[log(a/b) · 96 + d]`.
pub struct Modulations {
    pub column: Vec<f64>,
    pub row: Vec<f64>,
    pub label: Vec<f64>,
}

impl Modulations {
    pub fn of(rest: &[f64]) -> Self {
        let (mut column, mut row, mut label) = (vec![0.0; N * N], vec![0.0; N * N], vec![0.0; N * N]);
        for i in 0..N {
            for j in 0..N {
                for l in 0..N {
                    let (x, d) = (rest[(i * N + j) * N + l] / N as f64, (i + 2 * N - j - l) % N);
                    column[j * N + d] += x;
                    row[i * N + d] += x;
                    label[((i + N - j) % N) * N + d] += x;
                }
            }
        }
        Self { column, row, label }
    }

    /// The mean squares of the three projections over the units.
    pub fn powers(&self) -> [f64; 3] {
        let mean = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64;
        [mean(&self.column), mean(&self.row), mean(&self.label)]
    }

    /// Each projection's value at the label less at offset `d` on cell `(i, j)`.
    pub fn at(&self, i: usize, j: usize, d: usize) -> [f64; 3] {
        let m = (i + N - j) % N;
        [
            self.column[j * N] - self.column[j * N + d],
            self.row[i * N] - self.row[i * N + d],
            self.label[m * N] - self.label[m * N + d],
        ]
    }
}

/// The rest less its three modulated clocks: the part no column, row or label shares.
pub fn other_of(rest: &[f64], m: &Modulations) -> Vec<f64> {
    let mut o = rest.to_vec();
    for i in 0..N {
        for j in 0..N {
            for l in 0..N {
                let d = (i + 2 * N - j - l) % N;
                o[(i * N + j) * N + l] -= m.column[j * N + d] + m.row[i * N + d] + m.label[((i + N - j) % N) * N + d];
            }
        }
    }
    o
}

/// The margin of the clock `f + m_x` of each index `x`, `(f + m_x)(0) − max_{d≠0} (f + m_x)(d)`,
/// with `f` the task part and `m` one of the projections of `Modulations`.
pub fn clock_margins(f: &[f64], m: &[f64]) -> Vec<f64> {
    (0..N)
        .map(|x| {
            let c = |d: usize| f[d] + m[x * N + d];
            c(0) - (1..N).map(c).fold(f64::NEG_INFINITY, f64::max)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modulations_find_their_clocks_and_are_orthogonal() {
        // χ_19(a/(bq)) χ_5(b) is the clock modulated by the column: in logs, 19(i − l) − 14 j.
        let tensor = |u: &dyn Fn(usize, usize, usize) -> f64| -> Vec<f64> {
            (0..N * N * N).map(|idx| u(idx / (N * N), idx / N % N, idx % N)).collect()
        };
        let wave = |x: usize| (TAU * (x % N) as f64 / N as f64).cos();
        let close = |x: f64, y: f64| (x - y).abs() < 1e-12;
        for (k, u) in [
            (
                0,
                &(|i: usize, j: usize, l: usize| wave(19 * (i + N - l) + 82 * j))
                    as &dyn Fn(usize, usize, usize) -> f64,
            ),
            (1, &|i: usize, j: usize, l: usize| wave(19 * (N - j + N - l) + 7 * i)),
            (2, &|i: usize, j: usize, l: usize| wave(19 * (i + N - j) + 30 * l)),
        ] {
            let r = rest_of(&tensor(u));
            let total = r.iter().map(|x| x * x).sum::<f64>() / r.len() as f64;
            let p = Modulations::of(&r).powers();
            assert!(close(total, 0.5) && close(p[k], total), "{k}: {p:?} {total}");
        }
        // Pseudo-random: the three projections and the remainder add up in power.
        let r = rest_of(&tensor(&|i, j, l| ((i * 7919 + j * 104729 + l * 1299709) % 1000) as f64 / 1000.0));
        let m = Modulations::of(&r);
        let mut other = 0.0;
        for i in 0..N {
            for j in 0..N {
                for l in 0..N {
                    let d = (i + 2 * N - j - l) % N;
                    let x = r[(i * N + j) * N + l]
                        - m.column[j * N + d]
                        - m.row[i * N + d]
                        - m.label[((i + N - j) % N) * N + d];
                    other += x * x;
                }
            }
        }
        let total = r.iter().map(|x| x * x).sum::<f64>();
        let sum = m.powers().iter().sum::<f64>() * r.len() as f64 + other;
        assert!((sum - total).abs() < 1e-9 * total && other > 0.5 * total, "{sum} {total}");
    }

    #[test]
    fn sources_add_up_to_the_rest_of_the_logits() {
        // The rest from the logits of `model::logits` equals the sum of the block sources' rests,
        // computed from the raw writes, their scales and the class filters. `x₀` and the `ab`
        // classes have no rest, and the two readout parts add up to the rest too. Under both masks.
        for shape in [Shape::new(8, 2, 4), Shape { input_norm: true, ..Shape::new(8, 2, 4) }] {
            let w: Vec<f64> = crate::data::initial(3, 8, 2, 4).into_iter().map(f64::from).collect();
            let logits = crate::decompose::read(|a, b| model::logits(&w, shape, a as u32, b as u32), &[false; P * N]);
            let reference = rest_of(&logits.z);
            let Report { sources, rest, gap, .. } = sources(&w, shape, Some((5, 2, 9)));
            let scale = reference.iter().map(|x| x.abs()).fold(0.0, f64::max);
            let differ = rest.iter().zip(&reference).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
            assert!(differ < 1e-9 * scale && gap < 1e-9 * scale && scale > 1e-3, "{shape:?}: {differ} {gap} {scale}");
            let share = |name: &str| sources.iter().find(|s| s.name.starts_with(name)).unwrap().share;
            for silent in ["x0", "0:ab", "1:ab"] {
                assert!(share(silent).abs() < 1e-12, "{shape:?}: {silent}");
            }
            let blocks: f64 = sources.iter().filter(|s| !s.name.starts_with("readout")).map(|s| s.share).sum();
            let readout: f64 = sources.iter().filter(|s| s.name.starts_with("readout")).map(|s| s.share).sum();
            assert!((blocks - 1.0).abs() < 1e-9 && (readout - 1.0).abs() < 1e-9, "{shape:?}: {blocks} {readout}");
            assert!(sources.iter().any(|s| s.name.ends_with(":norm") && s.share.abs() > 1e-6));
        }
    }

    #[test]
    fn the_spectrum_finds_a_product_of_characters() {
        let t: Vec<f64> = (0..N * N * N)
            .map(|idx| {
                let (i, j, l) = (idx / (N * N), idx / N % N, idx % N);
                (TAU * (3 * i + 5 * j + 7 * l) as f64 / N as f64).cos()
            })
            .collect();
        let p = power3(&t);
        assert!((p.iter().sum::<f64>() - 0.5).abs() < 1e-12);
        assert!(
            (p[(3 * N + 5) * N + 7] - 0.25).abs() < 1e-12
                && (p[((N - 3) * N + N - 5) * N + N - 7] - 0.25).abs() < 1e-12
        );
        let (classes, top) = spectrum(&t);
        assert!((classes[3] - 1.0).abs() < 1e-12, "{classes:?}");
        assert!([(3, 5, 7), (-3, -5, -7)].contains(&top[0].0) && (top[0].1 - 1.0).abs() < 1e-12, "{top:?}");
    }
}
