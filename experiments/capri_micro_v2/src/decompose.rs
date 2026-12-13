//! S10 of `task.md`: the logits and their motion read through characters. On the units
//! `a, b, q ≠ 0`, indexed by `i = log a`, `j = log b`, `l = log q` to the least primitive root, the
//! logits less each cell's mean over `q`, `z̃`, split into five orthogonal parts:
//! - task: `f(d)` with `d = i − j − l`, a function of `a / (b q)` alone, the products
//!   `χ_k(a) χ̄_k(b) χ̄_k(q)`. `d = 0` is the label, so this part gives every cell the same margin;
//! - bias: `h(l)`, a function of `q` alone;
//! - `a`: a function of `(a, q)` less the bias;
//! - `b`: a function of `(b, q)` less the bias;
//! - rest: what is left, which differs from cell to cell beyond rows and columns.
//!
//! The task part's character amplitudes are `f(d) = Σ_k c_k e^{2πi k d/96}`. The same split reads
//! the gradient of the training loss in the logits and the change of `z̃` between checkpoints, and
//! it divides the margin change of the weakest held-out cell between the parts exactly. Rows
//! `a = 0` and class `q = 0` fall outside the units; the margins use every cell and class.

use crate::data::{P, Split};
use crate::model::{self, Shape};
use crate::spectrum::discrete_log;

const N: usize = P - 1;

/// The parts of a tensor on the units that has mean 0 over `q` in each cell, `z[(i·96 + j)·96 + l]`.
pub struct Parts {
    /// `f(d)`, the task part.
    pub f: Vec<f64>,
    /// `h(l)`, the bias.
    pub h: Vec<f64>,
    /// `A(i, l)` at `i·96 + l` and `B(j, l)` at `j·96 + l`.
    pub a: Vec<f64>,
    pub b: Vec<f64>,
}

/// The names of the parts, in the order of `Parts::powers`.
#[cfg(test)]
const PARTS: [&str; 5] = ["task", "bias", "a", "b", "rest"];

fn offset(i: usize, j: usize, l: usize) -> usize {
    (i + 2 * N - j - l) % N
}

impl Parts {
    pub fn of(z: &[f64]) -> Self {
        let (mut f, mut h, mut a, mut b) = (vec![0.0; N], vec![0.0; N], vec![0.0; N * N], vec![0.0; N * N]);
        for i in 0..N {
            for j in 0..N {
                for l in 0..N {
                    let x = z[(i * N + j) * N + l];
                    f[offset(i, j, l)] += x;
                    h[l] += x;
                    a[i * N + l] += x;
                    b[j * N + l] += x;
                }
            }
        }
        let n2 = (N * N) as f64;
        f.iter_mut().chain(h.iter_mut()).for_each(|x| *x /= n2);
        for (c, (x, y)) in a.iter_mut().zip(b.iter_mut()).enumerate() {
            *x = *x / N as f64 - h[c % N];
            *y = *y / N as f64 - h[c % N];
        }
        Self { f, h, a, b }
    }

    /// The four named parts at `(i, j, l)`; the rest is `z̃` less their sum.
    pub fn at(&self, i: usize, j: usize, l: usize) -> [f64; 4] {
        [self.f[offset(i, j, l)], self.h[l], self.a[i * N + l], self.b[j * N + l]]
    }

    /// The mean square of each part of `z` over the units, in the order of `PARTS`, and of `z`.
    pub fn powers(&self, z: &[f64]) -> ([f64; 5], f64) {
        let mean = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64;
        let total = mean(z);
        let mut rest = 0.0;
        for i in 0..N {
            for j in 0..N {
                for l in 0..N {
                    let r = z[(i * N + j) * N + l] - self.at(i, j, l).iter().sum::<f64>();
                    rest += r * r;
                }
            }
        }
        ([mean(&self.f), mean(&self.h), mean(&self.a), mean(&self.b), rest / z.len() as f64], total)
    }

    /// `c_k = 96⁻¹ Σ_d f(d) e^{−2πi k d/96}` for `k = 1..=48`, as an amplitude (`2|c_k|`, `|c_48|`)
    /// and a phase.
    pub fn amplitudes(&self) -> Vec<(f64, f64)> {
        (1..=N / 2)
            .map(|k| {
                let c = self.f.iter().enumerate().fold((0.0, 0.0), |s, (d, x)| {
                    let t = -std::f64::consts::TAU * (k * d) as f64 / N as f64;
                    (s.0 + x * t.cos() / N as f64, s.1 + x * t.sin() / N as f64)
                });
                let scale = if k == N / 2 { 1.0 } else { 2.0 };
                (scale * c.0.hypot(c.1), c.1.atan2(c.0))
            })
            .collect()
    }

    /// The task part's own margin `f(0) − max_{d≠0} f(d)` and its rival offset, signed.
    pub fn task_margin(&self) -> (f64, i64) {
        let d = (1..N).max_by(|&x, &y| self.f[x].total_cmp(&self.f[y])).unwrap();
        (self.f[0] - self.f[d], if d > N / 2 { d as i64 - N as i64 } else { d as i64 })
    }
}

/// One checkpoint read on every cell `b ≠ 0`.
pub struct Reading {
    /// The logits less each cell's mean over the units, and the training gradient `p − y` in the
    /// logits likewise (0 on held-out cells), on the units.
    pub z: Vec<f64>,
    pub grad: Vec<f64>,
    /// The margin over every class, `margins[a·96 + b − 1]`.
    pub margins: Vec<f64>,
}

/// Reads the logits `logits(a, b)` of every cell `b ≠ 0`; `held[a·96 + b − 1]` marks the held-out
/// cells.
pub fn read(logits: impl Fn(usize, usize) -> Vec<f64>, held: &[bool]) -> Reading {
    let (_, log) = discrete_log();
    let inverse: Vec<usize> = (0..P).map(|b| (1..P).find(|i| b * i % P == 1).unwrap_or(0)).collect();
    let (mut z, mut grad, mut margins) = (vec![0.0; N * N * N], vec![0.0; N * N * N], vec![0.0; P * N]);
    for a in 0..P {
        for b in 1..P {
            let x = logits(a, b);
            let label = a * inverse[b] % P;
            let rival = (0..P).filter(|&r| r != label).map(|r| x[r]).fold(f64::NEG_INFINITY, f64::max);
            margins[a * N + b - 1] = x[label] - rival;
            if a == 0 {
                continue;
            }
            let cell = (log[a] * N + log[b]) * N;
            let mean = x[1..].iter().sum::<f64>() / N as f64;
            for q in 1..P {
                z[cell + log[q]] = x[q] - mean;
            }
            if !held[a * N + b - 1] {
                let top = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let e: Vec<f64> = x.iter().map(|v| (v - top).exp()).collect();
                let s: f64 = e.iter().sum();
                let g: Vec<f64> = (1..P).map(|q| e[q] / s - f64::from(u8::from(q == label))).collect();
                let mean = g.iter().sum::<f64>() / N as f64;
                for (q, g) in (1..P).zip(g) {
                    grad[cell + log[q]] = g - mean;
                }
            }
        }
    }
    Reading { z, grad, margins }
}

/// The held-out mask `[a·96 + b − 1]` of a split.
pub fn held_mask(split: &Split) -> Vec<bool> {
    let mut held = vec![false; P * N];
    for r in &split.heldout {
        held[r[0] as usize * N + r[1] as usize - 1] = true;
    }
    held
}

/// The logits of a checkpoint's weights, in binary64.
pub fn model_logits(params: &[f32], shape: Shape) -> impl Fn(usize, usize) -> Vec<f64> {
    let w: Vec<f64> = params.iter().copied().map(f64::from).collect();
    move |a, b| model::logits(&w, shape, a as u32, b as u32)
}

/// A cell `(a, b)`, its label and a rival class.
pub type Cell = (usize, usize, usize, usize);

/// The weakest held-out unit cell of `late`, its label and its strongest unit rival, as values; and
/// the change of `z(label) − z(rival)` there from `early` to `late`, whole and by part; and its value
/// at `late`, whole and by part.
pub fn attribute(early: &Reading, late: &Reading, held: &[bool]) -> (Cell, f64, [f64; 5], (f64, [f64; 5])) {
    let (_, log) = discrete_log();
    let inverse = |b: usize| (1..P).find(|i| b * i % P == 1).unwrap();
    let (a, b) = (1..P)
        .flat_map(|a| (1..P).map(move |b| (a, b)))
        .filter(|&(a, b)| held[a * N + b - 1])
        .min_by(|&(a, b), &(c, d)| late.margins[a * N + b - 1].total_cmp(&late.margins[c * N + d - 1]))
        .unwrap();
    let label = a * inverse(b) % P;
    let cell = (log[a] * N + log[b]) * N;
    let rival = (1..P)
        .filter(|&q| q != label)
        .max_by(|&x, &y| late.z[cell + log[x]].total_cmp(&late.z[cell + log[y]]))
        .unwrap();
    let split = |r: &Reading| -> ([f64; 5], f64) {
        let parts = Parts::of(&r.z);
        let (i, j) = (log[a], log[b]);
        let (x, y) = (parts.at(i, j, log[label]), parts.at(i, j, log[rival]));
        let whole = r.z[cell + log[label]] - r.z[cell + log[rival]];
        let mut by = [0.0; 5];
        for p in 0..4 {
            by[p] = x[p] - y[p];
        }
        by[4] = whole - by[..4].iter().sum::<f64>();
        (by, whole)
    };
    let ((e, we), (l, wl)) = (split(early), split(late));
    let mut change = [0.0; 5];
    for p in 0..5 {
        change[p] = l[p] - e[p];
    }
    ((a, b, label, rival), wl - we, change, (wl, l))
}

pub const HEADER: &str = "epoch,total,task,bias,a,b,rest,task_margin,task_rival,train_min,held_min,\
rest_train,rest_held,g_task,g_bias,g_a,g_b,g_rest,d_total,d_task,d_bias,d_a,d_b,d_rest,\
cell,label,rival,dm,dm_task,dm_bias,dm_a,dm_b,dm_rest";

fn shares(powers: [f64; 5], total: f64) -> Vec<String> {
    powers.iter().map(|p| format!("{:.4}", p / total)).collect()
}

/// The root mean square over `q` of the rest of `z`, over the training and the held-out unit cells.
fn rest_rms(z: &[f64], parts: &Parts, held: &[bool]) -> (f64, f64) {
    let (_, log) = discrete_log();
    let (mut sums, mut counts) = ([0.0; 2], [0usize; 2]);
    for a in 1..P {
        for b in 1..P {
            let (i, j) = (log[a], log[b]);
            let s: f64 =
                (0..N).map(|l| (z[(i * N + j) * N + l] - parts.at(i, j, l).iter().sum::<f64>()).powi(2)).sum::<f64>()
                    / N as f64;
            let k = usize::from(held[a * N + b - 1]);
            sums[k] += s;
            counts[k] += 1;
        }
    }
    ((sums[0] / counts[0] as f64).sqrt(), (sums[1] / counts[1] as f64).sqrt())
}

/// The mean lift of the label above the class mean in the a, b and rest parts, over the training
/// and over the held-out unit cells: `A(i, l*)`, `B(j, l*)` and the rest at `l* = i − j`.
/// The task part holds the mean lift over all unit cells, so these three lifts sum to 0 over them:
/// what a part lifts on the training labels it takes from the held-out labels.
pub fn label_lift(z: &[f64], parts: &Parts, held: &[bool]) -> [[f64; 3]; 2] {
    let (_, log) = discrete_log();
    let (mut sums, mut counts) = ([[0.0; 3]; 2], [0usize; 2]);
    for a in 1..P {
        for b in 1..P {
            let (i, j) = (log[a], log[b]);
            let l = (i + N - j) % N;
            let p = parts.at(i, j, l);
            let rest = z[(i * N + j) * N + l] - p.iter().sum::<f64>();
            let k = usize::from(held[a * N + b - 1]);
            for (s, x) in sums[k].iter_mut().zip([p[2], p[3], rest]) {
                *s += x;
            }
            counts[k] += 1;
        }
    }
    [0, 1].map(|k| sums[k].map(|x| x / counts[k] as f64))
}

/// The smallest margin over the training cells and over the held-out cells, every class counted.
pub fn min_margins(reading: &Reading, held: &[bool]) -> (f64, f64) {
    let min = |h: bool| (0..P * N).filter(|&c| held[c] == h).map(|c| reading.margins[c]).fold(f64::INFINITY, f64::min);
    (min(false), min(true))
}

/// One row of `HEADER` and one of amplitudes and phases for `late`, with the change from `early`
/// when there is one, and a summary line.
pub fn row(epoch: usize, late: &Reading, early: Option<&Reading>, held: &[bool]) -> (String, String, String) {
    let parts = Parts::of(&late.z);
    let (powers, total) = parts.powers(&late.z);
    let (task_margin, task_rival) = parts.task_margin();
    let (train_min, held_min) = min_margins(late, held);
    let (rest_train, rest_held) = rest_rms(&late.z, &parts, held);
    let lift = label_lift(&late.z, &parts, held);
    let g = Parts::of(&late.grad).powers(&late.grad);
    let mut fields = vec![epoch.to_string(), format!("{total:.4e}")];
    fields.extend(shares(powers, total));
    fields.extend([
        format!("{task_margin:.4}"),
        task_rival.to_string(),
        format!("{train_min:.4}"),
        format!("{held_min:.4}"),
        format!("{rest_train:.4}"),
        format!("{rest_held:.4}"),
    ]);
    fields.extend(shares(g.0, g.1));
    let s = |x: f64| x / total;
    let mut summary = format!(
        "e{epoch} task {:.3} bias {:.3} a {:.3} b {:.3} rest {:.3} | task margin {task_margin:.2} (d {task_rival}) \
         | min train {:.2} held {:.2} | rest rms {rest_train:.3}/{rest_held:.3} | grad task {:.3} rest {:.3} \
         | label lift train/held: a {:.3}/{:.3} b {:.3}/{:.3} rest {:.3}/{:.3}",
        s(powers[0]),
        s(powers[1]),
        s(powers[2]),
        s(powers[3]),
        s(powers[4]),
        train_min,
        held_min,
        g.0[0] / g.1,
        g.0[4] / g.1,
        lift[0][0],
        lift[1][0],
        lift[0][1],
        lift[1][1],
        lift[0][2],
        lift[1][2]
    );
    if let Some(early) = early {
        let delta: Vec<f64> = late.z.iter().zip(&early.z).map(|(x, y)| x - y).collect();
        let d = Parts::of(&delta).powers(&delta);
        fields.push(format!("{:.4e}", d.1));
        fields.extend(shares(d.0, d.1));
        let ((a, b, label, rival), dm, by, (margin, level)) = attribute(early, late, held);
        fields.extend([format!("{a}:{b}"), label.to_string(), rival.to_string(), format!("{dm:.4}")]);
        fields.extend(by.iter().map(|x| format!("{x:.4}")));
        summary += &format!(
            "\n  change: task {:.3} bias {:.3} a {:.3} b {:.3} rest {:.3} | ({a},{b}) {label} vs {rival}: dm {dm:.3} = \
             task {:.3} bias {:.3} a {:.3} b {:.3} rest {:.3} | margin {margin:.3} = task {:.3} bias {:.3} a {:.3} \
             b {:.3} rest {:.3}",
            d.0[0] / d.1,
            d.0[1] / d.1,
            d.0[2] / d.1,
            d.0[3] / d.1,
            d.0[4] / d.1,
            by[0],
            by[1],
            by[2],
            by[3],
            by[4],
            level[0],
            level[1],
            level[2],
            level[3],
            level[4]
        );
    } else {
        fields.extend(std::iter::repeat_n(String::new(), 15));
    }
    let amplitudes = parts.amplitudes();
    let frequencies: Vec<String> = std::iter::once(epoch.to_string())
        .chain(amplitudes.iter().map(|(m, _)| format!("{m:.4}")))
        .chain(amplitudes.iter().map(|(_, p)| format!("{p:.3}")))
        .collect();
    (fields.join(","), frequencies.join(","), summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    /// Logits that are `u(a, b, q)` on the units and `−10` on class 0.
    fn reading(u: impl Fn(usize, usize, usize) -> f64) -> Reading {
        read(|a, b| (0..P).map(|q| if q == 0 || a == 0 { -10.0 } else { u(a, b, q) }).collect(), &[false; P * N])
    }

    #[test]
    fn parts_find_their_terms_and_are_orthogonal() {
        let (_, log) = discrete_log();
        let inverse = |b: usize| (1..P).find(|i| b * i % P == 1).unwrap();
        let close = |x: f64, y: f64| (x - y).abs() < 1e-12;
        let wave = |k: usize, x: usize| (TAU * (k * log[x]) as f64 / N as f64).cos();
        // Re χ_19(a / (b q)), computed with the modular inverse: all task, amplitude 1, phase 0.
        let r = reading(|a, b, q| wave(19, a * inverse(b) % P * inverse(q) % P));
        let parts = Parts::of(&r.z);
        let (p, total) = parts.powers(&r.z);
        assert!(close(p[0], total) && close(total, 0.5), "{p:?} {total}");
        let amp = parts.amplitudes();
        assert!(close(amp[18].0, 1.0) && amp[18].1.abs() < 1e-12 && amp.iter().filter(|x| x.0 > 1e-9).count() == 1);
        let best = (1..N).map(|d| (TAU * (19 * d) as f64 / N as f64).cos()).fold(f64::NEG_INFINITY, f64::max);
        assert!(close(parts.task_margin().0, 1.0 - best));
        // 3 Re χ_5(q): bias. Re χ_7(a / q): a. Re χ_7(b q): b.
        for (k, u) in [
            (1, &(|_, _, q| 3.0 * wave(5, q)) as &dyn Fn(usize, usize, usize) -> f64),
            (2, &|a, _, q| wave(7, a * inverse(q) % P)),
            (3, &|_, b, q| wave(7, b * q % P)),
        ] {
            let r = reading(u);
            let (p, total) = Parts::of(&r.z).powers(&r.z);
            assert!(close(p[k], total), "{k}: {p:?} {total}");
        }
        // Pseudo-random logits: the five parts add up in power, so they are orthogonal.
        let r = reading(|a, b, q| ((a * 7919 + b * 104729 + q * 1299709) % 1000) as f64 / 1000.0);
        let (p, total) = Parts::of(&r.z).powers(&r.z);
        assert!((p.iter().sum::<f64>() - total).abs() < 1e-12 * total && p[4] > 0.5 * total, "{p:?} {total}");
    }

    /// The parts other than the task have label lifts that sum to 0 over the unit cells:
    /// `n_train · lift_train + n_held · lift_held = 0`, though each half's lift is not 0.
    #[test]
    fn label_lifts_of_the_halves_cancel() {
        let held: Vec<bool> = (0..P * N).map(|c| (c * 7 + c / 5) % 3 == 0).collect();
        let x = |a: usize, b: usize, q: usize| ((a * 31 + b * 17 + q * 7) as f64).sin() + (a * q % 11) as f64 / 4.0;
        let r = read(|a, b| (0..P).map(|q| x(a, b, q)).collect(), &held);
        let lift = label_lift(&r.z, &Parts::of(&r.z), &held);
        let n_held = (1..P).flat_map(|a| (1..P).map(move |b| (a, b))).filter(|&(a, b)| held[a * N + b - 1]).count();
        let (n_held, n_train) = (n_held as f64, (N * N - n_held) as f64);
        for p in 0..3 {
            let balance = n_train * lift[0][p] + n_held * lift[1][p];
            assert!(balance.abs() < 1e-9, "part {p}: {balance}");
        }
        assert!(lift[0].iter().all(|x| x.abs() > 1e-5), "{lift:?}");
    }

    #[test]
    fn a_margin_change_is_split_between_the_parts() {
        // From 10·[q = a/b], a pure task part, to the same plus 0.3 Re χ_5(q) plus 12 on class 9 of
        // the held-out cell (5, 2). That cell becomes the weakest, with rival 9. Less its cell
        // mean, the bump is e = 12([q = 9] − 1/96) on one cell; its parts at the label and at
        // the rival differ by −12/96² (task, bias), −12/96 + 12/96² (a, b) and −12(1 − 2/96)
        // (rest).
        let (_, log) = discrete_log();
        let inverse = |b: usize| (1..P).find(|i| b * i % P == 1).unwrap();
        let wave = |x: usize| (TAU * (5 * log[x]) as f64 / N as f64).cos();
        let held: Vec<bool> = (0..P * N).map(|c| c % 2 == 1).collect();
        let logits = |on: f64| {
            move |a: usize, b: usize| -> Vec<f64> {
                (0..P)
                    .map(|q| match (a, q) {
                        (0, _) | (_, 0) => -10.0,
                        _ => {
                            let task = 10.0 * f64::from(u8::from(q == a * inverse(b) % P));
                            task + on * (0.3 * wave(q) + 12.0 * f64::from(u8::from((a, b, q) == (5, 2, 9))))
                        }
                    })
                    .collect()
            }
        };
        assert!(held[5 * N + 2 - 1]);
        let ((a, b, label, rival), dm, by, (margin, level)) =
            attribute(&read(logits(0.0), &held), &read(logits(1.0), &held), &held);
        assert_eq!((a, b, label, rival), (5, 2, 51, 9));
        let bias = 0.3 * (wave(label) - wave(rival));
        let (e, n) = (12.0 / (N * N) as f64, N as f64);
        let expected = [-e, bias - e, -12.0 / n + e, -12.0 / n + e, -12.0 * (1.0 - 2.0 / n)];
        for (p, (x, y)) in by.iter().zip(expected).enumerate() {
            assert!((x - y).abs() < 1e-9, "{}: {x} against {y}", PARTS[p]);
        }
        assert!((dm - (bias - 12.0)).abs() < 1e-9, "{dm}");
        assert!((margin - (10.0 + bias - 12.0)).abs() < 1e-9, "{margin}");
        assert!((level.iter().sum::<f64>() - margin).abs() < 1e-9, "{level:?}");
    }
}
