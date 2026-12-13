//! S3 of `task.md`: the model's table read through characters. For a readout `φ` of the quotient,
//! the model's kernel is `K̂(a, b) = Σ_q p_q(a, b) φ(q)`, `p` the softmax of its logits, on the
//! 97 × 96 cells with `b ≠ 0`; the task's kernel is `K(a, b) = φ(a b⁻¹)`. Through a multiplicative
//! character `χ` the task's kernel has rank one, `χ(a) χ̄(b)`; through an additive character `ψ` it
//! is flat, `K* K = 97 I` (`Transformer.Grokking.FlatSpectrum`, `isFlat_divKernel`).

use crate::data::P;

/// A complex number as a pair.
pub type C = (f64, f64);

fn mul(x: C, y: C) -> C {
    (x.0 * y.0 - x.1 * y.1, x.0 * y.1 + x.1 * y.0)
}

fn turn(fraction: f64) -> C {
    let t = std::f64::consts::TAU * fraction;
    (t.cos(), t.sin())
}

/// The least primitive root modulo `P` and the discrete logarithm to it, `log[0]` unused.
pub fn discrete_log() -> (usize, Vec<usize>) {
    let order = |g: usize| (1..P).find(|&k| (1..=k).fold(1, |x, _| x * g % P) == 1).unwrap();
    let g = (2..P).find(|&g| order(g) == P - 1).unwrap();
    let mut log = vec![0; P];
    let mut x = 1;
    for j in 0..P - 1 {
        log[x] = j;
        x = x * g % P;
    }
    (g, log)
}

/// A readout of the quotient: `χ_k(x) = e^{2πi k log x/96}` with `χ_k(0) = 0`, or `ψ_r(x) = e^{2πi r x/97}`.
#[derive(Clone, Copy, Debug)]
pub enum Readout {
    Mul(usize),
    Add(usize),
}

impl Readout {
    pub fn values(self, log: &[usize]) -> Vec<C> {
        (0..P)
            .map(|x| match self {
                Readout::Mul(_) if x == 0 => (0.0, 0.0),
                Readout::Mul(k) => turn((k * log[x]) as f64 / (P - 1) as f64),
                Readout::Add(r) => turn((r * x % P) as f64 / P as f64),
            })
            .collect()
    }
}

/// The eigenvalues of a real symmetric `n × n` matrix, row-major, by cyclic Jacobi rotations.
pub fn symmetric_eigenvalues(mut m: Vec<f64>, n: usize) -> Vec<f64> {
    for _ in 0..60 {
        let off: f64 = (0..n)
            .flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j)))
            .map(|(i, j)| m[i * n + j].powi(2))
            .sum();
        let total: f64 = m.iter().map(|x| x * x).sum();
        if off <= 1e-24 * total {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = m[p * n + q];
                if apq.abs() < 1e-300 {
                    continue;
                }
                let theta = (m[q * n + q] - m[p * n + p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let (c, s) = (1.0 / (t * t + 1.0).sqrt(), t / (t * t + 1.0).sqrt());
                for k in 0..n {
                    let (kp, kq) = (m[k * n + p], m[k * n + q]);
                    m[k * n + p] = c * kp - s * kq;
                    m[k * n + q] = s * kp + c * kq;
                }
                for k in 0..n {
                    let (pk, qk) = (m[p * n + k], m[q * n + k]);
                    m[p * n + k] = c * pk - s * qk;
                    m[q * n + k] = s * pk + c * qk;
                }
            }
        }
    }
    (0..n).map(|i| m[i * n + i]).collect()
}

/// The singular values of a complex `rows × cols` matrix, from the eigenvalues of `K* K` in its real
/// form `[[Re, −Im], [Im, Re]]`, where each one appears twice.
pub fn singular_values(k: &[C], rows: usize, cols: usize) -> Vec<f64> {
    let mut gram = vec![(0.0, 0.0); cols * cols];
    for i in 0..cols {
        for j in 0..cols {
            gram[i * cols + j] = (0..rows).fold((0.0, 0.0), |s, r| {
                let x = mul((k[r * cols + i].0, -k[r * cols + i].1), k[r * cols + j]);
                (s.0 + x.0, s.1 + x.1)
            });
        }
    }
    let n = 2 * cols;
    let mut real = vec![0.0; n * n];
    for i in 0..cols {
        for j in 0..cols {
            let (re, im) = gram[i * cols + j];
            real[i * n + j] = re;
            real[(i + cols) * n + j + cols] = re;
            real[i * n + j + cols] = -im;
            real[(i + cols) * n + j] = im;
        }
    }
    let mut eig = symmetric_eigenvalues(real, n);
    eig.sort_by(|a, b| b.total_cmp(a));
    eig.iter().step_by(2).map(|&e| e.max(0.0).sqrt()).collect()
}

/// `(‖K‖_S1 / ‖K‖_S2)²`.
pub fn effective_rank(k: &[C], rows: usize, cols: usize) -> f64 {
    let s = singular_values(k, rows, cols);
    s.iter().sum::<f64>().powi(2) / s.iter().map(|x| x * x).sum::<f64>()
}

/// The singular values, largest first, and the polar factor `Q = U V*` of a complex `rows × cols`
/// matrix of full column rank, `rows ≥ cols`. One-sided Jacobi on its real form
/// `[[Re, −Im], [Im, Re]]`, accurate in the small singular values too; the real form of `Q` is the
/// polar factor of the real form, where each singular value appears twice.
pub fn polar(k: &[C], rows: usize, cols: usize) -> (Vec<f64>, Vec<C>) {
    assert!(rows >= cols);
    let n = 2 * cols;
    let mut g: Vec<Vec<f64>> = (0..n)
        .map(|j| {
            let (c, imaginary) = (j % cols, j >= cols);
            let (re, im): (Vec<f64>, Vec<f64>) = (0..rows).map(|r| k[r * cols + c]).unzip();
            if imaginary { im.iter().map(|x| -x).chain(re).collect() } else { re.into_iter().chain(im).collect() }
        })
        .collect();
    let mut v: Vec<Vec<f64>> = (0..n).map(|j| (0..n).map(|i| f64::from(u8::from(i == j))).collect()).collect();
    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
    let rotate = |x: &mut Vec<f64>, y: &mut Vec<f64>, c: f64, s: f64| {
        for (a, b) in x.iter_mut().zip(y.iter_mut()) {
            (*a, *b) = (c * *a - s * *b, s * *a + c * *b);
        }
    };
    for _ in 0..60 {
        let mut rotated = false;
        for p in 0..n {
            for q in p + 1..n {
                let (alpha, beta, gamma) = (dot(&g[p], &g[p]), dot(&g[q], &g[q]), dot(&g[p], &g[q]));
                if gamma.abs() <= 1e-15 * (alpha * beta).sqrt() {
                    continue;
                }
                rotated = true;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let (left, right) = g.split_at_mut(q);
                rotate(&mut left[p], &mut right[0], c, c * t);
                let (left, right) = v.split_at_mut(q);
                rotate(&mut left[p], &mut right[0], c, c * t);
            }
        }
        if !rotated {
            break;
        }
    }
    let sigma: Vec<f64> = g.iter().map(|x| dot(x, x).sqrt()).collect();
    let q: Vec<C> = (0..rows * cols)
        .map(|cell| {
            let (r, c) = (cell / cols, cell % cols);
            let entry = |row: usize| (0..n).map(|j| g[j][row] / sigma[j] * v[j][c]).sum::<f64>();
            (entry(r), entry(rows + r))
        })
        .collect();
    let mut sigma = sigma;
    sigma.sort_by(|a, b| b.total_cmp(a));
    (sigma.into_iter().step_by(2).collect(), q)
}

/// S7: the readout rows `r_q` of the 96 units against the multiplicative structure. `d[Δ]`,
/// `Δ = 0..96`, is the mean of `‖r_q − r_{q·5^Δ}‖²` over the units over the mean of `‖r_q‖²`;
/// `p[k]` is the share of `Σ_q ‖r_q‖²` at the multiplicative frequency `k` (over `q = 5^j`), so
/// that `d[Δ] = 2 Σ_k p[k] (1 − cos 2πkΔ/96)`.
pub fn readout_geometry(table: &[f64], width: usize) -> (Vec<f64>, Vec<f64>) {
    let (_, log) = discrete_log();
    let n = P - 1;
    let mut by_log = vec![0usize; n];
    for q in 1..P {
        by_log[log[q]] = q;
    }
    let row = |j: usize| &table[by_log[j % n] * width..(by_log[j % n] + 1) * width];
    let total: f64 = (0..n).map(|j| row(j).iter().map(|x| x * x).sum::<f64>()).sum();
    let d = (0..n)
        .map(|delta| {
            let s: f64 =
                (0..n).map(|j| row(j).iter().zip(row(j + delta)).map(|(x, y)| (x - y).powi(2)).sum::<f64>()).sum();
            s / total
        })
        .collect();
    let p = (0..n)
        .map(|k| {
            (0..width)
                .map(|c| {
                    let s = (0..n).fold((0.0, 0.0), |s, j| {
                        let z = turn(-((k * j) as f64) / n as f64);
                        (s.0 + row(j)[c] * z.0, s.1 + row(j)[c] * z.1)
                    });
                    s.0 * s.0 + s.1 * s.1
                })
                .sum::<f64>()
                / (n as f64 * total)
        })
        .collect();
    (d, p)
}

/// The best rank-one approximation `σ₁ u v*` of a complex `rows × cols` matrix, from the leading
/// right singular vector `v` by 200 rounds of power iteration on `K* K`: `(K v) v*`.
pub fn rank_one_fit(k: &[C], rows: usize, cols: usize) -> Vec<C> {
    let conj = |x: C| (x.0, -x.1);
    let times = |v: &[C]| -> Vec<C> {
        (0..rows)
            .map(|r| {
                (0..cols)
                    .fold((0.0, 0.0), |s, c| (s.0 + mul(k[r * cols + c], v[c]).0, s.1 + mul(k[r * cols + c], v[c]).1))
            })
            .collect()
    };
    let mut v: Vec<C> = (0..cols).map(|c| (1.0 + c as f64 / cols as f64, 0.5)).collect();
    for _ in 0..200 {
        let u = times(&v);
        let w: Vec<C> = (0..cols)
            .map(|c| {
                (0..rows).fold((0.0, 0.0), |s, r| {
                    (s.0 + mul(conj(k[r * cols + c]), u[r]).0, s.1 + mul(conj(k[r * cols + c]), u[r]).1)
                })
            })
            .collect();
        let norm = w.iter().map(|x| x.0 * x.0 + x.1 * x.1).sum::<f64>().sqrt();
        v = w.iter().map(|x| (x.0 / norm, x.1 / norm)).collect();
    }
    let u = times(&v);
    (0..rows).flat_map(|r| (0..cols).map(move |c| (r, c))).map(|(r, c)| mul(u[r], conj(v[c]))).collect()
}

/// The readouts S3 reads the table through: `χ_1` (faithful), `χ_48` (Legendre), `χ_32` (order 3)
/// and `ψ_1`.
pub const READOUTS: [Readout; 4] = [Readout::Mul(1), Readout::Mul(48), Readout::Mul(32), Readout::Add(1)];

pub const HEADER: &str = "epoch,reff_chi1,cos_train_chi1,cos_heldout_chi1,reff_chi48,cos_train_chi48,\
cos_heldout_chi48,reff_chi32,cos_train_chi32,cos_heldout_chi32,reff_psi1,cos_train_psi1,cos_heldout_psi1,\
mul_top8,add_top8,mul_peaks,worst_rows,rank1_defect_train,rank1_defect_heldout,rank1_worst_heldout,rank1_fit_error_heldout";

/// `|Σ conj(K) K̂| / √(Σ |K|² Σ |K̂|²)` over the cells listed.
fn cosine(target: &[C], model: &[C], cells: &[usize]) -> f64 {
    let (mut dot, mut tt, mut mm) = ((0.0, 0.0), 0.0, 0.0);
    for &c in cells {
        let x = mul((target[c].0, -target[c].1), model[c]);
        dot = (dot.0 + x.0, dot.1 + x.1);
        tt += target[c].0.powi(2) + target[c].1.powi(2);
        mm += model[c].0.powi(2) + model[c].1.powi(2);
    }
    (dot.0.hypot(dot.1)) / (tt * mm).sqrt()
}

/// The share of the power in the 8 strongest of `power`, and the indices of the strongest.
fn top_share(power: &[f64]) -> (f64, Vec<usize>) {
    let mut order: Vec<usize> = (0..power.len()).collect();
    order.sort_by(|&i, &j| power[j].total_cmp(&power[i]));
    (order[..8].iter().map(|&i| power[i]).sum::<f64>() / power.iter().sum::<f64>(), order)
}

/// One row of `HEADER`. `probabilities` holds the softmax of the logits of cell `a·96 + (b − 1)`,
/// `heldout` says which cells the run never trained on, and `table` is the normalized embedding,
/// `97 × width`.
pub fn row(epoch: usize, probabilities: &[Vec<f64>], heldout: &[bool], table: &[f64], width: usize) -> String {
    let (_, log) = discrete_log();
    let cols = P - 1;
    let quotient = |a: usize, b: usize| a * (1..P).find(|i| b * i % P == 1).unwrap() % P;
    let labels: Vec<usize> = (0..P).flat_map(|a| (1..P).map(move |b| (a, b))).map(|(a, b)| quotient(a, b)).collect();
    let train: Vec<usize> = (0..labels.len()).filter(|&c| !heldout[c]).collect();
    let held: Vec<usize> = (0..labels.len()).filter(|&c| heldout[c]).collect();
    let mut fields = vec![epoch.to_string()];
    let mut rank_one = String::new();
    for readout in READOUTS {
        let phi = readout.values(&log);
        let target: Vec<C> = labels.iter().map(|&q| phi[q]).collect();
        let model: Vec<C> = probabilities
            .iter()
            .map(|p| p.iter().zip(&phi).fold((0.0, 0.0), |s, (w, f)| (s.0 + w * f.0, s.1 + w * f.1)))
            .collect();
        fields.push(format!("{:.4}", effective_rank(&model, P, cols)));
        fields.push(format!("{:.5}", cosine(&target, &model, &train)));
        fields.push(format!("{:.5}", cosine(&target, &model, &held)));
        if let Readout::Mul(1) = readout {
            // Label-free: each cell's distance from the best rank-one fit of the whole table.
            let fit = rank_one_fit(&model, P, cols);
            let defect = |c: usize| (model[c].0 - fit[c].0).hypot(model[c].1 - fit[c].1);
            let worst =
                |cells: &[usize]| cells.iter().copied().max_by(|&x, &y| defect(x).total_cmp(&defect(y))).unwrap();
            let (t, h) = (worst(&train), worst(&held));
            let fit_error = held
                .iter()
                .filter(|&&c| c >= cols)
                .map(|&c| (fit[c].0 - target[c].0).hypot(fit[c].1 - target[c].1))
                .fold(0f64, f64::max);
            rank_one = format!("{:.3e},{:.3e},{}:{},{fit_error:.3e}", defect(t), defect(h), h / cols, h % cols + 1);
        }
    }
    // The table's power at each multiplicative frequency k = 1..95 (over q = g^j) and each additive
    // frequency r = 1..96 (over q = 0..96), summed over the channels.
    let power = |frequencies: std::ops::Range<usize>, points: &[(usize, f64)]| -> Vec<f64> {
        frequencies
            .map(|k| {
                (0..width)
                    .map(|d| {
                        let s = points.iter().fold((0.0, 0.0), |s, &(q, fraction)| {
                            let z = turn(-(k as f64) * fraction);
                            (s.0 + table[q * width + d] * z.0, s.1 + table[q * width + d] * z.1)
                        });
                        s.0 * s.0 + s.1 * s.1
                    })
                    .sum()
            })
            .collect()
    };
    let units: Vec<(usize, f64)> = (1..P).map(|q| (q, log[q] as f64 / cols as f64)).collect();
    let all: Vec<(usize, f64)> = (0..P).map(|q| (q, q as f64 / P as f64)).collect();
    let (mul_share, mul_order) = top_share(&power(1..cols, &units));
    let (add_share, _) = top_share(&power(1..P, &all));
    let peaks: Vec<String> =
        mul_order.iter().map(|&i| i + 1).filter(|&k| k <= cols / 2).take(4).map(|k| k.to_string()).collect();
    fields.push(format!("{mul_share:.4}"));
    fields.push(format!("{add_share:.4}"));
    fields.push(peaks.join(" "));
    // Each unit's row against its reconstruction from the mean and the 8 strongest multiplicative
    // frequencies: the three rows that the Fourier structure explains worst, `q:‖r − r̂‖/‖r‖`.
    let kept: Vec<usize> = std::iter::once(0).chain(mul_order[..8].iter().map(|&i| i + 1)).collect();
    let mut residual: Vec<(usize, f64)> = (1..P)
        .map(|q| {
            let j = log[q] as f64 / cols as f64;
            let (mut err, mut norm) = (0.0, 0.0);
            for d in 0..width {
                let fit: f64 = kept
                    .iter()
                    .map(|&k| {
                        let c = units.iter().fold((0.0, 0.0), |s, &(u, fraction)| {
                            let z = turn(-(k as f64) * fraction);
                            (s.0 + table[u * width + d] * z.0, s.1 + table[u * width + d] * z.1)
                        });
                        let z = turn(k as f64 * j);
                        (c.0 * z.0 - c.1 * z.1) / cols as f64
                    })
                    .sum();
                err += (table[q * width + d] - fit).powi(2);
                norm += table[q * width + d].powi(2);
            }
            (q, (err / norm).sqrt())
        })
        .collect();
    residual.sort_by(|x, y| y.1.total_cmp(&x.1));
    fields.push(residual[..3].iter().map(|(q, r)| format!("{q}:{r:.3}")).collect::<Vec<_>>().join(" "));
    fields.push(rank_one);
    fields.join(",")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kernel(readout: Readout) -> Vec<C> {
        let (_, log) = discrete_log();
        let phi = readout.values(&log);
        let inverse = |b: usize| (1..P).find(|i| b * i % P == 1).unwrap();
        (0..P).flat_map(|a| (1..P).map(move |b| a * inverse(b) % P)).map(|q| phi[q]).collect()
    }

    /// 5 is the least primitive root modulo 97, and the logarithm inverts its powers.
    #[test]
    fn five_generates_the_units() {
        let (g, log) = discrete_log();
        assert_eq!(g, 5);
        let mut x = 1;
        for j in 0..P - 1 {
            assert_eq!(log[x], j);
            x = x * g % P;
        }
    }

    /// The task's kernel is flat through `ψ_1`: 96 singular values `√97`, `r_eff = 96`; and of rank
    /// one through `χ_1`: one singular value `96`, `r_eff = 1`. The other 95 come out near `2·10⁻⁶`,
    /// square roots of rounding in the eigenvalues of `K* K`.
    #[test]
    fn task_kernels_are_flat_through_psi_and_rank_one_through_chi() {
        let flat = singular_values(&kernel(Readout::Add(1)), P, P - 1);
        assert!(flat.iter().all(|s| (s - 97f64.sqrt()).abs() < 1e-9), "{flat:?}");
        assert!((effective_rank(&kernel(Readout::Add(1)), P, P - 1) - 96.0).abs() < 1e-9);
        let one = singular_values(&kernel(Readout::Mul(1)), P, P - 1);
        assert!((one[0] - 96.0).abs() < 1e-9 && one[1..].iter().all(|s| s.abs() < 1e-5), "{:?}", &one[..3]);
        assert!((effective_rank(&kernel(Readout::Mul(1)), P, P - 1) - 1.0).abs() < 1e-5);
    }

    /// On a table of pseudo-random rows, `d[Δ] = 2 Σ_k p[k] (1 − cos 2πkΔ/96)` and `Σ_k p[k] = 1`.
    #[test]
    fn readout_distances_are_the_power_spectrum() {
        let width = 5;
        let table: Vec<f64> = (0..P * width).map(|i| ((i * 7919 + 17) % 113) as f64 / 56.0 - 1.0).collect();
        let (d, p) = readout_geometry(&table, width);
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        for delta in 0..P - 1 {
            let s: f64 = (0..P - 1)
                .map(|k| 2.0 * p[k] * (1.0 - (std::f64::consts::TAU * (k * delta) as f64 / 96.0).cos()))
                .sum();
            assert!((d[delta] - s).abs() < 1e-10, "{delta}: {} {s}", d[delta]);
        }
    }

    /// The rank-one fit of the task's kernel through `χ_1` is the kernel; after one cell is moved by
    /// 0.5 the largest distance from the fit is at that cell.
    #[test]
    fn rank_one_fit_finds_a_changed_cell() {
        let k = kernel(Readout::Mul(1));
        let distance = |k: &[C], fit: &[C], c: usize| (k[c].0 - fit[c].0).hypot(k[c].1 - fit[c].1);
        let fit = rank_one_fit(&k, P, P - 1);
        assert!((0..k.len()).all(|c| distance(&k, &fit, c) < 1e-9));
        let mut moved = k.clone();
        let cell = 92 * (P - 1);
        moved[cell].0 += 0.5;
        let fit = rank_one_fit(&moved, P, P - 1);
        let worst = (0..k.len()).max_by(|&x, &y| distance(&moved, &fit, x).total_cmp(&distance(&moved, &fit, y)));
        assert_eq!(worst, Some(cell));
    }
}
