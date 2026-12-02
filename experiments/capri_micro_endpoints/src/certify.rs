//! Norm certificates for the kernel benchmark's second version (`scripts/CapriMicroBound/Kron.lean`).
//!
//! The kernel does not search for a matrix's norm; it checks a claim `‖M‖ ≤ s 2^-f` against a
//! certificate made here. With `G = MᵀM` and the largest eigenvalue `λ` of `G`, `s` lies a
//! little above `√λ`. Then `(s² − t) I − G` is positive definite for a `t` below the gap, and
//! its Cholesky factor `W`, rounded to digits, makes `(s² − t) I − MᵀM − WᵀW` small in every
//! entry. The kernel checks that every entry lies within `t/16` of zero. Then
//! `s² I − MᵀM ⪰ WᵀW + t I − (t/16)·16 I ⪰ 0` whatever `W` is.
//!
//! A row's norm needs no certificate: the kernel squares and sums its 16 digits and compares
//! the sum with `v²`.

/// Fractional bits of the kernel's fixed point.
pub const F: i32 = 32;
/// The certified norm exceeds the largest singular value by this share...
const MARGIN: f64 = 1.0 / 1024.0;
/// ...and by at least this much: the kernel's matrices differ from these by its rounding.
const FLOOR: f64 = 1.0 / 65536.0;

/// `‖M‖ ≤ s 2^-f`: `(s² − 2^(k+4)) I − MᵀM − WᵀW` lies within `2^k` of zero in every entry,
/// in units of `2^(-2f)`, for the digits `w` of `W`, row by row.
pub struct Cert {
    pub s: u64,
    pub k: u32,
    pub w: Vec<i64>,
}

impl Cert {
    /// The certified norm.
    pub fn value(&self) -> f64 {
        self.s as f64 / 2f64.powi(F)
    }

    /// The certificate as the export writes it: the word `s + 2^57 k`, then a bit stream, lowest
    /// bit first, padded to whole words: the width `B` of an entry in 6 bits, then the entries
    /// `W_ij 2^-g` of the upper triangle, `i ≤ j`, row by row, each in `B` bits of two's
    /// complement. The rest of `W` is zero, and `g = scale(s, k)`.
    pub fn words(&self) -> Vec<u64> {
        let n = self.w.len().isqrt();
        let g = scale(self.s, self.k);
        assert!(self.s < 1 << 57 && self.k < 128, "s {} or k {} does not fit", self.s, self.k);
        assert!((0..n * n).all(|ij| (ij % n >= ij / n || self.w[ij] == 0) && self.w[ij] % (1 << g) == 0));
        let entries: Vec<i64> = (0..n).flat_map(|i| (i..n).map(move |j| (i, j))).map(|(i, j)| self.w[i * n + j] >> g).collect();
        let width = 1 + entries.iter().map(|e| 64 - e.unsigned_abs().leading_zeros()).max().unwrap_or(0);
        assert!(width < 64);
        let mut out = vec![0u64; (6 + entries.len() * width as usize).div_ceil(64)];
        let mut pos = 0;
        let mut push = |v: u64, bits: u32| {
            for b in 0..bits {
                out[pos / 64] |= (v >> b & 1) << (pos % 64);
                pos += 1;
            }
        };
        push(width as u64, 6);
        entries.iter().for_each(|&e| push(e as u64, width));
        [vec![self.s | (self.k as u64) << 57], out].concat()
    }
}

/// The scale `2^g` of the digits of `W`: `g = k − 6 − ⌈log₂ s⌉`, or 0. Rounding `W` to multiples
/// of `2^g` moves each entry of `WᵀW` by at most `2^(g−1)` times the 1-norms of two columns of
/// `W`, each at most `4 s ≤ 2^(⌈log₂ s⌉ + 2)`, plus `2^(2g+2)`: together at most `2^(k−3)`, an
/// eighth of the tolerance.
pub fn scale(s: u64, k: u32) -> u32 {
    let log = 64 - (s - 1).leading_zeros();
    (k as i64 - 6 - log as i64).max(0) as u32
}

/// The largest entry of `(s² − t) I − MᵀM − WᵀW`, in exact integers for the digits of `m`, as a
/// share of the tolerance `2^k`.
pub fn residual_share(m: &[f64], cert: &Cert) -> f64 {
    let n = cert.w.len().isqrt();
    let d: Vec<i128> = m.iter().map(|x| (x * 2f64.powi(F)).round() as i128).collect();
    let (s, t) = (cert.s as i128, 1i128 << (cert.k + 4));
    let mut worst = 0i128;
    for i in 0..n {
        for j in 0..n {
            let gram: i128 = (0..n).map(|r| d[r * n + i] * d[r * n + j] + cert.w[r * n + i] as i128 * cert.w[r * n + j] as i128).sum();
            worst = worst.max((if i == j { s * s - t } else { 0 } - gram).abs());
        }
    }
    worst as f64 / 2f64.powi(cert.k as i32)
}


/// The largest eigenvalue of a symmetric `n × n` matrix, by cyclic Jacobi rotations. They stop
/// once the off-diagonal entries hold less than `10⁻¹²` of the norm, which moves no eigenvalue
/// by more than that share, far below `MARGIN`; rounding keeps a tighter test from ever passing.
pub fn largest_eigenvalue(g: &[f64], n: usize) -> f64 {
    let mut a = g.to_vec();
    for _ in 0..100 {
        let off: f64 = (0..n * n).filter(|ij| ij / n != ij % n).map(|ij| a[ij].powi(2)).sum();
        let diag: f64 = (0..n).map(|i| a[i * n + i].powi(2)).sum();
        if off <= 1e-24 * diag {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                if apq == 0.0 {
                    continue;
                }
                let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let (c, s) = (1.0 / (t * t + 1.0).sqrt(), t / (t * t + 1.0).sqrt());
                for k in 0..n {
                    let (akp, akq) = (a[k * n + p], a[k * n + q]);
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[p * n + k], a[q * n + k]);
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
            }
        }
    }
    (0..n).map(|i| a[i * n + i]).fold(f64::NEG_INFINITY, f64::max)
}

/// The upper triangular `W` with `WᵀW = C` for a positive definite `C`.
fn cholesky_upper(c: &[f64], n: usize) -> Vec<f64> {
    let mut l = vec![0.0f64; n * n];
    for j in 0..n {
        let d = c[j * n + j] - (0..j).map(|k| l[j * n + k].powi(2)).sum::<f64>();
        assert!(d > 0.0, "not positive definite at {j}: {d}");
        let ljj = d.sqrt();
        l[j * n + j] = ljj;
        for i in j + 1..n {
            l[i * n + j] = (c[i * n + j] - (0..j).map(|k| l[i * n + k] * l[j * n + k]).sum::<f64>()) / ljj;
        }
    }
    (0..n * n).map(|ij| l[(ij % n) * n + ij / n]).collect()
}

/// A certificate for the `n × n` matrix `m`, row-major.
pub fn certify(m: &[f64], n: usize) -> Cert {
    let mut g = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            g[i * n + j] = (0..n).map(|r| m[r * n + i] * m[r * n + j]).sum();
        }
    }
    let lam = largest_eigenvalue(&g, n).max(0.0);
    let sigma = lam.sqrt();
    let sc = 2f64.powi(F);
    let s = ((sigma * (1.0 + MARGIN)).max(sigma + FLOOR) * sc).ceil();
    let gap = (s * s - lam * sc * sc) / 2.0;
    let k = gap.log2().floor() as i32 - 4;
    assert!(k >= 0, "gap {gap}");
    let t = 2f64.powi(k + 4);
    let c: Vec<f64> = (0..n * n).map(|ij| if ij / n == ij % n { (s * s - t) / (sc * sc) } else { 0.0 } - g[ij]).collect();
    let (s, k) = (s as u64, k as u32);
    let unit = 2f64.powi(scale(s, k) as i32);
    let w = cholesky_upper(&c, n).iter().map(|x| ((x * sc / unit).round() * unit) as i64).collect();
    Cert { s, k, w }
}

/// A bound `v 2^-f` on the norm of a row, with room for the kernel's rounding of a row whose
/// error scales with `scale`.
pub fn row_bound(x: &[f64], scale: f64) -> u64 {
    let norm = x.iter().map(|v| v * v).sum::<f64>().sqrt();
    ((norm * (1.0 + 1.0 / 1048576.0) + (1.0 + scale) / 1048576.0) * 2f64.powi(F)).ceil() as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The certificate passes the kernel's test in exact integers with room to spare, its norm
    /// lies just above the largest singular value, and its words give back its digits.
    #[test]
    fn certificates_pass_the_kernels_test() {
        let n = 16;
        for seed in 0..20u64 {
            let scale_of = [1e-6, 1e-3, 1.0, 30.0][seed as usize % 4];
            let m: Vec<f64> = (0..n * n)
                .map(|i| ((((i as u64 + 3) * (seed + 11) * 2654435761) % 1000) as f64 - 499.5) / 500.0 * scale_of)
                .collect();
            let cert = certify(&m, n);
            let share = residual_share(&m, &cert);
            assert!(share <= 0.25, "{seed}: {share}");
            let mut g = vec![0.0; n * n];
            (0..n * n).for_each(|ij| g[ij] = (0..n).map(|r| m[r * n + ij / n] * m[r * n + ij % n]).sum());
            let sigma = largest_eigenvalue(&g, n).sqrt();
            assert!(cert.value() >= sigma && cert.value() <= sigma * (1.0 + 2.0 * MARGIN) + 2.0 * FLOOR, "{seed}");
            // Decode as `KronCommands.certRaw` does.
            let words = cert.words();
            let (s, k) = (words[0] % (1 << 57), (words[0] >> 57) as u32);
            assert_eq!((s, k), (cert.s, cert.k));
            let bit = |p: usize| (words[1 + p / 64] >> (p % 64) & 1) as i64;
            let width = (0..6).map(|b| bit(b) << b).sum::<i64>() as usize;
            let mut t = 0;
            for i in 0..n {
                for j in 0..n {
                    let w = if j < i {
                        0
                    } else {
                        let raw: i64 = (0..width).map(|b| bit(6 + width * t + b) << b).sum();
                        t += 1;
                        (if raw >= 1 << (width - 1) { raw - (1 << width) } else { raw }) << scale(s, k)
                    };
                    assert_eq!(w, cert.w[i * n + j], "{seed} ({i}, {j})");
                }
            }
            assert_eq!(words.len(), 1 + (6 + 136 * width).div_ceil(64));
        }
    }
}
