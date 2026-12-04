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
/// The certified norm exceeds the largest singular value by this share, `2^-10` unless
/// `MARGIN_LOG2` sets the exponent...
fn margin() -> f64 {
    static MARGIN: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *MARGIN.get_or_init(|| {
        2f64.powi(std::env::var("MARGIN_LOG2").map_or(-10, |v| v.parse().expect("MARGIN_LOG2 is an integer")))
    })
}
/// ...and by at least this much: the kernel's matrices differ from these by its rounding.
const FLOOR: f64 = 1.0 / 65536.0;
/// The share of the tolerance that rounding `W` may take, by the exact residual for the generator's
/// matrix; the rest is room for the kernel's own rounding of that matrix.
const TARGET: f64 = 0.5;

/// `‖M‖ ≤ s 2^-f`: `(s² − 2^(k+4)) I − MᵀM − WᵀW` lies within `2^k` of zero in every entry,
/// in units of `2^(-2f)`, for the digits `w` of `W`, row by row, all multiples of `2^g`.
pub struct Cert {
    pub s: u64,
    pub k: u32,
    pub g: u32,
    pub w: Vec<i64>,
}

/// A stream of bits, lowest first.
#[derive(Default)]
struct Bits {
    words: Vec<u64>,
    len: usize,
}

impl Bits {
    fn push(&mut self, v: u64, bits: u32) {
        for b in 0..bits {
            if self.len.is_multiple_of(64) {
                self.words.push(0);
            }
            self.words[self.len / 64] |= (v >> b & 1) << (self.len % 64);
            self.len += 1;
        }
    }

    /// `u` in the exponential-Golomb code of order `k`: with `q = ⌊u/2^k⌋ + 1` and
    /// `m = ⌊log₂ q⌋`, `m` zeros and a one, then `q − 2^m` in `m` bits and `u mod 2^k` in `k`.
    fn golomb(&mut self, u: u64, k: u32) {
        let q = (u >> k) + 1;
        let m = 63 - q.leading_zeros();
        self.push(1 << m, m + 1);
        self.push(q - (1 << m), m);
        self.push(u, k);
    }

    /// The entries `us` in the order of exponential-Golomb code that takes the fewest bits, after
    /// the order in 5 bits.
    fn group(&mut self, us: &[u64]) {
        let cost = |k: u32| us.iter().map(|&u| 2 * (63 - ((u >> k) + 1).leading_zeros()) + 1 + k).sum::<u32>();
        let k = (0..32).min_by_key(|&k| cost(k)).unwrap();
        self.push(k as u64, 5);
        us.iter().for_each(|&u| self.golomb(u, k));
    }
}

/// `x ↦ 2x` for `x ≥ 0` and `x ↦ −2x − 1` for `x < 0`.
fn zigzag(x: i64) -> u64 {
    if x >= 0 { 2 * x as u64 } else { (-2 * x - 1) as u64 }
}

impl Cert {
    /// The certified norm.
    pub fn value(&self) -> f64 {
        self.s as f64 / 2f64.powi(F)
    }

    /// The certificate as the export writes it: the word `s + 2^57 k`, then a stream of bits,
    /// lowest first, padded to whole words. The stream holds `g` in 7 bits; then the diagonal of
    /// `W 2^-g`, which is positive, as one group; then for each row `i < 15` the entries right of
    /// the diagonal, `2^-g W_ij` for `j > i`, mapped to `2x` or `−2x − 1` by sign, as a group. A
    /// group is the order `k` of an exponential-Golomb code in 5 bits and its entries in that
    /// code (`Bits::golomb`). The rest of `W` is zero.
    pub fn words(&self) -> Vec<u64> {
        let n = self.w.len().isqrt();
        let g = self.g;
        assert!(self.s < 1 << 57 && self.k < 128 && g < 128, "s {}, k {} or g {g} does not fit", self.s, self.k);
        assert!((0..n * n).all(|ij| (ij % n >= ij / n || self.w[ij] == 0) && self.w[ij] % (1 << g) == 0));
        let e = |i: usize, j: usize| self.w[i * n + j] >> g;
        let mut bits = Bits::default();
        bits.push(g as u64, 7);
        assert!((0..n).all(|i| e(i, i) >= 0));
        bits.group(&(0..n).map(|i| e(i, i) as u64).collect::<Vec<_>>());
        for i in 0..n - 1 {
            bits.group(&(i + 1..n).map(|j| zigzag(e(i, j))).collect::<Vec<_>>());
        }
        [vec![self.s | (self.k as u64) << 57], bits.words].concat()
    }
}

/// The scale `2^g` that keeps any matrix within an eighth of the tolerance: `g = k − 6 −
/// ⌈log₂ s⌉`, or 0. Rounding `W` to multiples of `2^g` moves each entry of `WᵀW` by at most
/// `2^(g−1)` times the 1-norms of two columns of `W`, each at most `4 s ≤ 2^(⌈log₂ s⌉ + 2)`,
/// plus `2^(2g+2)`: together at most `2^(k−3)`. `certify` starts from it.
pub fn scale(s: u64, k: u32) -> u32 {
    let log = 64 - (s - 1).leading_zeros();
    (k as i64 - 6 - log as i64).max(0) as u32
}

/// The largest entry of `(s² − t) I − MᵀM − WᵀW`, in exact integers for the digits of `m`, as a
/// share of the tolerance `2^k`.
pub fn residual_share(m: &[f64], cert: &Cert) -> f64 {
    share(&digits(m), cert.s, cert.k, &cert.w)
}

/// The digits of a matrix.
fn digits(m: &[f64]) -> Vec<i128> {
    m.iter().map(|x| (x * 2f64.powi(F)).round() as i128).collect()
}

/// `residual_share` for the digits `d` of the matrix and `w` of `W`.
fn share(d: &[i128], s: u64, k: u32, w: &[i64]) -> f64 {
    let n = w.len().isqrt();
    let (s, t) = (s as i128, 1i128 << (k + 4));
    let mut worst = 0i128;
    for i in 0..n {
        for j in 0..n {
            let gram: i128 =
                (0..n).map(|r| d[r * n + i] * d[r * n + j] + w[r * n + i] as i128 * w[r * n + j] as i128).sum();
            worst = worst.max((if i == j { s * s - t } else { 0 } - gram).abs());
        }
    }
    worst as f64 / 2f64.powi(k as i32)
}

/// The largest eigenvalue of a symmetric `n × n` matrix, by cyclic Jacobi rotations. They stop
/// once the off-diagonal entries hold less than `10⁻¹²` of the norm, which moves no eigenvalue
/// by more than that share, far below the margin; rounding keeps a tighter test from ever passing.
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

/// `s`, `k'` and the digits of `W` before rounding, for the `n × n` matrix `m`, row-major.
fn factor(m: &[f64], n: usize) -> (u64, u32, Vec<f64>) {
    let mut g = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            g[i * n + j] = (0..n).map(|r| m[r * n + i] * m[r * n + j]).sum();
        }
    }
    let lam = largest_eigenvalue(&g, n).max(0.0);
    let sigma = lam.sqrt();
    let sc = 2f64.powi(F);
    let s = ((sigma * (1.0 + margin())).max(sigma + FLOOR) * sc).ceil();
    let gap = (s * s - lam * sc * sc) / 2.0;
    let k = gap.log2().floor() as i32 - 4;
    assert!(k >= 0, "gap {gap}");
    let t = 2f64.powi(k + 4);
    let c: Vec<f64> =
        (0..n * n).map(|ij| if ij / n == ij % n { (s * s - t) / (sc * sc) } else { 0.0 } - g[ij]).collect();
    (s as u64, k as u32, cholesky_upper(&c, n).iter().map(|x| x * sc).collect())
}

/// The digits of `W`, rounded to multiples of `2^g`.
fn quantize(w: &[f64], g: u32) -> Vec<i64> {
    let unit = 2f64.powi(g as i32);
    w.iter().map(|x| ((x / unit).round() * unit) as i64).collect()
}

/// The norm `s 2^-f` that `certify` certifies, without rounding `W`.
pub fn certified_norm(m: &[f64], n: usize) -> f64 {
    factor(m, n).0 as f64 / 2f64.powi(F)
}

/// A certificate for the `n × n` matrix `m`, row-major. Its `W` is rounded as coarsely as keeps
/// the exact residual within `TARGET` of the tolerance, from `scale(s, k)` up.
pub fn certify(m: &[f64], n: usize) -> Cert {
    let (s, k, wf) = factor(m, n);
    let d = digits(m);
    let mut g = scale(s, k);
    let mut w = quantize(&wf, g);
    assert!(share(&d, s, k, &w) <= TARGET, "the guaranteed scale fails");
    loop {
        let coarser = quantize(&wf, g + 1);
        if share(&d, s, k, &coarser) > TARGET {
            return Cert { s, k, g, w };
        }
        (g, w) = (g + 1, coarser);
    }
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
            assert!(share <= TARGET, "{seed}: {share}");
            let mut g = vec![0.0; n * n];
            (0..n * n).for_each(|ij| g[ij] = (0..n).map(|r| m[r * n + ij / n] * m[r * n + ij % n]).sum());
            let sigma = largest_eigenvalue(&g, n).sqrt();
            assert!(cert.value() >= sigma && cert.value() <= sigma * (1.0 + 2.0 * margin()) + 2.0 * FLOOR, "{seed}");
            // Decode as `KronCommands.certRaw` does.
            let words = cert.words();
            let (s, k) = (words[0] % (1 << 57), (words[0] >> 57) as u32);
            assert_eq!((s, k), (cert.s, cert.k));
            let mut r = Reader { words: &words[1..], pos: 0 };
            let g = r.take(7) as u32;
            let mut w = vec![0i64; n * n];
            let kd = r.take(5) as u32;
            (0..n).for_each(|i| w[i * n + i] = (r.golomb(kd) as i64) << g);
            for i in 0..n - 1 {
                let kr = r.take(5) as u32;
                for j in i + 1..n {
                    let u = r.golomb(kr) as i64;
                    w[i * n + j] = (if u % 2 == 0 { u / 2 } else { -(u + 1) / 2 }) << g;
                }
            }
            assert_eq!(w, cert.w, "{seed}");
            assert_eq!(words.len(), 1 + r.pos.div_ceil(64), "{seed}");
        }
    }

    /// Reads a stream of bits as `Bits` writes it.
    struct Reader<'a> {
        words: &'a [u64],
        pos: usize,
    }

    impl Reader<'_> {
        fn take(&mut self, bits: u32) -> u64 {
            let mut v = 0;
            for b in 0..bits {
                v |= (self.words[self.pos / 64] >> (self.pos % 64) & 1) << b;
                self.pos += 1;
            }
            v
        }

        fn golomb(&mut self, k: u32) -> u64 {
            let mut m = 0;
            while self.take(1) == 0 {
                m += 1;
            }
            let q = (1 << m) + self.take(m);
            ((q - 1) << k) + self.take(k)
        }
    }
}
