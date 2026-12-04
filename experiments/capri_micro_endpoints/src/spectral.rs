//! The character feature table of `divisionFeature` and its nuclear-norm excess over the best
//! completion of the observed cells.
//!
//! The excess `‖X‖_* - min {‖Y‖_* : Y = X on Ω}` is bounded above by `‖X‖_* - Re⟨W, X⟩` for
//! every `W` supported on `Ω` with `‖W‖_op ≤ 1`. ADMM on the completion problem supplies such a
//! `W` from its multiplier, and a feasible completion `Z` bounds the minimum from above.

use std::ops::{Add, Mul, Sub};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct C {
    pub re: f64,
    pub im: f64,
}

impl C {
    pub const ZERO: C = C { re: 0.0, im: 0.0 };
    pub fn new(re: f64, im: f64) -> C {
        C { re, im }
    }
    pub fn conj(self) -> C {
        C::new(self.re, -self.im)
    }
    pub fn norm2(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
    pub fn abs(self) -> f64 {
        self.norm2().sqrt()
    }
    pub fn scale(self, s: f64) -> C {
        C::new(s * self.re, s * self.im)
    }
}

impl Add for C {
    type Output = C;
    fn add(self, o: C) -> C {
        C::new(self.re + o.re, self.im + o.im)
    }
}

impl Sub for C {
    type Output = C;
    fn sub(self, o: C) -> C {
        C::new(self.re - o.re, self.im - o.im)
    }
}

impl Mul for C {
    type Output = C;
    fn mul(self, o: C) -> C {
        C::new(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    }
}

pub const ROWS: usize = 97;
pub const COLS: usize = 96;

/// A 97 × 96 complex matrix, row-major.
pub type Mat = Vec<C>;

/// The character with `χ(5) = exp(2πi/96)` and `χ(0) = 0`; 5 generates the units mod 97.
pub fn character() -> [C; ROWS] {
    let mut chi = [C::ZERO; ROWS];
    let mut g = 1usize;
    for k in 0..96 {
        let angle = 2.0 * std::f64::consts::PI * k as f64 / 96.0;
        chi[g] = C::new(angle.cos(), angle.sin());
        g = g * 5 % 97;
    }
    assert_eq!(g, 1);
    chi
}

/// Singular values with left and right singular vectors, by one-sided Jacobi:
/// `m = u · diag(s) · vᴴ`, with `u` as 96 columns of length 97 and `v` as 96 columns of length 96.
pub struct Svd {
    pub s: Vec<f64>,
    pub u: Vec<Vec<C>>,
    pub v: Vec<Vec<C>>,
}

pub fn svd(m: &Mat) -> Svd {
    let mut a: Vec<Vec<C>> = (0..COLS).map(|j| (0..ROWS).map(|i| m[i * COLS + j]).collect()).collect();
    let mut v: Vec<Vec<C>> =
        (0..COLS).map(|j| (0..COLS).map(|i| if i == j { C::new(1.0, 0.0) } else { C::ZERO }).collect()).collect();
    for _sweep in 0..80 {
        let mut rotated = false;
        for p in 0..COLS {
            for q in p + 1..COLS {
                let (alpha, beta, gamma) = {
                    let (x, y) = (&a[p], &a[q]);
                    let mut g = C::ZERO;
                    let (mut al, mut be) = (0.0, 0.0);
                    for k in 0..ROWS {
                        al += x[k].norm2();
                        be += y[k].norm2();
                        g = g + x[k].conj() * y[k];
                    }
                    (al, be, g)
                };
                let g = gamma.abs();
                if g <= 1e-15 * (alpha * beta).sqrt() || g == 0.0 {
                    continue;
                }
                rotated = true;
                let e = C::new(gamma.re / g, -gamma.im / g);
                let zeta = (beta - alpha) / (2.0 * g);
                let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;
                let rotate = |cols: &mut Vec<Vec<C>>| {
                    let (lo, hi) = cols.split_at_mut(q);
                    let (x, y) = (&mut lo[p], &mut hi[0]);
                    for k in 0..x.len() {
                        let (xp, yq) = (x[k], e * y[k]);
                        x[k] = xp.scale(c) - yq.scale(s);
                        y[k] = xp.scale(s) + yq.scale(c);
                    }
                };
                rotate(&mut a);
                rotate(&mut v);
            }
        }
        if !rotated {
            break;
        }
    }
    let mut s = Vec::with_capacity(COLS);
    let mut u = Vec::with_capacity(COLS);
    for col in &a {
        let sigma = col.iter().map(|z| z.norm2()).sum::<f64>().sqrt();
        s.push(sigma);
        u.push(if sigma > 0.0 { col.iter().map(|z| z.scale(1.0 / sigma)).collect() } else { vec![C::ZERO; ROWS] });
    }
    Svd { s, u, v }
}

pub fn nuclear(m: &Mat) -> f64 {
    svd(m).s.iter().sum()
}

pub fn operator(m: &Mat) -> f64 {
    svd(m).s.iter().cloned().fold(0.0, f64::max)
}

/// Singular value thresholding: shrink every singular value by `tau`.
fn shrink(m: &Mat, tau: f64) -> (Mat, f64) {
    let d = svd(m);
    let mut out = vec![C::ZERO; ROWS * COLS];
    let mut kept = 0.0;
    for j in 0..COLS {
        let sigma = d.s[j] - tau;
        if sigma <= 0.0 {
            continue;
        }
        kept += sigma;
        for r in 0..ROWS {
            let ur = d.u[j][r].scale(sigma);
            for c in 0..COLS {
                out[r * COLS + c] = out[r * COLS + c] + ur * d.v[j][c].conj();
            }
        }
    }
    (out, kept)
}

pub fn inner(w: &Mat, x: &Mat) -> f64 {
    w.iter().zip(x).map(|(a, b)| (a.conj() * *b).re).sum()
}

/// The result of the completion search.
pub struct Excess {
    /// `‖X‖_*`.
    pub nuclear: f64,
    /// A feasible completion's nuclear norm: an upper bound on the minimum.
    pub upper: f64,
    /// `Re⟨W, X⟩` for a dual certificate `W`: a lower bound on the minimum.
    pub lower: f64,
    /// The dual certificate, supported on the observed cells with operator norm at most one.
    pub certificate: Mat,
}

/// Bound the minimum nuclear norm over matrices that agree with `x` where `observed` holds.
pub fn excess(x: &Mat, observed: &[bool], iterations: usize, rho: f64) -> Excess {
    let nuclear = nuclear(x);
    let mut z = x.clone();
    let mut lambda = vec![C::ZERO; ROWS * COLS];
    let (mut upper, mut lower) = (nuclear, f64::NEG_INFINITY);
    let mut certificate = vec![C::ZERO; ROWS * COLS];
    for it in 0..iterations {
        let arg: Mat = z.iter().zip(&lambda).map(|(a, l)| *a - l.scale(1.0 / rho)).collect();
        let (y, _) = shrink(&arg, 1.0 / rho);
        for k in 0..ROWS * COLS {
            z[k] = if observed[k] { x[k] } else { y[k] + lambda[k].scale(1.0 / rho) };
        }
        for k in 0..ROWS * COLS {
            lambda[k] = lambda[k] + (y[k] - z[k]).scale(rho);
            if !observed[k] {
                lambda[k] = C::ZERO;
            }
        }
        if it % 10 == 9 || it + 1 == iterations {
            upper = upper.min(self::nuclear(&z));
            let w: Mat = lambda.iter().map(|l| l.scale(-1.0)).collect();
            let norm = operator(&w).max(1.0);
            let w: Mat = w.iter().map(|l| l.scale(1.0 / norm)).collect();
            let bound = inner(&w, x);
            if bound > lower {
                lower = bound;
                certificate = w;
            }
        }
    }
    Excess { nuclear, upper, lower, certificate }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rank_one(u: &[C], v: &[C]) -> Mat {
        let mut m = vec![C::ZERO; ROWS * COLS];
        for r in 0..ROWS {
            for c in 0..COLS {
                m[r * COLS + c] = u[r] * v[c].conj();
            }
        }
        m
    }

    #[test]
    fn svd_reconstructs() {
        let mut state = 3u64;
        let mut rnd = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let m: Mat = (0..ROWS * COLS).map(|_| C::new(rnd(), rnd())).collect();
        let d = svd(&m);
        for r in 0..ROWS {
            for c in 0..COLS {
                let mut z = C::ZERO;
                for j in 0..COLS {
                    z = z + d.u[j][r].scale(d.s[j]) * d.v[j][c].conj();
                }
                assert!((z - m[r * COLS + c]).abs() < 1e-11);
            }
        }
    }

    #[test]
    fn rank_one_character_table_has_norm_96() {
        let chi = character();
        let cols: Vec<C> = (1..97).map(|b| chi[b]).collect();
        let t = rank_one(&chi, &cols);
        assert!((nuclear(&t) - 96.0).abs() < 1e-9);
    }
}
