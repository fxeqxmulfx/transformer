//! The operations of `src/Transformer/Rotate90/CapriMini/Grid` on digits, bit for bit, with the radii in ulps.
//!
//! A digit `D` stands for `(D - 2^(p + 10)) / 2^p`.

use crate::big::*;

pub const D: usize = 32;

/// Digits in padded slots.
#[derive(Clone)]
pub struct Mat {
    pub cols: usize,
    slot: usize,
    data: Vec<u64>,
}

impl Mat {
    pub fn zeros(rows: usize, cols: usize, n: usize) -> Self {
        let slot = n + 2 * PAD;
        Mat { cols, slot, data: vec![0; rows * cols * slot] }
    }
    pub fn at(&self, r: usize, c: usize) -> &[u64] {
        &self.data[(r * self.cols + c) * self.slot..][..self.slot]
    }
    pub fn digits(&self, r: usize, c: usize) -> &[u64] {
        &self.at(r, c)[PAD..self.slot - PAD]
    }
    pub fn digits_mut(&mut self, r: usize, c: usize) -> &mut [u64] {
        let s = self.slot;
        &mut self.data[(r * self.cols + c) * s + PAD..][..s - 2 * PAD]
    }
    pub fn set(&mut self, r: usize, c: usize, x: &Big) {
        let d = self.digits_mut(r, c);
        d.fill(0);
        d[..x.0.len()].copy_from_slice(&x.0);
    }
    pub fn big(&self, r: usize, c: usize) -> Big {
        Big::from(self.digits(r, c))
    }
    pub fn rows(&self) -> usize {
        self.data.len() / (self.cols * self.slot)
    }
    /// The sums of the columns, in lanes without carries.
    pub fn sums(&self) -> Vec<Vec<u64>> {
        let rows = self.rows();
        (0..self.cols).map(|c| lanes((0..rows).map(|r| self.digits(r, c)))).collect()
    }
    /// The sums of the rows, in lanes without carries.
    pub fn row_sum(&self, r: usize) -> Vec<u64> {
        lanes((0..self.cols).map(|c| self.digits(r, c)))
    }
}

pub fn lanes<'a>(xs: impl Iterator<Item = &'a [u64]>) -> Vec<u64> {
    let mut s = vec![];
    for x in xs {
        s.resize(s.len().max(x.len()), 0);
        s.iter_mut().zip(x).for_each(|(s, x)| *s += x);
    }
    s
}

/// The constants of a precision.
pub struct Grid {
    pub p: usize,
    pub e: usize,
    /// Digits of 27 bits per number.
    pub n: usize,
    half: Big,
    eps: Big,
    pub gain: Big,
    pub gain_up: u128,
    pub degree: usize,
    pub scale: usize,
}

/// A normalized vector.
pub struct Site {
    pub inv: Big,
    pub j: u128,
    pub rho: u128,
    pub out: Mat,
}

/// The number against one half of the range: its sign and distance.
pub struct Signed {
    pub positive: bool,
    pub size: Big,
}

impl Grid {
    pub fn new(p: usize) -> Self {
        // The smallest Taylor degree with its squarings.
        let mut best = (usize::MAX, 0, 0);
        for s in 1..200 {
            let (mut n, mut f) = (0, Big(vec![1]));
            // (n + 1)! 2^(s (n + 1)) >= 2^(p + s + 15)
            loop {
                f = f.small(n as u64 + 1);
                if f.shl(s * (n + 1)) >= Big::pow2(p + s + 15) {
                    break;
                }
                n += 1;
            }
            best = best.min((n + s, n, s));
        }
        let one = Big::pow2(2 * p);
        Grid {
            p,
            e: p + 10,
            n: (p + 12).div_ceil(BITS).next_multiple_of(8),
            half: Big::pow2(p + 10),
            eps: one.small(32).div_small(100000),
            gain: one.shr(3).sqrt(),
            gain_up: 1518500250,
            degree: best.1,
            scale: best.2,
        }
    }
    pub fn mat(&self, rows: usize, cols: usize) -> Mat {
        Mat::zeros(rows, cols, self.n)
    }
    fn acc_len(&self) -> usize {
        2 * self.n + 8
    }
    /// `linK`: the combination of the numbers `xs` with the coefficients, where `sx` and `sa` are their sums.
    #[allow(clippy::too_many_arguments)]
    pub fn lin<'a>(
        &self,
        acc: &mut Acc,
        terms: impl Iterator<Item = (&'a [u64], &'a [u64])>,
        sx: &[u64],
        sa: &[u64],
        out: &mut [u64],
    ) {
        acc.reset(self.acc_len());
        let mut m = 0;
        for (a, x) in terms {
            acc.addmul(a, x);
            m += 1;
        }
        acc.settle();
        acc.add_pow(1, self.e + self.p);
        acc.add_pow(m, 2 * self.e);
        acc.add_shifted(sx, self.e, -1);
        acc.add_shifted(sa, self.e, -1);
        self.close(acc, self.p, out);
    }
    /// Shift a sum right into digits below `2^(p + 11)`.
    fn close(&self, acc: &mut Acc, shift: usize, out: &mut [u64]) {
        assert!(acc.finish(), "a number is below its range");
        acc.shifted(shift, out);
        self.check(out);
    }
    fn check(&self, x: &[u64]) {
        let (d, b) = ((self.p + 11) / BITS, (self.p + 11) % BITS);
        assert!(
            x[d..].iter().enumerate().all(|(i, v)| if i == 0 { v >> b == 0 } else { *v == 0 }),
            "a number is above its range"
        );
    }
    /// `sumSq` of a row.
    pub fn sum_sq(&self, acc: &mut Acc, x: &Mat, r: usize) -> Big {
        acc.reset(self.acc_len());
        for c in 0..x.cols {
            acc.addmul(x.at(r, c), x.at(r, c));
        }
        acc.settle();
        acc.add_pow(x.cols as u64, 2 * self.e);
        acc.add_shifted(&x.row_sum(r), self.e + 1, -1);
        assert!(acc.finish());
        Big::from(acc.digits())
    }
    /// `nrmUpK` of a row.
    pub fn nrm_up(&self, acc: &mut Acc, x: &Mat, r: usize) -> u128 {
        let q = self.sum_sq(acc, x, r).shr(2 * self.p - 64).succ().u128();
        let mut y = 1u128 << 32;
        for _ in 0..40 {
            y = (y + q / y) >> 1;
        }
        assert!(q <= (y + 1) * (y + 1));
        y + 1
    }
    /// `normK` of a row.
    pub fn norm(&self, acc: &mut Acc, rho: u128, x: &Mat, r: usize) -> Site {
        let q = self.sum_sq(acc, x, r).add(&self.eps).shr(5);
        let root = q.sqrt();
        let inv = Big::pow2(2 * self.p).div(&root);
        let j = inv.shr(self.p - 32).u128() + 2;
        let rho_n = mul_up(rho, j) + 8192;
        let slack = root.sub(&Big::from(rho));
        assert!(Big::pow2(self.p + 32) <= slack.mul(&Big::from(j)) && j <= 1 << 42, "the inverse");
        assert!(Big::from(rho_n).shl(10) <= Big::pow2(self.p), "the radius");
        let mut out = self.mat(1, x.cols);
        self.scale(acc, &inv, x, r, &mut out);
        Site { inv, j, rho: rho_n, out }
    }
    /// `scaleK` of a row by a grid number.
    pub fn scale(&self, acc: &mut Acc, c: &Big, x: &Mat, r: usize, out: &mut Mat) {
        let cp = c.padded(0);
        for i in 0..x.cols {
            acc.reset(self.acc_len());
            acc.addmul(&cp, x.at(r, i));
            acc.settle();
            acc.add_pow(1, self.e + self.p);
            acc.add_shifted(&c.0, self.e, -1);
            self.close(acc, self.p, out.digits_mut(0, i));
        }
    }
    /// `addK` of a row and a row.
    pub fn add(&self, x: &Mat, rx: usize, y: &Mat, ry: usize) -> Mat {
        let mut out = self.mat(1, x.cols);
        for i in 0..x.cols {
            out.set(0, i, &x.big(rx, i).add(&y.big(ry, i)).sub(&self.half));
            self.check(out.digits(0, i));
        }
        out
    }
    /// `lin2K`: `c x + d y` for a grid number `c` and digits `d`.
    pub fn lin2(&self, acc: &mut Acc, c: &Big, d: &Big, x: &Mat, y: &Mat) -> Mat {
        let mut out = self.mat(1, x.cols);
        let (cp, dp) = (c.padded(0), d.padded(0));
        for i in 0..x.cols {
            acc.reset(self.acc_len());
            acc.addmul(&cp, x.at(0, i));
            acc.addmul(&dp, y.at(0, i));
            acc.settle();
            acc.add_pow(1, 2 * self.e);
            acc.add_pow(1, self.e + self.p);
            acc.add_shifted(y.digits(0, i), self.e, -1);
            acc.add_shifted(&c.0, self.e, -1);
            acc.add_shifted(&d.0, self.e, -1);
            self.close(acc, self.p, out.digits_mut(0, i));
        }
        out
    }
    pub fn signed(&self, x: &Big) -> Signed {
        Signed { positive: *x > self.half, size: x.abs_diff(&self.half) }
    }
    /// `reluK`, with a distance of each entry from zero of more than `rho`.
    pub fn relu(&self, rho: u128, y: &Mat) -> (Mat, Vec<bool>) {
        let mut out = y.clone();
        let mut on = vec![];
        let r = Big::from(rho);
        for i in 0..y.cols {
            let s = self.signed(&y.big(0, i));
            assert!(s.size > r, "an entry is at the kink");
            if !s.positive {
                out.set(0, i, &self.half);
            }
            on.push(s.positive);
        }
        (out, on)
    }
    /// `backK`: the adjoint of a site.
    #[allow(clippy::too_many_arguments)]
    pub fn back(
        &self,
        acc: &mut Acc,
        inv: &Big,
        j: u128,
        rho_n: u128,
        y: &Mat,
        rho: u128,
        size: u128,
        u: &Mat,
    ) -> (u128, Mat) {
        let (p, e) = (self.p, self.e);
        acc.reset(self.acc_len());
        for i in 0..y.cols {
            acc.addmul(y.at(0, i), u.at(0, i));
        }
        acc.settle();
        acc.add_pow(32, 2 * e);
        acc.add_shifted(&y.row_sum(0), e, -1);
        acc.add_shifted(&u.row_sum(0), e, -1);
        let sign = acc.finish();
        if !sign {
            acc.negate();
        }
        let dot = Big::from(acc.digits());
        let t = inv.mul(&dot);
        let one = Big::pow2(e + 2 * p + 5);
        let c = (if sign { one.sub(&t) } else { one.add(&t) }).shr(2 * p + 5);
        let rho_out = mul_up(rho + mul_up((17 * rho_n) >> 5, size) + size, j) + 13;
        (rho_out, self.lin2(acc, inv, &c, u, y))
    }
    /// `expN`, then `softK`: the cotangent of the logits of row 0 at the answer `t`.
    pub fn cotangent(&self, acc: &mut Acc, zeta: u128, t: usize, z: &Mat) -> Mat {
        let p = self.p;
        assert!(Big::from(zeta).shl(8) <= Big::pow2(p), "the radius of the logits");
        let h = self.scale + 7;
        let w = p + h + 8;
        let one = Big::pow2(w);
        let c = Big::pow2(p + 10).sub(&Big::pow2(p + 6));
        let lim = Big::pow2(p + 7);
        let n1 = (w + 2).div_ceil(BITS).next_multiple_of(8);
        let n2 = (w + 190).div_ceil(BITS).next_multiple_of(8);
        let mut es = vec![];
        let mut sum = Big::default();
        for q in 0..z.cols {
            let z = z.big(0, q);
            assert!(z >= c, "a logit is below -64");
            let x = z.sub(&c);
            assert!(x <= lim, "a logit is above 64");
            let r = x.shl(w - p).shr(h);
            let r = r.padded(n1);
            let mut t = one.padded(n1);
            for i in 0..self.degree {
                acc.reset(2 * n1 + 8);
                acc.addmul(&r, &t);
                acc.finish();
                acc.shifted(w, &mut t[PAD..PAD + n1]);
                div_small(&mut t[PAD..PAD + n1], (self.degree - i) as u64);
                // The quotient is below `2^w`, so the sum has no carry past its digit.
                t[PAD + w / BITS] += 1 << (w % BITS);
            }
            let mut t = Big::from(&t[PAD..PAD + n1]).padded(n2);
            for _ in 0..h {
                acc.reset(2 * n2 + 8);
                acc.addmul(&t, &t);
                acc.finish();
                acc.shifted(w, &mut t[PAD..PAD + n2]);
            }
            let e = Big::from(&t[PAD..PAD + n2]);
            sum = sum.add(&e);
            es.push(e);
        }
        let mut out = self.mat(1, z.cols);
        for (q, e) in es.iter().enumerate() {
            let mut d = self.half.add(&e.shl(p).div(&sum));
            if q == t {
                d = d.sub(&Big::pow2(p));
            }
            out.set(0, q, &d);
        }
        out
    }
}
