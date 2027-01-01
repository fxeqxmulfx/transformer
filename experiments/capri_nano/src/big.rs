//! Naturals in digits of 27 bits, one per 64-bit lane, with AVX2 products that delay their carries.
//!
//! A padded slice holds `PAD` zero lanes, the digits and `PAD` zero lanes.

pub const BITS: usize = 27;
pub const MASK: u64 = (1 << BITS) - 1;
pub const PAD: usize = 8;

#[kernite_macros::kernels]
pub mod kernels {
    /// Accumulate one block of eight digits against a factor padded on both sides.
    pub extern "sysv64" fn addmul(accumulator: &mut [u64], block: &[u64; 8], factor: &[u64]) {
        let digits: [ymm; 8];
        for lane in 0..8 {
            vpbroadcastq(digits[lane], [block + 8 * lane]);
        }
        let (index, end): (gpr, gpr);
        zero(index);
        label(step);
        lea(end, [index + 4]);
        cmp(end, accumulator.len);
        ja(done);
        lea(end, [index + 12]);
        cmp(end, factor.len);
        ja(done);
        let sum: ymm;
        vmovdqu(sum, [accumulator + index * 8]);
        for lane in 0..8 {
            let product: ymm;
            vpmuludq(product, digits[lane], [factor + index * 8 + 8 * (8 - lane)]);
            vpaddq(sum, sum, product);
        }
        vmovdqu([accumulator + index * 8], sum);
        add(index, 4);
        jmp(step);
        label(done);
    }

    /// Carry from high to low. The first lane is the read-only predecessor of the first vector.
    pub extern "sysv64" fn carry(lanes: &mut [u64]) {
        let (mask, index): (ymm, gpr);
        vmovdqu(mask, [[(1u64 << 27) - 1; 4]]);
        mov(index, lanes.len);
        label(top);
        cmp(index, 5);
        jb(done);
        sub(index, 5);
        let (low, high): (ymm, ymm);
        vpand(low, mask, [lanes + index * 8 + 8]);
        vmovdqu(high, [lanes + index * 8]);
        vpsrlq(high, high, 27);
        vpaddq(low, low, high);
        vmovdqu([lanes + index * 8 + 8], low);
        inc(index);
        jmp(top);
        label(done);
    }
}

/// A sum of products and shifted numbers, in lanes with delayed carries. Between full passes of carries the
/// lanes are signed.
pub struct Acc {
    lanes: Vec<u64>,
    len: usize,
    load: usize,
}

impl Acc {
    pub fn new() -> Self {
        Acc { lanes: vec![], len: 0, load: 0 }
    }
    /// Zero, with room for `len` digits.
    pub fn reset(&mut self, len: usize) {
        self.len = len.next_multiple_of(4) + 4;
        self.load = 0;
        self.lanes.clear();
        self.lanes.resize(self.len + 3 * PAD, 0);
    }
    /// Add `a b` of padded slices; the lanes must not hold subtractions without carries.
    pub fn addmul(&mut self, a: &[u64], b: &[u64]) {
        let (na, nb) = ((a.len() - 2 * PAD).next_multiple_of(8), b.len() - 2 * PAD);
        let cols = (nb + 8).div_ceil(4);
        assert!(na + 4 * cols <= self.len + 2 * PAD && na > 0 && nb > 0);
        let small = na.min(nb + 8);
        self.load += small;
        if self.load > 1000 {
            self.pass();
            self.load = small;
        }
        let mut padded;
        let factor = if nb.is_multiple_of(4) {
            b
        } else {
            padded = b.to_vec();
            padded.resize(PAD + 4 * cols, 0);
            &padded
        };
        for (index, block) in a[PAD..][..na].as_chunks::<8>().0.iter().enumerate() {
            kernels::addmul(&mut self.lanes[PAD + 8 * index..][..4 * cols], block, factor);
        }
    }
    fn pass(&mut self) {
        let end = self.lanes.len() - PAD;
        kernels::carry(&mut self.lanes[PAD - 1..end]);
    }
    /// Add `2^shift k` for a small `k`.
    pub fn add_pow(&mut self, k: u64, shift: usize) {
        self.lanes[PAD + shift / BITS] += k << (shift % BITS);
    }
    /// Add or subtract `2^shift` times lanes below `2^36`.
    pub fn add_shifted(&mut self, x: &[u64], shift: usize, sign: i64) {
        let (d, b) = (PAD + shift / BITS, shift % BITS);
        let x = trim(x);
        for (l, x) in self.lanes[d..d + x.len()].iter_mut().zip(x) {
            *l = (*l as i64 + sign * ((x << b) as i64)) as u64;
        }
    }
    /// Make room for lanes of subtractions.
    pub fn settle(&mut self) {
        self.pass();
        self.load = 0;
    }
    /// All carries; returns whether the number is not negative.
    pub fn finish(&mut self) -> bool {
        let mut c = 0i64;
        for l in &mut self.lanes[PAD..] {
            c += *l as i64;
            *l = c as u64 & MASK;
            c >>= BITS;
        }
        c >= 0
    }
    /// Negate a finished negative number.
    pub fn negate(&mut self) {
        let mut c = 0i64;
        for l in &mut self.lanes[PAD..] {
            c -= *l as i64;
            *l = c as u64 & MASK;
            c >>= BITS;
        }
    }
    pub fn digits(&self) -> &[u64] {
        &self.lanes[PAD..]
    }
    /// The finished number shifted right, into digits that must hold it.
    pub fn shifted(&self, shift: usize, out: &mut [u64]) {
        shr_into(self.digits(), shift, out);
    }
}

/// Without the zeros at the top.
pub fn trim(x: &[u64]) -> &[u64] {
    let n = x.iter().rposition(|d| *d != 0).map_or(0, |i| i + 1);
    &x[..n]
}

/// `x >> shift`, into digits that must hold it.
pub fn shr_into(x: &[u64], shift: usize, out: &mut [u64]) {
    let (d, b) = (shift / BITS, shift % BITS);
    let at = |i: usize| x.get(i).copied().unwrap_or(0);
    for (j, o) in out.iter_mut().enumerate() {
        *o = (at(d + j) >> b) | ((at(d + j + 1) << (BITS - b)) & MASK);
    }
    let top = d + out.len();
    assert!(at(top) >> b == 0 && x.iter().skip(top + 1).all(|v| *v == 0), "the digits do not hold the number");
}

/// A natural with no zeros at the top.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Big(pub Vec<u64>);

impl From<u128> for Big {
    fn from(mut x: u128) -> Self {
        let mut v = vec![];
        while x > 0 {
            v.push(x as u64 & MASK);
            x >>= BITS;
        }
        Big(v)
    }
}

impl From<&[u64]> for Big {
    fn from(x: &[u64]) -> Self {
        Big(trim(x).to_vec())
    }
}

impl Ord for Big {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.0.len().cmp(&o.0.len()).then_with(|| self.0.iter().rev().cmp(o.0.iter().rev()))
    }
}

impl PartialOrd for Big {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}

impl Big {
    pub fn pow2(k: usize) -> Self {
        let mut v = vec![0; k / BITS + 1];
        v[k / BITS] = 1 << (k % BITS);
        Big(v)
    }
    pub fn bits(&self) -> usize {
        self.0.last().map_or(0, |t| self.0.len() * BITS - (t.leading_zeros() as usize - (64 - BITS)))
    }
    pub fn u128(&self) -> u128 {
        assert!(self.bits() <= 127);
        self.0.iter().rev().fold(0, |a, d| (a << BITS) | u128::from(*d))
    }
    pub fn log2(&self) -> f64 {
        let k = self.bits().saturating_sub(60);
        (self.shr(k).u128() as f64).log2() + k as f64
    }
    /// The digits with padding and at least `n` places.
    pub fn padded(&self, n: usize) -> Vec<u64> {
        let mut v = vec![0; n.max(self.0.len()).max(1).next_multiple_of(4) + 2 * PAD];
        v[PAD..PAD + self.0.len()].copy_from_slice(&self.0);
        v
    }
    pub fn add(&self, o: &Big) -> Big {
        let n = self.0.len().max(o.0.len()) + 1;
        let (mut v, mut c) = (Vec::with_capacity(n), 0);
        for i in 0..n {
            c += self.0.get(i).unwrap_or(&0) + o.0.get(i).unwrap_or(&0);
            v.push(c & MASK);
            c >>= BITS;
        }
        Big::from(&v[..])
    }
    /// `self - o`, which must not be negative.
    pub fn sub(&self, o: &Big) -> Big {
        let (mut v, mut c) = (Vec::with_capacity(self.0.len()), 0i64);
        for (i, &a) in self.0.iter().enumerate() {
            c += a as i64 - *o.0.get(i).unwrap_or(&0) as i64;
            v.push(c as u64 & MASK);
            c >>= BITS;
        }
        assert!(c == 0 && o.0.len() <= self.0.len(), "negative difference");
        Big::from(&v[..])
    }
    pub fn abs_diff(&self, o: &Big) -> Big {
        if self >= o { self.sub(o) } else { o.sub(self) }
    }
    pub fn mul(&self, o: &Big) -> Big {
        if self.0.is_empty() || o.0.is_empty() {
            return Big::default();
        }
        let (a, b) = if self.0.len() < o.0.len() { (self, o) } else { (o, self) };
        let (a, b) = (a.padded(0), b.padded(0));
        let mut acc = Acc::new();
        acc.reset(a.len() + b.len() - 4 * PAD + 2 * PAD);
        acc.addmul(&a, &b);
        acc.finish();
        Big::from(acc.digits())
    }
    pub fn small(&self, k: u64) -> Big {
        self.mul(&Big::from(u128::from(k)))
    }
    pub fn shl(&self, k: usize) -> Big {
        if self.0.is_empty() {
            return Big::default();
        }
        let (d, b) = (k / BITS, k % BITS);
        let mut v = vec![0; d];
        let mut c = 0;
        for x in &self.0 {
            v.push(((x << b) | c) & MASK);
            c = x >> (BITS - b);
        }
        v.push(c);
        Big::from(&v[..])
    }
    pub fn shr(&self, k: usize) -> Big {
        let n = (self.0.len() + 1).saturating_sub(k / BITS);
        let mut v = vec![0; n];
        shr_into(&self.0, k, &mut v);
        Big::from(&v[..])
    }
    pub fn succ(&self) -> Big {
        self.add(&Big(vec![1]))
    }
    /// Division by a small number.
    pub fn div_small(&self, k: u64) -> Big {
        let mut v = self.0.clone();
        div_small(&mut v, k);
        Big::from(&v[..])
    }
    /// The quotient.
    pub fn div(&self, o: &Big) -> Big {
        assert!(!o.0.is_empty());
        if o.0.len() == 1 {
            return self.div_small(o.0[0]);
        }
        if self < o {
            return Big::default();
        }
        // Knuth's algorithm D with two digits for the estimate.
        let s = BITS - (64 - o.0.last().unwrap().leading_zeros() as usize);
        let v = o.shl(s);
        let mut u = self.shl(s).0;
        u.push(0);
        let n = v.0.len();
        while u.len() < n + 2 {
            u.push(0);
        }
        let (h, g) = (v.0[n - 1], v.0[n - 2]);
        let mut q = vec![0; u.len() - n];
        for j in (0..u.len() - n).rev() {
            let top = (u[j + n] << BITS) | u[j + n - 1];
            let (mut e, mut r) = (top / h, top % h);
            while e > MASK || e * g > ((r << BITS) | u[j + n - 2]) {
                e -= 1;
                r += h;
                if r > MASK {
                    break;
                }
            }
            if e > 0 {
                let mut c = 0i64;
                for (x, y) in u[j..j + n].iter_mut().zip(&v.0) {
                    c += *x as i64 - (e * y) as i64;
                    *x = c as u64 & MASK;
                    c >>= BITS;
                }
                c += u[j + n] as i64;
                u[j + n] = c as u64 & MASK;
                if c < 0 {
                    e -= 1;
                    let mut c = 0;
                    for (x, y) in u[j..j + n].iter_mut().zip(&v.0) {
                        c += *x + y;
                        *x = c & MASK;
                        c >>= BITS;
                    }
                    u[j + n] = (u[j + n] + c) & MASK;
                }
            }
            q[j] = e;
        }
        Big::from(&q[..])
    }
    /// `⌈self / o⌉`.
    pub fn div_up(&self, o: &Big) -> Big {
        let q = self.div(o);
        if q.mul(o) == *self { q } else { q.succ() }
    }
    /// The integer square root.
    pub fn sqrt(&self) -> Big {
        let b = self.bits();
        if b <= 100 {
            let q = self.u128();
            let mut r = (q as f64).sqrt() as u128;
            while r * r > q {
                r -= 1;
            }
            while (r + 1) * (r + 1) <= q {
                r += 1;
            }
            return Big::from(r);
        }
        let k = b / 4;
        let x = self.shr(2 * k).sqrt().succ().shl(k);
        let mut r = x.add(&self.div(&x)).shr(1);
        while r.mul(&r) > *self {
            r = r.sub(&Big(vec![1]));
        }
        loop {
            let s = r.succ();
            if s.mul(&s) > *self {
                return r;
            }
            r = s;
        }
    }
    /// `⌈√self⌉`.
    pub fn sqrt_up(&self) -> Big {
        let r = self.sqrt();
        if r.mul(&r) == *self { r } else { r.succ() }
    }
    /// Little-endian bytes.
    pub fn bytes(&self, n: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(n);
        let (mut c, mut b) = (0u64, 0);
        for d in &self.0 {
            c |= d << b;
            b += BITS;
            while b >= 8 {
                out.push(c as u8);
                c >>= 8;
                b -= 8;
            }
        }
        out.push(c as u8);
        while out.len() > n {
            assert_eq!(out.pop(), Some(0));
        }
        out.resize(n, 0);
        out
    }
    pub fn from_bytes(x: &[u8]) -> Big {
        let mut v = vec![];
        let (mut c, mut b) = (0u64, 0);
        for d in x {
            c |= u64::from(*d) << b;
            b += 8;
            if b >= BITS {
                v.push(c & MASK);
                c >>= BITS;
                b -= BITS;
            }
        }
        v.push(c);
        Big::from(&v[..])
    }
}

/// Divide the digits by a small number; returns the remainder.
pub fn div_small(v: &mut [u64], k: u64) -> u64 {
    assert!(k > 0 && k <= MASK);
    let inv = (u64::MAX / k) as u128 + 1;
    let mut r = 0;
    for x in v.iter_mut().rev() {
        let c = (r << BITS) | *x;
        // `c < 2^54` and the error of the inverse is below `2^-64 k`, so a correction of one can be needed only
        // for a divisor above `2^10`.
        let mut q = ((u128::from(c) * inv) >> 64) as u64;
        if q * k > c {
            q -= 1;
        }
        r = c - q * k;
        *x = q;
    }
    r
}

/// The least `⌊a j / 2^32⌋ + 1`.
pub fn mul_up(a: u128, j: u128) -> u128 {
    let (h, l) = (a >> 64, a & u128::from(u64::MAX));
    let high = h.checked_mul(j).expect("radius").checked_mul(1 << 32).expect("radius");
    high + (l.checked_mul(j).expect("radius") >> 32) + 1
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random(bits: usize, s: &mut u64) -> Big {
        let mut v = vec![];
        for _ in 0..bits.div_ceil(BITS) {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            v.push(*s >> 37);
        }
        Big::from(&v[..])
    }

    #[test]
    fn multiplication_and_carries_cover_partial_vectors() {
        let mut accumulator = Acc::new();
        for first in 1..=17 {
            for second in 1..=17 {
                let mut left = vec![0; first + 2 * PAD];
                let mut right = vec![0; second + 2 * PAD];
                left[PAD..][..first].fill(MASK);
                right[PAD..][..second].fill(MASK);
                accumulator.reset(first + second + 2 * PAD);
                accumulator.addmul(&left, &right);
                accumulator.settle();
                assert!(accumulator.finish());
                // (base^first − 1)(base^second − 1) has a low one, then
                // zeros up to the smaller power, with one borrow at the larger.
                let mut expected = vec![0; first + second];
                expected[0] = 1;
                expected[first.min(second)..].fill(MASK);
                expected[first.max(second)] -= 1;
                assert_eq!(trim(accumulator.digits()), expected);
            }
        }
    }

    #[test]
    fn division_and_roots() {
        let mut s = 7;
        for bits in [40, 130, 700, 5000, 8100] {
            for b in [3, 60, 300, 4000] {
                let (x, y) = (random(bits, &mut s), random(b, &mut s).succ());
                let q = x.div(&y);
                let r = x.sub(&q.mul(&y));
                assert!(r < y);
                assert_eq!(x.shl(91).shr(91), x);
                assert_eq!(Big::from_bytes(&x.bytes(1100)), x);
                let r = x.sqrt();
                assert!(r.mul(&r) <= x && r.succ().mul(&r.succ()) > x);
            }
        }
    }
}
