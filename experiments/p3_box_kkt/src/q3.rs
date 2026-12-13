// Exact arithmetic in Q(sqrt 3): a + b sqrt3 with rational a, b.
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use std::cmp::Ordering;
use std::ops::{Add, Mul, Neg, Sub};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Q3 {
    pub a: BigRational,
    pub b: BigRational,
}

pub fn rat(n: i64, d: i64) -> BigRational {
    BigRational::new(BigInt::from(n), BigInt::from(d))
}

impl Q3 {
    pub fn new(a: BigRational, b: BigRational) -> Q3 {
        Q3 { a, b }
    }
    pub fn int(n: i64) -> Q3 {
        Q3 { a: rat(n, 1), b: BigRational::zero() }
    }
    pub fn zero() -> Q3 {
        Q3::int(0)
    }
    pub fn one() -> Q3 {
        Q3::int(1)
    }
    pub fn is_zero(&self) -> bool {
        self.a.is_zero() && self.b.is_zero()
    }
    pub fn sign(&self) -> Ordering {
        // sign of a + b sqrt3
        let sa = self.a.signum();
        let sb = self.b.signum();
        let za = BigRational::zero();
        if sb.is_zero() {
            return self.a.cmp(&za);
        }
        if sa.is_zero() || sa == sb {
            return self.b.cmp(&za);
        }
        // opposite signs: compare a^2 with 3 b^2
        let a2 = &self.a * &self.a;
        let b2 = &self.b * &self.b * rat(3, 1);
        match a2.cmp(&b2) {
            Ordering::Greater => self.a.cmp(&za),
            Ordering::Less => self.b.cmp(&za),
            Ordering::Equal => Ordering::Equal,
        }
    }
    pub fn inv(&self) -> Q3 {
        let n = &self.a * &self.a - &self.b * &self.b * rat(3, 1);
        Q3 { a: &self.a / &n, b: -(&self.b / &n) }
    }
    pub fn div(&self, o: &Q3) -> Q3 {
        self * &o.inv()
    }
    pub fn to_f64(&self) -> f64 {
        self.a.to_f64().unwrap() + self.b.to_f64().unwrap() * 3f64.sqrt()
    }
    pub fn conj(&self) -> Q3 {
        Q3 { a: self.a.clone(), b: -self.b.clone() }
    }
    pub fn show(&self) -> String {
        if self.b.is_zero() {
            format!("{}", self.a)
        } else if self.a.is_zero() {
            format!("{}√3", self.b)
        } else {
            format!("({} + {}√3)", self.a, self.b)
        }
    }
}

impl<'a> Add<&'a Q3> for &'a Q3 {
    type Output = Q3;
    fn add(self, o: &Q3) -> Q3 {
        Q3 { a: &self.a + &o.a, b: &self.b + &o.b }
    }
}
impl<'a> Sub<&'a Q3> for &'a Q3 {
    type Output = Q3;
    fn sub(self, o: &Q3) -> Q3 {
        Q3 { a: &self.a - &o.a, b: &self.b - &o.b }
    }
}
impl<'a> Mul<&'a Q3> for &'a Q3 {
    type Output = Q3;
    fn mul(self, o: &Q3) -> Q3 {
        Q3 { a: &self.a * &o.a + &self.b * &o.b * rat(3, 1), b: &self.a * &o.b + &self.b * &o.a }
    }
}
impl Neg for &Q3 {
    type Output = Q3;
    fn neg(self) -> Q3 {
        Q3 { a: -self.a.clone(), b: -self.b.clone() }
    }
}

/// Solve rows * y = rhs exactly; rows may be more than unknowns. Returns the unique solution,
/// or None if the system is inconsistent or underdetermined.
pub fn solve_exact(rows: &[Vec<Q3>], rhs: &[Q3], nvar: usize) -> Option<Vec<Q3>> {
    let mut m: Vec<Vec<Q3>> = rows.iter().zip(rhs).map(|(r, b)| {
        let mut v = r.clone();
        v.push(b.clone());
        v
    }).collect();
    let mut row = 0;
    let mut piv = vec![];
    for col in 0..nvar {
        let Some(p) = (row..m.len()).find(|&i| !m[i][col].is_zero()) else { continue };
        m.swap(row, p);
        let inv = m[row][col].inv();
        for x in m[row].iter_mut() {
            *x = &*x * &inv;
        }
        for i in 0..m.len() {
            if i != row && !m[i][col].is_zero() {
                let f = m[i][col].clone();
                let r = m[row].clone();
                for (x, y) in m[i].iter_mut().zip(&r) {
                    *x = &*x - &(&f * y);
                }
            }
        }
        piv.push(col);
        row += 1;
    }
    if piv.len() < nvar {
        return None;
    }
    for i in row..m.len() {
        if !m[i][nvar].is_zero() {
            return None;
        }
    }
    let mut y = vec![Q3::zero(); nvar];
    for (i, &c) in piv.iter().enumerate() {
        y[c] = m[i][nvar].clone();
    }
    Some(y)
}

/// Basis of the null space {x : rows x = 0} over Q(sqrt3).
pub fn null_space(rows: &[Vec<Q3>], n: usize) -> Vec<Vec<Q3>> {
    let mut m: Vec<Vec<Q3>> = rows.to_vec();
    let mut row = 0;
    let mut piv = vec![];
    for col in 0..n {
        let Some(p) = (row..m.len()).find(|&i| !m[i][col].is_zero()) else { continue };
        m.swap(row, p);
        let inv = m[row][col].inv();
        for x in m[row].iter_mut() {
            *x = &*x * &inv;
        }
        for i in 0..m.len() {
            if i != row && !m[i][col].is_zero() {
                let f = m[i][col].clone();
                let r = m[row].clone();
                for (x, y) in m[i].iter_mut().zip(&r) {
                    *x = &*x - &(&f * y);
                }
            }
        }
        piv.push(col);
        row += 1;
    }
    let free: Vec<usize> = (0..n).filter(|c| !piv.contains(c)).collect();
    let mut out = vec![];
    for &f in &free {
        let mut x = vec![Q3::zero(); n];
        x[f] = Q3::one();
        for (i, &c) in piv.iter().enumerate() {
            x[c] = -&m[i][f];
        }
        out.push(x);
    }
    out
}

/// Incremental row-echelon basis, for spans.
pub struct Span {
    pub rows: Vec<(usize, Vec<Q3>)>,
}

impl Span {
    pub fn new() -> Span {
        Span { rows: vec![] }
    }
    pub fn insert(&mut self, v: &[Q3]) -> bool {
        let mut w = v.to_vec();
        for (p, r) in &self.rows {
            if !w[*p].is_zero() {
                let f = w[*p].clone();
                for (x, y) in w.iter_mut().zip(r) {
                    *x = &*x - &(&f * y);
                }
            }
        }
        let Some(p) = w.iter().position(|x| !x.is_zero()) else { return false };
        let inv = w[p].inv();
        for x in w.iter_mut() {
            *x = &*x * &inv;
        }
        for (_, r) in self.rows.iter_mut() {
            if !r[p].is_zero() {
                let f = r[p].clone();
                for (x, y) in r.iter_mut().zip(&w) {
                    *x = &*x - &(&f * y);
                }
            }
        }
        self.rows.push((p, w));
        true
    }
}
