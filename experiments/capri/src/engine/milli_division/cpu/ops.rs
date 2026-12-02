//! The elementwise work of the CPU engine on planes, in Rust that the compiler turns into AVX2: each loop runs over
//! the 32 lanes of a row, four vectors, and a row's reductions over its features are sums of whole rows.

/// Lanes of a plane: the first token of 16 examples, then their second.
pub(super) const LANES: usize = 32;
/// The lanes of one token.
pub(super) const HALF: usize = 16;

pub(super) type Lanes = [f32; LANES];
/// 32 features, each a row of lanes.
pub(super) type Plane = [Lanes; 32];
pub(super) const ZERO: Plane = [[0.0; LANES]; 32];

/// What an RMS norm keeps for its reverse pass, per lane: the mean square with its epsilon, and its inverse root.
#[derive(Clone, Copy)]
pub(super) struct Norm {
    pub sq: Lanes,
    pub inv: Lanes,
}

pub(super) const NO_NORM: Norm = Norm {
    sq: [1.0; LANES],
    inv: [1.0; LANES],
};

/// The sum over `x`'s rows, an even number, of their squares, in two partial sums.
fn squares(x: &[Lanes]) -> Lanes {
    debug_assert!(x.len().is_multiple_of(2));
    let (mut a, mut b) = ([0.0; LANES], [0.0; LANES]);
    for pair in x.chunks_exact(2) {
        for l in 0..LANES {
            a[l] = pair[0][l].mul_add(pair[0][l], a[l]);
            b[l] = pair[1][l].mul_add(pair[1][l], b[l]);
        }
    }
    for l in 0..LANES {
        a[l] += b[l];
    }
    a
}

/// The sum over the rows of `x * y`, in two partial sums.
fn dots(x: &[Lanes], y: &[Lanes]) -> Lanes {
    debug_assert!(x.len() == y.len() && x.len().is_multiple_of(2));
    let (mut a, mut b) = ([0.0; LANES], [0.0; LANES]);
    for (xs, ys) in x.chunks_exact(2).zip(y.chunks_exact(2)) {
        for l in 0..LANES {
            a[l] = xs[0][l].mul_add(ys[0][l], a[l]);
            b[l] = xs[1][l].mul_add(ys[1][l], b[l]);
        }
    }
    for l in 0..LANES {
        a[l] += b[l];
    }
    a
}

fn norm_of(sum: Lanes, rows: usize, eps: f32) -> Norm {
    let mut n = NO_NORM;
    let reciprocal = (rows as f32).recip();
    for l in 0..LANES {
        n.sq[l] = sum[l].mul_add(reciprocal, eps);
        n.inv[l] = 1.0 / n.sq[l].sqrt();
    }
    n
}

/// `out = x / sqrt(mean(x^2) + eps)` for each lane, the mean over the rows of `x`.
pub(super) fn rms(out: &mut [Lanes], x: &[Lanes], eps: f32) -> Norm {
    let n = norm_of(squares(x), x.len(), eps);
    for (o, x) in out.iter_mut().zip(x) {
        for l in 0..LANES {
            o[l] = x[l] * n.inv[l];
        }
    }
    n
}

/// The adjoint of `rms` at `x`, given its result's `dy`: `(dy - x mean(x dy) / sq) inv`, into `out` or added to it.
pub(super) fn rms_back(out: &mut [Lanes], x: &[Lanes], n: &Norm, dy: &[Lanes], accumulate: bool) {
    rms_back_scaled(out, x, n, dy, 1.0, accumulate);
}

/// `factor` times the adjoint of `rms` at `x` given `dy`, which is that adjoint given `factor dy`.
pub(super) fn rms_back_scaled(
    out: &mut [Lanes],
    x: &[Lanes],
    n: &Norm,
    dy: &[Lanes],
    factor: f32,
    accumulate: bool,
) {
    let mut d = dots(x, dy);
    let reciprocal = (x.len() as f32).recip();
    let mut inv = n.inv;
    for l in 0..LANES {
        d[l] = d[l] * reciprocal / n.sq[l];
        inv[l] *= factor;
    }
    for ((o, x), dy) in out.iter_mut().zip(x).zip(dy) {
        for l in 0..LANES {
            let v = (-x[l]).mul_add(d[l], dy[l]) * inv[l];
            o[l] = if accumulate { o[l] + v } else { v };
        }
    }
}

/// `out = relu(x) / sqrt(mean(relu(x)^2) + eps)`.
pub(super) fn relu_rms(out: &mut Plane, x: &Plane, eps: f32) -> Norm {
    for (o, x) in out.iter_mut().zip(x) {
        for l in 0..LANES {
            o[l] = x[l].max(0.0);
        }
    }
    let n = norm_of(squares(out), 32, eps);
    for o in out.iter_mut() {
        for l in 0..LANES {
            o[l] *= n.inv[l];
        }
    }
    n
}

/// The adjoint of `relu_rms` at `x`: the gradient through the ReLU's signs, then the norm's adjoint at `relu(x)`.
pub(super) fn relu_rms_back(out: &mut Plane, x: &Plane, n: &Norm, dy: &Plane) {
    let mut d = [0.0; LANES];
    for (x, dy) in x.iter().zip(dy) {
        for l in 0..LANES {
            let v = x[l].max(0.0);
            let g = if x[l] > 0.0 { dy[l] } else { 0.0 };
            d[l] = v.mul_add(g, d[l]);
        }
    }
    for l in 0..LANES {
        d[l] = d[l] * (1.0 / 32.0) / n.sq[l];
    }
    for ((o, x), dy) in out.iter_mut().zip(x).zip(dy) {
        for l in 0..LANES {
            let v = x[l].max(0.0);
            let g = if x[l] > 0.0 { dy[l] } else { 0.0 };
            o[l] = (-v).mul_add(d[l], g) * n.inv[l];
        }
    }
}

/// `out = a * x`.
pub(super) fn scale(out: &mut Plane, x: &Plane, a: f32) {
    for (o, x) in out.iter_mut().zip(x) {
        for l in 0..LANES {
            o[l] = x[l] * a;
        }
    }
}

/// `out = a * x + y`, rounded once.
pub(super) fn axpy(out: &mut Plane, a: f32, x: &Plane, y: &Plane) {
    for ((o, x), y) in out.iter_mut().zip(x).zip(y) {
        for l in 0..LANES {
            o[l] = a.mul_add(x[l], y[l]);
        }
    }
}

const LN2_HI: f32 = 0.693_145_75;
const LN2_LO: f32 = 1.428_606_8e-6;
/// 1.5 2^23: added to a float of magnitude below 2^22, it leaves the nearest integer in the low bits.
const ROUNDER: f32 = 12_582_912.0;

/// `e^x` for each of `N` lanes, within 2 ulps where the result is normal: `e^r 2^k` with `k` the integer nearest
/// `x / ln 2` and `e^r` by its Taylor series to degree 7 on `|r| <= ln(2) / 2`. `e^0` is 1 exactly. Arguments below
/// -87 give 2^-126 times a little, and are taken at -87.
pub(super) fn exp<const N: usize>(x: &mut [f32; N]) {
    for v in x.iter_mut() {
        let a = v.clamp(-87.0, 88.0);
        let shifted = a.mul_add(std::f32::consts::LOG2_E, ROUNDER);
        let k = shifted - ROUNDER;
        let r = (-k).mul_add(LN2_LO, (-k).mul_add(LN2_HI, a));
        let mut p: f32 = 1.0 / 5040.0;
        for c in [
            1.0 / 720.0,
            1.0 / 120.0,
            1.0 / 24.0,
            1.0 / 6.0,
            0.5,
            1.0,
            1.0,
        ] {
            p = p.mul_add(r, c);
        }
        let exponent = (shifted.to_bits() as i32 - ROUNDER.to_bits() as i32 + 127) as u32;
        *v = p * f32::from_bits(exponent << 23);
    }
}
