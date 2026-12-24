//! `gemm` of each instance against a plain product in binary64 of the same BF16 inputs, on shapes
//! that leave partial tiles, of one split and of several, and with nothing written past `C`.

use super::kernels::Kernels;
use super::{bf16, pack, unpack, value};
use crate::Result;
use crate::data::Random;
use crate::model;
use kernite_cuda::{Buffer, Cuda, Grid};

/// What `gemm` leaves past `C`: a word of two BF16 NaNs.
const BEYOND: u32 = 0x7fc1_7fc1;

/// How many words past `C` the output buffers have.
const PAST: usize = 96;

/// What `tanh.approx.f32` may be off by, relative: `2^-10.987` by the PTX ISA, rounded up.
const TANH: f64 = 1.0 / 1900.0;

/// `n` BF16 values uniform in `(−scale, scale)`, as binary64.
fn values(random: &mut Random, n: usize, scale: f64) -> Vec<f64> {
    (0..n).map(|_| f64::from(value(bf16(((2.0 * random.unit() - 1.0) * scale) as f32)))).collect()
}

fn words(x: &[f64]) -> Vec<u32> {
    pack(&x.iter().map(|&v| v as f32).collect::<Vec<_>>())
}

/// The product of `gemm` in binary64, `C[r][j]` and `Σ_k |A(r, k) B(k, j)|`, of `A` stored
/// `rows × inner` (`ta` false) or `inner × rows`, and `B` `cols × inner` (`tb` true) or
/// `inner × cols`.
fn product(
    a: &[f64],
    b: &[f64],
    (ta, tb): (bool, bool),
    rows: usize,
    inner: usize,
    cols: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut out = (vec![0.0; rows * cols], vec![0.0; rows * cols]);
    for r in 0..rows {
        for j in 0..cols {
            for k in 0..inner {
                let x = if ta { a[k * rows + r] } else { a[r * inner + k] };
                let y = if tb { b[j * inner + k] } else { b[k * cols + j] };
                out.0[r * cols + j] += x * y;
                out.1[r * cols + j] += (x * y).abs();
            }
        }
    }
    out
}

fn sigma(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// What an FP32 sum of `inner` products may be off by, of products of magnitudes summing to `m`.
fn summed(inner: usize, m: f64) -> f64 {
    inner as f64 * m * 2f64.powi(-23) + 1e-30
}

/// Half an ULP of BF16 at `x`, relative: what rounding to BF16 may move `x` by.
fn rounding(x: f64) -> f64 {
    x.abs() * 2f64.powi(-8)
}

/// Each of `got` within `slack[i]` of `want[i]`, and the words past them all `BEYOND`.
fn check(name: &str, got: &[f32], want: &[f64], slack: &[f64]) {
    for (i, ((&g, &w), &s)) in got.iter().zip(want).zip(slack).enumerate() {
        assert!((f64::from(g) - w).abs() <= s, "{name}[{i}]: GPU {g}, plain {w}, slack {s}");
    }
}

fn past(name: &str, words: &[u32], len: usize) {
    assert!(words[len..].iter().all(|&w| w == BEYOND), "{name}: wrote past C");
}

struct Shape {
    rows: usize,
    inner: usize,
    cols: usize,
    splits: usize,
    warps: usize,
}

impl Shape {
    fn grid(&self) -> Grid {
        Grid::of([self.cols.div_ceil(64), self.rows.div_ceil(16 * self.warps), self.splits], [4, 8, self.warps])
    }

    fn split8(&self) -> u32 {
        self.inner.div_ceil(8).div_ceil(self.splits).next_multiple_of(4) as u32
    }
}

/// The launch of `gemm::<TA, TB, OUT, W>` on `s`, its scalars and warps from the shape: of 8 warps,
/// the weights' gradients' alone.
macro_rules! gemm {
    ($k:expr, 1, 0, 5, $s:expr, $a:expr, $b:expr, $aux:expr, $cb:expr, $cs:expr, $cf:expr) => {{
        let s = &$s;
        let (rows, cols, inner) = (s.rows as u32, s.cols as u32, s.inner as u32);
        #[rustfmt::skip]
        let done = match s.warps {
            8 => $k.gemm::<1, 0, 5, 8>(s.grid(), $a, $b, $aux, $cb, $cs, $cf, rows, cols, inner, rows / 8, cols / 8,
                                       inner.div_ceil(8), s.split8(), s.splits as u32, 1, 0, 0, rows * cols / 4),
            _ => $k.gemm::<1, 0, 5, 4>(s.grid(), $a, $b, $aux, $cb, $cs, $cf, rows, cols, inner, rows / 8, cols / 8,
                                       inner.div_ceil(8), s.split8(), s.splits as u32, 1, 0, 0, rows * cols / 4),
        };
        done
    }};
    ($k:expr, $ta:literal, $tb:literal, $out:literal, $s:expr, $a:expr, $b:expr, $aux:expr, $cb:expr, $cs:expr, $cf:expr) => {{
        let s = &$s;
        let (rows, cols, inner) = (s.rows as u32, s.cols as u32, s.inner as u32);
        #[rustfmt::skip]
        let done = $k.gemm::<$ta, $tb, $out, 4>(s.grid(), $a, $b, $aux, $cb, $cs, $cf, rows, cols, inner, rows / 8,
                                                cols / 8, inner.div_ceil(8), s.split8(), s.splits as u32, 1, 0, 0, 0);
        done
    }};
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gemm_matches_plain_products() -> Result<()> {
    let cuda = Cuda::new()?;
    let k = Kernels::load(&cuda)?;
    let mut random = Random(29);
    let none_u = cuda.upload(&[0u32])?;
    let (mut none_s, mut none_t, mut none_f) = (cuda.upload(&[0u32])?, cuda.upload(&[0u32])?, cuda.upload(&[0f32])?);
    let shapes = [(8, 24, 16), (100, 40, 80), (130, 136, 208), (1536, 128, 384)];
    for (rows, inner, cols) in shapes {
        let s = Shape { rows, inner, cols, splits: 1, warps: 4 };
        let n = rows * cols;
        let a = values(&mut random, rows * inner, 1.0);
        let (ga, what) = (cuda.upload(&words(&a))?, format!("{rows}x{inner}x{cols}"));
        let fresh = |cuda: &Cuda| -> Result<Buffer<u32>> { Ok(cuda.upload(&vec![BEYOND; n / 2 + PAST])?) };
        // B down k, `cols × inner`: the products of the forward pass.
        let b = values(&mut random, cols * inner, 1.0);
        let gb = cuda.upload(&words(&b))?;
        let (want, mag) = product(&a, &b, (false, true), rows, inner, cols);
        let err: Vec<f64> = mag.iter().map(|&m| summed(inner, m)).collect();
        let mut cb = fresh(&cuda)?;
        gemm!(k, 0, 1, 0, s, &ga, &gb, &none_u, &mut cb, &mut none_s, &mut none_f)?;
        let got = cb.read()?;
        let slack: Vec<f64> = want.iter().zip(&err).map(|(w, e)| rounding(*w) + e).collect();
        check(&format!("NT bf16 {what}"), &unpack(&got)[..n], &want, &slack);
        past(&format!("NT bf16 {what}"), &got, n / 2);
        let mut cf = cuda.upload(&vec![f32::from_bits(BEYOND); n + 2 * PAST])?;
        gemm!(k, 0, 1, 2, s, &ga, &gb, &none_u, &mut none_s, &mut none_t, &mut cf)?;
        let got = cf.read()?;
        check(&format!("NT f32 {what}"), &got[..n], &want, &err);
        assert!(got[n..].iter().all(|v| v.to_bits() == BEYOND), "NT f32 {what}: wrote past C");
        let (mut cu, mut cs) = (fresh(&cuda)?, fresh(&cuda)?);
        gemm!(k, 0, 1, 3, s, &ga, &gb, &none_u, &mut cu, &mut cs, &mut none_f)?;
        let (got_u, got_s) = (cu.read()?, cs.read()?);
        check(&format!("NT u {what}"), &unpack(&got_u)[..n], &want, &slack);
        let silu: Vec<f64> = want.iter().map(|&x| x * sigma(x)).collect();
        let slack_s: Vec<f64> = silu.iter().zip(&slack).map(|(y, e)| rounding(*y) + 1.1 * e + 1e-6).collect();
        check(&format!("NT silu {what}"), &unpack(&got_s)[..n], &silu, &slack_s);
        past(&format!("NT u {what}"), &got_u, n / 2);
        past(&format!("NT silu {what}"), &got_s, n / 2);
        // The bounded SiLU, whose slope is at most 1.1 as SiLU's is, of `tanh` within `2^-10.9`.
        let (mut cu, mut cs) = (fresh(&cuda)?, fresh(&cuda)?);
        gemm!(k, 0, 1, 6, s, &ga, &gb, &none_u, &mut cu, &mut cs, &mut none_f)?;
        let (got_u, got_s) = (cu.read()?, cs.read()?);
        check(&format!("NT bounded u {what}"), &unpack(&got_u)[..n], &want, &slack);
        let bounded: Vec<f64> = want.iter().map(|&x| model::bounded_silu(x)).collect();
        let slack_bounded: Vec<f64> =
            bounded.iter().zip(&slack).map(|(y, e)| rounding(*y) + 1.1 * e + y.abs() * TANH + 1e-6).collect();
        check(&format!("NT bounded silu {what}"), &unpack(&got_s)[..n], &bounded, &slack_bounded);
        past(&format!("NT bounded u {what}"), &got_u, n / 2);
        past(&format!("NT bounded silu {what}"), &got_s, n / 2);
        // B along k, `inner × cols`: the products of the backward pass.
        let b = values(&mut random, inner * cols, 1.0);
        let gb = cuda.upload(&words(&b))?;
        let (want, mag) = product(&a, &b, (false, false), rows, inner, cols);
        let err: Vec<f64> = mag.iter().map(|&m| summed(inner, m)).collect();
        let slack: Vec<f64> = want.iter().zip(&err).map(|(w, e)| rounding(*w) + e).collect();
        let mut cb = fresh(&cuda)?;
        gemm!(k, 0, 0, 0, s, &ga, &gb, &none_u, &mut cb, &mut none_s, &mut none_f)?;
        let got = cb.read()?;
        check(&format!("NN bf16 {what}"), &unpack(&got)[..n], &want, &slack);
        past(&format!("NN bf16 {what}"), &got, n / 2);
        let old = values(&mut random, n, 2.0);
        let mut cb = cuda.upload(&[words(&old), vec![BEYOND; PAST]].concat())?;
        gemm!(k, 0, 0, 1, s, &ga, &gb, &none_u, &mut cb, &mut none_s, &mut none_f)?;
        let got = cb.read()?;
        let sum: Vec<f64> = old.iter().zip(&want).map(|(o, w)| o + w).collect();
        let slack_sum: Vec<f64> = sum.iter().zip(&err).map(|(w, e)| rounding(*w) + e).collect();
        check(&format!("NN accumulate {what}"), &unpack(&got)[..n], &sum, &slack_sum);
        past(&format!("NN accumulate {what}"), &got, n / 2);
        let u = values(&mut random, n, 4.0);
        let gu = cuda.upload(&words(&u))?;
        let mut cb = fresh(&cuda)?;
        gemm!(k, 0, 0, 4, s, &ga, &gb, &gu, &mut cb, &mut none_s, &mut none_f)?;
        let got = cb.read()?;
        let slope = |x: f64| sigma(x) * (1.0 + x * (1.0 - sigma(x)));
        let back: Vec<f64> = want.iter().zip(&u).map(|(d, &x)| d * slope(x)).collect();
        let slack_back: Vec<f64> =
            back.iter().zip(&slack).map(|(y, e)| rounding(*y) + 1.1 * e + 1e-6 * y.abs()).collect();
        check(&format!("NN silu back {what}"), &unpack(&got)[..n], &back, &slack_back);
        past(&format!("NN silu back {what}"), &got, n / 2);
        // The bounded SiLU's slope, which crosses 0 near `u = −1`: off by what an error of `tanh`
        // within `2^-10.9` of `t` moves `σ ((1 − t)(1 + t) + c t (1 − σ))` by.
        let mut cb = fresh(&cuda)?;
        gemm!(k, 0, 0, 7, s, &ga, &gb, &gu, &mut cb, &mut none_s, &mut none_f)?;
        let got = cb.read()?;
        let c = model::SILU_BOUND;
        let slope = |x: f64| {
            let (t, z) = ((x / c).tanh(), sigma(x));
            (z * ((1.0 - t) * (1.0 + t) + c * t * (1.0 - z)), z * (2.0 * t.abs() + c * (1.0 - z)) * t.abs() * TANH)
        };
        let back: Vec<f64> = want.iter().zip(&u).map(|(d, &x)| d * slope(x).0).collect();
        let slack_back: Vec<f64> = back
            .iter()
            .zip(&slack)
            .zip(want.iter().zip(&u))
            .map(|((y, e), (d, &x))| rounding(*y) + 1.1 * e + d.abs() * slope(x).1 + 1e-6 * y.abs())
            .collect();
        check(&format!("NN bounded silu back {what}"), &unpack(&got)[..n], &back, &slack_back);
        past(&format!("NN bounded silu back {what}"), &got, n / 2);
    }
    // A down k, `inner × rows`, in FP32 parts of splits, `rows × cols` apart: the products of the weights'
    // gradients, over batches of any rows, 8s or not.
    let shapes = [
        (16, 24, 16, 1),
        (16, 21, 16, 1),
        (136, 304, 80, 3),
        (136, 299, 80, 3),
        (128, 1536, 384, 8),
        (384, 1531, 128, 8),
    ];
    let cases = [4, 8].into_iter().flat_map(|warps| shapes.map(|shape| (warps, shape)));
    for (warps, (rows, inner, cols, splits)) in cases {
        let s = Shape { rows, inner, cols, splits, warps };
        let n = rows * cols;
        let what = format!("{rows}x{inner}x{cols} in {splits} of {warps} warps");
        let (a, b) = (values(&mut random, inner * rows, 1.0), values(&mut random, inner * cols, 1.0));
        let (ga, gb) = (cuda.upload(&words(&a))?, cuda.upload(&words(&b))?);
        let (want, mag) = product(&a, &b, (true, false), rows, inner, cols);
        let mut cf = cuda.upload(&vec![f32::from_bits(BEYOND); splits * n + 2 * PAST])?;
        gemm!(k, 1, 0, 5, s, &ga, &gb, &none_u, &mut none_s, &mut none_t, &mut cf)?;
        let got = cf.read()?;
        let sum: Vec<f32> = (0..n).map(|i| (0..splits).fold(0.0, |s, p| s + got[p * n + i])).collect();
        let err: Vec<f64> = mag.iter().map(|&m| summed(inner, m) + 1e-6).collect();
        check(&format!("TN split {what}"), &sum, &want, &err);
        assert!(got[splits * n..].iter().all(|v| v.to_bits() == BEYOND), "TN {what}: wrote past C");
    }
    Ok(())
}

/// The weights' gradients of several layers in one launch: layer `l`'s `A` and `B` a stride past
/// layer `l − 1`'s, and the part of split `p` of layer `l` from `(l · splits + p) · sc` on, each
/// stride longer than its matrix, so that each part is its own and the values between two are
/// left as they were.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gemm_sums_each_layer_apart() -> Result<()> {
    let cuda = Cuda::new()?;
    let k = Kernels::load(&cuda)?;
    let mut random = Random(31);
    let none_u = cuda.upload(&[0u32])?;
    let (mut none_s, mut none_t) = (cuda.upload(&[0u32])?, cuda.upload(&[0u32])?);
    let (layers, rows, inner, cols, splits) = (3, 136, 301, 80, 3);
    // Strides of `A` and `B` in runs of 8 values, of `C` in values, a multiple of 4.
    let (sa, sb, sc) = (inner * rows / 8 + 3, inner * cols / 8 + 5, rows * cols + 40);
    let (a, b) = (values(&mut random, layers * sa * 8, 1.0), values(&mut random, layers * sb * 8, 1.0));
    let (ga, gb) = (cuda.upload(&words(&a))?, cuda.upload(&words(&b))?);
    let start: Vec<f32> = (0..layers * splits * sc).map(|_| (2.0 * random.unit() - 1.0) as f32).collect();
    let n = rows * cols;
    for warps in [4, 8] {
        let mut cf = cuda.upload(&[start.clone(), vec![f32::from_bits(BEYOND); 2 * PAST]].concat())?;
        let s = Shape { rows, inner, cols, splits, warps };
        let grid = Grid::of([cols.div_ceil(64), rows.div_ceil(16 * warps), layers * splits], [4, 8, warps]);
        let (rows32, cols32, inner32) = (rows as u32, cols as u32, inner as u32);
        let (scalars, strides) = ((rows32 / 8, cols32 / 8, inner32.div_ceil(8)), (sa as u32, sb as u32, sc as u32 / 4));
        #[rustfmt::skip]
        let launched = match warps {
            8 => k.gemm::<1, 0, 5, 8>(grid, &ga, &gb, &none_u, &mut none_s, &mut none_t, &mut cf, rows32, cols32,
                                      inner32, scalars.0, scalars.1, scalars.2, s.split8(), splits as u32,
                                      layers as u32, strides.0, strides.1, strides.2),
            _ => k.gemm::<1, 0, 5, 4>(grid, &ga, &gb, &none_u, &mut none_s, &mut none_t, &mut cf, rows32, cols32,
                                      inner32, scalars.0, scalars.1, scalars.2, s.split8(), splits as u32,
                                      layers as u32, strides.0, strides.1, strides.2),
        };
        launched?;
        let got = cf.read()?;
        for l in 0..layers {
            let (al, bl) = (&a[l * sa * 8..][..inner * rows], &b[l * sb * 8..][..inner * cols]);
            let (want, mag) = product(al, bl, (true, false), rows, inner, cols);
            let part = |p: usize| &got[(l * splits + p) * sc..][..sc];
            let sum: Vec<f32> = (0..n).map(|i| (0..splits).fold(0.0, |s, p| s + part(p)[i])).collect();
            let err: Vec<f64> = mag.iter().map(|&m| summed(inner, m) + 1e-6).collect();
            check(&format!("TN layer {l} of {warps} warps"), &sum, &want, &err);
            for p in 0..splits {
                let gap = (l * splits + p) * sc + n..(l * splits + p + 1) * sc;
                assert_eq!(got[gap.clone()], start[gap], "TN layer {l} part {p} of {warps} warps: wrote between parts");
            }
        }
        let end = layers * splits * sc;
        assert!(got[end..].iter().all(|v| v.to_bits() == BEYOND), "TN layers of {warps} warps: wrote past C");
    }
    Ok(())
}
