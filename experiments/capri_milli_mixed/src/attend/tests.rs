//! `attend` and `attend_back`, of windows of 3 positions and of 6, in heads of 16, 32 and 64 over
//! widths whose blocks are one window, several and several a warp, of 64 windows and of 39, whose
//! blocks have idle lanes, against plain functions in binary64 that round to BF16 where the CUDA
//! program does. Where the kernels' FP32 and binary64 fall on two sides of a rounding, a value
//! moves by a BF16 step and what follows it by more, so each value has a loose bound, and only a
//! few may be off by more than a step.

use super::kernels::Kernels;
use crate::Result;
use crate::data::Random;
use crate::tensor::{bf16, pack, unpack, value};
use kernite_cuda::Cuda;

/// The width of the model, its heads, a head's width and its bands.
#[derive(Clone, Copy)]
struct Dimensions {
    width: usize,
    heads: usize,
    head: usize,
    bands: usize,
}

fn bf(x: f64) -> f64 {
    f64::from(value(bf16(x as f32)))
}

fn values(random: &mut Random, n: usize, scale: f64) -> Vec<f64> {
    (0..n).map(|_| bf((2.0 * random.unit() - 1.0) * scale)).collect()
}

fn words(x: &[f64]) -> Vec<u32> {
    pack(&x.iter().map(|&v| v as f32).collect::<Vec<_>>())
}

fn floats(x: &[f64]) -> Vec<f32> {
    x.iter().map(|&v| v as f32).collect()
}

fn wide(x: &[f32]) -> Vec<f64> {
    x.iter().map(|&v| f64::from(v)).collect()
}

/// Each of `got` within `loose` of `want`, and at most one in 50 more than a BF16 step off.
fn close(name: &str, got: &[f32], want: &[f64], loose: f64) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    let mut off = 0;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let d = (f64::from(g) - w).abs();
        assert!(d <= loose, "{name}[{i}]: GPU {g}, plain {w}");
        if d > w.abs() * 2f64.powi(-7) + 1e-6 {
            off += 1;
        }
    }
    println!("{name}: {off} of {} values more than a BF16 step off", got.len());
    assert!(off * 50 <= got.len(), "{name}: {off} of {} values more than a BF16 step off", got.len());
}

/// The angle tables of `rows`' `angles`, band `b` of position `t` at `bands t + b`.
struct Angles {
    cos: Vec<f64>,
    sin: Vec<f64>,
    theta: Vec<f64>,
}

/// One head of one window as the forward pass makes it: the inverse RMS, the turned and normed
/// `Q'` before its scale, `y`, and `K'`, `z`, unrounded, `qs` and `kr` rounded, and `P`.
struct Head<const C: usize> {
    rq: [f64; C],
    rk: [f64; C],
    n: [Vec<f64>; C],
    m: [Vec<f64>; C],
    y: [Vec<f64>; C],
    z: [Vec<f64>; C],
    qs: [Vec<f64>; C],
    kr: [Vec<f64>; C],
    p: [[f64; C]; C],
}

/// LeRoPE of the normed `n` at position `t`.
fn turn(n: &[f64], t: usize, an: &Angles) -> Vec<f64> {
    let bands = n.len() / 2;
    let mut y = vec![0.0; 2 * bands];
    for b in 0..bands {
        let (c, s) = (an.cos[bands * t + b], an.sin[bands * t + b]);
        y[b] = n[b] * c - n[b + bands] * s;
        y[b + bands] = n[b + bands] * c + n[b] * s;
    }
    y
}

/// What every head of every window shares: the projected Q, K and V of the `windows` windows,
/// the angles, the SSMax scales `smt` and the `ε` of the Q and K norms.
struct Shared<'a> {
    dimensions: Dimensions,
    qkv: &'a [f64],
    windows: usize,
    an: &'a Angles,
    smt: &'a [f64],
    eps: f64,
}

#[allow(non_snake_case)]
fn head<const C: usize>(shared: &Shared, w: usize, h: usize, gain: f64) -> Head<C> {
    let Shared { dimensions, qkv, windows, an, smt, eps } = *shared;
    let (D, DH) = (dimensions.width, dimensions.head);
    let zero = || std::array::from_fn(|_| vec![0.0; DH]);
    let mut x = Head {
        rq: [0.0; C],
        rk: [0.0; C],
        n: zero(),
        m: zero(),
        y: zero(),
        z: zero(),
        qs: zero(),
        kr: zero(),
        p: [[0.0; C]; C],
    };
    let rms = |v: &[f64]| 1.0 / (v.iter().map(|a| a * a).sum::<f64>() / DH as f64 + eps).sqrt();
    for t in 0..C {
        let at = (t * windows + w) * 3 * D + h * DH;
        let (q, k) = (&qkv[at..at + DH], &qkv[at + D..at + D + DH]);
        x.rq[t] = rms(q);
        x.rk[t] = rms(k);
        (0..DH).for_each(|c| x.n[t][c] = q[c] * x.rq[t]);
        (0..DH).for_each(|c| x.m[t][c] = k[c] * x.rk[t]);
        x.y[t] = turn(&x.n[t], t, an);
        x.z[t] = turn(&x.m[t], t, an);
        (0..DH).for_each(|c| x.qs[t][c] = bf(x.y[t][c] * gain * smt[t]));
        (0..DH).for_each(|c| x.kr[t][c] = bf(x.z[t][c]));
    }
    for t in 0..C {
        let s: Vec<f64> = (0..=t).map(|u| bf((0..DH).map(|c| x.qs[t][c] * x.kr[u][c]).sum())).collect();
        let top = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = s.iter().map(|v| (v - top).exp()).sum();
        (0..=t).for_each(|u| x.p[t][u] = bf((s[u] - top).exp() / total));
    }
    x
}

/// Each instance, of windows of 3 positions and of 6 and of heads of 16, 32 and 64.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn attention_matches_plain_functions() -> Result<()> {
    let cuda = Cuda::new()?;
    let kernels = Kernels::load(&cuda)?;
    let shapes = [(32, 2), (64, 4), (64, 2), (96, 3), (128, 4), (128, 2), (192, 6), (512, 8), (512, 32)];
    for (width, heads) in shapes {
        let head = width / heads;
        let dimensions = Dimensions { width, heads, head, bands: head / 2 };
        for windows in [64, 39] {
            attention_of::<3>(&cuda, &kernels, dimensions, windows)?;
            attention_of::<6>(&cuda, &kernels, dimensions, windows)?;
        }
    }
    Ok(())
}

/// `$f::<T, D>` of the attention's kernels.
macro_rules! instance {
    ($positions:expr, $head:expr, $k:expr, $f:ident($($arg:expr),* $(,)?)) => {{
        match ($positions, $head) {
            (3, 16) => $k.$f::<3, 16>($($arg),*),
            (3, 32) => $k.$f::<3, 32>($($arg),*),
            (3, _) => $k.$f::<3, 64>($($arg),*),
            (_, 16) => $k.$f::<6, 16>($($arg),*),
            (_, 32) => $k.$f::<6, 32>($($arg),*),
            _ => $k.$f::<6, 64>($($arg),*),
        }
    }};
}

#[allow(non_snake_case)]
fn attention_of<const C: usize>(cuda: &Cuda, k: &Kernels, dimensions: Dimensions, windows: usize) -> Result<()> {
    let Dimensions { width: D, heads: HEADS, head: DH, bands: BANDS } = dimensions;
    println!("{windows} windows of {C} positions, width {D} in {HEADS} heads");
    let mut random = Random(43);
    let eps = 2f64.powi(-23);
    let (grid, slots) = super::launch(D / 2, windows);
    let (head_count, half) = (HEADS as u32, (D / 2) as u32);
    let rows = C * windows;
    let qkv = values(&mut random, rows * 3 * D, 2.0);
    let da = values(&mut random, rows * D, 1.0);
    let gain: Vec<f64> = (0..HEADS).map(|_| 0.5 + 2.5 * random.unit()).collect();
    let smt: Vec<f64> =
        (0..C).map(|t| ((t as f64 + std::f64::consts::E).ln() / (DH as f64).sqrt()) as f32 as f64).collect();
    let mut an = Angles { cos: vec![], sin: vec![], theta: vec![] };
    for t in 0..C {
        for b in 0..BANDS {
            let offset = random.unit() - 0.5;
            let th = (t as f64 * 10000f64.powf(-2.0 * b as f64 / DH as f64) * offset.exp()) as f32 as f64;
            an.theta.push(th);
            an.cos.push(th.cos() as f32 as f64);
            an.sin.push(th.sin() as f32 as f64);
        }
    }
    let gqkv = cuda.upload(&words(&qkv))?;
    let (gc, gs, gt) =
        (cuda.upload(&floats(&an.cos))?, cuda.upload(&floats(&an.sin))?, cuda.upload(&floats(&an.theta))?);
    let (gsmt, ggain) = (cuda.upload(&floats(&smt))?, cuda.upload(&floats(&gain))?);
    let mut ga = cuda.alloc::<u32>(rows * D / 2)?;
    #[rustfmt::skip]
    instance!(C, DH, k, attend(grid, &gqkv, &gc, &gs, &gsmt, &ggain, &mut ga, head_count, half, slots as u32,
              eps as f32))?;
    let shared = Shared { dimensions, qkv: &qkv, windows, an: &an, smt: &smt, eps };
    let heads: Vec<Vec<Head<C>>> =
        (0..windows).map(|w| (0..HEADS).map(|h| head::<C>(&shared, w, h, gain[h])).collect()).collect();
    let mut want = vec![0.0; rows * D];
    for (w, hs) in heads.iter().enumerate() {
        for (h, x) in hs.iter().enumerate() {
            for t in 0..C {
                for c in 0..DH {
                    let v: f64 = (0..=t).map(|u| x.p[t][u] * qkv[(u * windows + w) * 3 * D + 2 * D + h * DH + c]).sum();
                    want[(t * windows + w) * D + h * DH + c] = bf(v);
                }
            }
        }
    }
    let a32 = unpack(&ga.read()?);
    close("attend", &a32, &want, 0.1 * 2.0);
    // The backward, of the output the forward pass wrote.
    let a = wide(&a32);
    let gda = cuda.upload(&words(&da))?;
    let mut gd = cuda.alloc::<u32>(rows * 3 * D / 2)?;
    let blocks = windows / slots;
    let (mut goff, mut ggn) = (cuda.alloc::<f32>(32 * blocks)?, cuda.alloc::<f32>(32 * blocks)?);
    #[rustfmt::skip]
    instance!(C, DH, k, attend_back(grid, &gqkv, &ga, &gda, &gc, &gs, &gt, &gsmt, &ggain, &mut gd, &mut goff,
              &mut ggn, head_count, half, slots as u32, eps as f32))?;
    let mut want = vec![0.0; rows * 3 * D];
    let (mut doff, mut doff_abs) = (vec![0.0; BANDS], vec![0.0; BANDS]);
    let (mut dgain, mut dgain_abs) = (vec![0.0; HEADS], vec![0.0; HEADS]);
    for (w, hs) in heads.iter().enumerate() {
        for (h, x) in hs.iter().enumerate() {
            let at = |t: usize, part: usize| (t * windows + w) * 3 * D + part * D + h * DH;
            let ao = |t: usize| (t * windows + w) * D + h * DH;
            let mut ds = [[0.0; C]; C];
            for t in 0..C {
                let delta: f64 = (0..DH).map(|c| da[ao(t) + c] * a[ao(t) + c]).sum();
                for u in 0..=t {
                    let dp = bf((0..DH).map(|c| da[ao(t) + c] * qkv[at(u, 2) + c]).sum());
                    ds[t][u] = bf(x.p[t][u] * (dp - delta));
                }
            }
            for t in 0..C {
                let mut dq = vec![0.0; DH];
                let mut dk = vec![0.0; DH];
                for c in 0..DH {
                    dq[c] = bf((0..=t).map(|u| ds[t][u] * x.kr[u][c]).sum());
                    dk[c] = bf((t..C).map(|u| ds[u][t] * x.qs[u][c]).sum());
                    want[at(t, 2) + c] = bf((t..C).map(|u| x.p[u][t] * da[ao(u) + c]).sum());
                }
                let scale = gain[h] * smt[t];
                for (part, g, sc, n, y, r) in
                    [(0, &dq, scale, &x.n[t], &x.y[t], x.rq[t]), (1, &dk, 1.0, &x.m[t], &x.z[t], x.rk[t])]
                {
                    let hh: Vec<f64> = g.iter().map(|v| v * sc).collect();
                    let mut dn = vec![0.0; DH];
                    for b in 0..BANDS {
                        let (c, s, th) = (an.cos[BANDS * t + b], an.sin[BANDS * t + b], an.theta[BANDS * t + b]);
                        dn[b] = hh[b] * c + hh[b + BANDS] * s;
                        dn[b + BANDS] = hh[b + BANDS] * c - hh[b] * s;
                        let term = (hh[b + BANDS] * y[b] - hh[b] * y[b + BANDS]) * th;
                        doff[b] += term;
                        doff_abs[b] += term.abs();
                    }
                    let dot = (0..DH).map(|c| dn[c] * n[c]).sum::<f64>() / DH as f64;
                    (0..DH).for_each(|c| want[at(t, part) + c] = bf((dn[c] - n[c] * dot) * r));
                    if part == 0 {
                        let term = smt[t] * (0..DH).map(|c| g[c] * y[c]).sum::<f64>();
                        dgain[h] += term;
                        dgain_abs[h] += term.abs();
                    }
                }
            }
        }
    }
    let d32 = unpack(&gd.read()?);
    let loose = want.iter().fold(0.0, |m: f64, v| m.max(v.abs())) * 0.1;
    close("attend_back", &d32, &want, loose);
    // The blocks' sums, 32 a block, summed here.
    let summed = |parts: Vec<f32>, n: usize| -> Vec<f64> {
        (0..n).map(|i| parts.chunks(32).map(|run| f64::from(run[i])).sum()).collect()
    };
    let (offsets, gains) = (summed(goff.read()?, BANDS), summed(ggn.read()?, HEADS));
    for (name, got, want, abs) in
        [("doffset", offsets, &doff[..], &doff_abs[..]), ("dgain", gains, &dgain[..], &dgain_abs[..])]
    {
        for (i, ((&g, &w), &s)) in got.iter().zip(want).zip(abs).enumerate() {
            assert!((g - w).abs() <= s * 2f64.powi(-8) + 1e-6, "{name}[{i}]: GPU {g}, plain {w}, of terms {s}");
        }
    }
    Ok(())
}
