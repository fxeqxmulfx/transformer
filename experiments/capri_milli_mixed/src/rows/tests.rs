//! Each kernel of `rows.rs` against a plain function in binary64 of the same BF16 or FP32 inputs,
//! on a count of rows that leaves a block part full; the row kernels at each run of pairs of words
//! a lane, over widths that leave lanes idle and that do not.

use super::kernels::Kernels;
use crate::Result;
use crate::data::Random;
use crate::tensor::{bf16, pack, unpack, value};
use kernite_cuda::{Cuda, Grid};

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

fn rows_grid(rows: usize) -> Grid {
    Grid::of([rows.div_ceil(8), 1, 1], [32, 8, 1])
}

/// Each of `got` within `slack(want)` of `want`.
fn near(name: &str, got: &[f32], want: &[f64], slack: impl Fn(f64) -> f64) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!((f64::from(g) - w).abs() <= slack(w), "{name}[{i}]: GPU {g}, plain {w}");
    }
}

/// What rounding to BF16 may move `x` by, and a little for the FP32 sums before it.
fn rounded(x: f64) -> f64 {
    x.abs() * 2f64.powi(-8) + 1e-6 * (1.0 + x.abs())
}

fn rms_inverse(row: &[f64], eps: f64) -> f64 {
    1.0 / (row.iter().map(|x| x * x).sum::<f64>() / row.len() as f64 + eps).sqrt()
}

/// `$f::<…, RUN>` of a row kernel for runs of `$run` pairs of words a lane.
macro_rules! by_run {
    ($run:expr, $k:expr, $f:ident $(<$($first:literal),*>)? ($($arg:expr),* $(,)?)) => {{
        match $run {
            1 => $k.$f::<$($($first,)*)? 1>($($arg),*),
            2 => $k.$f::<$($($first,)*)? 2>($($arg),*),
            _ => $k.$f::<$($($first,)*)? 4>($($arg),*),
        }
    }};
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn row_kernels_match_plain_functions() -> Result<()> {
    let cuda = Cuda::new()?;
    let kernels = Kernels::load(&cuda)?;
    let shapes = [(64, 1), (96, 1), (128, 1), (128, 2), (128, 4), (192, 2), (256, 2), (384, 4), (512, 4)];
    for (seed, (width, run)) in shapes.into_iter().enumerate() {
        row_kernels_at(&cuda, &kernels, width, run, 31 + seed as u64)?;
    }
    Ok(())
}

/// The row kernels on rows of `width` values, a run of `run` pairs of words a lane.
#[allow(non_snake_case)]
fn row_kernels_at(cuda: &Cuda, k: &Kernels, WIDTH: usize, run: usize, seed: u64) -> Result<()> {
    let mut random = Random(seed);
    let (active, inverse_width) = ((WIDTH / (4 * run)) as u32, 1.0 / WIDTH as f32);
    let (rows, eps, gamma) = (37, 1e-5, 0.125);
    let n = rows * WIDTH;
    let (x, o, g) = (values(&mut random, n, 2.0), values(&mut random, n, 3.0), values(&mut random, n, 1.0));
    let (gx, go, gg) = (cuda.upload(&words(&x))?, cuda.upload(&words(&o))?, cuda.upload(&words(&g))?);
    let (mut y, mut rinv) = (cuda.alloc::<u32>(n / 2)?, cuda.alloc::<f32>(rows)?);
    // norm_rows
    by_run!(run, k, norm_rows(rows_grid(rows), &gx, &mut y, &mut rinv, rows, active, eps as f32, inverse_width))?;
    let r: Vec<f64> = x.chunks(WIDTH).map(|row| rms_inverse(row, eps)).collect();
    let want: Vec<f64> = (0..n).map(|i| x[i] * r[i / WIDTH]).collect();
    near("norm_rows", &unpack(&y.read()?), &want, rounded);
    near("norm_rows rinv", &rinv.read()?, &r, |w| 1e-6 * w.abs());
    // add_norm
    #[rustfmt::skip]
    by_run!(run, k, add_norm(rows_grid(rows), &gx, &go, &mut y, &mut rinv, rows, active, eps as f32, inverse_width,
            gamma as f32))?;
    let r: Vec<f64> = o.chunks(WIDTH).map(|row| rms_inverse(row, eps)).collect();
    let want: Vec<f64> = (0..n).map(|i| x[i] + gamma * o[i] * r[i / WIDTH]).collect();
    near("add_norm", &unpack(&y.read()?), &want, rounded);
    near("add_norm rinv", &rinv.read()?, &r, |w| 1e-6 * w.abs());
    // norm_back of BF16 and of FP32, of `r` as add_norm left it
    let r32: Vec<f64> = rinv.read()?.iter().map(|&v| f64::from(v)).collect();
    let back = |g: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0; n];
        for (row, &r) in r32.iter().enumerate().take(rows) {
            let at = row * WIDTH;
            let y: Vec<f64> = (0..WIDTH).map(|c| o[at + c] * r).collect();
            let mean = (0..WIDTH).map(|c| g[at + c] * y[c]).sum::<f64>() / WIDTH as f64;
            (0..WIDTH).for_each(|c| out[at + c] = gamma * r * (g[at + c] - y[c] * mean));
        }
        out
    };
    let (none_u, mut none_f) = (cuda.upload(&[0u32])?, cuda.upload(&[0f32])?);
    let none_c = cuda.upload(&[0f32])?;
    #[rustfmt::skip]
    by_run!(run, k, norm_back<0>(rows_grid(rows), &gg, &none_c, &go, &rinv, &mut y, &mut none_f, rows, active,
            inverse_width, gamma as f32))?;
    near("norm_back bf16", &unpack(&y.read()?), &back(&g), rounded);
    let g32 = values(&mut random, n, 1.0);
    let mut out32 = cuda.alloc::<f32>(n)?;
    let mut none_w = cuda.upload(&[0u32])?;
    let g32_buffer = cuda.upload(&floats(&g32))?;
    #[rustfmt::skip]
    by_run!(run, k, norm_back<1>(rows_grid(rows), &none_u, &g32_buffer, &go, &rinv, &mut none_w, &mut out32, rows,
            active, inverse_width, gamma as f32))?;
    near("norm_back f32", &out32.read()?, &back(&g32), |w| 1e-5 * (1.0 + w.abs()));
    // embed and embed_back, a token past the vocabulary among them
    let vocab = 11;
    let table = values(&mut random, vocab * WIDTH, 1.0);
    let tokens: Vec<u32> = (0..rows).map(|r| if r == 5 { vocab as u32 } else { (r * 7 % vocab) as u32 }).collect();
    let gt = cuda.upload(&tokens)?;
    let table_buffer = cuda.upload(&words(&table))?;
    by_run!(run, k, embed(rows_grid(rows), &table_buffer, &gt, &mut y, rows, active, vocab))?;
    let want: Vec<f64> = (0..n)
        .map(|i| match tokens[i / WIDTH] as usize {
            t if t < vocab => table[t * WIDTH + i % WIDTH],
            _ => 0.0,
        })
        .collect();
    near("embed", &unpack(&y.read()?), &want, |_| 0.0);
    let start = values(&mut random, vocab * WIDTH, 1.0);
    let mut dtable = cuda.upload(&floats(&start))?;
    by_run!(run, k, embed_back(rows_grid(rows), &gx, &gt, &mut dtable, rows, active, vocab))?;
    let mut want = start.clone();
    for (i, &v) in x.iter().enumerate() {
        if let t @ 0..11 = tokens[i / WIDTH] as usize {
            want[t * WIDTH + i % WIDTH] += v;
        }
    }
    near("embed_back", &dtable.read()?, &want, |w| 1e-5 * (1.0 + w.abs()));
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn loss_and_update_kernels_match_plain_functions() -> Result<()> {
    let cuda = Cuda::new()?;
    let k = Kernels::load(&cuda)?;
    let mut random = Random(37);
    // xent: 97 classes of 128 logits a row, rows without a target and one past the classes
    let (rows, classes, scale) = (45, 97, 0.25);
    let logits: Vec<f64> = (0..rows * 128).map(|_| f64::from(((2.0 * random.unit() - 1.0) * 6.0) as f32)).collect();
    let mut logits = logits;
    logits[3 * 128 + 10] = logits[3 * 128 + 4]; // a tie, which the first wins
    let targets: Vec<u32> = (0..rows)
        .map(|r| match r % 5 {
            0 => u32::MAX,
            1 => 200,
            _ => (r * 13 % classes) as u32,
        })
        .collect();
    let (gl, gt) = (cuda.upload(&floats(&logits))?, cuda.upload(&targets)?);
    let (mut d, mut sums, mut hits) = (cuda.upload(&vec![7u32; rows * 64])?, cuda.upload(&[0.5f32])?, cuda.upload(&[3u32])?);
    k.xent::<1>(rows_grid(rows), &gl, &gt, &mut d, &mut sums, &mut hits, rows, classes, scale as f32)?;
    let (mut loss, mut hit, mut want) = (0.5, 3u32, vec![0.0; rows * 128]);
    for r in 0..rows {
        let z = &logits[r * 128..r * 128 + classes];
        let top = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let lse = top + z.iter().map(|v| (v - top).exp()).sum::<f64>().ln();
        let t = targets[r] as usize;
        if t >= classes {
            continue;
        }
        loss += lse - z[t];
        let best = (0..classes).fold(0, |b, q| if z[q] > z[b] { q } else { b });
        hit += u32::from(best == t);
        for q in 0..classes {
            want[r * 128 + q] = scale * ((z[q] - lse).exp() - f64::from(q == t));
        }
    }
    near("xent dlogits", &unpack(&d.read()?), &want, rounded);
    near("xent loss", &sums.read()?, &[loss], |w| 1e-5 * w.abs());
    assert_eq!(hits.read()?, [hit], "xent hits");
    let (mut sums0, mut hits0) = (cuda.upload(&[0f32])?, cuda.upload(&[0u32])?);
    let mut none = cuda.upload(&[0u32])?;
    k.xent::<0>(rows_grid(rows), &gl, &gt, &mut none, &mut sums0, &mut hits0, rows, classes, scale as f32)?;
    near("xent loss alone", &sums0.read()?, &[loss - 0.5], |w| 1e-5 * w.abs());
    assert_eq!(hits0.read()?, [hit - 3], "xent hits alone");
    // cap: above norm 1 and below it, of 8, 16 and 32 values
    for (size, values) in [(3.0, 16), (0.1, 16), (3.0, 8), (0.1, 32)] {
        let g: Vec<f64> = (0..values).map(|_| f64::from(((2.0 * random.unit() - 1.0) * size) as f32)).collect();
        let mut gg = cuda.upload(&floats(&g))?;
        k.cap(Grid::of([1, 1, 1], [32, 1, 1]), &mut gg, (values / 2) as u32)?;
        let norm = g.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0);
        let want: Vec<f64> = g.iter().map(|v| v / norm).collect();
        near("cap", &gg.read()?, &want, |w| 1e-6 * (1.0 + w.abs()));
    }
    // adamw: 1000 pairs, the first 600 decayed
    let (pairs, decayed) = (1000, 600);
    let (n, rate, decay, step) = (2 * pairs, 3e-3, 1e-4, 7);
    let p = values(&mut random, n, 1.0);
    let m: Vec<f64> = values(&mut random, n, 0.01);
    let v: Vec<f64> = values(&mut random, n, 1e-4).iter().map(|x| x.abs()).collect();
    let g = values(&mut random, n, 0.01);
    let (bc1, bc2) = (1.0 - 0.9f64.powi(step), (1.0 - 0.98f64.powi(step)).sqrt());
    let hyper = [(1.0 - rate * decay) as f32, (rate / bc1) as f32, bc2 as f32];
    let (mut gp, mut gm, mut gv) = (cuda.upload(&floats(&p))?, cuda.upload(&floats(&m))?, cuda.upload(&floats(&v))?);
    let mut low = cuda.upload(&vec![0u32; decayed])?;
    let grid = Grid::of([pairs.div_ceil(256), 1, 1], [256, 1, 1]);
    k.adamw(grid, &mut gp, &mut gm, &mut gv, &cuda.upload(&floats(&g))?, &mut low, &cuda.upload(&hyper)?, pairs, decayed)?;
    let (mut wp, mut wm, mut wv) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        let x = if i < 2 * decayed { p[i] * f64::from(hyper[0]) } else { p[i] };
        wm[i] = m[i] + 0.1 * (g[i] - m[i]);
        wv[i] = 0.98 * v[i] + 0.02 * g[i] * g[i];
        wp[i] = x - f64::from(hyper[1]) * wm[i] / (wv[i].sqrt() / f64::from(hyper[2]) + 1e-8);
    }
    near("adamw p", &gp.read()?, &wp, |w| 1e-6 * (1.0 + w.abs()));
    near("adamw m", &gm.read()?, &wm, |w| 1e-6 * w.abs() + 1e-9);
    near("adamw v", &gv.read()?, &wv, |w| 1e-6 * w.abs() + 1e-12);
    near("adamw low", &unpack(&low.read()?), &wp[..2 * decayed], rounded);
    // angles: 3 positions of 16 bands, offsets far from 0
    let (bands, positions) = (16, 3);
    let offset: Vec<f64> = (0..bands).map(|_| f64::from(((2.0 * random.unit() - 1.0) * 2.0) as f32)).collect();
    let freq: Vec<f64> = (0..bands).map(|b| f64::from(10000f64.powf(-2.0 * b as f64 / 32.0) as f32)).collect();
    let (mut c, mut s, mut th) = (cuda.alloc::<f32>(48)?, cuda.alloc::<f32>(48)?, cuda.alloc::<f32>(48)?);
    let grid = Grid::of([1, 1, 1], [bands, positions, 1]);
    k.angles(grid, &cuda.upload(&floats(&offset))?, &cuda.upload(&floats(&freq))?, &mut c, &mut s, &mut th, bands, positions)?;
    let theta: Vec<f64> = (0..positions * bands).map(|i| (i / bands) as f64 * freq[i % bands] * offset[i % bands].exp()).collect();
    near("angles theta", &th.read()?, &theta, |w| 1e-6 * w.abs());
    near("angles cos", &c.read()?, &theta.iter().map(|t| t.cos()).collect::<Vec<_>>(), |_| 4e-6);
    near("angles sin", &s.read()?, &theta.iter().map(|t| t.sin()).collect::<Vec<_>>(), |_| 4e-6);
    // zero
    let mut z = cuda.upload(&vec![1f32; 1000])?;
    k.zero(Grid::of([4, 1, 1], [256, 1, 1]), &mut z, 999)?;
    let got = z.read()?;
    assert!(got[..999].iter().all(|&v| v == 0.0) && got[999] == 1.0, "zero");
    Ok(())
}
