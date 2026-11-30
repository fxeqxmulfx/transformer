//! Every kernel of `dense` against its plain Rust function. The kernels whose operations are all
//! rounded to nearest give the same bits; the ones that sum over a warp or take the GPU's
//! approximations have a bound on the error.
use super::kernels::Kernels;
use crate::Result;
use kernite_cuda::{Buffer, Cuda, Grid, bf16};

/// Floats of both signs over many magnitudes, with zeros among them.
fn values(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|i| {
            state = state
                .wrapping_mul(0x5851f42d4c957f2d)
                .wrapping_add(0x14057b7ef767814f);
            let unit = (state >> 40) as f32 / 8_388_608.0 - 1.0;
            let scale = 10f32.powi((state >> 33) as i32 % 7 - 3);
            if i % 17 == 0 { 0.0 } else { unit * scale }
        })
        .collect()
}

/// Floats in `[-1, 1)` without the spread of magnitudes.
fn units(count: usize, seed: u64) -> Vec<f32> {
    values(count, seed)
        .into_iter()
        .map(|v| v.clamp(-1.0, 1.0))
        .collect()
}

/// How far a result is from the exact one, relative to the size of the sum that it is of.
fn error(got: f32, want: f64, size: f64) -> f64 {
    (f64::from(got) - want).abs() / size.max(1e-300)
}

/// Blocks of 128 threads for `count` elements.
pub(super) fn elements(count: usize) -> Grid {
    Grid::new(count.div_ceil(128) as u32, 128)
}

/// One warp for each row.
pub(super) fn warps(rows: usize) -> Grid {
    Grid::new(rows as u32, 32)
}

/// Check the elements that a kernel left in `out` but the last, which it must not touch.
fn check(name: &str, out: &mut Buffer<f32>, want: &dyn Fn(usize) -> f32) -> Result<()> {
    let got = out.read()?;
    let last = got.len() - 1;
    for i in 0..last {
        let want = want(i);
        assert_eq!(
            got[i].to_bits(),
            want.to_bits(),
            "{name} at {i}: {} {want}",
            got[i]
        );
    }
    assert_eq!(got[last], 7.0, "{name} wrote past its count");
    out.write(&vec![7.0f32; got.len()])?;
    println!("{name}: the same bits");
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_elementwise_kernels_match_plain_rust() -> Result<()> {
    const N: usize = 1000;
    let cuda = Cuda::new()?;
    let kernels = Kernels::load(&cuda)?;
    let (a, b, c) = (values(N, 1), values(N, 2), values(N, 3));
    let gamma = 0.37f32;
    let (a_gpu, b_gpu, c_gpu) = (cuda.upload(&a)?, cuda.upload(&b)?, cuda.upload(&c)?);
    let gamma_gpu = cuda.upload(&[gamma])?;
    let grid = elements(N);
    // The last element is past the count of every launch, and stays as it was.
    let mut out = cuda.upload(&[7.0f32; N])?;
    let count = N as u32 - 1;
    unsafe {
        kernels.round_bf16(grid, out.ptr(), a_gpu.ptr(), count)?;
    }
    check("round_bf16", &mut out, &|i| bf16::from_f32(a[i]).to_f32())?;
    unsafe {
        kernels.half_readout(grid, out.ptr(), a_gpu.ptr(), count)?;
    }
    check("half_readout", &mut out, &|i| a[i] * 0.5)?;
    unsafe {
        kernels.gain_residual(
            grid,
            out.ptr(),
            a_gpu.ptr(),
            b_gpu.ptr(),
            gamma_gpu.ptr(),
            count,
        )?;
    }
    check("gain_residual", &mut out, &|i| gamma.mul_add(b[i], a[i]))?;
    unsafe {
        kernels.scaled_residual::<false, false>(
            grid,
            out.ptr(),
            a_gpu.ptr(),
            b_gpu.ptr(),
            gamma,
            count,
        )?;
    }
    check("scaled_residual forward", &mut out, &|i| {
        gamma.mul_add(b[i], a[i])
    })?;
    unsafe {
        kernels.scaled_residual::<false, true>(
            grid,
            out.ptr(),
            a_gpu.ptr(),
            b_gpu.ptr(),
            gamma,
            count,
        )?;
    }
    check("scaled_residual forward ReLU", &mut out, &|i| {
        gamma.mul_add(b[i].max(0.0), a[i])
    })?;
    unsafe {
        kernels.scaled_residual::<true, false>(
            grid,
            out.ptr(),
            a_gpu.ptr(),
            b_gpu.ptr(),
            gamma,
            count,
        )?;
    }
    check("scaled_residual backward", &mut out, &|i| a[i] * gamma)?;
    unsafe {
        kernels.scaled_residual::<true, true>(
            grid,
            out.ptr(),
            a_gpu.ptr(),
            b_gpu.ptr(),
            gamma,
            count,
        )?;
    }
    check("scaled_residual backward ReLU", &mut out, &|i| {
        if b[i] > 0.0 { a[i] * gamma } else { 0.0 }
    })?;
    unsafe {
        kernels.relu::<false>(grid, out.ptr(), a_gpu.ptr(), b_gpu.ptr(), count)?;
    }
    check("relu", &mut out, &|i| a[i].max(0.0))?;
    unsafe {
        kernels.relu::<true>(grid, out.ptr(), a_gpu.ptr(), c_gpu.ptr(), count)?;
    }
    check("relu backward", &mut out, &|i| {
        if a[i] > 0.0 { c[i] } else { 0.0 }
    })?;
    out.write(&a)?;
    unsafe {
        kernels.sgd(grid, out.ptr(), b_gpu.ptr(), count, gamma)?;
    }
    let got = out.read()?;
    for i in 0..N - 1 {
        assert_eq!(
            got[i].to_bits(),
            gamma.mul_add(-b[i], a[i]).to_bits(),
            "sgd at {i}"
        );
    }
    assert_eq!(got[N - 1], a[N - 1], "sgd wrote past its count");
    println!("sgd: the same bits");
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_silu_matches_plain_rust() -> Result<()> {
    const N: usize = 1000;
    let cuda = Cuda::new()?;
    let kernels = Kernels::load(&cuda)?;
    let (x, g) = (values(N, 4), units(N, 5));
    let (x_gpu, g_gpu) = (cuda.upload(&x)?, cuda.upload(&g)?);
    let out = cuda.alloc::<f32>(N)?;
    let mut worst = [0.0f64; 2];
    for (backward, worst) in [false, true].into_iter().zip(&mut worst) {
        unsafe {
            if backward {
                kernels.silu::<true>(elements(N), out.ptr(), x_gpu.ptr(), g_gpu.ptr(), N as u32)?;
            } else {
                kernels.silu::<false>(
                    elements(N),
                    out.ptr(),
                    x_gpu.ptr(),
                    g_gpu.ptr(),
                    N as u32,
                )?;
            }
        }
        for (i, got) in out.read()?.into_iter().enumerate() {
            let v = f64::from(x[i]);
            let s = 1.0 / (1.0 + (-v).exp());
            let want = if backward {
                f64::from(g[i]) * (s + v * s * (1.0 - s))
            } else {
                v * s
            };
            // Absolute for small values, where a relative error has no meaning.
            *worst = worst.max(error(got, want, want.abs().max(1.0)));
        }
    }
    println!("silu: error {:.1e}, backward {:.1e}", worst[0], worst[1]);
    assert!(worst.into_iter().all(|worst| worst < 1e-5), "{worst:?}");
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_gains_match_plain_rust() -> Result<()> {
    // `gain_sum` is of one warp, and a row of `gain_backward` has 128 channels.
    const ROWS: usize = 500;
    let cuda = Cuda::new()?;
    let kernels = Kernels::load(&cuda)?;
    let (dresidual, branch) = (units(ROWS * 128, 6), units(ROWS * 128, 7));
    let gamma = -0.81f32;
    let (dresidual_gpu, branch_gpu) = (cuda.upload(&dresidual)?, cuda.upload(&branch)?);
    let gamma_gpu = cuda.upload(&[gamma])?;
    let dbranch = cuda.alloc::<f32>(ROWS * 128)?;
    // The rows past the count are not part of the sum.
    let partials = cuda.upload(&[1e3f32; 512])?;
    let total = cuda.alloc::<f32>(1)?;
    unsafe {
        kernels.gain_backward(
            warps(ROWS),
            dbranch.ptr(),
            partials.ptr(),
            dresidual_gpu.ptr(),
            branch_gpu.ptr(),
            gamma_gpu.ptr(),
            ROWS as u32,
        )?;
        kernels.gain_sum(Grid::new(1, 32), total.ptr(), partials.ptr(), ROWS as u32)?;
    }
    for (i, got) in dbranch.read()?.into_iter().enumerate() {
        assert_eq!(
            got.to_bits(),
            (gamma * dresidual[i]).to_bits(),
            "dbranch {i}"
        );
    }
    let (mut worst, mut sum, mut size) = (0.0f64, 0.0f64, 0.0f64);
    let partials = partials.read()?;
    for (row, &got) in partials.iter().take(ROWS).enumerate() {
        let terms = (0..128)
            .map(|j| f64::from(dresidual[row * 128 + j]) * f64::from(branch[row * 128 + j]));
        let want: f64 = terms.clone().sum();
        worst = worst.max(error(got, want, terms.map(f64::abs).sum()));
        sum += f64::from(got);
        size += f64::from(got.abs());
    }
    let summed = error(total.read()?[0], sum, size);
    println!(
        "gain_backward: gamma the same bits, sum error {worst:.1e}; gain_sum error {summed:.1e}"
    );
    assert!(worst < 1e-5 && summed < 1e-5, "{worst} {summed}");
    Ok(())
}

/// A row norm of `WIDTH` columns, forward or back, in FP64.
fn plain_norm(x: &[f32], g: &[f32], back: bool) -> Vec<f64> {
    let mean = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / x.len() as f64;
    let inv = (mean + 1e-5).sqrt().recip();
    let y: Vec<f64> = x.iter().map(|&v| f64::from(v) * inv).collect();
    if !back {
        return y;
    }
    let dot = y.iter().zip(g).map(|(y, &g)| y * f64::from(g)).sum::<f64>() / x.len() as f64;
    y.iter()
        .zip(g)
        .map(|(y, &g)| (f64::from(g) - y * dot) * inv)
        .collect()
}

fn check_norm<const WIDTH: usize, const BACK: bool>(cuda: &Cuda, kernels: &Kernels) -> Result<f64> {
    const ROWS: usize = 37;
    let (x, g) = (units(ROWS * WIDTH, 8), units(ROWS * WIDTH, 9));
    let (x_gpu, g_gpu) = (cuda.upload(&x)?, cuda.upload(&g)?);
    let out = cuda.upload(&vec![5.0f32; ROWS * WIDTH + WIDTH])?;
    unsafe {
        kernels.norm::<WIDTH, BACK>(
            warps(ROWS),
            out.ptr(),
            x_gpu.ptr(),
            g_gpu.ptr(),
            ROWS as u32,
        )?;
    }
    let got = out.read()?;
    assert!(
        got[ROWS * WIDTH..].iter().all(|&v| v == 5.0),
        "norm wrote past its rows"
    );
    let mut worst = 0.0f64;
    for row in 0..ROWS {
        let at = row * WIDTH..(row + 1) * WIDTH;
        let want = plain_norm(&x[at.clone()], &g[at.clone()], BACK);
        // Back, the subtraction cancels: the error is relative to the terms.
        let size = want.iter().map(|v| v.abs()).fold(0.0, f64::max);
        for (got, want) in got[at].iter().zip(&want) {
            worst = worst.max(error(*got, *want, size));
        }
    }
    Ok(worst)
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_norms_match_plain_rust() -> Result<()> {
    let cuda = Cuda::new()?;
    let kernels = Kernels::load(&cuda)?;
    macro_rules! widths {
        ($($width:literal),*) => {
            [$((
                $width,
                check_norm::<$width, false>(&cuda, &kernels)?,
                check_norm::<$width, true>(&cuda, &kernels)?,
            )),*]
        };
    }
    for (width, forward, back) in widths!(11, 22, 32, 64, 97, 128, 256) {
        println!("norm {width}: error {forward:.1e}, backward {back:.1e}");
        assert!(forward < 2e-6 && back < 1e-5, "{width}: {forward} {back}");
    }
    Ok(())
}
