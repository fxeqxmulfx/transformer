//! Stress tests of the elementwise kernels of `dense` and of its gains. All FP32 numbers where one
//! number decides the result, and millions of hostile ones where several do. Counts around the sizes
//! of a warp and a block, and guards around all memory.
use super::kernels::Kernels;
use super::tests::{adam, elements, warps};
use crate::Result;
use crate::stress::{Guarded, Rng, assert_all, finite, hostile, rows_of, same};
use kernite_cuda::{Cuda, Grid, bf16};

/// Sizes around the warp, the block, and what the launches round up to.
const COUNTS: [usize; 12] = [1, 2, 31, 32, 33, 63, 127, 128, 129, 255, 1000, 4096];
/// Elements per launch of the sweeps over all of FP32.
const CHUNK: usize = 1 << 24;

/// Every one of the 2^32 bit patterns through a kernel of one argument.
fn exhaustive(
    name: &str,
    run: &dyn Fn(Grid, &Guarded, &Guarded, u32) -> Result<()>,
    want: &(dyn Fn(f32) -> f32 + Sync),
) -> Result<()> {
    let cuda = Cuda::new()?;
    for chunk in 0..(1u64 << 32) / CHUNK as u64 {
        let base = (chunk * CHUNK as u64) as u32;
        let input: Vec<f32> = (0..CHUNK as u32)
            .map(|i| f32::from_bits(base.wrapping_add(i)))
            .collect();
        let source = Guarded::of(&cuda, &input)?;
        let out = Guarded::new(&cuda, CHUNK)?;
        run(elements(CHUNK), &out, &source, CHUNK as u32)?;
        assert_all(name, &out.floats(name)?, &|i| want(input[i]));
    }
    println!("{name}: all 2^32 numbers");
    Ok(())
}

#[test]
#[ignore = "stress; requires NVIDIA CUDA, a minute"]
fn gpu_stress_every_number_through_the_one_argument_kernels() -> Result<()> {
    let cuda = Cuda::new()?;
    let kernels = Kernels::load(&cuda)?;
    exhaustive(
        "round_bf16",
        &|grid, out, source, count| unsafe {
            Ok(kernels.round_bf16(grid, out.ptr(), source.ptr(), count)?)
        },
        &|x| bf16::from_f32(x).to_f32(),
    )?;
    exhaustive(
        "half_readout",
        &|grid, out, source, count| unsafe {
            Ok(kernels.half_readout(grid, out.ptr(), source.ptr(), count)?)
        },
        &|x| x * 0.5,
    )?;
    exhaustive(
        "relu",
        &|grid, out, source, count| unsafe {
            Ok(kernels.relu::<false>(grid, out.ptr(), source.ptr(), source.ptr(), count)?)
        },
        &|x| x.max(0.0),
    )?;
    Ok(())
}

/// The worst error of SiLU and its derivative over all finite FP32 numbers, relative to the value.
/// Where it is below the smallest normal number, the error is absolute.
#[test]
#[ignore = "stress; requires NVIDIA CUDA, two minutes"]
fn gpu_stress_every_number_through_silu() -> Result<()> {
    let cuda = Cuda::new()?;
    let kernels = Kernels::load(&cuda)?;
    let ones = Guarded::of(&cuda, &vec![1.0; CHUNK])?;
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    for back in [false, true] {
        let (mut worst, mut worst_at) = (0.0f64, 0.0f32);
        for chunk in 0..(1u64 << 32) / CHUNK as u64 {
            let base = (chunk * CHUNK as u64) as u32;
            let input: Vec<f32> = (0..CHUNK as u32)
                .map(|i| f32::from_bits(base.wrapping_add(i)))
                .collect();
            let source = Guarded::of(&cuda, &input)?;
            let out = Guarded::new(&cuda, CHUNK)?;
            unsafe {
                if back {
                    kernels.silu::<true>(
                        elements(CHUNK),
                        out.ptr(),
                        source.ptr(),
                        ones.ptr(),
                        CHUNK as u32,
                    )?;
                } else {
                    kernels.silu::<false>(
                        elements(CHUNK),
                        out.ptr(),
                        source.ptr(),
                        ones.ptr(),
                        CHUNK as u32,
                    )?;
                }
            }
            let got = out.floats("silu")?;
            let parts: Vec<(f64, f32)> = std::thread::scope(|scope| {
                let tasks: Vec<_> = input
                    .chunks(CHUNK.div_ceil(threads))
                    .zip(got.chunks(CHUNK.div_ceil(threads)))
                    .map(|(input, got)| {
                        scope.spawn(move || {
                            let mut worst = (0.0f64, 0.0f32);
                            for (&x, &got) in input.iter().zip(got) {
                                if !x.is_finite() {
                                    continue;
                                }
                                let v = f64::from(x);
                                let s = 1.0 / (1.0 + (-v).exp());
                                let want = if back { s + v * s * (1.0 - s) } else { v * s };
                                // The derivative is zero near -1.278, where its terms are not.
                                let terms = if back {
                                    s + (v * s * (1.0 - s)).abs()
                                } else {
                                    want.abs()
                                };
                                let size = terms.max(f64::from(f32::MIN_POSITIVE));
                                let error = (f64::from(got) - want).abs() / size.max(1e-30);
                                // A negative tail underflows in FP32 and not in FP64.
                                let tail = want.abs() < 1e-30;
                                let error = if tail {
                                    (f64::from(got) - want).abs() / 1e-30
                                } else {
                                    error
                                };
                                if !(error <= worst.0) {
                                    worst = (error, x);
                                }
                            }
                            worst
                        })
                    })
                    .collect();
                tasks.into_iter().map(|t| t.join().unwrap()).collect()
            });
            for (error, x) in parts {
                if !(error <= worst) {
                    (worst, worst_at) = (error, x);
                }
            }
        }
        println!("silu back {back}: worst relative error {worst:.2e} at {worst_at:e}");
        assert!(worst < 1e-5, "{worst} at {worst_at}");
    }
    Ok(())
}

/// The kernels of several numbers, on hostile inputs of every size.
#[test]
#[ignore = "stress; requires NVIDIA CUDA"]
fn gpu_stress_elementwise_kernels_of_several_numbers() -> Result<()> {
    let cuda = Cuda::new()?;
    let kernels = Kernels::load(&cuda)?;
    for (seed, n) in COUNTS.into_iter().chain([1 << 20]).enumerate() {
        let seed = seed as u64;
        let (a, b, c) = (
            hostile(seed, n),
            hostile(seed + 100, n),
            hostile(seed + 200, n),
        );
        for gamma in [
            0.0f32,
            -0.0,
            1.0,
            -0.37,
            1e-38,
            1e30,
            f32::MAX,
            f32::INFINITY,
            f32::NAN,
        ] {
            let (x, y, z) = (
                Guarded::of(&cuda, &a)?,
                Guarded::of(&cuda, &b)?,
                Guarded::of(&cuda, &c)?,
            );
            let gain = cuda.upload(&[gamma])?;
            let out = Guarded::new(&cuda, n)?;
            let (grid, count) = (elements(n), n as u32);
            let check = |name: &str, want: &(dyn Fn(usize) -> f32 + Sync)| -> Result<()> {
                assert_all(
                    &format!("{name}, gain {gamma}, {n}"),
                    &out.floats(name)?,
                    want,
                );
                Ok(())
            };
            unsafe { kernels.gain_residual(grid, out.ptr(), x.ptr(), y.ptr(), gain.ptr(), count)? };
            check("gain_residual", &|i| gamma.mul_add(b[i], a[i]))?;
            unsafe {
                kernels.scaled_residual::<false, false>(
                    grid,
                    out.ptr(),
                    x.ptr(),
                    y.ptr(),
                    gamma,
                    count,
                )?
            };
            check("scaled_residual", &|i| gamma.mul_add(b[i], a[i]))?;
            unsafe {
                kernels.scaled_residual::<false, true>(
                    grid,
                    out.ptr(),
                    x.ptr(),
                    y.ptr(),
                    gamma,
                    count,
                )?
            };
            check("scaled_residual ReLU", &|i| gamma.mul_add(relu(b[i]), a[i]))?;
            unsafe {
                kernels.scaled_residual::<true, false>(
                    grid,
                    out.ptr(),
                    x.ptr(),
                    y.ptr(),
                    gamma,
                    count,
                )?
            };
            check("scaled_residual back", &|i| a[i] * gamma)?;
            unsafe {
                kernels.scaled_residual::<true, true>(
                    grid,
                    out.ptr(),
                    x.ptr(),
                    y.ptr(),
                    gamma,
                    count,
                )?
            };
            check("scaled_residual back ReLU", &|i| {
                if b[i] > 0.0 { a[i] * gamma } else { 0.0 }
            })?;
            unsafe { kernels.relu::<true>(grid, out.ptr(), x.ptr(), z.ptr(), count)? };
            check("relu back", &|i| if a[i] > 0.0 { c[i] } else { 0.0 })?;
            let weights = Guarded::of(&cuda, &a)?;
            unsafe { kernels.sgd(grid, weights.ptr(), y.ptr(), count, gamma)? };
            assert_all(
                &format!("sgd, rate {gamma}, {n}"),
                &weights.floats("sgd")?,
                &|i| gamma.mul_add(-b[i], a[i]),
            );
        }
    }
    println!("gain_residual, scaled_residual, relu back, sgd: the same bits");
    Ok(())
}

/// PTX takes the number of a maximum with a NaN, as Rust does.
fn relu(x: f32) -> f32 {
    x.max(0.0)
}

/// AdamW on hostile weights, moments and gradients, with settings at the ends of their ranges.
#[test]
#[ignore = "stress; requires NVIDIA CUDA"]
fn gpu_stress_adamw() -> Result<()> {
    let cuda = Cuda::new()?;
    let kernels = Kernels::load(&cuda)?;
    let settings = [
        adam(1, 0.1, 1e-4, 0.9, 0.98, 1e-8),
        adam(1, 0.01, 1.0, 0.0, 0.9, 1e-3),
        adam(400, 1e-5, 10.0, 0.99, 0.9999, 1e-10),
        adam(3, 0.0, 0.0, 0.5, 0.5, 1e-4),
    ];
    for (seed, n) in COUNTS.into_iter().chain([1 << 20]).enumerate() {
        let seed = seed as u64;
        let [p, m, v, g] = [0, 100, 200, 300].map(|offset| hostile(seed + offset, n));
        let gradient = Guarded::of(&cuda, &g)?;
        for (at, settings) in settings.into_iter().enumerate() {
            let state = [
                Guarded::of(&cuda, &p)?,
                Guarded::of(&cuda, &m)?,
                Guarded::of(&cuda, &v)?,
            ];
            unsafe {
                kernels.adamw(
                    elements(n),
                    state[0].ptr(),
                    state[1].ptr(),
                    state[2].ptr(),
                    gradient.ptr(),
                    n as u32,
                    settings.speed,
                    settings.shrink,
                    settings.root,
                    settings.first_mix,
                    settings.beta2,
                    settings.second_mix,
                    settings.epsilon,
                )?;
            }
            for (part, buffer) in state.iter().enumerate() {
                let name = format!("adamw part {part}, settings {at}, {n}");
                assert_all(&name, &buffer.floats(&name)?, &|i| {
                    settings.plain(p[i], m[i], v[i], g[i])[part]
                });
            }
            gradient.bits("adamw gradient")?;
        }
    }
    println!("adamw: the same bits on hostile numbers of every size");
    Ok(())
}

/// The gains: the product of a row with its partial sum, and the sum of the partials.
#[test]
#[ignore = "stress; requires NVIDIA CUDA"]
fn gpu_stress_gains() -> Result<()> {
    let cuda = Cuda::new()?;
    let kernels = Kernels::load(&cuda)?;
    for (seed, rows) in [1usize, 2, 31, 32, 33, 255, 511, 512]
        .into_iter()
        .enumerate()
    {
        let seed = seed as u64;
        // Moderate magnitudes: a sum of 128 products needs its terms to be of a size.
        let shrink = |v: Vec<f32>| -> Vec<f32> {
            v.into_iter().map(|v| (v.abs() % 8.0).copysign(v)).collect()
        };
        let (dresidual, branch) = (
            shrink(finite(seed, rows * 128)),
            shrink(finite(seed + 50, rows * 128)),
        );
        for gamma in [0.0f32, 1.0, -0.81, 1e-30, 1e30] {
            let (d, b) = (
                Guarded::of(&cuda, &dresidual)?,
                Guarded::of(&cuda, &branch)?,
            );
            let gain = cuda.upload(&[gamma])?;
            let dbranch = Guarded::new(&cuda, rows * 128)?;
            let partials = Guarded::new(&cuda, rows)?;
            let total = Guarded::new(&cuda, 1)?;
            unsafe {
                kernels.gain_backward(
                    warps(rows),
                    dbranch.ptr(),
                    partials.ptr(),
                    d.ptr(),
                    b.ptr(),
                    gain.ptr(),
                    rows as u32,
                )?;
                kernels.gain_sum(Grid::new(1, 32), total.ptr(), partials.ptr(), rows as u32)?;
            }
            assert_all("gain_backward", &dbranch.floats("gain_backward")?, &|i| {
                gamma * dresidual[i]
            });
            let partial = partials.floats("partials")?;
            let mut sum = 0.0f64;
            let mut size = 0.0f64;
            for (row, &got) in partial.iter().enumerate() {
                let terms: Vec<f64> = (0..128)
                    .map(|j| f64::from(dresidual[row * 128 + j]) * f64::from(branch[row * 128 + j]))
                    .collect();
                let (want, own): (f64, f64) =
                    (terms.iter().sum(), terms.iter().map(|t| t.abs()).sum());
                assert!(
                    (f64::from(got) - want).abs() <= 1e-5 * own.max(1e-30),
                    "partial {row}: {got} {want}"
                );
                sum += f64::from(got);
                size += f64::from(got.abs());
            }
            let got = f64::from(total.floats("total")?[0]);
            assert!(
                (got - sum).abs() <= 1e-5 * size.max(1e-30),
                "gain_sum of {rows}: {got} {sum}"
            );
        }
    }
    println!("gain_backward, gain_sum: every row count");
    Ok(())
}

const _: fn(f32, f32) -> bool = same;

/// A row in FP64, forward or back. A number that is not finite is where it is, as FP32 has it.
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

fn stress_norm<const WIDTH: usize, const BACK: bool>(
    cuda: &Cuda,
    kernels: &Kernels,
) -> Result<f64> {
    const ROWS: usize = 600;
    let x = rows_of(WIDTH, ROWS);
    let g: Vec<f32> = {
        let mut rng = crate::stress::Rng(7);
        (0..WIDTH * ROWS)
            .map(|_| (rng.next() >> 40) as f32 / 8_388_608.0 - 1.0)
            .collect()
    };
    let mut worst = 0.0f64;
    for rows in [1, 2, 31, 37, ROWS] {
        let (source, grad) = (
            Guarded::of(cuda, &x[..rows * WIDTH])?,
            Guarded::of(cuda, &g[..rows * WIDTH])?,
        );
        let out = Guarded::new(cuda, rows * WIDTH)?;
        unsafe {
            kernels.norm::<WIDTH, BACK>(
                warps(rows),
                out.ptr(),
                source.ptr(),
                grad.ptr(),
                rows as u32,
                crate::engine::DEFAULT_RMS_EPSILON,
            )?;
        }
        let got = out.floats("norm")?;
        for row in 0..rows {
            let at = row * WIDTH..(row + 1) * WIDTH;
            let want = plain_norm(&x[at.clone()], &g[at.clone()], BACK);
            let size = want
                .iter()
                .filter(|v| v.is_finite())
                .map(|v| v.abs())
                .fold(0.0, f64::max);
            for (i, (&got, &want)) in got[at].iter().zip(&want).enumerate() {
                if want.is_nan() {
                    assert!(
                        got.is_nan(),
                        "width {WIDTH} back {BACK} row {row} place {i}: {got}, want NaN"
                    );
                } else {
                    let error = (f64::from(got) - want).abs();
                    // The last bits of denormal numbers are lost, in the sum of which they are not.
                    let allowed = 1e-5 * size + 1e-43;
                    assert!(
                        error <= allowed || (BACK && error <= 1e-4 * size + 1e-43),
                        "width {WIDTH} back {BACK} row {row} place {i}: got {got:e}, want {want:e}"
                    );
                    worst = worst.max(error / (size + 1e-30));
                }
            }
        }
    }
    Ok(worst)
}

#[test]
#[ignore = "stress; requires NVIDIA CUDA"]
fn gpu_stress_norms_of_every_magnitude() -> Result<()> {
    let cuda = Cuda::new()?;
    let kernels = Kernels::load(&cuda)?;
    macro_rules! widths {
        ($($width:literal),*) => {
            $(
                let forward = stress_norm::<$width, false>(&cuda, &kernels)?;
                let back = stress_norm::<$width, true>(&cuda, &kernels)?;
                println!("norm {}: worst error {forward:.1e}, back {back:.1e}", $width);
            )*
        };
    }
    widths!(8, 11, 16, 22, 24, 32, 64, 97, 128, 256, 512);
    Ok(())
}

/// The loss, the hit and the derivatives of the other classes have the bits of the pinned `ops::loss`,
/// and the derivative at the target is the one of FP64, also where the loss is far under 1e-7.
#[test]
#[ignore = "stress; requires NVIDIA CUDA"]
fn gpu_stress_loss() -> Result<()> {
    const P: usize = 97;
    let cuda = Cuda::new()?;
    let kernels = Kernels::load(&cuda)?;
    let pinned = crate::ops::kernels::Kernels::load(&cuda)?;
    let mut rng = Rng(7);
    let mut worst = 0.0f64;
    let mut tiny = 0;
    for batch in [1usize, 2, 31, 32, 33, 511, 512] {
        let (mut logits, mut targets) = (Vec::with_capacity(batch * P), Vec::with_capacity(batch));
        for row in 0..batch {
            let scale = [1e-30f32, 1e-3, 1.0, 10.0, 60.0, 1e4][row % 6];
            let mut scores: Vec<f32> = (0..P)
                .map(|_| ((rng.next() >> 40) as f32 / 8_388_608.0 - 1.0) * scale)
                .collect();
            let target = (rng.next() % P as u64) as usize;
            match row % 5 {
                // The target far above the rest by 5 to 90, so that the loss is 1e-2 to 1e-38.
                0 | 1 => {
                    let gap = 5.0 + (rng.next() % 85) as f32;
                    scores.iter_mut().for_each(|v| *v = v.rem_euclid(1.0));
                    scores[target] = 1.0 + gap;
                }
                2 => scores.fill(2.5),
                3 => scores[target] = -1e5,
                _ => {}
            }
            targets.push(target as u32);
            logits.extend(scores);
        }
        let source = Guarded::of(&cuda, &logits)?;
        let list = cuda.upload(&targets)?;
        let outputs = || -> Result<_> {
            Ok((
                Guarded::new(&cuda, batch * P)?,
                Guarded::new(&cuda, batch)?,
                Guarded::new(&cuda, batch)?,
            ))
        };
        let ((mine, losses, hits), (theirs, their_losses, their_hits)) = (outputs()?, outputs()?);
        let n = batch as u32;
        unsafe {
            kernels.loss::<P>(
                warps(batch),
                mine.ptr(),
                losses.ptr(),
                hits.ptr(),
                source.ptr(),
                list.ptr(),
                n,
            )?;
            pinned.loss(
                warps(batch),
                theirs.ptr(),
                their_losses.ptr(),
                their_hits.ptr(),
                source.ptr(),
                list.ptr(),
                n,
            )?;
        }
        let (mine, theirs) = (mine.floats("dlogits")?, theirs.floats("pinned dlogits")?);
        assert_eq!(losses.bits("losses")?, their_losses.bits("pinned losses")?);
        assert_eq!(hits.bits("hits")?, their_hits.bits("pinned hits")?);
        for row in 0..batch {
            let target = targets[row] as usize;
            let scores: Vec<f64> = logits[row * P..][..P]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let terms: Vec<f64> = scores.iter().map(|v| (v - max).exp()).collect();
            let total: f64 = terms.iter().sum();
            let rest: f64 = (0..P).filter(|&c| c != target).map(|c| terms[c]).sum();
            for class in 0..P {
                let got = mine[row * P + class];
                if class != target {
                    assert!(
                        same(got, theirs[row * P + class]),
                        "row {row} class {class}"
                    );
                    continue;
                }
                let want = -rest / total / batch as f64;
                tiny += u32::from(want.abs() < 1e-8 / batch as f64);
                let error = (f64::from(got) - want).abs();
                // An error of FP32 in a score of 60 is one of the exponential.
                assert!(
                    error <= 4e-5 * want.abs() + 1e-37,
                    "row {row} of {batch}: target {got:e}, want {want:e}"
                );
                worst = worst.max(error / (want.abs() + 1e-37));
            }
        }
    }
    assert!(tiny > 100);
    println!(
        "loss: worst error at the target {worst:.1e}, {tiny} rows under 1e-8; the rest the pinned bits"
    );
    Ok(())
}

/// The cross-entropy of one row in FP64: the loss, whether the first class with the largest score
/// is the target, and the derivative of the mean over `batch` rows.
fn plain_loss(scores: &[f32], target: usize, batch: usize) -> (f64, u32, Vec<f64>) {
    let best = (1..scores.len()).fold(0, |best, j| if scores[j] > scores[best] { j } else { best });
    let wide: Vec<f64> = scores.iter().map(|&v| f64::from(v)).collect();
    let max = wide.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let terms: Vec<f64> = wide.iter().map(|v| (v - max).exp()).collect();
    let total: f64 = terms.iter().sum();
    let rest: f64 = (0..terms.len())
        .filter(|&c| c != target)
        .map(|c| terms[c])
        .sum();
    let gradient = (0..terms.len())
        .map(|c| if c == target { -rest } else { terms[c] } / total / batch as f64)
        .collect();
    (
        total.ln() + max - wide[target],
        u32::from(best == target),
        gradient,
    )
}

/// The loss of `CLASSES` classes on rows of every kind that `gpu_stress_loss` draws, against FP64.
fn stress_loss<const CLASSES: usize>(cuda: &Cuda, kernels: &Kernels) -> Result<(f64, f64)> {
    let mut rng = Rng(CLASSES as u64);
    let (mut worst_loss, mut worst_gradient) = (0.0f64, 0.0f64);
    for batch in [1usize, 2, 31, 33, 512] {
        let (mut logits, mut targets) = (Vec::new(), Vec::new());
        for row in 0..batch {
            let scale = [1e-30f32, 1e-3, 1.0, 10.0, 60.0, 1e4][row % 6];
            let mut scores: Vec<f32> = (0..CLASSES)
                .map(|_| ((rng.next() >> 40) as f32 / 8_388_608.0 - 1.0) * scale)
                .collect();
            let target = (rng.next() % CLASSES as u64) as usize;
            match row % 5 {
                0 | 1 => {
                    let gap = 5.0 + (rng.next() % 85) as f32;
                    scores.iter_mut().for_each(|v| *v = v.rem_euclid(1.0));
                    scores[target] = 1.0 + gap;
                }
                2 => scores.fill(2.5),
                3 => scores[target] = -1e5,
                _ => {}
            }
            targets.push(target as u32);
            logits.extend(scores);
        }
        let source = Guarded::of(cuda, &logits)?;
        let list = cuda.upload(&targets)?;
        let (gradients, losses, hits) = (
            Guarded::new(cuda, batch * CLASSES)?,
            Guarded::new(cuda, batch)?,
            Guarded::new(cuda, batch)?,
        );
        unsafe {
            kernels.loss::<CLASSES>(
                warps(batch),
                gradients.ptr(),
                losses.ptr(),
                hits.ptr(),
                source.ptr(),
                list.ptr(),
                batch as u32,
            )?;
        }
        let (gradients, losses) = (gradients.floats("dlogits")?, losses.floats("losses")?);
        let hits = hits.bits("hits")?;
        for row in 0..batch {
            let at = row * CLASSES..(row + 1) * CLASSES;
            let (loss, hit, gradient) =
                plain_loss(&logits[at.clone()], targets[row] as usize, batch);
            assert_eq!(
                hits[row], hit,
                "{CLASSES} classes, row {row} of {batch}: hit"
            );
            let error = (f64::from(losses[row]) - loss).abs();
            assert!(
                error <= 1e-5 + 1e-6 * loss.abs(),
                "{CLASSES} classes, row {row} of {batch}: loss {}, want {loss:e}",
                losses[row]
            );
            worst_loss = worst_loss.max(error / (1.0 + loss.abs()));
            for (class, (&got, want)) in gradients[at].iter().zip(gradient).enumerate() {
                let error = (f64::from(got) - want).abs();
                assert!(
                    error <= 4e-5 * want.abs() + 1e-37,
                    "{CLASSES} classes, row {row} of {batch}, class {class}: {got:e}, want {want:e}"
                );
                worst_gradient = worst_gradient.max(error / (want.abs() + 1e-37));
            }
        }
    }
    Ok((worst_loss, worst_gradient))
}

/// Every vocabulary of the loss, 97 included, against FP64 on the rows of `gpu_stress_loss`.
#[test]
#[ignore = "stress; requires NVIDIA CUDA"]
fn gpu_stress_loss_of_every_vocabulary() -> Result<()> {
    let cuda = Cuda::new()?;
    let kernels = Kernels::load(&cuda)?;
    macro_rules! vocabularies {
        ($($classes:literal),*) => {
            $(
                let (loss, gradient) = stress_loss::<$classes>(&cuda, &kernels)?;
                println!("loss of {} classes: worst error {loss:.1e}, derivatives {gradient:.1e}", $classes);
            )*
        };
    }
    vocabularies!(2, 4, 17, 97, 193);
    Ok(())
}
