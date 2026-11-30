//! Stress tests of the kernels that come from the pinned upstream commit: `ops` and `gemm`. They are
//! not changed here. What this program does not call is tested too, as it is in its binary.
use crate::Result;
use crate::stress::{Guarded, Rng, finite, hostile, same};
use crate::{gemm, ops};
use kernite_cuda::{Cuda, Grid};

fn grid(count: usize) -> Grid {
    Grid::new(count.div_ceil(128) as u32, 128)
}

fn warps(rows: usize) -> Grid {
    Grid::new(rows as u32, 32)
}

fn floats(rng: &mut Rng, count: usize, scale: f32) -> Vec<f32> {
    (0..count)
        .map(|_| ((rng.next() >> 40) as f32 / 8_388_608.0 - 1.0) * scale)
        .collect()
}

#[test]
#[ignore = "stress; requires NVIDIA CUDA"]
fn gpu_stress_transpose_and_add() -> Result<()> {
    let cuda = Cuda::new()?;
    let kernels = ops::kernels::Kernels::load(&cuda)?;
    for (rows, cols) in [
        (1usize, 1usize),
        (1, 97),
        (97, 1),
        (31, 33),
        (128, 32),
        (97, 32),
        (300, 7),
    ] {
        let n = rows * cols;
        let x = hostile(n as u64, n);
        let source = Guarded::of(&cuda, &x)?;
        let out = Guarded::new(&cuda, n)?;
        unsafe { kernels.transpose(grid(n), out.ptr(), source.ptr(), rows as u32, cols as u32)? };
        for (i, &got) in out.floats("transpose")?.iter().enumerate() {
            let (c, r) = (i / rows, i % rows);
            assert!(same(got, x[r * cols + c]), "transpose {rows}x{cols} at {i}");
        }
        let y = hostile(n as u64 + 1, n);
        let other = Guarded::of(&cuda, &y)?;
        let out = Guarded::new(&cuda, n)?;
        unsafe { kernels.add(grid(n), out.ptr(), source.ptr(), other.ptr(), n as u32)? };
        for (i, &got) in out.floats("add")?.iter().enumerate() {
            assert!(same(got, x[i] + y[i]), "add at {i}: {got}");
        }
    }
    println!("transpose, add: the same bits");
    Ok(())
}

/// Update one weight as the kernel does it, operation by operation.
pub(crate) fn plain_adamw(
    p: f32,
    m: f32,
    v: f32,
    g: f32,
    lr: f32,
    decay: f32,
    bc1: f32,
    root: f32,
) -> [f32; 3] {
    let m = 0.1f32.mul_add(g - m, m);
    let v = 0.02f32.mul_add(g * g, v * 0.98);
    let z = v.sqrt() / root + 1e-8;
    let update = m * (lr / bc1) / z;
    let p = p * (1.0 - lr * decay) - update;
    [p, m, v]
}

#[test]
#[ignore = "stress; requires NVIDIA CUDA"]
fn gpu_stress_adamw() -> Result<()> {
    let cuda = Cuda::new()?;
    let kernels = ops::kernels::Kernels::load(&cuda)?;
    for n in [1usize, 127, 128, 129, 1000, 100_000] {
        for (seed, (lr, decay)) in [(0.1f32, 1e-4f32), (1.0, 0.0), (1e-3, 0.1), (1e30, 1.0)]
            .into_iter()
            .enumerate()
        {
            let seed = seed as u64;
            let state = [
                hostile(seed, n),
                hostile(seed + 1, n),
                hostile(seed + 2, n),
                hostile(seed + 3, n),
            ];
            // Second moments are never negative, and a root of a negative number is not a number.
            let v: Vec<f32> = state[2].iter().map(|v| v.abs()).collect();
            let (p, m, g) = (&state[0], &state[1], &state[3]);
            let buffers = [p, m, &v].map(|x| Guarded::of(&cuda, x).unwrap());
            let gradient = Guarded::of(&cuda, g)?;
            let (bc1, root) = (0.1f32, 0.02f32.sqrt());
            unsafe {
                kernels.adamw(
                    grid(n),
                    buffers[0].ptr(),
                    buffers[1].ptr(),
                    buffers[2].ptr(),
                    gradient.ptr(),
                    n as u32,
                    lr,
                    decay,
                    bc1,
                    root,
                )?;
            }
            let got = buffers.each_ref().map(|b| b.floats("adamw").unwrap());
            for i in 0..n {
                let want = plain_adamw(p[i], m[i], v[i], g[i], lr, decay, bc1, root);
                for (which, name) in ["p", "m", "v"].into_iter().enumerate() {
                    assert!(
                        same(got[which][i], want[which]),
                        "adamw {name} at {i}, lr {lr}: got {:e} want {:e}",
                        got[which][i],
                        want[which]
                    );
                }
            }
        }
    }
    println!("adamw: the same bits on hostile states");
    Ok(())
}

/// The loss and its gradient in FP64, from scores that are finite.
#[test]
#[ignore = "stress; requires NVIDIA CUDA"]
fn gpu_stress_loss() -> Result<()> {
    const P: usize = 97;
    let cuda = Cuda::new()?;
    let kernels = ops::kernels::Kernels::load(&cuda)?;
    let mut worst = 0.0f64;
    for batch in [1usize, 3, 31, 32, 33, 512] {
        let mut rng = Rng(batch as u64);
        // Each row has scores of its own size, and the target is the last class, the first, the best
        // and the worst, in turn.
        let mut logits = Vec::with_capacity(batch * P);
        let mut targets = Vec::with_capacity(batch);
        for row in 0..batch {
            let scale = [1e-30f32, 1e-3, 1.0, 10.0, 100.0, 1e4, 1e10, 1e30][row % 8];
            let mut scores = floats(&mut rng, P, scale);
            match row % 5 {
                0 => scores.fill(2.5),
                1 => scores[row % P] = scores[0],
                _ => {}
            }
            targets.push(match row % 4 {
                0 => 0,
                1 => P as u32 - 1,
                2 => (rng.next() % P as u64) as u32,
                _ => 50,
            });
            logits.extend(scores);
        }
        let source = Guarded::of(&cuda, &logits)?;
        let list = cuda.upload(&targets)?;
        let (gradient, losses, hits) = (
            Guarded::new(&cuda, batch * P)?,
            Guarded::new(&cuda, batch)?,
            Guarded::new(&cuda, batch)?,
        );
        unsafe {
            kernels.loss(
                warps(batch),
                gradient.ptr(),
                losses.ptr(),
                hits.ptr(),
                source.ptr(),
                list.ptr(),
                batch as u32,
            )?;
        }
        let (gradient, losses) = (gradient.floats("dlogits")?, losses.floats("losses")?);
        let hits = hits.bits("hits")?;
        for row in 0..batch {
            let scores: Vec<f64> = logits[row * P..][..P]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let target = targets[row] as usize;
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let terms: Vec<f64> = scores.iter().map(|v| (v - max).exp()).collect();
            let total: f64 = terms.iter().sum();
            let want = max - scores[target] + total.ln();
            let first = scores.iter().position(|&v| v == max).unwrap();
            assert_eq!(hits[row] != 0, first == target, "row {row} of {batch}");
            let error = (f64::from(losses[row]) - want).abs() / want.abs().max(1.0);
            assert!(
                error < 1e-4,
                "row {row} of {batch}: loss {} want {want}",
                losses[row]
            );
            worst = worst.max(error);
            for class in 0..P {
                let p = terms[class] / total - f64::from(u8::from(class == target));
                let want = p / batch as f64;
                let got = f64::from(gradient[row * P + class]);
                assert!(
                    (got - want).abs() < 1e-5 / batch as f64 + 1e-30,
                    "row {row} class {class} of {batch}: gradient {got} want {want}"
                );
            }
        }
    }
    println!("loss: worst error {worst:.1e}, the hits exact");
    Ok(())
}

/// The gate and value of SwiGLU in FP64.
#[test]
#[ignore = "stress; requires NVIDIA CUDA"]
fn gpu_stress_swiglu() -> Result<()> {
    let cuda = Cuda::new()?;
    let kernels = ops::kernels::Kernels::load(&cuda)?;
    let mut rng = Rng(3);
    for (hidden, rows) in [(1usize, 1usize), (3, 5), (32, 33), (43, 128), (256, 10)] {
        let count = hidden * rows;
        let x: Vec<f32> = (0..2 * count)
            .map(|i| {
                let scale = [1e-30f32, 1e-3, 1.0, 10.0, 80.0, 1e3, 1e10][i % 7];
                ((rng.next() >> 40) as f32 / 8_388_608.0 - 1.0) * scale
            })
            .collect();
        let dy = floats(&mut rng, count, 1.0);
        let (source, upstream) = (Guarded::of(&cuda, &x)?, Guarded::of(&cuda, &dy)?);
        let (out, dx) = (Guarded::new(&cuda, count)?, Guarded::new(&cuda, 2 * count)?);
        unsafe {
            kernels.swiglu(
                grid(count),
                out.ptr(),
                source.ptr(),
                hidden as u32,
                count as u32,
            )?;
            kernels.swiglu_bwd(
                grid(count),
                dx.ptr(),
                source.ptr(),
                upstream.ptr(),
                hidden as u32,
                count as u32,
            )?;
        }
        let (out, dx) = (out.floats("swiglu")?, dx.floats("swiglu_bwd")?);
        for i in 0..count {
            let (row, col) = (i / hidden, i % hidden);
            let at = 2 * row * hidden + col;
            let (g, u) = (f64::from(x[at]), f64::from(x[at + hidden]));
            let s = 1.0 / (1.0 + (-g).exp());
            let want = g * s * u;
            let close = |got: f32, want: f64, tail: f64, name: &str| {
                // Where exp(-g) is past FP32, the sigmoid is zero and not below 1e-38.
                let allowed = 1e-5 * want.abs() + tail * 1.2e-38 + f64::from(f32::MIN_POSITIVE);
                assert!(
                    (f64::from(got) - want).abs() <= allowed,
                    "{name} at {i}: {got:e} {want:e}"
                );
            };
            close(out[i], want, (g * u).abs(), "swiglu");
            let d = f64::from(dy[i]);
            let dsilu = s + g * s * (1.0 - s);
            close(
                dx[at],
                d * u * dsilu,
                (d * u * (1.0 + g)).abs(),
                "swiglu gate",
            );
            close(dx[at + hidden], d * g * s, (d * g).abs(), "swiglu value");
        }
    }
    println!("swiglu, swiglu_bwd: FP64");
    Ok(())
}

/// Norms of the rows in FP64. `rms` sums its squares in FP32 and takes rows up to 1e18 of it, while
/// `rms_bwd` is in FP64 and takes all of them.
#[test]
#[ignore = "stress; requires NVIDIA CUDA"]
fn gpu_stress_rms() -> Result<()> {
    const EPS: f64 = 1.1920928955078125e-7;
    let cuda = Cuda::new()?;
    let kernels = ops::kernels::Kernels::load(&cuda)?;
    let mut rng = Rng(5);
    for width in [128usize, 256] {
        for rows in [1usize, 2, 33, 500] {
            let sizes = [1e-30f32, 1e-12, 1e-3, 1.0, 1e3, 1e10, 1e18];
            let x: Vec<f32> = (0..rows)
                .flat_map(|row| floats(&mut rng, width, sizes[row % sizes.len()]))
                .collect();
            let dy = floats(&mut rng, width * rows, 1.0);
            let (source, upstream) = (Guarded::of(&cuda, &x)?, Guarded::of(&cuda, &dy)?);
            let (out, dx) = (
                Guarded::new(&cuda, width * rows)?,
                Guarded::new(&cuda, width * rows)?,
            );
            unsafe {
                if width == 128 {
                    kernels.rms::<128>(warps(rows), out.ptr(), source.ptr(), rows as u32)?;
                    kernels.rms_bwd::<128>(
                        warps(rows),
                        dx.ptr(),
                        source.ptr(),
                        upstream.ptr(),
                        rows as u32,
                    )?;
                } else {
                    kernels.rms::<256>(warps(rows), out.ptr(), source.ptr(), rows as u32)?;
                    kernels.rms_bwd::<256>(
                        warps(rows),
                        dx.ptr(),
                        source.ptr(),
                        upstream.ptr(),
                        rows as u32,
                    )?;
                }
            }
            let (out, dx) = (out.floats("rms")?, dx.floats("rms_bwd")?);
            for row in 0..rows {
                let at = row * width..(row + 1) * width;
                let values: Vec<f64> = x[at.clone()].iter().map(|&v| f64::from(v)).collect();
                let g: Vec<f64> = dy[at.clone()].iter().map(|&v| f64::from(v)).collect();
                let energy = values.iter().map(|v| v * v).sum::<f64>() / width as f64;
                let inv = (energy + EPS).sqrt().recip();
                let dot = values.iter().zip(&g).map(|(v, g)| v * g).sum::<f64>() / width as f64;
                let size = 1.0 + inv * values.iter().map(|v| v.abs()).fold(0.0, f64::max);
                for i in 0..width {
                    let want = values[i] * inv;
                    let got = f64::from(out[row * width + i]);
                    assert!(
                        (got - want).abs() <= 1e-5 * size,
                        "rms row {row} place {i}: {got} {want}"
                    );
                    let den = if energy > 0.0 { energy } else { 1.0 };
                    let parallel = values[i] * dot / den;
                    let want = (g[i] - parallel) * inv + parallel * inv * inv * inv * EPS;
                    let got = f64::from(dx[row * width + i]);
                    let allowed = 1e-5 * inv.max(1.0) * 2.0 + 1e-30;
                    assert!(
                        (got - want).abs() <= allowed.max(1e-4 * want.abs()),
                        "rms_bwd row {row} place {i}: {got} {want}"
                    );
                }
            }
        }
    }
    println!("rms: FP64 for rows of up to 1e18; rms_bwd: FP64");
    Ok(())
}

/// Products of any shape, each element a chain of fused multiply-adds in the order of `k`, from +0.
#[test]
#[ignore = "stress; requires NVIDIA CUDA"]
fn gpu_stress_sgemm() -> Result<()> {
    let cuda = Cuda::new()?;
    let kernels = gemm::kernels::Kernels::load(&cuda)?;
    let threads = gemm::kernels::THREADS as u32;
    let (bm, bn) = (gemm::kernels::BM, gemm::kernels::BN);
    for (index, (m, n, k)) in [
        (1usize, 1usize, 1usize),
        (1, 4, 4),
        (4, 4, 8),
        (7, 9, 5),
        (97, 33, 64),
        (128, 128, 32),
        (129, 127, 63),
        (300, 97, 33),
    ]
    .into_iter()
    .enumerate()
    {
        for hostility in [false, true] {
            let seed = index as u64 * 2 + u64::from(hostility);
            let (a, b) = if hostility {
                (hostile(seed, m * k), hostile(seed + 1, k * n))
            } else {
                (finite(seed, m * k), finite(seed + 1, k * n))
            };
            let (left, right) = (Guarded::of(&cuda, &a)?, Guarded::of(&cuda, &b)?);
            let out = Guarded::new(&cuda, m * n)?;
            let blocks = (m.div_ceil(bm) * n.div_ceil(bn)) as u32;
            for wide in [false, true] {
                // `WIDE` wants multiples of four.
                if wide && (n % 4 != 0 || k % 4 != 0) {
                    continue;
                }
                let shape = (m as u32, n as u32, k as u32);
                unsafe {
                    if wide {
                        kernels.sgemm::<true>(
                            Grid::new(blocks, threads),
                            out.ptr(),
                            left.ptr(),
                            right.ptr(),
                            shape.0,
                            shape.1,
                            shape.2,
                        )?;
                    } else {
                        kernels.sgemm::<false>(
                            Grid::new(blocks, threads),
                            out.ptr(),
                            left.ptr(),
                            right.ptr(),
                            shape.0,
                            shape.1,
                            shape.2,
                        )?;
                    }
                }
                let got = out.floats("sgemm")?;
                for row in 0..m {
                    for column in 0..n {
                        let mut want = 0.0f32;
                        for step in 0..k {
                            want = a[row * k + step].mul_add(b[step * n + column], want);
                        }
                        assert!(
                            same(got[row * n + column], want),
                            "sgemm {m}x{n}x{k} wide {wide} at {row},{column}: {:e} {want:e}",
                            got[row * n + column]
                        );
                    }
                }
            }
        }
    }
    println!("sgemm: the same bits at every shape");
    Ok(())
}
