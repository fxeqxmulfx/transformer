use super::device::{Kernels, THREADS, TILE};
use crate::{Result, gemm};
use kernite_cuda::{Cuda, Grid};

/// The contract of `sgemm_tn` and of the pinned `sgemm`: each element of `xᵀ b` a chain of
/// fused multiply-adds over `k` in order, from +0.
fn product(x: &[f32], b: &[f32], (m, k, n): (usize, usize, usize)) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            c[i * n + j] = (0..k).fold(0.0, |sum, step| {
                x[step * m + i].mul_add(b[step * n + j], sum)
            });
        }
    }
    c
}

fn values(count: usize, seed: u32) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 8) as f32 / (1 << 23) as f32 - 1.0
        })
        .collect()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn sgemm_tn_matches_the_ordered_chain_and_the_pinned_sgemm() -> Result<()> {
    let cuda = Cuda::new()?;
    let kernels = Kernels::load(&cuda)?;
    let pinned = gemm::kernels::Kernels::load(&cuda)?;
    // Short chunks alone, whole chunks alone, both, partial tiles and the engine's shapes.
    let shapes = [
        (1, 1, 1),
        (5, 64, 3),
        (32, 31, 32),
        (33, 37, 65),
        (40, 100, 40),
        (128, 96, 128),
        (32, 1024, 32),
        (32, 1024, 96),
        (97, 1024, 32),
    ];
    for (seed, &(m, k, n)) in (1..).zip(&shapes) {
        let x = values(k * m, seed);
        let b = values(k * n, seed + 100);
        let expected = product(&x, &b, (m, k, n));
        let mut x_buffer = cuda.alloc(x.len())?;
        x_buffer.write(&x)?;
        let mut b_buffer = cuda.alloc(b.len())?;
        b_buffer.write(&b)?;
        let c = cuda.alloc::<f32>(m * n)?;
        let launch = Grid::new((m.div_ceil(TILE) * n.div_ceil(TILE)) as u32, THREADS as u32);
        // SAFETY: x holds k rows of m, b k rows of n, and c m rows of n.
        unsafe {
            kernels.sgemm_tn(
                launch,
                c.ptr(),
                x_buffer.ptr(),
                b_buffer.ptr(),
                m as u32,
                n as u32,
                k as u32,
            )?;
        }
        assert_eq!(bits(&c.read()?), bits(&expected), "shape {m}x{k}x{n}");

        let transposed: Vec<f32> = (0..m * k).map(|at| x[at % k * m + at / k]).collect();
        let mut a_buffer = cuda.alloc(transposed.len())?;
        a_buffer.write(&transposed)?;
        let old = cuda.alloc::<f32>(m * n)?;
        use gemm::kernels::{BM, BN, THREADS as PINNED};
        let launch = Grid::new((m.div_ceil(BM) * n.div_ceil(BN)) as u32, PINNED as u32);
        let (rows, columns, inner) = (m as u32, n as u32, k as u32);
        // SAFETY: the transpose holds m rows of k, b k rows of n, and old m rows of n.
        unsafe {
            pinned.sgemm::<false>(
                launch,
                old.ptr(),
                a_buffer.ptr(),
                b_buffer.ptr(),
                rows,
                columns,
                inner,
            )?;
        }
        assert_eq!(bits(&old.read()?), bits(&expected), "pinned {m}x{k}x{n}");
    }
    Ok(())
}
