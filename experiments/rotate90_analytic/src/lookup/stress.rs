//! Stress tests of the lookups: every width, batch sizes around the warp and the block, hostile
//! values, operands that are the same word and the first and last words, ties and infinities in the
//! scores. Guards around all memory.
use super::kernels::Kernels;
use super::tests::{embed, embed_bwd};
use crate::Result;
use crate::data::P;
use crate::stress::{Guarded, Rng, finite, hostile, same};
use kernite_cuda::{Cuda, Grid};

/// Pairs of words: the first and last word, the same word twice, and random ones.
fn tokens(count: usize) -> Vec<[u32; 2]> {
    let mut rng = Rng(count as u64);
    let last = P as u32 - 1;
    (0..count)
        .map(|row| match row % 5 {
            0 => [0, last],
            1 => [last, 0],
            2 => [7, 7],
            _ => [0, 1].map(|_| (rng.next() % P as u64) as u32),
        })
        .collect()
}

fn blocks(count: usize) -> Grid {
    Grid::new(count.div_ceil(128) as u32, 128)
}

#[test]
#[ignore = "stress; requires NVIDIA CUDA"]
fn gpu_stress_embed_and_its_adjoint() -> Result<()> {
    let cuda = Cuda::new()?;
    let kernels = Kernels::load(&cuda)?;
    for width in (2..=256usize)
        .step_by(2)
        .filter(|w| w.is_power_of_two() || [6, 22, 24, 48, 96].contains(w))
    {
        for batch in [1usize, 3, 4, 31, 32, 33, 200, 512] {
            let words = tokens(batch);
            let flat: Vec<u32> = words.as_flattened().to_vec();
            let seed = width as u64 * 1000 + batch as u64;
            let (numerator, denominator) = (hostile(seed, P * width), hostile(seed + 1, P * width));
            let count = batch * width;
            let (n, d) = (
                Guarded::of(&cuda, &numerator)?,
                Guarded::of(&cuda, &denominator)?,
            );
            let list = cuda.upload(&flat)?;
            let out = Guarded::new(&cuda, count)?;
            unsafe {
                kernels.embed(
                    blocks(count),
                    out.ptr(),
                    n.ptr(),
                    d.ptr(),
                    list.ptr(),
                    count as u32,
                    width as u32,
                )?;
            }
            let want = embed(&numerator, &denominator, &words, width);
            for (i, (&got, &want)) in out.floats("embed")?.iter().zip(&want).enumerate() {
                assert!(
                    same(got, want),
                    "embed width {width}, batch {batch}, {i}: {got} {want}"
                );
            }

            // Numbers of one size, so that the order of the sum does not hide errors, and the batch
            // of the adjoint is all of them.
            let dx: Vec<f32> = finite(seed + 2, count)
                .into_iter()
                .map(|v| (v.abs() % 8.0).copysign(v))
                .collect();
            let base: Vec<f32> = finite(seed + 3, P * width)
                .into_iter()
                .map(|v| (v.abs() % 8.0).copysign(v))
                .collect();
            let input = Guarded::of(&cuda, &dx)?;
            let entries = P * width;
            for paths in [[true, true], [true, false], [false, true], [false, false]] {
                let table = Guarded::of(&cuda, &base)?;
                unsafe {
                    kernels.embed_bwd(
                        blocks(entries),
                        table.ptr(),
                        input.ptr(),
                        list.ptr(),
                        batch as u32,
                        width as u32,
                        entries as u32,
                        u32::from(paths[0]),
                        u32::from(paths[1]),
                    )?;
                }
                let want = embed_bwd(&base, &dx, &words, width, paths);
                for (i, (&got, &want)) in table.floats("embed_bwd")?.iter().zip(&want).enumerate() {
                    assert!(
                        same(got, want),
                        "embed_bwd width {width}, batch {batch}, {paths:?}, {i}: {got} {want}"
                    );
                }
            }
        }
    }
    println!("embed, embed_bwd: the same bits at every width and batch size");
    Ok(())
}

#[test]
#[ignore = "stress; requires NVIDIA CUDA"]
fn gpu_stress_predict() -> Result<()> {
    let cuda = Cuda::new()?;
    let kernels = Kernels::load(&cuda)?;
    for rows in [1usize, 2, 31, 32, 33, 1000, 4656] {
        let mut rng = Rng(rows as u64);
        let mut logits = finite(rows as u64, rows * P);
        for (row, chunk) in logits.chunks_exact_mut(P).enumerate() {
            match row % 8 {
                // All the same; one of few values; only infinities; one finite; denormals; zeros of
                // both signs; the largest; numbers of random bits.
                0 => chunk.fill(-3.5),
                1 => chunk.iter_mut().for_each(|v| *v = (rng.next() % 3) as f32),
                2 => chunk.fill(f32::NEG_INFINITY),
                3 => {
                    chunk.fill(f32::NEG_INFINITY);
                    chunk[row % P] = -1e38;
                }
                4 => chunk
                    .iter_mut()
                    .for_each(|v| *v = f32::from_bits((rng.next() % 5) as u32)),
                5 => chunk
                    .iter_mut()
                    .for_each(|v| *v = if rng.next() % 2 == 0 { 0.0 } else { -0.0 }),
                6 => chunk.iter_mut().for_each(|v| *v = f32::MAX),
                _ => {}
            }
            // The winner is also placed in the first and the last class and across warp lanes.
            if row % 3 == 0 {
                chunk[row % P] = f32::INFINITY;
            }
        }
        let source = Guarded::of(&cuda, &logits)?;
        let out = Guarded::new(&cuda, rows)?;
        unsafe {
            kernels.predict(
                Grid::new(rows as u32, 32),
                out.ptr(),
                source.ptr(),
                rows as u32,
            )?;
        }
        for (row, &got) in out.bits("predict")?.iter().enumerate() {
            let chunk = &logits[row * P..][..P];
            let mut best = 0;
            for class in 1..P {
                if chunk[class] > chunk[best] {
                    best = class;
                }
            }
            assert_eq!(got as usize, best, "row {row} of {rows}");
        }
    }
    println!("predict: the first of the largest, at every row count");
    Ok(())
}
