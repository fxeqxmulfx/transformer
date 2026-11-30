//! Every kernel of `lookup` against its plain Rust function. All of them give the same bits.
use super::kernels::Kernels;
use crate::Result;
use crate::data::P;
use kernite_cuda::{Cuda, Grid};

fn random(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(0x5851f42d4c957f2d)
                .wrapping_add(0x14057b7ef767814f);
            (state >> 40) as f32 / 8_388_608.0 - 1.0
        })
        .collect()
}

fn equations(count: usize) -> Vec<[u32; 2]> {
    let mut state = 11u64;
    (0..count)
        .map(|_| {
            [0, 1].map(|_| {
                state = state
                    .wrapping_mul(0x5851f42d4c957f2d)
                    .wrapping_add(0x14057b7ef767814f);
                ((state >> 33) % P as u64) as u32
            })
        })
        .collect()
}

/// `E[a] + J E[b]`, where J maps the even channel to minus the next one and the odd to the one before.
pub(super) fn embed(
    numerator: &[f32],
    denominator: &[f32],
    tokens: &[[u32; 2]],
    width: usize,
) -> Vec<f32> {
    let mut out = Vec::new();
    for &[a, b] in tokens {
        for column in 0..width {
            let mate = denominator[b as usize * width + (column ^ 1)];
            let rotated = if column % 2 == 0 { -mate } else { mate };
            out.push(numerator[a as usize * width + column] + rotated);
        }
    }
    out
}

/// What `embed` sends back to the tables, in the order of the batch and on top of `g`.
pub(super) fn embed_bwd(
    g: &[f32],
    dx: &[f32],
    tokens: &[[u32; 2]],
    width: usize,
    paths: [bool; 2],
) -> Vec<f32> {
    let mut out = g.to_vec();
    for word in 0..P {
        for column in 0..width {
            let total = &mut out[word * width + column];
            for (row, &[a, b]) in tokens.iter().enumerate() {
                if paths[0] && a as usize == word {
                    *total += dx[row * width + column];
                }
                if paths[1] && b as usize == word {
                    let value = dx[row * width + (column ^ 1)];
                    *total += if column % 2 == 1 { -value } else { value };
                }
            }
        }
    }
    out
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_embed_and_its_adjoint_match_plain_rust() -> Result<()> {
    const BATCH: usize = 200;
    let cuda = Cuda::new()?;
    let kernels = Kernels::load(&cuda)?;
    let mut tokens = equations(BATCH);
    // Both operands of some rows are the same word.
    tokens[5] = [42, 42];
    tokens[6] = [42, 42];
    let tokens_gpu = cuda.upload(tokens.as_flattened())?;
    for log_width in [1u32, 5, 6] {
        let width = 1usize << log_width;
        let (numerator, denominator) = (random(P * width, 1), random(P * width, 2));
        let (n_gpu, d_gpu) = (cuda.upload(&numerator)?, cuda.upload(&denominator)?);
        let count = BATCH * width;
        let out = cuda.upload(&vec![3.0f32; count + 8])?;
        let grid = Grid::new(count.div_ceil(128) as u32, 128);
        unsafe {
            kernels.embed(
                grid,
                out.ptr(),
                n_gpu.ptr(),
                d_gpu.ptr(),
                tokens_gpu.ptr(),
                count as u32,
                log_width,
            )?;
        }
        let got = out.read()?;
        assert_eq!(
            got[..count],
            embed(&numerator, &denominator, &tokens, width),
            "width {width}"
        );
        assert!(
            got[count..].iter().all(|&v| v == 3.0),
            "embed wrote past its count"
        );

        let (dx, g) = (random(count, 3), random(P * width, 4));
        let dx_gpu = cuda.upload(&dx)?;
        let entries = P * width;
        let grid = Grid::new(entries.div_ceil(128) as u32, 128);
        for paths in [[true, true], [true, false], [false, true], [false, false]] {
            let table = cuda.upload(&g)?;
            unsafe {
                kernels.embed_bwd(
                    grid,
                    table.ptr(),
                    dx_gpu.ptr(),
                    tokens_gpu.ptr(),
                    BATCH as u32,
                    log_width,
                    entries as u32,
                    u32::from(paths[0]),
                    u32::from(paths[1]),
                )?;
            }
            assert_eq!(
                table.read()?,
                embed_bwd(&g, &dx, &tokens, width, paths),
                "width {width} {paths:?}"
            );
        }
    }
    println!("embed, embed_bwd: the same bits");
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_predict_matches_plain_rust() -> Result<()> {
    const ROWS: usize = 300;
    let cuda = Cuda::new()?;
    let kernels = Kernels::load(&cuda)?;
    let mut logits = random(ROWS * P, 5);
    for (row, chunk) in logits.chunks_exact_mut(P).enumerate() {
        match row % 4 {
            // Every class has one of a few values, so that classes tie all the time.
            0 => chunk.iter_mut().for_each(|v| *v = (*v * 3.0).round()),
            1 => chunk.iter_mut().for_each(|v| *v = 2.0),
            _ => {}
        }
    }
    let logits_gpu = cuda.upload(&logits)?;
    let out = cuda.upload(&[999u32; ROWS + 4])?;
    unsafe {
        kernels.predict(
            Grid::new(ROWS as u32, 32),
            out.ptr(),
            logits_gpu.ptr(),
            ROWS as u32,
        )?;
    }
    let got = out.read()?;
    for (row, chunk) in logits.chunks_exact(P).enumerate() {
        let mut best = 0;
        for class in 1..P {
            if chunk[class] > chunk[best] {
                best = class;
            }
        }
        assert_eq!(got[row] as usize, best, "row {row}");
    }
    assert!(
        got[ROWS..].iter().all(|&v| v == 999),
        "predict wrote past its rows"
    );
    println!("predict: the same classes");
    Ok(())
}
