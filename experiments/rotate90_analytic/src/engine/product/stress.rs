//! Stress tests of the complex products: hostile numbers at sizes around the warp and the block, and
//! guards around all memory.
use super::kernels::kernels::Kernels;
use crate::Result;
use crate::stress::{Guarded, hostile, same};
use kernite_cuda::{Cuda, Grid};

const PAIRS: [usize; 10] = [1, 2, 31, 32, 33, 127, 128, 129, 1000, 4096];

fn blocks(count: usize) -> Grid {
    Grid::new(count.div_ceil(128) as u32, 128)
}

fn check(name: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{name}");
    for (i, (&got, &want)) in got.iter().zip(want).enumerate() {
        assert!(same(got, want), "{name} at {i}: {got:e} {want:e}");
    }
}

#[test]
#[ignore = "stress; requires NVIDIA CUDA"]
fn gpu_stress_products_and_their_adjoints() -> Result<()> {
    let cuda = Cuda::new()?;
    let kernels = Kernels::load(&cuda)?;
    for (seed, pairs) in PAIRS.into_iter().enumerate() {
        let seed = seed as u64 * 10;
        let values = [0, 1, 2].map(|i| hostile(seed + i, 2 * pairs));
        let [gate, up, gradient] = &values;
        let buffers = [gate, up, gradient].map(|v| Guarded::of(&cuda, v).unwrap());
        let out = Guarded::new(&cuda, 2 * pairs)?;
        unsafe {
            kernels.multiply(
                blocks(pairs),
                out.ptr(),
                buffers[0].ptr(),
                buffers[1].ptr(),
                pairs as u32,
            )?;
        }
        let want: Vec<f32> = (0..pairs)
            .flat_map(|i| {
                let (a, b, c, d) = (gate[2 * i], gate[2 * i + 1], up[2 * i], up[2 * i + 1]);
                [a.mul_add(c, -(b * d)), a.mul_add(d, b * c)]
            })
            .collect();
        check("multiply", &out.floats("multiply")?, &want);

        let (dgate, dup) = (
            Guarded::new(&cuda, 2 * pairs)?,
            Guarded::new(&cuda, 2 * pairs)?,
        );
        unsafe {
            kernels.multiply_backward(
                blocks(pairs),
                dgate.ptr(),
                dup.ptr(),
                buffers[0].ptr(),
                buffers[1].ptr(),
                buffers[2].ptr(),
                pairs as u32,
            )?;
        }
        let adjoint = |other: &[f32]| -> Vec<f32> {
            (0..pairs)
                .flat_map(|i| {
                    let (gr, gi) = (gradient[2 * i], gradient[2 * i + 1]);
                    let (a, b) = (other[2 * i], other[2 * i + 1]);
                    [gi.mul_add(b, gr * a), gr.mul_add(-b, gi * a)]
                })
                .collect()
        };
        check(
            "multiply_backward gate",
            &dgate.floats("dgate")?,
            &adjoint(up),
        );
        check("multiply_backward up", &dup.floats("dup")?, &adjoint(gate));
    }
    println!("multiply, multiply_backward: the same bits");
    Ok(())
}

#[test]
#[ignore = "stress; requires NVIDIA CUDA"]
fn gpu_stress_projections() -> Result<()> {
    let cuda = Cuda::new()?;
    let kernels = Kernels::load(&cuda)?;
    for (inputs, outputs) in [
        (1usize, 1usize),
        (1, 8),
        (8, 1),
        (3, 5),
        (16, 32),
        (32, 11),
        (33, 7),
    ] {
        let pairs = inputs * outputs;
        // The real matrix of a complex one has twice the rows and columns.
        let z = hostile(pairs as u64, 2 * pairs);
        let source = Guarded::of(&cuda, &z)?;
        let real = Guarded::new(&cuda, 4 * pairs)?;
        let grid = blocks(pairs);
        unsafe {
            kernels.projection::<false>(
                grid,
                real.ptr(),
                source.ptr(),
                inputs as u32,
                outputs as u32,
            )?;
        }
        let mut want = vec![0.0f32; 4 * pairs];
        for row in 0..inputs {
            for column in 0..outputs {
                let i = row * outputs + column;
                let (a, b) = (z[2 * i], z[2 * i + 1]);
                let at = |r: usize, c: usize| r * 2 * outputs + 2 * c;
                want[at(2 * row, column)] = a;
                want[at(2 * row, column) + 1] = b;
                want[at(2 * row + 1, column)] = -b;
                want[at(2 * row + 1, column) + 1] = a;
            }
        }
        check("projection", &real.floats("projection")?, &want);

        let g = hostile(pairs as u64 + 9, 4 * pairs);
        let input = Guarded::of(&cuda, &g)?;
        let back = Guarded::new(&cuda, 2 * pairs)?;
        unsafe {
            kernels.projection::<true>(
                grid,
                back.ptr(),
                input.ptr(),
                inputs as u32,
                outputs as u32,
            )?;
        }
        let mut want = vec![0.0f32; 2 * pairs];
        for row in 0..inputs {
            for column in 0..outputs {
                let i = row * outputs + column;
                let at = |r: usize, c: usize| r * 2 * outputs + 2 * c;
                let (first, second) = (at(2 * row, column), at(2 * row + 1, column));
                want[2 * i] = g[first] + g[second + 1];
                want[2 * i + 1] = g[first + 1] - g[second];
            }
        }
        check("projection back", &back.floats("projection back")?, &want);
    }
    println!("projection, projection back: the same bits");
    Ok(())
}
