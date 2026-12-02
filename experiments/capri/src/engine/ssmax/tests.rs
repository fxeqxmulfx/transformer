use super::device::{Kernels, THREADS};
use crate::Result;
use kernite_cuda::{Cuda, Grid};

/// The order `backward` promises: lane `e % 32` chains the products of its
/// elements by fused multiply-adds, then the lanes add by a butterfly.
fn backward(
    gradient: &mut [f32],
    rotated: &[f32],
    scales: &[f32],
    head_width: usize,
    rows: usize,
) -> Vec<f32> {
    let root_d = (head_width as f32).sqrt();
    let stride = 3 * scales.len() * head_width;
    let mut ds = Vec::new();
    for (head, &scale) in scales.iter().enumerate() {
        let s = scale * root_d;
        let mut lanes = [0.0f32; 32];
        for e in 0..rows * head_width {
            let at = e / head_width * stride + head * head_width + e % head_width;
            let g = gradient[at];
            lanes[e % 32] = g.mul_add(rotated[at], lanes[e % 32]);
            gradient[at] = g * s;
        }
        for bit in 0..5 {
            let before = lanes;
            for (lane, sum) in lanes.iter_mut().enumerate() {
                *sum = before[lane] + before[lane ^ (1 << bit)];
            }
        }
        ds.push(lanes[0] * root_d);
    }
    ds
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

fn bits(values: Vec<f32>) -> Vec<u32> {
    values.into_iter().map(f32::to_bits).collect()
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn backward_matches_the_lane_chain_order_bit_for_bit() -> Result<()> {
    let cuda = Cuda::new()?;
    let kernels = Kernels::load(&cuda)?;
    let heads = 2;
    // 157 rows give partial chunks, partial blocks and partial lanes at every width.
    let rows = 157;
    let scales = [0.75, -1.25];
    for head_width in [16, 32, 128] {
        let count = rows * 3 * heads * head_width;
        let initial = values(count, 7 + head_width as u32);
        let rotated = values(count, 11 + head_width as u32);
        let mut expected = initial.clone();
        let expected_ds = backward(&mut expected, &rotated, &scales, head_width, rows);

        let mut gradient = cuda.alloc(count)?;
        gradient.write(&initial)?;
        let mut rotated_buffer = cuda.alloc(count)?;
        rotated_buffer.write(&rotated)?;
        let mut scale_buffer = cuda.alloc(heads)?;
        scale_buffer.write(&scales)?;
        let ds = cuda.alloc::<f32>(heads)?;
        let grid = Grid::new(heads as u32, THREADS as u32);
        let (d, g, r, s) = (
            ds.ptr(),
            gradient.ptr(),
            rotated_buffer.ptr(),
            scale_buffer.ptr(),
        );
        let width = (heads * head_width) as u32;
        let root_d = (head_width as f32).sqrt();
        let queries = (rows * head_width) as u32;
        // SAFETY: every buffer covers the rows, heads and widths given here.
        unsafe {
            match head_width {
                16 => kernels.backward::<16>(grid, d, g, r, s, width, root_d, queries)?,
                32 => kernels.backward::<32>(grid, d, g, r, s, width, root_d, queries)?,
                _ => kernels.backward::<128>(grid, d, g, r, s, width, root_d, queries)?,
            }
        }
        assert_eq!(
            bits(ds.read()?),
            bits(expected_ds),
            "ds at width {head_width}"
        );
        assert_eq!(
            bits(gradient.read()?),
            bits(expected),
            "dQ at width {head_width}"
        );
    }
    Ok(())
}
