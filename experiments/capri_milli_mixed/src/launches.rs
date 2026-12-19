//! `launches N ELEMENTS`: what a launch costs, of `N` launches of `add` over `ELEMENTS` floats
//! each, a chain where each reads what the one before wrote: launched one after another by the
//! host, and as the calls of one `kernite-graph` graph on the GPU's null stream, run three times.

use crate::Result;
use crate::engine::line;
use crate::gpu::kernels::Kernels;
use kernite_cuda::Cuda;
use kernite_graph::{Gpu, Graph};
use kernite_macros::calls;
use std::time::Instant;

pub fn launches(args: &[String]) -> Result<()> {
    let [n, elements] = args else {
        return Err("usage: launches N ELEMENTS".into());
    };
    let (n, len): (usize, usize) = (n.parse()?, elements.parse()?);
    let cuda = Cuda::new()?;
    let k = Kernels::load(&cuda)?;
    let ones = cuda.upload(&vec![1.0f32; len])?;
    let (mut a, mut b) = (cuda.alloc::<f32>(len)?, cuda.alloc::<f32>(len)?);
    for _ in 0..2 {
        let start = Instant::now();
        for i in 0..n {
            if i % 2 == 0 {
                k.add(line(len), &a, &ones, &mut b, len)?;
            } else {
                k.add(line(len), &b, &ones, &mut a, len)?;
            }
        }
        let queued = start.elapsed().as_secs_f64();
        cuda.sync()?;
        let done = start.elapsed().as_secs_f64();
        println!("direct: {:.2} us a launch queued, {:.2} us done", queued * 1e6 / n as f64, done * 1e6 / n as f64);
    }
    let mut g = Graph::new();
    let gpu0 = g.queue(Gpu::new(&cuda));
    let (ones, mut a, mut b) = (g.memory(ones)?, g.memory(a)?, g.memory(b)?);
    for i in 0..n {
        if i % 2 == 0 {
            calls! { &mut g => gpu0: k.add(line(len), &a, &ones, &mut b, len); }
        } else {
            calls! { &mut g => gpu0: k.add(line(len), &b, &ones, &mut a, len); }
        }
    }
    for _ in 0..3 {
        let start = Instant::now();
        g.run()?;
        println!("graph: {:.2} us a call, run included", start.elapsed().as_secs_f64() * 1e6 / n as f64);
    }
    Ok(())
}

/// `gemms N [SPLITS [WARPS]]`: the time of each `gemm` of a block of Capri-Milli v2 at width 128, FFN 128 and 512
/// windows of 3, each launched `N` times in a row, and of all twelve of a block, the weights' gradients on blocks of 4
/// warps or `WARPS`.
pub fn gemms(args: &[String]) -> Result<()> {
    use crate::tensor::kernels::Kernels as Tensor;
    use kernite_cuda::Grid;
    let (n, splits, warps): (usize, usize, usize) = match args {
        [n] => (n.parse()?, 4, 4),
        [n, s] => (n.parse()?, s.parse()?, 4),
        [n, s, w] => (n.parse()?, s.parse()?, w.parse()?),
        _ => return Err("usage: gemms N [SPLITS [WARPS]]".into()),
    };
    let cuda = Cuda::new()?;
    let k = Tensor::load(&cuda)?;
    let big = 1536 * 384;
    let x = cuda.upload(&vec![0x3f80_3f80u32; big])?;
    let (mut y, mut z, mut f) = (cuda.alloc::<u32>(big)?, cuda.alloc::<u32>(big)?, cuda.alloc::<f32>(big)?);
    // (what, instance, rows, inner, cols, splits)
    let all: [(&str, usize, usize, usize, usize, usize); 12] = [
        ("qkv", 0, 1536, 128, 384, 1),
        ("out", 0, 1536, 128, 128, 1),
        ("up silu", 3, 1536, 128, 128, 1),
        ("down", 0, 1536, 128, 128, 1),
        ("down dx silu'", 4, 1536, 128, 128, 1),
        ("down dW", 5, 128, 1536, 128, splits),
        ("up dW", 5, 128, 1536, 128, splits),
        ("up dx +=", 1, 1536, 128, 128, 1),
        ("out dx", 6, 1536, 128, 128, 1),
        ("out dW", 5, 128, 1536, 128, splits),
        ("qkv dW", 5, 384, 1536, 128, splits),
        ("qkv dx +=", 1, 1536, 384, 128, 1),
    ];
    let mut launch = |&(_, which, rows, inner, cols, splits): &(&str, usize, usize, usize, usize, usize)| {
        // The weights' gradients on blocks of `WARPS`, the others of 4, as the recipe has them.
        let warp_count = if which == 5 { warps } else { 4 };
        let grid = Grid::of([cols.div_ceil(64), rows.div_ceil(16 * warp_count), splits], [4, 8, warp_count]);
        let (r, c, i) = (rows as u32, cols as u32, inner as u32);
        let s8 = (inner / 8).div_ceil(splits).next_multiple_of(4) as u32;
        let args = (r, c, i, r / 8, c / 8, i / 8, s8);
        macro_rules! go {
            ($ta:literal, $tb:literal, $out:literal, $warps:literal, $cb:expr, $cs:expr) => {
                k.gemm::<$ta, $tb, $out, $warps>(
                    grid,
                    &x,
                    &x,
                    &x,
                    $cb,
                    $cs,
                    &mut f,
                    args.0,
                    args.1,
                    args.2,
                    args.3,
                    args.4,
                    args.5,
                    args.6,
                    splits as u32,
                    1,
                    0,
                    0,
                    0,
                )
            };
        }
        match (which, warp_count) {
            (0, _) => go!(0, 1, 0, 4, &mut y, &mut z),
            (3, _) => go!(0, 1, 3, 4, &mut y, &mut z),
            (4, _) => go!(0, 0, 4, 4, &mut y, &mut z),
            (1, _) => go!(0, 0, 1, 4, &mut y, &mut z),
            (6, _) => go!(0, 0, 0, 4, &mut y, &mut z),
            (_, 8) => go!(1, 0, 5, 8, &mut y, &mut z),
            _ => go!(1, 0, 5, 4, &mut y, &mut z),
        }
    };
    let mut block = 0.0;
    for shape in &all {
        launch(shape)?;
        cuda.sync()?;
        let start = Instant::now();
        for _ in 0..n {
            launch(shape)?;
        }
        cuda.sync()?;
        let us = start.elapsed().as_secs_f64() * 1e6 / n as f64;
        block += us;
        let (what, _, rows, inner, cols, _) = shape;
        let tflops = 2.0 * (rows * inner * cols) as f64 / us / 1e6;
        println!("{what:>14} {rows:>5}x{inner:>4}x{cols:>3}: {us:7.2} us, {tflops:5.2} TFLOP/s");
    }
    println!("a block's twelve: {block:.1} us, 32 blocks {:.2} ms", block * 32.0 / 1000.0);
    Ok(())
}
