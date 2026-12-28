//! Compare the v7 forward projection shapes on one idle CUDA device.
//! Each graph repeats one product with fixed inputs. Packing the input is
//! timed for every packed product, even when the packed weights are reused.
use capri_milli_mixed::{data::Random, tensor};
use cudarc::{
    cublas::{CudaBlas, result, sys},
    driver::{
        CudaContext,
        sys::{CUgraphInstantiate_flags, CUstreamCaptureMode},
    },
};
use kernite_cuda::{Buffer, Cuda, Grid};
use kernite_dense::{kernels::Kernels, packed::kernels::Kernels as Packed};
use std::time::Instant;

const TOKENS: usize = 9_216;
const REPEATS: usize = 64;

fn median(mut run: impl FnMut()) -> f64 {
    for _ in 0..3 {
        run();
    }
    let mut times: [f64; 11] = std::array::from_fn(|_| {
        let start = Instant::now();
        run();
        start.elapsed().as_secs_f64() * 1e6 / REPEATS as f64
    });
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

fn time_kernel(cuda: &Cuda, mut product: impl FnMut() -> Result<(), kernite_cuda::Error>) -> f64 {
    let stream = cuda.stream().unwrap();
    product().unwrap();
    cuda.sync().unwrap();
    let graph = stream
        .capture(|| {
            for _ in 0..REPEATS {
                product()?;
            }
            Ok(())
        })
        .unwrap();
    median(|| {
        // The product closure retains every allocation and module until synchronization.
        unsafe {
            graph.launch().unwrap();
        }
        cuda.sync().unwrap();
    })
}

fn time_library(
    weights: &Buffer<f32>,
    input: &Buffer<f32>,
    output: &mut Buffer<f32>,
    columns: usize,
    rows: usize,
) -> f64 {
    use sys::{cublasComputeType_t::*, cublasGemmAlgo_t::*, cublasOperation_t::*, cudaDataType_t::*};
    assert_eq!(input.len(), TOKENS * columns);
    assert_eq!(weights.len(), columns * rows);
    assert_eq!(output.len(), TOKENS * rows);
    let context = CudaContext::new(0).unwrap();
    let stream = context.new_stream().unwrap();
    let library = CudaBlas::new(stream.clone()).unwrap();
    let alpha = 1.0_f32;
    let beta = 0.0_f32;
    // Both libraries retain device zero's primary context. The three separate
    // allocations stay live through the last stream synchronization below.
    let product = || unsafe {
        result::gemm_strided_batched_ex(
            *library.handle(),
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            rows as i32,
            TOKENS as i32,
            columns as i32,
            (&alpha as *const f32).cast(),
            weights.ptr().addr() as _,
            CUDA_R_32F,
            columns as i32,
            (columns * rows) as i64,
            input.ptr().addr() as _,
            CUDA_R_32F,
            columns as i32,
            (TOKENS * columns) as i64,
            (&beta as *const f32).cast(),
            output.ptr().addr() as _,
            CUDA_R_32F,
            rows as i32,
            (TOKENS * rows) as i64,
            1,
            CUBLAS_COMPUTE_32F_FAST_16BF,
            CUBLAS_GEMM_DFALT,
        )
        .unwrap();
    };
    product();
    stream.synchronize().unwrap();
    stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL).unwrap();
    for _ in 0..REPEATS {
        product();
    }
    let graph = stream.end_capture(CUgraphInstantiate_flags(0)).unwrap().unwrap();
    median(|| {
        graph.launch().unwrap();
        stream.synchronize().unwrap();
    })
}

fn benchmark(cuda: &Cuda, kernels: &Kernels, packed: &Packed, columns: usize, rows: usize) {
    let mut random = Random(100);
    let input = random.normals(TOKENS * columns, 1.);
    let weights: Vec<_> = random
        .normals(rows * columns, 1. / (columns as f64).sqrt())
        .into_iter()
        .map(|value| tensor::value(tensor::bf16(value)))
        .collect();
    let sample = |index: usize| index * (TOKENS - 1) / 31;
    let reference: Vec<f64> = (0..32)
        .flat_map(|index| {
            let start = sample(index) * columns;
            let source = &input[start..start + columns];
            weights.chunks_exact(columns).map(move |row| {
                row.iter().zip(source).map(|(&weight, &signal)| f64::from(weight) * f64::from(signal)).sum::<f64>()
            })
        })
        .collect();
    let check = |name: &str, time: f64, output: &Buffer<f32>| {
        let values = output.read().unwrap();
        assert!(values.iter().all(|number| number.is_finite()));
        let error = reference
            .iter()
            .enumerate()
            .map(|(index, expected)| {
                let actual = values[sample(index / rows) * rows + index % rows];
                (expected - f64::from(actual)).powi(2)
            })
            .sum::<f64>();
        let relative = (error / reference.iter().map(|value| value * value).sum::<f64>()).sqrt();
        assert!(relative < 0.01, "{name} relative error {relative}");
        println!("{columns},{rows},{name},{time:.3},{relative:.6}");
    };
    let words = cuda.upload(&tensor::pack(&weights)).unwrap();
    let weights = cuda.upload(&weights).unwrap();
    let input = cuda.upload(&input).unwrap();
    let mut output = cuda.alloc(TOKENS * rows).unwrap();
    let [quads, runs, tokens] = [rows / 4, columns / 8, TOKENS].map(|count| count as u32);
    let library = time_library(&weights, &input, &mut output, columns, rows);
    check("cuBLAS", library, &output);
    for warps in [1, 4] {
        let grid = Grid::of([rows.div_ceil(64), TOKENS / 32, 1], [4, 8, warps]);
        let elapsed = time_kernel(cuda, || match warps {
            1 => kernels.gemm::<1>(grid, &words, &input, &mut output, quads, runs, tokens),
            _ => kernels.gemm::<4>(grid, &words, &input, &mut output, quads, runs, tokens),
        });
        check(&format!("gemm-{warps}"), elapsed, &output);
    }
    let wide = rows.div_ceil(128);
    let long = TOKENS / 128;
    let grid = Grid::of([wide, long, 1], [4, 8, 8]).with_shared(49728);
    let elapsed = time_kernel(cuda, || kernels.gemm_shared(grid, &words, &input, &mut output, quads, runs, tokens));
    check("gemm_shared", elapsed, &output);
    let rounds = columns.div_ceil(192);
    let mut weight_panels = cuda.alloc(wide * rounds * 12288).unwrap();
    let mut weight_scales = cuda.alloc(wide * 128).unwrap();
    let mut input_panels = cuda.alloc(long * rounds * 12288).unwrap();
    let mut input_scales = cuda.alloc(long * 128).unwrap();
    let row_grid = Grid::of([8, 16, wide], [rounds * 12, 2, 1]);
    let input_grid = Grid::of([16, 8, long], [rounds * 12, 2, 1]);
    let multiply_grid = Grid::of([wide, long, 1], [4, 32, 2]).with_shared(24576);
    let rounds = rounds as u32;
    for repack in [true, false] {
        let elapsed = time_kernel(cuda, || {
            if repack {
                packed.pack_rows(
                    row_grid,
                    &words,
                    &mut weight_panels,
                    &mut weight_scales,
                    runs,
                    rounds,
                    rows as u32,
                )?;
            }
            packed.pack_tokens(input_grid, &input, &mut input_panels, &mut input_scales, runs, rounds, tokens)?;
            packed.gemm(
                multiply_grid,
                &weight_panels,
                &weight_scales,
                &input_panels,
                &input_scales,
                &mut output,
                rounds,
                quads,
                tokens,
            )
        });
        check(if repack { "pack-both" } else { "pack-input" }, elapsed, &output);
    }
}

fn main() {
    let cuda = Cuda::new().unwrap();
    let kernels = Kernels::load(&cuda).unwrap();
    let packed = Packed::load(&cuda).unwrap();
    println!("inputs,outputs,method,microseconds,relative_error");
    for (columns, rows) in [(128, 128), (256, 64), (64, 256)] {
        benchmark(&cuda, &kernels, &packed, columns, rows);
    }
}
