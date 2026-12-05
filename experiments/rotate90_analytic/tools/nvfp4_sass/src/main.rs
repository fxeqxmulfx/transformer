//! Load the exact SM120a cubins examined by nvdisasm, including the single-slot SASS edit.
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
    sys::{CUevent_flags, CUgraphInstantiate_flags, CUstreamCaptureMode},
};
use cudarc::nvrtc::Ptx;
use std::{error::Error, path::Path, sync::Arc};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const LAUNCHES: usize = 128;

struct Arm {
    name: &'static str,
    kernel: CudaFunction,
    oracle: CudaFunction,
    policy: u32,
    /// Kernel threads per 128-wide row. Every oracle uses the two-coordinate layout.
    threads: u32,
    /// The trainer's `cover_pack8` takes the chunk count where `cover_pack` takes its policy.
    chunks: bool,
}

impl Arm {
    fn last(&self, rows: usize) -> u32 {
        if self.chunks { rows as u32 } else { self.policy }
    }
}

const ORACLE_THREADS: u32 = 64;

fn inputs(rows: usize, edges: bool) -> Vec<f32> {
    (0..rows * 128)
        .map(|i| {
            if !edges {
                return ((i * 97 % 2003) as f32 - 1001.0) / (1 + i / 16 % 37) as f32;
            }
            // Mix zero panels, subnormals, neighboring floats and widely separated group peaks.
            if i / 128 % 11 == 0 {
                return 0.0;
            }
            let exponent = [0, 2, 17, 90, 119, 125, 126, 127, 128, 130, 134][i / 16 % 11];
            let fraction = [0, 1, 0x0f_ffff, 0x10_0000, 0x7f_ffff][i % 5];
            f32::from_bits(((i as u32 & 1) << 31) | (exponent << 23) | fraction)
        })
        .collect()
}

fn compare(
    stream: &Arc<CudaStream>,
    arms: &[Arm],
    rows: usize,
    edges: bool,
    samples: usize,
) -> Result<()> {
    let values = inputs(rows, edges);
    let peak = values.iter().copied().map(f32::abs).fold(0.0, f32::max);
    let src = stream.clone_htod(&values)?;
    let maximum = stream.clone_htod(&[peak])?;
    let mut codes = stream.alloc_zeros::<u8>(rows * 64)?;
    let mut scales = stream.alloc_zeros::<u8>(rows * 8)?;
    let mut tensor = stream.alloc_zeros::<f32>(1)?;
    let launch = |function: &CudaFunction,
                  threads: u32,
                  key: u32,
                  policy: u32,
                  codes: &mut CudaSlice<u8>,
                  scales: &mut CudaSlice<u8>,
                  tensor: &mut CudaSlice<f32>|
     -> Result<()> {
        // Each lane owns 128 / threads inputs. A block holds at least one warp, so
        // 16-thread rows pair up; an odd final row leaves half a block idle.
        let block = threads.max(32);
        let config = LaunchConfig {
            grid_dim: ((rows as u32 * threads).div_ceil(block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            stream
                .launch_builder(function)
                .arg(codes)
                .arg(scales)
                .arg(tensor)
                .arg(&src)
                .arg(&maximum)
                .arg(&key)
                .arg(&policy)
                .launch(config)?;
        }
        Ok(())
    };
    // Capture one graph per immutable cubin. All allocations outlive every replay.
    let mut graphs = Vec::new();
    stream.synchronize()?;
    for arm in arms {
        stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        for key in 0..LAUNCHES {
            launch(
                &arm.kernel,
                arm.threads,
                key as u32,
                arm.last(rows),
                &mut codes,
                &mut scales,
                &mut tensor,
            )?;
        }
        graphs.push(
            stream
                .end_capture(CUgraphInstantiate_flags(0))?
                .ok_or("empty graph")?,
        );
    }
    let timing = Some(CUevent_flags::CU_EVENT_DEFAULT);
    let mut times = vec![Vec::new(); arms.len()];
    for round in 0..arms.len() + samples {
        for offset in 0..arms.len() {
            let arm = (round + offset) % arms.len();
            let start = stream.record_event(timing)?;
            graphs[arm].launch()?;
            let end = stream.record_event(timing)?;
            end.synchronize()?;
            if round >= arms.len() {
                times[arm].push(start.elapsed_ms(&end)? * 1000.0 / LAUNCHES as f32);
            }
        }
    }
    // Poison before every arm, so stale output from a previous launch cannot pass equality.
    let mut keys: Vec<u32> = (65000..65064).collect();
    keys.extend([0, u32::MAX]);
    let mut read_output = |function: &CudaFunction, threads, key, policy, poison| -> Result<_> {
        stream.memcpy_htod(&vec![poison; rows * 64], &mut codes)?;
        stream.memcpy_htod(&vec![poison; rows * 8], &mut scales)?;
        stream.memcpy_htod(&[f32::from(poison)], &mut tensor)?;
        launch(
            function,
            threads,
            key,
            policy,
            &mut codes,
            &mut scales,
            &mut tensor,
        )?;
        Ok((
            stream.clone_dtoh(&codes)?,
            stream.clone_dtoh(&scales)?,
            stream.clone_dtoh(&tensor)?[0].to_bits(),
        ))
    };
    let mut changed = vec![0usize; arms.len()];
    for &key in &keys {
        let reference = read_output(&arms[0].oracle, ORACLE_THREADS, key, 0, 0x35)?;
        for (index, arm) in arms.iter().enumerate() {
            let output = read_output(&arm.kernel, arm.threads, key, arm.last(rows), 0xca)?;
            let expected = read_output(&arm.oracle, ORACLE_THREADS, key, arm.policy, 0x35)?;
            if output != expected || output.1 != reference.1 || output.2 != reference.2 {
                return Err(format!(
                    "{} mismatched at rows={rows} edges={edges} key={key}",
                    arm.name
                )
                .into());
            }
            for (&a, &b) in output.0.iter().zip(&reference.0) {
                let diff = a ^ b;
                changed[index] += usize::from(diff & 15 != 0) + usize::from(diff >> 4 != 0);
            }
        }
    }
    for (arm, samples) in times.iter_mut().enumerate() {
        samples.sort_by(f32::total_cmp);
        let n = samples.len();
        let median = (samples[n / 2 - 1] + samples[n / 2]) / 2.0;
        println!(
            "{rows},{edges},{},{median:.4},{:.4},{:.4},{},{}",
            arms[arm].name,
            samples[n / 4],
            samples[3 * n / 4 - 1],
            changed[arm],
            keys.len() * rows * 128
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let dir = std::env::args_os()
        .nth(1)
        .ok_or("supply the cubin directory")?;
    let ctx = CudaContext::new(0)?;
    eprintln!("GPU: {}", ctx.name()?);
    // All transfers, kernels, events and graphs use one stream.
    unsafe {
        ctx.disable_event_tracking();
    }
    let stream = ctx.new_stream()?;
    // The trainer's two encoders share production.cubin; every other arm is its own cubin.
    let load = |name: &str| -> Result<_> {
        let (file, function) = match name {
            "prod24" => ("production", "cover_pack"),
            "prod4x8" => ("production", "cover_pack8"),
            _ => (name, "cover_pack"),
        };
        let bytes = std::fs::read(Path::new(&dir).join(format!("{file}.cubin")))?;
        Ok(ctx.load_module(Ptx::from_binary(bytes))?.load_function(function)?)
    };
    let mode = std::env::args().nth(2);
    let cases: &[(&str, &str, u32)] = match mode.as_deref() {
        None => &[
            ("reference", "reference", 0),
            ("branch_nop", "reference", 0),
            ("fixed24", "reference", 0),
            ("pow2", "reference", 0),
        ],
        Some("short") => &[
            ("pow2", "reference", 0),
            ("word16", "check16", 0),
            ("word8", "check8", 0),
            ("word4", "check4", 0),
            ("word3", "check3", 0),
            ("word2", "check2", 0),
            ("word1", "check1", 0),
            ("eager4", "reference", 1),
            ("three_one", "reference", 2),
            ("two_two", "reference", 4),
            ("shared3", "reference", 3),
        ],
        Some("pairs") => &[
            ("pow2", "reference", 0),
            ("eager4", "reference", 1),
            ("pair4", "reference", 1),
            ("shared3", "reference", 3),
            ("pair3", "reference", 3),
        ],
        // Oracles for these arms come from hash-floor.sh. `free` is a timing floor only.
        Some("hashes") => &[
            ("pow2", "reference", 0),
            ("pair16", "check_pair16", 0),
            ("free", "check_free", 0),
        ],
        // Four coordinates per thread from quad-draws.sh, with the two-coordinate
        // controls in the same rotation. quad24 and quad16 reuse the draws of
        // pow2 and pair16; the shorter draws have their own oracles.
        Some("quads") => &[
            ("pow2", "reference", 0),
            ("pair16", "check_pair16", 0),
            ("free", "check_free", 0),
            ("quad24", "reference", 0),
            ("quad16", "check_pair16", 0),
            ("quad8", "check_quad8", 0),
            ("quad4", "check_quad4", 0),
            ("quadfree", "check_free", 0),
        ],
        // Eight coordinates per thread from oct-draws.sh. oct24, oct16 and oct8
        // reuse the draws of pow2, pair16 and quad8.
        Some("octs") => &[
            ("pow2", "reference", 0),
            ("pair16", "check_pair16", 0),
            ("quad8", "check_quad8", 0),
            ("quad4", "check_quad4", 0),
            ("oct24", "reference", 0),
            ("oct16", "check_pair16", 0),
            ("oct8", "check_quad8", 0),
            ("oct4", "check_oct4", 0),
            ("octfree", "check_free", 0),
        ],
        // The trainer's encoders from native_cover.ptx: 24-bit cover_pack and the
        // 4x8 default cover_pack8, which must reproduce oct4.
        Some("production") => &[
            ("pow2", "reference", 0),
            ("prod24", "reference", 0),
            ("prod4x8", "check_oct4", 0),
        ],
        _ => return Err("optional mode: short, pairs, hashes, quads, octs or production".into()),
    };
    // Earlier modes keep their recorded eight samples per arm. The hash floor
    // adds operands large enough to amortize the launch.
    let (shapes, samples): (&[usize], usize) = match mode.as_deref() {
        Some("hashes") => (&[32, 512, 8192, 65536], 96),
        // This model's encoder scratch holds at most 2,048 rows of 128.
        Some("quads" | "octs") => (&[32, 512, 2048, 8192, 65536], 96),
        // Odd chunk counts exercise the idle half block of cover_pack8.
        Some("production") => (&[32, 97, 389, 512, 2048, 8192, 65536], 96),
        _ => (&[32, 512], 8 * cases.len()),
    };
    let arms = cases
        .iter()
        .map(|&(name, oracle, policy)| -> Result<_> {
            Ok(Arm {
                name,
                kernel: load(name)?,
                oracle: load(oracle)?,
                policy,
                threads: match name {
                    _ if name.starts_with("quad") => 32,
                    _ if name.starts_with("oct") || name == "prod4x8" => 16,
                    _ => 64,
                },
                chunks: name == "prod4x8",
            })
        })
        .collect::<Result<Vec<_>>>()?;
    println!("rows,edge_inputs,arm,median_us,q1_us,q3_us,changed_vs_word24,verified_codes");
    for &rows in shapes {
        for edges in [false, true] {
            compare(&stream, &arms, rows, edges, samples)?;
        }
    }
    Ok(())
}
