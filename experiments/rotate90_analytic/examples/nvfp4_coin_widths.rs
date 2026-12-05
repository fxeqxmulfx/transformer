//! Measure truncating the existing keyed rank inside the full SM120a encoder.
use kernite_cuda::{Cuda, Grid, Module};
use std::{error::Error, ptr::from_ref};

const PTX: &str = include_str!("../src/engine/quartet/native_cover.ptx");
const LAUNCHES: usize = 128;

fn encoder(cuda: &Cuda, bits: u32) -> Result<Module, Box<dyn Error>> {
    // Compile one fixed choice per module so the timed path has no extra dispatch.
    let shift = "shr.u32 word, word, 8;";
    let unit = "mul.rn.f32 u, u, 0f33800000;";
    assert_eq!(PTX.matches(shift).count(), 1);
    assert_eq!(PTX.matches(unit).count(), 1);
    let scale = 2.0_f32.powi(-(bits as i32));
    let ptx = PTX
        .replace(shift, &format!("shr.u32 word, word, {};", 32 - bits))
        .replace(
            unit,
            &format!("mul.rn.f32 u, u, 0f{:08x};", scale.to_bits()),
        );
    if bits == 24 {
        assert_eq!(ptx, PTX);
    }
    Ok(Module::load(cuda, &ptx, &["cover_pack"], &[])?)
}

fn measure(cuda: &Cuda, rows: usize) -> Result<(), Box<dyn Error>> {
    let count = rows * 128;
    let values: Vec<_> = (0..count)
        .map(|i| ((i * 97 % 2003) as f32 - 1001.0) / (1 + i / 16 % 37) as f32)
        .collect();
    let maximum = values.iter().copied().map(f32::abs).fold(0.0, f32::max);
    let input = cuda.upload(&values)?;
    let peak = cuda.upload(&[maximum])?;
    let codes = cuda.alloc::<u8>(count / 2)?;
    let scales = cuda.alloc::<u8>(count / 16)?;
    let tensor = cuda.alloc::<f32>(1)?;
    let bits = [24, 16, 8];
    let modules: Vec<_> = bits
        .iter()
        .map(|&n| encoder(cuda, n))
        .collect::<Result<_, _>>()?;
    let stream = cuda.stream()?;
    let ptrs = [
        codes.ptr().addr(),
        scales.ptr().addr(),
        tensor.ptr().addr(),
        input.ptr().addr(),
        peak.ptr().addr(),
    ];
    let launch = |module: &Module, key: u32| {
        let policy = 0u32;
        unsafe {
            module.launch(
                0,
                Grid::new(rows as u32, 64),
                &[
                    from_ref(&ptrs[0]).cast(),
                    from_ref(&ptrs[1]).cast(),
                    from_ref(&ptrs[2]).cast(),
                    from_ref(&ptrs[3]).cast(),
                    from_ref(&ptrs[4]).cast(),
                    from_ref(&key).cast(),
                    from_ref(&policy).cast(),
                ],
            )
        }
    };
    let graphs: Vec<_> = modules
        .iter()
        .map(|m| {
            stream.capture(|| {
                for key in 0..LAUNCHES {
                    launch(m, key as u32)?;
                }
                Ok(())
            })
        })
        .collect::<Result<_, _>>()?;
    let mut times: [Vec<f64>; 3] = Default::default();
    let start = cuda.timed_event()?;
    let stop = cuda.timed_event()?;
    for round in 0..16 {
        for offset in 0..3 {
            let i = (round + offset) % 3;
            start.record()?;
            // Modules and every captured global buffer outlive the graph replay.
            unsafe {
                graphs[i].launch()?;
            }
            stop.record()?;
            stop.sync()?;
            if round > 0 {
                times[i].push(1e6 * stop.duration_since(&start)?.as_secs_f64() / LAUNCHES as f64);
            }
        }
    }
    launch(&modules[0], 65000)?;
    let reference_scales = scales.read()?;
    let reference_tensor = tensor.read()?;
    let mut changed = [0usize; 3];
    let keys = 65000..65064;
    let decisions = keys.len() * count;
    for key in keys {
        launch(&modules[0], key)?;
        let reference = codes.read()?;
        for i in 1..modules.len() {
            launch(&modules[i], key)?;
            let sample = codes.read()?;
            assert_eq!(scales.read()?, reference_scales);
            assert_eq!(tensor.read()?, reference_tensor);
            for (&a, b) in reference.iter().zip(sample) {
                for shift in [0, 4] {
                    let base = (a >> shift) & 15;
                    let other = (b >> shift) & 15;
                    assert!((other & 7) >= (base & 7));
                    changed[i] += usize::from(base != other);
                }
            }
        }
    }
    for (i, &width) in bits.iter().enumerate() {
        times[i].sort_by(f64::total_cmp);
        println!(
            "{rows},{width},{:.4},{},{decisions}",
            times[i][times[i].len() / 2],
            changed[i]
        );
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let cuda = Cuda::new()?;
    println!("rows,bits,median_us_per_launch,changed_codes,decisions_over_64_keys");
    for rows in [32, 512] {
        measure(&cuda, rows)?;
    }
    Ok(())
}
