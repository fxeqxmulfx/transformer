use super::*;
const LAUNCHES: usize = 128;
const ROUNDS: usize = 24;

fn time(cuda: &Cuda, encoders: &[Encoder], input: &Input, label: &str) -> Result<()> {
    let stream = cuda.stream()?;
    let mut graphs = Vec::new();
    for e in encoders {
        graphs.push(stream.capture(|| {
            for key in 0..LAUNCHES {
                e.run(input, key as u32)?;
            }
            Ok(())
        })?);
    }
    let start = cuda.timed_event()?;
    let end = cuda.timed_event()?;
    let mut elapsed = vec![vec![0.0; ROUNDS]; encoders.len()];
    for round in 0..(encoders.len() + ROUNDS) {
        for offset in 0..encoders.len() {
            let arm = (round + offset) % encoders.len();
            start.record()?;
            // Kernel arguments, modules and their buffers outlive these replays.
            unsafe {
                graphs[arm].launch()?;
            }
            end.record()?;
            end.sync()?;
            if round >= encoders.len() {
                elapsed[arm][round - encoders.len()] =
                    end.duration_since(&start)?.as_secs_f64() * 1e6 / LAUNCHES as f64;
            }
        }
    }
    for (e, samples) in encoders.iter().zip(elapsed) {
        for (r, us) in samples.into_iter().enumerate() {
            println!(
                "time,{label},{},{:?},{r},{us:.6}",
                input.values.len() / 128,
                e.draw
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "paired CUDA-event timing on native SM120a NVFP4"]
fn single_word_encoder_timings() -> Result<()> {
    let mut lab = dispersion::baseline_lab()?;
    let mut q = Quartet::with_backend(&lab.gpu.cuda, Rounding::CapriNvfp4, 512, true)?;
    q.coins = Coins::Word4x8;
    q.enable_conversion(&lab.gpu.cuda)?;
    let encoders = DRAWS
        .into_iter()
        .map(|d| Encoder::load(&lab.gpu.cuda, d))
        .collect::<Result<Vec<_>>>()?;
    println!("record,seed,epoch,batch,projection,pass,side,chunks,policy,round,microseconds");
    dispersion::snapshots(&mut lab, 66000..66001, |gpu, sample| {
        let [m, n, k] = sample.shape;
        let a = stage::<false>(gpu, &q, sample.left, m, k, sample.rotation)?;
        let b = stage::<true>(gpu, &q, sample.right, n, k, sample.rotation)?;
        for (side, input) in [("left", &a), ("right", &b)] {
            time(
                &gpu.cuda,
                &encoders,
                input,
                &format!("{},{},{side}", sample.label, sample.pass),
            )?;
        }
        Ok(())
    })?;
    // Odd final half-warp in stock, zeros and a repeated tail in the scalar kernels.
    let raw: Vec<f32> = (0..97 * 48)
        .map(|i| {
            if i % 144 < 48 {
                0.0
            } else {
                ((i * 79 % 169) as f32 - 70.0) / 83.0
            }
        })
        .collect();
    let odd = stage::<false>(&lab.gpu, &q, &raw, 97, 48, 771)?;
    for encoder in &encoders {
        oracle::means(encoder, &odd, 771)?;
    }
    time(&lab.gpu.cuda, &encoders, &odd, "fixture,0,97,edge,odd,left")?;
    let finalists = [Draw::Stock, Draw::PairStrata24, Draw::WideStrata24]
        .map(|d| Encoder::load(&lab.gpu.cuda, d))
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
    for chunks in [389, 8192, 65536] {
        let size = chunks * 128;
        let values: Vec<f32> = (0..size)
            .map(|i| ((i * 79 % 169) as f32 - 70.0) / 83.0)
            .collect();
        let cuda = &lab.gpu.cuda;
        let src = cuda.upload(&values)?;
        let packed = Packed {
            codes: cuda.alloc(size / 2)?,
            scales: cuda.alloc(size / 16)?,
            tensor: cuda.alloc(1)?,
        };
        let mut input = Input {
            src: &src,
            peak: cuda.upload(&[98.0 / 83.0])?,
            values,
            packed: &packed,
            panels: 1,
            period: 128,
        };
        for (period, width) in [(128, "full"), (32, "padded")] {
            input.period = period;
            time(
                cuda,
                &finalists,
                &input,
                &format!("fixture,0,{chunks},size,{width},left"),
            )?;
        }
    }
    Ok(())
}
