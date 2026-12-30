//! Native encoder experiments. The trainer's production defaults and ABI live in native.rs.
use super::{
    dispersion::{self, Sample},
    *,
};
use kernite_cuda::Module;
use std::ptr::from_ref;

mod oracle;
mod timing;
mod wide;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Draw {
    Stock,
    Rotate24,
    Anti24,
    Strata24,
    FitTwo24,
    Binary32,
    Diffuse24,
    PairStrata24,
    WideStrata24,
}
const DRAWS: [Draw; 8] = [
    Draw::Stock,
    Draw::Rotate24,
    Draw::Anti24,
    Draw::Strata24,
    Draw::FitTwo24,
    Draw::Binary32,
    Draw::Diffuse24,
    Draw::PairStrata24,
];

struct Encoder {
    draw: Draw,
    module: Module,
}
struct Input<'a> {
    src: &'a F,
    peak: F,
    packed: &'a Packed,
    values: Vec<f32>,
    panels: u32,
    period: u32,
}

impl Encoder {
    fn load(cuda: &Cuda, draw: Draw) -> Result<Self> {
        let base = include_str!("native_cover.ptx");
        let module = if draw == Draw::Stock {
            Module::load(cuda, base, &["cover_pack8"], &[])?
        } else if draw == Draw::WideStrata24 {
            wide::load(cuda, base)?
        } else if draw == Draw::PairStrata24 {
            let pair = include_str!("word_trials/pair.ptx");
            Module::load(cuda, &format!("{base}\n{pair}"), &["word_trial"], &[])?
        } else {
            let kind = match draw {
                Draw::Rotate24 => 0,
                Draw::Anti24 => 1,
                Draw::Strata24 => 2,
                Draw::FitTwo24 => 3,
                Draw::Binary32 => 4,
                Draw::Diffuse24 => 5,
                Draw::Stock | Draw::PairStrata24 | Draw::WideStrata24 => unreachable!(),
            };
            let kernel =
                include_str!("word_trials/encoder.ptx").replace("POLICY", &kind.to_string());
            Module::load(cuda, &format!("{base}\n{kernel}"), &["word_trial"], &[])?
        };
        Ok(Self { draw, module })
    }

    fn run(&self, input: &Input, key: u32) -> std::result::Result<(), kernite_cuda::Error> {
        let p = input.packed;
        let ptrs = [
            p.codes.ptr().addr(),
            p.scales.ptr().addr(),
            p.tensor.ptr().addr(),
            input.src.ptr().addr(),
            input.peak.ptr().addr(),
        ];
        let chunks = (input.values.len() / 128) as u32;
        let stock = self.draw == Draw::Stock;
        let wide = self.draw == Draw::WideStrata24;
        let args = [
            from_ref(&ptrs[0]).cast(),
            from_ref(&ptrs[1]).cast(),
            from_ref(&ptrs[2]).cast(),
            from_ref(&ptrs[3]).cast(),
            from_ref(&ptrs[4]).cast(),
            from_ref(&key).cast(),
            from_ref(if stock || wide {
                &chunks
            } else {
                &input.panels
            })
            .cast(),
            from_ref(&input.period).cast(),
            from_ref(&input.panels).cast(),
        ];
        let padded_wide = wide && input.period < 128;
        let (grid, argc) = if padded_wide {
            (Grid::new(chunks.div_ceil(2), 32), 9)
        } else if stock || wide {
            (Grid::new(chunks.div_ceil(2), 32), 7)
        } else if self.draw == Draw::PairStrata24 {
            (Grid::new(chunks, 64), 8)
        } else {
            (Grid::new(chunks, 128), 8)
        };
        unsafe {
            self.module
                .launch(usize::from(padded_wide), grid, &args[..argc])
        }
    }
}

fn stage<'a, const RIGHT: bool>(
    gpu: &Engine,
    q: &'a Quartet,
    raw: &[f32],
    rows: usize,
    k: usize,
    signs: u32,
) -> Result<Input<'a>> {
    let src = gpu.cuda.upload(raw)?;
    let native = q.native.as_ref().unwrap();
    let (operand, packed) = if RIGHT {
        (&q.right, &native.right)
    } else {
        (&q.left, &native.left)
    };
    let panels = k.div_ceil(128);
    q.prepare::<RIGHT>(
        q.mode,
        q.coins,
        operand,
        src.ptr(),
        rows,
        k,
        panels,
        signs,
        0,
    )?;
    let values = operand
        .rotated
        .part(..rows * panels * 128)
        .unwrap()
        .read()?;
    let peak = values.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
    Ok(Input {
        src: &operand.rotated,
        packed,
        values,
        peak: gpu.cuda.upload(&[peak])?,
        panels: panels as u32,
        period: (((k - 1) % 128 + 1).next_power_of_two().max(8)) as u32,
    })
}

fn products(gpu: &Engine, q: &Quartet, encoders: &[Encoder], sample: Sample) -> Result<()> {
    let [m, n, k] = sample.shape;
    let native = q.native.as_ref().unwrap();
    let a = stage::<false>(gpu, q, sample.left, m, k, sample.rotation)?;
    let b = stage::<true>(gpu, q, sample.right, n, k, sample.rotation)?;
    let out = gpu.cuda.alloc::<f32>(m * n)?;
    let reference = dispersion::reference_dot(sample.left, sample.right, sample.shape);
    let energy: f64 = reference.iter().map(|v| v * v).sum();
    assert!(energy > 0.0 && energy.is_finite());
    let padded = k.next_multiple_of(128);
    for encoder in encoders {
        let mut sums = vec![0.0; m * n];
        let mut values = vec![0_f32; m * n];
        let mut squared = 0.0;
        for draw in 0..dispersion::DRAWS {
            let key = (draw as u32)
                .wrapping_mul(0x85ebca6b)
                .wrapping_add(sample.rotation);
            encoder.run(&a, key ^ 0x243f6a88)?;
            encoder.run(&b, key ^ 0xb7e15162)?;
            native.multiply(out.ptr(), &native.right, m, n, padded)?;
            out.read_into(&mut values)?;
            for ((sum, obs), target) in sums.iter_mut().zip(&values).zip(&reference) {
                let error = f64::from(*obs) - target;
                *sum += error;
                squared += error * error;
            }
        }
        let draws = dispersion::DRAWS as f64;
        let mse = squared / (draws * energy);
        let mean2 = sums.iter().map(|v| (v / draws).powi(2)).sum::<f64>() / energy;
        let var = (mse - mean2) * draws / (draws - 1.0);
        let (left, left_off) = oracle::means(encoder, &a, 0)?;
        let (right, right_off) = oracle::means(encoder, &b, u32::MAX)?;
        // Means multiply under *independent* operand words. Within-operand
        // covariance can change dispersion but does not enter this calculation.
        let mut bias2 = 0.0;
        let mut quantization_bias2 = 0.0;
        for (i, row) in left.chunks_exact(padded).enumerate() {
            for (j, col) in right.chunks_exact(padded).enumerate() {
                let mean: f64 = row.iter().zip(col).map(|(x, y)| x * y).sum();
                bias2 += (mean - reference[i * n + j]).powi(2);
                let mut quant_error = 0.0;
                for t in 0..padded {
                    let av = f64::from(a.values[i * padded + t]);
                    let bv = f64::from(b.values[j * padded + t]);
                    quant_error += (row[t] - av) * col[t] + av * (col[t] - bv);
                }
                quantization_bias2 += quant_error * quant_error;
            }
        }
        assert!(var.is_finite() && mse.is_finite() && bias2.is_finite());
        println!(
            "product,{},{},{k},{:?},{var:.12e},{mse:.12e},{:.12e},{},{},{:.12e}",
            sample.label,
            sample.pass,
            encoder.draw,
            bias2 / energy,
            left_off + right_off,
            left.len() + right.len(),
            quantization_bias2 / energy
        );
    }
    Ok(())
}

#[test]
#[ignore = "paired accuracy experiment on native SM120a NVFP4"]
fn single_word_products() -> Result<()> {
    product_cohort(66000..66008, &DRAWS)
}

#[test]
#[ignore = "fresh model seeds on native SM120a NVFP4"]
fn single_word_holdout() -> Result<()> {
    product_cohort(66100..66108, &[Draw::Stock, Draw::PairStrata24])
}

fn product_cohort(seeds: std::ops::Range<u32>, draws: &[Draw]) -> Result<()> {
    let mut lab = dispersion::baseline_lab()?;
    let mut q = Quartet::with_backend(&lab.gpu.cuda, Rounding::CapriNvfp4, 512, true)?;
    q.coins = Coins::Word4x8;
    q.enable_conversion(&lab.gpu.cuda)?;
    let encoders = draws
        .iter()
        .copied()
        .map(|d| Encoder::load(&lab.gpu.cuda, d))
        .collect::<Result<Vec<_>>>()?;
    println!(
        "record,seed,epoch,batch,projection,pass,k,policy,normalized_variance,normalized_mse,independent_word_bias2,binary_off_grid,coordinates,quantization_bias2"
    );
    dispersion::snapshots(&mut lab, seeds, |gpu, sample| {
        products(gpu, &q, &encoders, sample)
    })
}
