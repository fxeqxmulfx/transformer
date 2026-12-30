//! Paired rounding measurements on fixed operands from Capri Micro's first FFN.
use super::*;
use crate::data::{P, Split};
use crate::engine::Stack;
use crate::micro::{Lab, Trial};
use std::num::NonZeroU16;

pub(super) const DRAWS: usize = 256;

fn measure(
    q: &Quartet,
    a: Address,
    b: Address,
    out: &F,
    [m, n, k]: [usize; 3],
    reference: &[f64],
    rotation: u32,
) -> Result<[f64; 3]> {
    let panels = k.div_ceil(128);
    let mut sums = vec![0.0; m * n];
    let mut sum_squares = 0.0;
    let mut values = vec![0.0_f32; m * n];
    let native = q.native.as_ref().unwrap();
    for draw in 0..DRAWS {
        // Apply the trainer's operand key separation, holding the RHT fixed.
        let key = (draw as u32)
            .wrapping_mul(0x85ebca6b)
            .wrapping_add(rotation);
        q.prepare::<false>(
            q.mode,
            q.coins,
            &q.left,
            a,
            m,
            k,
            panels,
            rotation,
            key ^ 0x243f6a88,
        )?;
        q.prepare::<true>(
            q.mode,
            q.coins,
            &q.right,
            b,
            n,
            k,
            panels,
            rotation,
            key ^ 0xb7e15162,
        )?;
        native.multiply(out.ptr(), &native.right, m, n, panels * 128)?;
        out.read_into(&mut values)?;
        for ((&value, &target), sum) in values.iter().zip(reference).zip(&mut sums) {
            let error = f64::from(value) - target;
            *sum += error;
            sum_squares += error * error;
        }
    }
    let energy: f64 = reference.iter().map(|x| x * x).sum();
    assert!(energy.is_finite() && energy > 0.0);
    let draws = DRAWS as f64;
    let mse = sum_squares / (draws * energy);
    let squared_mean = sums.iter().map(|s| (s / draws).powi(2)).sum::<f64>() / energy;
    let variance = (mse - squared_mean) * draws / (draws - 1.0);
    // Remove the finite-draw variance contribution to the squared mean.
    Ok([variance, mse - variance, mse])
}

pub(super) fn reference_dot(lhs: &[f32], rhs: &[f32], shape: [usize; 3]) -> Vec<f64> {
    let [m, n, k] = shape;
    assert_eq!((lhs.len(), rhs.len()), (m * k, k * n));
    let mut reference = vec![0.0; m * n];
    for (a, row) in lhs.chunks_exact(k).zip(reference.chunks_exact_mut(n)) {
        for (&v, b) in a.iter().zip(rhs.chunks_exact(n)) {
            for (target, &w) in row.iter_mut().zip(b) {
                *target += f64::from(v) * f64::from(w);
            }
        }
    }
    reference
}

fn compare(
    gpu: &Engine,
    encoders: &[Quartet; 2],
    lhs: &[f32],
    rhs: &[f32],
    shape: [usize; 3],
    rotation: u32,
) -> Result<[[f64; 3]; 2]> {
    let [m, n, _] = shape;
    let reference = reference_dot(lhs, rhs, shape);
    let a = gpu.cuda.upload(lhs)?;
    let b = gpu.cuda.upload(rhs)?;
    let out = gpu.cuda.alloc::<f32>(m * n)?;
    let mut scores = [[0.0; 3]; 2];
    for (score, q) in scores.iter_mut().zip(encoders) {
        *score = measure(q, a.ptr(), b.ptr(), &out, shape, &reference, rotation)?;
        assert!(score.iter().all(|x| x.is_finite()));
    }
    Ok(scores)
}

pub(super) fn baseline_lab() -> Result<Lab> {
    let mut lab = Lab::new(32, NonZeroU16::new(4).unwrap(), 64, P)?;
    lab.configure_v1(true);
    lab.gpu.narrow_products = true;
    let mode = Rounding::CapriNvfp4;
    lab.gpu
        .set_rounding_backend(mode, false, Coverage::AllWeights, true, Coins::Word4x8)?;
    lab.gpu.enable_native_conversion()?;
    Ok(lab)
}

#[test]
#[ignore = "paired backward-product dispersion experiment, requires native SM120a NVFP4"]
fn fitted_4x8_backward_dispersion() -> Result<()> {
    let mut lab = baseline_lab()?;
    let mode = Rounding::CapriNvfp4;
    let mut encoders = [
        Quartet::with_backend(&lab.gpu.cuda, mode, 512, true)?,
        Quartet::with_backend(&lab.gpu.cuda, mode, 512, true)?,
    ];
    for (q, coins) in encoders.iter_mut().zip([Coins::Word4x8, Coins::Fitted4x8]) {
        q.coins = coins;
        q.enable_conversion(&lab.gpu.cuda)?;
    }
    println!(
        "seed,epoch,batch,projection,pass,k,base_var,base_bias2,base_mse,fit_var,fit_bias2,fit_mse"
    );
    snapshots(&mut lab, 66000..66008, |gpu, sample| {
        let [base, fit] = compare(
            gpu,
            &encoders,
            sample.left,
            sample.right,
            sample.shape,
            sample.rotation,
        )?;
        println!(
            "{},{},{},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e}",
            sample.label,
            sample.pass,
            sample.shape[2],
            base[0],
            base[1],
            base[2],
            fit[0],
            fit[1],
            fit[2]
        );
        Ok(())
    })
}

pub(super) struct Sample<'a> {
    pub label: String,
    pub pass: &'static str,
    pub shape: [usize; 3],
    pub left: &'a [f32],
    pub right: &'a [f32],
    pub rotation: u32,
}

pub(super) fn snapshots(
    lab: &mut Lab,
    seeds: std::ops::Range<u32>,
    mut visit: impl FnMut(&Engine, Sample<'_>) -> Result<()>,
) -> Result<()> {
    for seed in seeds {
        let split = Split::new(seed);
        for epoch in [2, 50] {
            // Same rate history as wsd:20:500,1000 through these two checkpoints.
            let trial = Trial::parse(&format!("hold:20,{epoch},0.035,0.03,0.03,0.9,0.98,1e-8"))?;
            lab.train(&trial, seed, true, None)?;
            for batch in [&split.train[..512], &split.train[4608..]] {
                lab.gpu.forward(batch)?;
                lab.gpu.backward(batch.len())?;
                let Some(Stack::Projected(stack)) = &lab.gpu.stack else {
                    unreachable!()
                };
                let operands = stack.first_layer_operands(&lab.gpu.raw);
                let rows = batch.len();
                for (slot, (input, grad)) in operands.into_iter().enumerate() {
                    let (name, width, hidden) = if slot == 0 {
                        ("up", 32, 64)
                    } else {
                        ("down", 64, 32)
                    };
                    let input = input.part(..rows * width).unwrap().read()?;
                    let grad = grad.part(..rows * hidden).unwrap().read()?;
                    let weights = lab
                        .gpu
                        .quartet
                        .as_ref()
                        .unwrap()
                        .saved(slot)
                        .unwrap()
                        .1
                        .read()?;
                    let transposed: Vec<_> = (0..width * rows)
                        .map(|i| input[(i % rows) * width + i / rows])
                        .collect();
                    for (pass, a, b, shape) in [
                        ("Dgrad", &grad, &weights, [rows, width, hidden]),
                        ("Wgrad", &transposed, &grad, [width, hidden, rows]),
                    ] {
                        let rotation = super::tests::random_word(
                            rows as u32 + slot as u32 * 1024,
                            seed ^ epoch,
                        );
                        visit(
                            &lab.gpu,
                            Sample {
                                label: format!("{seed},{epoch},{rows},{name}"),
                                pass,
                                shape,
                                left: a,
                                right: b,
                                rotation,
                            },
                        )?;
                    }
                }
            }
        }
    }
    Ok(())
}
