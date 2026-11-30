//! The training kernels against the single-model engine, bit for bit.
use super::*;
use crate::batch::{Batches, Scalars};

/// Batches of the first `steps + 1` updates: `steps` updates that the engine makes, and one more
/// batch of which `engine` has done the forward and backward passes.
fn backward(depth: u16, steps: u32, split: &Split) -> Result<(Engine, Vec<Row>)> {
    let arm = Arm::Abmod32Stack(depth.try_into()?);
    let mut sampler = Sampler::new(11);
    let mut engine = Engine::new(arm, 11)?;
    let mut batch = Vec::new();
    for step in 1..=steps + 1 {
        batch = sampler.next().iter().map(|&i| split.train[i]).collect();
        engine.forward(&batch)?;
        engine.backward(batch.len())?;
        if step <= steps {
            engine.update(step, AdamW::ABMOD32_FAST)?;
        }
    }
    Ok((engine, batch))
}

/// A stack with the weights of an engine.
fn stack(engine: &Engine, depth: u16) -> Result<Stack> {
    let arm = Arm::Abmod32Stack(depth.try_into()?);
    Stack::new(Cuda::new()?, arm.stack_scale(), &engine.params.read()?)
}

/// The first place where two lists differ in bits, and how many do.
pub(super) fn differ(name: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len());
    let wrong: Vec<_> = (0..got.len())
        .filter(|&i| got[i].to_bits() != want[i].to_bits())
        .collect();
    if let Some(&at) = wrong.first() {
        panic!(
            "{name}: {} of {} differ, first at {at}: {} and {}",
            wrong.len(),
            got.len(),
            got[at],
            want[at]
        );
    }
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_stack_gradients_match_the_single_model_engine() -> Result<()> {
    let split = Split::new(11);
    for (depth, steps) in [
        (1u16, 0u32),
        (1, 9),
        (2, 0),
        (5, 3),
        (16, 0),
        (16, 9),
        (64, 0),
    ] {
        let (engine, batch) = backward(depth, steps, &split)?;
        let n = batch.len();
        let stack = stack(&engine, depth)?;
        let batches = Batches::new(&stack.cuda, std::slice::from_ref(&batch))?;
        stack.train(batches.at(0))?;
        let rows = engine.rows(n)?;
        let read = |buffer: &Buffer<f32>, stride: usize, width: usize| -> Result<Vec<f32>> {
            let all = buffer.part(..n * stride).unwrap().read()?;
            Ok(all
                .chunks(stride)
                .flat_map(|row| row[..width].to_vec())
                .collect())
        };
        differ("hidden", &read(&stack.rows.hidden, 32, 32)?, &rows.hidden);
        differ(
            "dlogits",
            &read(&stack.rows.dlogits, gpu::CLASS_ROW, 97)?,
            &rows.dlogits,
        );
        differ("draw", &read(&stack.rows.draw, 32, 32)?, &rows.draw);
        differ("dpre", &read(&stack.rows.dpres, 32, 32)?, &rows.dpre);
        stack.update::<true>(batches.at(0), &Scalars::new(1, AdamW::ABMOD32_FAST))?;
        differ(
            &format!("depth {depth} steps {steps} gradient"),
            &stack.gradients.read()?,
            &engine.gradients.read()?,
        );
        println!("depth {depth} steps {steps}: {n} rows and all gradients agree");
    }
    Ok(())
}

/// The scores' gradient divides in one of two ways, by how far below its row's largest score a
/// class of the warp's rows is. E is scaled up so that both ways are taken.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_stack_gradients_match_with_large_scores() -> Result<()> {
    let split = Split::new(11);
    let (mut near, mut far) = (0, 0);
    for (depth, scale) in [
        (1u16, 4.0f32),
        (1, 7.0),
        (1, 7.5),
        (1, 8.0),
        (1, 9.0),
        (2, 10.0),
        (5, 12.0),
        (16, 10.0),
        (2, 200.0),
    ] {
        let arm = Arm::Abmod32Stack(depth.try_into()?);
        let mut engine = Engine::new(arm, 11)?;
        let mut weights = engine.params.read()?;
        for weight in &mut weights[..gpu::E] {
            *weight *= scale;
        }
        engine.params.part_mut(..).unwrap().write(&weights)?;
        let mut sampler = Sampler::new(11);
        let batch: Vec<_> = sampler.next().iter().map(|&i| split.train[i]).collect();
        engine.forward(&batch)?;
        engine.backward(batch.len())?;
        let stack = stack(&engine, depth)?;
        let batches = Batches::new(&stack.cuda, std::slice::from_ref(&batch))?;
        stack.train(batches.at(0))?;
        let rows = engine.rows(batch.len())?;
        let dlogits: Vec<f32> = stack
            .rows
            .dlogits
            .read()?
            .chunks(gpu::CLASS_ROW)
            .take(batch.len())
            .flat_map(|row| row[..97].to_vec())
            .collect();
        differ(
            &format!("depth {depth} scale {scale} dlogits"),
            &dlogits,
            &rows.dlogits,
        );
        stack.update::<true>(batches.at(0), &Scalars::new(1, AdamW::ABMOD32_FAST))?;
        differ(
            &format!("depth {depth} scale {scale} gradient"),
            &stack.gradients.read()?,
            &engine.gradients.read()?,
        );
        let params: Vec<f64> = weights.iter().map(|&v| f64::from(v)).collect();
        let mut warps = (0, 0);
        for rows in batch.chunks(32) {
            let spread = rows.iter().map(|&row| {
                let z = crate::check::stack::scores(usize::from(depth), &params, row);
                let max = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                z.iter().copied().fold(f64::INFINITY, f64::min) - max
            });
            if spread.fold(0.0, f64::min) < -62.0 {
                warps.1 += 1;
            } else {
                warps.0 += 1;
            }
        }
        println!(
            "depth {depth} scale {scale}: {} warps near, {} far",
            warps.0, warps.1
        );
        near += warps.0;
        far += warps.1;
    }
    assert!(near > 0 && far > 0, "{near} {far}");
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_stack_updates_match_the_single_model_engine() -> Result<()> {
    let split = Split::new(11);
    for (depth, steps) in [(1u16, 12u32), (2, 12), (16, 12), (64, 4)] {
        let arm = Arm::Abmod32Stack(depth.try_into()?);
        let mut sampler = Sampler::new(11);
        let mut engine = Engine::new(arm, 11)?;
        let start = stack(&engine, depth)?;
        let mut reference = Vec::new();
        for step in 1..=steps {
            let batch: Vec<_> = sampler.next().iter().map(|&i| split.train[i]).collect();
            engine.forward(&batch)?;
            engine.backward(batch.len())?;
            engine.update(step, AdamW::ABMOD32_FAST)?;
            reference.push((batch, engine.params.read()?));
        }
        for (index, (batch, want)) in reference.iter().enumerate() {
            let step = index as u32 + 1;
            let batches = Batches::new(&start.cuda, std::slice::from_ref(batch))?;
            start.train(batches.at(0))?;
            start.update::<false>(batches.at(0), &Scalars::new(step, AdamW::ABMOD32_FAST))?;
            differ(
                &format!("depth {depth} step {step} params"),
                &start.params.read()?,
                want,
            );
        }
        println!("depth {depth}: {steps} updates agree");
    }
    Ok(())
}

/// Time of the training kernel, of the two update kernels, and of all three, on 512 rows.
#[test]
#[ignore = "requires NVIDIA CUDA; prints timings"]
fn gpu_stack_train_time() -> Result<()> {
    let split = Split::new(11);
    for depth in [1u16, 16, 64, 128, 256] {
        let arm = Arm::Abmod32Stack(depth.try_into()?);
        let mut sampler = Sampler::new(11);
        let batch: Vec<_> = sampler.next().iter().map(|&i| split.train[i]).collect();
        let initial = crate::data::initial(11, 32, usize::from(depth));
        let stack = Stack::new(Cuda::new()?, arm.stack_scale(), &initial)?;
        let batches = Batches::new(&stack.cuda, std::slice::from_ref(&batch))?;
        let (launch, scalars) = (batches.at(0), Scalars::new(1, AdamW::ABMOD32_FAST));
        stack.train(launch)?;
        stack.update::<false>(launch, &scalars)?;
        let time = |label: &str, run: &dyn Fn() -> Result<()>| -> Result<()> {
            let (start, stop) = (stack.cuda.timed_event()?, stack.cuda.timed_event()?);
            start.record()?;
            for _ in 0..20 {
                run()?;
            }
            stop.record()?;
            stop.sync()?;
            let us = 1e6 * stop.duration_since(&start)?.as_secs_f64() / 20.0;
            println!("depth {depth} {label}: {us:.1} us");
            Ok(())
        };
        time("train", &|| stack.train(launch))?;
        time("update", &|| stack.update::<false>(launch, &scalars))?;
        time("train and update", &|| {
            stack.train(launch)?;
            stack.update::<false>(launch, &scalars)
        })?;
    }
    Ok(())
}

use crate::cohort::plain::Adam;
use crate::deep::plain::Plain;

/// The five equations of `check`: one has equal operands, and two words are also targets.
const EQUATIONS: [Row; 5] = [[0, 1, 0], [7, 7, 1], [14, 2, 7], [3, 5, 20], [96, 1, 96]];

fn loss(depth: usize, p: &[f64], rows: &[Row]) -> f64 {
    let total: f64 = rows
        .iter()
        .map(|&row| {
            let z = crate::check::stack::scores(depth, p, row);
            let max = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            max - z[row[2] as usize] + z.iter().map(|v| (v - max).exp()).sum::<f64>().ln()
        })
        .sum();
    total / rows.len() as f64
}

/// The FP64 gradient against central differences of the FP64 loss of `check`, which is written
/// separately.
#[test]
fn plain_stack_gradient_matches_central_differences() {
    for depth in [1usize, 2, 5] {
        let initial: Vec<f64> = crate::data::initial(11, 32, depth)
            .into_iter()
            .map(f64::from)
            .collect();
        let plain = Plain::new(initial.clone());
        assert!((plain.loss(&EQUATIONS) - loss(depth, &initial, &EQUATIONS)).abs() < 1e-12);
        let gradient = plain.gradient(&EQUATIONS);
        let mut p = initial.clone();
        for i in (0..p.len()).step_by(37) {
            let step = 1e-6;
            p[i] = initial[i] + step;
            let plus = loss(depth, &p, &EQUATIONS);
            p[i] = initial[i] - step;
            let minus = loss(depth, &p, &EQUATIONS);
            p[i] = initial[i];
            let difference = (plus - minus) / (2.0 * step);
            let error = (difference - gradient[i]).abs();
            assert!(
                error < 1e-8 + 1e-6 * gradient[i].abs(),
                "depth {depth} parameter {i}: {difference} and {}",
                gradient[i]
            );
        }
    }
}

/// Whether the preactivation of a channel is positive, by the sign words that `train` leaves
/// for a layer.
fn sign(words: &[u32], row: usize, channel: usize) -> bool {
    let lane = 16 * (row >> 2 & 1) + channel / 2;
    let entry = 4 * (channel % 2) + row % 4;
    words[8 * (row / gpu::WIDE_ROWS) + entry] >> lane & 1 == 1
}

/// The largest error and the largest magnitude of some values.
pub(super) fn spans(got: &[f32], want: &[f64]) -> (f64, f64) {
    assert_eq!(got.len(), want.len());
    let error = |(g, w): (&f32, &f64)| (f64::from(*g) - w).abs();
    let size = want.iter().fold(0.0_f64, |size, v| size.max(v.abs()));
    (got.iter().zip(want).map(error).fold(0.0, f64::max), size)
}

/// Every row buffer of the training kernel against plain Rust FP64, relative to the largest
/// value of its kind.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_stack_rows_match_plain_rust_f64() -> Result<()> {
    let split = Split::new(11);
    for (depth, steps) in [(1u16, 0u32), (2, 9), (16, 0), (16, 40), (64, 0)] {
        let (engine, batch) = backward(depth, steps, &split)?;
        let n = batch.len();
        let stack = stack(&engine, depth)?;
        let batches = Batches::new(&stack.cuda, std::slice::from_ref(&batch))?;
        stack.train(batches.at(0))?;
        let params: Vec<f64> = stack.params.read()?.into_iter().map(f64::from).collect();
        let plain = Plain::new(params);
        let normals = stack.rows.normals.read()?;
        let dpres = stack.rows.dpres.read()?;
        let marks = stack.rows.marks.read()?;
        let hidden = stack.rows.hidden.read()?;
        let dlogits = stack.rows.dlogits.read()?;
        let draw = stack.rows.draw.read()?;
        let mut spread = [(0.0_f64, 0.0_f64); 6];
        let mut signs = 0;
        for (r, row) in batch.iter().enumerate() {
            let want = plain.pass(row, n);
            let slice = |all: &[f32]| all[32 * r..][..32].to_vec();
            let mut check = |index: usize, got: &[f32], want: &[f64]| {
                let (error, size) = spans(got, want);
                spread[index] = (spread[index].0.max(error), spread[index].1.max(size));
            };
            for layer in 0..usize::from(depth) {
                let at = layer * gpu::TRAIN_ROWS + r;
                check(0, &normals[32 * at..][..32], &want.normals[layer]);
                check(1, &dpres[32 * at..][..32], &want.dpres[layer]);
                let mark = layer * 2 * gpu::TRAIN_ROWS;
                check(
                    2,
                    &[f32::from_bits(marks[mark + r])],
                    &[want.inverses[layer]],
                );
                for (j, &active) in want.active[layer].iter().enumerate() {
                    if sign(&marks[mark + gpu::TRAIN_ROWS..], r, j) != active {
                        signs += 1;
                    }
                }
            }
            check(3, &slice(&hidden), &want.hidden);
            check(4, &dlogits[gpu::CLASS_ROW * r..][..97], &want.dlogits);
            check(5, &slice(&draw), &want.draw);
        }
        let worst = spread.map(|(error, size)| error / size.max(1e-12));
        println!(
            "depth {depth} steps {steps}: normals, dpres, inverses, hidden, dlogits, draw {}, {signs} signs differ",
            worst.map(|v| format!("{v:.1e}")).join(", ")
        );
        assert!(worst.iter().all(|&error| error < 1e-4), "{worst:?}");
    }
    Ok(())
}

/// The gradient of the training kernels against plain Rust FP64.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_stack_gradients_match_plain_rust_f64() -> Result<()> {
    let split = Split::new(11);
    for (depth, steps) in [(1u16, 0u32), (1, 9), (2, 9), (16, 0), (16, 40), (64, 0)] {
        let (engine, batch) = backward(depth, steps, &split)?;
        let stack = stack(&engine, depth)?;
        let batches = Batches::new(&stack.cuda, std::slice::from_ref(&batch))?;
        stack.train(batches.at(0))?;
        stack.update::<true>(batches.at(0), &Scalars::new(1, AdamW::ABMOD32_FAST))?;
        // The gradient was formed before the update moved the weights, so the reference uses
        // the weights of the engine.
        let params: Vec<f64> = engine.params.read()?.into_iter().map(f64::from).collect();
        let want = Plain::new(params).gradient(&batch);
        let got = stack.gradients.read()?;
        let mut worst = 0.0_f64;
        for (name, range) in [("E", 0..gpu::E), ("matrices", gpu::E..got.len())] {
            let (error, size) = spans(&got[range.clone()], &want[range]);
            worst = worst.max(error / size);
            println!(
                "depth {depth} steps {steps} {name}: error {:.1e}",
                error / size
            );
        }
        assert!(worst < 1e-4, "{worst}");
    }
    Ok(())
}

/// Training in plain Rust FP64 beside the GPU from the same weights.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_stack_updates_match_plain_rust_f64() -> Result<()> {
    let split = Split::new(11);
    for (depth, steps) in [(1u16, 12u32), (2, 12), (16, 12)] {
        let arm = Arm::Abmod32Stack(depth.try_into()?);
        let initial = crate::data::initial(11, 32, usize::from(depth));
        let stack = Stack::new(Cuda::new()?, arm.stack_scale(), &initial)?;
        let mut plain: Vec<f64> = initial.iter().map(|&v| f64::from(v)).collect();
        let mut adam = Adam::new(plain.len());
        let mut sampler = Sampler::new(11);
        for step in 1..=steps {
            let batch: Vec<_> = sampler.next().iter().map(|&i| split.train[i]).collect();
            let batches = Batches::new(&stack.cuda, std::slice::from_ref(&batch))?;
            stack.train(batches.at(0))?;
            stack.update::<false>(batches.at(0), &Scalars::new(step, AdamW::ABMOD32_FAST))?;
            let gradient = Plain::new(plain.clone()).gradient(&batch);
            adam.update(&mut plain, &gradient, step, 0.1, 0.0001);
            let got = stack.params.read()?;
            let (error, size) = spans(&got, &plain);
            let squares: f64 = got
                .iter()
                .zip(&plain)
                .map(|(g, w)| (f64::from(*g) - w).powi(2))
                .sum();
            let rms = (squares / plain.len() as f64).sqrt();
            println!(
                "depth {depth} step {step}: largest error {:.1e} of the largest value, rms {rms:.1e}",
                error / size
            );
            assert!(error / size < 1e-3 && rms < 1e-5);
        }
    }
    Ok(())
}
