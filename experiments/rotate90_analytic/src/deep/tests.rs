//! The stack kernels against the single-model engine, bit for bit.
mod finish;
mod run;
mod stress;
mod train;

use super::*;
use crate::data::{HALF, Row, Sampler, Split};
use crate::{AdamW, Arm, engine::Engine};

/// A stack of a depth after `steps` updates by the single-model engine.
fn trained(depth: u16, steps: u32, split: &Split) -> Result<Engine> {
    let arm = Arm::Abmod32Stack(depth.try_into()?);
    let mut sampler = Sampler::new(11);
    let mut engine = Engine::new(arm, 11)?;
    for step in 1..=steps {
        let batch: Vec<_> = sampler.next().iter().map(|&i| split.train[i]).collect();
        engine.forward(&batch)?;
        engine.backward(batch.len())?;
        engine.update(step, AdamW::ABMOD32_FAST)?;
    }
    Ok(engine)
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_stack_scores_match_the_single_model_engine() -> Result<()> {
    let split = Split::new(11);
    for depth in [1u16, 2, 5, 16, 64] {
        for steps in [0u32, 30] {
            if depth == 64 && steps > 0 {
                continue;
            }
            let mut engine = trained(depth, steps, &split)?;
            let rows = [&split.heldout[..], &split.train[..700], &split.train[..33]];
            for rows in rows {
                let mut scorer = Scorer::new(
                    &engine.cuda,
                    usize::from(depth),
                    Arm::Abmod32Stack(depth.try_into()?).stack_scale(),
                )?;
                let (correct, loss) = scorer.score(&engine.cuda, &engine.params, rows)?;
                let mut expected = Vec::new();
                let mut hits = 0;
                for batch in rows.chunks(BATCH) {
                    engine.forward(batch)?;
                    let (losses, batch_hits) = engine.row_results(batch.len())?;
                    expected.extend(losses);
                    hits += batch_hits.iter().sum::<u32>() as usize;
                }
                let got = scorer.losses.part(..rows.len()).unwrap().read()?;
                for (row, (&got, &want)) in got.iter().zip(&expected).enumerate() {
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "depth {depth} steps {steps} row {row}: {got} {want}"
                    );
                }
                let (reference, reference_loss) = engine.score_in_batches(rows)?;
                assert_eq!(correct, hits);
                assert_eq!(correct, reference);
                assert_eq!(loss.to_bits(), reference_loss.to_bits());
            }
            println!("depth {depth} steps {steps}: {HALF} rows agree");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA CUDA; prints timings"]
fn gpu_stack_score_time() -> Result<()> {
    let split = Split::new(11);
    for depth in [1u16, 16, 64, 128, 256] {
        let arm = Arm::Abmod32Stack(depth.try_into()?);
        let engine = trained(depth, 0, &split)?;
        let mut scorer = Scorer::new(&engine.cuda, usize::from(depth), arm.stack_scale())?;
        scorer.score(&engine.cuda, &engine.params, &split.heldout)?;
        let start = engine.cuda.timed_event()?;
        let stop = engine.cuda.timed_event()?;
        start.record()?;
        for _ in 0..20 {
            unsafe {
                scorer.kernels.class_table(
                    Grid::new(1, 97),
                    scorer.classes.ptr(),
                    engine.params.ptr(),
                )?;
                scorer.kernels.score(
                    Grid::new(HALF.div_ceil(32) as u32, 32),
                    scorer.losses.ptr(),
                    scorer.hits.ptr(),
                    engine.params.ptr(),
                    scorer.classes.ptr(),
                    scorer.tokens.ptr(),
                    HALF as u32,
                    u32::from(depth),
                    arm.stack_scale(),
                )?;
            }
        }
        stop.record()?;
        stop.sync()?;
        let us = 1e6 * stop.duration_since(&start)?.as_secs_f64() / 20.0;
        let fma = HALF as f64 * (f64::from(depth) * 1024.0 + 3104.0);
        println!(
            "depth {depth}: {us:.1} us per score, {:.2} TFMA/s",
            fma / us * 1e-6
        );
    }
    Ok(())
}

/// Launches of one kernel for a profiler: the depth from `DEPTH`, 64 by default.
#[test]
#[ignore = "requires NVIDIA CUDA; for profilers"]
fn gpu_stack_score_profile() -> Result<()> {
    let depth: u16 = std::env::var("DEPTH").ok().map_or(Ok(64), |v| v.parse())?;
    let arm = Arm::Abmod32Stack(depth.try_into()?);
    let split = Split::new(11);
    let engine = trained(depth, 0, &split)?;
    let mut scorer = Scorer::new(&engine.cuda, usize::from(depth), arm.stack_scale())?;
    for _ in 0..4 {
        scorer.score(&engine.cuda, &engine.params, &split.heldout)?;
    }
    Ok(())
}

/// Row losses of a stack in plain Rust FP64, whether the target is the least class that attains
/// the maximum, and how far the two largest scores are apart.
fn plain_rows(depth: u16, params: &[f32], rows: &[Row]) -> Vec<(f64, bool, f64)> {
    let p: Vec<f64> = params.iter().map(|&v| f64::from(v)).collect();
    rows.iter()
        .map(|&row| {
            let z = crate::check::stack::scores(usize::from(depth), &p, row);
            let max = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let best = z.iter().position(|&v| v == max).unwrap();
            let runner = z
                .iter()
                .enumerate()
                .filter(|&(c, _)| c != best)
                .fold(f64::NEG_INFINITY, |acc, (_, &v)| acc.max(v));
            let target = row[2] as usize;
            let loss = max - z[target] + z.iter().map(|v| (v - max).exp()).sum::<f64>().ln();
            (loss, best == target, max - runner)
        })
        .collect()
}

/// The scoring kernel against plain Rust FP64, on initial weights and after training.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_stack_scores_match_plain_rust_f64() -> Result<()> {
    let split = Split::new(11);
    for (depth, steps) in [
        (1u16, 30),
        (2, 30),
        (16, 0),
        (16, 30),
        (64, 0),
        (128, 0),
        (256, 0),
    ] {
        let engine = trained(depth, steps, &split)?;
        let arm = Arm::Abmod32Stack(depth.try_into()?);
        let mut scorer = Scorer::new(&engine.cuda, usize::from(depth), arm.stack_scale())?;
        let rows = &split.heldout[..];
        let (correct, loss) = scorer.score(&engine.cuda, &engine.params, rows)?;
        let got = scorer.losses.part(..rows.len()).unwrap().read()?;
        let expected = plain_rows(depth, &engine.params.read()?, rows);
        let mut worst = 0.0_f64;
        for (&loss, (reference, ..)) in got.iter().zip(&expected) {
            worst = worst.max((f64::from(loss) - reference).abs() / (1.0 + reference.abs()));
        }
        let mean = expected.iter().map(|(loss, ..)| loss).sum::<f64>() / rows.len() as f64;
        let sure = expected
            .iter()
            .filter(|(_, hit, margin)| *hit && *margin > 1e-3)
            .count();
        let close = expected
            .iter()
            .filter(|(.., margin)| *margin <= 1e-3)
            .count();
        println!(
            "depth {depth} steps {steps}: largest relative loss error {worst:.2e}, mean {loss:.6} {mean:.6}, {correct} hits, {sure} certain"
        );
        assert!(worst < 3e-6, "depth {depth}: {worst}");
        assert!((correct as i64 - sure as i64).unsigned_abs() as usize <= close);
        assert!((loss - mean).abs() < 1e-6 * (1.0 + mean.abs()));
    }
    Ok(())
}
