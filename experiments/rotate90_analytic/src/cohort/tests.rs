//! The cohort against the single-model engine and against plain Rust FP64.
mod train;

use super::*;
use crate::data::{Sampler, Split};
use crate::{AdamW, Arm, engine::Engine};

/// Weights of one mask after `steps` updates by the single-model engine, and its score.
fn reference(mask: u16, steps: u32, rows: &[Row]) -> Result<(Vec<f32>, usize, f64)> {
    let arm = Arm::Grid(Placement(mask));
    let split = Split::new(11);
    let mut sampler = Sampler::new(11);
    let mut engine = Engine::new(arm, 11)?;
    for step in 1..=steps {
        let batch: Vec<_> = sampler.next().iter().map(|&i| split.train[i]).collect();
        engine.forward(&batch)?;
        engine.backward(batch.len())?;
        engine.update(step, AdamW::ABMOD32_FAST)?;
    }
    let (correct, loss) = engine.score(rows)?;
    Ok((engine.params.read()?, correct, loss))
}

/// The mean of the row losses, added as `Engine::score` adds them.
fn mean(losses: &[f32]) -> f64 {
    let mut total = 0.0;
    for batch in losses.chunks(crate::data::BATCH) {
        total += batch.iter().map(|&v| f64::from(v)).sum::<f64>();
    }
    total / losses.len() as f64
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_scores_match_the_single_model_engine() -> Result<()> {
    let split = Split::new(11);
    let masks = [0, 1, 2, 4, 8, 12, 16, 32, 64, 128, 256, 31, 27, 448, 511];
    for (steps, rows) in [
        (0, &split.heldout[..]),
        (60, &split.heldout[..]),
        (200, &split.train[..700]),
    ] {
        let placements: Vec<_> = masks.iter().map(|&m| Placement(m)).collect();
        let mut cohort = Cohort::new(&placements)?;
        let mut expected = Vec::new();
        let mut params = Vec::new();
        for &mask in &masks {
            let (weights, correct, loss) = reference(mask, steps, rows)?;
            params.extend(weights);
            expected.push((correct, loss));
        }
        cohort.params.write(&params)?;
        cohort.hits.zero()?;
        let tokens = cohort.cuda.upload(&pack(rows))?;
        cohort.unit()?;
        cohort.score(&tokens, rows.len())?;
        let hits = cohort.hits.read()?;
        let losses = cohort.losses.read()?;
        for (slot, &mask) in masks.iter().enumerate() {
            let got = mean(&losses[slot * PADDED..][..rows.len()]);
            println!(
                "steps {steps} mask {mask}: {} {} loss {got:.9} {:.9}",
                hits[slot], expected[slot].0, expected[slot].1
            );
            assert_eq!(hits[slot] as usize, expected[slot].0);
            assert_eq!(got.to_bits(), expected[slot].1.to_bits());
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA CUDA; prints timings"]
fn gpu_score_time() -> Result<()> {
    let split = Split::new(11);
    for (first, slots) in [(0, 128), (384, 128), (0, 512)] {
        let placements: Vec<_> = (0..slots).map(|m| Placement(first + m as u16)).collect();
        let mut cohort = Cohort::new(&placements)?;
        let initial = crate::data::initial(11, 32, 1);
        let params: Vec<f32> = (0..slots).flat_map(|_| initial.iter().copied()).collect();
        cohort.params.write(&params)?;
        let tokens = cohort.cuda.upload(&pack(&split.heldout))?;
        cohort.unit()?;
        cohort.score(&tokens, HALF)?;
        let start = cohort.cuda.timed_event()?;
        let stop = cohort.cuda.timed_event()?;
        start.record()?;
        for _ in 0..20 {
            cohort.score(&tokens, HALF)?;
        }
        stop.record()?;
        stop.sync()?;
        let us = 1e6 * stop.duration_since(&start)?.as_secs_f64() / 20.0;
        println!(
            "masks {first}..+{slots}: {us:.1} us, {:.3} us per model",
            us / slots as f64
        );
    }
    Ok(())
}

/// Row losses of a mask in plain Rust FP64, whether the target is the least class that
/// attains the maximum, and how far the two largest scores are apart.
fn plain_rows(mask: u16, params: &[f32], rows: &[Row]) -> Vec<(f64, bool, f64)> {
    let p: Vec<f64> = params.iter().map(|&v| f64::from(v)).collect();
    rows.iter()
        .map(|row| {
            let z = crate::check::grid_scores(Placement(mask), &p, row);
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
fn gpu_scores_match_plain_rust_f64() -> Result<()> {
    let split = Split::new(11);
    let masks = [0, 1, 2, 4, 8, 12, 16, 32, 64, 128, 256, 31, 27, 448, 511];
    for (steps, rows) in [(0, &split.heldout[..]), (60, &split.heldout[..])] {
        let placements: Vec<_> = masks.iter().map(|&m| Placement(m)).collect();
        let mut cohort = Cohort::new(&placements)?;
        let params: Vec<f32> = masks
            .iter()
            .map(|&mask| Ok(reference(mask, steps, rows)?.0))
            .collect::<Result<Vec<_>>>()?
            .concat();
        cohort.params.write(&params)?;
        cohort.hits.zero()?;
        let tokens = cohort.cuda.upload(&pack(rows))?;
        cohort.unit()?;
        cohort.score(&tokens, rows.len())?;
        let hits = cohort.hits.read()?;
        let losses = cohort.losses.read()?;
        for (slot, &mask) in masks.iter().enumerate() {
            let expected = plain_rows(
                mask,
                &params[slot * gpu::PARAMETERS..][..gpu::PARAMETERS],
                rows,
            );
            let got = &losses[slot * PADDED..][..rows.len()];
            let mut worst = 0.0_f64;
            for (&loss, (reference, ..)) in got.iter().zip(&expected) {
                worst = worst.max((f64::from(loss) - reference).abs() / (1.0 + reference.abs()));
            }
            let sure = expected
                .iter()
                .filter(|(_, hit, margin)| *hit && *margin > 1e-3)
                .count();
            let close = expected
                .iter()
                .filter(|(.., margin)| *margin <= 1e-3)
                .count();
            println!(
                "steps {steps} mask {mask}: largest relative loss error {worst:.2e}, {} hits, {} certain",
                hits[slot], sure
            );
            assert!(worst < 5e-6, "mask {mask}: {worst}");
            assert!((hits[slot] as i64 - sure as i64).unsigned_abs() as usize <= close);
        }
    }
    Ok(())
}
