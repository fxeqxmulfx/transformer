//! Stress tests of the deep stack's kernels: weights of every magnitude, depths, every size of
//! batch around the warps and the block, hostile states, and the same bits in every run.
use super::train::{differ, spans};
use super::*;
use crate::batch::{Batches, Scalars};
use crate::data::P;
use crate::deep::model::CHUNK;
use crate::deep::plain::Plain;
use crate::ops_stress::plain_adamw;
use crate::stress::{Rng, hostile, rows_of, same};

/// Rows of a batch, in sixteens as the update takes them.
const COUNTS: [usize; 8] = [16, 32, 48, 112, 128, 272, 496, 512];

fn batch_of(count: usize, seed: u64) -> Vec<Row> {
    let split = Split::new(11);
    let mut rng = Rng(seed);
    (0..count)
        .map(|_| split.train[(rng.next() % split.train.len() as u64) as usize])
        .collect()
}

/// Every other row with the class of its largest score for a target, so that its loss is small.
fn confident(rows: &mut [Row], plain: &Plain) {
    let row = |row: &Row| plain.pass(row, 1).dlogits;
    for r in rows.iter_mut().step_by(2) {
        let mut shares = row(r);
        // A derivative at the target is minus the share of the others; the rest are the shares.
        shares[r[2] as usize] += 1.0;
        let best = (0..P)
            .max_by(|&a, &b| shares[a].total_cmp(&shares[b]))
            .unwrap();
        r[2] = best as u32;
    }
}

fn scaled(depth: usize, seed: u32, e: f32, matrix: f32) -> Vec<f32> {
    let mut weights = crate::data::initial(seed, 32, depth);
    for (i, w) in weights.iter_mut().enumerate() {
        *w *= if i < gpu::E { e } else { matrix };
    }
    weights
}

fn stack_of(depth: usize, weights: &[f32]) -> Result<Stack> {
    let arm = Arm::Abmod32Stack((depth as u16).try_into()?);
    Stack::new(Cuda::new()?, arm.stack_scale(), weights)
}

/// The table of E by channel and class has the bits of E, hostile rows included.
#[test]
#[ignore = "stress; requires NVIDIA CUDA"]
fn gpu_stress_class_table() -> Result<()> {
    let cuda = Cuda::new()?;
    let kernels = gpu::Kernels::load(&cuda)?;
    for rotate in 0..4 {
        let mut e = rows_of(32, P);
        e.rotate_left(rotate * 32 * 11 % (P * 32));
        let params = cuda.upload(&e)?;
        let mut classes: kernite_cuda::Buffer<f32> = cuda.alloc(gpu::CLASS_STRIDE * gpu::W)?;
        classes.zero()?;
        unsafe { kernels.class_table(Grid::new(1, 97), classes.ptr(), params.ptr())? };
        let table = classes.read()?;
        for word in 0..P {
            for j in 0..32 {
                let (want, got) = (e[word * 32 + j], table[gpu::CLASS_STRIDE * j + word]);
                assert!(
                    same(got, want),
                    "rotation {rotate} word {word} channel {j}: {got:e}"
                );
            }
        }
    }
    println!("class_table: the bits of E");
    Ok(())
}

/// Rows and gradients of every batch, depth and scale.
#[test]
#[ignore = "stress; requires NVIDIA CUDA"]
fn gpu_stress_train_and_update() -> Result<()> {
    let mut worst = [0.0f64; 3];
    let (mut worst_target, mut tiny) = (0.0f64, 0u32);
    for (depth, e, matrix) in [
        (1usize, 1.0f32, 1.0f32),
        (2, 1e-4, 1.0),
        (1, 4.0, 1.0),
        (1, 7.0, 1.0),
        (2, 9.0, 1.0),
        (3, 1.0, 4.0),
        (2, 30.0, 0.2),
        (2, 1e20, 1.0),
        (3, 1e30, 1.0),
        (2, 1.0, 1e20),
        (1, 1e20, 1e20),
    ] {
        for (round, &count) in COUNTS.iter().enumerate() {
            if depth > 1 && round % 2 != depth % 2 {
                continue;
            }
            let mut batch = batch_of(count, count as u64);
            let weights = scaled(depth, 11 + round as u32, e, matrix);
            if matrix <= 4.0 && e <= 30.0 {
                let plain = Plain::new(weights.iter().map(|&v| f64::from(v)).collect());
                confident(&mut batch, &plain);
            }
            let stack = stack_of(depth, &weights)?;
            let batches = Batches::new(&stack.cuda, std::slice::from_ref(&batch))?;
            stack.train(batches.at(0))?;
            let hidden = stack.rows.hidden.read()?;
            let draw = stack.rows.draw.read()?;
            let dlogits = stack.rows.dlogits.read()?;
            let plain = Plain::new(weights.iter().map(|&v| f64::from(v)).collect());
            let mut spread = [(0.0f64, 0.0f64); 3];
            let mut take = |i: usize, got: &[f32], want: &[f64]| {
                let (error, size) = spans(got, want);
                spread[i] = (spread[i].0.max(error), spread[i].1.max(size));
            };
            for (r, row) in batch.iter().enumerate() {
                let want = plain.pass(row, count);
                take(0, &hidden[32 * r..][..32], &want.hidden);
                take(1, &draw[32 * r..][..32], &want.draw);
                let target = row[2] as usize;
                if e <= 30.0 {
                    let want = want.dlogits[target];
                    let got = f64::from(dlogits[gpu::CLASS_ROW * r + target]);
                    let error = (got - want).abs() / (want.abs() + 1e-35);
                    tiny += u32::from(want.abs() * (count as f64) < 1e-8);
                    worst_target = worst_target.max(error);
                    assert!(
                        error < 1e-2,
                        "depth {depth} E {e:e}, {count} rows, row {r}: target {got:e}, want {want:e}"
                    );
                }
            }
            stack.update::<true>(batches.at(0), &Scalars::new(1, AdamW::ABMOD32_FAST))?;
            let got = stack.gradients.read()?;
            let want = plain.gradient(&batch);
            for range in [0..gpu::E, gpu::E..got.len()] {
                take(2, &got[range.clone()], &want[range]);
            }
            for (i, (error, size)) in spread.into_iter().enumerate() {
                let error = error / size.max(1e-300);
                worst[i] = worst[i].max(error);
                assert!(
                    error < 1e-4,
                    "depth {depth} E {e:e} matrix {matrix:e}, {count} rows, value {i}: {error:.1e}"
                );
            }
        }
    }
    assert!(tiny > 0);
    println!("target: worst error {worst_target:.1e}, {tiny} rows with a share under 1e-8");
    println!(
        "train, update: worst of hidden, draw, gradient {}",
        worst.map(|v| format!("{v:.1e}")).join(", ")
    );
    Ok(())
}

/// Losses and right answers of every magnitude.
#[test]
#[ignore = "stress; requires NVIDIA CUDA"]
fn gpu_stress_scores() -> Result<()> {
    let split = Split::new(11);
    let mut worst = 0.0f64;
    for (depth, e, matrix) in [
        (1usize, 1.0f32, 1.0f32),
        (2, 1e-4, 1.0),
        (3, 10.0, 0.3),
        (2, 1e20, 1.0),
    ] {
        let weights = scaled(depth, 17, e, matrix);
        for rows in [1usize, 31, 33, 700, HALF] {
            let rows = &split.heldout[..rows];
            let cuda = Cuda::new()?;
            let arm = Arm::Abmod32Stack((depth as u16).try_into()?);
            let params = cuda.upload(&weights)?;
            let mut scorer = Scorer::new(&cuda, depth, arm.stack_scale())?;
            let (correct, _) = scorer.score(&cuda, &params, rows)?;
            let got = scorer.losses.part(..rows.len()).unwrap().read()?;
            let expected = plain_rows(depth as u16, &weights, rows);
            for (&loss, (want, ..)) in got.iter().zip(&expected) {
                // A loss is off by what a score of FP32 is, and the scores are about as large as E.
                let size = 1.0 + want.abs() + f64::from(e.max(1.0)) * 0.2;
                let error = (f64::from(loss) - want).abs() / size;
                worst = worst.max(error);
                assert!(error < 2e-5, "depth {depth} E {e}: {loss} {want}");
            }
            let sure = expected
                .iter()
                .filter(|(_, hit, gap)| *hit && *gap > 1e-3)
                .count();
            let close = expected.iter().filter(|(.., gap)| *gap <= 1e-3).count();
            assert!(
                (correct as i64 - sure as i64).unsigned_abs() as usize <= close,
                "depth {depth} E {e}"
            );
        }
    }
    println!("score: worst error of a loss {worst:.1e}");
    Ok(())
}

/// The update of hostile states is the one of AdamW, in bits.
#[test]
#[ignore = "stress; requires NVIDIA CUDA"]
fn gpu_stress_updates() -> Result<()> {
    for (depth, step, count) in [(1usize, 1u32, 16usize), (3, 3, 272), (2, 200, 512)] {
        let weights = scaled(depth, 11, 1.0, 1.0);
        let total = weights.len();
        let mut stack = stack_of(depth, &weights)?;
        let moments = hostile(step.into(), total);
        let variances: Vec<f32> = hostile(u64::from(step) + 1, total)
            .iter()
            .map(|v| v.abs())
            .collect();
        stack.moments.write(&moments)?;
        stack.variances.write(&variances)?;
        let batch = batch_of(count, 3);
        let batches = Batches::new(&stack.cuda, std::slice::from_ref(&batch))?;
        stack.train(batches.at(0))?;
        let scalars = Scalars::new(step, AdamW::ABMOD32_FAST);
        stack.update::<true>(batches.at(0), &scalars)?;
        let gradients = stack.gradients.read()?;
        let got = [
            stack.params.read()?,
            stack.moments.read()?,
            stack.variances.read()?,
        ];
        for i in 0..total {
            let want = plain_adamw(
                weights[i],
                moments[i],
                variances[i],
                gradients[i],
                scalars.rate,
                scalars.decay,
                scalars.bc1,
                scalars.bc2root,
            );
            for (which, want) in want.into_iter().enumerate() {
                assert!(
                    same(got[which][i], want),
                    "depth {depth} step {step}, {which} at {i}: {:e}, want {want:e}",
                    got[which][i]
                );
            }
        }
    }
    println!("update: the same bits on hostile states");
    Ok(())
}

/// The same bits in every run.
#[test]
#[ignore = "stress; requires NVIDIA CUDA"]
fn gpu_stress_the_same_bits_in_every_run() -> Result<()> {
    for (depth, count) in [(1usize, 48usize), (3, 272), (16, 512)] {
        let batch = batch_of(count, 7);
        let run = || -> Result<Vec<f32>> {
            let stack = stack_of(depth, &scaled(depth, 11, 1.0, 1.0))?;
            let batches = Batches::new(&stack.cuda, std::slice::from_ref(&batch))?;
            for step in 1..=3 {
                stack.train(batches.at(0))?;
                stack.update::<false>(batches.at(0), &Scalars::new(step, AdamW::ABMOD32_FAST))?;
            }
            Ok(stack.params.read()?)
        };
        let first = run()?;
        for _ in 0..6 {
            differ(&format!("depth {depth}, {count} rows"), &run()?, &first);
        }
    }
    println!("the same bits in every run");
    Ok(())
}

/// `finish` on random losses, with ones that are not finite in any place.
#[test]
#[ignore = "stress; requires NVIDIA CUDA"]
fn gpu_stress_finish() -> Result<()> {
    let mut rng = Rng(5);
    let mut stack = stack_of(2, &scaled(2, 11, 1.0, 1.0))?;
    for round in 0..200u32 {
        let mut losses: Vec<f32> = (0..HALF)
            .map(|_| f32::from_bits((rng.next() as u32 & 0x3fff_ffff) | 0x2000_0000))
            .collect();
        if rng.next().is_multiple_of(5) {
            let at = rng.next() as usize % HALF;
            losses[at] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY][rng.next() as usize % 3];
        }
        let count = if round % 3 == 0 {
            4 * (1 + rng.next() as usize % (HALF / 4))
        } else {
            HALF
        };
        let right = match rng.next() % 4 {
            0 => count as u32,
            1 => 0,
            _ => (rng.next() % HALF as u64) as u32,
        };
        stack.losses.part_mut(..HALF).unwrap().write(&losses)?;
        stack.hits.write(&[right])?;
        stack.done.zero()?;
        let column = round % CHUNK;
        stack.finish(count, column)?;
        let (counts, totals) = stack.log(column as usize + 1)?;
        let total: f64 = losses[..count].chunks(512).fold(0.0, |all, part| {
            all + part.iter().map(|&v| f64::from(v)).fold(0.0, |a, b| a + b)
        });
        assert_eq!(counts[column as usize], right, "round {round}");
        let got = totals[column as usize];
        assert!(
            got.to_bits() == total.to_bits() || (got.is_nan() && total.is_nan()),
            "round {round}: {got} {total}"
        );
        let done = !total.is_finite() || right == count as u32;
        assert_eq!(stack.done.read()?[0] != 0, done, "round {round}");
    }
    println!("finish: random columns, the same bits");
    Ok(())
}

/// Every kernel once, with rows whose squares overflow FP32, for the sanitizers.
#[test]
#[ignore = "requires NVIDIA CUDA; for the sanitizers"]
fn gpu_sanitizer_workload() -> Result<()> {
    let split = Split::new(11);
    for (depth, e) in [(2usize, 1.0f32), (2, 1e20)] {
        for count in [48usize, 272, 512] {
            let weights = scaled(depth, 11, e, 1.0);
            let stack = stack_of(depth, &weights)?;
            let batch = batch_of(count, 7);
            let batches = Batches::new(&stack.cuda, std::slice::from_ref(&batch))?;
            let scalars = Scalars::new(1, AdamW::ABMOD32_FAST);
            stack.train(batches.at(0))?;
            stack.update::<true>(batches.at(0), &scalars)?;
            stack.train(batches.at(0))?;
            stack.update::<false>(batches.at(0), &scalars)?;
            let heldout = stack.cuda.upload(&crate::batch::pack(&split.heldout))?;
            stack.score(&heldout, HALF)?;
            stack.finish(HALF, 0)?;
            assert_eq!(stack.params.read()?.len(), weights.len());
        }
    }
    Ok(())
}
