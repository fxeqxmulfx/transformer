//! Stress tests of the cohort's kernels: weights of every magnitude, every size of batch around
//! the warps and the block, masks with every site, hostile states, and the same bits in every run.
use super::train::spans;
use super::*;
use crate::cohort::plain::Plain;
use crate::ops_stress::plain_adamw;
use crate::stress::{Rng, finite, hostile, rows_of, same};

/// Rows of a batch, in four as the update takes them.
const COUNTS: [usize; 12] = [4, 8, 28, 32, 36, 64, 124, 128, 132, 256, 260, 512];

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

fn scaled(mask: u64, e: f32, matrix: f32) -> Vec<f32> {
    let mut weights = crate::data::initial(11 + mask as u32, 32, 1);
    for (i, w) in weights.iter_mut().enumerate() {
        *w *= if i < (P * 32) { e } else { matrix };
    }
    weights
}

/// The rows of E after their norm in FP64, beside the kernel's table of them.
#[test]
#[ignore = "stress; requires NVIDIA CUDA"]
fn gpu_stress_unit() -> Result<()> {
    let masks = [Placement(0); 5];
    let mut cohort = Cohort::new(&masks)?;
    let mut params = Vec::new();
    for slot in 0..masks.len() {
        let mut e = rows_of(32, P);
        e.rotate_left(slot * 32 * 11 % (P * 32));
        e.extend(finite(slot as u64, gpu::PARAMETERS - P * 32));
        params.extend(e);
    }
    cohort.params.write(&params)?;
    cohort.unit()?;
    let unit = cohort.unit.read()?;
    let mut huge = 0;
    for slot in 0..masks.len() {
        for word in 0..P {
            let row = &params[slot * gpu::PARAMETERS + word * 32..][..32];
            let wide: Vec<f64> = row.iter().map(|&v| f64::from(v)).collect();
            let mean = wide.iter().map(|v| v * v).sum::<f64>() / 32.0;
            huge += u32::from(mean.is_finite() && mean * 32.0 > f64::from(f32::MAX));
            let inv = (mean + 1e-5).sqrt().recip();
            for j in 0..32 {
                let want = wide[j] * inv;
                let got = unit[(slot * P + word) * 32 + j];
                if want.is_nan() {
                    assert!(got.is_nan(), "slot {slot} word {word}: {got}");
                } else {
                    assert!(
                        (f64::from(got) - want).abs() <= 1e-6 * want.abs() + 1e-37,
                        "slot {slot} word {word} channel {j}: {got:e}, want {want:e}"
                    );
                }
            }
        }
    }
    assert!(huge > 0);
    println!("unit: FP64, {huge} rows whose squares overflow FP32");
    Ok(())
}

/// Rows and gradients of every size of batch, of weights of every size.
#[test]
#[ignore = "stress; requires NVIDIA CUDA"]
fn gpu_stress_train_and_update() -> Result<()> {
    let huge = Placement::FFN_INPUT | Placement::SKIP | Placement::CLASS | Placement::HIDDEN;
    let pre = huge | Placement::PRE_RELU | Placement::BRANCH;
    let mut worst = [0.0f64; 6];
    let (mut worst_target, mut tiny) = (0.0f64, 0u32);
    let off = Placement::HIDDEN
        | Placement::CLASS
        | Placement::SKIP
        | Placement::NUMERATOR
        | Placement::DENOMINATOR;
    for (e, matrix, sites, without) in [
        (1.0f32, 1.0f32, 0u16, 0u16),
        (1e-4, 1.0, 0, 0),
        (30.0, 0.2, 0, 0),
        (1.0, 4.0, 0, 0),
        (1e20, 1.0, huge, 0),
        (1e30, 1.0, huge, 0),
        (1.0, 1e20, pre, 0),
        (1e20, 1e20, pre, 0),
        (1e10, 1e-9, Placement::LOGITS, off),
    ] {
        let masks: Vec<u16> = (0..512)
            .filter(|mask| mask & sites == sites && mask & without == 0)
            .step_by(if sites == 0 { 5 } else { 1 })
            .collect();
        let placements: Vec<_> = masks.iter().map(|&m| Placement(m)).collect();
        let params: Vec<Vec<f32>> = (0..masks.len())
            .map(|m| scaled(m as u64, e, matrix))
            .collect();
        for (round, &count) in COUNTS.iter().enumerate() {
            if sites != 0 && round % 3 != 0 {
                continue;
            }
            let mut batch = batch_of(count, count as u64);
            // The batch is one for all the masks, and confident for the first of them.
            let first = params[0].iter().map(|&v| f64::from(v)).collect();
            if matrix <= 4.0 && e <= 30.0 {
                confident(&mut batch, &Plain::new(placements[0], first));
            }
            let mut cohort = Cohort::new(&placements)?;
            cohort.params.write(&params.concat())?;
            let batches = Batches::new(&cohort.cuda, std::slice::from_ref(&batch))?;
            let launch = batches.at(0);
            cohort.unit()?;
            cohort.train(launch)?;
            let inputs = cohort.rows.inputs.read()?;
            let hidden = cohort.rows.hidden.read()?;
            let dlogits = cohort.rows.dlogits.read()?;
            let dpre = cohort.rows.dpre.read()?;
            let draw = cohort.rows.draw.read()?;
            cohort.update::<true>(launch, &Scalars::new(1, AdamW::ABMOD32_FAST))?;
            let gradients = cohort.gradients.read()?;
            for (slot, &mask) in masks.iter().enumerate() {
                let p: Vec<f64> = params[slot].iter().map(|&v| f64::from(v)).collect();
                let plain = Plain::new(Placement(mask), p);
                let mut spread = [(0.0f64, 0.0f64); 6];
                let mut take = |i: usize, got: &[f32], want: &[f64]| {
                    let (error, size) = spans(got, want);
                    spread[i] = (spread[i].0.max(error), spread[i].1.max(size));
                };
                for (r, row) in batch.iter().enumerate() {
                    let want = plain.pass(row, count);
                    let at = slot * gpu::TRAIN_ROWS + r;
                    let part = |all: &[f32]| all[32 * at..][..32].to_vec();
                    take(0, &part(&inputs), &want.input);
                    take(1, &part(&hidden), &want.hidden);
                    take(2, &dlogits[gpu::CLASS_ROW * at..][..P], &want.dlogits);
                    take(3, &part(&dpre), &want.dpre);
                    take(4, &part(&draw), &want.draw);
                    // With raw scores, the derivative at the target alone, whose loss may be tiny.
                    let target = row[2] as usize;
                    if mask & Placement::LOGITS == 0 && e <= 30.0 {
                        let want = want.dlogits[target];
                        let got = f64::from(dlogits[gpu::CLASS_ROW * at + target]);
                        let error = (got - want).abs() / (want.abs() + 1e-35);
                        tiny += u32::from(want.abs() * (count as f64) < 1e-8);
                        worst_target = worst_target.max(error);
                        assert!(
                            error < 1e-2,
                            "mask {mask} E {e:e} matrix {matrix:e}, {count} rows, row {r}: target {got:e}, want {want:e}"
                        );
                    }
                }
                let gradient = &gradients[slot * gpu::PARAMETERS..][..gpu::PARAMETERS];
                let gradient_want = plain.gradient(&batch);
                for range in [0..P * 32, P * 32..gpu::PARAMETERS] {
                    take(5, &gradient[range.clone()], &gradient_want[range]);
                }
                for (i, (error, size)) in spread.into_iter().enumerate() {
                    let error = error / size.max(1e-300);
                    worst[i] = worst[i].max(error);
                    assert!(
                        error < 1e-4,
                        "mask {mask} E {e:e} matrix {matrix:e}, {count} rows, value {i}: {error:.1e}"
                    );
                }
            }
        }
    }
    assert!(tiny > 0);
    println!("target: worst error {worst_target:.1e}, {tiny} rows with a share under 1e-8");
    println!(
        "train, update: worst of input, hidden, dlogits, dpre, draw, gradient {}",
        worst.map(|v| format!("{v:.1e}")).join(", ")
    );
    Ok(())
}

/// Losses and right answers of rows of every magnitude.
#[test]
#[ignore = "stress; requires NVIDIA CUDA"]
fn gpu_stress_scores() -> Result<()> {
    let split = Split::new(11);
    let masks: Vec<u16> = (0..512).step_by(7).collect();
    let placements: Vec<_> = masks.iter().map(|&m| Placement(m)).collect();
    let mut worst = 0.0f64;
    for (e, matrix) in [(1.0f32, 1.0f32), (1e-4, 1.0), (10.0, 0.3), (1.0, 3.0)] {
        for rows in [1usize, 31, 32, 33, 700, HALF] {
            let rows = &split.heldout[..rows];
            let params: Vec<f32> = (0..masks.len())
                .flat_map(|m| scaled(m as u64, e, matrix))
                .collect();
            let mut cohort = Cohort::new(&placements)?;
            cohort.params.write(&params)?;
            cohort.hits.zero()?;
            let tokens = cohort.cuda.upload(&pack(rows))?;
            cohort.unit()?;
            cohort.score(&cohort.live, &tokens, rows.len())?;
            let (hits, losses) = (cohort.hits.read()?, cohort.losses.read()?);
            for (slot, &mask) in masks.iter().enumerate() {
                let expected = plain_rows(
                    mask,
                    &params[slot * gpu::PARAMETERS..][..gpu::PARAMETERS],
                    rows,
                );
                let got = &losses[slot * PADDED..][..rows.len()];
                for (&loss, (want, ..)) in got.iter().zip(&expected) {
                    let error = (f64::from(loss) - want).abs() / (1.0 + want.abs());
                    worst = worst.max(error);
                    assert!(error < 1e-4, "mask {mask}, E {e}: {loss} {want}");
                }
                let sure = expected
                    .iter()
                    .filter(|(_, hit, gap)| *hit && *gap > 1e-3)
                    .count();
                let close = expected.iter().filter(|(.., gap)| *gap <= 1e-3).count();
                assert!(
                    (hits[slot] as i64 - sure as i64).unsigned_abs() as usize <= close,
                    "mask {mask}"
                );
            }
        }
    }
    println!("score: worst error of a loss {worst:.1e}");
    Ok(())
}

/// The update of hostile states is the one of AdamW, in bits, from the gradient that it took.
#[test]
#[ignore = "stress; requires NVIDIA CUDA"]
fn gpu_stress_updates() -> Result<()> {
    let masks: Vec<u16> = (0..512).step_by(37).collect();
    let placements: Vec<_> = masks.iter().map(|&m| Placement(m)).collect();
    for (step, count) in [(1u32, 4usize), (3, 260), (200, 512)] {
        let total = masks.len() * gpu::PARAMETERS;
        let params: Vec<f32> = (0..masks.len())
            .flat_map(|m| scaled(m as u64, 1.0, 1.0))
            .collect();
        let mut cohort = Cohort::new(&placements)?;
        let moments = hostile(step.into(), total);
        let variances: Vec<f32> = hostile(u64::from(step) + 1, total)
            .iter()
            .map(|v| v.abs())
            .collect();
        cohort.params.write(&params)?;
        cohort.moments.write(&moments)?;
        cohort.variances.write(&variances)?;
        let batch = batch_of(count, 3);
        let batches = Batches::new(&cohort.cuda, std::slice::from_ref(&batch))?;
        cohort.unit()?;
        cohort.train(batches.at(0))?;
        let scalars = Scalars::new(step, AdamW::ABMOD32_FAST);
        cohort.update::<true>(batches.at(0), &scalars)?;
        let gradients = cohort.gradients.read()?;
        let got = [
            cohort.params.read()?,
            cohort.moments.read()?,
            cohort.variances.read()?,
        ];
        for i in 0..total {
            let want = plain_adamw(
                params[i],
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
                    "step {step}, {which} at {i}: {:e}, want {want:e}",
                    got[which][i]
                );
            }
        }
    }
    println!("update: the same bits on hostile states");
    Ok(())
}

/// The same bits in every run, and beside other masks as alone.
#[test]
#[ignore = "stress; requires NVIDIA CUDA"]
fn gpu_stress_the_same_bits_in_every_run() -> Result<()> {
    let masks: Vec<u16> = (0..512).step_by(5).collect();
    for count in [48usize, 260, 512] {
        let batch = batch_of(count, 7);
        let run = |masks: &[u16]| -> Result<Vec<u32>> {
            let placements: Vec<_> = masks.iter().map(|&m| Placement(m)).collect();
            let mut cohort = Cohort::new(&placements)?;
            let params: Vec<f32> = masks.iter().flat_map(|_| scaled(0, 1.0, 1.0)).collect();
            cohort.params.write(&params)?;
            let batches = Batches::new(&cohort.cuda, std::slice::from_ref(&batch))?;
            for step in 1..=3 {
                cohort.unit()?;
                cohort.train(batches.at(0))?;
                cohort.update::<false>(batches.at(0), &Scalars::new(step, AdamW::ABMOD32_FAST))?;
            }
            Ok(cohort.params.read()?.iter().map(|v| v.to_bits()).collect())
        };
        let first = run(&masks)?;
        for _ in 0..4 {
            assert!(run(&masks)? == first, "{count} rows");
        }
        for slot in [0, masks.len() / 2, masks.len() - 1] {
            let alone = run(&masks[slot..=slot])?;
            assert!(
                alone == first[slot * gpu::PARAMETERS..][..gpu::PARAMETERS],
                "slot {slot}, {count} rows"
            );
        }
    }
    println!("the same bits in every run and beside others");
    Ok(())
}

/// `finish` on random counts and losses, with ones that are not finite in any place.
#[test]
#[ignore = "stress; requires NVIDIA CUDA"]
fn gpu_stress_finish() -> Result<()> {
    const SLOTS: usize = 24;
    let full = HALF as u32;
    let mut rng = Rng(4);
    for round in 0..12 {
        let mut cohort = Cohort::new(&[Placement(0); SLOTS])?;
        let live: Vec<u32> = (0..SLOTS)
            .map(|_| {
                if rng.next().is_multiple_of(5) {
                    gpu::DONE
                } else {
                    0
                }
            })
            .collect();
        cohort.live.write(&live)?;
        cohort.best.zero()?;
        cohort.hits.zero()?;
        let mut done: Vec<bool> = live.iter().map(|l| *l != 0).collect();
        let mut peak: Vec<Option<u32>> = vec![None; SLOTS];
        let mut best: Vec<Vec<f32>> = vec![Vec::new(); SLOTS];
        let mut logs: Vec<Vec<(u32, f64)>> = vec![Vec::new(); SLOTS];
        for column in 0..4u32 {
            let mut losses = Vec::new();
            let mut hits = Vec::new();
            for _ in 0..SLOTS {
                let mut rows: Vec<f32> = (0..HALF)
                    .map(|_| f32::from_bits((rng.next() as u32 & 0x3fff_ffff) | 0x2000_0000))
                    .collect();
                if rng.next().is_multiple_of(6) {
                    let at = rng.next() as usize % HALF;
                    rows[at] =
                        [f32::NAN, f32::INFINITY, f32::NEG_INFINITY][rng.next() as usize % 3];
                }
                rows.resize(PADDED, f32::NAN);
                losses.extend(rows);
                hits.push(match rng.next() % 5 {
                    0 => full,
                    1 => 0,
                    _ => (rng.next() % u64::from(full)) as u32,
                });
            }
            let params = finite(round * 10 + u64::from(column), SLOTS * gpu::PARAMETERS);
            cohort.losses.write(&losses)?;
            cohort.params.write(&params)?;
            cohort.hits.write(&hits)?;
            cohort.finish(HALF, column)?;
            for slot in 0..SLOTS {
                if done[slot] {
                    continue;
                }
                let rows = &losses[slot * PADDED..][..HALF];
                let total: f64 = rows.chunks(crate::data::BATCH).fold(0.0, |all, part| {
                    all + part.iter().map(|&v| f64::from(v)).sum::<f64>()
                });
                logs[slot].push((hits[slot], total));
                if peak[slot].is_none_or(|p| hits[slot] > p) {
                    peak[slot] = Some(hits[slot]);
                    best[slot] = params[slot * gpu::PARAMETERS..][..gpu::PARAMETERS].to_vec();
                }
                done[slot] = !total.is_finite() || hits[slot] == full;
            }
        }
        let (totals, counts) = (cohort.totals.read()?, cohort.counts.read()?);
        let (after, live) = (cohort.best.read()?, cohort.live.read()?);
        for slot in 0..SLOTS {
            for (column, &(count, total)) in logs[slot].iter().enumerate() {
                let at = slot * CHUNK as usize + column;
                assert_eq!(counts[at], count, "round {round} slot {slot}");
                assert!(
                    totals[at].to_bits() == total.to_bits()
                        || (totals[at].is_nan() && total.is_nan()),
                    "round {round} slot {slot}: {} {total}",
                    totals[at]
                );
            }
            assert_eq!(
                live[slot] & gpu::DONE != 0,
                done[slot],
                "round {round} slot {slot}"
            );
            if !best[slot].is_empty() {
                let got = &after[slot * gpu::PARAMETERS..][..gpu::PARAMETERS];
                assert!(
                    got.iter().zip(&best[slot]).all(|(a, b)| same(*a, *b)),
                    "round {round} slot {slot}"
                );
            }
        }
    }
    println!("finish: random columns, the same bits");
    Ok(())
}

/// Every kernel once, with rows and scores whose squares overflow FP32, for the sanitizers.
#[test]
#[ignore = "requires NVIDIA CUDA; for the sanitizers"]
fn gpu_sanitizer_workload() -> Result<()> {
    let split = Split::new(11);
    let huge = Placement::FFN_INPUT | Placement::SKIP | Placement::CLASS | Placement::HIDDEN;
    let sets = [
        (1.0f32, 1.0f32, vec![0u16, 511, 27, 448]),
        (1e20, 1.0, vec![huge, 511, huge | Placement::PRE_RELU]),
        (
            1e10,
            1e-9,
            vec![Placement::LOGITS, Placement::LOGITS | Placement::BRANCH],
        ),
    ];
    for (e, matrix, masks) in sets {
        for count in [48usize, 260, 512] {
            let placements: Vec<_> = masks.iter().map(|&m| Placement(m)).collect();
            let params: Vec<f32> = masks.iter().flat_map(|_| scaled(0, e, matrix)).collect();
            let mut cohort = Cohort::new(&placements)?;
            cohort.params.write(&params)?;
            cohort.hits.zero()?;
            cohort.best.zero()?;
            let batch = batch_of(count, 7);
            let batches = Batches::new(&cohort.cuda, std::slice::from_ref(&batch))?;
            let scalars = Scalars::new(1, AdamW::ABMOD32_FAST);
            let rows = &split.heldout[..700];
            let tokens = cohort.cuda.upload(&pack(rows))?;
            cohort.unit()?;
            cohort.score(&cohort.live, &tokens, rows.len())?;
            cohort.train(batches.at(0))?;
            cohort.update::<true>(batches.at(0), &scalars)?;
            cohort.unit()?;
            cohort.train(batches.at(0))?;
            cohort.update::<false>(batches.at(0), &scalars)?;
            cohort.finish(HALF, 0)?;
            assert_eq!(cohort.params.read()?.len(), params.len());
        }
    }
    Ok(())
}
