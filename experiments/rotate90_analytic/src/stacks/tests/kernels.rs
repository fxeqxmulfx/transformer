//! Every kernel of `program` against its plain Rust function. `gate` is in `activations::tests`;
//! `train` and `score` of the square layout also have tests beside the FP64 stack in `tests`.
use super::{MASKS, PARTIALS, probe_scores, relative, rows, schedule_of, stacks_of};
use crate::batch::Scalars;
use crate::data::{HALF, P, Row};
use crate::stacks::plain::{Gradient, Plain, Rng, W};
use crate::stacks::plain_projected::Projected;
use crate::stacks::reference::{self, Adamw, Finish};
use crate::stacks::{AdamWPlan, CHUNK, Layout, Schedule, Stacks, Update, gpu};
use crate::sweep::Placement;
use crate::{AdamW, Result};
use kernite_cuda::{Cuda, bf16};

/// Masks of the projected layout: every site alone, none, all, and the masks of the sweeps.
fn projected_masks() -> Vec<u16> {
    let mut masks: Vec<u16> = (0..10).map(|bit| 1 << bit).collect();
    masks.extend(Placement::PROJECTED_BRANCH_MASKS);
    masks.extend([0, 341, 511, 682, Placement::PROJECTED_COUNT - 1]);
    masks
}

/// The constants that the kernels take for update `step` of a schedule of `cap`.
pub(super) fn constants(optimizer: AdamW, step: u32, cap: u32, decay: f32) -> Adamw {
    let plan = AdamWPlan::FAST;
    let scalars = Scalars::with_plan(step, cap, optimizer, plan);
    Adamw {
        rate: scalars.rate,
        decay,
        bc1: scalars.bc1,
        root: scalars.bc2root,
        first_mix: (1.0 - plan.beta1) as f32,
        beta2: plan.beta2 as f32,
        second_mix: (1.0 - plan.beta2) as f32,
        epsilon: plan.epsilon,
    }
}

/// Floats in `[-scale, scale)`.
fn random(rng: &mut Rng, count: usize, scale: f32) -> Vec<f32> {
    (0..count)
        .map(|_| ((rng.next() >> 40) as f32 / 8_388_608.0 - 1.0) * scale)
        .collect()
}

/// Values in the range that moments and variances of a trained mask have.
fn random_moments(rng: &mut Rng, count: usize) -> (Vec<f32>, Vec<f32>) {
    let moments = random(rng, count, 1e-3);
    let variances = random(rng, count, 1e-3).iter().map(|v| v * v).collect();
    (moments, variances)
}

/// How far a FP32 result is from the FP64 one, per unit in the last place of BF16.
fn bf16_ulps(got: u32, want: (f64, f64)) -> f64 {
    let ulps = |half: u16, want: f64| {
        let exact = bf16::from_f32(want as f32);
        (i32::from(half) - i32::from(exact.to_bits())).unsigned_abs()
    };
    f64::from(ulps(got as u16, want.0).max(ulps((got >> 16) as u16, want.1)))
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_tables_weights_and_tiles_match_plain_rust() -> Result<()> {
    const DEPTH: usize = 2;
    let (stacks, weights) = stacks_of(&MASKS, DEPTH)?;
    let (tables, keys) = (stacks.tables.read()?, stacks.keys.read()?);
    let class_tiles = stacks.class_tiles.read()?;
    let fragments = stacks.fragments.read()?;
    let tiles = stacks.matrix_tiles.read()?;
    let (mut worst, mut worst_ulps) = (0.0f64, 0.0f64);
    for (slot, &mask) in MASKS.iter().enumerate() {
        let want = reference::tables(&weights[slot][..P * W], Placement(mask));
        let operands = &tables[slot * gpu::TABLE..][..gpu::TABLE];
        let classes = &class_tiles[slot * 128 * W..][..128 * W];
        for (got, want) in [(operands, &want.operands), (classes, &want.class_tiles)] {
            worst = worst.max(relative(got, want));
            // A reciprocal root that the GPU approximates is off by a few ulps at most.
            for (got, want) in got.iter().zip(want) {
                let error = (f64::from(*got) - want).abs();
                assert!(
                    error <= 1e-6 * want.abs().max(1e-30),
                    "mask {mask}: {got} {want}"
                );
            }
        }
        let key_words = &keys[slot * gpu::KEY_WORDS..][..gpu::KEY_WORDS];
        for (&got, &want) in key_words.iter().zip(&want.keys) {
            worst_ulps = worst_ulps.max(bf16_ulps(got, want));
        }
        for layer in 0..DEPTH {
            let matrix = &weights[slot][P * W + layer * W * W..][..W * W];
            let at = (slot * DEPTH + layer) * gpu::LAYER_WORDS;
            assert_eq!(
                fragments[at..][..gpu::LAYER_WORDS],
                reference::weights(matrix)
            );
            let at = (slot * DEPTH + layer) * W * W;
            assert_eq!(tiles[at..][..W * W], reference::tiles(matrix));
        }
    }
    assert!(worst_ulps <= 1.0, "{worst_ulps} ulps of BF16");
    println!("tables: relative error {worst:.1e}, keys {worst_ulps} BF16 ulp");
    println!("weights, tiles: the same bits");
    Ok(())
}

/// The projected layouts, each of which has its own instances of the kernels.
pub(super) const PROJECTED: [Layout; 4] = [
    Layout::Projected32,
    Layout::Projected64,
    Layout::Projected128,
    Layout::SwiGlu96,
];

/// The masks with the activations that the layout has.
pub(super) fn masks_in(layout: Layout, masks: &[u16]) -> Vec<u16> {
    if layout != Layout::SwiGlu96 {
        return masks.to_vec();
    }
    let gated = masks.iter().map(|&mask| mask & !Placement::SILU | Placement::SWIGLU);
    let mut gated: Vec<u16> = gated.collect();
    gated.sort_unstable();
    gated.dedup();
    gated
}

/// Stacks of a projected layout with the weights of a seed, and the weights row by row.
pub(super) fn projected_stacks(
    layout: Layout,
    masks: &[u16],
    depth: usize,
) -> Result<(Stacks, Vec<f32>, f64)> {
    let scale = (2.0 * depth as f32).sqrt().recip();
    let weights = layout.canonical_initial(11, depth);
    let packed = layout.pack(&weights);
    let mut stacks = Stacks::new(Cuda::new()?, masks.len(), depth, scale, layout)?;
    assert!(masks.iter().all(|&mask| layout.has(mask)));
    stacks.params.write(&packed.repeat(masks.len()))?;
    let list: Vec<u32> = masks.iter().map(|&mask| u32::from(mask)).collect();
    stacks.begin(&list, &vec![0; masks.len()], &vec![1; masks.len()])?;
    stacks.refresh()?;
    Ok((stacks, weights, f64::from(scale)))
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_tile_fragments_match_plain_rust() -> Result<()> {
    const DEPTH: usize = 2;
    for layout in PROJECTED {
        let masks = masks_in(layout, &projected_masks());
        let (stacks, weights, _) = projected_stacks(layout, &masks, DEPTH)?;
        let packed = layout.pack(&weights);
        assert_eq!(layout.unpack(packed.clone()), weights);
        let want = reference::tile_fragments(&packed[P * W..]);
        let fragments = stacks.fragments.read()?;
        let length = DEPTH * layout.tiles() * gpu::LAYER_WORDS;
        assert_eq!(want.len(), length);
        for slot in 0..masks.len() {
            assert_eq!(fragments[slot * length..][..length], want, "slot {slot}");
        }
    }
    println!("tile_fragments: the same bits");
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_projected_scores_match_plain_rust() -> Result<()> {
    PROJECTED
        .into_iter()
        .try_for_each(|layout| check_projected_scores(layout, &projected_masks()))
}

fn check_projected_scores(layout: Layout, masks: &[u16]) -> Result<()> {
    const DEPTH: usize = 3;
    let masks = &masks_in(layout, masks);
    let (stacks, weights, scale) = projected_stacks(layout, masks, DEPTH)?;
    let (schedule, _) = schedule_of(&stacks.cuda, 48)?;
    stacks.score(&schedule, 0, true)?;
    let (losses, hits) = (stacks.losses.read()?, stacks.hits.read()?);
    let heldout = rows(HALF, 8);
    let mut worst = 0.0f64;
    for (slot, &mask) in masks.iter().enumerate() {
        let plain = Projected::new(Placement(mask), &weights, DEPTH);
        for partial in 0..PARTIALS as usize {
            let from = 32 * partial;
            let (mut loss, mut right, mut ties) = (0.0, 0i64, 0i64);
            for &row in heldout.get(from..).unwrap_or(&[]).iter().take(32) {
                let (row_loss, hit, gap) = plain.score(row, scale);
                loss += row_loss;
                right += i64::from(hit);
                ties += i64::from(gap < 1e-2);
            }
            let at = slot * PARTIALS as usize + partial;
            worst = worst.max((losses[at] - loss).abs() / (32.0 + loss.abs()));
            assert!(
                (i64::from(hits[at]) - right).abs() <= ties,
                "mask {mask}, rows {from}: {} of {right}, {ties} near ties",
                hits[at]
            );
        }
    }
    println!(
        "score, {} tiles: worst error of 32 losses {worst:.1e}",
        layout.tiles()
    );
    assert!(worst < 5e-3, "{worst}");
    Ok(())
}

/// The gradients and the update of `train_projected`, against the FP64 stack for the gradients and
/// the bits of AdamW for the update.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_train_projected_matches_plain_rust() -> Result<()> {
    PROJECTED
        .into_iter()
        .try_for_each(|layout| check_projected_gradients(layout, &projected_masks()))
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_projected_extended_masks_match_plain_rust() -> Result<()> {
    let masks: Vec<_> = (0..32)
        .flat_map(|choice| {
            let added = choice * Placement::POST_ADD;
            [added, added | (Placement::PROJECTED_COUNT - 1)]
        })
        .collect();
    for layout in PROJECTED {
        check_projected_scores(layout, &masks)?;
        check_projected_gradients(layout, &masks)?;
    }
    Ok(())
}

fn check_projected_gradients(layout: Layout, masks: &[u16]) -> Result<()> {
    const DEPTH: usize = 2;
    let masks = &masks_in(layout, masks);
    let (mut worst, mut worst_keys, mut worst_draws) = (0.0f64, 0.0f64, 0.0f64);
    for count in [48, 288, 488, 512] {
        let (mut stacks, weights, scale) = projected_stacks(layout, masks, DEPTH)?;
        let length = stacks.length;
        let (schedule, batch) = schedule_of(&stacks.cuda, count)?;
        let packed = layout.pack(&weights);
        let mut rng = Rng(5);
        let (moments, variances) = random_moments(&mut rng, length);
        stacks.moments.write(&moments.repeat(masks.len()))?;
        stacks.variances.write(&variances.repeat(masks.len()))?;
        stacks.train_projected::<true>(&schedule, 0)?;
        let gradients = stacks.gradients.read()?;
        let (dkeys, draws) = (stacks.dkeys.read()?, stacks.draws.read()?);
        let updated = [
            stacks.params.read()?,
            stacks.moments.read()?,
            stacks.variances.read()?,
        ];
        let fragments = stacks.fragments.read()?;
        let adamw = constants(AdamW::ABMOD32_FAST, 1, 1, AdamW::ABMOD32_FAST.weight_decay);
        for (slot, &mask) in masks.iter().enumerate() {
            let plain = Projected::new(Placement(mask), &weights, DEPTH);
            let want = plain.gradient(&batch, scale);
            let halves = if count > 256 { 2 } else { 1 };
            let keys: Vec<f32> = (0..P * W)
                .map(|i| (0..halves).map(|h| dkeys[(2 * slot + h) * P * W + i]).sum())
                .collect();
            let operands = &draws[slot * gpu::BATCH_ROWS * W..][..count * W];
            let got = &gradients[slot * length..][..length];
            let canonical = layout.unpack(got.to_vec());
            worst = worst.max(relative(&canonical[P * W..], &want.matrices));
            worst_keys = worst_keys.max(relative(&keys, &want.keys));
            worst_draws = worst_draws.max(relative(operands, &want.draws));
            // The update of each weight is the one of AdamW from the gradient that was taken, and
            // the kernels' fragments are the ones of the updated weights.
            let mut state = [packed.clone(), moments.clone(), variances.clone()];
            for i in P * W..length {
                let [p, m, v] = &mut state;
                adamw.step(&mut p[i], &mut m[i], &mut v[i], got[i]);
            }
            for (name, (got, want)) in ["weights", "moments", "variances"]
                .into_iter()
                .zip(updated.iter().zip(&state))
            {
                assert_eq!(got[slot * length..][..length], *want, "mask {mask}: {name}");
            }
            let fragment_words = DEPTH * layout.tiles() * gpu::LAYER_WORDS;
            assert_eq!(
                fragments[slot * fragment_words..][..fragment_words],
                reference::tile_fragments(&state[0][P * W..]),
                "mask {mask}: fragments"
            );
        }
        assert!(worst < 5e-4 && worst_keys < 5e-4 && worst_draws < 5e-4);
    }
    println!(
        "train_projected, {} tiles: relative error of the gradient {worst:.1e} (matrices), {worst_keys:.1e} (keys), {worst_draws:.1e} (operands); update and fragments the same bits",
        layout.tiles()
    );
    Ok(())
}

/// Words, moments and variances from the gradients that `dkeys` and `draws` have, for a batch of
/// one half and of two, with AdamW and with SGD.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_update_words_matches_plain_rust() -> Result<()> {
    const DEPTH: usize = 2;
    let mut worst = 0.0f64;
    let mut worst_update = 0.0f64;
    for count in [48, 488] {
        for sgd in [false, true] {
            let (mut stacks, weights) = stacks_of(&MASKS, DEPTH)?;
            let optimizer = AdamW {
                embedding_decay: 0.03,
                ..AdamW::ABMOD32_FAST
            };
            let batch = rows(count, 7);
            let update = if sgd {
                Update::Sgd
            } else {
                Update::AdamW(AdamWPlan::FAST)
            };
            let schedule = Schedule::new(
                &stacks.cuda,
                &[batch.clone()],
                &rows(HALF, 8),
                optimizer,
                update,
            )?;
            let length = stacks.length;
            let mut rng = Rng(9);
            let (moments, variances) = random_moments(&mut rng, length);
            stacks.moments.write(&moments.repeat(MASKS.len()))?;
            stacks.variances.write(&variances.repeat(MASKS.len()))?;
            let keys = random(&mut rng, 2 * MASKS.len() * P * W, 1e-2);
            let draws = random(&mut rng, MASKS.len() * gpu::BATCH_ROWS * W, 1e-2);
            stacks.dkeys.write(&keys)?;
            stacks.draws.write(&draws)?;
            if sgd {
                stacks.update_words::<true, true>(&schedule, 0)?;
            } else {
                stacks.update_words::<true, false>(&schedule, 0)?;
            }
            let gradients = stacks.gradients.read()?;
            let params = stacks.params.read()?;
            let (m, v) = (stacks.moments.read()?, stacks.variances.read()?);
            let adamw = constants(optimizer, 1, 1, optimizer.embedding_decay);
            for (slot, &mask) in MASKS.iter().enumerate() {
                let plain = Plain::new(Placement(mask), &weights[slot], DEPTH);
                let key_at = |half: usize| &keys[(2 * slot + half) * P * W..][..P * W];
                let halves = if count > 256 { 2 } else { 1 };
                let want = Gradient {
                    matrices: Vec::new(),
                    keys: (0..P * W)
                        .map(|i| (0..halves).map(|h| f64::from(key_at(h)[i])).sum())
                        .collect(),
                    draws: draws[slot * gpu::BATCH_ROWS * W..][..count * W]
                        .iter()
                        .map(|&v| f64::from(v))
                        .collect(),
                    scale: Vec::new(),
                    loss: 0.0,
                };
                let e = plain.e_gradient(&batch, &want);
                let got = &gradients[slot * length..][..P * W];
                worst = worst.max(relative(got, &e));
                let mut state = [weights[slot].clone(), moments.clone(), variances.clone()];
                for i in 0..P * W {
                    let [p, m, v] = &mut state;
                    if sgd {
                        p[i] = (-(optimizer.learning_rate as f32)).mul_add(got[i], p[i]);
                    } else {
                        adamw.step(&mut p[i], &mut m[i], &mut v[i], got[i]);
                    }
                }
                let after = [&params, &m, &v].map(|all| all[slot * length..][..length].to_vec());
                for (got, want) in after.iter().zip(&state) {
                    for (got, want) in got.iter().zip(want) {
                        worst_update = worst_update.max(f64::from((got - want).abs()));
                    }
                }
                assert_eq!(after, state, "count {count} sgd {sgd} mask {mask}");
            }
        }
    }
    println!("update_words: relative gradient error {worst:.1e}; update the same bits");
    assert!(worst < 1e-5, "{worst}");
    assert_eq!(worst_update, 0.0);
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_update_matrices_matches_plain_rust() -> Result<()> {
    const DEPTH: usize = 2;
    for count in [48, 512] {
        for sgd in [false, true] {
            let (mut stacks, weights) = stacks_of(&MASKS, DEPTH)?;
            let optimizer = AdamW::ABMOD32_FAST;
            let batch = rows(count, 7);
            let update = if sgd {
                Update::Sgd
            } else {
                Update::AdamW(AdamWPlan::FAST)
            };
            let schedule =
                Schedule::new(&stacks.cuda, &[batch], &rows(HALF, 8), optimizer, update)?;
            let length = stacks.length;
            let mut rng = Rng(13);
            let (moments, variances) = random_moments(&mut rng, length);
            stacks.moments.write(&moments.repeat(MASKS.len()))?;
            stacks.variances.write(&variances.repeat(MASKS.len()))?;
            let grads = random(&mut rng, 2 * MASKS.len() * length, 1e-2);
            stacks.grads.write(&grads)?;
            if sgd {
                stacks.apply_update::<true, true>(&schedule, 0)?;
            } else {
                stacks.apply_update::<true, false>(&schedule, 0)?;
            }
            let params = stacks.params.read()?;
            let probed = stacks.gradients.read()?;
            let (m, v) = (stacks.moments.read()?, stacks.variances.read()?);
            let rate = optimizer.learning_rate as f32;
            for (slot, weights) in weights.iter().enumerate() {
                let adamw = (!sgd).then(|| constants(optimizer, 1, 1, optimizer.weight_decay));
                let mut state = [
                    weights[P * W..].to_vec(),
                    moments[P * W..].to_vec(),
                    variances[P * W..].to_vec(),
                ];
                let [p, first, second] = &mut state;
                let half = |h: usize| &grads[(2 * slot + h) * length + P * W..][..length - P * W];
                let gradient = reference::update_matrices(
                    p,
                    first,
                    second,
                    [half(0), half(1)],
                    count > 256,
                    adamw,
                    rate,
                );
                for (name, got, want) in [
                    ("gradients", &probed, &gradient),
                    ("weights", &params, &state[0]),
                    ("moments", &m, &state[1]),
                    ("variances", &v, &state[2]),
                ] {
                    let got = &got[slot * length + P * W..][..length - P * W];
                    assert_eq!(got, *want, "count {count} sgd {sgd} slot {slot}: {name}");
                }
            }
        }
    }
    println!("update_matrices: the same bits");
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_finish_matches_plain_rust() -> Result<()> {
    const SLOTS: usize = 24;
    const CAP: u32 = 25;
    let masks = [28u16; SLOTS];
    let columns = CHUNK as usize + 1;
    for (column, init, stop_at_perfect) in [
        (0, true, true),
        (0, false, true),
        (3, false, false),
        (9, false, true),
        (24, false, true),
        (40, false, true),
    ] {
        let (mut stacks, _) = stacks_of(&masks, 1)?;
        let batch: Vec<Vec<Row>> = vec![rows(48, 7); CAP as usize];
        let plan = if stop_at_perfect {
            AdamWPlan::FAST
        } else {
            AdamWPlan::trial("wsd-polish:10:0.5", 0.9, 0.98, 1e-8)?
        };
        assert_eq!(plan.stop_at_perfect(), stop_at_perfect);
        let schedule = Schedule::new(
            &stacks.cuda,
            &batch,
            &rows(HALF, 8),
            AdamW::ABMOD32_FAST,
            Update::AdamW(plan),
        )?;
        let mut rng = Rng(17);
        let partials = PARTIALS as usize;
        let mut losses = Vec::new();
        let mut hits = Vec::new();
        for slot in 0..SLOTS {
            for warp in 0..partials {
                let value = rng.next();
                losses.push(match (slot % 6, warp) {
                    (4, 3) => f64::NAN,
                    (5, 0) => f64::INFINITY,
                    _ => (value >> 12) as f64 / 1e15,
                });
                // A perfect slot has every row of the held-out set right.
                hits.push(if slot % 6 == 3 {
                    (HALF / partials) as u32
                } else {
                    (value % 33) as u32
                });
            }
            if slot % 6 == 3 {
                let rest = HALF as u32 - hits[slot * partials..].iter().sum::<u32>();
                hits[slot * partials] += rest;
            }
        }
        stacks.losses.write(&losses)?;
        stacks.hits.write(&hits)?;
        let mask_words: Vec<u32> = (0..SLOTS)
            .map(|slot| 28 | if slot % 8 == 7 { gpu::DONE } else { 0 })
            .collect();
        let bases: Vec<u32> = (0..SLOTS as u32).map(|slot| slot % 3).collect();
        let fresh: Vec<u32> = (0..SLOTS as u32).map(|slot| slot % 2).collect();
        stacks.begin(&mask_words, &bases, &fresh)?;
        // Some slots score what their best has.
        let best_correct: Vec<u32> = (0..SLOTS)
            .map(|slot| match slot % 4 {
                2 => hits[slot * partials..][..partials].iter().sum(),
                _ => 900 * (slot as u32 % 5),
            })
            .collect();
        stacks.best_correct.write(&best_correct)?;
        let params = random(&mut rng, SLOTS * stacks.length, 1.0);
        let best = random(&mut rng, SLOTS * stacks.length, 1.0);
        stacks.params.write(&params)?;
        stacks.best.write(&best)?;
        stacks.finish(column, &schedule, init)?;
        let (counts, totals) = (stacks.log_counts.read()?, stacks.log_totals.read()?);
        let (after_masks, after_best) = (stacks.masks.read()?, stacks.best.read()?);
        let after_correct = stacks.best_correct.read()?;
        for slot in 0..SLOTS {
            let call = Finish {
                columns,
                column,
                cap: CAP,
                score_every: stacks.layout.score_every(),
                stop_at_perfect,
                init,
                rows: HALF as u32,
            };
            let want = call.slot(
                mask_words[slot],
                bases[slot],
                fresh[slot] == 1,
                best_correct[slot],
                &losses[slot * partials..][..partials],
                &hits[slot * partials..][..partials],
            );
            let label = format!("column {column} init {init} slot {slot}");
            assert_eq!(after_masks[slot], want.mask, "{label}: mask");
            assert_eq!(after_correct[slot], want.best_correct, "{label}: best");
            if let Some((place, correct, total)) = want.log {
                let at = slot * columns + place;
                assert_eq!(counts[at], correct, "{label}: count");
                let got = totals[at];
                assert!(got.to_bits() == total || (got.is_nan() && f64::from_bits(total).is_nan()));
            }
            let length = stacks.length;
            let source = if want.improved { &params } else { &best };
            assert_eq!(
                after_best[slot * length..][..length],
                source[slot * length..][..length],
                "{label}: weights"
            );
        }
    }
    println!("finish: the same bits");
    Ok(())
}

/// The projected layouts and the rows of a batch.
fn projected_cases() -> impl Iterator<Item = (Layout, usize)> {
    PROJECTED
        .into_iter()
        .flat_map(|layout| [48, 288, 512].map(|count| (layout, count)))
}

/// Every kernel and instance on a few masks of a two-layer stack, for `compute-sanitizer`. The
/// batches have one half and two, and warps without rows in either.
#[test]
#[ignore = "requires NVIDIA CUDA; a workload for compute-sanitizer"]
fn gpu_sanitizer_workload() -> Result<()> {
    const MASKS: [u16; 3] = [0, 511, 636 % 512];
    for count in [48, 288, 512] {
        let (stacks, _) = stacks_of(&MASKS, 2)?;
        let (schedule, _) = schedule_of(&stacks.cuda, count)?;
        stacks.score(&schedule, 0, true)?;
        stacks.finish(0, &schedule, true)?;
        stacks.step::<true>(&schedule, 0)?;
        stacks.step::<false>(&schedule, 0)?;
        stacks.score(&schedule, 0, false)?;
        stacks.finish(0, &schedule, false)?;
        probe_scores(&stacks, &rows(HALF, 8))?;
        let sgd = Schedule::new(
            &stacks.cuda,
            &[rows(count, 7)],
            &rows(HALF, 8),
            AdamW::ABMOD32_FAST,
            Update::Sgd,
        )?;
        stacks.train(&sgd, 0)?;
        stacks.apply_update::<true, true>(&sgd, 0)?;
        stacks.apply_update::<false, true>(&sgd, 0)?;
        stacks.refresh()?;
        assert_eq!(stacks.params.read()?.len(), MASKS.len() * stacks.length);
    }
    for (layout, count) in projected_cases() {
        // Both activations, every site of either, the joint operand norm alone, the sums and the gain
        // without the other norms, and no gain.
        let masks = masks_in(layout, &[
            0,
            1023,
            636,
            Placement::SILU,
            Placement::PROJECTED_EXTENDED_COUNT - 1,
            Placement::PROJECTED_EXTENDED_COUNT - 1 - Placement::SILU,
            Placement::OPERAND_SUM,
            Placement::POST_ADD,
            Placement::AFTER_GAIN,
            Placement::POST_ADD | Placement::AFTER_GAIN | Placement::SILU,
            Placement::NO_GAIN,
        ]);
        let (stacks, _, _) = projected_stacks(layout, &masks, 2)?;
        let (schedule, _) = schedule_of(&stacks.cuda, count)?;
        stacks.score(&schedule, 0, true)?;
        stacks.finish(0, &schedule, true)?;
        stacks.step::<true>(&schedule, 0)?;
        stacks.step::<false>(&schedule, 0)?;
        stacks.score(&schedule, 0, false)?;
        stacks.finish(0, &schedule, false)?;
        assert_eq!(stacks.params.read()?.len(), masks.len() * stacks.length);
    }
    // Rows whose squares overflow FP32, so that the norms take their rescue, in masks with every
    // inner norm, with the skip norm alone, and with the norms of the classes and the logits.
    for (layout, count) in projected_cases() {
        let masks = masks_in(layout, &[
            1023,
            136,
            384,
            Placement::PROJECTED_EXTENDED_COUNT - 1,
            Placement::PROJECTED_EXTENDED_COUNT - 1 - Placement::SILU,
            Placement::SILU | Placement::BRANCH,
            Placement::OPERAND_SUM | Placement::POST_ADD,
            Placement::AFTER_GAIN | Placement::CLASS,
            Placement::NO_GAIN | Placement::POST_ADD | Placement::CLASS,
        ]);
        let (mut stacks, mut weights, _) = projected_stacks(layout, &masks, 2)?;
        weights[..P * W].iter_mut().for_each(|w| *w *= 1e20);
        stacks
            .params
            .write(&layout.pack(&weights).repeat(masks.len()))?;
        stacks.refresh()?;
        let (schedule, _) = schedule_of(&stacks.cuda, count)?;
        stacks.score(&schedule, 0, true)?;
        stacks.finish(0, &schedule, true)?;
        stacks.step::<true>(&schedule, 0)?;
        stacks.step::<false>(&schedule, 0)?;
        assert_eq!(stacks.params.read()?.len(), masks.len() * stacks.length);
    }
    for count in [48, 288, 512] {
        let (mut square, mut weights) = stacks_of(&[511, 136, 384], 2)?;
        for w in weights.iter_mut().flat_map(|w| &mut w[..P * W]) {
            *w *= 1e20;
        }
        square.params.write(&weights.concat())?;
        square.refresh()?;
        let (schedule, _) = schedule_of(&square.cuda, count)?;
        square.score(&schedule, 0, true)?;
        square.step::<true>(&schedule, 0)?;
    }
    Ok(())
}

/// Masks of `bits` sites that have at most two sites or lack at most two: every site is on and off
/// with every other, for the paths that the mask chooses.
pub(super) fn covering_masks(bits: u32) -> Vec<u16> {
    let full = (1u16 << bits) - 1;
    let mut masks: Vec<u16> = vec![0];
    for i in 0..bits {
        masks.push(1 << i);
        for j in 0..i {
            masks.push(1 << i | 1 << j);
        }
    }
    let complements: Vec<u16> = masks.iter().map(|m| full ^ m).collect();
    masks.extend(complements);
    masks.sort_unstable();
    masks.dedup();
    masks
}

/// Shallow stacks of many masks, for `racecheck`. Its cost follows the layers and the slots, and all
/// layers run the same barriers, so depth adds repetition and the masks add paths. Two layers are the
/// fewest that show what one layer leaves for the next. `COUNT` picks the rows of the batch.
#[test]
#[ignore = "requires NVIDIA CUDA; a workload for compute-sanitizer"]
fn gpu_sanitizer_masks_projected() -> Result<()> {
    let count = std::env::var("COUNT").map_or(512, |v| v.parse().unwrap());
    let width = std::env::var("WIDTH").map_or(128, |v| v.parse().unwrap());
    let layout = Layout::projected(width).unwrap();
    let masks = masks_in(layout, &covering_masks(15));
    let (stacks, _, _) = projected_stacks(layout, &masks, 2)?;
    let (schedule, _) = schedule_of(&stacks.cuda, count)?;
    stacks.step::<true>(&schedule, 0)?;
    println!("{} masks, {} tiles, {count} rows", masks.len(), layout.tiles());
    Ok(())
}
