//! Stress tests of the kernels of the stacks: weights and states of every magnitude, every size of
//! batch that leaves warps without rows or with some, masks that take every pair of paths, and the
//! same bits in every run. What a kernel has on the bits it reads is compared with the plain Rust
//! functions, and the products with the FP64 stacks.
use super::kernels::{PROJECTED, covering_masks, masks_in, projected_stacks};
use super::*;
use crate::activations::Activation;
use crate::stacks::plain::Gradient;
use crate::stacks::plain_projected::Projected;
use crate::stacks::reference;
use crate::stress::{Guarded, Rng as Draw, finite, hostile, rows_of, same};

/// Rows of a batch around the sizes of a warp, a half and the block: the ones without rows, the
/// ones that a warp has some of, and whole ones.
const COUNTS: [usize; 18] = [
    4, 8, 12, 28, 32, 36, 60, 64, 68, 124, 128, 252, 256, 260, 284, 288, 508, 512,
];

/// The masks that the paths of the projected layout and of the square one take.
fn masks_of(bits: u32) -> Vec<u16> {
    covering_masks(bits)
}

/// Weights as a trained one has them, with E and the matrices scaled.
fn scaled(weights: &[f32], e: f32, matrices: f32) -> Vec<f32> {
    let words = P * W;
    weights
        .iter()
        .enumerate()
        .map(|(i, w)| w * if i < words { e } else { matrices })
        .collect()
}

#[test]
#[ignore = "stress; requires NVIDIA CUDA"]
fn gpu_stress_tables_weights_and_tiles() -> Result<()> {
    let masks = masks_of(9);
    let depth = 2;
    let (mut stacks, _) = stacks_of(&masks, depth)?;
    let length = stacks.length;
    let mut all = Vec::with_capacity(masks.len() * length);
    for slot in 0..masks.len() {
        // E has rows of every magnitude, and the matrices any bits.
        let mut weights = rows_of(W, P);
        weights.rotate_left(slot * W % (P * W));
        weights.extend(hostile(slot as u64 + 99, length - P * W));
        all.extend(weights);
    }
    stacks.params.write(&all)?;
    stacks.refresh()?;
    let (tables, keys) = (stacks.tables.read()?, stacks.keys.read()?);
    let (fragments, tiles, class_tiles) = (
        stacks.fragments.read()?,
        stacks.matrix_tiles.read()?,
        stacks.class_tiles.read()?,
    );
    for (slot, &mask) in masks.iter().enumerate() {
        let weights = &all[slot * length..][..length];
        let want = reference::tables(&weights[..P * W], Placement(mask));
        let near = |got: f32, want: f64, name: &str| {
            if want.is_nan() {
                assert!(got.is_nan(), "mask {mask} {name}: {got}, want NaN");
            } else if f64::from(got) != want {
                // A norm that the GPU approximates is off by a few ulps, or by a denormal's bits.
                let allowed = 1e-6 * want.abs() + 1e-38;
                assert!(
                    (f64::from(got) - want).abs() <= allowed,
                    "mask {mask} {name}: got {got:e}, want {want:e}"
                );
            }
        };
        for (i, &want) in want.operands.iter().enumerate() {
            near(tables[slot * gpu::TABLE + i], want, "operands");
        }
        for (i, &want) in want.class_tiles.iter().enumerate() {
            near(class_tiles[slot * 128 * W + i], want, "class tiles");
        }
        for (i, &(low, high)) in want.keys.iter().enumerate() {
            let word = keys[slot * gpu::KEY_WORDS + i];
            for (bits, want) in [(word as u16, low), ((word >> 16) as u16, high)] {
                let got = kernite_cuda::bf16::from_bits(bits).to_f32();
                if want.is_nan() {
                    assert!(got.is_nan(), "mask {mask} key {i}: {got}");
                } else if f64::from(got) != want {
                    let allowed = want.abs() * 8e-3 + 1e-38;
                    assert!(
                        (f64::from(got) - want).abs() <= allowed,
                        "mask {mask} key {i}: {got} {want}"
                    );
                }
            }
        }
        for layer in 0..depth {
            let matrix = &weights[P * W + layer * W * W..][..W * W];
            let at = (slot * depth + layer) * gpu::LAYER_WORDS;
            for (i, &want) in reference::weights(matrix).iter().enumerate() {
                assert_bf16_words(fragments[at + i], want, "weights");
            }
            let at = (slot * depth + layer) * W * W;
            for (i, &want) in reference::tiles(matrix).iter().enumerate() {
                assert!(same(tiles[at + i], want), "tiles {i}");
            }
        }
    }
    println!(
        "tables, weights, tiles: {} masks of hostile weights",
        masks.len()
    );
    Ok(())
}

/// Both halves of a word have the bits wanted, or are both NaN.
fn assert_bf16_words(got: u32, want: u32, name: &str) {
    for shift in [0, 16] {
        let [got, want] =
            [got, want].map(|w| kernite_cuda::bf16::from_bits((w >> shift) as u16).to_f32());
        assert!(same(got, want), "{name}: {got:e} and {want:e}");
    }
}

#[test]
#[ignore = "stress; requires NVIDIA CUDA"]
fn gpu_stress_tile_fragments() -> Result<()> {
    PROJECTED.into_iter().try_for_each(stress_tile_fragments)
}

fn stress_tile_fragments(layout: Layout) -> Result<()> {
    let masks = masks_in(layout, &masks_of(15));
    let (mut stacks, _, _) = projected_stacks(layout, &masks, 2)?;
    let packed = hostile(77, stacks.length * masks.len());
    stacks.params.write(&packed)?;
    stacks.refresh()?;
    let fragments = stacks.fragments.read()?;
    let per_slot = 2 * layout.tiles() * gpu::LAYER_WORDS;
    for slot in 0..masks.len() {
        let layers = &packed[slot * stacks.length + P * W..][..stacks.length - P * W];
        let want = reference::tile_fragments(layers);
        for (i, (&got, &want)) in fragments[slot * per_slot..][..per_slot]
            .iter()
            .zip(&want)
            .enumerate()
        {
            assert_bf16_words(got, want, &format!("slot {slot} word {i}"));
        }
    }
    println!("tile_fragments, {} tiles: hostile weights", layout.tiles());
    Ok(())
}

/// Everything that a step leaves behind, in bits.
fn state_bits(stacks: &Stacks) -> Result<Vec<Vec<u32>>> {
    let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect();
    Ok(vec![
        bits(stacks.params.read()?),
        bits(stacks.moments.read()?),
        bits(stacks.variances.read()?),
        bits(stacks.gradients.read()?),
        bits(stacks.draws.read()?),
        bits(stacks.dkeys.read()?),
        stacks.fragments.read()?,
    ])
}

/// The same bits in every run, whatever the number of slots: a race shows as a difference.
#[test]
#[ignore = "stress; requires NVIDIA CUDA"]
fn gpu_stress_the_same_bits_in_every_run() -> Result<()> {
    PROJECTED.into_iter().try_for_each(stress_the_same_bits)
}

fn stress_the_same_bits(layout: Layout) -> Result<()> {
    let masks = masks_in(layout, &masks_of(15));
    for count in [48, 256, 260, 512] {
        let mut first: Option<Vec<Vec<u32>>> = None;
        for run in 0..6 {
            let (stacks, _, _) = projected_stacks(layout, &masks, 2)?;
            let (schedule, _) = schedule_of(&stacks.cuda, count)?;
            stacks.score(&schedule, 0, true)?;
            stacks.step::<true>(&schedule, 0)?;
            stacks.step::<true>(&schedule, 0)?;
            let state = state_bits(&stacks)?;
            match &first {
                None => first = Some(state),
                Some(first) => assert!(first == &state, "projected, {count} rows, run {run}"),
            }
        }
        // Alone in a slot, a mask has the bits that it has with the rest.
        let (all, _, _) = projected_stacks(layout, &masks, 2)?;
        let (schedule, _) = schedule_of(&all.cuda, count)?;
        all.step::<true>(&schedule, 0)?;
        let together = all.params.read()?;
        for slot in [0, masks.len() / 2, masks.len() - 1] {
            let (one, _, _) = projected_stacks(layout, &masks[slot..=slot], 2)?;
            let (schedule, _) = schedule_of(&one.cuda, count)?;
            one.step::<true>(&schedule, 0)?;
            assert_eq!(
                one.params.read()?,
                together[slot * all.length..][..all.length],
                "slot {slot}, {count} rows"
            );
        }
    }
    println!(
        "train_projected, {} tiles: the same bits in every run and beside others",
        layout.tiles()
    );
    Ok(())
}

/// The kernel's rounded class rows, by class and channel.
fn classes_of(words: &[u32]) -> Vec<f64> {
    let mut classes = vec![0.0; P * W];
    for q in 0..P {
        for c in 0..4 {
            let thread = q / 8 * 32 + q % 8 * 4 + c;
            for i in 0..4 {
                let word = words[4 * thread + i];
                for (half, bits) in [word as u16, (word >> 16) as u16].into_iter().enumerate() {
                    classes[q * W + 2 * c + 8 * i + half] =
                        f64::from(kernite_cuda::bf16::from_bits(bits).to_f32());
                }
            }
        }
    }
    classes
}

/// The kernel's class rows that FP64 rounds to the other side. Each is next to the one of FP64, and
/// the number before the rounding is within an error of FP32 of where the rounding turns.
fn turned_classes(plain: &Projected<'_>, classes: &[f64]) {
    for (place, (&got, value)) in classes.iter().zip(plain.class_rows()).enumerate() {
        let near = f64::from(kernite_cuda::bf16::from_f32(value as f32).to_f32());
        if got == near {
            continue;
        }
        let turn = (got + near) / 2.0;
        let gap = (got - near).abs();
        assert!(
            gap <= 1.01 * near.abs() * 2f64.powi(-7) && (value - turn).abs() <= 1e-6 * value.abs(),
            "class row at {place}: {value:e} is {got:e} and not {near:e}"
        );
    }
}

/// The gradient of a slot beside the FP64 one. A factor of FP64 and one of FP32 that are on two sides
/// of the number where the rounding to BF16 turns are not near each other after it. A row that differs
/// has to be the row of FP64 with one such factor on the other side, and then the sums over the batch
/// have to be near too.
struct Report {
    /// Rows that a turn explains, the largest error of a row after it, and that of the sums.
    turned: usize,
    row: f64,
    error: f64,
    unexplained: Vec<(usize, f64)>,
}

/// What a row may be off by, of its size: so much in any case, and that of the error of FP32 in a
/// score by the size of the score; and an absolute floor for what has no bits in FP32.
const ROW: f64 = 2e-5;
const SCORE: f64 = 4.0 * f32::EPSILON as f64;
const FLOOR: f64 = 1e-30;
/// How near a factor is to where its rounding turns, as a part of the RMS of the factors beside it.
const TURN: f64 = 1e-4;
/// What the sums over the batch may be off by.
const SUMS: f64 = 1e-4;
/// As many ways to turn factors of a row are followed.
const WAYS: usize = 64;
/// As many turns may explain a row.
const TURNS: usize = 4;

impl Report {
    fn of<'a>(
        plain: &dyn Fn() -> Projected<'a>,
        batch: &[Row],
        scale: f64,
        matrices: &[f32],
        keys: &[f32],
        operands: &[f32],
    ) -> Self {
        let mut want = plain().gradient(batch, scale);
        let (mut turned, mut largest, mut unexplained) = (0, 0.0f64, Vec::new());
        for (r, &row) in batch.iter().enumerate() {
            let got = &operands[r * W..][..W];
            let straight = relative(got, &want.draws[r * W..][..W]);
            let wanted = want.draws[r * W..][..W]
                .iter()
                .map(|v| v * v)
                .sum::<f64>()
                .sqrt();
            let allowed = ROW + SCORE * plain().score_size(row, scale) + FLOOR / wanted.max(1e-300);
            if straight <= allowed {
                largest = largest.max(straight / allowed);
                continue;
            }
            let share = 1.0 / batch.len() as f64;
            let alone = plain().gradient(&[row], scale);
            // A turn at a time after each of the ways that leave the least. A factor may be near the number
            // where it turns only once another has turned.
            let mut ways = vec![(straight, Vec::new())];
            for _ in 0..TURNS {
                if ways[0].0 <= allowed {
                    break;
                }
                let mut longer: Vec<_> = ways
                    .iter()
                    .flat_map(|(_, taken)| {
                        let near = plain().turned(taken).turns(row, scale, TURN);
                        let more = near.into_iter().filter(|turn| !taken.contains(turn));
                        more.map(|turn| {
                            let all: Vec<_> = taken.iter().copied().chain([turn]).collect();
                            let other = plain().turned(&all).gradient(&[row], scale);
                            let draws: Vec<f64> = other.draws.iter().map(|v| v * share).collect();
                            (relative(got, &draws), all)
                        })
                        .collect::<Vec<_>>()
                    })
                    .collect();
                longer.extend(ways);
                longer.sort_by(|a, b| a.0.total_cmp(&b.0));
                longer.truncate(WAYS);
                ways = longer;
            }
            let (error, taken) = ways.swap_remove(0);
            let other = plain().turned(&taken).gradient(&[row], scale);
            if error <= allowed {
                turned += 1;
                largest = largest.max(error / allowed);
                let swap = |all: &mut [f64], from: &[f64], to: &[f64]| {
                    for ((all, from), to) in all.iter_mut().zip(from).zip(to) {
                        *all += (to - from) * share;
                    }
                };
                swap(&mut want.matrices, &alone.matrices, &other.matrices);
                swap(&mut want.keys, &alone.keys, &other.keys);
                swap(&mut want.draws[r * W..][..W], &alone.draws, &other.draws);
            } else {
                unexplained.push((r, error));
            }
        }
        let off = |want: &Gradient| {
            relative(matrices, &want.matrices)
                .max(relative(keys, &want.keys))
                .max(relative(operands, &want.draws))
        };
        // Where the scores are near 0, the gradient at the last hidden state does not depend on it, so a
        // factor of the last layer that turns is in the sums and in no row's draws. One more turn at a
        // time, of any row, that leaves the sums the nearest.
        let mut error = off(&want);
        for _ in 0..TURNS {
            if error <= SUMS {
                break;
            }
            let share = 1.0 / batch.len() as f64;
            let mut best: Option<(f64, Gradient)> = None;
            for (r, &row) in batch.iter().enumerate() {
                let alone = plain().gradient(&[row], scale);
                for turn in plain().turns(row, scale, TURN) {
                    let other = plain().turned(&[turn]).gradient(&[row], scale);
                    let mut moved = Gradient {
                        matrices: want.matrices.clone(),
                        keys: want.keys.clone(),
                        draws: want.draws.clone(),
                        scale: Vec::new(),
                        loss: want.loss,
                    };
                    let swap = |all: &mut [f64], from: &[f64], to: &[f64]| {
                        for ((all, from), to) in all.iter_mut().zip(from).zip(to) {
                            *all += (to - from) * share;
                        }
                    };
                    swap(&mut moved.matrices, &alone.matrices, &other.matrices);
                    swap(&mut moved.keys, &alone.keys, &other.keys);
                    swap(&mut moved.draws[r * W..][..W], &alone.draws, &other.draws);
                    let error = off(&moved);
                    if best.as_ref().is_none_or(|(least, _)| error < *least) {
                        best = Some((error, moved));
                    }
                }
            }
            match best {
                Some((less, moved)) if less < error => {
                    turned += 1;
                    (error, want) = (less, moved);
                }
                _ => break,
            }
        }
        Self {
            turned,
            row: largest,
            error,
            unexplained,
        }
    }
}

/// The gradients of every batch size and path of the projected layout, against the FP64 stack.
#[test]
#[ignore = "stress; requires NVIDIA CUDA"]
fn gpu_stress_train_projected() -> Result<()> {
    PROJECTED
        .into_iter()
        .try_for_each(|layout| stress_train_projected(layout, &masks_of(15)))
}

/// The same for the switch of the grid: the three embedding norms alone, with every other site, and
/// where they or they and one more are the only ones off.
#[test]
#[ignore = "stress; requires NVIDIA CUDA"]
fn gpu_stress_train_projected_embedding_switch() -> Result<()> {
    let full = Placement::PROJECTED_EXTENDED_COUNT - 1;
    let mut masks: Vec<u16> = (0..15)
        .map(|bit| 1 << bit | Placement::EMBEDDINGS)
        .flat_map(|mask| [mask, full ^ mask])
        .chain([Placement::EMBEDDINGS, full ^ Placement::EMBEDDINGS])
        .collect();
    masks.sort_unstable();
    masks.dedup();
    PROJECTED
        .into_iter()
        .try_for_each(|layout| stress_train_projected(layout, &masks))
}

fn stress_train_projected(layout: Layout, masks: &[u16]) -> Result<()> {
    let masks = masks_in(layout, masks);
    let depth = 2;
    let (mut worst, mut worst_row, mut turned) = (0.0f64, 0.0f64, 0);
    for (round, (e, matrices)) in [(1.0f32, 1.0f32), (1e-4, 1.0), (1.0, 4.0), (30.0, 0.2)]
        .into_iter()
        .enumerate()
    {
        for &count in COUNTS.iter().skip(round % 2).step_by(2) {
            let (mut stacks, weights, scale) = projected_stacks(layout, &masks, depth)?;
            let weights = scaled(&weights, e, matrices);
            stacks
                .params
                .write(&layout.pack(&weights).repeat(masks.len()))?;
            stacks.refresh()?;
            let (schedule, batch) = schedule_of(&stacks.cuda, count)?;
            let fresh = layout.pack(&weights);
            stacks.train_projected::<true>(&schedule, 0)?;
            let gradients = stacks.gradients.read()?;
            let key_words = stacks.keys.read()?;
            let (draws, dkeys) = (stacks.draws.read()?, stacks.dkeys.read()?);
            assert!(
                gradients.iter().all(|v| v.is_finite()),
                "E {e} matrices {matrices}, {count} rows"
            );
            let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
            let length = fresh.len();
            let slots: Vec<usize> = (0..masks.len()).collect();
            let reports: Vec<Report> = std::thread::scope(|scope| {
                let tasks: Vec<_> = slots
                    .chunks(masks.len().div_ceil(threads))
                    .map(|slots| {
                        let (batch, weights, masks) = (&batch, &weights, &masks);
                        let (gradients, draws, dkeys) = (&gradients, &draws, &dkeys);
                        let key_words = &key_words;
                        scope.spawn(move || {
                            let report = |&slot: &usize| {
                                let of_slot = gradients[slot * length..][..length].to_vec();
                                let halves = if count > 256 { 2 } else { 1 };
                                let key = |h: usize, i: usize| dkeys[(2 * slot + h) * P * W + i];
                                let keys: Vec<f32> = (0..P * W)
                                    .map(|i| (0..halves).map(|h| key(h, i)).sum())
                                    .collect();
                                let words = &key_words[slot * gpu::KEY_WORDS..][..gpu::KEY_WORDS];
                                let classes = classes_of(words);
                                let mask = Placement(masks[slot]);
                                turned_classes(&Projected::new(mask, weights, depth), &classes);
                                let plain =
                                    || Projected::new(mask, weights, depth).with_classes(&classes);
                                Report::of(
                                    &plain,
                                    batch,
                                    scale,
                                    &layout.unpack(of_slot)[P * W..],
                                    &keys,
                                    &draws[slot * gpu::BATCH_ROWS * W..][..count * W],
                                )
                            };
                            slots.iter().map(report).collect::<Vec<_>>()
                        })
                    })
                    .collect();
                tasks.into_iter().flat_map(|t| t.join().unwrap()).collect()
            });
            for (slot, report) in reports.into_iter().enumerate() {
                turned += report.turned;
                worst = worst.max(report.error);
                worst_row = worst_row.max(report.row);
                assert!(
                    report.unexplained.is_empty() && report.error <= SUMS,
                    "mask {} at E {e}, matrices {matrices}, {count} rows: {:.1e}, rows {:?}",
                    masks[slot],
                    report.error,
                    report.unexplained
                );
            }
        }
    }
    println!("rows with a turn {turned}, worst row {worst_row:.2} of its bound");
    println!(
        "train_projected, {} tiles: worst relative error of the gradient {worst:.1e} over {} masks and {} batch sizes",
        layout.tiles(),
        masks.len(),
        COUNTS.len()
    );
    Ok(())
}

/// The same of the square layout.
#[test]
#[ignore = "stress; requires NVIDIA CUDA"]
fn gpu_stress_train_square() -> Result<()> {
    let masks = masks_of(9);
    let depth = 2;
    let mut worst = 0.0f64;
    for (e, matrices) in [(1.0f32, 1.0f32), (1e-4, 1.0), (20.0, 0.3)] {
        for &count in COUNTS.iter().step_by(3) {
            let (mut stacks, base) = stacks_of(&masks, depth)?;
            let weights: Vec<Vec<f32>> = base.iter().map(|w| scaled(w, e, matrices)).collect();
            stacks.params.write(&weights.concat())?;
            stacks.refresh()?;
            let (schedule, batch) = schedule_of(&stacks.cuda, count)?;
            stacks.train(&schedule, 0)?;
            let grads = stacks.grads.read()?;
            let dkeys = stacks.dkeys.read()?;
            let draws = stacks.draws.read()?;
            let length = stacks.length;
            let halves = if count > 256 { 2 } else { 1 };
            for (slot, &mask) in masks.iter().enumerate() {
                let want =
                    Plain::new(Placement(mask), &weights[slot], depth).gradient(&batch, count);
                let matrices_got: Vec<f32> = (0..depth * W * W)
                    .map(|i| {
                        (0..halves)
                            .map(|h| grads[(2 * slot + h) * length + P * W + i])
                            .sum()
                    })
                    .collect();
                let keys: Vec<f32> = (0..P * W)
                    .map(|i| (0..halves).map(|h| dkeys[(2 * slot + h) * P * W + i]).sum())
                    .collect();
                let operands: Vec<f32> =
                    (0..count * W).map(|i| draws[slot * 512 * W + i]).collect();
                let error = relative(&matrices_got, &want.matrices)
                    .max(relative(&keys, &want.keys))
                    .max(relative(&operands, &want.draws));
                worst = worst.max(error);
                assert!(
                    error < 5e-3,
                    "mask {mask} at E {e}, matrices {matrices}, {count} rows: {error:.1e}"
                );
            }
        }
    }
    println!("train: worst relative error of the gradient {worst:.1e}");
    Ok(())
}

/// Scores of many masks and weights, whose losses the FP64 stacks have.
#[test]
#[ignore = "stress; requires NVIDIA CUDA"]
fn gpu_stress_scores() -> Result<()> {
    PROJECTED.into_iter().try_for_each(stress_scores)
}

fn stress_scores(layout: Layout) -> Result<()> {
    let masks = masks_in(layout, &masks_of(15));
    let depth = 2;
    let mut worst = 0.0f64;
    for (e, matrices) in [(1.0f32, 1.0f32), (1e-3, 1.0), (1.0, 4.0), (4.0, 0.2)] {
        let (mut stacks, base, scale) = projected_stacks(layout, &masks, depth)?;
        let weights = scaled(&base, e, matrices);
        stacks
            .params
            .write(&layout.pack(&weights).repeat(masks.len()))?;
        stacks.refresh()?;
        let (schedule, _) = schedule_of(&stacks.cuda, 48)?;
        stacks.score(&schedule, 0, true)?;
        let losses = stacks.losses.read()?;
        let hits = stacks.hits.read()?;
        assert!(hits.iter().all(|&h| h <= 32), "a partial has 32 rows");
        let heldout = rows(HALF, 8);
        // Every loss is the sum over the first 32 equations of its slice.
        for (slot, &mask) in masks.iter().enumerate() {
            let plain = Projected::new(Placement(mask), &weights, depth);
            for partial in (0..PARTIALS as usize).step_by(17) {
                let want: f64 = heldout[32 * partial..]
                    .iter()
                    .take(32)
                    .map(|&row| plain.score(row, scale).0)
                    .sum();
                let got = losses[slot * PARTIALS as usize + partial];
                let error = (got - want).abs() / (32.0 + want.abs());
                worst = worst.max(error);
                assert!(
                    error < 5e-3,
                    "mask {mask} at E {e}, matrices {matrices}, partial {partial}: {got} {want}"
                );
            }
        }
    }
    println!("score, {} tiles: worst error of 32 losses {worst:.1e}", layout.tiles());
    Ok(())
}

/// The updates on hostile states: what a kernel reads is compared bit by bit with Rust.
#[test]
#[ignore = "stress; requires NVIDIA CUDA"]
fn gpu_stress_updates() -> Result<()> {
    for count in COUNTS {
        for sgd in [false, true] {
            let masks: Vec<u16> = masks_of(9).into_iter().step_by(5).collect();
            let (mut stacks, weights) = stacks_of(&masks, 2)?;
            let optimizer = AdamW {
                embedding_decay: 0.03,
                ..AdamW::ABMOD32_FAST
            };
            let update = if sgd {
                Update::Sgd
            } else {
                Update::AdamW(AdamWPlan::FAST)
            };
            let schedule = Schedule::new(
                &stacks.cuda,
                &[rows(count, 7)],
                &rows(HALF, 8),
                optimizer,
                update,
            )?;
            let length = stacks.length;
            let total = masks.len() * length;
            let moments = hostile(1, total);
            let variances: Vec<f32> = hostile(2, total).into_iter().map(f32::abs).collect();
            stacks.moments.write(&moments)?;
            stacks.variances.write(&variances)?;
            let mut rng = Draw(3);
            let grads: Vec<f32> = hostile(4, 2 * total)
                .into_iter()
                .map(|v| v * 1e-3)
                .collect();
            stacks.grads.write(&grads)?;
            let keys: Vec<f32> = finite(5, 2 * masks.len() * P * W)
                .into_iter()
                .map(|v| v.abs() % 2.0)
                .collect();
            let draws: Vec<f32> = finite(6, masks.len() * gpu::BATCH_ROWS * W)
                .into_iter()
                .map(|v| (v.abs() % 2.0).copysign(v))
                .collect();
            stacks.dkeys.write(&keys)?;
            stacks.draws.write(&draws)?;
            if sgd {
                stacks.apply_update::<true, true>(&schedule, 0)?;
            } else {
                stacks.apply_update::<true, false>(&schedule, 0)?;
            }
            let params = stacks.params.read()?;
            let (m, v) = (stacks.moments.read()?, stacks.variances.read()?);
            let got = stacks.gradients.read()?;
            for slot in 0..masks.len() {
                let of = |all: &[f32]| all[slot * length..][..length].to_vec();
                let adamw = (!sgd)
                    .then(|| super::kernels::constants(optimizer, 1, 1, optimizer.embedding_decay));
                let own = of(&got);
                let mut state = [weights[slot].clone(), of(&moments), of(&variances)];
                for i in 0..length {
                    let [p, first, second] = &mut state;
                    let update = if i < P * W {
                        adamw
                    } else {
                        (!sgd).then(|| {
                            super::kernels::constants(optimizer, 1, 1, optimizer.weight_decay)
                        })
                    };
                    match update {
                        Some(update) => {
                            update.step(&mut p[i], &mut first[i], &mut second[i], own[i])
                        }
                        None => p[i] = (-(optimizer.learning_rate as f32)).mul_add(own[i], p[i]),
                    }
                }
                let after = [of(&params), of(&m), of(&v)];
                for (which, (got, want)) in after.iter().zip(&state).enumerate() {
                    for i in 0..length {
                        assert!(
                            same(got[i], want[i]),
                            "{count} rows, SGD {sgd}, slot {slot}, array {which} at {i}: {:e} {:e}",
                            got[i],
                            want[i]
                        );
                    }
                }
            }
            let _ = rng.next();
        }
    }
    println!("update_words, update_matrices: the same bits on hostile states");
    Ok(())
}

/// `finish` on random states, with losses that are not finite, negative zeros, full marks, and every
/// way that a column can be scheduled.
#[test]
#[ignore = "stress; requires NVIDIA CUDA"]
fn gpu_stress_finish() -> Result<()> {
    use super::super::reference::Finish;
    const SLOTS: usize = 64;
    const CAP: u32 = 40;
    let masks = vec![28u16; SLOTS];
    let mut random = Draw(1);
    let mut seen = 0;
    for round in 0..60 {
        let column = [0, 1, 9, 24, 39, 40, 99][round % 7];
        let (init, stop_at_perfect) = (round % 5 == 0, round % 3 != 0);
        let (mut stacks, _) = stacks_of(&masks, 1)?;
        let plan = if stop_at_perfect {
            AdamWPlan::FAST
        } else {
            AdamWPlan::trial("wsd-polish:10:0.5", 0.9, 0.98, 1e-8)?
        };
        let schedule = Schedule::new(
            &stacks.cuda,
            &vec![rows(48, 7); CAP as usize],
            &rows(HALF, 8),
            AdamW::ABMOD32_FAST,
            Update::AdamW(plan),
        )?;
        let partials = PARTIALS as usize;
        let mut losses = Vec::new();
        let mut hits = Vec::new();
        for slot in 0..SLOTS {
            for warp in 0..partials {
                let bits = random.next();
                losses.push(match (slot + warp) % 37 {
                    0 if slot % 4 == 0 => f64::NAN,
                    1 if slot % 4 == 1 => f64::INFINITY,
                    2 if slot % 4 == 1 => f64::NEG_INFINITY,
                    3 => -0.0,
                    4 => f64::from_bits(1),
                    _ => (bits >> 12) as f64 / 1e15,
                });
                hits.push(if slot % 8 == 3 {
                    (HALF / partials) as u32
                } else {
                    (bits % 33) as u32
                });
            }
            if slot % 8 == 3 {
                let rest = HALF as u32 - hits[slot * partials..].iter().sum::<u32>();
                hits[slot * partials] += rest;
            }
        }
        stacks.losses.write(&losses)?;
        stacks.hits.write(&hits)?;
        let mask_words: Vec<u32> = (0..SLOTS)
            .map(|s| 28 | if random.next() % 6 == 0 { gpu::DONE } else { 0 } * u32::from(s < SLOTS))
            .collect();
        let bases: Vec<u32> = (0..SLOTS).map(|_| (random.next() % 5) as u32).collect();
        let fresh: Vec<u32> = (0..SLOTS).map(|_| (random.next() % 2) as u32).collect();
        stacks.begin(&mask_words, &bases, &fresh)?;
        let best_correct: Vec<u32> = (0..SLOTS)
            .map(|slot| {
                if random.next() % 3 == 0 {
                    hits[slot * partials..][..partials].iter().sum()
                } else {
                    (random.next() % 5000) as u32
                }
            })
            .collect();
        stacks.best_correct.write(&best_correct)?;
        let params = finite(round as u64, SLOTS * stacks.length);
        let best = finite(round as u64 + 1000, SLOTS * stacks.length);
        stacks.params.write(&params)?;
        stacks.best.write(&best)?;
        stacks.finish(column, &schedule, init)?;
        let (counts, totals) = (stacks.log_counts.read()?, stacks.log_totals.read()?);
        let (after_masks, after_best) = (stacks.masks.read()?, stacks.best.read()?);
        let after_correct = stacks.best_correct.read()?;
        let columns = CHUNK as usize + 1;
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
            assert_eq!(
                after_masks[slot], want.mask,
                "round {round} slot {slot}: mask"
            );
            assert_eq!(
                after_correct[slot], want.best_correct,
                "round {round} slot {slot}: best"
            );
            if let Some((place, correct, total)) = want.log {
                seen += 1;
                let at = slot * columns + place;
                assert_eq!(counts[at], correct, "round {round} slot {slot}: count");
                let got = totals[at];
                assert!(
                    got.to_bits() == total || (got.is_nan() && f64::from_bits(total).is_nan()),
                    "round {round} slot {slot}: total {got}"
                );
            }
            let length = stacks.length;
            let source = if want.improved { &params } else { &best };
            assert_eq!(
                after_best[slot * length..][..length],
                source[slot * length..][..length],
                "round {round} slot {slot}: weights"
            );
        }
    }
    println!("finish: {seen} closed columns, the same bits");
    Ok(())
}

/// Every activation and both derivatives of the gate, on numbers of every magnitude, against FP64.
#[test]
#[ignore = "stress; requires NVIDIA CUDA"]
fn gpu_stress_gates() -> Result<()> {
    let cuda = Cuda::new()?;
    let kernels = gpu::Kernels::load(&cuda)?;
    let mut rng = Draw(9);
    const N: usize = 4096;
    let sizes = [1e-30f32, 1e-6, 1e-2, 1.0, 5.0, 30.0];
    let xs: Vec<f32> = (0..N)
        .map(|i| ((rng.next() >> 40) as f32 / 8_388_608.0 - 1.0) * sizes[i % sizes.len()])
        .collect();
    let us: Vec<f32> = (0..N)
        .map(|_| ((rng.next() >> 40) as f32 / 8_388_608.0 - 1.0) * 4.0)
        .collect();
    let ones = vec![1.0f32; N];
    let (g, u, dy) = (
        Guarded::of(&cuda, &xs)?,
        Guarded::of(&cuda, &us)?,
        Guarded::of(&cuda, &ones)?,
    );
    for name in Activation::NAMES {
        let kind = Activation::parse(name)?;
        let grid = Grid::new((N / 32) as u32, 32);
        let (out, dg, du) = (
            Guarded::new(&cuda, N)?,
            Guarded::new(&cuda, N)?,
            Guarded::new(&cuda, N)?,
        );
        unsafe {
            kernels.gate::<false>(
                grid,
                out.ptr(),
                du.ptr(),
                g.ptr(),
                u.ptr(),
                dy.ptr(),
                N as u32,
                kind.0,
            )?;
            kernels.gate::<true>(
                grid,
                dg.ptr(),
                du.ptr(),
                g.ptr(),
                u.ptr(),
                dy.ptr(),
                N as u32,
                kind.0,
            )?;
        }
        let (out, dg, du) = (out.floats(name)?, dg.floats(name)?, du.floats(name)?);
        let product = |x: f64, u: f64| {
            crate::activations::tests::value(name, x)
                * if kind == Activation::SITU {
                    25.0 * (u / 25.0).tanh()
                } else {
                    u
                }
        };
        for i in 0..N {
            let (x, u) = (f64::from(xs[i]), f64::from(us[i]));
            // A kink is no place for a difference quotient, so they are a little off it.
            let eps = 1e-5 * x.abs().max(1.0);
            let kink = [-6.0, -3.0, -1.0, 0.0, 1.0, 3.0, 6.0]
                .iter()
                .any(|k| (x - k).abs() < 10.0 * eps);
            let near = |got: f32, want: f64, label: &str| {
                assert!(
                    (f64::from(got) - want).abs() < 3e-4 * want.abs().max(1.0),
                    "{name} {label} at {x:e}, {u}: {got} {want}"
                );
            };
            near(out[i], product(x, u), "value");
            if !kink {
                near(
                    dg[i],
                    (product(x + eps, u) - product(x - eps, u)) / (2.0 * eps),
                    "gate derivative",
                );
            }
            let eps = 1e-5;
            near(
                du[i],
                (product(x, u + eps) - product(x, u - eps)) / (2.0 * eps),
                "up derivative",
            );
        }
    }
    println!(
        "gate: {} activations at {N} points",
        Activation::NAMES.len()
    );
    Ok(())
}

/// The scores of one tile, the square layout, against FP64.
#[test]
#[ignore = "stress; requires NVIDIA CUDA"]
fn gpu_stress_square_scores() -> Result<()> {
    let masks = masks_of(9);
    let depth = 2;
    let mut worst = 0.0f64;
    for (e, matrices) in [(1.0f32, 1.0f32), (1e-3, 1.0), (4.0, 0.2)] {
        let (mut stacks, base) = stacks_of(&masks, depth)?;
        let weights: Vec<Vec<f32>> = base.iter().map(|w| scaled(w, e, matrices)).collect();
        stacks.params.write(&weights.concat())?;
        stacks.refresh()?;
        let (schedule, _) = schedule_of(&stacks.cuda, 48)?;
        stacks.score(&schedule, 0, true)?;
        let (losses, hits) = (stacks.losses.read()?, stacks.hits.read()?);
        assert!(hits.iter().all(|&h| h <= 32));
        let heldout = rows(HALF, 8);
        for (slot, &mask) in masks.iter().enumerate() {
            let plain = Plain::new(Placement(mask), &weights[slot], depth);
            for partial in (0..PARTIALS as usize).step_by(23) {
                let part = heldout[32 * partial..].iter().take(32);
                let want: f64 = part.map(|&row| plain.score(row).0).sum();
                let got = losses[slot * PARTIALS as usize + partial];
                let error = (got - want).abs() / (32.0 + want.abs());
                worst = worst.max(error);
                assert!(
                    error < 1e-2,
                    "mask {mask} at E {e}, matrices {matrices}, partial {partial}: {got} {want}"
                );
            }
        }
    }
    println!("score, square: worst error of 32 losses {worst:.1e}");
    Ok(())
}


