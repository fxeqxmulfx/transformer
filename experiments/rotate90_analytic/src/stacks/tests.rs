//! The kernels against an FP64 reference, and the schedule of slots against itself.
use super::plain::{Adam, Plain, W, rows};
use super::run::{Cases, run};
use super::*;
use crate::data::{P, Sampler, Split, initial};
use crate::initialization::Initialization;
use crate::sweep::Placement;
use kernite_cuda::Ptr;

mod kernels;
mod projected;
mod stress;
mod trace;

/// The masks of the kernel tests: each site alone, every pair of them in some mask, and all.
const MASKS: [u16; 20] = [
    0, 511, 1, 2, 4, 8, 16, 32, 64, 128, 256, 255, 3, 12, 28, 95, 100, 341, 407, 76,
];

/// A mask's weights, drawn from its own seed.
fn weights_of(slot: usize, depth: usize) -> Vec<f32> {
    initial(100 + slot as u32, W, depth)
}

/// Stacks whose slots hold the masks and their weights, before any update.
fn stacks_of(masks: &[u16], depth: usize) -> Result<(Stacks, Vec<Vec<f32>>)> {
    let cuda = Cuda::new()?;
    let slots = masks.len();
    let mut stacks = Stacks::new(
        cuda,
        slots,
        depth,
        (2.0 * depth as f32).sqrt().recip(),
        Layout::Square,
    )?;
    let weights: Vec<_> = (0..slots).map(|slot| weights_of(slot, depth)).collect();
    stacks.params.write(&weights.concat())?;
    let list: Vec<u32> = masks.iter().map(|&mask| u32::from(mask)).collect();
    stacks.begin(&list, &vec![0; slots], &vec![0; slots])?;
    stacks.refresh()?;
    Ok((stacks, weights))
}

/// Root of the squared error of a vector, relative to the size of the reference.
fn relative(got: &[f32], want: &[f64]) -> f64 {
    let (mut error, mut size) = (0.0, 0.0);
    for (got, want) in got.iter().zip(want) {
        error += (f64::from(*got) - want).powi(2);
        size += want * want;
    }
    (error / size.max(1e-300)).sqrt()
}

/// A batch of `count` equations as a schedule of one batch, and the same equations for the FP64
/// reference.
fn schedule_of(cuda: &Cuda, count: usize) -> Result<(Schedule, Vec<Row>)> {
    let batch = rows(count, 7);
    let heldout = rows(HALF, 8);
    let schedule = Schedule::new(
        cuda,
        &[batch.clone()],
        &heldout,
        AdamW::ABMOD32_FAST,
        Update::AdamW(AdamWPlan::FAST),
    )?;
    Ok((schedule, batch))
}

/// The loss and whether it is right of every equation of every slot, as `score` probes them. The
/// slots must be fresh: the score is of the weights before any update.
pub(super) fn probe_scores(stacks: &Stacks, equations: &[Row]) -> Result<(Vec<f32>, Vec<u32>)> {
    let slots = stacks.slots;
    let tokens = stacks.cuda.upload(&padded(equations))?;
    let mut row_losses = stacks.cuda.alloc::<f32>(slots * SCORE_LIST)?;
    let mut row_hits = stacks.cuda.alloc::<u32>(slots * SCORE_LIST)?;
    row_losses.zero()?;
    row_hits.zero()?;
    unsafe {
        stacks.kernels.score::<true, false, 1, 0>(
            Grid::new(slots as u32 * PER_SLOT, gpu::SCORE_ROWS as u32),
            stacks.losses.ptr(),
            stacks.hits.ptr(),
            row_losses.ptr(),
            row_hits.ptr(),
            stacks.tables.ptr(),
            stacks.keys.ptr(),
            stacks.fragments.ptr(),
            stacks.masks.ptr(),
            stacks.bases.ptr(),
            tokens.ptr(),
            HALF as u32,
            stacks.depth as u32,
            PER_SLOT,
            0,
            1,
            1,
            1,
            stacks.scale,
            stacks.activation.0,
            stacks.channel_mean,
        )?;
    }
    Ok((row_losses.read()?, row_hits.read()?))
}

/// Whether `forward` losses and hits agree with the FP64 reference, row by row.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_scores_match_the_fp64_stack() -> Result<()> {
    const DEPTH: usize = 3;
    let (stacks, weights) = stacks_of(&MASKS, DEPTH)?;
    let schedule_rows = rows(HALF, 8);
    let (losses, hits) = probe_scores(&stacks, &schedule_rows)?;
    let partial_losses = stacks.losses.read()?;
    let partial_hits = stacks.hits.read()?;
    let mut worst_row = 0.0f64;
    for (slot, &mask) in MASKS.iter().enumerate() {
        let plain = Plain::new(Placement(mask), &weights[slot], DEPTH);
        let (mut total, mut mismatched) = (0.0, 0);
        for (index, &row) in schedule_rows.iter().enumerate() {
            let (loss, right, gap) = plain.score(row);
            total += loss;
            let got = f64::from(losses[slot * SCORE_LIST + index]);
            worst_row = worst_row.max((got - loss).abs());
            // A tie may go either way in a lower precision.
            if gap > 0.02 && (hits[slot * SCORE_LIST + index] == 1) != right {
                mismatched += 1;
            }
        }
        assert_eq!(mismatched, 0, "mask {mask}");
        let from = slot * PARTIALS as usize;
        let mean: f64 = partial_losses[from..from + PARTIALS as usize]
            .iter()
            .sum::<f64>()
            / HALF as f64;
        assert!((mean - total / HALF as f64).abs() < 1e-3, "mask {mask}");
        let right: u32 = partial_hits[from..from + PARTIALS as usize].iter().sum();
        let want = schedule_rows
            .iter()
            .filter(|&&row| plain.score(row).1)
            .count();
        assert!(
            (i64::from(right) - want as i64).abs() <= HALF as i64 / 200,
            "mask {mask}"
        );
    }
    assert!(worst_row < 0.05, "{worst_row}");
    println!("worst row loss error {worst_row:.4}");
    Ok(())
}

/// The gradients that `train` leaves of the matrices, the keys and at the operands.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_gradients_match_the_fp64_stack() -> Result<()> {
    const DEPTH: usize = 3;
    let mut worst = 0.0f64;
    for count in [512, 512 - 24, 256, 48] {
        let (stacks, weights) = stacks_of(&MASKS, DEPTH)?;
        let (schedule, batch) = schedule_of(&stacks.cuda, count)?;
        stacks.train(&schedule, 0)?;
        let grads = stacks.grads.read()?;
        let dkeys = stacks.dkeys.read()?;
        let draws = stacks.draws.read()?;
        let length = stacks.length;
        for (slot, &mask) in MASKS.iter().enumerate() {
            let plain = Plain::new(Placement(mask), &weights[slot], DEPTH);
            let want = plain.gradient(&batch, count);
            // The sums of the halves of the batch, of which there is one if it has few rows.
            let halves = if count > 256 { 2 } else { 1 };
            let sum = |read: &dyn Fn(usize) -> f32| -> Vec<f32> {
                (0..DEPTH * W * W)
                    .map(|i| (0..halves).map(|h| read(h * length + i)).sum())
                    .collect()
            };
            let matrices = sum(&|i| grads[slot * 2 * length + P * W + i]);
            let keys: Vec<f32> = (0..P * W)
                .map(|i| (0..halves).map(|h| dkeys[(2 * slot + h) * P * W + i]).sum())
                .collect();
            let draws: Vec<f32> = (0..count * W).map(|i| draws[slot * 512 * W + i]).collect();
            let error = relative(&matrices, &want.matrices)
                .max(relative(&keys, &want.keys))
                .max(relative(&draws, &want.draws));
            worst = worst.max(error);
            assert!(error < 5e-3, "count {count} mask {mask}: {error}");
        }
    }
    println!("train: relative error of the gradients {worst:.1e}");
    Ok(())
}

/// The gradient of E from the keys and the operands, and an AdamW update of every weight.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_updates_match_the_fp64_stack() -> Result<()> {
    const DEPTH: usize = 2;
    const COUNT: usize = 512;
    let (stacks, weights) = stacks_of(&MASKS, DEPTH)?;
    let (schedule, batch) = schedule_of(&stacks.cuda, COUNT)?;
    stacks.train(&schedule, 0)?;
    stacks.update::<true>(&schedule, 0)?;
    let length = stacks.length;
    let gradients = stacks.gradients.read()?;
    let updated = stacks.params.read()?;
    for (slot, &mask) in MASKS.iter().enumerate() {
        let plain = Plain::new(Placement(mask), &weights[slot], DEPTH);
        let got = &gradients[slot * length..(slot + 1) * length];
        let want = plain.gradient(&batch, COUNT);
        let e_want = plain.e_gradient(&batch, &want);
        let (e_error, m_error) = (
            relative(&got[..P * W], &e_want),
            relative(&got[P * W..], &want.matrices),
        );
        assert!(
            e_error < 5e-3 && m_error < 5e-3,
            "mask {mask}: E {e_error}, A {m_error}"
        );
        // The first update of AdamW from the gradient that the kernels took, in FP64.
        let adam = Adam {
            rate: AdamW::ABMOD32_FAST.learning_rate,
            decay: f64::from(AdamW::ABMOD32_FAST.weight_decay),
            step: 1,
        };
        for i in 0..length {
            let value = f64::from(weights[slot][i]);
            let (expected, _, _) = adam.step(value, 0.0, 0.0, f64::from(got[i]));
            let error = (f64::from(updated[slot * length + i]) - expected).abs();
            assert!(error < 3e-6, "mask {mask} weight {i}: {error}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_sgd_takes_constant_steps_on_full_and_partial_batches() -> Result<()> {
    let (stacks, mut weights) = stacks_of(&[Placement::ROTATE90_W32_HIDDEN_NORM.0], 2)?;
    let rate = 0.1f32;
    let schedule = Schedule::new(
        &stacks.cuda,
        &[rows(512, 7), rows(48, 8)],
        &rows(HALF, 9),
        AdamW {
            learning_rate: f64::from(rate),
            embedding_decay: 0.0,
            weight_decay: 0.0,
        },
        Update::Sgd,
    )?;
    for column in 0..2 {
        stacks.train(&schedule, column)?;
        stacks.update::<true>(&schedule, column)?;
        let gradient = stacks.gradients.read()?;
        let next = stacks.params.read()?;
        for (i, (&param, &grad)) in weights[0].iter().zip(&gradient).enumerate() {
            assert_eq!(next[i], (-rate).mul_add(grad, param), "weight {i}");
        }
        weights[0] = next;
        stacks.refresh()?;
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_w64_sgd_matches_the_fp64_stack() -> Result<()> {
    use crate::{Arm, engine::Engine};
    use std::num::NonZeroU16;

    let depth = NonZeroU16::new(2).unwrap();
    let arm = Arm::Capri64Stack(depth);
    let width = arm.width();
    let mut gpu = Engine::new(arm, 11)?;
    let initial = Initialization::EMBEDDING_HE.weights(11, width, depth.get().into())?;
    assert_eq!(gpu.params.read()?, initial);
    let plain = Plain::at_width(
        Placement::ROTATE90_W32_HIDDEN_NORM,
        &initial,
        depth.get().into(),
        width,
    );
    let batch = rows(48, 9);
    let (correct, loss) = gpu.score_in_batches(&batch)?;
    let reference: Vec<_> = batch.iter().map(|&row| plain.score(row)).collect();
    let expected_loss = reference.iter().map(|row| row.0).sum::<f64>() / batch.len() as f64;
    assert_eq!(correct, reference.iter().filter(|row| row.1).count());
    assert!(
        (loss - expected_loss).abs() < 1e-3,
        "{loss} vs {expected_loss}"
    );
    gpu.backward(batch.len())?;
    let gradient = gpu.gradients.read()?;
    let reference = plain.gradient(&batch, batch.len());
    let want = [plain.e_gradient(&batch, &reference), reference.matrices].concat();
    let error = relative(&gradient, &want);
    assert!(error < 5e-3, "relative gradient error {error}");
    let rate = 0.1f32;
    gpu.update_sgd(rate)?;
    for (i, next) in gpu.params.read()?.into_iter().enumerate() {
        assert_eq!(next, (-rate).mul_add(gradient[i], initial[i]), "weight {i}");
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_compact_stack_matches_the_fp64_stack() -> Result<()> {
    const DEPTH: usize = 2;
    const COUNT: usize = 512;
    let mask = Placement::ROTATE90_W32_HIDDEN_NORM;
    for d in [8, 16, 24] {
        let width = Width::new(d)?;
        let compact = Initialization::EMBEDDING_HE.weights(11, d, DEPTH)?;
        let padded = width.pad(compact.clone(), DEPTH);
        assert_eq!(width.compact(padded.clone(), DEPTH)?, compact);
        let mut stacks = Stacks::new(Cuda::new()?, 1, DEPTH, 0.5, Layout::Square)?;
        stacks.channel_mean = width.channel_mean();
        stacks.restart(0, &padded)?;
        stacks.begin(&[u32::from(mask.0)], &[0], &[1])?;
        stacks.refresh()?;
        let batch = rows(COUNT, 7);
        let heldout = rows(HALF, 8);
        let optimizer = AdamW {
            learning_rate: 0.02,
            embedding_decay: 0.03,
            weight_decay: 0.001,
        };
        let plan = AdamWPlan::trial("constant", 0.85, 0.99, 1e-4)?;
        let schedule = Schedule::new(
            &stacks.cuda,
            &[batch.clone()],
            &heldout,
            optimizer,
            Update::AdamW(plan),
        )?;
        let plain = Plain::at_width(mask, &compact, DEPTH, d);
        stacks.score(&schedule, 0, true)?;
        stacks.finish(0, &schedule, true)?;
        let (_, loss) = stacks.read_log(1)?.get(0, CHUNK as usize);
        let oracle = rows(HALF, 8)
            .into_iter()
            .map(|row| plain.score(row).0)
            .sum::<f64>()
            / HALF as f64;
        assert!(
            (loss - oracle).abs() < 1e-3,
            "width {d}: {loss} vs {oracle}"
        );

        stacks.train(&schedule, 0)?;
        stacks.update::<true>(&schedule, 0)?;
        let got = width.compact(stacks.gradients.read()?, DEPTH)?;
        let gradient = plain.gradient(&batch, COUNT);
        let want = [plain.e_gradient(&batch, &gradient), gradient.matrices].concat();
        let error = relative(&got, &want);
        assert!(error < 5e-3, "width {d}: relative gradient error {error}");
        let updated = width.compact(stacks.params.read()?, DEPTH)?;
        assert_eq!(updated.len(), width.parameters(DEPTH));
        for (i, (&param, &grad)) in compact.iter().zip(&got).enumerate() {
            let decay = if i < P * d {
                optimizer.embedding_decay
            } else {
                optimizer.weight_decay
            };
            let rate = optimizer.learning_rate as f32;
            let next = param * (1.0 - rate * decay) - rate * grad / (grad.abs() + plan.epsilon);
            assert!((updated[i] - next).abs() < 3e-6, "width {d}, weight {i}");
        }
    }
    Ok(())
}

/// A queue's cases, for comparing how it was trained.
#[derive(Default, PartialEq, Debug)]
struct Record {
    /// Step, right answers and loss, of each mask.
    steps: std::collections::BTreeMap<u16, Vec<(u32, usize, u64)>>,
    /// The bits of the best weights, and the step of a loss that was not finite.
    finished: std::collections::BTreeMap<u16, (Option<Vec<u32>>, Option<u32>)>,
    chunks: usize,
}

impl Cases for Record {
    fn observe(
        &mut self,
        mask: Placement,
        step: u32,
        correct: usize,
        loss: f64,
        seconds: f64,
    ) -> Result<()> {
        assert!(seconds >= 0.0);
        let steps = self.steps.entry(mask.0).or_default();
        assert!(steps.last().is_none_or(|previous| previous.0 < step));
        steps.push((step, correct, loss.to_bits()));
        Ok(())
    }

    fn nonfinite(&mut self, mask: Placement, step: u32) -> Result<()> {
        self.finished.entry(mask.0).or_default().1 = Some(step);
        Ok(())
    }

    fn finished(&mut self, mask: Placement, best: Option<Vec<f32>>) -> Result<()> {
        let best = best.map(|v| v.iter().map(|v| v.to_bits()).collect());
        self.finished.entry(mask.0).or_default().0 = best;
        Ok(())
    }

    fn chunk(&mut self, _updates: u32) -> Result<()> {
        self.chunks += 1;
        Ok(())
    }
}

fn train_queue(masks: &[u16], cap: u32, capacity: usize) -> Result<Record> {
    let pending: Pending = masks.iter().map(|&mask| Placement(mask)).collect();
    let mut record = Record::default();
    run(
        Shape::at_depth(4),
        11,
        cap,
        AdamW::ABMOD32_FAST,
        pending,
        capacity,
        &mut record,
    )?;
    record.chunks = 0;
    Ok(record)
}

/// What a mask does not depend on which others train at the same time, or on when it starts.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_masks_do_not_depend_on_their_slots() -> Result<()> {
    const CAP: u32 = 130;
    let masks = [0, 1, 4, 8, 12, 30, 64, 68, 100, 255, 256, 407, 511];
    let together = train_queue(&masks, CAP, 128)?;
    assert_eq!(together.steps.len(), masks.len());
    assert!(together.finished.values().all(|(best, _)| best.is_some()));
    for capacity in [1, 5] {
        let alone = train_queue(&masks, CAP, capacity)?;
        assert_eq!(alone.steps, together.steps);
        assert_eq!(alone.finished, together.finished);
    }
    // Each step is scored once, from the weights before any update to the last, and the best of
    // them, which is the first of the highest, is the mask's.
    for (mask, steps) in &together.steps {
        assert_eq!(steps.len(), CAP as usize + 1, "mask {mask}");
        assert!(steps.iter().enumerate().all(|(i, s)| s.0 as usize == i));
    }
    Ok(())
}

/// The engine's own splits and batches are those of the queue.
#[test]
fn schedules_have_the_batches_of_the_seed() {
    let split = Split::new(11);
    let mut sampler = Sampler::new(11);
    let batch: Vec<Row> = sampler.next().iter().map(|&i| split.train[i]).collect();
    assert_eq!(batch.len(), 512);
    assert_eq!(split.heldout.len(), HALF);
    let _ = Ptr::<f32>::new(0);
    assert!(P * W < 4096);
}

/// Weights that go wild after a huge step: a mask stops at its first loss that is not finite, with
/// the weights of the best step before it.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_masks_stop_at_a_loss_that_is_not_finite() -> Result<()> {
    let optimizer = AdamW {
        learning_rate: 1e30,
        ..AdamW::ABMOD32_FAST
    };
    let pending: Pending = [0, 1, 4, 511].iter().map(|&mask| Placement(mask)).collect();
    let mut record = Record::default();
    run(
        Shape::at_depth(2),
        11,
        20,
        optimizer,
        pending,
        3,
        &mut record,
    )?;
    assert_eq!(record.finished.len(), 4);
    for (mask, (best, nonfinite)) in &record.finished {
        let step = nonfinite.unwrap_or_else(|| panic!("mask {mask} did not stop"));
        // The steps before it are those that were scored, and the step itself is not.
        assert!(
            step >= 1 && record.steps[mask].len() == step as usize,
            "mask {mask}"
        );
        assert!(best.is_some(), "mask {mask}");
    }
    Ok(())
}

/// Weights that are not finite: a mask stops before any update, and has no weights.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_masks_stop_before_the_first_update() -> Result<()> {
    let depth = 2;
    let mut weights = initial(11, W, depth);
    weights[5 * W + 3] = f32::NAN;
    let pending: Pending = [0, 3, 64].iter().map(|&mask| Placement(mask)).collect();
    let mut record = Record::default();
    super::run::run_from(
        &weights,
        Shape::at_depth(depth),
        11,
        20,
        AdamW::ABMOD32_FAST,
        pending,
        8,
        &mut record,
    )?;
    assert_eq!(record.finished.len(), 3);
    for (mask, (best, nonfinite)) in &record.finished {
        assert_eq!(*nonfinite, Some(0), "mask {mask}");
        assert!(best.is_none(), "mask {mask}");
        assert!(!record.steps.contains_key(mask), "mask {mask}");
    }
    Ok(())
}

/// A mask that answers every equation stops at that step, and the others go on.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_masks_stop_when_they_are_right_everywhere() -> Result<()> {
    const CAP: u32 = 600;
    let pending: Pending = [12, 13, 68].iter().map(|&mask| Placement(mask)).collect();
    let mut record = Record::default();
    run(
        Shape::at_depth(1),
        11,
        CAP,
        AdamW::ABMOD32_FAST,
        pending,
        2,
        &mut record,
    )?;
    for (mask, steps) in &record.steps {
        let (last, correct, _) = *steps.last().unwrap();
        let stopped = correct == HALF;
        assert_eq!(last == CAP, !stopped, "mask {mask}");
        assert!(steps[..steps.len() - 1].iter().all(|step| step.1 < HALF));
    }
    assert!(
        record
            .steps
            .values()
            .any(|steps| steps.last().unwrap().1 == HALF)
    );
    Ok(())
}
