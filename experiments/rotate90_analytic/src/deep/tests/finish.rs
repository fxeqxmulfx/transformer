//! The bookkeeping of an update: the log and the end of a run.
use super::train::differ;
use super::*;
use crate::batch::{Batches, Scalars, pack};

/// The sum of losses as `finish` adds them: batches of 512 in FP64, in order.
fn total(losses: &[f32]) -> f64 {
    losses
        .chunks(512)
        .map(|batch| batch.iter().map(|&v| f64::from(v)).fold(0.0, |a, b| a + b))
        .fold(0.0, |a, b| a + b)
}

fn small() -> Result<(Stack, Buffer<u32>, Vec<Row>)> {
    let split = Split::new(11);
    let arm = Arm::Abmod32Stack(3u16.try_into()?);
    let initial = crate::data::initial(11, 32, 3);
    let stack = Stack::new(Cuda::new()?, arm.stack_scale(), &initial)?;
    let heldout = stack.cuda.upload(&pack(&split.heldout))?;
    Ok((stack, heldout, split.train))
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_finish_logs_the_sum_of_losses_and_the_right_answers() -> Result<()> {
    let (stack, heldout, _) = small()?;
    for column in [0u32, 3, 99] {
        stack.score(&heldout, HALF)?;
        let losses = stack.losses.part(..HALF).unwrap().read()?;
        let hits = stack.hits.read()?[0];
        stack.finish(HALF, column)?;
        let (counts, totals) = stack.log(column as usize + 1)?;
        assert_eq!(counts[column as usize], hits);
        assert_eq!(
            totals[column as usize].to_bits(),
            total(&losses).to_bits(),
            "column {column}"
        );
        assert_eq!(stack.hits.read()?[0], 0, "the counter starts at zero");
        assert_eq!(stack.done.read()?[0], 0);
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_finish_ends_a_run_that_is_right_or_not_finite() -> Result<()> {
    let (mut stack, _, _) = small()?;
    let mut finish = |losses: &[f32], right: u32| -> Result<u32> {
        stack
            .losses
            .part_mut(..losses.len())
            .unwrap()
            .write(losses)?;
        stack.hits.write(&[right])?;
        stack.done.zero()?;
        stack.finish(losses.len(), 0)?;
        stack.cuda.sync()?;
        Ok(stack.done.read()?[0])
    };
    let mut losses: Vec<f32> = (0..HALF).map(|i| 1.0 + (i % 7) as f32).collect();
    assert_eq!(finish(&losses, 4655)?, 0);
    assert_eq!(finish(&losses, 4656)?, 1);
    for place in [0, 511, 512, 4655] {
        let kept = losses[place];
        for wrong in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            losses[place] = wrong;
            assert_eq!(finish(&losses, 0)?, 1, "row {place}, {wrong}");
        }
        losses[place] = kept;
    }
    assert_eq!(finish(&losses, 0)?, 0);
    Ok(())
}

/// An update after the run is done leaves the weights, the moments and the copies as they are.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_updates_of_a_finished_run_do_nothing() -> Result<()> {
    let (mut stack, heldout, train) = small()?;
    let batch: Vec<Row> = train[..512].to_vec();
    let batches = Batches::new(&stack.cuda, std::slice::from_ref(&batch))?;
    let scalars = Scalars::new(1, AdamW::ABMOD32_FAST);
    stack.train(batches.at(0))?;
    stack.update::<false>(batches.at(0), &scalars)?;
    stack.score(&heldout, HALF)?;
    stack.finish(HALF, 0)?;
    let state = |stack: &Stack| -> Result<Vec<Vec<f32>>> {
        Ok(vec![
            stack.params.read()?,
            stack.moments.read()?,
            stack.variances.read()?,
            stack.classes.read()?,
        ])
    };
    let before = state(&stack)?;
    stack.done.write(&[1])?;
    stack.train(batches.at(0))?;
    stack.update::<false>(batches.at(0), &scalars)?;
    let after = state(&stack)?;
    for (name, (got, want)) in ["params", "moments", "variances", "classes"]
        .iter()
        .zip(after.iter().zip(&before))
    {
        differ(name, got, want);
    }
    // The flag is what stopped it: without it the same update changes the weights.
    stack.done.zero()?;
    stack.train(batches.at(0))?;
    stack.update::<false>(batches.at(0), &scalars)?;
    assert_ne!(stack.params.read()?, before[0]);
    Ok(())
}

/// Many short chunks of updates and scores leave the same weights, losses and counts as reading
/// the scores after each update.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_stack_chunks_match_one_update_at_a_time() -> Result<()> {
    let split = Split::new(11);
    let arm = Arm::Abmod32Stack(16u16.try_into()?);
    let initial = crate::data::initial(11, 32, 16);
    let updates = 30u32;
    let mut sampler = Sampler::new(11);
    let batches: Vec<Vec<Row>> = (0..updates)
        .map(|_| sampler.next().iter().map(|&i| split.train[i]).collect())
        .collect();
    let mut one = Stack::new(Cuda::new()?, arm.stack_scale(), &initial)?;
    let many = Stack::new(Cuda::new()?, arm.stack_scale(), &initial)?;
    let heldout = one.cuda.upload(&pack(&split.heldout))?;
    let heldout_many = many.cuda.upload(&pack(&split.heldout))?;
    let mut scores = Vec::new();
    let loaded = Batches::new(&one.cuda, &batches)?;
    for step in 0..updates as usize {
        let batch = loaded.at(step);
        one.train(batch)?;
        one.update::<false>(batch, &Scalars::new(step as u32 + 1, AdamW::ABMOD32_FAST))?;
        scores.push(one.evaluate(&heldout, HALF)?);
    }
    let loaded = Batches::new(&many.cuda, &batches)?;
    for step in 0..updates as usize {
        let batch = loaded.at(step);
        many.train(batch)?;
        many.update::<false>(batch, &Scalars::new(step as u32 + 1, AdamW::ABMOD32_FAST))?;
        many.score(&heldout_many, HALF)?;
        many.finish(HALF, step as u32)?;
    }
    many.cuda.sync()?;
    let (counts, totals) = many.log(updates as usize)?;
    for (step, &(correct, loss)) in scores.iter().enumerate() {
        assert_eq!(counts[step] as usize, correct, "update {step}");
        let got = totals[step] / HALF as f64;
        assert_eq!(got.to_bits(), loss.to_bits(), "update {step}");
    }
    differ("weights", &many.params.read()?, &one.params.read()?);
    Ok(())
}
