//! The replay against the host's loop of an update at a time, which it replaces. The grid's
//! frequency gradients stay far below the clipping norm of one (0.11 at most over 25 updates of
//! seven masks at depth 32), so `clip` is checked on its own on every branch.
use super::super::{BATCH, Case, Device, Example, LENGTH, split};
use super::{Gpu, Replay, SLOTS, kernels};
use crate::engine::{Engine, Result, RotaryContext, Shape};
use crate::random::Random;
use kernite_cuda::{Cuda, Grid};

/// `Engine::adamw_with_profile`'s clipping group, as the host applies it.
fn host_clip(gradient: &mut [f32]) -> bool {
    let norm = gradient
        .iter()
        .map(|&g| f64::from(g).powi(2))
        .sum::<f64>()
        .sqrt();
    if !norm.is_finite() {
        return false;
    }
    if norm > 1.0 {
        gradient.iter_mut().for_each(|g| *g /= norm as f32);
    }
    true
}

#[test]
#[ignore = "requires CUDA"]
fn clip_matches_the_host_group_on_each_branch() -> Result<()> {
    let cuda = Cuda::new()?;
    let k = kernels::Kernels::load(&cuda)?;
    let slot = 3;
    let mut now = cuda.alloc::<u32>(1)?;
    now.write(&[slot as u32])?;
    let ramp = |scale: f32| {
        (0..16)
            .map(|i| scale * (i as f32 - 7.5))
            .collect::<Vec<_>>()
    };
    let with = |at: usize, value: f32| {
        let mut g = ramp(0.01);
        g[at] = value;
        g
    };
    let cases = [
        ramp(0.01),
        ramp(0.7),
        ramp(1e30),
        with(5, f32::INFINITY),
        with(0, f32::NAN),
        with(15, f32::MAX),
    ];
    for case in cases {
        let mut expected = case.clone();
        let finite = host_clip(&mut expected);
        let mut gradient = cuda.upload(&case)?;
        let mut flags = cuda.alloc::<u32>(SLOTS)?;
        flags.write(&[7; SLOTS])?;
        // SAFETY: the gradient holds 16 floats, the flags a slot each, and `now` the slot.
        unsafe { k.clip(Grid::new(1, 1), gradient.ptr(), flags.ptr(), now.ptr(), 16)? };
        let flags = flags.read()?;
        assert_eq!(flags[slot], u32::from(!finite), "{case:?}");
        assert!(flags.iter().enumerate().all(|(i, &f)| i == slot || f == 7));
        let got = gradient.read()?;
        if finite {
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&got), bits(&expected), "{case:?}");
        }
        gradient.write(&case)?;
    }
    Ok(())
}

/// The held-out score of `evaluate` before the replay: a forward pass and two reads per chunk.
fn host_score(engine: &mut Engine, held_out: &[Example]) -> Result<(usize, u64)> {
    let mut correct = 0;
    let mut loss = 0.0;
    for batch in held_out.chunks(BATCH) {
        let tokens: Vec<_> = batch.iter().flat_map(|&[a, b, _]| [a, b]).collect();
        let labels: Vec<_> = batch.iter().flat_map(|&[.., q]| [u32::MAX, q]).collect();
        engine.forward(&tokens, &labels, batch.len(), LENGTH)?;
        let predictions = engine.predictions.part(..tokens.len()).unwrap().read()?;
        correct += predictions
            .as_chunks::<LENGTH>()
            .0
            .iter()
            .zip(batch)
            .filter(|(prediction, row)| prediction[1] == row[2])
            .count();
        loss += engine
            .losses(tokens.len())?
            .into_iter()
            .map(f64::from)
            .sum::<f64>();
    }
    Ok((correct, (loss / held_out.len() as f64).to_bits()))
}

/// Twenty-five updates of a depth-3 case of `mask`, replayed and made one at a time, give the same bits.
fn check_replay(mask: u16) -> Result<()> {
    const UPDATES: u32 = 25;
    let shape = Shape {
        vocab: 97,
        width: 32,
        heads: 1,
        layers: 3,
        max_batch: BATCH,
        max_length: LENGTH,
        ffn_width: None,
        middle_passes: 1,
    };
    let seed = 17;
    let (train, held_out) = split(seed);
    let stream = Cuda::new()?.stream_apart(false)?;
    {
        let mut host = Engine::milli_attention_norms(shape, seed, mask)?;
        let mut replayed = Engine::milli_attention_norms(shape, seed, mask)?;
        let batch_rows = [BATCH * LENGTH, train.len() % BATCH * LENGTH];
        let mut replay = Replay::new(&mut replayed, &stream, &held_out, &batch_rows)?;
        let mut sampler = Random::words(&[seed, 0x62617463]);
        let mut order: Vec<_> = (0..train.len()).collect();
        let mut start = order.len();
        let mut scores = vec![(host_score(&mut host, &held_out)?, 0)];
        let score = replay.score(&stream, &held_out)?;
        let mut replayed_scores = vec![((score.0, score.1.to_bits()), 0)];
        let mut losses = Vec::new();
        for step in 1..=UPDATES {
            if start == order.len() {
                sampler.shuffle(&mut order);
                start = 0;
            }
            let end = (start + BATCH).min(order.len());
            let batch: Vec<_> = order[start..end].iter().map(|&i| train[i]).collect();
            start = end;
            let rate = 0.01 * step.min(10) as f32 / 10.0;
            let tokens: Vec<_> = batch.iter().flat_map(|&[a, b, _]| [a, b]).collect();
            let labels: Vec<_> = batch.iter().flat_map(|&[.., q]| [u32::MAX, q]).collect();
            let shaped = host.forward_batch(
                &tokens,
                &labels,
                batch.len(),
                LENGTH,
                RotaryContext::<2>::Linear,
            )?;
            losses.push(host.mean_loss(&labels)?.to_bits());
            host.backward(shaped)?;
            assert!(host.adamw_with_profile::<true>(step, rate)?);
            replay.stage(step, &batch, rate);
            replay.launch(&stream, step)?;
            stream.sync()?;
            let (loss, finite) = replay.outcome(step);
            assert!(finite);
            assert_eq!(
                loss.to_bits(),
                losses[step as usize - 1],
                "mask {mask}, update {step}"
            );
            if step % SLOTS as u32 == 0 || step == UPDATES {
                scores.push((host_score(&mut host, &held_out)?, step));
                let score = replay.score(&stream, &held_out)?;
                replayed_scores.push(((score.0, score.1.to_bits()), step));
            }
        }
        assert_eq!(scores, replayed_scores, "mask {mask}");
        let bits = |engine: &Engine| -> Result<Vec<u32>> {
            Ok(engine.weights()?.into_iter().map(f32::to_bits).collect())
        };
        assert!(
            bits(&host)? == bits(&replayed)?,
            "mask {mask}: weights differ"
        );
    }
    Ok(())
}

macro_rules! replays {
    ($($name:ident: $mask:expr,)*) => {
        $(
            #[test]
            #[ignore = "requires CUDA"]
            fn $name() -> Result<()> {
                check_replay($mask)
            }
        )*
    };
}

replays! {
    replay_gives_the_bits_without_norms: 0,
    replay_gives_the_bits_of_query_and_key_norms: 24,
    replay_gives_the_bits_of_mask_2559: 2559,
    replay_gives_the_bits_of_joint_norms_and_scores_after: 4096 | 2048 | 64,
    replay_gives_the_bits_of_scores_before: 8192 | 24 | 7,
    replay_gives_the_bits_of_normalized_query_and_key_inputs: 1536 | 416,
    replay_gives_the_bits_of_a_normalized_value_input: 1537 | 4096 | 8192,
}

/// A score and an update by each graph of a depth-1 case of `mask`: every kernel of the grid's
/// replay once or a few times, small enough for compute-sanitizer's slower tools, whose racecheck
/// takes some fourteen minutes for one of the tests above.
fn check_small(mask: u16) -> Result<()> {
    let case = Case {
        mask,
        depth: 1,
        seed: 17,
    };
    let stream = Cuda::new()?.stream_apart(false)?;
    let mut gpu = Gpu::with_activation(case, &stream, false)?;
    let (train, held_out) = split(case.seed);
    let (correct, loss) = gpu.score(&held_out)?;
    assert!(correct <= held_out.len() && loss.is_finite());
    let last = train.len() / BATCH * BATCH;
    let work = [
        (train[..BATCH].to_vec(), 0.001),
        (train[last..].to_vec(), 0.002),
    ];
    for (loss, finite) in gpu.updates(1, &work)? {
        assert!(loss.is_finite() && finite, "mask {mask}");
    }
    Ok(())
}

macro_rules! small {
    ($($name:ident: $mask:expr,)*) => {
        $(
            #[test]
            #[ignore = "requires CUDA"]
            fn $name() -> Result<()> {
                check_small($mask)
            }
        )*
    };
}

small! {
    small_case_without_norms: 0,
    small_case_of_query_and_key_norms: 24,
    small_case_of_mask_2559: 2559,
    small_case_of_joint_norms_and_scores_after: 4096 | 2048 | 64,
    small_case_of_scores_before: 8192 | 24 | 7,
    small_case_of_normalized_query_and_key_inputs: 1536 | 416,
    small_case_of_a_normalized_value_input: 1537 | 4096 | 8192,
}
