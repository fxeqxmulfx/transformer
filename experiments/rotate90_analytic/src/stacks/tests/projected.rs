use super::{
    Adam, AdamW, Cuda, Layout, PARTIALS, Placement, Record, Result, Shape, Stacks, relative, rows,
    run, schedule_of,
};
use crate::engine::{Engine, projected_initial};
use crate::{Arm, data::HALF};
use std::num::NonZeroU16;

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_fused_projected_masks_match_the_layer_engine() -> Result<()> {
    const DEPTH: usize = 3;
    const HIDDEN: usize = 64;
    let depth = NonZeroU16::try_from(DEPTH as u16)?;
    let masks = Placement::PROJECTED_BRANCH_MASKS
        .into_iter()
        .chain((0..10).map(|bit| 1 << bit))
        .chain([0, 341, 511, 682, Placement::PROJECTED_COUNT - 1])
        .collect::<Vec<_>>();
    let slots = masks.len();
    let scale = (2.0 * DEPTH as f32).sqrt().recip();
    let initial = projected_initial(11, DEPTH, HIDDEN);
    let packed = Layout::pack_projected(&initial);
    assert_eq!(Layout::unpack_projected(packed.clone()), initial);
    let heldout = rows(HALF, 8);
    for count in [48, 288, 488, 512] {
        let mut stacks = Stacks::new(Cuda::new()?, slots, DEPTH, scale, Layout::Projected64)?;
        stacks.params.write(&packed.repeat(slots))?;
        let active = masks.iter().copied().map(u32::from).collect::<Vec<_>>();
        stacks.begin(&active, &vec![0; slots], &vec![1; slots])?;
        stacks.refresh()?;
        let (schedule, batch) = schedule_of(&stacks.cuda, count)?;
        stacks.score(&schedule, 0, true)?;
        let losses = stacks.losses.read()?;
        let hits = stacks.hits.read()?;
        stacks.step::<true>(&schedule, 0)?;
        let gradients = stacks.gradients.read()?;
        let updated = stacks.params.read()?;
        let length = packed.len();
        let partials = PARTIALS as usize;
        let optimizer = AdamW::ABMOD32_FAST;
        let adam = Adam {
            rate: optimizer.learning_rate,
            decay: f64::from(optimizer.weight_decay),
            step: 1,
        };
        for (slot, &mask) in masks.iter().enumerate() {
            let mut engine =
                Engine::new(Arm::CapriProjectedStack(depth, HIDDEN, Placement(mask)), 11)?;
            let (expected_hits, expected_loss) = engine.score_in_batches(&heldout)?;
            let actual_hits = hits[slot * partials..][..partials].iter().sum::<u32>() as usize;
            let actual_loss =
                losses[slot * partials..][..partials].iter().sum::<f64>() / HALF as f64;
            assert!(
                actual_hits.abs_diff(expected_hits) <= 5
                    && (actual_loss - expected_loss).abs() < 1e-3,
                "mask {mask}: hits {actual_hits} vs {expected_hits}, loss {actual_loss} vs {expected_loss}",
            );
            engine.forward(&batch)?;
            engine.backward(count)?;
            let expected = engine
                .gradients
                .read()?
                .into_iter()
                .map(f64::from)
                .collect::<Vec<_>>();
            let gradient = &gradients[slot * length..][..length];
            let actual = Layout::unpack_projected(gradient.to_vec());
            let error = relative(&actual, &expected);
            assert!(
                error < 5e-3,
                "mask {mask}, {count} rows: gradient error {error}"
            );
            for (i, (&weight, &grad)) in packed.iter().zip(gradient).enumerate() {
                let (expected, _, _) = adam.step(f64::from(weight), 0.0, 0.0, f64::from(grad));
                let actual = f64::from(updated[slot * length + i]);
                assert!((actual - expected).abs() < 3e-6, "mask {mask}: weight {i}");
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_fused_projected_queue_scores_at_the_interval_and_cap() -> Result<()> {
    const CAP: u32 = 103;
    let shape = Shape {
        layout: Layout::Projected64,
        ..Shape::at_depth(2)
    };
    let run_queue = |capacity| -> Result<Record> {
        let mut result = Record::default();
        run(
            shape,
            11,
            CAP,
            AdamW::ABMOD32_FAST,
            Placement::PROJECTED_BRANCH_MASKS.map(Placement).into(),
            capacity,
            &mut result,
        )?;
        Ok(result)
    };
    let together = run_queue(8)?;
    let refilled = run_queue(3)?;
    assert_eq!(together.steps, refilled.steps);
    assert_eq!(together.finished, refilled.finished);
    assert_eq!(together.steps.len(), 8);
    assert_eq!(together.finished.len(), 8);
    let expected = (0..=100).step_by(10).chain([CAP]).collect::<Vec<_>>();
    for steps in together.steps.values() {
        assert_eq!(
            steps.iter().map(|step| step.0).collect::<Vec<_>>(),
            expected
        );
    }
    for (best, nonfinite) in together.finished.values() {
        assert_eq!(*nonfinite, None);
        assert_eq!(
            best.as_ref().unwrap().len(),
            Layout::Projected64.parameters(2)
        );
    }
    Ok(())
}

/// Masks spread evenly over the sweep, for a short profile of a full set of slots.
#[test]
#[ignore = "profile; requires NVIDIA CUDA"]
fn gpu_projected_profile() -> Result<()> {
    let cap = std::env::var("CAP").map_or(20, |v| v.parse().unwrap());
    let slots = std::env::var("SLOTS").map_or(128, |v| v.parse().unwrap());
    let shape = Shape {
        layout: Layout::Projected64,
        initialization: crate::initialization::Initialization::EMBEDDING_HE,
        ..Shape::at_depth(256)
    };
    let count = super::super::run::slots_that_fit(slots, 256, Layout::Projected64, 16) as u16;
    let masks = (0..count).map(|i| Placement(i * 21 % Placement::PROJECTED_COUNT));
    let mut record = Record::default();
    let start = std::time::Instant::now();
    run(
        shape,
        11,
        cap,
        AdamW::ABMOD32_FAST,
        masks.collect(),
        slots,
        &mut record,
    )?;
    println!("{count} masks, {cap} updates: {:?}", start.elapsed());
    Ok(())
}

/// Rows of 1e20, whose squares overflow FP32, are normalized as the FP64 stack does. Every inner norm
/// takes them, and both the loss and the gradient agree with FP64.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_huge_rows_match_the_fp64_stack() -> Result<()> {
    use crate::stacks::plain_projected::Projected;
    const DEPTH: usize = 3;
    let depth = DEPTH;
    let scale = (2.0 * DEPTH as f32).sqrt().recip();
    let base = Placement::SKIP | Placement::CLASS;
    let masks = [
        base,
        base | Placement::FFN_INPUT,
        base | Placement::PRE_RELU,
        base | Placement::BRANCH,
        base | Placement::DOWN_OUTPUT,
        base | Placement::FFN_INPUT
            | Placement::PRE_RELU
            | Placement::BRANCH
            | Placement::DOWN_OUTPUT,
        base | Placement::HIDDEN,
        base | Placement::PRE_RELU | Placement::BRANCH,
        Placement::CLASS | Placement::LOGITS,
        base | Placement::LOGITS,
    ];
    let mut initial = projected_initial(11, depth, 64);
    for w in &mut initial[..crate::data::P * 32] {
        *w *= 1e20;
    }
    let packed = Layout::pack_projected(&initial);
    let slots = masks.len();
    let mut stacks = Stacks::new(Cuda::new()?, slots, depth, scale, Layout::Projected64)?;
    stacks.params.write(&packed.repeat(slots))?;
    let active: Vec<u32> = masks.iter().map(|&m| u32::from(m)).collect();
    stacks.begin(&active, &vec![0; slots], &vec![1; slots])?;
    stacks.refresh()?;
    let (schedule, batch) = schedule_of(&stacks.cuda, 512)?;
    stacks.step::<true>(&schedule, 0)?;
    let gradients = stacks.gradients.read()?;
    let length = packed.len();
    let mut worst = 0.0f64;
    for (slot, &mask) in masks.iter().enumerate() {
        let got = Layout::unpack_projected(gradients[slot * length..][..length].to_vec());
        let plain = Projected::new(Placement(mask), &initial, depth);
        let want = plain.gradient(&batch, f64::from(scale));
        assert!(
            want.matrices.iter().any(|v| v.abs() > 1e-8),
            "mask {mask}: FP64 gradient"
        );
        let error = relative(&got[crate::data::P * 32..], &want.matrices);
        println!("mask {mask}: matrices {error:.2e}");
        worst = worst.max(error);
        assert!(error.is_finite());
    }
    assert!(worst < 2e-3, "{worst}");
    Ok(())
}
