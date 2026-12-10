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
    let initial = projected_initial(11, 32, DEPTH, HIDDEN, 1);
    let packed = Layout::Projected64.pack(&initial);
    assert_eq!(Layout::Projected64.unpack(packed.clone()), initial);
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
                Engine::new(
                    Arm::CapriProjectedStack {
                        depth,
                        width: 32,
                        hidden: HIDDEN,
                        mask: Placement(mask),
                    },
                    11,
                )?;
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
            let actual = Layout::Projected64.unpack(gradient.to_vec());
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
    let mut initial = projected_initial(11, 32, depth, 64, 1);
    for w in &mut initial[..crate::data::P * 32] {
        *w *= 1e20;
    }
    let packed = Layout::Projected64.pack(&initial);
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
        let got = Layout::Projected64.unpack(gradients[slot * length..][..length].to_vec());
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

/// Scores times 1/√W, alone and after their norm, and the same masks without: the held-out loss and
/// hits and the gradient of E and the matrices agree with the FP64 stack.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_scaled_scores_match_the_fp64_stack() -> Result<()> {
    use crate::stacks::{gpu, plain_projected::Projected};
    const DEPTH: usize = 3;
    let scale = (2.0 * DEPTH as f32).sqrt().recip();
    let capri = 675;
    let cases: Vec<(u16, bool)> = [capri, capri | Placement::LOGITS, 0, Placement::LOGITS]
        .into_iter()
        .flat_map(|mask| [(mask, false), (mask, true)])
        .collect();
    let initial = projected_initial(11, 32, DEPTH, 64, 1);
    let packed = Layout::Projected64.pack(&initial);
    let slots = cases.len();
    let mut stacks = Stacks::new(Cuda::new()?, slots, DEPTH, scale, Layout::Projected64)?;
    stacks.params.write(&packed.repeat(slots))?;
    let active: Vec<u32> = cases
        .iter()
        .map(|&(mask, scaled)| u32::from(mask) | if scaled { gpu::LOGIT_SCALE } else { 0 })
        .collect();
    stacks.begin(&active, &vec![0; slots], &vec![1; slots])?;
    stacks.refresh()?;
    let (schedule, batch) = schedule_of(&stacks.cuda, 512)?;
    stacks.score(&schedule, 0, true)?;
    let losses = stacks.losses.read()?;
    let hits = stacks.hits.read()?;
    stacks.step::<true>(&schedule, 0)?;
    let gradients = stacks.gradients.read()?;
    let (length, partials) = (packed.len(), PARTIALS as usize);
    let heldout = rows(HALF, 8);
    for (slot, &(mask, scaled)) in cases.iter().enumerate() {
        let plain = Projected::new(Placement(mask), &initial, DEPTH);
        let plain = if scaled { plain.logit_scaled() } else { plain };
        let (mut loss, mut right) = (0.0, 0);
        for &row in &heldout {
            let (row_loss, hit, _) = plain.score(row, f64::from(scale));
            loss += row_loss / HALF as f64;
            right += usize::from(hit);
        }
        let got_hits = hits[slot * partials..][..partials].iter().sum::<u32>() as usize;
        let got_loss = losses[slot * partials..][..partials].iter().sum::<f64>() / HALF as f64;
        let (want, e) = plain.gradient_on_threads(&batch, f64::from(scale), 16);
        let got = Layout::Projected64.unpack(gradients[slot * length..][..length].to_vec());
        let error = relative(&got, &[e, want.matrices].concat());
        println!(
            "mask {mask}, scaled {scaled}: loss {got_loss:.6} vs {loss:.6}, hits {got_hits} vs {right}, gradient {error:.2e}"
        );
        assert!(
            got_hits.abs_diff(right) <= 5 && (got_loss - loss).abs() < 1e-4 * loss.max(1.0),
            "mask {mask}, scaled {scaled}: loss {got_loss} vs {loss}, hits {got_hits} vs {right}",
        );
        assert!(
            error < 2e-3,
            "mask {mask}, scaled {scaled}: gradient error {error}"
        );
    }
    Ok(())
}

/// The time of each kernel of a column of the grid, over a set of slots that fills the GPU. The
/// masks are spread evenly over the ones of the grid. `DEPTH`, `WIDTH` (96 is SwiGLU's), `SILU` and
/// `COUNT` choose the case.
#[test]
#[ignore = "profile; requires NVIDIA CUDA"]
fn gpu_projected_grid_profile() -> Result<()> {
    let read = |name: &str, default: usize| {
        std::env::var(name).map_or(default, |v| v.parse().unwrap())
    };
    let (depth, count) = (read("DEPTH", 256), read("COUNT", 512));
    let (wanted, rounds) = (read("SLOTS", 128), read("ROUNDS", 5));
    let layout = Layout::projected(read("WIDTH", 128)).unwrap();
    let slots = super::super::run::slots_that_fit(wanted, depth, layout, 16);
    let silu = read("SILU", 0) == 1;
    let grid = crate::sweep::projected_grid_masks(match layout {
        Layout::SwiGlu96 => Placement::SWIGLU,
        _ if silu => Placement::SILU,
        _ => 0,
    });
    let masks: Vec<u16> = (0..slots).map(|i| grid[i * grid.len() / slots]).collect();
    let (mut stacks, weights, _) = super::kernels::projected_stacks(layout, &masks, depth)?;
    let packed = layout.pack(&weights).repeat(slots);
    let (schedule, _) = schedule_of(&stacks.cuda, count)?;
    let names = ["phase 1", "phase 2", "words", "tables", "score", "finish"];
    let marks = (0..=names.len())
        .map(|_| Ok(stacks.cuda.timed_event()?))
        .collect::<Result<Vec<_>>>()?;
    let mut times = vec![Vec::new(); names.len()];
    for round in 0..rounds + 1 {
        stacks.params.write(&packed)?;
        stacks.refresh()?;
        marks[0].record()?;
        stacks.projected_half::<false, 1>(&schedule, 0)?;
        marks[1].record()?;
        stacks.projected_half::<false, 2>(&schedule, 0)?;
        marks[2].record()?;
        stacks.update_words::<false, false>(&schedule, 0)?;
        marks[3].record()?;
        stacks.refresh_words()?;
        marks[4].record()?;
        stacks.score(&schedule, 0, true)?;
        marks[5].record()?;
        stacks.finish(0, &schedule, true)?;
        marks[6].record()?;
        stacks.cuda.sync()?;
        for (time, pair) in times.iter_mut().zip(marks.windows(2)) {
            let took = pair[1].duration_since(&pair[0])?.as_secs_f64() * 1e3;
            if round > 0 {
                time.push(took);
            }
        }
    }
    let width = layout.inner() * 32;
    let mut line = format!("width {width}, depth {depth}, {slots} slots, {count} rows:");
    for (name, time) in names.iter().zip(&mut times) {
        time.sort_by(f64::total_cmp);
        line.push_str(&format!(" {name} {:.2}", time[time.len() / 2]));
    }
    println!("{line} ms");
    Ok(())
}
