use super::*;
use crate::data::{HALF, Sampler, Split};
use crate::{AdamW, Arm, ResidualNorm, engine::Engine};
use std::num::NonZeroU16;

fn test_directory() -> Result<std::path::PathBuf> {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    Ok(std::env::temp_dir().join(format!("rotate90-grid-test-{}-{nonce}", std::process::id())))
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_projected_sweep_enumerates_every_mask() -> Result<()> {
    let dir = test_directory()?;
    let depth = NonZeroU16::MIN;
    run_projected_norms(depth, 11, 1, &dir, 64, Vec::new(), false)?;
    let summary = fs::read_to_string(dir.join("summary.csv"))?;
    let mut lines = summary.lines();
    assert!(lines.next().unwrap().ends_with(",down_output"));
    let masks = lines
        .map(|line| line.split_once(',').unwrap().0.parse::<u16>())
        .collect::<std::result::Result<Vec<_>, _>>()?;
    assert_eq!(masks, (0..1024).collect::<Vec<_>>());
    assert!(fs::read_to_string(dir.join("report.md"))?.contains("Completed 1024/1024"));
    run_projected_norms(depth, 11, 1, &dir, 64, Vec::new(), false)?;
    assert_eq!(fs::read_to_string(dir.join("summary.csv"))?, summary);
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn projected_grid_options_choose_depths_activations_and_width() {
    let grid = |args: &str| {
        let args: Vec<String> = args.split_whitespace().map(str::to_owned).collect();
        depth::ProjectedGrid::from_args(&args)
    };
    let whole = grid("").unwrap();
    assert_eq!(whole, grid("--depths 128,256,512 --activations relu,silu,swiglu").unwrap());
    let small = grid("--depths 32,64,128 --activations relu --ffn-width 32").unwrap();
    assert_ne!(small, whole);
    assert_eq!(small, grid("--ffn-width 32 --activations relu --depths 32,64,128").unwrap());
    let reusing = grid("--depths 32,64,128 --activations relu --ffn-width 32 --reuse old").unwrap();
    assert_ne!(small, reusing);
    for wrong in [
        "--depths",
        "--depths 0",
        "--widths 32",
        "--reuse",
        "--activations tanh",
        "--ffn-width 32",
        "--activations relu --ffn-width 96",
        "--activations swiglu --ffn-width 128",
        "--activations relu --ffn-width 256",
    ] {
        assert!(grid(wrong).is_err(), "{wrong}");
    }
}

#[test]
fn projected_grid_pairs_raw_and_normalized_embeddings() {
    let relu = depth::projected_grid_masks(0);
    let silu = depth::projected_grid_masks(Placement::SILU);
    assert_eq!(relu.len(), 4096);
    assert_eq!(silu.len(), relu.len());
    let swiglu = depth::projected_grid_masks(Placement::SWIGLU);
    assert_eq!(swiglu.len(), relu.len());
    assert!(relu.windows(2).all(|pair| pair[0] < pair[1]));
    for ((&r, &s), &g) in relu.iter().zip(&silu).zip(&swiglu) {
        assert_eq!(r & (Placement::SILU | Placement::SWIGLU), 0);
        assert_eq!(s, r | Placement::SILU);
        assert_eq!(g, r | Placement::SWIGLU);
        // One switch: all three embedding rows or none.
        let on = [Placement::NUMERATOR, Placement::DENOMINATOR, Placement::CLASS]
            .map(|bit| Placement(r).has(bit));
        assert!(on == [false; 3] || on == [true; 3], "mask {r}");
        // Its partner differs in the switch only.
        assert!(relu.binary_search(&(r ^ Placement::EMBEDDINGS)).is_ok(), "mask {r}");
    }
    // The switch, and each of the others on its own, is on in half of the grid.
    for bit in [
        Placement::EMBEDDINGS,
        Placement::OPERAND_SUM,
        Placement::AFTER_GAIN,
        Placement::NO_GAIN,
    ] {
        let on = relu.iter().filter(|&&mask| mask & bit != 0).count();
        assert_eq!(on, 2048, "bit {bit}");
    }
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_projected_grid_sample_resumes_without_checkpoints() -> Result<()> {
    let dir = test_directory()?;
    for depth in [128, 256, 512] {
        for (activation, width) in [(0, 128), (Placement::SILU, 128), (Placement::SWIGLU, 96)] {
            let masks = [
                activation,
                activation | Placement::EMBEDDINGS,
                activation | Placement::POST_ADD,
                activation | Placement::OPERAND_SUM,
                activation | Placement::EMBEDDINGS | Placement::OPERAND_SUM,
                activation | Placement::AFTER_GAIN,
                activation | Placement::POST_ADD | Placement::OPERAND_SUM | Placement::AFTER_GAIN,
                activation | Placement::NO_GAIN,
            ];
            let run = dir.join(format!("d{depth}-a{activation}"));
            let train = || {
                let depth = depth.try_into()?;
                depth::run_projected(
                    depth, 11, 2, &run, width, &masks, true, false, None, None, false,
                )
            };
            train()?;
            let summary = fs::read_to_string(run.join("summary.csv"))?;
            let columns = if activation == Placement::SWIGLU {
                ",post_add,operand_sum,silu,after_gain,no_gain,swiglu"
            } else {
                ",post_add,operand_sum,silu,after_gain,no_gain"
            };
            assert!(summary.lines().next().unwrap().ends_with(columns));
            assert_eq!(summary.lines().count(), 1 + masks.len());
            assert!(fs::read_to_string(run.join("protocol.txt"))?.contains("save_checkpoints=false"));
            for mask in masks {
                let case = run.join(format!("case-{mask:03}"));
                assert!(!case.join("best.f32").exists());
                let stats = report::read_stack_result(&case, 2, None, true, 10)?;
                // A stack without the gain, or of SwiGLU, whose gate and value multiply, may leave FP32
                // in its first updates.
                let wild = mask & (Placement::NO_GAIN | Placement::SWIGLU) != 0;
                assert!(stats.step == 2 || (wild && stats.nonfinite_at.is_some()));
            }
            train()?;
            assert_eq!(fs::read_to_string(run.join("summary.csv"))?, summary);
        }
    }
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn reset_clears_the_selected_idle_queue_and_recovers_from_interruption() -> Result<()> {
    let dir = test_directory()?;
    reset(11, 3000, &dir)?;
    assert!(!dir.exists());
    fs::create_dir(&dir)?;
    fs::write(dir.join("notes"), "keep")?;
    assert!(reset(11, 3000, &dir).is_err());
    assert!(!dir.join("writer.lock").exists());

    run_queue(11, 3000, &dir, 0..0)?;
    let finished = dir.join("case-000");
    let active = dir.join("active");
    fs::create_dir(&finished)?;
    fs::write(finished.join("best.f32"), b"weights")?;
    fs::create_dir(&active)?;
    fs::write(active.join("curve.csv"), "partial")?;
    fs::write(dir.join("report.md"), "old report")?;
    assert!(reset(17, 3000, &dir).is_err());
    let lock = writer_lock(&dir)?;
    assert!(reset(11, 3000, &dir).is_err());
    drop(lock);
    fs::write(active.join("notes"), "keep")?;
    assert!(reset(11, 3000, &dir).is_err());
    fs::remove_file(active.join("notes"))?;
    assert_eq!(fs::read(finished.join("best.f32"))?, b"weights");
    assert_eq!(fs::read_to_string(dir.join("report.md"))?, "old report");

    reset(11, 3000, &dir)?;
    reset(11, 3000, &dir)?;
    assert!(!finished.exists() && !active.exists());
    assert_eq!(fs::read_to_string(dir.join("notes"))?, "keep");
    assert_eq!(
        fs::read_to_string(dir.join("summary.csv"))?.lines().count(),
        1
    );
    assert!(fs::read_to_string(dir.join("report.md"))?.contains("Completed 0/512"));

    fs::create_dir(&finished)?;
    fs::write(dir.join(reset::PENDING), "")?;
    run_queue(11, 3000, &dir, 0..0)?;
    assert!(!finished.exists() && !dir.join(reset::PENDING).exists());
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn legacy_results_require_an_explicit_reset() -> Result<()> {
    let legacies = [
        "rotate90-w32-rms-v1\nseed=11\ncap=3000\nscore_every=1\nlr=0.1\nwd_e=0\nwd_a=0.0001\n",
        "rotate90-w32-rms-v2\nseed=11\ncap=3000\nscore_every=1\nlr=0.1\nwd_e=0.0001\nwd_a=0.0001\n",
    ];
    let current =
        "rotate90-w32-rms-v3\nseed=11\ncap=3000\nscore_every=1\nlr=0.1\nwd_e=0.0001\nwd_a=0.0001\n";
    for (legacy, interrupted) in legacies.into_iter().flat_map(|l| [(l, false), (l, true)]) {
        let dir = test_directory()?;
        let case = dir.join("case-003");
        fs::create_dir_all(&case)?;
        fs::write(case.join("best.f32"), b"legacy")?;
        let manifest = dir.join("protocol.txt");
        fs::write(&manifest, legacy)?;
        assert!(run_queue(11, 3000, &dir, 0..0).is_err());
        assert_eq!(fs::read_to_string(&manifest)?, legacy);
        assert_eq!(fs::read(case.join("best.f32"))?, b"legacy");
        if interrupted {
            fs::write(dir.join(reset::PENDING), "")?;
        } else {
            reset(11, 3000, &dir)?;
        }
        run_queue(11, 3000, &dir, 0..0)?;
        assert_eq!(fs::read_to_string(manifest)?, current);
        assert!(!case.exists());
        assert!(fs::read_to_string(dir.join("report.md"))?.contains("wd(E)=0.0001, wd(A)=0.0001"));
        fs::remove_dir_all(dir)?;
    }
    Ok(())
}

#[test]
fn ties_keep_the_first_best_step() {
    let mut stats = Stats::default();
    stats.observe(0, 40);
    assert!(stats.observe(1, 4610));
    assert!(!stats.observe(2, 4609));
    assert!(!stats.observe(3, 4610));
    assert_eq!(
        (stats.best_step, stats.first99, stats.first100),
        (1, Some(1), None)
    );
}

#[test]
fn full_budget_curve_can_continue_after_the_first_perfect_score() -> Result<()> {
    let dir = test_directory()?;
    fs::create_dir(&dir)?;
    let layers = 16;
    let width = Width::new(16)?;
    let parameters = width.parameters(layers);
    let weight_bytes = parameters * size_of::<f32>();
    fs::File::create(dir.join("best.f32"))?.set_len(weight_bytes as u64)?;
    fs::write(
        dir.join("curve.csv"),
        format!(
            "{}\n0,0,{HALF},1,0\n1,{HALF},{HALF},0.1,1\n2,{HALF},{HALF},0.09,2\n",
            report::CURVE_HEADER
        ),
    )?;
    fs::write(
        dir.join("result.csv"),
        format!("{}\n2,{HALF},1,{HALF},1,1\n", report::STATS_HEADER),
    )?;

    let complete = report::read_stack_result(&dir, 2, Some(parameters), false, 1);
    let early_stop = report::read_stack_result(&dir, 2, Some(parameters), true, 1);
    let unfinished = report::read_stack_result(&dir, 3, Some(parameters), false, 1);
    let wrong_width = report::read_stack_result(&dir, 2, Some(Width::FULL.parameters(layers)), false, 1);
    assert!(report::read_stack_result(&dir, 2, None, false, 1).is_err());
    fs::remove_file(dir.join("best.f32"))?;
    assert_eq!(report::read_stack_result(&dir, 2, None, false, 1)?.step, 2);
    assert!(report::read_stack_result(&dir, 2, Some(parameters), false, 1).is_err());
    fs::remove_dir_all(dir)?;
    let stats = complete?;
    assert_eq!((stats.step, stats.first100), (2, Some(1)));
    assert!(early_stop.is_err());
    assert!(unfinished.is_err());
    assert!(wrong_width.is_err());
    Ok(())
}

/// What one mask gives when the single-model engine trains it alone.
struct Single {
    /// The curve without its times.
    rows: Vec<String>,
    stats: Stats,
    best: Vec<f32>,
}

/// Train a mask alone, as each case of the queue was trained before waves.
fn single(mask: u16, cap: u32, optimizer: AdamW) -> Result<Single> {
    let split = Split::new(11);
    let mut sampler = Sampler::new(11);
    let mut gpu = Engine::new(Arm::Grid(Placement(mask)), 11)?;
    let mut result = Single {
        rows: Vec::new(),
        stats: Stats::default(),
        best: Vec::new(),
    };
    for step in 0..=cap {
        if step > 0 {
            let batch: Vec<_> = sampler.next().iter().map(|&i| split.train[i]).collect();
            gpu.forward(&batch)?;
            gpu.backward(batch.len())?;
            gpu.update(step, optimizer)?;
        }
        let (correct, loss) = gpu.score(&split.heldout)?;
        result
            .rows
            .push(format!("{step},{correct},{HALF},{loss:.9}"));
        if result.stats.observe(step, correct) {
            result.best = gpu.params.read()?;
        }
        if correct == HALF {
            break;
        }
    }
    Ok(result)
}

/// The curve of a case without its times.
fn curve(path: &Path) -> Result<Vec<String>> {
    Ok(fs::read_to_string(path)?
        .lines()
        .skip(1)
        .map(|row| row.rsplit_once(',').unwrap().0.to_owned())
        .collect())
}

/// Compare the files of a case with the single-model engine, bit for bit.
fn assert_case(directory: &Path, mask: u16, cap: u32, reference: &Single) -> Result<()> {
    let case = directory.join(format!("case-{mask:03}"));
    assert_eq!(
        report::read_result(&case, cap)?,
        reference.stats,
        "mask {mask}"
    );
    assert!(
        curve(&case.join("curve.csv"))? == reference.rows,
        "mask {mask}"
    );
    let bytes: Vec<_> = reference
        .best
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert!(fs::read(case.join("best.f32"))? == bytes, "mask {mask}");
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_mask3_peak_weights_match_a_single_weight_decay() -> Result<()> {
    let dir = test_directory()?;
    run_queue(11, 40, &dir, 3..4)?;
    let arm = Arm::Grid(Placement(3));
    let explicit = AdamW::from_args(&["0.1".into(), "0.0001".into()], arm)?;
    let reference = single(3, 40, explicit)?;
    assert!(reference.stats.best_step > 0);
    assert_case(&dir, 3, 40, &reference)?;
    fs::remove_dir_all(dir)?;
    Ok(())
}

/// Waves across every switch, in a directory that several queues add to.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_waves_match_the_single_model_engine() -> Result<()> {
    const CAP: u32 = 40;
    let dir = test_directory()?;
    let queues = [
        0..6,
        12..13,
        27..33,
        48..49,
        64..66,
        120..134,
        256..260,
        448..449,
        508..512,
    ];
    for queue in &queues {
        run_queue(11, CAP, &dir, queue.clone())?;
    }
    let mut count = 0;
    for mask in queues.into_iter().flatten() {
        assert_case(&dir, mask, CAP, &single(mask, CAP, OPTIMIZER)?)?;
        count += 1;
    }
    println!("{count} cases agree with the single-model engine");
    fs::remove_dir_all(dir)?;
    Ok(())
}

/// Mask 72 answers all equations at update 350, so its wave goes on with the two others.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_masks_that_stop_early_leave_the_rest_of_their_wave_alone() -> Result<()> {
    const CAP: u32 = 400;
    let dir = test_directory()?;
    run_queue(11, CAP, &dir, 71..74)?;
    for mask in 71..74 {
        let reference = single(mask, CAP, OPTIMIZER)?;
        assert_eq!(reference.stats.first100.is_some(), mask == 72);
        assert_case(&dir, mask, CAP, &reference)?;
    }
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_restart_and_best_weights() -> Result<()> {
    let dir = test_directory()?;
    const CAP: u32 = 40;
    run_queue(11, CAP, &dir, 64..65)?;
    let first_curve = fs::read(dir.join("case-064/curve.csv"))?;
    let active = dir.join("active");
    fs::create_dir(&active)?;
    fs::write(
        active.join("curve.csv"),
        "incomplete case that must restart\n",
    )?;
    let lock = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(dir.join("writer.lock"))?;
    lock.try_lock()?;
    assert!(run_queue(11, CAP, &dir, 64..66).is_err());
    drop(lock);
    run_queue(11, CAP, &dir, 64..66)?;
    assert_eq!(first_curve, fs::read(dir.join("case-064/curve.csv"))?);
    assert_eq!(report::read_result(&dir.join("case-065"), CAP)?.step, CAP);
    assert_eq!(
        fs::read_to_string(dir.join("summary.csv"))?.lines().count(),
        3
    );
    assert!(fs::read_to_string(dir.join("report.md"))?.contains("Completed 2/512"));
    assert!(!active.exists());

    let split = Split::new(11);
    for (id, formula) in [
        (32, ResidualNorm::Branch),
        (64, ResidualNorm::Sum),
        (96, ResidualNorm::BranchAndSum),
    ] {
        if id != 64 {
            run_queue(11, CAP, &dir, id..id + 1)?;
        }
        let case = dir.join(format!("case-{id:03}"));
        let stats = report::read_result(&case, CAP)?;
        assert!(stats.best_step < stats.step && stats.best_correct > stats.correct);
        let legacy = dir.join(format!("control-{id}.csv"));
        crate::run(
            Arm::Abmod32RawInput(formula),
            11,
            CAP,
            1,
            &legacy,
            AdamW::ABMOD32_FAST,
        )?;
        assert_eq!(curve(&case.join("curve.csv"))?, curve(&legacy)?);
        let weights = fs::read(case.join("best.f32"))?;
        let weights: Vec<_> = weights
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let mut gpu = Engine::new(Arm::Grid(Placement(id)), 11)?;
        gpu.params.write(&weights)?;
        assert_eq!(gpu.score(&split.heldout)?.0, stats.best_correct);
    }
    fs::remove_dir_all(dir)?;
    Ok(())
}

/// Right answers of weights, as the single-model engine counts them.
fn fp32_score(layers: NonZeroU16, mask: u16, weights: &Path) -> Result<usize> {
    let bytes = fs::read(weights)?;
    let weights: Vec<_> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    let mut engine = Engine::new(Arm::GridStack(layers, Placement(mask)), 11)?;
    engine.params.write(&weights)?;
    Ok(engine.score(&Split::new(11).heldout)?.0)
}

/// The depth queue writes the cases it trains, keeps the ones it has, and starts the rest again.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_depth_queue_resumes_and_keeps_completed_cases() -> Result<()> {
    let dir = test_directory()?;
    let layers: NonZeroU16 = 4u16.try_into()?;
    const CAP: u32 = 90;
    depth::run_queue(layers, 11, CAP, &dir, 68..69)?;

    let case = dir.join("case-068");
    let saved_curve = fs::read(case.join("curve.csv"))?;
    let parameters = Width::FULL.parameters(usize::from(layers.get()));
    let stats = report::read_stack_result(&case, CAP, Some(parameters), true, 1)?;
    assert_eq!(stats.step, CAP);
    // The forward pass of the sweep is in BF16, which is not quite what the FP32 engine scores.
    let fp32 = fp32_score(layers, 68, &case.join("best.f32"))?;
    assert!(
        fp32.abs_diff(stats.best_correct) <= HALF / 50,
        "{fp32} {}",
        stats.best_correct
    );

    let manifest = fs::read_to_string(dir.join("protocol.txt"))?;
    assert!(manifest.contains("forward=bf16\nbackward=fp32\n"));
    let active = dir.join("active");
    fs::create_dir(&active)?;
    fs::write(active.join("curve.csv"), "partial")?;
    fs::write(active.join("nonfinite.txt"), "0\n")?;
    assert!(depth::run_queue(5u16.try_into()?, 11, CAP, &dir, 68..70).is_err());
    depth::run_queue(layers, 11, CAP, &dir, 68..70)?;
    assert_eq!(fs::read(case.join("curve.csv"))?, saved_curve);
    assert!(dir.join("case-069/curve.csv").exists());
    assert!(!dir.join("case-069/nonfinite.txt").exists());
    assert!(!active.exists());
    assert!(fs::read_to_string(dir.join("report.md"))?.contains("Completed 2/512"));
    assert_eq!(
        fs::read_to_string(dir.join("summary.csv"))?.lines().count(),
        3
    );

    let deeper = dir.join("depth64");
    let layers: NonZeroU16 = 64u16.try_into()?;
    depth::run_queue(layers, 11, 1, &deeper, 511..512)?;
    assert_eq!(
        report::read_stack_result(
            &deeper.join("case-511"),
            1,
            Some(Width::FULL.parameters(usize::from(layers.get()))),
            true,
            1,
        )?
        .step,
        1
    );
    fs::remove_dir_all(dir)?;
    Ok(())
}

/// A selected queue binds its checkpoints to the scale and mask set recorded in the protocol.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_depth_mask_selection_binds_scale_and_masks() -> Result<()> {
    let dir = test_directory()?;
    let depth = 2u16.try_into()?;
    let scale_depth = 8u16.try_into()?;
    run_depth_masks(depth, 11, 2, &dir, scale_depth, vec![92, 28])?;
    let curve = fs::read(dir.join("case-028/curve.csv"))?;
    assert!(fs::read_to_string(dir.join("report.md"))?.contains("Completed 2/2"));
    assert!(
        fs::read_to_string(dir.join("protocol.txt"))?.contains("scale_depth=8\nmasks=[28, 92]\n")
    );
    assert!(run_depth_masks(depth, 11, 2, &dir, depth, vec![28, 92]).is_err());
    assert!(run_depth_masks(depth, 11, 2, &dir, scale_depth, vec![28, 93]).is_err());
    run_depth_masks(depth, 11, 2, &dir, scale_depth, vec![28, 92])?;
    assert_eq!(fs::read(dir.join("case-028/curve.csv"))?, curve);
    assert!(!dir.join("case-093").exists());
    fs::remove_dir_all(dir)?;
    Ok(())
}

/// A mask that answers every equation stops early, and its curve ends at that update.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_depth_queue_stops_masks_that_are_right_everywhere() -> Result<()> {
    let dir = test_directory()?;
    let layers: NonZeroU16 = 1u16.try_into()?;
    const CAP: u32 = 600;
    // Mask 68 answers everything at update 535 with the current kernels.
    depth::run_queue(layers, 11, CAP, &dir, 64..72)?;
    let mut early = 0;
    for mask in 64..72 {
        let case = dir.join(format!("case-{mask:03}"));
        let parameters = Width::FULL.parameters(usize::from(layers.get()));
        let stats = report::read_stack_result(&case, CAP, Some(parameters), true, 1)?;
        let lines = fs::read_to_string(case.join("curve.csv"))?.lines().count();
        match stats.first100 {
            Some(step) => {
                early += 1;
                assert_eq!((stats.step, lines), (step, step as usize + 2));
                assert_eq!(stats.correct, HALF);
            }
            None => assert_eq!((stats.step, lines), (CAP, CAP as usize + 2)),
        }
        assert!(case.join("best.f32").exists());
    }
    assert!(early >= 1);
    fs::remove_dir_all(dir)?;
    Ok(())
}
