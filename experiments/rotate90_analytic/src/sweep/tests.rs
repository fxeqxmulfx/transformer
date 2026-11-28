use super::*;
use crate::{ResidualNorm, data::Split, engine::Engine};

fn test_directory() -> Result<std::path::PathBuf> {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    Ok(std::env::temp_dir().join(format!("rotate90-grid-test-{}-{nonce}", std::process::id())))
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
fn legacy_decay_results_require_an_explicit_reset() -> Result<()> {
    let legacy =
        "rotate90-w32-rms-v1\nseed=11\ncap=3000\nscore_every=1\nlr=0.1\nwd_e=0\nwd_a=0.0001\n";
    let current =
        "rotate90-w32-rms-v2\nseed=11\ncap=3000\nscore_every=1\nlr=0.1\nwd_e=0.0001\nwd_a=0.0001\n";
    for interrupted in [false, true] {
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
#[ignore = "requires NVIDIA CUDA"]
fn gpu_mask3_peak_weights_match_a_single_weight_decay() -> Result<()> {
    let dir = test_directory()?;
    let arm = Arm::Grid(Placement(3));
    run_queue(11, 40, &dir, 3..4)?;
    let explicit = AdamW::from_args(&["0.1".into(), "0.0001".into()], arm)?;
    let reference = run(arm, 11, 40, 1, &dir.join("control.csv"), explicit, |_| {
        Ok(())
    })?;
    assert!(reference.best_step > 0);
    assert_eq!(report::read_result(&dir.join("case-003"), 40)?, reference);
    assert!(fs::read(dir.join("case-003/best.f32"))? == fs::read(dir.join("best.f32"))?);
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
            |_| Ok(()),
        )?;
        let scores = |p: &Path| -> Result<Vec<String>> {
            Ok(fs::read_to_string(p)?
                .lines()
                .skip(1)
                .map(|row| row.rsplit_once(',').unwrap().0.to_owned())
                .collect())
        };
        assert_eq!(scores(&case.join("curve.csv"))?, scores(&legacy)?);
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
