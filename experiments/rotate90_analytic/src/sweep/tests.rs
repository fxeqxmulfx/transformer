use super::*;
use crate::{ResidualNorm, data::Split, engine::Engine};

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
fn gpu_restart_and_best_weights() -> Result<()> {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    let dir =
        std::env::temp_dir().join(format!("rotate90-grid-test-{}-{nonce}", std::process::id()));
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
        let optimizer = AdamW {
            embedding_decay: 0.0,
            ..AdamW::ABMOD32_FAST
        };
        crate::run(
            Arm::Abmod32RawInput(formula),
            11,
            CAP,
            1,
            &legacy,
            optimizer,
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
