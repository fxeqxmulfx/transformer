use super::{OPTIMIZER, Placement, Width, atomic_write, protocol, wave::Output, writer_lock};
use crate::Result;
use std::{fs, io::ErrorKind, path::Path};

pub(super) const PENDING: &str = ".reset-pending";

pub fn reset(seed: u32, cap: u32, directory: &Path) -> Result<()> {
    if !directory.try_exists()? || fs::read_dir(directory)?.next().is_none() {
        println!("No sweep results in {}", directory.display());
        return Ok(());
    }
    let manifest = directory.join("protocol.txt");
    if !manifest.is_file() {
        return Err(format!("missing sweep protocol in {}", directory.display()).into());
    }
    let _lock = writer_lock(directory)?;
    clear(directory, seed, cap)?;
    println!(
        "Reset {}. The next run starts at mask 0.",
        directory.display()
    );
    Ok(())
}

// The caller holds the writer lock. Verify ownership before deleting any results.
pub(super) fn clear(directory: &Path, seed: u32, cap: u32) -> Result<()> {
    let manifest = directory.join("protocol.txt");
    let stored = fs::read_to_string(&manifest)?;
    let current = protocol(seed, cap);
    // Decays that were not in the protocol, and the softmax that cancelled at the target.
    let first = format!(
        "rotate90-w32-rms-v1\nseed={seed}\ncap={cap}\nscore_every=1\nlr=0.1\nwd_e=0\nwd_a=0.0001\n"
    );
    let second = current.replacen("rms-v3", "rms-v2", 1);
    if ![&current, &first, &second].contains(&&stored) {
        return Err("output directory has a different sweep protocol".into());
    }
    let mut cases = Vec::new();
    let names = (0..super::Placement::COUNT)
        .map(|id| format!("case-{id:03}"))
        .chain(std::iter::once("active".to_owned()));
    for name in names {
        let path = directory.join(name);
        match fs::symlink_metadata(&path) {
            Err(e) if e.kind() == ErrorKind::NotFound => continue,
            Err(e) => return Err(e.into()),
            Ok(meta) if meta.is_dir() => {}
            Ok(_) => return Err(format!("expected sweep case directory {}", path.display()).into()),
        }
        for entry in fs::read_dir(&path)? {
            let entry = entry?;
            let owned = matches!(
                entry.file_name().to_str(),
                Some("mask.txt" | "mask.tmp" | "curve.csv" | "best.f32" | "result.csv")
            );
            if !owned || !entry.file_type()?.is_file() {
                return Err(
                    format!("unexpected file in sweep case: {}", entry.path().display()).into(),
                );
            }
        }
        cases.push(path);
    }

    // After interruption, either run or reset completes the same reset under the lock.
    let pending = directory.join(PENDING);
    if let Err(e) = fs::File::create_new(&pending)
        && (e.kind() != ErrorKind::AlreadyExists || !fs::symlink_metadata(&pending)?.is_file())
    {
        return Err(e.into());
    }
    for case in cases {
        fs::remove_dir_all(case)?;
    }
    if stored != current {
        atomic_write(&manifest, current.as_bytes())?;
    }
    Output {
        directory,
        seed,
        cap,
        score_every: 1,
        depth: None,
        width: Width::FULL,
        projected_width: None,
        extended_projected: false,
        save_checkpoints: true,
        total: Placement::COUNT,
        optimizer: super::report::adamw_description(OPTIMIZER),
        completed: Vec::new(),
    }
    .report(None)?;
    fs::remove_file(pending)?;
    Ok(())
}
