//! Paired sampling experiment. Start each arm from the same pre-transition
//! checkpoint, including AdamW moments, and retain the original schedule.
use crate::{
    ARCHITECTURE, UPDATES,
    device::Device,
    engine::{self, Training},
    lookup::Curriculum,
    train_with_checks,
};
use capri_milli_mixed::Result;
use std::{fs, path::Path};

const BRANCH_UPDATE: usize = 500;

/// Compare the original sampler with a quarter of the windows forced to
/// the longest currently allowed chain. Resume each arm independently.
pub fn compare_curricula(root: &Path, seed: u32, checked: bool) -> Result<()> {
    let shared = root.join(format!("shared-{seed}"));
    train_with_checks(&shared, seed, UPDATES, BRANCH_UPDATE, checked)?;
    let checkpoint = shared.join("resume.bin");
    let (update, bound, _) = engine::read_checkpoint(&checkpoint, ARCHITECTURE.parameters() * 3)?;
    if update != BRANCH_UPDATE || bound > 1 {
        return Err("expected the shared checkpoint before training on longer chains".into());
    }
    let initial = fs::read(&checkpoint)?;
    let mut device = Device::new(false);
    let original = ("original", Curriculum::Original);
    let focused = ("focused", Curriculum::Focused);
    let order = if seed.is_multiple_of(2) { [original, focused] } else { [focused, original] };
    for (name, policy) in order {
        let directory = root.join(format!("{name}-{seed}"));
        fs::create_dir_all(&directory)?;
        let identity = format!("{}curriculum {name}\nbranch {update}\n", fs::read_to_string(shared.join("model.txt"))?);
        let manifest = directory.join("model.txt");
        let resume = directory.join("resume.bin");
        let finished = directory.join("final.bin");
        if manifest.try_exists()? {
            if fs::read_to_string(&manifest)? != identity {
                return Err(format!("unexpected training identity in {}", directory.display()).into());
            }
        } else {
            if resume.try_exists()? || finished.try_exists()? {
                return Err(format!("unidentified checkpoint in {}", directory.display()).into());
            }
            engine::replace(&manifest, identity.as_bytes());
        }
        if finished.try_exists()? {
            let (completed, _, _) = engine::read_checkpoint(&finished, ARCHITECTURE.parameters())?;
            if completed != UPDATES {
                return Err("unexpected final checkpoint step".into());
            }
            continue;
        }
        if !resume.try_exists()? {
            engine::replace(&resume, &initial);
        }
        let training = Training {
            variant: ARCHITECTURE,
            name,
            seed: u64::from(seed),
            directory: &directory,
            matched: None,
            updates: UPDATES,
            stop_at: UPDATES,
        };
        engine::train_with_curriculum(&mut device, training, policy, checked)?;
    }
    Ok(())
}
