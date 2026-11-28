//! Exhaustive W32 normalization placements and the restartable experiment queue.
use crate::{AdamW, Arm, Result, run};
use std::{fs, io::Write, path::Path};

mod report;
mod reset;
#[cfg(test)]
mod tests;
pub(crate) use report::Stats;
pub use reset::reset;

const OPTIMIZER: AdamW = AdamW::ABMOD32_FAST;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placement(pub(crate) u16);

impl Placement {
    pub const NUMERATOR: u16 = 1 << 0;
    pub const DENOMINATOR: u16 = 1 << 1;
    pub const FFN_INPUT: u16 = 1 << 2;
    pub const SKIP: u16 = 1 << 3;
    pub const PRE_RELU: u16 = 1 << 4;
    pub const BRANCH: u16 = 1 << 5;
    pub const HIDDEN: u16 = 1 << 6;
    pub const CLASS: u16 = 1 << 7;
    pub const LOGITS: u16 = 1 << 8;
    pub const COUNT: u16 = 1 << 9;

    pub fn has(self, site: u16) -> bool {
        self.0 & site != 0
    }

    fn names(self) -> String {
        let sites = [
            (Self::NUMERATOR, "E[a]"),
            (Self::DENOMINATOR, "E[b]"),
            (Self::FFN_INPUT, "FFN input"),
            (Self::SKIP, "skip"),
            (Self::PRE_RELU, "before ReLU"),
            (Self::BRANCH, "after ReLU"),
            (Self::HIDDEN, "h"),
            (Self::CLASS, "E[q]"),
            (Self::LOGITS, "logits"),
        ];
        let enabled: Vec<_> = sites
            .iter()
            .filter_map(|&(bit, name)| self.has(bit).then_some(name))
            .collect();
        if enabled.is_empty() {
            "none".to_owned()
        } else {
            enabled.join(", ")
        }
    }
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    let temp = path.with_extension("tmp");
    fs::write(&temp, bytes)?;
    fs::rename(temp, path)?;
    Ok(())
}

pub fn run_all(seed: u32, cap: u32, directory: &Path) -> Result<()> {
    run_queue(seed, cap, directory, 0..Placement::COUNT)
}

fn writer_lock(directory: &Path) -> Result<fs::File> {
    let lock = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(directory.join("writer.lock"))?;
    lock.try_lock()
        .map_err(|e| format!("cannot acquire sweep writer lock: {e}"))?;
    Ok(lock)
}

fn protocol(seed: u32, cap: u32) -> String {
    format!(
        "rotate90-w32-rms-v2\nseed={seed}\ncap={cap}\nscore_every=1\nlr={}\nwd_e={}\nwd_a={}\n",
        OPTIMIZER.learning_rate, OPTIMIZER.embedding_decay, OPTIMIZER.weight_decay
    )
}

fn run_queue(seed: u32, cap: u32, directory: &Path, queue: std::ops::Range<u16>) -> Result<()> {
    if !(1..=3_000).contains(&cap) {
        return Err("sweep cap must be in 1..=3000".into());
    }
    fs::create_dir_all(directory)?;
    let _lock = writer_lock(directory)?;
    let manifest = directory.join("protocol.txt");
    if directory.join(reset::PENDING).try_exists()? {
        reset::clear(directory, seed, cap)?;
    } else if manifest.try_exists()? {
        if fs::read_to_string(&manifest)? != protocol(seed, cap) {
            return Err(format!(
                "{} has a different sweep protocol. Choose a fresh output directory to keep its results.",
                directory.display()
            ).into());
        }
    } else {
        atomic_write(&manifest, protocol(seed, cap).as_bytes())?;
    }
    let mut completed = Vec::new();
    for id in queue.clone() {
        let path = directory.join(format!("case-{id:03}"));
        if path.exists() {
            if fs::read_to_string(path.join("mask.txt"))? != format!("{id}\n") {
                return Err(format!("mask does not match {}", path.display()).into());
            }
            completed.push((Placement(id), report::read_result(&path, cap)?));
        }
    }
    report::summary(directory, &completed)?;
    report::progress(directory, seed, cap, &completed, None)?;
    for id in queue {
        let placement = Placement(id);
        let finished = directory.join(format!("case-{id:03}"));
        if finished.exists() {
            continue;
        }
        let active = directory.join("active");
        fs::create_dir_all(&active)?;
        // Only the queue writer owns these files. An interrupted case starts again at step zero.
        for name in ["best.f32", "result.csv"] {
            let stale = active.join(name);
            if stale.exists() {
                fs::remove_file(stale)?;
            }
        }
        atomic_write(&active.join("mask.txt"), format!("{id}\n").as_bytes())?;
        let csv = active.join("curve.csv");
        let stats = run(
            Arm::Grid(placement),
            seed,
            cap,
            1,
            &csv,
            OPTIMIZER,
            |stats| report::progress(directory, seed, cap, &completed, Some((placement, stats))),
        )?;
        let mut marker = fs::File::create(active.join("result.csv"))?;
        writeln!(marker, "{}\n{}", report::STATS_HEADER, stats.record())?;
        drop(marker);
        fs::rename(&active, &finished)?;
        completed.push((placement, stats));
        completed.sort_unstable_by_key(|(p, _)| p.0);
        report::summary(directory, &completed)?;
        report::progress(directory, seed, cap, &completed, None)?;
    }
    Ok(())
}
