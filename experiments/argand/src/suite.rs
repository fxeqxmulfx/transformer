//! The frozen canonical GPT stress cases, their decoder shapes and records.
use crate::{
    Result,
    data::{self, Task},
    hash,
};
use serde_json::Value;
use std::{fs, io::Write, path::Path};

/// Check the forward graph and parameter layout before replaying a checkpoint.
pub(crate) fn check_model(metadata: &Value) -> Result<()> {
    if metadata["model"] != crate::engine::MODEL {
        return Err("checkpoint uses a different Argand model; use its original build".into());
    }
    Ok(())
}

/// The decoder dimensions of one case.
#[derive(Clone)]
pub struct Shape {
    pub width: usize,
    pub heads: usize,
    pub layers: usize,
    pub vocab: usize,
    pub max_length: usize,
    pub max_batch: usize,
}

/// One of the 25 short and 10 long cases of the original suite, with its
/// splits rebuilt and checked against the suite's fingerprints.
pub fn load(name: &str) -> Result<(Value, Task)> {
    let suite: Value = serde_json::from_str(arithmetic::ORIGINAL35)?;
    let row = suite["tasks"]
        .as_array()
        .ok_or("missing tasks")?
        .iter()
        .find(|row| row["name"] == name)
        .filter(|row| matches!(row["tier"].as_str(), Some("short" | "long")))
        .ok_or("expected a case from the canonical GPT tiers")?
        .clone();
    let task = data::build(&row)?;
    Ok((row, task))
}

/// The case's width, heads and depth, with room for its longest sequence
/// and its training batch. Scoring uses the same batch: the scorer treats
/// examples independently and adds their losses in order, so the batch
/// changes neither the exact count nor the loss.
pub fn shape(row: &Value, task: &Task) -> Result<Shape> {
    let number = |key: &str| {
        row["case"][key]
            .as_u64()
            .map(|x| x as usize)
            .ok_or("missing shape")
    };
    let max_length = task
        .splits
        .values()
        .flatten()
        .map(|e| {
            e.tokens
                .len()
                .max(e.prompt.len() + e.limit.saturating_sub(1))
        })
        .max()
        .ok_or("empty task")?;
    Ok(Shape {
        width: number("width")?,
        heads: number("heads")?,
        layers: number("layers")?,
        vocab: task.vocab,
        max_length,
        max_batch: number("batch")?,
    })
}

/// The digest of the frozen suite.
pub fn suite_hash() -> String {
    hash(arithmetic::ORIGINAL35.as_bytes())
}

/// Writes `name` in `dir` atomically.
pub fn publish(dir: &Path, name: &str, bytes: &[u8]) -> Result<()> {
    let pending = dir.join(format!("{name}.pending"));
    let mut file = fs::File::create(&pending)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    fs::rename(pending, dir.join(name))?;
    fs::File::open(dir)?.sync_all()?;
    Ok(())
}

/// Bind an unfinished run to its forward graph before writing its first observation.
/// The caller holds the cell lock and has already checked for a terminal record.
pub(crate) fn start_run(dir: &Path, identity: &Value) -> Result<()> {
    let path = dir.join("identity.json");
    if path.try_exists()? {
        let saved: Value = serde_json::from_slice(&fs::read(path)?)?;
        if saved != *identity {
            return Err("unfinished run belongs to another experiment".into());
        }
        return Ok(());
    }
    let log = dir.join("observations.jsonl");
    if (log.try_exists()? && fs::metadata(log)?.len() != 0)
        || dir.join("first-strict.f32").try_exists()?
        || dir.join("weights.f32").try_exists()?
    {
        return Err("unfinished run predates the RMS placement change; use its original build or a fresh directory".into());
    }
    publish(dir, "identity.json", &serde_json::to_vec_pretty(identity)?)
}

pub(crate) fn save_weights(
    dir: &Path,
    file: &str,
    model: &crate::engine::Engine,
) -> Result<(usize, String)> {
    let weights = model.weights()?;
    let bytes: Vec<_> = weights.iter().flat_map(|x| x.to_le_bytes()).collect();
    publish(dir, file, &bytes)?;
    Ok((weights.len(), hash(&bytes)))
}

pub(crate) fn load_weights(
    dir: &Path,
    file: &str,
    digest: &Value,
    model: &mut crate::engine::Engine,
) -> Result<()> {
    model.restore(&read_floats(&dir.join(file), digest)?)
}

pub(crate) fn read_floats(path: &Path, digest: &Value) -> Result<Vec<f32>> {
    let bytes = fs::read(path)?;
    if !bytes.len().is_multiple_of(4) || digest != &hash(&bytes) {
        return Err("invalid weights digest".into());
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect())
}
