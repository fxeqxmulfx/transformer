//! Collect selected states during replay. Publish only after the whole
//! prefix, saved endpoints and scalar score checks agree.
use crate::Outcome;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{ErrorKind, Write};
use std::path::Path;

#[derive(Default)]
pub(super) struct Snapshots {
    pub(super) winners: Option<crate::additive_spectrum::WinnerHistory>,
    pending: BTreeSet<usize>,
    captured: BTreeMap<usize, Vec<u8>>,
}

impl Snapshots {
    pub(super) fn new(requested: &[usize], terminal: usize, replay: bool) -> Outcome<Self> {
        if !requested.is_empty() && !replay {
            return Err("snapshot_epochs requires replay=true".into());
        }
        if requested.iter().any(|epoch| *epoch > terminal) {
            return Err(format!("requested snapshot after the terminal epoch {terminal}").into());
        }
        Ok(Self { pending: requested.iter().copied().collect(), ..Self::default() })
    }

    pub(super) fn capture(&mut self, epoch: usize, weights: &[f64]) -> Outcome {
        if self.pending.remove(&epoch) {
            if weights.iter().any(|weight| !weight.is_finite()) {
                return Err(format!("nonfinite weight at epoch {epoch}").into());
            }
            let bytes = weights.iter().flat_map(|weight| weight.to_le_bytes()).collect();
            self.captured.insert(epoch, bytes);
        }
        Ok(())
    }

    pub(super) fn publish(self, directory: &Path, seed: u32) -> Outcome {
        if !self.pending.is_empty() {
            return Err("missing replay snapshot".into());
        }
        if let Some(winners) = self.winners {
            winners.publish(directory, seed)?;
        }
        for (epoch, bytes) in self.captured {
            let original = directory.join(format!("addition-v2-sgd-full-{seed}-{epoch}.bin"));
            if original.try_exists()? {
                if fs::read(original)? != bytes {
                    return Err(format!("snapshot differs from saved weights at epoch {epoch}").into());
                }
                continue;
            }
            let path = directory.join(format!("replay-{seed}-{epoch}.bin"));
            match fs::File::create_new(&path) {
                Ok(mut file) => file.write_all(&bytes)?,
                Err(error) if error.kind() == ErrorKind::AlreadyExists => {
                    if fs::read(path)? != bytes {
                        return Err(format!("different replay snapshot already exists at epoch {epoch}").into());
                    }
                }
                Err(error) => return Err(error.into()),
            }
        }
        Ok(())
    }
}

pub(crate) fn checkpoint_epoch(directory: &Path, seed: u32, selected: &str) -> Outcome<usize> {
    match selected {
        "terminal" => {
            let scores = fs::read_to_string(directory.join("scores.csv"))?;
            let line = scores.lines().next_back().ok_or("no recorded scores")?;
            let mut fields = line.split(',');
            if fields.next() != Some("v2") || fields.next().ok_or("missing seed")?.parse::<u32>()? != seed {
                return Err("expected Nano v2 scores for the requested seed".into());
            }
            Ok(fields.next().ok_or("missing epoch")?.parse()?)
        }
        "first" => {
            let log = fs::read_to_string(directory.join("training.log"))?;
            let result = log
                .lines()
                .find_map(|line| line.split_once(", first full Some("))
                .and_then(|(_, result)| result.strip_suffix(')'))
                .ok_or("missing first solution")?;
            Ok(result.parse()?)
        }
        other => Ok(other.parse()?),
    }
}

pub(crate) fn read_weights(directory: &Path, seed: u32, epoch: usize) -> Outcome<Vec<u8>> {
    let original = directory.join(format!("addition-v2-sgd-full-{seed}-{epoch}.bin"));
    match fs::read(original) {
        Ok(bytes) => Ok(bytes),
        Err(error) if error.kind() == ErrorKind::NotFound => {
            Ok(fs::read(directory.join(format!("replay-{seed}-{epoch}.bin")))?)
        }
        Err(error) => Err(error.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshots_require_a_replayed_epoch_and_cannot_replace_evidence() -> Outcome {
        assert!(Snapshots::new(&[1], 2, false).is_err());
        assert!(Snapshots::new(&[3], 2, true).is_err());
        let directory = std::env::temp_dir().join(format!("capri-nano-snapshots-{}", std::process::id()));
        fs::create_dir(&directory)?;
        assert!(Snapshots::new(&[1], 2, true)?.publish(&directory, 421).is_err());
        let publish = |weight: f64| -> Outcome {
            let mut snapshots = Snapshots::new(&[1, 1], 2, true)?;
            snapshots.capture(0, &[0.0])?;
            snapshots.capture(1, &[weight])?;
            snapshots.publish(&directory, 421)
        };
        publish(2.0)?;
        publish(2.0)?;
        assert!(publish(2.0_f64.next_up()).is_err());
        assert!(publish(f64::NAN).is_err());
        assert!(read_weights(&directory, 421, 0).is_err());
        assert_eq!(read_weights(&directory, 421, 1)?, 2.0_f64.to_le_bytes());
        let original = directory.join("addition-v2-sgd-full-421-1.bin");
        fs::write(&original, 3.0_f64.to_le_bytes())?;
        assert!(publish(2.0).is_err());
        assert_eq!(read_weights(&directory, 421, 1)?, 3.0_f64.to_le_bytes());
        assert_eq!(fs::read(original)?, 3.0_f64.to_le_bytes());
        fs::remove_dir_all(directory)?;
        Ok(())
    }
}
