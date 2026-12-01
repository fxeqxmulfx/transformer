//! Finished cases that a sweep takes from another one with the same settings and other masks.
use crate::Result;
use std::{fs, io::ErrorKind, path::Path};

#[cfg(test)]
mod tests;

/// The settings of a protocol: all of it but the masks, which the cases are named for.
fn settings(protocol: &str) -> Vec<&str> {
    protocol
        .lines()
        .filter(|line| !line.starts_with("masks="))
        .collect()
}

/// Copy the finished cases of `masks` that `directory` lacks from `source`, whose settings have to be
/// those of `protocol`, and count them. A copy has a file `source.txt` that names where it is from.
/// The caller checks the cases as it does its own.
pub(super) fn take(source: &Path, directory: &Path, protocol: &str, masks: &[u16]) -> Result<usize> {
    let theirs = fs::read_to_string(source.join("protocol.txt"))?;
    if settings(&theirs) != settings(protocol) {
        return Err(format!("{} has other settings", source.display()).into());
    }
    let record = format!("{}\n", fs::canonicalize(source)?.display());
    let copy = directory.join("reused");
    let mut count = 0;
    for mask in masks {
        let name = format!("case-{mask:03}");
        let (from, to) = (source.join(&name), directory.join(&name));
        if to.try_exists()? || !from.try_exists()? {
            continue;
        }
        // An interrupted run may have left a part of one.
        match fs::remove_dir_all(&copy) {
            Err(error) if error.kind() != ErrorKind::NotFound => return Err(error.into()),
            _ => fs::create_dir(&copy)?,
        }
        for file in fs::read_dir(&from)? {
            let file = file?;
            fs::copy(file.path(), copy.join(file.file_name()))?;
        }
        fs::write(copy.join("source.txt"), &record)?;
        fs::rename(&copy, to)?;
        count += 1;
    }
    Ok(count)
}
