//! Atomic replacement of the shared v7 checkpoint format.
use crate::device::Device;
use capri_milli_mixed::Result;
use std::{fs, path::Path};

pub fn replace(path: &Path, bytes: &[u8]) {
    let temporary = path.with_extension("partial");
    fs::write(&temporary, bytes).unwrap();
    fs::rename(temporary, path).unwrap();
}

pub fn checkpoint(device: &Device, path: &Path, count: usize, update: usize, bound: usize) {
    let values = device.download(0, count);
    assert!(values.iter().all(|value| value.is_finite()), "nonfinite state at {update}");
    let mut bytes = Vec::with_capacity(8 + 4 * count);
    bytes.extend_from_slice(&(update as u32).to_le_bytes());
    bytes.extend_from_slice(&(bound as u32).to_le_bytes());
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    replace(path, &bytes);
}

pub fn read_checkpoint(path: &Path, count: usize) -> Result<(usize, usize, Vec<f32>)> {
    let bytes = fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    if bytes.len() != 8 + count * 4 {
        return Err(format!("{} requires a header and {count} FP32 values", path.display()).into());
    }
    let header = |start| u32::from_le_bytes(bytes[start..start + 4].try_into().unwrap()) as usize;
    let values: Vec<_> = bytes[8..].as_chunks::<4>().0.iter().copied().map(f32::from_le_bytes).collect();
    if header(4) > 10 || !values.iter().all(|value| value.is_finite()) {
        return Err(format!("invalid curriculum or nonfinite checkpoint in {}", path.display()).into());
    }
    Ok((header(0), header(4), values))
}
