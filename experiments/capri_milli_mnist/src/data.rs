//! MNIST from LeCun's IDX files: the 60,000 training digits, of which the last 10,000 are held out for validation, and
//! the 10,000 of the test set.

use crate::layout::{PIXELS, SIDE};
use std::path::Path;

/// Digits: their images, `PIXELS` bytes each, row by row, and their labels.
pub struct Digits {
    pub images: Vec<u8>,
    pub labels: Vec<u32>,
}

impl Digits {
    pub fn len(&self) -> usize {
        self.labels.len()
    }

    pub fn is_empty(&self) -> bool {
        self.labels.is_empty()
    }

    pub fn image(&self, index: usize) -> &[u8] {
        &self.images[index * PIXELS..(index + 1) * PIXELS]
    }

    /// Digits `from` to `to`.
    fn range(&self, from: usize, to: usize) -> Digits {
        Digits { images: self.images[from * PIXELS..to * PIXELS].to_vec(), labels: self.labels[from..to].to_vec() }
    }
}

fn invalid(path: &Path, what: String) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{}: {what}", path.display()))
}

fn word(bytes: &[u8], index: usize) -> usize {
    u32::from_be_bytes(bytes[4 * index..4 * index + 4].try_into().expect("four bytes")) as usize
}

/// The digits of `{name}-images-idx3-ubyte` and `{name}-labels-idx1-ubyte` in `directory`.
pub fn read(directory: &Path, name: &str) -> std::io::Result<Digits> {
    let images_path = directory.join(format!("{name}-images-idx3-ubyte"));
    let labels_path = directory.join(format!("{name}-labels-idx1-ubyte"));
    let images = std::fs::read(&images_path)?;
    let labels = std::fs::read(&labels_path)?;
    if images.len() < 16 || word(&images, 0) != 0x803 || word(&images, 2) != SIDE || word(&images, 3) != SIDE {
        return Err(invalid(&images_path, "not 28 by 28 images in IDX".to_string()));
    }
    if labels.len() < 8 || word(&labels, 0) != 0x801 {
        return Err(invalid(&labels_path, "not labels in IDX".to_string()));
    }
    let count = word(&images, 1);
    if word(&labels, 1) != count || images.len() != 16 + count * PIXELS || labels.len() != 8 + count {
        return Err(invalid(&images_path, format!("{count} images and {} labels in the files", word(&labels, 1))));
    }
    let labels: Vec<u32> = labels[8..].iter().map(|&label| u32::from(label)).collect();
    if let Some(label) = labels.iter().find(|&&label| label > 9) {
        return Err(invalid(&labels_path, format!("label {label}")));
    }
    Ok(Digits { images: images[16..].to_vec(), labels })
}

pub struct Splits {
    pub train: Digits,
    pub validation: Digits,
    pub test: Digits,
}

/// The training file's first 50,000 digits for training, its last 10,000 for validation, and the test file.
pub fn splits(directory: &Path) -> std::io::Result<Splits> {
    let all = read(directory, "train")?;
    let held = 10_000;
    let kept = all.len().checked_sub(held).ok_or_else(|| invalid(directory, "fewer than 10,000 digits".into()))?;
    Ok(Splits { train: all.range(0, kept), validation: all.range(kept, all.len()), test: read(directory, "t10k")? })
}
