//! A fair bit chooses between the complete NVFP4 gradient and its reflection
//! about the gradient of the same batch at the same weights in FP32.
//! A separate bit file lets trials share draws without using the sampler,
//! weight initialization or backward rounding stream.
use super::{Engine, F, Result, grid};
use std::fs::File;
use std::io::{ErrorKind, Read, Write};
use std::path::Path;

pub(crate) struct GradientReplay {
    bits: Vec<u8>,
    quantized: F,
}

fn correction_bits(path: &Path, updates: u32) -> Result<Vec<u8>> {
    let count = updates.div_ceil(8) as usize;
    match File::create_new(path) {
        Ok(mut file) => {
            let mut bits = vec![0; count];
            File::open("/dev/urandom")?.read_exact(&mut bits)?;
            file.write_all(&bits)?;
            Ok(bits)
        }
        Err(error) if error.kind() == ErrorKind::AlreadyExists => {
            let bits = std::fs::read(path)?;
            if bits.len() != count {
                return Err(format!("expected {count} bytes in {}", path.display()).into());
            }
            Ok(bits)
        }
        Err(error) => Err(error.into()),
    }
}

impl GradientReplay {
    pub(crate) fn new(engine: &Engine, table: &Path, seed: u32, budget: u32) -> Result<Self> {
        let path = table.with_extension(format!("{seed}-{budget}.bits"));
        Ok(Self {
            bits: correction_bits(&path, budget)?,
            quantized: engine.cuda.alloc(engine.gradients.len())?,
        })
    }

    /// Called once after the ordinary backward pass and before AdamW. The
    /// correction never advances the batch sampler or any rounding counter.
    pub(crate) fn apply(&mut self, engine: &mut Engine, rows: usize, index: u32) -> Result<()> {
        if self.bits[(index / 8) as usize] & (1 << (index % 8)) == 0 {
            return Ok(());
        }

        // Preserve the whole gradient, including both uses of the tied table.
        // Disable *all* casts, including BF16 on the mixed recipe's last layers.
        std::mem::swap(&mut engine.gradients, &mut self.quantized);
        let quartet = engine.quartet.take();
        let rounded = engine.rounded_operands.take();
        let narrow = std::mem::take(&mut engine.narrow_products);
        let result = engine
            .forward_loaded(rows)
            .and_then(|()| engine.backward(rows));
        engine.narrow_products = narrow;
        engine.rounded_operands = rounded;
        engine.quartet = quartet;
        result?;

        // One thread per parameter. Read and overwrite only its own reference entry.
        let count = engine.gradients.len();
        unsafe {
            engine.dense.reflect_gradient(
                grid(count),
                engine.gradients.ptr(),
                self.quantized.ptr(),
                count as u32,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
