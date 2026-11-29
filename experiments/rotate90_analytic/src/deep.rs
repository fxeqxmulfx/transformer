//! One W32 residual stack of any depth, with a few launches per update. `program` has the
//! kernels, which keep the bits of the single-model engine in `engine`.
use crate::Result;
use crate::batch::pack;
use crate::data::{BATCH, Row};
use kernite_cuda::{Buffer, Cuda, Grid};

mod model;
#[cfg(test)]
mod plain;
mod program;
mod run;
#[cfg(test)]
mod tests;
pub(crate) use model::Stack;
use program::kernels as gpu;
pub(crate) use run::run;

/// The mean of row losses, added as `Engine::score` adds them.
fn mean(losses: &[f32]) -> f64 {
    let mut total = 0.0;
    for batch in losses.chunks(BATCH) {
        total += batch.iter().map(|&v| f64::from(v)).sum::<f64>();
    }
    total / losses.len() as f64
}

/// Losses, added to the counter of right answers, of `rows` equations with weights whose class
/// table is current. The weights are E, then one matrix per layer.
fn launch_score(
    kernels: &gpu::Kernels,
    (losses, hits): (&Buffer<f32>, &Buffer<u32>),
    (params, classes): (&Buffer<f32>, &Buffer<f32>),
    (tokens, rows): (&Buffer<u32>, usize),
    (depth, scale): (u32, f32),
) -> Result<()> {
    // The lists cover every equation and class the kernel reads.
    unsafe {
        kernels.score(
            Grid::new(rows.div_ceil(32) as u32, 32),
            losses.ptr(),
            hits.ptr(),
            params.ptr(),
            classes.ptr(),
            tokens.ptr(),
            rows as u32,
            depth,
            scale,
        )?;
    }
    Ok(())
}

/// Scores equations with a stack whose weights `E` and `A_0, ..., A_{depth - 1}` lie in `params`.
pub struct Scorer {
    kernels: gpu::Kernels,
    classes: Buffer<f32>,
    tokens: Buffer<u32>,
    losses: Buffer<f32>,
    hits: Buffer<u32>,
    /// The equations in `tokens`.
    rows: Vec<Row>,
    depth: u32,
    scale: f32,
}

impl Scorer {
    pub fn new(cuda: &Cuda, depth: usize, scale: f32) -> Result<Self> {
        Ok(Self {
            kernels: gpu::Kernels::load(cuda)?,
            classes: cuda.alloc(gpu::CLASS_STRIDE * gpu::W)?,
            tokens: cuda.alloc(1)?,
            losses: cuda.alloc(1)?,
            hits: cuda.alloc(1)?,
            rows: Vec::new(),
            depth: depth as u32,
            scale,
        })
    }

    /// Right answers and mean loss of a list of equations.
    pub fn score(
        &mut self,
        cuda: &Cuda,
        params: &Buffer<f32>,
        rows: &[Row],
    ) -> Result<(usize, f64)> {
        if self.rows != rows {
            self.tokens = cuda.upload(&pack(rows))?;
            self.losses = cuda.alloc(rows.len().next_multiple_of(32))?;
            self.rows = rows.to_vec();
        }
        self.hits.zero()?;
        // The class table covers every class.
        unsafe {
            self.kernels
                .class_table(Grid::new(1, 97), self.classes.ptr(), params.ptr())?;
        }
        launch_score(
            &self.kernels,
            (&self.losses, &self.hits),
            (params, &self.classes),
            (&self.tokens, rows.len()),
            (self.depth, self.scale),
        )?;
        let correct = self.hits.read()?[0] as usize;
        let losses = self.losses.part(..rows.len()).unwrap().read()?;
        let mean = mean(&losses);
        if !mean.is_finite() {
            return Err("nonfinite evaluation loss".into());
        }
        Ok((correct, mean))
    }
}
