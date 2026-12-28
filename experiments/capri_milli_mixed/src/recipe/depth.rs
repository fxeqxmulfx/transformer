//! Learned residual reads of the embedding and each normalized write.
//! The first attention sees just the embedding. Every other read follows a write.
//! The query rows follow the v5 weights in chronological order, ending with the classifier's.

mod kernels;

use super::{Fit, Recipe, Rows, by_rows};
use crate::Result;
use crate::model::Shape;
use kernels::operations::Kernels;
use kernite_cuda::{Buffer, Cuda, Grid, MemoryMut};

/// The number of learned query coordinates. One input serves all three attention projections.
pub fn query_parameters(shape: Shape) -> usize {
    2 * shape.layers * shape.width
}

pub(super) struct Depth {
    kernels: Kernels,
    shape: Shape,
    fit: Fit,
    pub(super) sources: Buffer<u32>,
    statistics: Buffer<f32>,
    means: Buffer<f32>,
    gradients: Buffer<f32>,
    contributions: Buffer<f32>,
    partials: Buffer<f32>,
    pub(super) gradient: Buffer<f32>,
}

impl Recipe {
    /// As in `new`, with the FP32 depth queries appended to the weights.
    pub fn new_with_depth_reads(
        cuda: &Cuda,
        shape: Shape,
        weights: &[f32],
        windows: usize,
        score_windows: usize,
        chunk: usize,
    ) -> Result<Self> {
        shape.check()?;
        let parameters = query_parameters(shape);
        if weights.len() != shape.parameters() + parameters {
            return Err(
                format!("expected {} base weights and {parameters} query coordinates", shape.parameters()).into()
            );
        }
        let mut model = Self::new(cuda, shape, weights, windows, score_windows, chunk)?;
        let reads = 2 * shape.layers;
        let training = shape.positions * model.padded;
        let scoring = shape.positions * super::padded(score_windows, shape.positions);
        let rows = training.max(scoring);
        let saved = (training * reads).max(scoring);
        let width = shape.width;
        model.depth = Some(Depth {
            kernels: Kernels::load(cuda)?,
            shape,
            fit: model.fit,
            sources: cuda.alloc((reads + 1) * rows * width / 2)?,
            statistics: cuda.alloc(2 * saved)?,
            means: cuda.alloc(saved * width)?,
            gradients: cuda.alloc((reads + 1) * training * width)?,
            contributions: cuda.alloc(training * width)?,
            partials: cuda.alloc(training / 32 * parameters)?,
            gradient: cuda.alloc(parameters)?,
        });
        Ok(model)
    }
}

impl Depth {
    /// The sources are contiguous in visit order. Scoring can reuse one read's softmax scratch.
    pub(super) fn mix<const BACKWARD: usize>(
        &mut self,
        parameters: &Buffer<f32>,
        stream: &mut impl MemoryMut<u32>,
        read: usize,
        rows: usize,
        training: bool,
    ) -> Result<()> {
        let width = self.shape.width;
        let start = self.shape.parameters() + read * width;
        let query = parameters.part(start..start + width)?;
        let offset = if training { read * rows } else { 0 };
        let writes = read + 1;
        let gamma = self.shape.gamma();
        let mass = 1.0 + writes as f64 * gamma;
        let mut statistics = self.statistics.part_mut(2 * offset..2 * (offset + rows))?;
        let mut means = self.means.part_mut(width * offset..width * (offset + rows))?;
        macro_rules! launch {
            ($groups:literal) => {
                self.kernels.mix::<BACKWARD, $groups>(
                    by_rows(rows),
                    &self.sources,
                    &query,
                    stream,
                    &mut statistics,
                    &mut means,
                    &mut self.gradients,
                    &mut self.contributions,
                    rows as u32,
                    self.fit.active,
                    (writes + 1) as u32,
                    (width as f32).sqrt().recip(),
                    gamma.ln() as f32,
                    mass as f32,
                )
            };
        }
        match self.fit.run {
            1 => launch!(1)?,
            2 => launch!(2)?,
            _ => launch!(4)?,
        }
        Ok(())
    }

    /// Work back from the final read to the first. Before a write's RMSNorm backward the
    /// contributions from every later read have arrived. Sum each query's gradients in fixed
    /// groups of 32 rows, then finish all queries together.
    pub(super) fn backward(
        &mut self,
        kernels: &Rows,
        parameters: &Buffer<f32>,
        stream: &mut Buffer<u32>,
        read: usize,
        rows: usize,
    ) -> Result<()> {
        let width = self.shape.width;
        let reads = 2 * self.shape.layers;
        if read + 1 == reads {
            let count = self.gradients.len();
            kernels.zero(Grid::of([count.div_ceil(256), 1, 1], [256, 1, 1]), &mut self.gradients, count as u32)?;
        }
        self.mix::<1>(parameters, stream, read, rows, true)?;
        let groups = rows / 32;
        let partial = groups * width;
        let columns = width as u32;
        let grid = |count| Grid::of([width.div_ceil(256), count, 1], [256, 1, 1]);
        kernels.sum_parts::<0>(
            grid(groups),
            &mut self.partials.part_mut(read * partial..(read + 1) * partial)?,
            &self.contributions,
            columns,
            groups as u32,
            columns,
            32,
            columns,
        )?;
        if read == 0 {
            kernels.sum_parts::<0>(
                grid(reads),
                &mut self.gradient,
                &self.partials,
                columns,
                reads as u32,
                columns,
                groups as u32,
                columns,
            )?;
        }
        Ok(())
    }

    pub(super) fn finish(&self, stream: &mut Buffer<u32>) -> Result<()> {
        let pairs = stream.len();
        let grid = Grid::of([pairs.div_ceil(256), 1, 1], [256, 1, 1]);
        Ok(self.kernels.embedding_gradient(grid, stream, &self.gradients, pairs as u32)?)
    }
}
