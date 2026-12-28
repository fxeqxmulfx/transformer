//! Updates along the mean gradient of more windows than one pass takes: that of the windows of several slots of the run
//! that `load` wrote, a backward pass each, summed in the slots' order.

use super::{Grid, Recipe};
use crate::Result;
use crate::tensor::pack;
use kernite_cuda::{Buffer, Cuda};
use std::ops::Range;

/// Sums for the table and matrices, gains, offsets and optional depth queries.
pub struct Total(Vec<Buffer<f32>>);

impl Total {
    /// Room for the gradients of `model`.
    pub fn new(cuda: &Cuda, model: &Recipe) -> Result<Self> {
        let mut totals = Vec::new();
        for gradient in model.gradients() {
            totals.push(cuda.alloc(gradient.len())?);
        }
        Ok(Self(totals))
    }
}

impl Recipe {
    fn gradients(&self) -> impl Iterator<Item = &Buffer<f32>> {
        [&self.g, &self.dgain, &self.doffset].into_iter().chain(self.depth.as_ref().map(|history| &history.gradient))
    }

    /// The gradient of the mean loss of the windows of `slots`, where `backward` leaves that of one.
    fn backward_over(&mut self, slots: Range<usize>, total: &mut Total) -> Result<()> {
        if self.gradients().map(Buffer::len).ne(total.0.iter().map(Buffer::len)) {
            return Err("gradient accumulator shape mismatch".into());
        }
        let windows = self.windows;
        // `backward` divides the loss by the model's windows, and here by those of all the slots.
        self.windows = windows * slots.len();
        let done = slots.clone().try_for_each(|slot| {
            self.backward(slot)?;
            self.add_to(total, slot == slots.start)
        });
        self.windows = windows;
        done?;
        self.g.copy_from(&total.0[0])?;
        self.dgain.copy_from(&total.0[1])?;
        self.doffset.copy_from(&total.0[2])?;
        if let Some(history) = &mut self.depth {
            history.gradient.copy_from(&total.0[3])?;
        }
        Ok(())
    }

    /// Adds the gradient to `total`, or writes it there if it is the `first`.
    fn add_to(&self, total: &mut Total, first: bool) -> Result<()> {
        for (sum, one) in total.0.iter_mut().zip(self.gradients()) {
            let (grid, count) = (Grid::of([one.len().div_ceil(256), 1, 1], [256, 1, 1]), one.len() as u32);
            if first {
                self.k.rows.sum_parts::<0>(grid, sum, one, count, 1, count, 1, count)?;
            } else {
                self.k.rows.sum_parts::<1>(grid, sum, one, count, 1, count, 1, count)?;
            }
        }
        Ok(())
    }

    /// One update of AdamW on the windows of all of `slots`, with the scalars of update `scalars`.
    pub fn update_over(&mut self, slots: Range<usize>, scalars: usize, total: &mut Total) -> Result<()> {
        self.backward_over(slots, total)?;
        self.step(scalars)
    }

    /// Other values for the table and the matrices, the masters and the BF16 copies that the passes read. The moments stay.
    pub fn place(&mut self, weights: &[f32]) -> Result<()> {
        let count = self.shape.gains();
        self.p.part_mut(0..count)?.write(&weights[..count])?;
        Ok(self.low.write(&pack(&weights[..count]))?)
    }

    /// The gradient that `update_over` steps along, in `Shape`'s order, the offsets' uncapped.
    pub fn loss_gradient_over(&mut self, slots: Range<usize>, total: &mut Total) -> Result<Vec<f32>> {
        self.backward_over(slots, total)?;
        self.gradient()
    }
}
