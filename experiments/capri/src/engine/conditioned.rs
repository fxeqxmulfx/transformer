//! Condition the native decoder on shared-weight latent rows.
use super::{Batch, Engine, F, Result, RotaryContext};

pub(super) struct Call<'a, const D: usize = 2> {
    pub(super) length: usize,
    rotary: RotaryContext<'a, D>,
    pub(super) tokens: Vec<u32>,
    pub(super) labels: Vec<u32>,
    pub(super) additions: Option<Vec<f32>>,
}

impl<'a, const D: usize> Call<'a, D> {
    pub(super) fn new(length: usize, rotary: RotaryContext<'a, D>) -> Self {
        Self {
            length,
            rotary,
            tokens: Vec::new(),
            labels: Vec::new(),
            additions: None,
        }
    }

    pub(super) fn count(&self) -> usize {
        self.tokens.len() / self.length
    }

    pub(super) fn run(&self, model: &mut Engine) -> Result<Batch> {
        model.forward_conditioned(
            &self.tokens,
            &self.labels,
            self.count(),
            (self.length, self.rotary),
            self.additions.as_deref(),
        )
    }

    pub(super) fn latent_plane(&self, slots: &[usize], values: &[f32], width: usize) -> Vec<f32> {
        assert_eq!(values.len(), self.count() * slots.len() * width);
        let mut dense = vec![0.0; self.tokens.len() * width];
        for (item, src) in values.chunks_exact(slots.len() * width).enumerate() {
            for (&slot, row) in slots.iter().zip(src.chunks_exact(width)) {
                let first = (item * self.length + slot) * width;
                dense[first..first + width].copy_from_slice(row);
            }
        }
        dense
    }

    pub(super) fn vectors(&self, buffer: &F, slots: &[usize], width: usize) -> Result<Vec<f32>> {
        let full = buffer.part(..self.tokens.len() * width).unwrap().read()?;
        let mut selected = Vec::with_capacity(self.count() * slots.len() * width);
        for rows in full.chunks_exact(self.length * width) {
            for &slot in slots {
                selected.extend_from_slice(&rows[slot * width..(slot + 1) * width]);
            }
        }
        Ok(selected)
    }

    pub(super) fn summary(&self, model: &mut Engine) -> Result<Vec<f32>> {
        self.run(model)?;
        self.vectors(&model.hidden, &[self.length - 1], model.config.width)
    }

    pub(super) fn pullback(&self, model: &mut Engine, summary_gradient: &[f32]) -> Result<()> {
        let batch = self.run(model)?;
        let dense = self.latent_plane(&[self.length - 1], summary_gradient, model.config.width);
        model
            .work
            .midpoint
            .part_mut(..dense.len())
            .unwrap()
            .write(&dense)?;
        model.backward_from(batch, Some(model.work.midpoint.ptr()))
    }
}
