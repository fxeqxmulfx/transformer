//! Compact weights in the active coordinates of the W32 tensor-core tiles.
use super::gpu::W;
use crate::{Result, data::P};

#[derive(Clone, Copy, Eq, PartialEq)]
pub(crate) struct Width(usize);

impl Width {
    pub const FULL: Self = Self(W);
    /// The width used by the layer-by-layer engine, outside the W32 tiles.
    pub const W64: Self = Self(64);

    pub fn new(width: usize) -> Result<Self> {
        if (2..=W).contains(&width) && width.is_multiple_of(2) {
            Ok(Self(width))
        } else {
            Err(format!("width must be even and in 2..={W}").into())
        }
    }

    pub fn get(self) -> usize {
        self.0
    }

    pub fn parameters(self, depth: usize) -> usize {
        (P + depth * self.0) * self.0
    }

    pub fn channel_mean(self) -> f32 {
        (self.0 as f32).recip()
    }

    pub(super) fn pad(self, weights: Vec<f32>, depth: usize) -> Vec<f32> {
        if self == Self::FULL {
            return weights;
        }
        let d = self.0;
        let mut padded = vec![0.0; Self::FULL.parameters(depth)];
        let (embeddings, matrices) = weights.split_at(P * d);
        let (padded_embeddings, padded_matrices) = padded.split_at_mut(P * W);
        for (src, dst) in embeddings
            .chunks_exact(d)
            .zip(padded_embeddings.chunks_exact_mut(W))
        {
            dst[..d].copy_from_slice(src);
        }
        for (src, dst) in matrices
            .chunks_exact(d * d)
            .zip(padded_matrices.chunks_exact_mut(W * W))
        {
            for (row, padded_row) in src.chunks_exact(d).zip(dst.chunks_exact_mut(W)) {
                padded_row[..d].copy_from_slice(row);
            }
        }
        padded
    }

    pub(super) fn compact(self, weights: Vec<f32>, depth: usize) -> Result<Vec<f32>> {
        if self == Self::FULL {
            return Ok(weights);
        }
        let d = self.0;
        let mut compact = Vec::with_capacity(self.parameters(depth));
        let mut append = |row: &[f32], active: usize| -> Result<()> {
            if row[active..].iter().any(|&value| value != 0.0) {
                return Err("training changed an inactive weight".into());
            }
            compact.extend_from_slice(&row[..active]);
            Ok(())
        };
        let (embeddings, matrices) = weights.split_at(P * W);
        for row in embeddings.chunks_exact(W) {
            append(row, d)?;
        }
        for matrix in matrices.chunks_exact(W * W) {
            for (i, row) in matrix.chunks_exact(W).enumerate() {
                append(row, if i < d { d } else { 0 })?;
            }
        }
        Ok(compact)
    }
}
