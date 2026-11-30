use super::gpu::{E, W};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Layout {
    Square,
    Projected64,
}

impl Layout {
    pub(super) const fn tiles(self) -> usize {
        match self {
            Self::Square => 1,
            Self::Projected64 => 4,
        }
    }

    pub(super) const fn parameters(self, depth: usize) -> usize {
        E + depth * self.tiles() * W * W
    }

    pub(crate) const fn score_every(self) -> u32 {
        match self {
            Self::Square => 1,
            Self::Projected64 => 10,
        }
    }

    pub(super) fn scores(self, step: u32, cap: u32) -> bool {
        step == cap || step.is_multiple_of(self.score_every())
    }

    /// Convert the canonical row-major Up matrix to two consecutive W32 tiles.
    /// Down already has this layout since its input dimension is the longer one.
    pub(super) fn pack_projected(weights: &[f32]) -> Vec<f32> {
        let mut packed = Vec::with_capacity(weights.len());
        packed.extend_from_slice(&weights[..E]);
        for layer in weights[E..].chunks_exact(4 * W * W) {
            let (up, down) = layer.split_at(2 * W * W);
            for tile in 0..2 {
                for row in up.chunks_exact(2 * W) {
                    packed.extend_from_slice(&row[tile * W..][..W]);
                }
            }
            packed.extend_from_slice(down);
        }
        packed
    }

    pub(super) fn unpack_projected(mut weights: Vec<f32>) -> Vec<f32> {
        let mut canonical = vec![0.0; 2 * W * W];
        for layer in weights[E..].chunks_exact_mut(4 * W * W) {
            let (up, _) = layer.split_at_mut(2 * W * W);
            for (tile, columns) in up.chunks_exact(W * W).enumerate() {
                for (row, values) in canonical
                    .chunks_exact_mut(2 * W)
                    .zip(columns.chunks_exact(W))
                {
                    row[tile * W..][..W].copy_from_slice(values);
                }
            }
            up.copy_from_slice(&canonical);
        }
        weights
    }
}
