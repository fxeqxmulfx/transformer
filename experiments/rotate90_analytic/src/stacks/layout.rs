use super::gpu::{E, W};
use crate::Placement;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Layout {
    Square,
    /// Up and Down with 32, 64 or 128 inner columns, in tiles of 32.
    Projected32,
    Projected64,
    Projected128,
    /// The gate, the value and Down of SwiGLU with 96 inner columns.
    SwiGlu96,
}

impl Layout {
    /// The projected layout that the fused kernels have for an FFN width.
    pub(crate) const fn projected(ffn_width: usize) -> Option<Self> {
        match ffn_width {
            32 => Some(Self::Projected32),
            64 => Some(Self::Projected64),
            128 => Some(Self::Projected128),
            96 => Some(Self::SwiGlu96),
            _ => None,
        }
    }

    /// Tiles of the inner columns of a projected layer.
    pub(super) const fn inner(self) -> usize {
        match self {
            Self::Square => 0,
            Self::Projected32 => 1,
            Self::Projected64 => 2,
            Self::Projected128 => 4,
            Self::SwiGlu96 => 3,
        }
    }

    /// Up matrices of a projected layer.
    pub(super) const fn ups(self) -> usize {
        match self {
            Self::SwiGlu96 => 2,
            _ => 1,
        }
    }

    pub(super) const fn tiles(self) -> usize {
        match self {
            Self::Square => 1,
            _ => (self.ups() + 1) * self.inner(),
        }
    }

    /// Whether the kernels of the layout train the mask.
    pub(crate) const fn has(self, mask: u16) -> bool {
        let swiglu = mask & Placement::SWIGLU != 0;
        match self {
            Self::SwiGlu96 => swiglu && mask & Placement::SILU == 0,
            _ => !swiglu,
        }
    }

    /// The weights of every mask before any update, in the order of the kernels.
    pub(super) fn initial(self, seed: u32, depth: usize) -> Vec<f32> {
        self.pack(&self.canonical_initial(seed, depth))
    }

    pub(super) fn canonical_initial(self, seed: u32, depth: usize) -> Vec<f32> {
        crate::engine::projected_initial(seed, W, depth, W * self.inner(), self.ups())
    }

    pub(crate) const fn parameters(self, depth: usize) -> usize {
        E + depth * self.tiles() * W * W
    }

    pub(crate) const fn score_every(self) -> u32 {
        match self {
            Self::Square => 1,
            _ => 10,
        }
    }

    pub(super) fn scores(self, step: u32, cap: u32) -> bool {
        step == cap || step.is_multiple_of(self.score_every())
    }

    /// The place in a projected tile of the weight from a channel to a column: the lanes of a warp
    /// hold the eight channels `8 q + 2 c + o` each.
    const fn tile_place(channel: usize, column: usize) -> usize {
        let (block, lane, odd) = (channel / 8, channel % 8 / 2, channel % 2);
        column * W + 8 * lane + 2 * block + odd
    }

    /// Convert the canonical row-major matrices to W32 tiles, of the columns of each Up and then of
    /// the rows of Down, in the order in which the kernels read them.
    pub(super) fn pack(self, weights: &[f32]) -> Vec<f32> {
        let mut packed = weights.to_vec();
        let layer = self.tiles() * W * W;
        for (to, from) in packed[E..]
            .chunks_exact_mut(layer)
            .zip(weights[E..].chunks_exact(layer))
        {
            self.each_place(|canonical, place| to[place] = from[canonical]);
        }
        packed
    }

    pub(super) fn unpack(self, weights: Vec<f32>) -> Vec<f32> {
        let mut canonical = weights.clone();
        let layer = self.tiles() * W * W;
        for (to, from) in canonical[E..]
            .chunks_exact_mut(layer)
            .zip(weights[E..].chunks_exact(layer))
        {
            self.each_place(|canonical, place| to[canonical] = from[place]);
        }
        canonical
    }

    /// The index of every weight of a projected layer in the canonical order and in the tiles.
    fn each_place(self, mut visit: impl FnMut(usize, usize)) {
        let (ups, inner) = (self.ups(), self.inner());
        for tile in 0..inner {
            for channel in 0..W {
                for column in 0..W {
                    let place = Self::tile_place(channel, column);
                    for up in 0..ups {
                        visit(
                            (up * W + channel) * inner * W + tile * W + column,
                            (up * inner + tile) * W * W + place,
                        );
                    }
                    visit(
                        (ups * inner * W + tile * W + channel) * W + column,
                        (ups * inner + tile) * W * W + place,
                    );
                }
            }
        }
    }
}
