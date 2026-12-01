use super::gpu::{E, W};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Layout {
    Square,
    Projected64,
    Projected64Extended,
}

impl Layout {
    pub(super) const fn tiles(self) -> usize {
        match self {
            Self::Square => 1,
            Self::Projected64 | Self::Projected64Extended => 4,
        }
    }

    pub(super) const fn parameters(self, depth: usize) -> usize {
        E + depth * self.tiles() * W * W
    }

    pub(crate) const fn score_every(self) -> u32 {
        match self {
            Self::Square => 1,
            Self::Projected64 | Self::Projected64Extended => 10,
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

    /// Convert the canonical row-major Up and Down to four W32 tiles, two of the columns of Up and
    /// two of the rows of Down, in the order in which the kernels read them.
    pub(super) fn pack_projected(weights: &[f32]) -> Vec<f32> {
        let mut packed = weights.to_vec();
        for (to, from) in packed[E..]
            .chunks_exact_mut(4 * W * W)
            .zip(weights[E..].chunks_exact(4 * W * W))
        {
            Self::each_place(|canonical, place| to[place] = from[canonical]);
        }
        packed
    }

    pub(super) fn unpack_projected(weights: Vec<f32>) -> Vec<f32> {
        let mut canonical = weights.clone();
        for (to, from) in canonical[E..]
            .chunks_exact_mut(4 * W * W)
            .zip(weights[E..].chunks_exact(4 * W * W))
        {
            Self::each_place(|canonical, place| to[canonical] = from[place]);
        }
        canonical
    }

    /// The index of every weight of a projected layer in the canonical order and in the tiles.
    fn each_place(mut visit: impl FnMut(usize, usize)) {
        for tile in 0..2 {
            for channel in 0..W {
                for column in 0..W {
                    let place = Self::tile_place(channel, column);
                    visit(channel * 2 * W + tile * W + column, tile * W * W + place);
                    visit(
                        (2 * W + tile * W + channel) * W + column,
                        (2 + tile) * W * W + place,
                    );
                }
            }
        }
    }
}
