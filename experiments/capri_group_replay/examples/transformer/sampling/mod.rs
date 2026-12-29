//! Estimate the uniform-first sequence penalty using a few prefix paths.
mod study;
#[cfg(test)]
mod tests;
mod training;

use capri_group_replay::policy::{GROUP_SIZE, Group, PREFIX_LIMIT, PrefixValues, ROOT, Stream};
pub use study::{Study, run};

const PATHS: usize = PREFIX_LIMIT / 2;
const PASSES: usize = 8;
const RATE: f64 = 0.125;
const STRENGTH: f64 = 0.3;

// The balanced schedule traverses every path once. The in-order schedule
// uses one rollout per pass. Both sets share the same random index range.
const _: () = assert!(PASSES == PATHS && PATHS == GROUP_SIZE);

// Each path ends just before the last bit. Both choices of the next bit
// are integrated at every visited prefix, including this last position.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Method {
    None,
    Exact,
    Root,
    Observed,
    ObservedFrozen,
    ObservedFresh,
    ObservedInOrder,
    Frozen,
    Fresh,
    Balanced,
    StratifiedPair,
    StratifiedFour,
}

struct Draws([[usize; 4]; PASSES]);

impl Draws {
    fn new(stream: &mut Stream) -> Self {
        // Reserve an independent block even when this group does not fail.
        Self(std::array::from_fn(|_| {
            std::array::from_fn(|_| (stream.uniform() * PATHS as f64) as usize)
        }))
    }
}

fn add_path(weights: &mut PrefixValues, mut prefix: usize, weight: f64) {
    while prefix >= ROOT {
        weights[prefix] += weight;
        prefix /= 2;
    }
}

impl Method {
    fn weights(self, group: Group, draws: &Draws, pass: usize) -> PrefixValues {
        let mut weights = [0.0; PREFIX_LIMIT];
        match self {
            Self::None => {}
            Self::Exact => {
                for prefix in PATHS..PREFIX_LIMIT {
                    add_path(&mut weights, prefix, 1.0 / PATHS as f64);
                }
            }
            Self::Root => weights[ROOT] = 1.0,
            Self::Observed => {
                for leaf in group {
                    add_path(&mut weights, leaf / 2, 1.0 / GROUP_SIZE as f64);
                }
            }
            Self::ObservedFrozen | Self::ObservedFresh | Self::ObservedInOrder => {
                let index = match self {
                    Self::ObservedFresh => draws.0[pass][0],
                    Self::ObservedInOrder => pass,
                    _ => draws.0[0][0],
                };
                add_path(&mut weights, group[index] / 2, 1.0);
            }
            Self::Frozen | Self::Fresh | Self::Balanced => {
                let offset = match self {
                    Self::Fresh => draws.0[pass][0],
                    Self::Balanced => {
                        // Bit reversal alternates the two halves, then the quarters.
                        let reversed = pass.reverse_bits() >> (usize::BITS - PATHS.ilog2());
                        draws.0[0][0] ^ reversed
                    }
                    _ => draws.0[0][0],
                };
                add_path(&mut weights, PATHS + offset, 1.0);
            }
            Self::StratifiedPair | Self::StratifiedFour => {
                let count = if self == Self::StratifiedPair { 2 } else { 4 };
                let width = PATHS / count;
                for (stratum, draw) in draws.0[pass].iter().take(count).enumerate() {
                    let offset = stratum * width + draw % width;
                    add_path(&mut weights, PATHS + offset, 1.0 / count as f64);
                }
            }
        }
        weights
    }
}
