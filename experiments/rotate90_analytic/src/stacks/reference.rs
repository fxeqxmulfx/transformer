//! One plain Rust function per kernel of `program`, of one slot of the kernel's arrays. The ones
//! that a kernel computes in FP32 operation by operation give the same bits; the ones that take a
//! reciprocal root from the GPU's approximation are in FP64. `gate` is in `activations::tests`,
//! and the matrix products of `score`, `train` and `train_projected` are in `plain` and
//! `plain_projected`. They share no code with the kernels.
use super::gpu;
use super::plain::{W, norm};
use crate::Placement;
use crate::data::P;
use kernite_cuda::bf16;

/// Two floats in BF16, the first in the low half.
fn pair(low: f32, high: f32) -> u32 {
    u32::from(bf16::from_f32(high).to_bits()) << 16 | u32::from(bf16::from_f32(low).to_bits())
}

/// What `tables` leaves of a slot: the operands by lane channel, the keys in BF16 fragments and the
/// keys by class and lane channel.
pub(super) struct Tables {
    pub operands: Vec<f64>,
    pub keys: Vec<(f64, f64)>,
    pub class_tiles: Vec<f64>,
}

/// The channel that the lane `c` of a quad has in place `m` of its eight.
fn lane_channel(c: usize, m: usize) -> usize {
    8 * (m / 2) + 2 * c + m % 2
}

/// The kernel `tables`. `keys` has the values of the low and high halves of each word.
pub(super) fn tables(words: &[f32], mask: Placement) -> Tables {
    let mut result = Tables {
        operands: vec![0.0; gpu::TABLE],
        keys: vec![(0.0, 0.0); gpu::KEY_WORDS],
        class_tiles: vec![0.0; 128 * W],
    };
    for word in 0..P {
        let row: Vec<f64> = words[word * W..][..W]
            .iter()
            .map(|&v| f64::from(v))
            .collect();
        let site = |bit| norm(&row, mask.has(bit)).0;
        let (numerator, denominator, class) = (
            site(Placement::NUMERATOR),
            site(Placement::DENOMINATOR),
            site(Placement::CLASS),
        );
        for c in 0..4 {
            for m in 0..8 {
                let channel = lane_channel(c, m);
                let at = word * W + 8 * c + m;
                result.operands[at] = numerator[channel];
                result.operands[P * W + at] = if m % 2 == 0 {
                    -denominator[channel + 1]
                } else {
                    denominator[channel - 1]
                };
                result.class_tiles[at] = class[channel];
            }
            let thread = word / 8 * 32 + word % 8 * 4 + c;
            for i in 0..4 {
                result.keys[4 * thread + i] = (class[2 * c + 8 * i], class[2 * c + 8 * i + 1]);
            }
        }
    }
    result
}

/// The kernel `weights`: the fragments of a layer's matrix, row by row in `matrix`.
pub(super) fn weights(matrix: &[f32]) -> Vec<u32> {
    let mut fragments = Vec::with_capacity(gpu::LAYER_WORDS);
    for thread in 0..128 {
        let (block, lane) = (thread / 32, thread % 32);
        let (channel, column) = (2 * (lane % 4), 8 * block + lane / 4);
        for i in 0..4 {
            let low = matrix[(channel + 8 * i) * W + column];
            let high = matrix[(channel + 8 * i + 1) * W + column];
            fragments.push(pair(low, high));
        }
    }
    fragments
}

/// The kernel `tiles`: the matrix of a layer by column, then by lane and channel of the lane.
pub(super) fn tiles(matrix: &[f32]) -> Vec<f32> {
    let mut result = Vec::with_capacity(W * W);
    for thread in 0..128 {
        let (c, column) = (thread % 4, thread / 4);
        for m in 0..8 {
            result.push(matrix[lane_channel(c, m) * W + column]);
        }
    }
    result
}

/// The kernel `tile_fragments`: the fragments of matrices that are in the order of the tiles.
pub(super) fn tile_fragments(tiles: &[f32]) -> Vec<u32> {
    tiles.chunks_exact(2).map(|v| pair(v[0], v[1])).collect()
}

/// The constants of an AdamW update that the kernels take.
#[derive(Clone, Copy)]
pub(super) struct Adamw {
    pub rate: f32,
    pub decay: f32,
    pub bc1: f32,
    pub root: f32,
    pub first_mix: f32,
    pub beta2: f32,
    pub second_mix: f32,
    pub epsilon: f32,
}

impl Adamw {
    /// The update of one weight, operation by operation as the kernels do it in FP32.
    pub fn step(self, p: &mut f32, m: &mut f32, v: &mut f32, g: f32) {
        let speed = self.rate / self.bc1;
        let shrink = 1.0 - self.rate * self.decay;
        *m = self.first_mix.mul_add(g - *m, *m);
        *v = self.second_mix.mul_add(g * g, *v * self.beta2);
        let divisor = v.sqrt() / self.root + self.epsilon;
        *p = *p * shrink - *m * speed / divisor;
    }
}

/// The kernel `update_matrices`: the sums of the halves of a batch update each weight of a slot.
/// SGD takes a plain step.
pub(super) fn update_matrices(
    weights: &mut [f32],
    moments: &mut [f32],
    variances: &mut [f32],
    halves: [&[f32]; 2],
    two: bool,
    update: Option<Adamw>,
    rate: f32,
) -> Vec<f32> {
    let mut gradients = Vec::with_capacity(weights.len());
    for i in 0..weights.len() {
        let mut g = halves[0][i];
        if two {
            g += halves[1][i];
        }
        gradients.push(g);
        match update {
            Some(update) => {
                update.step(&mut weights[i], &mut moments[i], &mut variances[i], g);
            }
            None => weights[i] = (-rate).mul_add(g, weights[i]),
        }
    }
    gradients
}

/// What `finish` keeps of a slot.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Finished {
    /// The place in the log, the right answers and the sum of the losses, if the column is closed.
    pub log: Option<(usize, u32, u64)>,
    pub best_correct: u32,
    pub mask: u32,
    pub improved: bool,
}

/// How `finish` is called.
#[derive(Clone, Copy)]
pub(super) struct Finish {
    pub columns: usize,
    pub column: u32,
    pub cap: u32,
    pub score_every: u32,
    pub stop_at_perfect: bool,
    pub init: bool,
    pub rows: u32,
}

impl Finish {
    /// The kernel `finish`: the log of a column of a slot from the partial sums of the warps.
    pub fn slot(
        self,
        mask: u32,
        base: u32,
        fresh: bool,
        best_correct: u32,
        losses: &[f64],
        hits: &[u32],
    ) -> Finished {
        let mut result = Finished {
            log: None,
            best_correct,
            mask,
            improved: false,
        };
        if mask & gpu::DONE != 0 {
            return result;
        }
        let place = if self.init {
            if !fresh {
                return result;
            }
            self.columns - 1
        } else {
            let step = base + self.column + 1;
            let scheduled = step.is_multiple_of(self.score_every) || step == self.cap;
            if step > self.cap || !scheduled {
                return result;
            }
            self.column as usize
        };
        let sum = losses.iter().fold(0.0, |sum, loss| sum + loss);
        let correct = hits.iter().sum::<u32>();
        result.log = Some((place, correct, sum.to_bits()));
        result.improved = (correct > best_correct || self.init) && sum.is_finite();
        if result.improved {
            result.best_correct = correct;
        }
        if (correct == self.rows && self.stop_at_perfect) || !sum.is_finite() {
            result.mask |= gpu::DONE;
        }
        result
    }
}
