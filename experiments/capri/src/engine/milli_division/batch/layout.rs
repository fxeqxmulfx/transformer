//! Where each buffer of a case lies in its arena, in words of 4 bytes from the arena's start.
//!
//! The parameters, their moments and the small tables last from update to update. The rows of an
//! update and the rows of the held-out score share the rest: the score runs between updates, and an
//! update writes every row buffer it reads.
use super::{HELD_ROWS, TRAIN_ROWS};
use crate::engine::{MILLI_ATTENTION_MASK_BITS, Result};

pub(super) const WIDTH: usize = 32;
pub(super) const VOCAB: usize = 97;
pub(super) const BANDS: usize = WIDTH / 2;
pub(super) const LENGTH: usize = 2;
/// Words of each buffer start at a multiple of this, so that every buffer is 256-byte aligned.
const ALIGN: usize = 64;

const _: () = assert!(MILLI_ATTENTION_MASK_BITS == 16);

struct Arena {
    words: usize,
}

impl Arena {
    fn take(&mut self, words: usize) -> usize {
        let at = self.words;
        self.words += words.div_ceil(ALIGN) * ALIGN;
        at
    }
}

/// The row buffers of a forward pass over `rows` rows, and the residual outputs of its layers:
/// one a layer for an update, two in turn for a score.
pub(super) struct Planes {
    pub rows: usize,
    pub inputs: usize,
    pub labels: usize,
    pub embedded: usize,
    pub hidden: usize,
    pub logits: usize,
    pub logit_gradient: usize,
    pub losses: usize,
    pub predictions: usize,
    pub qkv: usize,
    pub attention_input: usize,
    pub rotated: usize,
    pub probabilities: usize,
    pub output: usize,
    pub midpoint: usize,
    pub preactivation: usize,
    pub activated: usize,
    pub branch: usize,
    pub normalized_write: usize,
    pub normalized_input: usize,
    pub normalized_qkv: usize,
    pub context: usize,
    pub write: usize,
    pub scaled_write: usize,
    pub sum: usize,
    pub scores: usize,
    pub score_inverse: usize,
    outputs: usize,
    output_count: usize,
}

impl Planes {
    fn new(arena: &mut Arena, rows: usize, output_count: usize) -> Self {
        let plane = rows * WIDTH;
        let attention = rows * LENGTH;
        Self {
            rows,
            inputs: arena.take(rows),
            labels: arena.take(rows),
            embedded: arena.take(plane),
            hidden: arena.take(plane),
            logits: arena.take(rows * VOCAB),
            logit_gradient: arena.take(rows * VOCAB),
            losses: arena.take(rows),
            predictions: arena.take(rows),
            qkv: arena.take(3 * plane),
            attention_input: arena.take(3 * plane),
            rotated: arena.take(3 * plane),
            probabilities: arena.take(attention),
            output: arena.take(plane),
            midpoint: arena.take(plane),
            preactivation: arena.take(plane),
            activated: arena.take(plane),
            branch: arena.take(plane),
            normalized_write: arena.take(plane),
            normalized_input: arena.take(plane),
            normalized_qkv: arena.take(3 * plane),
            context: arena.take(plane),
            write: arena.take(plane),
            scaled_write: arena.take(plane),
            sum: arena.take(plane),
            scores: arena.take(attention),
            score_inverse: arena.take(2 * rows),
            outputs: arena.take(output_count * plane),
            output_count,
        }
    }

    /// The residual output of layer `layer`.
    pub fn output_of(&self, layer: usize) -> usize {
        self.outputs + (layer % self.output_count) * self.rows * WIDTH
    }
}

/// The row buffers that only the reverse pass of an update uses.
pub(super) struct Reverse {
    pub upstream: usize,
    pub matrix_input: usize,
    pub preactivation: usize,
    pub ffn_activation: usize,
    pub qkv: usize,
    pub score_gradient: usize,
    pub value_gradient: usize,
    pub anchor_gradient: usize,
    pub rotated_gradient: usize,
    pub normalized_gradient: usize,
    pub raw_qkv_gradient: usize,
    pub scale_gradient: usize,
    gradients: usize,
}

impl Reverse {
    fn new(arena: &mut Arena, rows: usize, layers: usize) -> Self {
        let plane = rows * WIDTH;
        Self {
            upstream: arena.take(plane),
            matrix_input: arena.take(plane),
            preactivation: arena.take(plane),
            ffn_activation: arena.take(plane),
            qkv: arena.take(3 * plane),
            score_gradient: arena.take(rows * LENGTH),
            value_gradient: arena.take(plane),
            anchor_gradient: arena.take(plane),
            rotated_gradient: arena.take(3 * plane),
            normalized_gradient: arena.take(3 * plane),
            raw_qkv_gradient: arena.take(3 * plane),
            scale_gradient: arena.take(rows),
            gradients: arena.take(layers * plane),
        }
    }

    /// The adjoint of the residual output of layer `layer`, of an update of `TRAIN_ROWS` rows.
    pub fn gradient_of(&self, layer: usize) -> usize {
        self.gradients + layer * TRAIN_ROWS * WIDTH
    }

    pub fn gradients(&self) -> usize {
        self.gradients
    }
}

/// A case's arena.
pub(super) struct Layout {
    /// The flags the kernels read, and the mask's own flags that `arm` starts them from.
    pub flags: usize,
    pub base_flags: usize,
    /// The case's own scalars: the projected norm parts, the input norm parts, the score order,
    /// the gain of the attention write, the gain of the residual sum before the FFN, the depth
    /// gain of the FFN write, and one.
    pub norm_parts: usize,
    pub input_parts: usize,
    pub score_order: usize,
    pub attention_gain: usize,
    pub sum_gain: usize,
    pub depth_gain: usize,
    pub one: usize,
    pub now: usize,
    pub coefficients: usize,
    pub parameters: usize,
    pub values: usize,
    pub gradient: usize,
    pub first: usize,
    pub second: usize,
    pub table_rows: usize,
    pub table_gradient: usize,
    pub transpose: usize,
    pub weight_gradient: usize,
    pub base: usize,
    pub base_rope: usize,
    pub angles: usize,
    pub rope: usize,
    pub held_out_tokens: usize,
    pub held_out_labels: usize,
    pub train: Planes,
    pub reverse: Reverse,
    pub score: Planes,
    pub words: usize,
}

impl Layout {
    /// The arena of a case of `layers` layers with `parameters` parameters.
    pub fn new(layers: usize, parameters: usize) -> Result<Self> {
        let mut arena = Arena { words: 0 };
        let header = arena.take(ALIGN);
        let mut layout = Self {
            flags: header,
            base_flags: header + 1,
            norm_parts: header + 2,
            input_parts: header + 3,
            score_order: header + 4,
            attention_gain: header + 5,
            sum_gain: header + 6,
            depth_gain: header + 7,
            one: header + 8,
            now: header + 9,
            coefficients: header + 10,
            parameters,
            values: arena.take(parameters),
            gradient: arena.take(parameters),
            first: arena.take(parameters),
            second: arena.take(parameters),
            table_rows: arena.take(VOCAB * WIDTH),
            table_gradient: arena.take(VOCAB * WIDTH),
            transpose: arena.take((VOCAB * WIDTH).max(3 * WIDTH * WIDTH)),
            weight_gradient: arena.take(3 * WIDTH * WIDTH),
            base: arena.take(LENGTH * BANDS),
            base_rope: arena.take(2 * LENGTH * BANDS),
            angles: arena.take(LENGTH * BANDS),
            rope: arena.take(2 * LENGTH * BANDS),
            held_out_tokens: arena.take(HELD_ROWS),
            held_out_labels: arena.take(HELD_ROWS),
            train: Planes::new(&mut Arena { words: 0 }, 0, 1),
            reverse: Reverse::new(&mut Arena { words: 0 }, 0, 0),
            score: Planes::new(&mut Arena { words: 0 }, 0, 1),
            words: 0,
        };
        let rows_start = arena.words;
        let mut update = Arena { words: rows_start };
        layout.train = Planes::new(&mut update, TRAIN_ROWS, layers);
        layout.reverse = Reverse::new(&mut update, TRAIN_ROWS, layers);
        let mut score = Arena { words: rows_start };
        layout.score = Planes::new(&mut score, HELD_ROWS, 2);
        layout.words = update.words.max(score.words);
        if layout.words * 4 > u32::MAX as usize {
            return Err("a case's arena exceeds the kernels' 32-bit stride".into());
        }
        Ok(layout)
    }

    pub fn bytes(&self) -> usize {
        4 * self.words
    }
}
