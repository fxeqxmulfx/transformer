//! NVFP4 operands for the two adjoints of each Norm-E linear projection.
//! The five-way classifier is a fused kernel. The batched attention products
//! and all forward operations keep the original v7 arithmetic.
use crate::{
    device::{Command, kernel},
    model::SCHEDULE,
    workspace::Plan,
};
use capri_milli_mixed::data::mix64;

/// How much work to spend fitting block scales in the backward pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Nvfp4 {
    Cover,
    Weights,
    Fit,
}

impl Nvfp4 {
    pub fn name(self) -> &'static str {
        match self {
            Self::Cover => "cover",
            Self::Weights => "weights",
            Self::Fit => "fit",
        }
    }
}

// One additional word in the existing batch upload. Graph captures must
// read a different word after each replay, including after a restart.
pub const DRAW: usize = SCHEDULE + 3;

pub fn draw(seed: u64, update: usize) -> f32 {
    f32::from_bits(mix64(seed ^ mix64(update as u64)) as u32)
}

fn encode(
    commands: &mut Vec<Command>,
    [source, destination]: [usize; 2],
    (maximum, compute_peak): (usize, bool),
    count: usize,
    stride: usize,
    ordinal: usize,
    fit: bool,
) {
    assert!(count.is_multiple_of(128));
    assert!(stride.is_power_of_two() && count.is_multiple_of(16 * stride));
    if compute_peak {
        commands.push(kernel("operand_peak", &[], (count / 128).min(256), &[source, maximum], &[count as u32]));
    }
    let addresses = [source, destination, maximum, DRAW];
    let parameters = [usize::from(fit)];
    if stride == 1 {
        commands.push(kernel("round_rows", &parameters, count / 128, &addresses, &[ordinal as u32]));
    } else {
        assert!(count.is_multiple_of(2048));
        commands.push(kernel("round_columns", &parameters, count / 2048, &addresses, &[stride as u32, ordinal as u32]));
    }
}

/// Fit finite sets of covering scales before sampling. Keep separate keys
/// for each occurrence of each operand, even for the same recurrent weight.
/// The two optional subsets are for isolating errors in the diagnostic.
pub fn apply(plan: &mut Plan, policy: Nvfp4, inputs: bool, weights: bool) {
    let start = plan.elements;
    let mut commands = Vec::new();
    let mut ordinal = 0;
    // Two operands per adjoint, two adjoints per linear operation.
    let maximum = start;
    let scratch = start + 2048;
    commands.push(Command::Clear(maximum, 2048));
    let mut saved_peaks = std::collections::BTreeMap::new();
    let mut last_incoming = None;
    for mut command in std::mem::take(&mut plan.commands) {
        let previous = last_incoming.take();
        if let Command::Product {
            ref mut left,
            ref mut right,
            output,
            dimensions: [1, rows, inner, columns],
            transpose: [transposed, false],
            ref mut decoded,
            ..
        } = command
            && output >= plan.forward_end
        {
            let first = ordinal;
            ordinal += 2;
            let selected = if transposed { weights } else { inputs };
            if selected {
                *decoded = true;
                let middle = scratch + rows * inner / 2;
                let end = middle + inner * columns / 2;
                // Consecutive products on the captured stream share both scratch buffers.
                plan.elements = plan.elements.max(end);
                // Weight and input adjoints are adjacent. They read the same
                // incoming derivative along different axes. Cache only its
                // maximum and forget it at the next command boundary.
                let incoming = (*left, rows * inner);
                let reuse = !transposed && previous == Some(incoming);
                if transposed {
                    last_incoming = Some(incoming);
                }
                encode(
                    &mut commands,
                    [*left, scratch],
                    (if reuse { maximum + first - 2 } else { maximum + first }, !reuse),
                    rows * inner,
                    if transposed { rows } else { 1 },
                    first,
                    policy == Nvfp4::Fit,
                );
                // Saved forward activations and effective matrices stay
                // immutable throughout the reverse pass, including recurrent
                // uses of the same projection. Keep every draw independent
                // of the cache by assigning its ordinal before this lookup.
                assert!(*right < plan.forward_end);
                let slot = maximum + first + 1;
                let saved = *saved_peaks.entry((*right, inner * columns)).or_insert(slot);
                encode(
                    &mut commands,
                    [*right, middle],
                    (saved, saved == slot),
                    inner * columns,
                    columns,
                    first + 1,
                    policy == Nvfp4::Fit || (policy == Nvfp4::Weights && !transposed),
                );
                *left = scratch;
                *right = middle;
            }
        }
        commands.push(command);
    }
    assert!(ordinal > 0 && ordinal <= 2048);
    plan.commands = commands;
}

#[cfg(test)]
mod study;
