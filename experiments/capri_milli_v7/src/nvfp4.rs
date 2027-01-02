//! Quantized operands for the two adjoints of each Norm-E linear projection.
//! The five-way classifier is a fused kernel. The batched attention products
//! and all forward operations keep the original v7 arithmetic.
use crate::{
    device::{Command, kernel},
    model::SCHEDULE,
    workspace::Plan,
};
use capri_milli_mixed::data::mix64;

mod residual;

/// Projection rounding and multiplication in the backward pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Nvfp4 {
    Cover,
    Weights,
    Fit,
    /// Minimize the conditional squared error of GW at the drawn G.
    Conditional,
    /// A second NVFP4 term for the effective weight matrix in GW.
    Residual,
    /// Correct both operands with three products per adjoint.
    Triple,
    /// Multiply the full two-term representations with four products.
    Expanded,
    /// Three residual levels using six products per adjoint.
    ThreeLevels,
    /// Four residual levels using ten products per adjoint.
    FourLevels,
    /// Four levels with saved inputs and weights aligned to the BF16 forward.
    Aligned,
    /// Two levels with the nearest peak scale and BF16 saved operands.
    Tight,
    /// Three levels in GW and two in the parameter adjoint.
    Tapered,
    /// Three levels with the nearest peak scale and BF16 saved operands.
    TightThree,
    /// Four levels with the nearest peak scale and BF16 saved operands.
    TightFour,
    /// Match both BF16 operands, including the incoming derivative.
    Matched,
    /// Five levels with both operands matched to BF16.
    MatchedFive,
    /// A continuous BF16 transition for G with slope four.
    Smooth,
    /// Slope eight with five GW levels and four parameter levels.
    SmoothTapered,
    /// Restrict 16-wide NVFP4 block factors in GW to exact INT8 products.
    Integer,
    /// Use the paper's eight-wide integer-exact W4A8 format in GW.
    Hybrid,
}

impl Nvfp4 {
    pub fn name(self) -> &'static str {
        match self {
            Self::Cover => "cover",
            Self::Weights => "weights",
            Self::Fit => "fit",
            Self::Conditional => "conditional",
            Self::Residual => "residual",
            Self::Triple => "triple",
            Self::Expanded => "expanded",
            Self::ThreeLevels => "three-levels",
            Self::FourLevels => "four-levels",
            Self::Aligned => "aligned",
            Self::Tight => "tight",
            Self::Tapered => "tapered",
            Self::TightThree => "tight-three",
            Self::TightFour => "tight-four",
            Self::Matched => "matched",
            Self::MatchedFive => "matched-five",
            Self::Smooth => "smooth",
            Self::SmoothTapered => "smooth-tapered",
            Self::Integer => "integer",
            Self::Hybrid => "hybrid",
        }
    }
}

impl std::str::FromStr for Nvfp4 {
    type Err = &'static str;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "cover" => Ok(Self::Cover),
            "weights" => Ok(Self::Weights),
            "fit" => Ok(Self::Fit),
            "conditional" => Ok(Self::Conditional),
            "residual" => Ok(Self::Residual),
            "triple" => Ok(Self::Triple),
            "expanded" => Ok(Self::Expanded),
            "three-levels" => Ok(Self::ThreeLevels),
            "four-levels" => Ok(Self::FourLevels),
            "aligned" => Ok(Self::Aligned),
            "tight" => Ok(Self::Tight),
            "tapered" => Ok(Self::Tapered),
            "tight-three" => Ok(Self::TightThree),
            "tight-four" => Ok(Self::TightFour),
            "matched" => Ok(Self::Matched),
            "matched-five" => Ok(Self::MatchedFive),
            "smooth" => Ok(Self::Smooth),
            "smooth-tapered" => Ok(Self::SmoothTapered),
            "integer" => Ok(Self::Integer),
            "hybrid" => Ok(Self::Hybrid),
            _ => Err("unsupported --nvfp4 policy"),
        }
    }
}

// One additional word in the existing batch upload. Graph captures must
// read a different word after each replay, including after a restart.
pub const DRAW: usize = SCHEDULE + 3;

pub fn draw(seed: u64, update: usize) -> f32 {
    f32::from_bits(mix64(seed ^ mix64(update as u64)) as u32)
}

fn peak_command(source: usize, count: usize, destination: usize) -> Command {
    kernel("operand_peak", &[], (count / 128).min(256), &[source, destination], &[count as u32])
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
        commands.push(peak_command(source, count, maximum));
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

/// Replace only the short contraction GW. Both operands of the long
/// contraction remain independently rounded, unrestricted NVFP4.
fn integer_product(
    commands: &mut Vec<Command>,
    [rows, inner, columns]: [usize; 3],
    [incoming, weights, output, scratch]: [usize; 4],
    [incoming_peak, weight_peak]: [usize; 2],
    ordinal: usize,
    policy: Nvfp4,
    add: bool,
) {
    assert!(matches!((inner, columns), (64, 256) | (128, 128) | (256, 64)));
    assert!(rows.is_multiple_of(64) && incoming.is_multiple_of(4) && output.is_multiple_of(2));
    let packed = scratch + rows * inner / 4;
    let factors = packed + inner * columns / 4;
    assert!(factors + rows <= scratch + (rows * inner + inner * columns) / 2);
    commands.push(kernel(
        "integer_weights",
        &[if policy == Nvfp4::Hybrid { 3 } else { 4 }],
        inner * columns / 128,
        &[weights, packed, weight_peak, DRAW],
        &[columns as u32, (ordinal + 1) as u32],
    ));
    commands.push(kernel(
        "integer_rows",
        &[inner, usize::from(policy == Nvfp4::Hybrid)],
        rows / 4,
        &[incoming, scratch, factors, incoming_peak, weight_peak, DRAW],
        &[ordinal as u32],
    ));
    commands.push(kernel(
        "integer_projection",
        &[inner, columns],
        rows * columns / (4 * 16 * 32),
        &[scratch, packed, factors, output],
        &[u32::from(add)],
    ));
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
            left,
            right,
            output,
            dimensions: [1, rows, inner, columns],
            transpose: [transposed, false],
            add,
            ..
        } = command
            && output >= plan.forward_end
        {
            let first = ordinal;
            ordinal += 2;
            let selected = if transposed { weights } else { inputs };
            if selected {
                let middle = scratch + rows * inner / 2;
                let end = middle + inner * columns / 2;
                // Consecutive products on the captured stream share both scratch buffers.
                plan.elements = plan.elements.max(end);
                // Weight and input adjoints are adjacent. They read the same
                // incoming derivative along different axes. Cache only its
                // maximum and forget it at the next command boundary.
                let incoming = (left, rows * inner);
                let reuse = !transposed && previous == Some(incoming);
                if transposed {
                    last_incoming = Some(incoming);
                }
                // Saved forward activations and effective matrices stay
                // immutable throughout the reverse pass, including recurrent
                // uses of the same projection. Keep every draw independent
                // of the cache by assigning its ordinal before this lookup.
                assert!(right < plan.forward_end);
                let slot = maximum + first + 1;
                let saved = *saved_peaks.entry((right, inner * columns)).or_insert(slot);
                let peak = if reuse { maximum + first - 2 } else { maximum + first };
                if let Some(required) = residual::product(
                    &mut commands,
                    &command,
                    scratch,
                    [(peak, !reuse), (saved, saved == slot)],
                    first,
                    policy,
                ) {
                    plan.elements = plan.elements.max(required);
                    continue;
                }
                if !transposed && matches!(policy, Nvfp4::Integer | Nvfp4::Hybrid) {
                    if !reuse {
                        commands.push(peak_command(left, rows * inner, peak));
                    }
                    if saved == slot {
                        commands.push(peak_command(right, inner * columns, saved));
                    }
                    integer_product(
                        &mut commands,
                        [rows, inner, columns],
                        [left, right, output, scratch],
                        [peak, saved],
                        first,
                        policy,
                        add,
                    );
                    continue;
                }
                encode(
                    &mut commands,
                    [left, scratch],
                    (peak, !reuse),
                    rows * inner,
                    if transposed { rows } else { 1 },
                    first,
                    matches!(policy, Nvfp4::Fit | Nvfp4::Conditional | Nvfp4::Residual),
                );
                if policy == Nvfp4::Conditional && !transposed {
                    if saved == slot {
                        commands.push(peak_command(right, inner * columns, saved));
                    }
                    plan.elements = plan.elements.max(conditional(
                        &mut commands,
                        [rows, inner, columns],
                        [scratch, right, middle, saved],
                        first + 1,
                    ));
                } else {
                    encode(
                        &mut commands,
                        [right, middle],
                        (saved, saved == slot),
                        inner * columns,
                        columns,
                        first + 1,
                        matches!(policy, Nvfp4::Fit | Nvfp4::Conditional | Nvfp4::Residual)
                            || (policy == Nvfp4::Weights && !transposed),
                    );
                }
                command = Command::Product {
                    left: scratch,
                    right: middle,
                    output,
                    dimensions: [1, rows, inner, columns],
                    transpose: [transposed, false],
                    add,
                    decoded: true,
                };
            }
        }
        commands.push(command);
    }
    assert!(ordinal > 0 && ordinal <= 2048);
    plan.commands = commands;
}

fn conditional(
    commands: &mut Vec<Command>,
    [rows, inner, columns]: [usize; 3],
    [incoming, weights, destination, peak]: [usize; 4],
    ordinal: usize,
) -> usize {
    let groups = rows / 32;
    assert!(rows.is_multiple_of(32) && inner.is_power_of_two() && columns.is_power_of_two());
    assert!((groups * inner).is_multiple_of(128));
    let energies = destination + inner * columns / 2;
    let partials = energies + inner;
    commands.push(kernel("incoming_energy", &[], groups * inner / 128, &[incoming, partials], &[inner as u32]));
    commands.push(Command::Clear(energies, inner));
    commands.push(kernel("sum_groups", &[], inner / 4, &[partials, energies], &[inner as u32, groups as u32]));
    commands.push(kernel(
        "conditional_weights",
        &[],
        inner * columns / 128,
        &[weights, destination, peak, DRAW, energies],
        &[columns as u32, ordinal as u32],
    ));
    partials + groups * inner
}

#[cfg(test)]
mod study;

#[cfg(test)]
mod integer_tests;

#[cfg(test)]
mod conditional_tests;

#[cfg(test)]
mod residual_tests;

#[cfg(test)]
mod bias;
