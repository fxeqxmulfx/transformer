//! Extra products spend four-bit operands on the residuals of the
//! *same* projection. No new reverse traversal or reference gradient.
use super::{Command, DRAW, Nvfp4, encode, kernel, peak_command};

const MAXIMUM_OPERANDS: usize = 544;
const MAXIMUM_SIZE: usize = 9216 * 256;

fn origins(ordinal: usize, levels: usize, tightened: bool) -> [u32; 3] {
    assert!(ordinal + 1 < MAXIMUM_OPERANDS && ordinal.is_multiple_of(2));
    if levels == 2 && !tightened {
        // Match the existing rounding counters for the final two draws.
        [ordinal, ordinal + 1, MAXIMUM_OPERANDS + ordinal / 2].map(|index| (index as u32).wrapping_mul(0x9e3779b9))
    } else {
        // Each product needs one left and up to five right draws.
        // Reserve the same number of slots across both adjoints.
        let first = ordinal / 2 * if tightened { 6 } else { 5 };
        [first, first + 1, first + 2].map(|slot| u32::try_from(slot * MAXIMUM_SIZE).unwrap())
    }
}

pub(super) fn product(
    commands: &mut Vec<Command>,
    product: &Command,
    scratch: usize,
    [(incoming_peak, compute_incoming), (weight_peak, compute_weight)]: [(usize, bool); 2],
    ordinal: usize,
    policy: Nvfp4,
) -> Option<usize> {
    let &Command::Product { left, right, output, dimensions, transpose, add, .. } = product else { unreachable!() };
    let [1, rows, inner, columns] = dimensions else { unreachable!() };
    let [transposed, false] = transpose else { unreachable!() };
    // Select the incoming and saved operand conversions in residual.kernite.
    let (levels, incoming_style, saved_style) = match policy {
        Nvfp4::Residual if transposed => return None,
        Nvfp4::Residual | Nvfp4::Triple | Nvfp4::Expanded => (2, 0, 0),
        Nvfp4::ThreeLevels => (3, 0, 0),
        Nvfp4::FourLevels => (4, 0, 0),
        Nvfp4::Aligned => (4, 0, 1),
        Nvfp4::Tight => (2, 2, 3),
        Nvfp4::Tapered => (if transposed { 2 } else { 3 }, 2, 3),
        Nvfp4::TightThree => (3, 2, 3),
        Nvfp4::TightFour => (4, 2, 3),
        Nvfp4::Matched => (4, 3, 3),
        Nvfp4::MatchedFive => (5, 3, 3),
        Nvfp4::Smooth => (4, 4, 3),
        Nvfp4::SmoothTapered => (if transposed { 4 } else { 5 }, 5, 3),
        Nvfp4::Cover | Nvfp4::Weights | Nvfp4::Fit | Nvfp4::Conditional | Nvfp4::Integer | Nvfp4::Hybrid => {
            return None;
        }
    };
    let split_left = policy != Nvfp4::Residual;
    let tails = split_left && policy != Nvfp4::Expanded;
    let [left_origin, right_origin, extra] = origins(ordinal, levels, incoming_style > 1);
    let left_size = rows * inner;
    let right_size = inner * columns;
    assert!(left_size <= MAXIMUM_SIZE && right_size <= MAXIMUM_SIZE);
    assert!(left_size.is_multiple_of(2048) && right_size.is_multiple_of(2048));
    assert!(columns.is_power_of_two() && inner.is_multiple_of(16));
    let left_plane = |level| scratch + level * (left_size / 2);
    let matrix = left_plane(if split_left { levels } else { 1 });
    let right_plane = |level| matrix + level * (right_size / 2);
    if !split_left {
        assert!(!transposed);
        encode(commands, [left, scratch], (incoming_peak, compute_incoming), left_size, 1, ordinal, true);
    } else {
        if compute_incoming {
            commands.push(peak_command(left, left_size, incoming_peak));
        }
        let addresses = [left, scratch, incoming_peak, DRAW];
        if transposed {
            assert!(rows.is_power_of_two());
            commands.push(kernel(
                "residual_columns",
                &[levels, 0, incoming_style],
                left_size / 2048,
                &addresses,
                &[rows as u32, left_size as u32, left_origin, 0],
            ));
        } else {
            commands.push(kernel(
                "residual_rows",
                &[levels, incoming_style],
                left_size / 128,
                &addresses,
                &[left_size as u32, left_origin],
            ));
        }
    }
    if compute_weight {
        commands.push(peak_command(right, right_size, weight_peak));
    }
    commands.push(kernel(
        "residual_columns",
        &[levels, usize::from(tails), saved_style],
        right_size / 2048,
        &[right, matrix, weight_peak, DRAW],
        &[columns as u32, right_size as u32, right_origin, extra],
    ));

    let mut multiply = |first: usize, second: usize| {
        commands.push(Command::Product {
            left: left_plane(first),
            right: right_plane(second),
            output,
            dimensions,
            transpose,
            add: add || first != 0 || second != 0,
            decoded: true,
        });
    };
    if tails {
        // Pair left digit i with a (levels - i)-term right expansion.
        // The last product of each row samples its whole remaining tail.
        for first in 0..levels {
            let last = levels - 1 - first;
            for second in 0..last {
                multiply(first, second);
            }
            multiply(first, if first == 0 { last } else { levels + last });
        }
    } else {
        for first in 0..if split_left { levels } else { 1 } {
            for second in 0..levels {
                multiply(first, second);
            }
        }
    }
    Some(right_plane(if tails { 2 * levels - 1 } else { levels }))
}
