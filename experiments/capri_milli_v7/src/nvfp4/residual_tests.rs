use super::{
    DRAW, Nvfp4,
    conditional_tests::{interval, scales},
    study::{gradient_plan, rank},
};
use crate::device::{Command, Device, kernel};

#[test]
fn every_digit_pair_has_unit_coefficient_in_the_conditional_mean() {
    let [rows, inner, columns] = [64, 128, 128];
    let scratch = 65536;
    for (policy, levels) in [
        (Nvfp4::Triple, 2),
        (Nvfp4::Expanded, 2),
        (Nvfp4::ThreeLevels, 3),
        (Nvfp4::FourLevels, 4),
        (Nvfp4::Aligned, 4),
        (Nvfp4::Tight, 2),
        (Nvfp4::Tapered, 2),
        (Nvfp4::TightThree, 3),
        (Nvfp4::TightFour, 4),
        (Nvfp4::Matched, 4),
        (Nvfp4::MatchedFive, 5),
        (Nvfp4::Smooth, 4),
        (Nvfp4::SmoothTapered, 4),
    ] {
        for accumulate in [false, true] {
            let original = Command::Product {
                left: 0,
                right: 16384,
                output: 32768,
                dimensions: [1, rows, inner, columns],
                transpose: [true, false],
                add: accumulate,
                decoded: false,
            };
            let mut commands = Vec::new();
            super::residual::product(&mut commands, &original, scratch, [(1, false), (2, false)], 0, policy).unwrap();
            let mut coefficients = vec![vec![0; levels]; levels];
            let mut first_product = true;
            let matrix = scratch + levels * rows * inner / 2;
            for command in commands {
                let Command::Product { left, right, add, decoded, .. } = command else { continue };
                assert!(decoded);
                assert_eq!(add, accumulate || !first_product);
                first_product = false;
                let first = (left - scratch) / (rows * inner / 2);
                let second = (right - matrix) / (inner * columns / 2);
                if second < levels {
                    coefficients[first][second] += 1;
                } else {
                    // A sampled tail stands for the sum of all remaining digits.
                    for coefficient in &mut coefficients[first][second - levels..] {
                        *coefficient += 1;
                    }
                }
            }
            assert_eq!(coefficients, vec![vec![1; levels]; levels]);
        }
    }
}

#[test]
fn correction_budgets_and_counter_ranges() {
    for passes in 1..=5 {
        let projections = 24 + (passes - 1) * 28;
        for (policy, products, draws) in [
            (Nvfp4::Residual, 3, 4),
            (Nvfp4::Triple, 6, 6),
            (Nvfp4::Expanded, 8, 4),
            (Nvfp4::ThreeLevels, 12, 8),
            (Nvfp4::FourLevels, 20, 10),
            (Nvfp4::Aligned, 20, 10),
            (Nvfp4::Tight, 6, 6),
            (Nvfp4::Tapered, 9, 7),
            (Nvfp4::TightThree, 12, 8),
            (Nvfp4::TightFour, 20, 10),
            (Nvfp4::Matched, 20, 10),
            (Nvfp4::MatchedFive, 30, 12),
            (Nvfp4::Smooth, 20, 10),
            (Nvfp4::SmoothTapered, 25, 11),
        ] {
            let (plan, _) = gradient_plan(passes, Some((policy, true, true)));
            let mut ranges = Vec::new();
            let mut multiplications = 0;
            for command in &plan.commands {
                match command {
                    Command::Product { decoded: true, .. } => multiplications += 1,
                    Command::Kernel { name, blocks, scalars, .. } if name.contains("round_") => {
                        let count = blocks * if name.contains("columns") { 2048 } else { 128 };
                        ranges.push((0x9e3779b9_u32.wrapping_mul(*scalars.last().unwrap()), count as u32));
                    }
                    Command::Kernel { name, scalars, .. } if name.contains("residual_rows") => {
                        ranges.push((scalars[1], scalars[0]));
                    }
                    Command::Kernel { name, scalars, .. } if name.contains("residual_columns") => {
                        let size = scalars[1];
                        ranges.push((scalars[2], size));
                        let parameters = name
                            .split("Lm")
                            .skip(1)
                            .map(|field| field.trim_end_matches('E').parse::<usize>().unwrap())
                            .collect::<Vec<_>>();
                        if parameters[1] == 1 {
                            for part in 0..parameters[0] - 1 {
                                ranges.push((scalars[3].wrapping_add(size * part as u32), size));
                            }
                        }
                    }
                    _ => {}
                }
            }
            assert_eq!(multiplications, products * projections);
            assert_eq!(ranges.len(), draws * projections);
            ranges.sort_unstable();
            for (index, &(first, size)) in ranges.iter().enumerate() {
                let next = ranges[(index + 1) % ranges.len()].0;
                assert!(next.wrapping_sub(first) >= size);
            }
            if passes == 5 {
                println!("{policy:?} products={multiplications} bytes={}", plan.elements * 4);
            }
        }
    }
}

fn decoded(device: &Device, offset: usize, size: usize) -> Vec<f32> {
    device
        .download(offset, size / 2)
        .into_iter()
        .flat_map(|word| [f32::from_bits(word.to_bits() << 16), f32::from_bits(word.to_bits() & 0xffff0000)])
        .collect()
}

#[test]
#[ignore = "uses CUDA"]
fn nearest_peak_changes_at_every_reachable_midpoint() {
    let mut device = Device::with_capacity(false, DRAW + 1);
    let mut peaks = vec![1024., 51., 0., 0.000001, 0.002];
    for (lower, upper) in scales().zip(scales().skip(1)) {
        let boundary = 3. * (lower + upper);
        if boundary < 2048. {
            peaks.extend([boundary.next_down(), boundary, boundary.next_up()]);
        }
    }
    let size = (peaks.len() * 16).next_multiple_of(128);
    let mut values = vec![0.; size];
    for (block, &maximum) in peaks.iter().enumerate() {
        values[16 * block] = maximum;
        values[16 * block + 1] = maximum * (15. / 17.);
    }
    device.upload(0, &values);
    device.upload(DRAW - 1, &[peaks.iter().copied().fold(0., f32::max), 0.]);
    device.execute(&[kernel("residual_rows", &[2, 2], size / 128, &[0, size, DRAW - 1, DRAW], &[size as u32, 0])]);
    let first = decoded(&device, size, size);
    for (block, &maximum) in peaks.iter().enumerate() {
        let mut nearest = 0.;
        let mut best = f32::INFINITY;
        for scale in scales() {
            let distance = (maximum - 6. * scale).abs();
            if distance <= best {
                best = distance;
                nearest = scale;
            }
        }
        let (lower, upper) = interval(maximum.min(6. * nearest), nearest);
        assert_eq!(first[block * 16], if maximum > (lower + upper) * 0.5 { upper } else { lower });
        for index in block * 16..block * 16 + 16 {
            assert!((values[index] - first[index]).abs() <= (maximum * 3. / 17.).max(3. / 512.));
        }
    }
    // At M = 51 the rule selects 9. The digit for 45 is 36.
    assert_eq!(values[17] - first[17], 9.);
}

#[test]
#[ignore = "uses CUDA"]
fn smooth_operands_match_arithmetic_ramps() {
    let mut device = Device::with_capacity(false, DRAW + 1);
    let size = 131072;
    // All 65536 fractional bit patterns in both signs. Use an
    // interval that ends at a power of two.
    let values: Vec<_> = (0..size)
        .map(|position| f32::from_bits(0x3fff0000 + (position as u32 & 65535) + ((position as u32 >> 16) << 31)))
        .collect();
    let reference = size;
    let scratch = size * 2;
    let peak = DRAW - 1;
    device.upload(0, &values);
    device.upload(peak, &[values[65535], f32::from_bits(17)]);
    for (style, slope) in [(4, 4), (5, 8)] {
        device.execute(&[kernel("transition_operand", &[], size / 128, &[0, reference], &[slope])]);
        for stride in [1, 128] {
            let levels = if stride == 1 { style } else { 4 };
            let encode = |input, conversion| {
                let addresses = [input, scratch, peak, DRAW];
                if stride == 1 {
                    kernel("residual_rows", &[levels, conversion], size / 128, &addresses, &[size as u32, 297])
                } else {
                    kernel(
                        "residual_columns",
                        &[levels, 0, conversion],
                        size / 2048,
                        &addresses,
                        &[stride, size as u32, 297, 0],
                    )
                }
            };
            device.execute(&[encode(0, style)]);
            let actual = decoded(&device, scratch, size * levels);
            device.execute(&[encode(reference, 2)]);
            assert!(actual == decoded(&device, scratch, size * levels));
        }
    }
}

#[test]
#[ignore = "uses CUDA"]
fn residual_planes_match_explicit_codebooks() {
    let mut device = Device::with_capacity(false, DRAW + 1);
    let seed = 0x72abad51;
    let size = 4096;
    let mut values = (0..size).map(|index| (index as f32 * 0.019).sin() * 41.).collect::<Vec<_>>();
    values[..128].fill(0.);
    values[128] = 1024.; // Unit tensor scale for every level.
    let peak = DRAW - 1;
    device.upload(0, &values);
    device.upload(peak, &[1024., f32::from_bits(seed)]);
    let origin = 273;
    let extra = 93157;
    for (levels, style) in [(2, 0), (3, 0), (4, 0), (4, 1), (2, 2), (3, 2), (4, 2), (2, 3), (3, 3), (4, 3), (5, 3)] {
        for stride in [1, 64, 128, 256] {
            let tails = style != 2 && stride != 1;
            if stride == 1 && (style == 1 || (style == 3 && levels < 4)) {
                continue;
            }
            let addresses = [0, size, peak, DRAW];
            let command = if stride == 1 {
                kernel("residual_rows", &[levels, style], size / 128, &addresses, &[size as u32, origin])
            } else {
                kernel(
                    "residual_columns",
                    &[levels, usize::from(tails), style],
                    size / 2048,
                    &addresses,
                    &[stride as u32, size as u32, origin, extra],
                )
            };
            device.execute(&[command]);
            let planes = if tails { 2 * levels - 1 } else { levels };
            let actual = decoded(&device, size, size * planes);
            let mut remainder = values.clone();
            if style % 2 == 1 {
                for value in &mut remainder {
                    let bits = value.to_bits();
                    *value = f32::from_bits((bits + 32767 + ((bits >> 16) & 1)) & 0xffff0000);
                }
            }
            let coordinate = |position: usize| {
                if stride == 1 {
                    position
                } else {
                    let block = position / 16;
                    (block / stride * 16 + position % 16) * stride + block % stride
                }
            };
            for level in 0..levels {
                for start in (0..size).step_by(16) {
                    let maximum =
                        (start..start + 16).map(|position| remainder[coordinate(position)].abs()).fold(0., f32::max);
                    let multiplier = if style >= 2 { 0.25_f32.powi(level as i32) } else { 1. };
                    let factors = || scales().map(|factor| factor * multiplier);
                    let scale = factors().find(|scale| 6. * scale >= maximum).unwrap();
                    let nearest = if style >= 2 {
                        factors()
                            .min_by(|first, second| {
                                (maximum - 6. * first)
                                    .abs()
                                    .total_cmp(&(maximum - 6. * second).abs())
                                    .then_with(|| second.total_cmp(first))
                            })
                            .unwrap()
                    } else {
                        scale
                    };
                    for position in start..start + 16 {
                        let index = coordinate(position);
                        let value = remainder[index];
                        let (lower, upper) = interval(value.abs(), scale);
                        let sample = |offset: u32| {
                            let uniform = rank(position + offset as usize, 0, seed);
                            let high = uniform * (upper - lower) < value.abs() - lower;
                            (if high { upper } else { lower }).copysign(value)
                        };
                        let expected = if level + 1 == levels {
                            sample(origin)
                        } else {
                            if tails {
                                let target = sample(extra + (level * size) as u32);
                                assert_eq!(actual[(levels + level) * size + index], target);
                            }
                            let (below, above) = interval(value.abs().min(6. * nearest), nearest);
                            (if value.abs() > (below + above) * 0.5 { above } else { below }).copysign(value)
                        };
                        assert_eq!(actual[level * size + index], expected);
                        remainder[index] -= expected;
                    }
                }
            }
        }
    }
}
