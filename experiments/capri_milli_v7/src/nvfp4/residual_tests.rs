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
    for (policy, levels) in
        [(Nvfp4::Triple, 2), (Nvfp4::Expanded, 2), (Nvfp4::ThreeLevels, 3), (Nvfp4::FourLevels, 4), (Nvfp4::Aligned, 4)]
    {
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
            super::residual::product(&mut commands, &original, scratch, [(1, false), (2, false)], 0, policy);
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
                        if name.ends_with("Lm1EE") || name.ends_with("Lm2EE") {
                            for part in 0..(draws / 2 - 2) {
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
    for levels in [2, 3, 4] {
        for stride in [1, 64, 128, 256] {
            let addresses = [0, size, peak, DRAW];
            let command = if stride == 1 {
                kernel("residual_rows", &[levels], size / 128, &addresses, &[size as u32, origin])
            } else {
                kernel(
                    "residual_columns",
                    &[levels, 1],
                    size / 2048,
                    &addresses,
                    &[stride as u32, size as u32, origin, extra],
                )
            };
            device.execute(&[command]);
            let planes = if stride == 1 { levels } else { 2 * levels - 1 };
            let actual = decoded(&device, size, size * planes);
            let mut remainder = values.clone();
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
                    let scale = scales().find(|scale| 6. * scale >= maximum).unwrap();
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
                            if stride != 1 {
                                let target = sample(extra + (level * size) as u32);
                                assert_eq!(actual[(levels + level) * size + index], target);
                            }
                            (if value.abs() > (lower + upper) * 0.5 { upper } else { lower }).copysign(value)
                        };
                        assert_eq!(actual[level * size + index], expected);
                        remainder[index] -= expected;
                    }
                }
            }
        }
    }
}
