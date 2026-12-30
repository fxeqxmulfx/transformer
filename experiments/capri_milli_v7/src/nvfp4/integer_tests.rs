//! Check the two stochastic encoders independently of the matrix layout,
//! then compare every output to a scalar integer dot product.
use super::{DRAW, Nvfp4, integer_product, study::rank};
use crate::device::Device;

fn peak(values: &[f32]) -> f32 {
    values.iter().map(|value| value.abs()).fold(0., f32::max)
}

fn base(maximum: f32, tensor: f32) -> f32 {
    let mut scale = 2.0_f32.powi(((tensor.log2().floor() as i32).saturating_sub(19)).max(-110));
    while 120. * scale < maximum {
        scale *= 2.;
    }
    scale
}

fn neighbors(value: f32, multiplier: usize) -> (f32, f32) {
    if multiplier == 0 {
        return (value.floor(), value.ceil());
    }
    let levels = [0, 1, 2, 3, 4, 6, 8, 12].map(|level| (level * multiplier) as f32);
    let position = levels.partition_point(|&level| level < value);
    (levels[position.saturating_sub(1)], levels[position])
}

fn sample(value: f32, multiplier: usize, uniform: f32) -> i32 {
    let (lower, upper) = neighbors(value.abs(), multiplier);
    let result = if uniform * (upper - lower) < value.abs() - lower { upper } else { lower };
    result.copysign(value) as i32
}

fn best_multiplier(values: &[f32]) -> usize {
    let cost = |multiplier| {
        let mut errors = values
            .iter()
            .map(|value| {
                let (lower, upper) = neighbors(value.abs(), multiplier);
                (value.abs() - lower) * (upper - value.abs())
            })
            .collect::<Vec<_>>();
        while errors.len() > 1 {
            errors = errors.as_chunks::<2>().0.iter().map(|pair| pair[0] + pair[1]).collect();
        }
        errors[0]
    };
    (1..=10)
        .filter(|&multiplier| 12. * multiplier as f32 >= peak(values))
        .min_by(|&first, &second| cost(first).total_cmp(&cost(second)))
        .unwrap()
}

fn unpack(device: &Device, start: usize, count: usize) -> Vec<i32> {
    device
        .download(start, count / 4)
        .into_iter()
        .flat_map(|word| word.to_bits().to_le_bytes().map(|byte| i32::from(byte as i8)))
        .collect()
}

#[test]
fn integer_projection_coverage() {
    use crate::{device::Command, model::ARCHITECTURE, workspace::Plan};
    for passes in 1..=5 {
        let projections = 24 + (passes - 1) * 28;
        for policy in [Nvfp4::Integer, Nvfp4::Hybrid] {
            for ordered in [true, false] {
                let mut plan = Plan::new(ARCHITECTURE, passes, true, ordered);
                super::apply(&mut plan, policy, true, true);
                let mut ordinals = Vec::new();
                let mut products = 0;
                for command in plan.commands {
                    if let Command::Kernel { name, scalars, .. } = command {
                        if name.contains("integer_rows")
                            || name.contains("integer_weights")
                            || name.contains("round_columns")
                        {
                            ordinals.push(*scalars.last().unwrap());
                        }
                        products += usize::from(name.contains("integer_projection"));
                    }
                }
                ordinals.sort_unstable();
                assert_eq!(products, projections);
                assert!(ordinals.into_iter().eq(0..4 * projections as u32));
            }
        }
    }
}

#[test]
#[ignore = "uses CUDA"]
fn integer_projections_match_scalar_products() {
    let seed = 0x93fa1286;
    let mut device = Device::with_capacity(false, DRAW + 1);
    device.upload(DRAW, &[f32::from_bits(seed)]);
    let rows = 64;
    let scratch = 131072;
    let output = 65536;
    for (inner, columns) in [(64, 256), (128, 128), (256, 64)] {
        let incoming = (0..rows * inner)
            .map(|index| {
                let row = index / inner;
                if row == 0 { 0. } else { ((index * 313 % 997) as f32 - 491.25) * 2.0_f32.powi(-(row as i32 % 24)) }
            })
            .collect::<Vec<_>>();
        let weights = (0..inner * columns).map(|index| ((index * 77 % 619) as f32 - 321.5) / 256.).collect::<Vec<_>>();
        let maximum = peak(&incoming);
        let weight_peak = peak(&weights);
        let weight_base = base(weight_peak, weight_peak);
        device.upload(0, &incoming);
        device.upload(incoming.len(), &weights);
        device.upload(output - 2, &[maximum, weight_peak]);
        for policy in [Nvfp4::Integer, Nvfp4::Hybrid] {
            let width = if policy == Nvfp4::Hybrid { 8 } else { 16 };
            for add in [false, true] {
                let mut commands = Vec::new();
                integer_product(
                    &mut commands,
                    [rows, inner, columns],
                    [0, incoming.len(), output, scratch],
                    [output - 2, output - 1],
                    2,
                    policy,
                    add,
                );
                device.upload(output, &vec![1.25; rows * columns]);
                device.execute(&commands);
                let packed = unpack(&device, scratch, incoming.len());
                let matrix = unpack(&device, scratch + incoming.len() / 4, weights.len());
                let product = device.download(output, rows * columns);
                for start in (0..weights.len()).step_by(width) {
                    let column = (start / 16) % columns;
                    let first = (start / (16 * columns)) * 16 + start % 16;
                    let values = (first..first + width)
                        .map(|row| weights[row * columns + column] / weight_base)
                        .collect::<Vec<_>>();
                    let multiplier = best_multiplier(&values);
                    for (offset, value) in values.into_iter().enumerate() {
                        let index = start + offset;
                        assert_eq!(matrix[index], sample(value, multiplier, rank(index, 3, seed)));
                    }
                }
                for row in 0..rows {
                    let start = row * inner;
                    let scale = base(peak(&incoming[start..start + inner]), maximum);
                    for block in (start..start + inner).step_by(16) {
                        let limit = peak(&incoming[block..block + 16]) / scale;
                        let multiplier =
                            if policy == Nvfp4::Hybrid { 0 } else { ((limit / 12.).ceil() as usize).max(1) };
                        for index in block..block + 16 {
                            assert_eq!(
                                packed[index],
                                sample(incoming[index] / scale, multiplier, rank(index, 2, seed))
                            );
                        }
                    }
                    for column in 0..columns {
                        let sum: i64 = (0..inner)
                            .map(|position| {
                                let index = (position / 16 * columns + column) * 16 + position % 16;
                                i64::from(packed[start + position]) * i64::from(matrix[index])
                            })
                            .sum();
                        let expected = sum as f32 * (scale * weight_base) + if add { 1.25 } else { 0. };
                        assert_eq!(product[row * columns + column], expected, "{policy:?} {inner} {row} {column}");
                    }
                }
            }
        }
    }
}
