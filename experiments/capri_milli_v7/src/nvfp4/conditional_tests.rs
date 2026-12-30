//! Exhaust the actual E4M3 table independently of the GPU stopping rule.
use super::{DRAW, conditional, study::rank};
use crate::device::Device;

pub(super) fn scales() -> impl Iterator<Item = f32> {
    (1..=126).map(
        |code| {
            if code < 8 { code as f32 / 512. } else { (8 + code % 8) as f32 * 2.0_f32.powi(code / 8 - 10) }
        },
    )
}

pub(super) fn interval(magnitude: f32, scale: f32) -> (f32, f32) {
    let grid = [0., 0.5, 1., 1.5, 2., 3., 4., 6.].map(|level| level * scale);
    let high = grid.partition_point(|&level| level < magnitude);
    (grid[high.saturating_sub(1)], grid[high])
}

fn pack(values: &[f32]) -> Vec<f32> {
    values
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| f32::from_bits((pair[0].to_bits() >> 16) | (pair[1].to_bits() & 0xffff0000)))
        .collect()
}

#[test]
#[ignore = "uses CUDA"]
fn conditional_draws_match_all_covering_scales() {
    let mut device = Device::with_capacity(false, DRAW + 1);
    let seed = 0x6403adde;
    let rows = 128;
    let mut wider = 0;
    let mut changed = 0;
    for (inner, columns) in [(64, 256), (128, 128), (256, 64)] {
        let incoming = (0..rows * inner)
            .map(|index| {
                let column = index % inner;
                if column < 16 || (index / inner + column) % 7 == 0 { 0. } else { (1 << (column % 5)) as f32 }
            })
            .collect::<Vec<_>>();
        let energies = (0..inner)
            .map(|column| incoming.iter().skip(column).step_by(inner).map(|value| value * value).sum::<f32>())
            .collect::<Vec<_>>();
        let mut matrix = (0..inner * columns)
            .map(|index| ((index * 71 + index / 43 * 53) % 509) as f32 / 128. - 2.)
            .collect::<Vec<_>>();
        matrix[0] = 1024.; // The tensor multiplier is one.
        let weights = incoming.len() / 2;
        let destination = weights + matrix.len();
        let peak = DRAW - 1;
        let mut commands = Vec::new();
        let end = conditional(&mut commands, [rows, inner, columns], [0, weights, destination, peak], 7);
        assert!(end < peak);
        device.upload(0, &pack(&incoming));
        device.upload(weights, &matrix);
        device.upload(peak, &[matrix[0], f32::from_bits(seed)]);
        device.execute(&commands);
        let observed = device.download(destination, matrix.len() / 2);
        assert_eq!(device.download(destination + matrix.len() / 2, inner), energies);
        let mut expected = vec![0.; matrix.len()];
        for block in 0..matrix.len() / 16 {
            let start = block / columns * 16;
            let position = |lane| (start + lane) * columns + block % columns;
            let maximum = (0..16).map(|lane| matrix[position(lane)].abs()).fold(0., f32::max);
            let cost = |scale, weighted| {
                let mut costs: [f32; 16] = std::array::from_fn(|lane| {
                    let magnitude = matrix[position(lane)].abs();
                    let (lower, upper) = interval(magnitude, scale);
                    let energy = if weighted { energies[start + lane] } else { 1. };
                    (magnitude - lower) * (upper - magnitude) * energy
                });
                for length in [8, 4, 2, 1] {
                    for part in 0..length {
                        costs[part] = costs[2 * part] + costs[2 * part + 1];
                    }
                }
                costs[0]
            };
            let candidates = scales().filter(|scale| 6. * scale >= maximum);
            let mut best = (0, f32::INFINITY, 0.);
            let mut original = (f32::INFINITY, 0.);
            for (index, scale) in candidates.enumerate() {
                let weighted = cost(scale, true);
                if weighted < best.1 {
                    best = (index, weighted, scale);
                }
                if index < 4 && cost(scale, false) < original.0 {
                    original = (cost(scale, false), scale);
                }
            }
            wider += usize::from(best.0 >= 4);
            changed += usize::from(best.1 < cost(original.1, true));
            for lane in 0..16 {
                let index = position(lane);
                let value = matrix[index];
                let (lower, upper) = interval(value.abs(), best.2);
                let high = rank(16 * block + lane, 7, seed) * (upper - lower) < value.abs() - lower;
                expected[index] = (if high { upper } else { lower }).copysign(value);
            }
        }
        let expected = pack(&expected);
        for (index, (&observed, &target)) in observed.iter().zip(&expected).enumerate() {
            assert_eq!(observed.to_bits(), target.to_bits(), "inner={inner} word={index}");
        }
    }
    assert!(wider > 0 && changed > 0);
}
