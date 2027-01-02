//! Shared by the N-Hop and modular division builds of the planner.
use super::{GATE_MATRIX, RANK, Variant, WIDTH, matrices, record, shape};
use crate::device::{Command, Device, GRADIENT};

const ORIGINAL: Variant = Variant::NormalizedProjections;
const STABILIZED: Variant = Variant::StabilizedProjections;

#[test]
fn only_the_column_offset_changes_in_every_plan() {
    assert_eq!(ORIGINAL.parameters(), STABILIZED.parameters());
    assert_eq!(ORIGINAL.initial(101), STABILIZED.initial(101));
    for passes in 1..=super::MAXIMUM_PASSES {
        for (training, ordered) in [(false, false), (true, false), (true, true)] {
            let (mut expected, reservations) = record(ORIGINAL, passes, training, ordered);
            let mut matrices = 0;
            for command in &mut expected {
                if let Command::Kernel { name, blocks, scalars, .. } = command
                    && name.contains("directions")
                {
                    let [inputs, _, _, epsilon] = scalars.as_mut_slice() else { unreachable!() };
                    assert_eq!(*epsilon, 0.0_f32.to_bits());
                    *epsilon = 1.0e-5_f32.to_bits();
                    matrices += *blocks * 4 / *inputs as usize;
                }
            }
            assert_eq!(matrices, if training { 80 } else { 40 });
            assert_eq!(record(STABILIZED, passes, training, ordered), (expected, reservations));
        }
    }
}

// The first 24 matrices are square. Each gate then narrows and expands.
fn projections() -> impl Iterator<Item = (usize, usize, Option<usize>)> {
    let square = (shape().q(0)..shape().gains()).step_by(GATE_MATRIX).map(|start| (start, WIDTH, None));
    let controllers = (0..8).flat_map(|gate| {
        let start = STABILIZED.controller_start() + 2 * gate * GATE_MATRIX;
        [(start, 2 * WIDTH, None), (start + GATE_MATRIX, RANK, Some(gate))]
    });
    square.chain(controllers)
}

#[test]
#[ignore = "uses CUDA"]
fn column_values_and_gradients_match_double_precision_including_zero() {
    for (variant, epsilon) in [(ORIGINAL, 0.0_f64), (STABILIZED, 1.0e-5_f64)] {
        let mut weights = variant.initial(101);
        let gains = [0.0_f32, -0.25, 0.5, -0.75, 1.0, 0.125, -0.5, 2.0];
        weights[matrices()..variant.controller_start()].copy_from_slice(&gains);
        for (start, inputs, _) in projections() {
            for row in weights[start..start + GATE_MATRIX].chunks_exact_mut(inputs) {
                row[0] = 0.0;
                row[1] *= 1.0e-8;
                row[2] *= 0.003;
            }
        }
        let incoming: Vec<_> = (0..weights.len()).map(|index| (index % 31) as f32 / 32.0 - 0.5).collect();

        // Execute only the actual column kernels and the eight gain reductions.
        // Keep raw weights, effective weights and gain partials before the adjoints.
        let (mut commands, reservations) = record(variant, 1, true, false);
        let [raw, projected, partials, ..] = reservations.as_slice() else { unreachable!() };
        assert_eq!(*raw, 0..weights.len());
        assert_eq!(projected.len(), weights.len());
        assert_eq!(partials.len(), 8 * RANK);
        let effective = projected.start;
        let stride = partials.end;
        commands.retain_mut(|command| {
            let Command::Kernel { name, addresses, .. } = command else { return false };
            if !name.contains("directions") && !(name == "sum_groups" && addresses[1] == GRADIENT + matrices()) {
                return false;
            }
            for address in addresses {
                if *address >= GRADIENT {
                    *address = stride + (*address - GRADIENT);
                }
                assert!(*address < 2 * stride);
            }
            true
        });
        assert_eq!(commands.len(), 7);
        let mut device = Device::with_capacity(true, 2 * stride);
        device.upload(0, &weights);
        device.upload(stride + effective, &incoming);
        device.execute(&commands);
        device.wait();
        let values = device.download(effective, weights.len());
        let gradient = device.download(stride, weights.len());
        device.wait();

        for (start, inputs, gate) in projections() {
            let outputs = GATE_MATRIX / inputs;
            let scale = (outputs as f64 / inputs as f64).sqrt();
            let gain = gate.map_or(1.0, |index| f64::from(gains[index]));
            let mut gain_derivative = 0.0;
            for column in 0..inputs {
                let indices = (start + column..start + GATE_MATRIX).step_by(inputs);
                let squared = epsilon + indices.clone().map(|index| f64::from(weights[index]).powi(2)).sum::<f64>();
                let product =
                    indices.clone().map(|index| f64::from(weights[index]) * f64::from(incoming[index])).sum::<f64>();
                let inverse = if squared == 0.0 { 0.0 } else { 1.0 / squared.sqrt() };
                gain_derivative += scale * inverse * product;
                let factor = gain * scale * inverse;
                for index in indices {
                    let weight = f64::from(weights[index]);
                    let expected = factor * weight;
                    let derivative = factor * (f64::from(incoming[index]) - weight * product * inverse.powi(2));
                    assert!(
                        (f64::from(values[index]) - expected).abs() <= 1.0e-6,
                        "{variant:?} value at {index} is {} versus {expected}, raw {weight}, squared {squared}",
                        values[index]
                    );
                    assert!(
                        (f64::from(gradient[index]) - derivative).abs() <= 1.0e-6 * factor.abs(),
                        "{variant:?} gradient at {index} is {} versus {derivative}",
                        gradient[index]
                    );
                }
            }
            if let Some(index) = gate {
                let actual = f64::from(gradient[matrices() + index]);
                assert!(
                    (actual - gain_derivative).abs() <= 1.0e-5,
                    "gain {index} at {actual} versus {gain_derivative}"
                );
            }
        }
    }
}
