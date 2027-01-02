//! Check both task layouts, including the raw rotary offsets between the controls.
use super::{MAXIMUM_PASSES, Variant, WIDTH, matrices, record, shape};
use crate::device::{Command, Device, GRADIENT};

const BOUNDED: Variant = Variant::BoundedControls;
const PREVIOUS: Variant = Variant::StabilizedProjections;

#[test]
fn plans_change_only_queries_and_gains_at_all_depths() {
    let shape = shape();
    assert!(BOUNDED.initial(101) == PREVIOUS.initial(101));
    for passes in 1..=MAXIMUM_PASSES {
        for (training, ordered) in [(false, false), (true, false), (true, true)] {
            let (mut previous, reservations) = record(PREVIOUS, passes, training, ordered);
            let (mut actual, current) = record(BOUNDED, passes, training, ordered);
            assert_eq!(current, reservations);
            let effective = current[1].start;
            for command in &mut previous {
                if let Command::Kernel { addresses, .. } = command {
                    for address in addresses {
                        let parameter = *address % GRADIENT;
                        if (shape.gains()..shape.offsets()).contains(&parameter)
                            || (shape.parameters()..BOUNDED.controller_start()).contains(&parameter)
                        {
                            *address += effective;
                        }
                    }
                }
            }
            actual
                .retain(|command| !matches!(command, Command::Kernel { name, .. } if name.contains("bound_controls")));
            assert_eq!(previous, actual);
        }
    }
}

#[test]
#[ignore = "uses CUDA"]
fn values_and_adjoints_match_double_precision() {
    let shape = shape();
    let count = BOUNDED.parameters();
    let mut raw = BOUNDED.initial(101);
    let incoming: Vec<_> = (0..count).map(|index| (index % 29) as f32 / 16.0 - 0.875).collect();
    let mut commands = record(BOUNDED, 3, true, true).0;
    commands.retain_mut(|command| {
        let Command::Kernel { name, addresses, .. } = command else { return false };
        if !name.contains("bound_controls") {
            return false;
        }
        addresses.copy_from_slice(&[0, count, 2 * count, 3 * count]);
        true
    });
    assert_eq!(commands.len(), 2);
    let mut device = Device::with_capacity(true, 4 * count);
    device.upload(3 * count, &incoming);
    let unchanged = vec![42.0; count];
    let attention = shape.gains()..shape.offsets();
    let gates = matrices()..BOUNDED.controller_start();
    let queries = shape.parameters()..matrices();
    for trial in 0..3 {
        if trial == 1 {
            for (index, row) in raw[queries.clone()].as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
                let scale = [0.0, 1.0e-8, 0.25, 1.0, 10.0, 1.0e25][index % 6];
                for (channel, value) in row.iter_mut().enumerate() {
                    *value = (channel as f32 - 62.0) * scale / 32.0;
                }
            }
            for (index, parameter) in attention.clone().chain(gates.clone()).enumerate() {
                raw[parameter] = [0.0, -1.0, 1.0, -6.0, 3.0, 12.0, 60.0, -60.0][index % 8];
            }
        }
        if trial == 2 {
            // Probe both sides of the small-argument switch and a nearly closed gate.
            for (index, parameter) in attention.clone().chain(gates.clone()).enumerate() {
                let center = if attention.contains(&parameter) { 1.0 } else { 0.0 };
                raw[parameter] = center + [1.0e-9, -1.0e-8, -0.03124, 0.03125, 0.03126, -0.25, -11.0, 8.0][index % 8];
            }
        }
        device.upload(0, &raw);
        device.upload(count, &unchanged);
        device.upload(2 * count, &unchanged);
        device.execute(&commands);
        let effective = device.download(count, count);
        let gradient = device.download(2 * count, count);
        assert!(device.download(0, count) == raw);
        for untouched in [0..shape.gains(), shape.offsets()..shape.parameters(), BOUNDED.controller_start()..count] {
            assert!(effective[untouched.clone()] == unchanged[untouched.clone()]);
            assert!(gradient[untouched.clone()] == unchanged[untouched]);
        }
        if trial == 0 {
            assert_eq!(&effective[attention.clone()], &[1.0; 16]);
            assert_eq!(&effective[gates.clone()], &[0.0; 8]);
            assert!(effective[queries.clone()].iter().all(|&value| value == 0.0));
        }
        if trial == 2 {
            assert!(effective[attention.start + 6] > 0.0);
            assert_eq!(effective[gates.start], 1.0e-9);
        }
        for index in attention.clone().chain(gates.clone()) {
            let center = if attention.contains(&index) { 1.0 } else { 0.0 };
            let tangent = (f64::from(raw[index]) - center).tanh();
            let derivative = f64::from(incoming[index]) * (1.0 - tangent.powi(2));
            assert!(
                (f64::from(effective[index]) - (center + tangent)).abs() < 2.5e-7,
                "gain {index} at {} gave {}, expected {}",
                raw[index],
                effective[index],
                center + tangent
            );
            assert!(
                (f64::from(gradient[index]) - derivative).abs() < 5.0e-7,
                "adjoint {index} at {} gave {}, expected {derivative}",
                raw[index],
                gradient[index]
            );
        }
        for start in queries.clone().step_by(WIDTH) {
            let row = start..start + WIDTH;
            let mean = row.clone().map(|index| f64::from(raw[index]).powi(2)).sum::<f64>() / WIDTH as f64;
            let denominator = (1.0 + mean).sqrt();
            let query = |index: usize| f64::from(raw[index]) / denominator;
            let product =
                row.clone().map(|index| f64::from(incoming[index]) * query(index)).sum::<f64>() / WIDTH as f64;
            for index in row {
                let derivative = (f64::from(incoming[index]) - query(index) * product) / denominator;
                assert!((f64::from(effective[index]) - query(index)).abs() < 1.0e-6);
                assert!((f64::from(gradient[index]) - derivative).abs() * denominator < 1.0e-6);
            }
        }
    }
}
