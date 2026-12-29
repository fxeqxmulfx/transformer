use crate::{
    ARCHITECTURE, CapriMilliV7, MAXIMUM_PASSES,
    device::{Command, Device, kernel},
    lookup::{POSITIONS, ROWS},
    model::{Variant, WIDTH, ordered_training, plan},
    train_with_checks, train_with_normalized_values,
};

const NORMALIZED: Variant = Variant::NormalizedValues;

fn head_symbol(reverse: usize, role: usize) -> String {
    let Command::Kernel { name, .. } = kernel("heads", &[reverse, role], 1, &[], &[]) else { unreachable!() };
    name
}

#[test]
fn only_projected_value_heads_change() {
    assert_eq!(ARCHITECTURE.initial(100), NORMALIZED.initial(100));
    for passes in 1..=MAXIMUM_PASSES {
        for (training, ordered) in [(false, false), (true, false), (true, true)] {
            let commands = |variant| {
                if ordered { ordered_training(variant, passes) } else { plan(variant, passes, training) }
            };
            let mut expected = commands(ARCHITECTURE);
            for reverse in 0..=usize::from(training) {
                let raw = head_symbol(reverse, 2);
                let mut replacements = 0;
                for command in &mut expected {
                    if let Command::Kernel { name, .. } = command
                        && *name == raw
                    {
                        *name = head_symbol(reverse, 4);
                        replacements += 1;
                    }
                }
                assert_eq!(replacements, 2 + 2 * passes);
            }
            assert_eq!(commands(NORMALIZED), expected);
        }
    }
}

#[test]
#[ignore = "uses CUDA"]
fn value_layout_and_adjoint_match_double_precision() {
    let mut device = Device::new(true);
    let elements = ROWS * WIDTH;
    let addresses = [0, elements, 2 * elements, 3 * elements, 0, 0, 0, 0];
    let mut input = vec![0_f32; elements];
    let mut incoming = vec![0_f32; elements];
    let tokens = [0, 1, POSITIONS - 1, POSITIONS, ROWS - 1];
    for token in tokens {
        for (head, scale) in [0., 0.00001, 0.5, 12.].into_iter().enumerate() {
            let source = token * WIDTH + 32 * head;
            let output = ((token / POSITIONS * 4 + head) * POSITIONS + token % POSITIONS) * 32;
            for lane in 0..32 {
                input[source + lane] = ((lane + token) % 19) as f32 * scale;
                incoming[output + lane] = ((lane + head) % 7) as f32 - 3.;
            }
        }
    }
    device.upload(addresses[0], &input);
    device.upload(addresses[3], &incoming);
    let positions = [POSITIONS as u32];
    device.execute(&[
        kernel("heads", &[0, 4], ROWS, &addresses, &positions),
        kernel("heads", &[1, 4], ROWS, &addresses, &positions),
    ]);
    let actual = device.download(addresses[1], elements);
    let gradient = device.download(addresses[2], elements);
    for token in tokens {
        for head in 0..4 {
            let source = token * WIDTH + 32 * head;
            let output = ((token / POSITIONS * 4 + head) * POSITIONS + token % POSITIONS) * 32;
            let vector = input[source..source + 32].iter().copied().map(f64::from).collect::<Vec<_>>();
            let changes = incoming[output..output + 32].iter().copied().map(f64::from);
            let denominator = (vector.iter().map(|value| value * value).sum::<f64>() / 32. + 2_f64.powi(-23)).sqrt();
            let product = vector.iter().zip(changes.clone()).map(|(value, change)| value * change).sum::<f64>();
            for (lane, change) in changes.enumerate() {
                let normalized = vector[lane] / denominator;
                let derivative = change / denominator - vector[lane] * product / (32. * denominator.powi(3));
                assert!((f64::from(actual[output + lane]) - normalized).abs() < 1e-6);
                let error = (f64::from(gradient[source + lane]) - derivative).abs();
                assert!(error < 2e-6 * (1. + change.abs() / denominator + derivative.abs()), "{error} at {source}");
            }
        }
    }
}

#[test]
#[ignore = "uses CUDA"]
fn normalized_values_survive_restart_and_inference() {
    let directory = std::env::temp_dir().join(format!("capri-normalized-values-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    train_with_normalized_values(&directory, 100, 8, 4, true).unwrap();
    assert!(train_with_checks(&directory, 100, 8, 8, true).is_err());
    train_with_normalized_values(&directory, 100, 8, 8, true).unwrap();
    let mut network = CapriMilliV7::load(&directory.join("final.bin")).unwrap();
    assert_eq!(network.name(), NORMALIZED.name());
    network.verify_zero_mismatch().unwrap();
    std::fs::remove_dir_all(directory).unwrap();
}
