use crate::{
    CapriMilliV7,
    device::{Device, GRADIENT},
    engine,
    lookup::{self, WINDOWS},
    model::{self, INPUT, Variant, WIDTH},
    train_with_normalized_projections, train_with_normalized_values,
};

const PROJECTIONS: Variant = Variant::NormalizedProjections;
const MATRIX: usize = WIDTH * WIDTH;

#[test]
#[ignore = "uses CUDA"]
fn stabilized_columns_differentiate_the_full_loss_at_a_zero_column() {
    use crate::workspace::Plan;
    let variant = Variant::StabilizedProjections;
    let mut weights = variant.initial(101);
    weights[model::matrices()..variant.controller_start()].fill(0.25);
    let start = model::shape().down(3);
    let column = (start..start + MATRIX).step_by(WIDTH);
    for index in column.clone() {
        weights[index] = 0.0;
    }
    let (plan, gradient) = Plan::gradient(variant, 3, None);
    let mut device = Device::with_capacity(true, plan.elements);
    let batch = lookup::batch(101, 640, 4, true);
    device.upload(INPUT, &batch);
    super::objective(&mut device, &plan.commands, &weights, &batch);
    let derivatives = device.download(gradient, weights.len());
    assert!(derivatives.iter().all(|value| value.is_finite()));
    let norm = column.clone().map(|index| f64::from(derivatives[index]).powi(2)).sum::<f64>().sqrt();
    assert!(norm > 0.0);
    let forward = Plan::audit(variant, 3, true);
    assert!(forward.elements <= plan.elements);
    let distance = 1.0e-5_f64;
    let mut moved_loss = |sign: f64| {
        for index in column.clone() {
            weights[index] = (sign * distance * f64::from(derivatives[index]) / norm) as f32;
        }
        super::objective(&mut device, &forward.commands, &weights, &batch)
    };
    let measured = (moved_loss(1.0) - moved_loss(-1.0)) / (2.0 * distance);
    println!("zero column derivative {norm}, central difference {measured}");
    assert!((measured - norm).abs() < 0.01 * norm);
}

#[test]
#[ignore = "uses CUDA"]
fn stabilized_columns_reload_and_pass_the_distribution_audit() {
    for variant in [Variant::StabilizedProjections, Variant::BoundedControls] {
        reload_and_audit(variant);
    }
}

fn reload_and_audit(variant: Variant) {
    let directory = std::env::temp_dir().join(format!("capri-milli-{}-frozen-{}", variant.name(), std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    let mut weights = variant.initial(101);
    weights[model::matrices()..variant.controller_start()].fill(0.25);
    if variant == Variant::BoundedControls {
        weights[model::shape().gains()..model::shape().offsets()].fill(1.25);
        weights[model::shape().parameters()..model::matrices()].fill(-0.2);
    }
    // A zero column in the first query matrix exercises the new denominator.
    let start = model::shape().q(0);
    for index in (start..start + MATRIX).step_by(WIDTH) {
        weights[index] = 0.0;
    }
    let mut bytes = vec![0; 8];
    bytes.extend(weights.into_iter().flat_map(f32::to_le_bytes));
    std::fs::write(directory.join("final.bin"), bytes).unwrap();
    let manifest = format!("Capri-Milli v8\ntask n-hop-lookup\narchitecture {}\n", variant.name());
    std::fs::write(directory.join("model.txt"), manifest).unwrap();
    let mut network = crate::CapriMilli::<true>::load(&directory).unwrap();
    assert_eq!(network.name(), variant.name());
    assert_eq!(network.passes(), 5);
    network.verify_zero_mismatch().unwrap();
    std::fs::remove_dir_all(directory).unwrap();
}

/// Materialize each effective matrix independently. Columns are strided
/// because the kernels store one contiguous row per output coordinate.
fn project(raw: &[f32], effective: &mut [f32], inputs: usize, gain: f64) {
    let outputs = MATRIX / inputs;
    for column in 0..inputs {
        let indices = (column..MATRIX).step_by(inputs);
        let squared = indices.clone().map(|index| f64::from(raw[index]).powi(2)).sum::<f64>();
        assert!(squared > 0.0);
        let multiplier = gain * (outputs as f64 / (inputs as f64 * squared)).sqrt();
        for index in indices {
            effective[index] = (f64::from(raw[index]) * multiplier) as f32;
        }
    }
}

fn equivalent_weights(weights: &[f32]) -> Vec<f32> {
    let mut result = weights[..model::matrices()].to_vec();
    let shape = model::shape();
    for start in (shape.q(0)..shape.gains()).step_by(MATRIX) {
        project(&weights[start..], &mut result[start..], WIDTH, 1.0);
    }
    for gate in 0..8 {
        let start = PROJECTIONS.controller_start() + 2 * gate * MATRIX;
        let destination = result.len();
        result.resize(destination + 2 * MATRIX, 0.);
        project(&weights[start..], &mut result[destination..], 256, 1.0);
        let gain = f64::from(weights[model::matrices() + gate]);
        project(&weights[start + MATRIX..], &mut result[destination + MATRIX..], 64, gain);
    }
    result
}

#[test]
fn initialization_only_adds_gate_directions_and_zero_gains() {
    let original = Variant::NormalizedValues.initial(100);
    let weights = PROJECTIONS.initial(100);
    assert_eq!(weights.len(), 666_152);
    assert_eq!(&weights[..model::matrices()], &original[..model::matrices()]);
    assert_eq!(&weights[model::matrices()..PROJECTIONS.controller_start()], &[0.; 8]);
    for gate in 0..8 {
        let start = model::matrices() + 2 * gate * MATRIX;
        assert_eq!(&original[start..start + MATRIX], &weights[start + 8..start + 8 + MATRIX]);
    }
    let effective = equivalent_weights(&weights);
    assert_eq!(original.len(), effective.len());
    for gate in effective[model::matrices()..].as_chunks::<{ 2 * MATRIX }>().0 {
        assert!(gate[MATRIX..].iter().all(|value| *value == 0.));
    }
}

#[test]
#[ignore = "uses CUDA"]
fn effective_weights_agree_with_independent_columns_and_gates_can_open() {
    let mut device = Device::new(true);
    let batch = lookup::batch(100, 2 * WINDOWS, 5, true);
    device.upload(INPUT, &batch);
    let mut weights = PROJECTIONS.initial(100);
    let first = super::score(&mut device, PROJECTIONS, 1, &weights);
    assert_eq!(first, super::score(&mut device, PROJECTIONS, 5, &weights));
    let mut commands = model::ordered_training(PROJECTIONS, 3);
    commands.truncate(commands.len() - 2);
    device.execute(&commands);
    let gains = device.download(GRADIENT + model::matrices(), 8);
    assert!(gains.iter().all(|value| value.is_finite() && *value != 0.));
    let matrices = device.download(GRADIENT + PROJECTIONS.controller_start(), 16 * MATRIX);
    assert!(matrices.iter().all(|value| *value == 0.));
    weights[model::matrices()..PROJECTIONS.controller_start()]
        .copy_from_slice(&[0.25, -0.25, 0.125, 0.75, 0.33, -0.1, -0.05, 0.5]);
    let actual = super::score(&mut device, PROJECTIONS, 3, &weights);
    assert_ne!(first, actual);
    let expected = super::score(&mut device, Variant::NormalizedValues, 3, &equivalent_weights(&weights));
    for (value, target) in actual.iter().zip(expected) {
        assert!((value - target).abs() < 0.003, "{value} versus {target}");
    }
}

#[test]
#[ignore = "uses CUDA"]
fn checked_column_training_resumes_exactly_and_reloads_the_right_graph() {
    let root = std::env::temp_dir().join(format!("capri-projection-test-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    let continuous = root.join("continuous");
    let split = root.join("split");
    crate::train_with_checks(&continuous, 100, 12, 12, true).unwrap();
    train_with_normalized_projections(&split, 100, 12, 5, true).unwrap();
    assert!(crate::train_original(&split, 100, 12, 12, true).is_err());
    assert!(train_with_normalized_values(&split, 100, 12, 12, true).is_err());
    train_with_normalized_projections(&split, 100, 12, 12, true).unwrap();
    for file in ["resume.bin", "final.bin"] {
        assert!(std::fs::read(continuous.join(file)).unwrap() == std::fs::read(split.join(file)).unwrap());
    }
    let (_, _, trained) = engine::read_checkpoint(&split.join("final.bin"), PROJECTIONS.parameters()).unwrap();
    assert!(trained[model::matrices()..PROJECTIONS.controller_start()].iter().all(|gain| *gain != 0.));
    let mut network = CapriMilliV7::load(&split).unwrap();
    assert_eq!(network.name(), PROJECTIONS.name());
    assert_eq!(network.passes(), 5);
    network.verify_zero_mismatch().unwrap();
    drop(network);
    std::fs::copy(split.join("final.bin"), root.join("bare.bin")).unwrap();
    let bare = CapriMilliV7::load(&root.join("bare.bin")).unwrap();
    assert_eq!(bare.name(), PROJECTIONS.name());
    assert_eq!(bare.passes(), 5);
    std::fs::remove_dir_all(root).unwrap();
}
