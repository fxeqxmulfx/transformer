use crate::{
    device::{Device, GRADIENT},
    lookup::{self, ROWS, SAMPLES, WINDOWS},
    model::{self, INPUT, LOGITS, Variant, WIDTH, plan},
    reference,
};
use capri_milli_mixed::data::Random;

mod bounded_controls;
mod gain_rounding;
mod projections;
mod reads;
mod values;

#[test]
fn canonical_model_and_input_boundaries() {
    assert_eq!(crate::ARCHITECTURE, Variant::NormalizedProjections);
    assert_eq!(crate::ARCHITECTURE.parameters(), 666_152);
    assert_eq!(crate::DEFAULT_PASSES, 5);
    assert!(crate::prediction_batch(&[]).is_err());
    assert!(crate::prediction_batch(&[0; lookup::POSITIONS + 1]).is_err());
    assert!(crate::prediction_batch(&[lookup::PADDING as u32]).is_err());
    assert!(crate::prediction_batch(&[u32::MAX]).is_err());
    let full = crate::prediction_batch(&[66; lookup::POSITIONS]).unwrap();
    assert_eq!(full[ROWS], (lookup::POSITIONS - 1) as f32);
    for passes in [0, 11] {
        assert!(crate::CapriMilliV7::with_passes(std::path::Path::new("unused"), passes).is_err());
    }
}

#[test]
#[ignore = "uses CUDA"]
fn train_resume_and_predict_with_the_historical_controller() {
    use crate::{CapriMilliV7, engine, train_original};
    let train = |path: &std::path::Path, seed, updates, stop| train_original(path, seed, updates, stop, false);
    let directory = std::env::temp_dir().join(format!("capri-milli-v7-test-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    let variant = Variant::UnnormalizedController;
    let parameters = variant.parameters();
    train(&directory, 100, 8, 3).unwrap();
    let (update, _, saved) = engine::read_checkpoint(&directory.join("resume.bin"), 3 * parameters).unwrap();
    assert_eq!(update, 3);
    assert!(saved[parameters..].iter().any(|&value| value != 0.));
    assert!(!directory.join("final.bin").exists());
    assert!(train(&directory, 101, 8, 8).is_err());
    assert!(train(&directory, 100, 9, 9).is_err());
    check_resumed_update(&directory, &saved);
    train(&directory, 100, 8, 8).unwrap();
    let (completed, _, weights) = engine::read_checkpoint(&directory.join("final.bin"), parameters).unwrap();
    assert_eq!(completed, 8);
    assert_ne!(&saved[..parameters], weights.as_slice());
    let batch = lookup::batch(lookup::TEST, 0, 11, false);
    let expected = {
        let mut device = Device::new(false);
        device.upload(INPUT, &batch);
        score(&mut device, variant, 7, &weights)
    };
    let mut network = CapriMilliV7::load(&directory).unwrap();
    assert_eq!(network.update(), 8);
    assert_eq!(network.name(), variant.name());
    assert_eq!(network.passes(), 7);
    for window in [0, 4, 9] {
        let tokens = batch[window * lookup::POSITIONS..=batch[ROWS + window] as usize]
            .iter()
            .map(|value| *value as u32)
            .collect::<Vec<_>>();
        let logits = network.logits(&tokens).unwrap();
        assert_eq!(logits, expected[window * 5..][..5]);
        assert_eq!(network.predict(&tokens).unwrap(), engine::answer(&logits));
    }
    std::fs::remove_dir_all(directory).unwrap();
}

/// Check the first resumed AdamW step against a host calculation. Its actual
/// gradient is read back to avoid relying on deterministic atomic reductions.
fn check_resumed_update(directory: &std::path::Path, saved: &[f32]) {
    use crate::engine::{self, Training};
    use capri_milli_mixed::schedule::{scalars, wsd};
    let variant = crate::ORIGINAL;
    let parameters = variant.parameters();
    // Exercise a nonzero curriculum without waiting for validation at step 250.
    let checkpoint = directory.join("resume.bin");
    let mut bytes = std::fs::read(&checkpoint).unwrap();
    bytes[4..8].copy_from_slice(&3u32.to_le_bytes());
    std::fs::write(&checkpoint, bytes).unwrap();
    let mut device = Device::new(false);
    let training = |stop_at| Training { variant, name: "v7", seed: 100, directory, matched: None, updates: 8, stop_at };
    engine::train(&mut device, training(3)).unwrap();
    for (index, (&actual, &expected)) in device.download(0, saved.len()).iter().zip(saved).enumerate() {
        assert_eq!(actual, expected, "restored slot {index}");
    }
    engine::train(&mut device, training(4)).unwrap();
    let (update, bound, resumed) = engine::read_checkpoint(&checkpoint, saved.len()).unwrap();
    assert_eq!((update, bound), (4, 3));
    let [decay, rate, root] = scalars(4, wsd(4, 8), 0.001, 0.1);
    let mut batch = lookup::batch(100, 3 * WINDOWS, bound, true);
    batch.extend_from_slice(&[decay, rate, root]);
    assert!(device.download(INPUT, batch.len()) == batch);
    let gradients = device.download(GRADIENT, parameters);
    let controls = model::shape().gains()..model::matrices();
    // At this step the gate matrices have zero gradient but nonzero history.
    assert_eq!(lookup::passes(100, 4), 1);
    assert!(gradients[controls.end..].iter().all(|&value| value == 0.));
    assert!(saved[parameters + controls.end..2 * parameters].iter().any(|&value| value != 0.));
    for (index, gradient) in gradients.into_iter().enumerate() {
        let first = saved[parameters + index];
        let second = saved[2 * parameters + index];
        let moment = (gradient - first).mul_add(0.1, first);
        let square = second.mul_add(0.98, gradient * 0.02 * gradient);
        let previous = if controls.contains(&index) { saved[index] } else { saved[index] * decay };
        let weight = previous - rate * moment / (square.sqrt() / root + 1.0e-8);
        assert_eq!(resumed[index], weight, "weight {index}");
        assert_eq!(resumed[parameters + index], moment, "first moment {index}");
        assert_eq!(resumed[2 * parameters + index], square, "second moment {index}");
    }
}

fn feedback_variants() -> impl Iterator<Item = Variant> {
    (1..=6).map(Variant::from_index).chain([Variant::UnnormalizedController])
}

#[test]
#[ignore = "uses CUDA"]
fn controller_receives_raw_input_and_twice_the_memory_mean() {
    let variant = Variant::UnnormalizedController;
    assert_eq!(variant.initial(100), Variant::from_index(2).initial(100));
    let mut device = Device::new(true);
    let commands = plan(variant, 2, true);
    let joins = commands
        .iter()
        .filter_map(|command| match command {
            crate::device::Command::Kernel { name, addresses, .. } if name.contains("join") => {
                Some((command, addresses))
            }
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(joins.len(), 16);
    let (forward, addresses) = joins[0];
    let [input, message, joined, input_gradient, message_gradient, incoming] = addresses[..] else { unreachable!() };
    let current = (0..2 * WIDTH).map(|index| index as f32 - 31.0).collect::<Vec<_>>();
    let mean = current.iter().map(|value| value * 0.25).collect::<Vec<_>>();
    device.upload(input, &current);
    device.upload(message, &mean);
    device.execute(std::slice::from_ref(forward));
    let expected = current
        .as_chunks::<WIDTH>()
        .0
        .iter()
        .flat_map(|row| row.iter().copied().chain(row.iter().map(|value| value * 0.5)))
        .collect::<Vec<_>>();
    assert_eq!(device.download(joined, 4 * WIDTH), expected);
    device.upload(input_gradient, &[1.0; 2 * WIDTH]);
    device.upload(message_gradient, &[3.0; 2 * WIDTH]);
    device.upload(incoming, &expected);
    device.execute(std::slice::from_ref(joins.last().unwrap().0));
    assert_eq!(device.download(input_gradient, 2 * WIDTH), current.iter().map(|value| value + 1.).collect::<Vec<_>>());
    assert_eq!(
        device.download(message_gradient, 2 * WIDTH),
        current.iter().map(|value| value + 3.).collect::<Vec<_>>()
    );
}

fn score(device: &mut Device, variant: Variant, passes: usize, weights: &[f32]) -> Vec<f32> {
    device.upload(0, weights);
    device.execute(&plan(variant, passes, false));
    device.download(LOGITS, 5 * WINDOWS)
}

#[test]
#[ignore = "uses CUDA"]
fn reference_closed_gate_and_causality() {
    let mut device = Device::new(true);
    let mut batch = lookup::batch(lookup::TEST, 0, 11, false);
    let baseline = Variant::Baseline.initial(100);
    let shape = model::shape();
    let mut nonzero = baseline.clone();
    nonzero[shape.parameters()..].copy_from_slice(&Random(7).normals(8 * WIDTH, 0.4));
    device.upload(INPUT, &batch);
    let expected = score(&mut device, Variant::Baseline, 1, &nonzero);
    let doubles: Vec<_> = nonzero.iter().copied().map(f64::from).collect();
    for window in [0, 4, 9] {
        let tokens: Vec<_> = batch[window * lookup::POSITIONS..=batch[ROWS + window] as usize]
            .iter()
            .map(|value| *value as u32)
            .collect();
        let inputs = reference::states(shape, &doubles, &tokens);
        let table = capri_milli_mixed::model::rows(&doubles, shape);
        let exact = capri_milli_mixed::model::scores(&table[..5], inputs.last().unwrap().last().unwrap());
        for (actual, target) in expected[5 * window..][..5].iter().zip(exact) {
            assert!((f64::from(*actual) - target).abs() < 0.003, "{window} {actual} vs {target}");
        }
    }
    for variant in feedback_variants() {
        let mut weights = variant.initial(100);
        weights[..baseline.len()].copy_from_slice(&nonzero);
        for passes in [1, 2, 5, 10] {
            assert_eq!(score(&mut device, variant, passes, &weights), expected);
        }
    }
    let variant = Variant::from_index(6);
    let weights = open(variant);
    let initial = score(&mut device, variant, 1, &weights);
    let later = score(&mut device, variant, 3, &weights);
    assert_ne!(initial, later);
    let position = batch[ROWS] as usize;
    batch[position + 1..lookup::POSITIONS].fill(7.);
    device.upload(INPUT, &batch);
    assert_eq!(score(&mut device, variant, 3, &weights), later);
    batch[ROWS] = 2.;
    device.upload(INPUT, &batch);
    let exact = reference::logits(shape, &doubles, &[[batch[0] as u32, batch[1] as u32, batch[2] as u32]]);
    let actual = score(&mut device, Variant::Baseline, 1, &nonzero);
    for index in 0..5 {
        assert!((f64::from(actual[index]) - exact[index]).abs() < 0.003);
    }
}

fn open(variant: Variant) -> Vec<f32> {
    let mut weights = variant.initial(100);
    let mut random = Random(9);
    let start = model::shape().parameters();
    let count = model::matrices() - start;
    weights[start..start + count].copy_from_slice(&random.normals(count, 0.15));
    if variant.normalizes_projections() {
        weights[model::matrices()..variant.controller_start()].fill(0.15);
        return weights;
    }
    for gate in weights[variant.controller_start()..].as_chunks_mut::<32768>().0 {
        gate[16384..].copy_from_slice(&random.normals(16384, 0.012));
    }
    weights
}

fn objective(device: &mut Device, commands: &[crate::device::Command], weights: &[f32], batch: &[f32]) -> f64 {
    device.upload(0, weights);
    device.execute(commands);
    let scores = device.download(LOGITS, 5 * SAMPLES);
    scores
        .as_chunks::<5>()
        .0
        .iter()
        .zip(&batch[ROWS + SAMPLES..])
        .map(|(row, &target)| {
            let peak = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            row.iter().map(|value| f64::from(value - peak).exp()).sum::<f64>().ln()
                + f64::from(peak - row[target as usize])
        })
        .sum::<f64>()
        / SAMPLES as f64
}

#[test]
#[ignore = "uses CUDA"]
fn backpropagation_through_three_passes() {
    let mut device = Device::new(true);
    let batch = lookup::batch(100, 640, 4, true);
    device.upload(INPUT, &batch);
    for variant in feedback_variants().chain([Variant::NormalizedValues, Variant::NormalizedProjections]) {
        let weights = open(variant);
        let mut commands = plan(variant, 3, true);
        commands.truncate(commands.len() - 2);
        objective(&mut device, &commands, &weights, &batch);
        let gradients = device.download(GRADIENT, weights.len());
        assert!(gradients.iter().all(|value| value.is_finite()));
        let shape = model::shape();
        let boundaries = [
            0,
            shape.q(0),
            shape.q(1),
            shape.q(3),
            shape.gains(),
            shape.offsets(),
            shape.parameters(),
            shape.parameters() + 1024,
            model::matrices(),
            variant.controller_start(),
            weights.len(),
        ];
        let stop = commands
            .iter()
            .position(|command| matches!(command,crate::device::Command::Kernel{name,..} if name.contains("classify")))
            .unwrap();
        commands.truncate(stop + 1);
        for region in boundaries.windows(2) {
            let range = region[0]..region[1];
            if range.is_empty() {
                continue;
            }
            let length = gradients[range.clone()].iter().map(|value| f64::from(*value).powi(2)).sum::<f64>().sqrt();
            assert!(length > 1e-7);
            let distance = 0.002 / (length.max(1.0));
            let mut difference = |sign: f64| {
                let mut parameters = weights.clone();
                for coordinate in range.clone() {
                    parameters[coordinate] += (sign * distance * f64::from(gradients[coordinate]) / length) as f32;
                }
                objective(&mut device, &commands, &parameters, &batch)
            };
            let measured = (difference(1.) - difference(-1.)) / (2. * distance);
            let relative = (measured - length).abs() / length;
            println!("{} {range:?} {length:.6} measured {measured:.6} relative {relative:.5}", variant.name());
            assert!((measured - length).abs() < 0.02 * length + 0.0004);
        }
    }
}

#[test]
#[ignore = "uses CUDA"]
fn ordered_gradients_match_the_original_and_repeat_bit_for_bit() {
    use crate::{ARCHITECTURE, zero_mismatch::Step};
    use capri_milli_mixed::schedule::{scalars, wsd};
    let mut device = Device::new(false);
    let mut batch = lookup::batch(100, 0, 10, true);
    batch.extend_from_slice(&scalars(1, wsd(1, 30000), 0.001, 0.1));
    let mut initial = open(ARCHITECTURE);
    let count = initial.len();
    initial.resize(3 * count, 0.);
    let passes = 5;
    device.upload(0, &initial);
    device.upload(INPUT, &batch);
    device.execute(&plan(ARCHITECTURE, passes, true));
    let reference = device.download(GRADIENT, count);
    let graph = Step::capture(&device, ARCHITECTURE, passes, true);
    let mut run = || {
        device.upload(0, &initial);
        graph.advance(&mut device, &batch, 1).unwrap();
        (device.download(GRADIENT, count), device.download(0, initial.len()))
    };
    let (gradients, state) = run();
    let (repeated, restored) = run();
    for (left, right) in gradients.iter().chain(&state).zip(repeated.iter().chain(&restored)) {
        assert!(left.is_finite());
        assert_eq!(left.to_bits(), right.to_bits());
    }
    let shape = model::shape();
    let groups = [
        0,
        shape.q(0),
        shape.gains(),
        shape.offsets(),
        shape.parameters(),
        shape.parameters() + 8 * WIDTH,
        model::matrices(),
        count,
    ];
    for pair in groups.windows(2) {
        let range = pair[0]..pair[1];
        let mut error = 0.;
        let mut norm = 0.;
        for index in range.clone() {
            error += f64::from(gradients[index] - reference[index]).powi(2);
            norm += f64::from(reference[index]).powi(2);
        }
        let relative = (error / norm).sqrt();
        println!("ordered gradient {range:?} relative difference {relative:e}");
        assert!(relative < 0.0001, "{range:?}: {relative:e}");
    }
}

#[test]
#[ignore = "uses CUDA"]
fn checked_training_matches_a_restart_and_audits_frozen_weights() {
    use crate::{CapriMilliV7, train, train_with_checks};
    let root = std::env::temp_dir().join(format!("capri-replay-test-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    let continuous = root.join("continuous");
    let split = root.join("split");
    train_with_checks(&continuous, 100, 12, 12, true).unwrap();
    train_with_checks(&split, 100, 12, 3, true).unwrap();
    assert!(train(&split, 100, 12, 12).is_err());
    train_with_checks(&split, 100, 12, 12, true).unwrap();
    for name in ["resume.bin", "final.bin"] {
        assert!(std::fs::read(continuous.join(name)).unwrap() == std::fs::read(split.join(name)).unwrap());
    }
    let mut network = CapriMilliV7::load(&continuous).unwrap();
    let tokens = [5, 0, 6, 1, 7, 2, 8, 3, 9, 4, 66, 7];
    let before = network.probabilities(&tokens).unwrap();
    network.verify_zero_mismatch().unwrap();
    let after = network.probabilities(&tokens).unwrap();
    assert_eq!(before.map(f32::to_bits), after.map(f32::to_bits));
    assert!(before.iter().all(|value| (0.0..=1.0).contains(value)));
    assert!((before.iter().sum::<f32>() - 1.).abs() < 1.0e-6);
    std::fs::remove_dir_all(root).unwrap();
}
