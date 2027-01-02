//! Compare the two v8 revisions without taking an optimizer step.
use crate::{
    Nvfp4,
    device::Device,
    lookup::{self, SAMPLES},
    model::{self, INPUT, LOGITS, Variant, WIDTH},
    nvfp4,
    workspace::Plan,
};

const BOUNDED: Variant = Variant::BoundedControls;
const PREVIOUS: Variant = Variant::StabilizedProjections;

fn identical(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&value, &target)) in actual.iter().zip(expected).enumerate() {
        assert!(value.is_finite());
        assert_eq!(value.to_bits(), target.to_bits(), "coordinate {index} gave {value}, expected {target}");
    }
}

#[test]
#[ignore = "uses CUDA"]
fn initial_logits_and_all_raw_derivatives_match_bit_for_bit() {
    let weights = BOUNDED.initial(101);
    identical(&weights, &PREVIOUS.initial(101));
    assert_eq!(weights.len(), 666_152);
    let batch = lookup::batch(101, 640, 4, true);
    for rounding in [None, Some((Nvfp4::Weights, true, true))] {
        let capacity = [PREVIOUS, BOUNDED].map(|variant| Plan::gradient(variant, 5, rounding).0.elements);
        let mut device = Device::with_capacity(false, capacity[0].max(capacity[1]));
        device.upload(0, &weights);
        device.upload(INPUT, &batch);
        for passes in 1..=5 {
            let (previous, reference) = Plan::gradient(PREVIOUS, passes, rounding);
            let (current, location) = Plan::gradient(BOUNDED, passes, rounding);
            assert!(previous.elements <= capacity[0] && current.elements <= capacity[1]);
            device.upload(nvfp4::DRAW, &[nvfp4::draw(101, 0)]);
            device.execute(&previous.commands);
            let logits = device.download(LOGITS, 5 * SAMPLES);
            let gradient = device.download(reference, weights.len());
            device.execute(&current.commands);
            identical(&device.download(LOGITS, logits.len()), &logits);
            identical(&device.download(location, weights.len()), &gradient);
            identical(&device.download(0, weights.len()), &weights);
            println!("{passes} passes {rounding:?} matched {} logits and {} derivatives", logits.len(), gradient.len());
        }
    }
}

#[test]
#[ignore = "uses CUDA"]
fn full_loss_derivatives_with_nonzero_controls() {
    let shape = model::shape();
    let mut weights = super::open(BOUNDED);
    weights[shape.gains()..shape.offsets()].fill(1.35);
    weights[shape.offsets()..shape.parameters()].fill(0.01);
    let batch = lookup::batch(100, 640, 4, true);
    let (plan, location) = Plan::gradient(BOUNDED, 3, None);
    let forward = Plan::audit(BOUNDED, 3, true);
    let mut device = Device::with_capacity(true, plan.elements.max(forward.elements));
    device.upload(INPUT, &batch);
    super::objective(&mut device, &plan.commands, &weights, &batch);
    let gradient = device.download(location, weights.len());
    assert!(gradient.iter().all(|value| value.is_finite()));
    let memory = shape.parameters() + 8 * WIDTH;
    for (name, region) in [
        ("attention gains", shape.gains()..shape.offsets()),
        ("rotary offsets", shape.offsets()..shape.parameters()),
        ("depth queries", shape.parameters()..memory),
        ("memory queries", memory..model::matrices()),
        ("gate gains", model::matrices()..BOUNDED.controller_start()),
    ] {
        let norm = region.clone().map(|index| f64::from(gradient[index]).powi(2)).sum::<f64>().sqrt();
        assert!(norm > 1.0e-7);
        let distance = 0.002 / norm.max(1.0);
        let mut moved_loss = |sign: f64| {
            let mut moved = weights.clone();
            for index in region.clone() {
                moved[index] += (sign * distance * f64::from(gradient[index]) / norm) as f32;
            }
            super::objective(&mut device, &forward.commands, &moved, &batch)
        };
        let measured = (moved_loss(1.0) - moved_loss(-1.0)) / (2.0 * distance);
        println!("{name} derivative {norm:.8}, central difference {measured:.8}");
        assert!((measured - norm).abs() < 0.02 * norm + 0.0004);
    }
}

// A numerical check of the N-Hop construction in the v8 README. Each name
// queries the question marks in one rotary plane. The tied classifier reads
// the answer in a third channel, orthogonal to names and question marks.
#[test]
#[ignore = "uses CUDA"]
fn the_unmodified_rotary_frequency_changes_the_loss() {
    let shape = model::shape();
    let mut weights = vec![0.0; BOUNDED.parameters()];
    for name in 5..65 {
        weights[name * WIDTH] = 1.0;
    }
    weights[66 * WIDTH + 1] = 1.0;
    weights[shape.gains()..shape.offsets()].fill(1.0);
    weights[shape.q(0)] = 1.0;
    weights[shape.k(0) + 1] = 1.0;
    weights[shape.v(0) + 1] = 1.0;
    weights[shape.out(0) + 2 * WIDTH] = 1.0;
    let batch = lookup::batch(101, 640, 4, true);
    let plan = Plan::audit(BOUNDED, 3, true);
    let mut device = Device::with_capacity(true, plan.elements);
    device.upload(INPUT, &batch);
    let mut averages = [0.0; 2];
    for letter in 0..5 {
        weights[letter * WIDTH + 2] = 1.0;
        let mut earlier = vec![0.0; SAMPLES];
        for (index, frequency) in [std::f32::consts::PI, std::f32::consts::TAU].into_iter().enumerate() {
            weights[shape.offsets()] = frequency.ln();
            averages[index] += super::objective(&mut device, &plan.commands, &weights, &batch) / 5.0;
            let logits = device.download(LOGITS, 5 * SAMPLES);
            for (previous, row) in earlier.iter_mut().zip(logits.as_chunks::<5>().0) {
                assert!(row[letter] > *previous);
                assert!(row.iter().enumerate().all(|(class, &value)| class == letter || value == 0.0));
                *previous = row[letter];
            }
        }
        weights[letter * WIDTH + 2] = 0.0;
    }
    println!("mean over five choices of output letter at pi and two pi {averages:?}");
    assert!(averages[1] > averages[0]);
}
