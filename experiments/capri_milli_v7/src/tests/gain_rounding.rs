//! Compare gain coordinates at identical effective weights. Only the final
//! chain rule changes, so the same NVFP4 draws serve every comparison.
use crate::{
    Nvfp4,
    device::{Command, Device},
    engine, lookup,
    model::{self, INPUT, LOGITS, Variant},
    nvfp4,
    workspace::Plan,
};

const MODEL: Variant = Variant::BoundedControls;
const DRAWS: usize = 32;

fn gains() -> impl Iterator<Item = usize> {
    let shape = model::shape();
    (shape.gains()..shape.offsets()).chain(model::matrices()..MODEL.controller_start())
}

fn controls(plan: &Plan) -> (usize, usize) {
    let Some(Command::Kernel { name, addresses, .. }) = plan.commands.last() else { unreachable!() };
    assert!(name.contains("bound_controls"));
    (addresses[1], addresses[3])
}

fn read_gains(device: &Device, base: usize) -> Vec<f64> {
    let heads = device.download(base + model::shape().gains(), 16);
    let gates = device.download(base + model::matrices(), 8);
    heads.into_iter().chain(gates).map(f64::from).collect()
}

// Replace the 24 raw derivatives by derivatives with respect to the effective
// gains. All other coordinates already have their final values.
fn derivatives(device: &Device, plan: &Plan, location: usize, effective: &[f64]) -> Vec<f64> {
    let incoming = read_gains(device, controls(plan).1);
    let mut gradient: Vec<_> = device.download(location, MODEL.parameters()).into_iter().map(f64::from).collect();
    for ((index, change), &gain) in gains().zip(incoming).zip(effective) {
        let center = if index < model::shape().offsets() { 1.0 } else { 0.0 };
        let expected = change * (1.0 - (gain - center).powi(2));
        assert!((gradient[index] - expected).abs() < 1.0e-6 * change.abs().max(1.0));
        gradient[index] = change;
    }
    gradient
}

#[test]
#[ignore = "uses CUDA and the documented v7 seed 101 checkpoint at update 250"]
fn frozen_gain_comparison() {
    let count = MODEL.parameters();
    let (update, _, checkpoint) =
        engine::read_checkpoint(std::path::Path::new("runs/nvfp4-v7/original/resume.bin"), 3 * count).unwrap();
    assert_eq!(update, 250);
    let (ordinary, reference) = Plan::gradient(MODEL, 5, None);
    let (rounded, location) = Plan::gradient(MODEL, 5, Some((Nvfp4::Weights, true, true)));
    let mut device = Device::with_capacity(false, ordinary.elements.max(rounded.elements));
    device.upload(0, &checkpoint[..count]);
    device.upload(INPUT, &lookup::batch(101, update * lookup::WINDOWS, 5, true));
    device.execute(&ordinary.commands);
    let logits = device.download(LOGITS, 5 * lookup::SAMPLES);
    let effective = read_gains(&device, controls(&ordinary).0);
    let gradient = derivatives(&device, &ordinary, reference, &effective);
    let mut errors = vec![0.0; count];
    let graph = device.capture(&rounded.commands);
    for sample in 0..DRAWS {
        device.upload(nvfp4::DRAW, &[nvfp4::draw(101, sample)]);
        graph.launch().unwrap();
        assert_eq!(logits, device.download(LOGITS, logits.len()));
        let estimate = derivatives(&device, &rounded, location, &effective);
        for ((total, observed), &target) in errors.iter_mut().zip(estimate).zip(&gradient) {
            *total += (observed - target).powi(2) / DRAWS as f64;
        }
    }
    assert!(device.download(0, count) == checkpoint[..count]);

    let shape = model::shape();
    let squared = gradient.iter().map(|value| value.powi(2)).collect::<Vec<_>>();
    let mut factors = vec![1.0; count];
    for (name, center, head_limit, gate_limit) in
        [("centered", 1.0, 1.0, 1.0), ("symmetric 2 and 1", 0.0, 2.0, 1.0), ("symmetric 6 and 6", 0.0, 6.0, 6.0)]
    {
        for (index, &gain) in gains().zip(&effective) {
            let argument = if index < shape.offsets() { (gain - center) / head_limit } else { gain / gate_limit };
            assert!(argument.abs() < 1.0);
            factors[index] = (1.0 - argument.powi(2)).powi(2);
        }
        let weighted = |values: &[f64], region: std::ops::Range<usize>| {
            region.map(|index| values[index] * factors[index]).sum::<f64>()
        };
        let ratio = |region: std::ops::Range<usize>| {
            (weighted(&squared, region.clone()) / squared[region].iter().sum::<f64>()).sqrt()
        };
        let attention = ratio(shape.gains()..shape.offsets());
        let gate = ratio(model::matrices()..MODEL.controller_start());
        let relative = (weighted(&errors, 0..count) / weighted(&squared, 0..count)).sqrt();
        assert!(relative.is_finite() && relative > 0.0);
        assert!(attention > 0.0 && attention <= 1.0 && gate > 0.0 && gate <= 1.0);
        println!("{name} attention {attention:.8}, gate {gate:.8}, relative RMS {relative:.10}");
    }
}
