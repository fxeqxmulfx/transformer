//! Off-diagonal estimates remove the sampling variance of a mean.
//! The comparison remains relative to the ordinary v7 backward graph.
use super::{DRAW, Nvfp4, draw, study::gradient_plan};
use crate::{
    device::{Command, Device, kernel},
    engine, lookup,
    model::{ARCHITECTURE, INPUT},
};

fn dot(first: &[f64], second: &[f64]) -> f64 {
    first.iter().zip(second).map(|(left, right)| left * right).sum()
}

fn squared_bias(errors: &[Vec<f64>]) -> (f64, f64) {
    let count = errors.len() as f64;
    assert!(count > 2.);
    let mut sum = vec![0.; errors[0].len()];
    for error in errors {
        for (total, component) in sum.iter_mut().zip(error) {
            *total += component;
        }
    }
    let pairs = dot(&sum, &sum) - errors.iter().map(|error| dot(error, error)).sum::<f64>();
    let estimate = pairs / (count * (count - 1.));
    let spread = errors
        .iter()
        .map(|error| {
            let remaining = pairs - 2. * (dot(&sum, error) - dot(error, error));
            let leave_one_out = remaining / ((count - 1.) * (count - 2.));
            (leave_one_out - estimate).powi(2)
        })
        .sum::<f64>();
    (estimate, (spread * (count - 1.) / count).sqrt())
}

#[test]
fn off_diagonal_estimate_excludes_the_noise_diagonal() {
    // A mean over +/-1 in the first coordinate and +/-2 in the second
    // vanishes. Removing the four self products gives -10/(4*3).
    let centered = [vec![1., 0.], vec![-1., 0.], vec![0., 2.], vec![0., -2.]];
    let (estimate, uncertainty) = squared_bias(&centered);
    assert_eq!(estimate, -10. / 12.);
    assert!(uncertainty > 0.);
    assert_eq!(squared_bias(&vec![vec![3., 4.]; 5]), (25., 0.));
}

#[test]
#[ignore = "requires CUDA and the ordered reference checkpoint at update 250"]
fn compare_digit_depths() {
    for policy in
        [Nvfp4::Tight, Nvfp4::Tapered, Nvfp4::TightThree, Nvfp4::TightFour, Nvfp4::Matched, Nvfp4::MatchedFive]
    {
        let batches = if matches!(policy, Nvfp4::TightThree | Nvfp4::MatchedFive) { 3 } else { 1 };
        compare(policy, 5, false, false, batches);
    }
}

#[test]
#[ignore = "requires CUDA and the ordered reference checkpoint at update 250"]
fn measure_mean_shift_on_distinct_batches() {
    compare(Nvfp4::FourLevels, 5, false, false, 3);
}

#[test]
#[ignore = "requires CUDA and the ordered reference checkpoint at update 250"]
fn measure_aligned_shift() {
    compare(Nvfp4::Aligned, 1, false, false, 1);
    compare(Nvfp4::Aligned, 5, false, false, 3);
}

#[test]
#[ignore = "requires CUDA and the ordered reference checkpoint at update 250"]
fn isolate_reference_operand_rounding() {
    compare(Nvfp4::FourLevels, 5, true, false, 1);
    compare(Nvfp4::FourLevels, 5, false, true, 1);
    compare(Nvfp4::FourLevels, 5, true, true, 1);
}

#[test]
#[ignore = "requires CUDA and the ordered reference checkpoint at update 250"]
fn compare_smooth_gradients() {
    compare(Nvfp4::Smooth, 5, false, false, 3);
    compare(Nvfp4::SmoothTapered, 5, false, false, 3);
}

#[test]
#[ignore = "requires CUDA and the ordered reference checkpoint at update 250"]
fn measure_transition_widths() {
    for slope in [2, 4, 8, 16] {
        measure(Nvfp4::TightFour, 5, false, true, 1, slope);
    }
}

fn compare(policy: Nvfp4, passes: usize, saved: bool, incoming: bool, batches: usize) {
    measure(policy, passes, saved, incoming, batches, 0);
}

fn measure(policy: Nvfp4, passes: usize, saved: bool, incoming: bool, batches: usize, slope: u32) {
    let count = ARCHITECTURE.parameters();
    let (update, _, checkpoint) =
        engine::read_checkpoint(std::path::Path::new("runs/nvfp4-v7/original/resume.bin"), 3 * count).unwrap();
    assert_eq!(update, 250);
    let (ordinary, location) = gradient_plan(passes, None);
    let (mut refined, gradient) = gradient_plan(passes, Some((policy, true, true)));
    let scratch = refined.elements;
    let mut copies = 0;
    for mut command in std::mem::take(&mut refined.commands) {
        if let Command::Kernel { name, addresses, scalars, .. } = &mut command
            && name.contains("residual_")
            && (if addresses[0] < refined.forward_end { saved } else { incoming })
        {
            let size = scalars[usize::from(name.contains("columns"))] as usize;
            refined.elements = refined.elements.max(scratch + size);
            let source = [addresses[0], scratch];
            refined.commands.push(if slope == 0 {
                kernel("reference_operand", &[], size / 128, &source, &[])
            } else {
                kernel("transition_operand", &[], size / 128, &source, &[slope])
            });
            addresses[0] = scratch;
            copies += 1;
        }
        refined.commands.push(command);
    }
    let products = 2 * (24 + (passes - 1) * 28);
    assert_eq!(copies, products * (usize::from(saved) + usize::from(incoming)));
    let mut device = Device::with_capacity(false, refined.elements);
    device.upload(0, &checkpoint);
    let batch = |index| lookup::batch(101, (update + index) * lookup::WINDOWS, 5, true);
    device.upload(INPUT, &batch(0));
    device.execute(&ordinary.commands);
    let graph = device.capture(&refined.commands);
    for index in 0..batches {
        device.upload(INPUT, &batch(index));
        device.execute(&ordinary.commands);
        let reference = device.download(location, count);
        let norm = reference.iter().map(|&value| f64::from(value).powi(2)).sum::<f64>().sqrt();
        let mut errors = Vec::new();
        for sample in 0..32 {
            device.upload(DRAW, &[draw(101, 32 * index + sample)]);
            graph.launch().unwrap();
            let values = device.download(gradient, count);
            if ((saved && !incoming) || slope == 4) && sample == 0 {
                // The separate copy uses bit arithmetic for saved operands
                // and floating-point interpolation for incoming derivatives.
                let fused = if slope == 4 { Nvfp4::Smooth } else { Nvfp4::Aligned };
                let (aligned, destination) = gradient_plan(passes, Some((fused, true, true)));
                device.execute(&aligned.commands);
                assert!(values == device.download(destination, count));
            }
            errors.push(
                values
                    .iter()
                    .zip(&reference)
                    .map(|(&value, &target)| (f64::from(value) - f64::from(target)) / norm)
                    .collect::<Vec<_>>(),
            );
        }
        let (estimate, uncertainty) = squared_bias(&errors);
        let moment = errors.iter().map(|error| dot(error, error)).sum::<f64>() / errors.len() as f64;
        assert!(estimate.is_finite() && uncertainty.is_finite() && moment >= estimate);
        println!(
            "{policy:?} passes={passes} batch={index} saved={saved} incoming={incoming} slope={slope} squared_shift={estimate:.9e} jackknife={uncertainty:.9e} relative_RMS={:.8} noise_RMS={:.8}",
            moment.sqrt(),
            (moment - estimate).sqrt()
        );
    }
    assert!(device.download(0, 3 * count) == checkpoint);
}
