//! Full-gradient tests read the reference only here. Skip offset clipping
//! and AdamW since neither is linear in the gradient.
use super::*;
use crate::{
    device::Device,
    lookup,
    model::{self, ARCHITECTURE, INPUT, LOGITS},
};

fn operand_count(name: &str, blocks: usize) -> usize {
    blocks * if name.contains("round_columns") { 2048 } else { 128 }
}

#[test]
fn projection_coverage_and_distinct_draws() {
    for passes in 1..=5 {
        let mut plan = Plan::new(ARCHITECTURE, passes, true, true);
        let original = plan.commands.len();
        apply(&mut plan, Nvfp4::Weights, true, true);
        let projections = 24 + (passes - 1) * (12 + 16);
        let mut intervals = Vec::new();
        let mut fitted = 0;
        for command in &plan.commands {
            if let Command::Kernel { name, blocks, scalars, .. } = command
                && name.contains("round_")
            {
                let first = 0x9e3779b9_u32.wrapping_mul(*scalars.last().unwrap());
                intervals.push((first, operand_count(name, *blocks)));
                fitted += usize::from(name.ends_with("Lm1EE"));
            }
        }
        let peaks = plan
            .commands
            .iter()
            .filter(|command| matches!(command, Command::Kernel {name, ..} if name == "operand_peak"))
            .count();
        assert_eq!(plan.commands.len(), original + 1 + 4 * projections + peaks);
        assert!(peaks <= 3 * projections);
        assert_eq!(intervals.len(), 4 * projections);
        assert_eq!(fitted, projections);
        intervals.sort_unstable();
        for (index, &(start, count)) in intervals.iter().enumerate() {
            let next = intervals[(index + 1) % intervals.len()].0;
            assert!(next.wrapping_sub(start) as usize >= count);
        }
        println!("passes={passes} projections={projections} peaks={peaks} bytes={}", 4 * plan.elements);
    }
}

pub(super) fn gradient_plan(passes: usize, rounding: Option<(Nvfp4, bool, bool)>) -> (Plan, usize) {
    let mut plan = Plan::new(ARCHITECTURE, passes, true, true);
    if let Some((policy, inputs, weights)) = rounding {
        apply(&mut plan, policy, inputs, weights);
    }
    let Some(Command::Kernel { name, addresses, .. }) = plan.commands.pop() else { unreachable!() };
    assert_eq!(name, "optimize");
    assert!(matches!(plan.commands.pop(), Some(Command::Kernel { name, .. }) if name == "limit_offsets"));
    (plan, addresses[1])
}

#[test]
#[ignore = "requires CUDA and the documented ordered N-Hop reference checkpoint"]
fn projection_gradient_dispersion() {
    let count = ARCHITECTURE.parameters();
    let (update, _, checkpoint) =
        crate::engine::read_checkpoint(std::path::Path::new("runs/nvfp4-v7/original/resume.bin"), 3 * count).unwrap();
    assert_eq!(update, 250);
    assert!(checkpoint[model::matrices()..ARCHITECTURE.controller_start()].iter().all(|&gain| gain != 0.0));
    let capacity = gradient_plan(5, Some((Nvfp4::FourLevels, true, true))).0.elements;
    let mut device = Device::with_capacity(false, capacity);
    device.upload(0, &checkpoint);
    let batch = lookup::batch(101, update * lookup::WINDOWS, 5, true);
    device.upload(INPUT, &batch);
    for passes in [1, 5] {
        let (reference, location) = gradient_plan(passes, None);
        device.execute(&reference.commands);
        let original = device.download(location, count);
        let logits = device.download(LOGITS, 5 * lookup::SAMPLES);
        let norm = original.iter().map(|&value| f64::from(value).powi(2)).sum::<f64>();
        assert!(norm.is_finite() && norm > 0.);
        let mut baseline = Vec::new();
        for (policy, inputs, weights) in [
            (Nvfp4::Cover, true, false),
            (Nvfp4::Cover, false, true),
            (Nvfp4::Cover, true, true),
            (Nvfp4::Weights, true, true),
            (Nvfp4::Fit, true, true),
            (Nvfp4::Conditional, true, true),
            (Nvfp4::Integer, true, true),
            (Nvfp4::Hybrid, true, true),
            (Nvfp4::Residual, true, true),
            (Nvfp4::Triple, true, true),
            (Nvfp4::Expanded, true, true),
            (Nvfp4::ThreeLevels, true, true),
            (Nvfp4::FourLevels, true, true),
            (Nvfp4::Aligned, true, true),
        ] {
            let (plan, gradient) = gradient_plan(passes, Some((policy, inputs, weights)));
            let graph = device.capture(&plan.commands);
            let draws = 32;
            let mut total = vec![0.0; count];
            let mut errors = Vec::with_capacity(draws);
            let mut first = Vec::new();
            for sample in 0..draws {
                device.upload(DRAW, &[draw(101, sample)]);
                graph.launch().unwrap();
                let observed = device.download(gradient, count);
                if sample == 0 {
                    assert_eq!(logits, device.download(LOGITS, 5 * lookup::SAMPLES));
                    first = observed.clone();
                }
                if sample == 1 {
                    assert!(first != observed);
                }
                let mut squared = 0.0;
                for ((sum, &estimate), &target) in total.iter_mut().zip(&observed).zip(&original) {
                    let difference = f64::from(estimate) - f64::from(target);
                    *sum += difference;
                    squared += difference * difference;
                }
                errors.push(squared / norm);
            }
            device.upload(DRAW, &[draw(101, 0)]);
            graph.launch().unwrap();
            assert!(first == device.download(gradient, count));
            let moment = errors.iter().sum::<f64>() / draws as f64;
            if inputs && weights {
                if policy == Nvfp4::Cover {
                    baseline = errors;
                } else {
                    let reductions: Vec<f64> =
                        baseline.iter().zip(errors).map(|(control, observed)| control - observed).collect();
                    let average = reductions.iter().sum::<f64>() / draws as f64;
                    let variance = reductions.iter().map(|value| (value - average).powi(2)).sum::<f64>()
                        / ((draws - 1) * draws) as f64;
                    println!("paired squared error reduction {average:.8} with standard error {:.8}", variance.sqrt());
                }
            }
            let mean = total.iter().map(|value| value.powi(2)).sum::<f64>() / ((draws * draws) as f64 * norm);
            let sampling = ((moment - mean) / (draws - 1) as f64).sqrt();
            println!(
                "passes={passes} {policy:?} inputs={inputs} weights={weights} relative RMS={:.6} mean={:.6} sampling={sampling:.6}",
                moment.sqrt(),
                mean.sqrt()
            );
            assert!(moment.is_finite() && moment > 0.0);
        }
    }
    assert!(device.download(0, 3 * count) == checkpoint);
}

pub(super) fn rank(position: usize, ordinal: u32, seed: u32) -> f32 {
    let mut word = seed.wrapping_add(ordinal.wrapping_mul(0x9e3779b9)).wrapping_add(position as u32);
    word = (word ^ (word >> 16)).wrapping_mul(0x7feb352d);
    word = (word ^ (word >> 15)).wrapping_mul(0x846ca68b);
    ((word ^ (word >> 16)) >> 8) as f32 / 16_777_216.0
}

#[test]
#[ignore = "uses CUDA"]
fn block_scales_and_decisions_match_explicit_codebooks() {
    let levels = [0.0_f32, 0.5, 1., 1.5, 2., 3., 4., 6.];
    let scales: Vec<_> = (1..=126)
        .map(|code| if code < 8 { code as f32 / 512.0 } else { (8 + code % 8) as f32 * 2.0_f32.powi(code / 8 - 10) })
        .collect();
    let mut values: Vec<f32> = (0..4096)
        .map(|index| match index {
            0..1024 => 0.,
            1024 => 1024., // Unit tensor multiplier.
            1025..2048 => (index % 31) as f32 / 2048.,
            _ => ((index * 47 % 211) as f32 - 108.) / 32.,
        })
        .collect();
    // Exercise every covering boundary reachable at unit tensor scale
    // and the immediately adjacent FP32 peaks on either side.
    for &scale in scales.iter().take_while(|&&scale| 6.0 * scale < 2048.0) {
        let peak = 6.0 * scale;
        for boundary in [peak.next_down(), peak, peak.next_up()] {
            values.push(boundary);
            for level in levels.into_iter().skip(1).take(6) {
                values.push((level * scale).next_down());
                values.push((level * scale).next_up());
            }
            values.extend([0., -0., scale * 0.25]);
        }
    }
    values.resize(values.len().next_multiple_of(4096), 0.);
    let mut device = Device::with_capacity(false, DRAW + 1);
    device.upload(0, &values);
    let maximum = 2 * values.len();
    for stride in [1, 64, 128, 256] {
        for fit in [false, true] {
            let mut commands = vec![Command::Clear(maximum, 1)];
            encode(&mut commands, [0, values.len()], (maximum, true), values.len(), stride, 7, fit);
            let coordinate = |position: usize| {
                if stride == 1 {
                    return position;
                }
                let block = position / 128;
                (block / (stride / 8) * 16 + position % 16) * stride + (block * 8) % stride + position % 128 / 16
            };
            let mut brackets = Vec::new();
            for start in (0..values.len()).step_by(16) {
                let magnitudes =
                    (start..start + 16).map(|position| values[coordinate(position)].abs()).collect::<Vec<_>>();
                let peak = magnitudes.iter().copied().fold(0.0, f32::max);
                let interval = |value: f32, scale: f32| {
                    let higher = levels.partition_point(|level| level * scale < value);
                    (levels[higher.saturating_sub(1)] * scale, levels[higher] * scale)
                };
                let cost = |scale: f32| {
                    magnitudes
                        .iter()
                        .map(|&value| {
                            let (lower, upper) = interval(value, scale);
                            f64::from(value - lower) * f64::from(upper - value)
                        })
                        .sum::<f64>()
                };
                let scale = scales
                    .iter()
                    .copied()
                    .filter(|scale| scale * 6. >= peak)
                    .take(if fit { 4 } else { 1 })
                    .min_by(|&first, &second| cost(first).total_cmp(&cost(second)))
                    .unwrap();
                brackets.extend(magnitudes.iter().map(|&value| interval(value, scale)));
            }
            for seed in [0, 1, 0xaa5500ff, u32::MAX] {
                device.upload(DRAW, &[f32::from_bits(seed)]);
                device.execute(&commands);
                let actual = device.download(values.len(), values.len() / 2);
                for (position, &(lower, upper)) in brackets.iter().enumerate() {
                    let index = coordinate(position);
                    let value = values[index];
                    let high = rank(position, 7, seed) * (upper - lower) < value.abs() - lower;
                    let expected = (if high { upper } else { lower }).copysign(value);
                    let pair = actual[index / 2].to_bits();
                    let observed = f32::from_bits((pair >> (16 * (index % 2))) << 16);
                    assert_eq!(observed, expected, "fit={fit} stride={stride} index={index}");
                }
            }
        }
    }
}

#[test]
#[ignore = "uses CUDA"]
fn checked_nvfp4_resume_matches_uninterrupted_training() {
    verify_restarts(&[
        Nvfp4::Weights,
        Nvfp4::Conditional,
        Nvfp4::Integer,
        Nvfp4::Hybrid,
        Nvfp4::Residual,
        Nvfp4::Triple,
        Nvfp4::Expanded,
        Nvfp4::ThreeLevels,
        Nvfp4::FourLevels,
        Nvfp4::Aligned,
        Nvfp4::Tight,
        Nvfp4::Tapered,
        Nvfp4::TightThree,
        Nvfp4::TightFour,
        Nvfp4::Matched,
        Nvfp4::MatchedFive,
    ]);
}

#[test]
#[ignore = "uses CUDA"]
fn smooth_restarts_match_uninterrupted_training() {
    verify_restarts(&[Nvfp4::Smooth, Nvfp4::SmoothTapered]);
}

fn verify_restarts(policies: &[Nvfp4]) {
    let root = std::env::temp_dir().join(format!("capri-nvfp4-restart-{}-{}", policies[0].name(), std::process::id()));
    std::fs::create_dir(&root).unwrap();
    let run = |path: &std::path::Path, end, policy| crate::train_nvfp4(path, 101, 8, end, true, policy);
    for &policy in policies {
        let continuous = root.join(policy.name()).join("continuous");
        let interrupted = root.join(policy.name()).join("interrupted");
        run(&continuous, 8, policy).unwrap();
        run(&interrupted, 3, policy).unwrap();
        assert!(crate::train_with_checks(&interrupted, 101, 8, 8, true).is_err());
        assert!(run(&interrupted, 8, Nvfp4::Fit).is_err());
        run(&interrupted, 8, policy).unwrap();
        for file in ["resume.bin", "final.bin"] {
            assert!(std::fs::read(continuous.join(file)).unwrap() == std::fs::read(interrupted.join(file)).unwrap());
        }
        let mut network = crate::CapriMilliV7::load(&interrupted).unwrap();
        network.verify_zero_mismatch().unwrap();
    }
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
#[ignore = "uses CUDA"]
fn reusing_operand_peaks_preserves_the_gradient() {
    let (plan, gradient) = gradient_plan(5, Some((Nvfp4::Weights, true, true)));
    let mut device = Device::with_capacity(false, plan.elements);
    let mut weights = ARCHITECTURE.initial(101);
    weights[model::matrices()..ARCHITECTURE.controller_start()].fill(0.25);
    device.upload(0, &weights);
    device.upload(INPUT, &lookup::batch(101, 0, 5, true));
    device.upload(DRAW, &[draw(101, 101)]);
    device.execute(&plan.commands);
    let observed = device.download(gradient, weights.len());

    let mut separate = Vec::new();
    for command in plan.commands {
        if let Command::Kernel { name, addresses, blocks, .. } = &command {
            if name == "operand_peak" {
                continue;
            }
            if name.contains("round_") {
                let maximum = addresses[2];
                let count = operand_count(name, *blocks);
                separate.push(Command::Clear(maximum, 1));
                separate.push(kernel(
                    "operand_peak",
                    &[],
                    (count / 128).min(256),
                    &[addresses[0], maximum],
                    &[count as u32],
                ));
            }
        }
        separate.push(command);
    }
    device.execute(&separate);
    assert!(observed == device.download(gradient, weights.len()));
}
