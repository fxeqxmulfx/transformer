use super::{GradientReplay, Result, correction_bits};
use crate::data::{BATCH, HALF, P, Split};
use crate::engine::{Coins, Coverage, Rounding};
use crate::micro::{Lab, initial_v1};
use std::num::NonZeroU16;

#[test]
fn correction_draws_survive_a_restart_and_reject_truncation() -> Result<()> {
    let directory = std::env::temp_dir().join(format!("capri-replay-{}", std::process::id()));
    std::fs::create_dir(&directory)?;
    let path = directory.join("correction.bits");
    let bits = correction_bits(&path, 17)?;
    assert_eq!(bits.len(), 3);
    assert_eq!(correction_bits(&path, 17)?, bits);
    assert!(correction_bits(&path, 25).is_err());
    std::fs::remove_file(path)?;
    std::fs::remove_dir(directory)?;
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn full_gradient_replay_matches_an_independent_reference() -> Result<()> {
    let depth = NonZeroU16::new(4).unwrap();
    let parameters = initial_v1(P, 11, 32, 4, 64);
    let training = Split::new(11).train;
    let mut reference = Lab::new(32, depth, 64, P)?;
    reference.configure_v1(true);
    reference.gpu.restart(&parameters)?;
    reference.gpu.fp32_products();

    let mut experiment = Lab::new(32, depth, 64, P)?;
    experiment.configure_v1(true);
    let engine = &mut experiment.gpu;
    engine.restart(&parameters)?;
    engine.narrow_products = true;
    let mut replay = GradientReplay {
        // Exercise both sides of the first byte boundary.
        bits: vec![0, 1],
        quantized: engine.cuda.alloc(parameters.len())?,
    };
    for (mode, coverage) in [
        (Rounding::CapriNvfp4, Coverage::Recipe),
        (Rounding::CapriNvfp4, Coverage::AllWeights),
        (Rounding::CapriNvfp4Identity, Coverage::AllProjections),
    ] {
        engine.set_rounding_backend(mode, false, coverage, false, Coins::Word4x8)?;
        for rows in [BATCH, HALF % BATCH] {
            let batch = &training[..rows];
            reference.gpu.forward(batch)?;
            reference.gpu.backward(rows)?;
            let target = reference.gpu.gradients.read()?;
            assert_eq!(target.len(), 19_488);
            let target_norm = target
                .iter()
                .map(|&value| f64::from(value).powi(2))
                .sum::<f64>()
                .sqrt();
            assert!(target_norm.is_finite() && target_norm > 0.0);
            let mut original_error = vec![0.0; target.len()];
            let mut corrected_error = vec![0.0; target.len()];
            let mut original_squared = 0.0;
            let mut reflected_squared = 0.0;
            let draws = 256;
            for seed in 0..draws {
                engine.reset_rounding(seed);
                engine.forward(batch)?;
                engine.backward(rows)?;
                let estimate = engine.gradients.read()?;
                replay.apply(engine, rows, 7)?;
                assert_eq!(engine.gradients.read()?, estimate);
                replay.apply(engine, rows, 8)?;
                let reflected = engine.gradients.read()?;
                assert!(engine.narrow_products && engine.quartet.is_some());
                for position in 0..target.len() {
                    let center = target[position];
                    let value = estimate[position];
                    let opposite = reflected[position];
                    assert_eq!(opposite, center.mul_add(2.0, -value));
                    let midpoint = (f64::from(value) + f64::from(opposite)) / 2.0;
                    let difference = f64::from(value) - f64::from(center);
                    original_squared += difference * difference;
                    reflected_squared += (f64::from(opposite) - f64::from(center)).powi(2);
                    original_error[position] += difference;
                    corrected_error[position] += midpoint - f64::from(center);
                }
            }
            let relative = |errors: &[f64]| {
                errors.iter().map(|value| value * value).sum::<f64>().sqrt()
                    / (f64::from(draws) * target_norm)
            };
            let original = relative(&original_error);
            let corrected = relative(&corrected_error);
            let root_mean_square = (original_squared / f64::from(draws)).sqrt() / target_norm;
            let reflected_ratio = reflected_squared / original_squared;
            println!(
                "{mode:?} {coverage:?}, rows={rows}, relative mean error {original:.8} -> {corrected:.4e}, relative RMS {root_mean_square:.8}, reflected squared error ratio {reflected_ratio:.10}"
            );
            assert!((reflected_ratio - 1.0).abs() < 1e-6);
            assert!(original > 0.001 && corrected < 1e-6);
            assert_eq!(engine.params.read()?, parameters);
        }
    }
    Ok(())
}
