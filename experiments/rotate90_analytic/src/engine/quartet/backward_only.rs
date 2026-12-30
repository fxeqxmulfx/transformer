//! Compare fixed-weight gradients only in this diagnostic. Training never
//! forms the FP32 reference or allocates a replay buffer for BackwardOnly.
use super::{Coins, Coverage, Result, Rounding};
use crate::data::{BATCH, HALF, P, Split};
use crate::micro::{Lab, Trial, initial_v1};
use std::num::NonZeroU16;

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn backward_only_gradient_uses_original_forward_values() -> Result<()> {
    compare_full_gradients(initial_v1(P, 11, 32, 4, 64), 11, 2048)
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn backward_only_gradient_after_training() -> Result<()> {
    let mut experiment = Lab::new(32, NonZeroU16::new(4).unwrap(), 64, P)?;
    experiment.configure_v1(true);
    experiment.gpu.narrow_products = true;
    experiment.gpu.set_rounding_backend(
        Rounding::CapriNvfp4,
        false,
        Coverage::BackwardOnly,
        false,
        Coins::Word24,
    )?;
    let trial = Trial::parse("wsd:20:500,60,0.035,0.03,0.03,0.9,0.98,1e-8")?;
    experiment.train(&trial, 65008, true, None)?;
    compare_full_gradients(experiment.gpu.params.read()?, 65008, 512)
}

fn compare_full_gradients(parameters: Vec<f32>, training_seed: u32, draws: u32) -> Result<()> {
    let depth = NonZeroU16::new(4).unwrap();
    let training = Split::new(training_seed).train;
    let mut reference = Lab::new(32, depth, 64, P)?;
    reference.configure_v1(true);
    reference.gpu.restart(&parameters)?;
    reference.gpu.fp32_products();

    let mut experiment = Lab::new(32, depth, 64, P)?;
    experiment.configure_v1(true);
    let engine = &mut experiment.gpu;
    engine.restart(&parameters)?;
    engine.narrow_products = true;
    for rows in [BATCH, HALF % BATCH] {
        let batch = &training[..rows];
        reference.gpu.forward(batch)?;
        reference.gpu.backward(rows)?;
        let target = reference.gpu.gradients.read()?;
        let original_logits = reference.gpu.read_logits(rows)?;
        let target_squared = target
            .iter()
            .map(|&value| f64::from(value).powi(2))
            .sum::<f64>();
        assert!(target_squared.is_finite() && target_squared > 0.0);
        let mode = Rounding::CapriNvfp4;
        engine.set_rounding_backend(mode, false, Coverage::Recipe, false, Coins::Word4x8)?;
        let evaluation = engine.batch_score(batch)?;
        let quantized_logits = engine.read_logits(rows)?;
        assert_ne!(quantized_logits, original_logits);

        let mut baseline = 0.0;
        for coins in [
            Coins::Word24,
            Coins::Stratified24,
            Coins::Head24,
            Coins::Fitted24,
            Coins::Word4x8,
        ] {
            engine.set_rounding_backend(mode, false, Coverage::BackwardOnly, false, coins)?;
            // Score first to put decoded weights into every mixed-precision slot.
            assert_eq!(engine.batch_score(batch)?, evaluation);
            assert_eq!(engine.read_logits(rows)?, quantized_logits);
            engine.forward(batch)?;
            assert_eq!(engine.read_logits(rows)?, original_logits);
            let encoder = engine.quartet.as_ref().unwrap();
            assert!((0..9).all(|slot| encoder.active(slot) && encoder.saved(slot).is_none()));
            let mut sum = vec![0.0; target.len()];
            let mut squared = 0.0;
            for seed in 0..draws {
                engine.reset_rounding(seed);
                engine.forward(batch)?;
                let before = engine.quartet.as_ref().unwrap().sequence.get();
                engine.backward(rows)?;
                let after = engine.quartet.as_ref().unwrap().sequence.get();
                // Nine projections, with two independently keyed products each.
                assert_eq!(after.wrapping_sub(before), 18u32.wrapping_mul(0x9e3779b9));
                let estimate = engine.gradients.read()?;
                for position in 0..target.len() {
                    let difference = f64::from(estimate[position]) - f64::from(target[position]);
                    sum[position] += difference;
                    squared += difference * difference;
                }
            }
            let count = f64::from(draws);
            let mean_squared = sum.iter().map(|value| value * value).sum::<f64>()
                / (count * count * target_squared);
            let second_moment = squared / (count * target_squared);
            let standard_error = ((second_moment - mean_squared) / (count - 1.0)).sqrt();
            println!(
                "{coins:?} rows={rows} relative mean error {:.7}, estimated sampling error {standard_error:.7}, relative RMS {:.7}",
                mean_squared.sqrt(),
                second_moment.sqrt()
            );
            assert!(second_moment.is_finite() && second_moment > 0.0);
            if coins != Coins::Word4x8 {
                assert!(mean_squared.sqrt() < 2.0 * standard_error);
            }
            match coins {
                Coins::Word24 => baseline = second_moment,
                Coins::Head24 | Coins::Fitted24 => assert!(second_moment < baseline),
                Coins::Stratified24 if training_seed == 11 => assert!(second_moment < baseline),
                _ => {}
            }
            assert_eq!(engine.params.read()?, parameters);
        }
    }
    Ok(())
}

/// Compare all adjacent cuts through the same sequence of draws. The
/// difference of their final gradients includes every downstream Jacobian.
/// Sampling cross terms and FP32 arithmetic can both leave a residual.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn backward_only_gradient_contributions() -> Result<()> {
    let depth = NonZeroU16::new(4).unwrap();
    let parameters = initial_v1(P, 11, 32, 4, 64);
    let training = Split::new(11).train;
    let mut experiment = Lab::new(32, depth, 64, P)?;
    experiment.configure_v1(true);
    let engine = &mut experiment.gpu;
    engine.restart(&parameters)?;
    engine.narrow_products = true;
    let draws = 128;
    for rows in [BATCH, HALF % BATCH] {
        let batch = &training[..rows];
        for coins in [
            Coins::Word24,
            Coins::Stratified24,
            Coins::Head24,
            Coins::Fitted24,
        ] {
            engine.set_rounding_backend(
                Rounding::CapriNvfp4,
                false,
                Coverage::BackwardOnly,
                false,
                coins,
            )?;
            let mut gradient = |seed, products| -> Result<Vec<f32>> {
                engine.reset_rounding(seed);
                engine.forward(batch)?;
                let encoder = engine.quartet.as_ref().unwrap();
                encoder.remaining_quantized_products.set(products);
                engine.backward(rows)?;
                assert_eq!(
                    engine
                        .quartet
                        .as_ref()
                        .unwrap()
                        .remaining_quantized_products
                        .get(),
                    products.map(|_| 0)
                );
                engine.gradients.read().map_err(Into::into)
            };
            let reference = gradient(0, Some(0))?;
            let squared_distance = |left: &[f32], right: &[f32]| {
                left.iter()
                    .zip(right)
                    .map(|(&first, &second)| (f64::from(first) - f64::from(second)).powi(2))
                    .sum::<f64>()
            };
            let normalization = f64::from(draws)
                * reference
                    .iter()
                    .map(|&value| f64::from(value).powi(2))
                    .sum::<f64>();
            let mut contributions = [0.0; 18];
            let mut total = 0.0;
            for seed in 0..draws {
                let mut earlier = reference.clone();
                for (index, contribution) in contributions.iter_mut().enumerate() {
                    let later = gradient(seed, Some(index + 1))?;
                    *contribution += squared_distance(&later, &earlier) / normalization;
                    earlier = later;
                }
                if seed == 0 {
                    assert_eq!(earlier, gradient(seed, None)?);
                }
                total += squared_distance(&earlier, &reference) / normalization;
            }
            // Head input, head weight, then down weight, down input,
            // up weight, up input for each block in reverse order.
            let sum = contributions.iter().sum::<f64>();
            let weights = contributions[1] + contributions[2..].iter().step_by(2).sum::<f64>();
            let inputs = sum - weights - contributions[0];
            println!(
                "{coins:?} rows={rows} total={total:.7} head_input={:.7} block_inputs={inputs:.7} weights={weights:.7} cross={:.7} terms={contributions:.6?}",
                contributions[0],
                total - sum
            );
            assert!(total > 0.0 && (total - sum).abs() < 0.05 * total);
            assert!(contributions.iter().all(|&value| value > 0.0));
        }
    }
    Ok(())
}
