//! Compare fixed-weight gradients only in this diagnostic. Training never
//! forms the FP32 reference or allocates a replay buffer for BackwardOnly.
use super::{Coins, Coverage, Result, Rounding};
use crate::data::{BATCH, HALF, P, Split};
use crate::micro::{Lab, initial_v1};
use std::num::NonZeroU16;

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn backward_only_gradient_uses_original_forward_values() -> Result<()> {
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

        for coins in [Coins::Word24, Coins::Word4x8] {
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
            let draws = 2048;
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
            if coins == Coins::Word24 {
                assert!(mean_squared.sqrt() < 2.0 * standard_error);
            }
            assert_eq!(engine.params.read()?, parameters);
        }
    }
    Ok(())
}
