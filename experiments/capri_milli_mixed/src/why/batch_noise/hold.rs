//! Steps of one size whatever fills them, and what fills them.

use super::shape;
use crate::recipe::Recipe;
use crate::recipe::accumulate::Total;
use crate::{Result, size};

/// Makes of the update from `before` to `after` one of `share` of the size of `before`, over the table and the matrices, in the same direction.
pub fn held(before: &[f32], after: &mut [f32], share: f64) {
    let count = shape().gains();
    let moves: Vec<f32> = after[..count].iter().zip(&before[..count]).map(|(one, other)| one - other).collect();
    let far = size(&moves);
    if far > 0.0 {
        let times = (share * size(&before[..count]) / far) as f32;
        after.iter_mut().zip(before).zip(&moves).for_each(|((after, before), one)| *after = before + times * one);
    }
}

/// What fills AdamW's denominator squared at one model, out of the gradients `one` and `other` of two batches of its own and its
/// second moment `second`, corrected for the start at 0: the draw's share, the mean over the weights of `(one − other)² / 2` over the
/// denominator squared, and that of the gradient of the loss itself, of `one · other`. The draws of the two
/// batches are independent, so neither holds a part of the other on the mean.
pub fn filling(one: &[f32], other: &[f32], second: &[f64]) -> [f64; 2] {
    let (mut draw, mut rest, mut count) = (0.0, 0.0, 0.0);
    for ((one, other), second) in one.iter().zip(other).zip(second).filter(|(_, second)| **second > 0.0) {
        let (one, other) = (f64::from(*one), f64::from(*other));
        // AdamW divides by the root and `ε = 10⁻⁸`.
        let below = (second.sqrt() + 1e-8).powi(2);
        draw += (one - other).powi(2) / 2.0 / below;
        rest += one * other / below;
        count += 1.0;
    }
    [draw / count, rest / count]
}

/// [`filling`] of `model`, which has had `updates` updates since its moments were 0, by the batches of the updates `step` and
/// `step + 1`, which it has not been trained on yet and which the first slots of its run hold.
pub fn filling_of(model: &mut Recipe, passes: usize, updates: usize, total: &mut Total) -> Result<[f64; 2]> {
    let count = shape().gains();
    let one = model.loss_gradient_over(0..passes, total)?;
    let other = model.loss_gradient_over(passes..2 * passes, total)?;
    // The two passes are no part of the training loss.
    model.train_loss()?;
    let start = 1.0 - 0.98f64.powi(updates as i32);
    let second: Vec<f64> = model.moments()?.1[..count].iter().map(|one| f64::from(*one) / start).collect();
    Ok(filling(&one[..count], &other[..count], &second))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{Divide, Random};
    use crate::recipe::Trainer;
    use crate::why::batch_noise::Order;
    use crate::why::batch_noise::{Draws, HIDDEN, RATE, moved, windows_of};
    use crate::{data, scalars};
    use kernite_cuda::Cuda;

    /// Two weights with a slope of 3 and 0 under draws of the variance 1 and 4: the shares are 1/10 and 1, and 9/10 and 0.
    #[test]
    fn the_draw_and_the_gradient_are_told_apart() {
        let mut random = Random(11);
        let count = 40_000;
        let batch = |random: &mut Random| -> Vec<f32> {
            random.normals(2 * count, 1.0).chunks(2).flat_map(|pair| [3.0 + pair[0], 2.0 * pair[1]]).collect()
        };
        let (one, other) = (batch(&mut random), batch(&mut random));
        let second: Vec<f64> = (0..count).flat_map(|_| [10.0, 4.0]).collect();
        let [draw, rest] = filling(&one, &other, &second);
        assert!((draw - 0.55).abs() < 0.01 && (rest - 0.45).abs() < 0.01, "{draw} {rest}");
    }

    /// Held updates have the size asked for and the direction of AdamW's, on the masters as on the copies, and weights
    /// written back as they were change nothing.
    #[test]
    #[ignore = "requires NVIDIA CUDA"]
    fn held_updates_have_the_size_asked_for() -> Result<()> {
        let (cuda, shape) = (Cuda::new()?, shape());
        let data = Divide::hiding(0, HIDDEN);
        let order = Order::new(Draws::Fresh(1), 0, 2048, data.seen.len());
        let weights = data::initial(0, shape);
        let new = || -> Result<Recipe> {
            let mut model = Recipe::new(&cuda, shape, &weights, 2048, 64, 4)?.with_trainer(Trainer::Fused);
            let (tokens, targets) = windows_of(&order, &data.seen, 0, 4, 1);
            let hyper: Vec<f32> = (1..=4).flat_map(|step| scalars(step, 1.0, RATE, 0.0)).collect();
            model.load(&tokens, &targets, &hyper)?;
            Ok(model)
        };
        let (mut plain, mut same, mut short) = (new()?, new()?, new()?);
        let mut before = weights.clone();
        for update in 0..4 {
            plain.update(update)?;
            same.update(update)?;
            let after = same.weights()?;
            same.place(&after)?;
            assert_eq!(after, plain.weights()?);
            short.update(update)?;
            let free = short.weights()?;
            let mut after = free.clone();
            held(&before, &mut after, 0.0056);
            short.place(&after)?;
            assert_eq!(short.weights()?[..shape.gains()], after[..shape.gains()]);
            assert!((moved(&after, &before) - 0.0056).abs() < 1e-6, "{}", moved(&after, &before));
            let along: f64 = (0..shape.gains())
                .map(|i| f64::from(free[i] - before[i]) * f64::from(after[i] - before[i]))
                .sum::<f64>()
                / shape.gains() as f64;
            assert!(
                (along / (moved(&free, &before) * 0.0056 * size(&before[..shape.gains()]).powi(2)) - 1.0).abs() < 1e-4
            );
            before = short.weights()?;
        }
        Ok(())
    }
}
