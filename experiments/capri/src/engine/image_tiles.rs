//! Binary tile generation with one shared Capri in encode, stream and draw roles.
mod calls;

use super::{Engine, Position, Result, Shape};
use crate::{random::Random, training};
use serde_json::{Value, json};
use std::{fs, path::Path};

const BATCH: usize = 32;
const SQUARES: usize = 4;
const COPY: u32 = 2;
const ROTATE: u32 = 3;
const INVERT: u32 = 4;
const EVERY: u32 = 500;

type Tile = [u32; 4];

#[derive(Clone, Copy)]
struct Image {
    instructions: [u32; SQUARES - 1],
    squares: [Tile; SQUARES],
}

fn transform(square: Tile, instruction: u32) -> Tile {
    let [a, b, c, d] = square;
    match instruction {
        COPY => square,
        ROTATE => [c, a, d, b],
        INVERT => square.map(|pixel| 1 - pixel),
        _ => unreachable!("generated instruction"),
    }
}

fn dataset() -> [Vec<Image>; 3] {
    let mut splits: [Vec<Image>; 3] = std::array::from_fn(|_| Vec::new());
    for bitmap in 0..16 {
        for program in 0..27 {
            let instructions = [
                COPY + program / 9,
                COPY + program / 3 % 3,
                COPY + program % 3,
            ];
            let mut squares = [[0; 4]; SQUARES];
            squares[0] = std::array::from_fn(|pixel| (bitmap >> pixel) & 1);
            for (i, &instruction) in instructions.iter().enumerate() {
                squares[i + 1] = transform(squares[i], instruction);
            }
            let split = match (bitmap + 2 * program) % 5 {
                0..=2 => 0,
                3 => 1,
                _ => 2,
            };
            splits[split].push(Image {
                instructions,
                squares,
            });
        }
    }
    splits
}

fn shape(width: usize, layers: usize) -> Shape {
    Shape {
        vocab: calls::VOCAB,
        width,
        heads: width / 32,
        layers,
        max_batch: BATCH * (SQUARES - 1),
        max_length: 2 * (SQUARES - 1) + 1,
        ffn_width: None,
        middle_passes: 1,
    }
}

#[derive(Clone, Copy)]
enum Eval {
    GoldHistory,
    Rollout,
    NoDrawLatent,
}

fn evaluate(model: &mut Engine, data: &[Image], mode: Eval) -> Result<Value> {
    let mut pixels_correct = 0;
    let mut squares_correct = 0;
    let mut images_correct = 0;
    let width = model.config.width;
    for images in data.chunks(BATCH) {
        let first: Vec<_> = images.iter().map(|im| im.squares[0]).collect();
        let mut vectors = calls::encode(model, &first)?;
        let mut complete = vec![true; images.len()];
        for stage in 1..SQUARES {
            let mut h = calls::plan(model, images, stage, &vectors)?;
            if matches!(mode, Eval::NoDrawLatent) {
                h.fill(0.0);
            }
            let generated = calls::draw(model, &h)?;
            let mut received = Vec::with_capacity(images.len());
            for (i, (image, drawn)) in images.iter().zip(generated).enumerate() {
                let target = image.squares[stage];
                pixels_correct += target.iter().zip(drawn).filter(|(a, b)| **a == *b).count();
                squares_correct += usize::from(target == drawn);
                complete[i] &= target == drawn;
                received.push(if matches!(mode, Eval::GoldHistory) {
                    target
                } else {
                    drawn
                });
            }
            if stage + 1 < SQUARES {
                let next = calls::encode(model, &received)?;
                let mut extended = Vec::with_capacity(vectors.len() + next.len());
                for (past, new) in vectors
                    .chunks_exact(stage * width)
                    .zip(next.chunks_exact(width))
                {
                    extended.extend_from_slice(past);
                    extended.extend_from_slice(new);
                }
                vectors = extended;
            }
        }
        images_correct += complete.iter().filter(|&&correct| correct).count();
    }
    let squares = data.len() * (SQUARES - 1);
    Ok(json!({
        "pixels_correct": pixels_correct, "pixels": squares * 4,
        "squares_correct": squares_correct, "squares": squares,
        "images_correct": images_correct, "images": data.len(),
    }))
}

pub fn run(seed: u32, steps: u32, out: &Path, layers: usize, width: usize) -> Result<()> {
    if steps == 0 || layers == 0 || width == 0 || !width.is_multiple_of(32) {
        return Err("expected positive updates, layers and a width divisible by 32".into());
    }
    fs::create_dir(out)?;
    let [training, validation, test] = dataset();
    let mut model = Engine::with_position(shape(width, layers), seed, Position::LeRope)?;
    let mut rng = Random::words(&[seed, 0x54494c45]);
    let mut batch = Vec::with_capacity(BATCH);
    let (mut total, mut count) = (0.0, 0);
    for step in 1..=steps {
        let stage = 1 + ((step - 1) as usize % (SQUARES - 1));
        batch.clear();
        batch.extend((0..BATCH).map(|_| training[rng.below(training.len() as u32) as usize]));
        let loss = calls::loss_and_gradient(&mut model, &batch, stage, true)?;
        if !loss.is_finite() {
            return Err(format!("nonfinite tile training loss at step {step}").into());
        }
        model.adamw(step, training::rate(step, steps) as f32)?;
        total += loss;
        count += 1;
        if step.is_multiple_of(EVERY) || step == steps {
            let summary = json!({
                "step": step, "train_mean_nll": total / f64::from(count),
                "rollout": evaluate(&mut model, &validation, Eval::Rollout)?,
            });
            eprintln!("{summary}");
            total = 0.0;
            count = 0;
        }
    }
    let result = json!({
        "seed": seed, "steps": steps, "gpu": model.gpu(), "training_images": training.len(),
        "validation_images": validation.len(), "test_images": test.len(), "width": model.config.width,
        "layers": model.config.layers, "heads": model.config.heads,
        "test": {
            "gold_history": evaluate(&mut model, &test, Eval::GoldHistory)?,
            "rollout": evaluate(&mut model, &test, Eval::Rollout)?,
            "zero_draw_latent": evaluate(&mut model, &test, Eval::NoDrawLatent)?,
        },
    });
    eprintln!("{result}");
    let weights: Vec<u8> = model
        .weights()?
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    fs::write(out.join("weights.f32"), weights)?;
    fs::write(out.join("result.json"), serde_json::to_vec_pretty(&result)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn image_programs_are_disjoint_and_apply_to_the_previous_square() {
        let splits = dataset();
        assert_eq!(splits.each_ref().map(Vec::len), [260, 86, 86]);
        let names: BTreeSet<_> = splits
            .iter()
            .flatten()
            .map(|image| (image.squares[0], image.instructions))
            .collect();
        assert_eq!(names.len(), 16 * 27);
        assert_eq!(transform([0, 1, 1, 1], ROTATE), [1, 0, 1, 1]);
        assert_eq!(transform([0, 1, 1, 1], INVERT), [1, 0, 0, 0]);
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn shared_tile_gradient_matches_weight_perturbations() -> Result<()> {
        let data = dataset();
        let images = &data[0][20..23];
        let mut model = Engine::with_position(shape(32, 2), 43, Position::LeRope)?;
        let weights = model.weights()?;
        calls::loss_and_gradient(&mut model, images, 3, true)?;
        let gradient = model.parameters.gradient.read()?;
        let mut rng = Random::new(55);
        for delta in [1e-3_f32, 2e-3] {
            let direction: Vec<_> = weights
                .iter()
                .map(|_| rng.gauss(0.0, 0.05) as f32)
                .collect();
            let estimated = gradient
                .iter()
                .zip(&direction)
                .map(|(&g, &d)| f64::from(g) * f64::from(d))
                .sum::<f64>();
            let mut loss_at = |offset| -> Result<f64> {
                let perturbed: Vec<_> = weights
                    .iter()
                    .zip(&direction)
                    .map(|(&w, &d)| w + offset * d)
                    .collect();
                model.restore(&perturbed)?;
                calls::loss_and_gradient(&mut model, images, 3, false)
            };
            let observed = (loss_at(delta)? - loss_at(-delta)?) / (2.0 * f64::from(delta));
            assert!(
                (observed - estimated).abs() < 2e-3 * (1.0 + observed.abs()),
                "numerical {observed}, analytic {estimated}"
            );
        }
        Ok(())
    }
}
