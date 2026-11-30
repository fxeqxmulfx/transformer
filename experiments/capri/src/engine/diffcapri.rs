//! DiffCapri forecasts difference tokens through a shared patch encoder, planner and drawer.
mod calls;
mod data;

use super::{Engine, Position, Result, Shape};
use crate::{random::Random, training};
use data::{Book, CELLS, HORIZON, SIDE, Series};
use serde_json::{Value, json};
use source_codec::Tokenizer;
use std::{fs, path::Path, time::Instant};

const TRAIN_SIDE: usize = 64;
const SIZES: [usize; 3] = [TRAIN_SIDE, 256, 1024];
const BATCH: usize = 16;
const CHECK_EVERY: u32 = 100;

fn shape() -> Shape {
    Shape {
        vocab: calls::VOCAB,
        width: 32,
        heads: 1,
        layers: 2,
        max_batch: BATCH,
        max_length: CELLS + 2,
        ffn_width: None,
        middle_passes: 1,
    }
}

#[derive(Clone, Copy)]
enum Geometry {
    Linear,
    Axial,
}

impl Geometry {
    fn name(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Axial => "axial",
        }
    }
}

#[derive(Default)]
struct Score {
    cases: usize,
    tokens: usize,
    values: usize,
    strips: usize,
    exact: usize,
    absolute_error: f64,
}

impl Score {
    fn record(&mut self, book: &Book, case: &Series, prediction: [u32; HORIZON]) -> Result<()> {
        let values = book.decode(&prediction)?;
        let mut exact = 0;
        for (i, &value) in values.iter().enumerate() {
            let gold = case.future(i);
            self.tokens += usize::from(prediction[i] == book.target(case, i / SIDE)[i % SIDE]);
            self.absolute_error += (gold - value).abs();
            exact += usize::from(value.round_ties_even() == gold);
        }
        self.strips += values
            .chunks_exact(SIDE)
            .enumerate()
            .filter(|(strip, values)| {
                values
                    .iter()
                    .enumerate()
                    .all(|(i, value)| value.round_ties_even() == case.future(strip * SIDE + i))
            })
            .count();
        self.cases += 1;
        self.values += exact;
        self.exact += usize::from(exact == HORIZON);
        Ok(())
    }

    fn json(&self) -> Value {
        json!({
            "cases": self.cases, "cells": self.cases * HORIZON, "token_hits": self.tokens,
            "value_hits": self.values, "exact_strips": self.strips, "exact_forecasts": self.exact,
            "mae": self.absolute_error / (self.cases * HORIZON) as f64,
        })
    }
}

fn evaluate(
    model: &mut Engine,
    mut large: Option<&mut Engine>,
    book: &Book,
    geometry: Geometry,
    side: usize,
    cases: &[Series],
) -> Result<Value> {
    let start = Instant::now();
    let encode = calls::encode_points();
    let draw = calls::draw_points();
    let dictionary = calls::history(model, book, &encode)?;
    let batch = if large.is_some() { 1 } else { BATCH };
    let mut score = Score::default();
    for group in cases.chunks(batch) {
        let mut feedback = Vec::new();
        let mut predictions = vec![[0; HORIZON]; group.len()];
        for stage in 0..2 {
            let planner = large.as_deref_mut().unwrap_or(model);
            let h = calls::plan_latent(
                planner,
                geometry,
                side,
                group,
                stage,
                &dictionary,
                &feedback,
            )?;
            let strips = calls::draw(model, &h, &draw)?;
            for (prediction, strip) in predictions.iter_mut().zip(&strips) {
                prediction[stage * SIDE..(stage + 1) * SIDE].copy_from_slice(strip);
            }
            if stage == 0 {
                feedback = calls::feedback(model, &strips, &encode)?;
            }
        }
        for (case, prediction) in group.iter().zip(predictions) {
            score.record(book, case, prediction)?;
        }
    }
    Ok(json!({
        "side": side, "history_cells": side * side, "history_latents": (side / SIDE).pow(2),
        "seconds": start.elapsed().as_secs_f64(), "score": score.json(),
    }))
}

fn train(
    model: &mut Engine,
    book: &Book,
    geometry: Geometry,
    seed: u32,
    steps: u32,
    training: &[Series],
    validation: &[Series],
) -> Result<()> {
    let mut rng = Random::words(&[seed, 0x44494646]);
    let mut cases = Vec::with_capacity(BATCH);
    let (mut loss, mut count) = (0.0, 0);
    for step in 1..=steps {
        cases.clear();
        cases.extend((0..BATCH).map(|_| &training[rng.below(training.len() as u32) as usize]));
        let nll = calls::loss_and_gradient(model, book, &cases, geometry, (step - 1) as usize % 2)?;
        if !nll.is_finite() {
            return Err(format!("nonfinite DiffCapri loss at update {step}").into());
        }
        model.adamw(step, training::rate(step, steps) as f32)?;
        loss += nll;
        count += 1;
        if step.is_multiple_of(CHECK_EVERY) || step == steps {
            let validation = evaluate(model, None, book, geometry, TRAIN_SIDE, validation)?;
            eprintln!(
                "{}",
                json!({
                    "geometry": geometry.name(), "step": step, "train_nll": loss / f64::from(count),
                    "validation": validation["score"],
                })
            );
            (loss, count) = (0.0, 0);
        }
    }
    Ok(())
}

pub fn run(name: &str, seed: u32, steps: u32, out: &Path) -> Result<()> {
    if steps == 0 {
        return Err("expected a positive DiffCapri training budget".into());
    }
    let codec = match name {
        "lgt" => Tokenizer::Lgt,
        "mash" => Tokenizer::Mash,
        "mash-half" => Tokenizer::MashHalf,
        _ => return Err("expected DiffCapri codec lgt, mash or mash-half".into()),
    };
    let book = Book::new(codec)?;
    let [training, validation, test] = data::split_ids();
    let windows = |ids: &[u32], side| {
        ids.iter()
            .map(|&id| Series::new(id, side))
            .collect::<Vec<_>>()
    };
    let training = windows(&training, TRAIN_SIDE);
    let validation = windows(&validation[..16], TRAIN_SIDE);
    let shape = shape();
    fs::create_dir(out)?;
    let mut result = json!({
        "model": "diffcapri", "codec": name, "seed": seed, "steps": steps,
        "patch_side": SIDE, "training_side": TRAIN_SIDE, "forecast_cells": HORIZON,
        "training_templates": training.len(), "validation_templates": validation.len(),
        "test_templates": test.len(), "width": shape.width, "layers": shape.layers,
    });
    for geometry in [Geometry::Linear, Geometry::Axial] {
        let mut model = Engine::with_position(shape, seed, Position::LeRope)?;
        result["gpu"] = json!(model.gpu());
        train(
            &mut model,
            &book,
            geometry,
            seed,
            steps,
            &training,
            &validation,
        )?;
        let mut scores = Vec::new();
        for side in SIZES {
            let dataset = windows(&test, side);
            let mut large = if side == 1024 {
                let start = Instant::now();
                let error = calls::verify_history(&mut model, &book, &dataset[0])?;
                result["materialized_history"][geometry.name()] = json!({
                    "cells": side * side, "patches": (side / SIDE).pow(2),
                    "seconds": start.elapsed().as_secs_f64(), "max_abs_summary_error": error,
                });
                let mut large = Engine::with_position(
                    Shape {
                        max_batch: 1,
                        max_length: (side / SIDE).pow(2) + 2,
                        ..shape
                    },
                    seed,
                    Position::LeRope,
                )?;
                large.restore(&model.weights()?)?;
                Some(large)
            } else {
                None
            };
            let score = evaluate(&mut model, large.as_mut(), &book, geometry, side, &dataset)?;
            eprintln!("{}", json!({"geometry": geometry.name(), "test": score}));
            scores.push(score);
        }
        result[geometry.name()] = json!(scores);
    }
    fs::write(out.join("result.json"), serde_json::to_vec_pretty(&result)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planning_keeps_every_patch_and_places_both_queries_in_the_future_row() {
        for side in SIZES {
            let n = side / SIDE;
            let first = calls::plan_points(side, 0);
            let second = calls::plan_points(side, 1);
            assert_eq!(first.len(), n * n + 1);
            assert_eq!(&second[..first.len()], first);
            assert_eq!(first[n * n], [n as i32, 0]);
            assert_eq!(second[n * n + 1], [n as i32, 1]);
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn reused_patch_gradients_match_a_weight_perturbation() -> Result<()> {
        let book = Book::new(Tokenizer::MashHalf)?;
        let first = Series::new(0, TRAIN_SIDE);
        let second = Series::new(173, TRAIN_SIDE);
        let cases = [&first, &second];
        let mut model = Engine::with_position(shape(), 43, Position::LeRope)?;
        let weights = model.weights()?;
        calls::loss_and_gradient(&mut model, &book, &cases, Geometry::Axial, 1)?;
        let gradient = model.parameters.gradient.read()?;
        let mut rng = Random::new(55);
        let direction: Vec<_> = weights
            .iter()
            .map(|_| rng.gauss(0.0, 0.05) as f32)
            .collect();
        let estimated = gradient
            .iter()
            .zip(&direction)
            .map(|(&g, &d)| f64::from(g) * f64::from(d))
            .sum::<f64>();
        let mut loss_at = |delta| {
            let perturbed: Vec<_> = weights
                .iter()
                .zip(&direction)
                .map(|(&w, &d)| w + delta * d)
                .collect();
            model.restore(&perturbed)?;
            calls::loss_and_gradient(&mut model, &book, &cases, Geometry::Axial, 1)
        };
        let delta = 2e-3_f32;
        let observed = (loss_at(delta)? - loss_at(-delta)?) / (2.0 * f64::from(delta));
        assert!(
            (observed - estimated).abs() < 2e-3 * (1.0 + observed.abs()),
            "numerical {observed}, analytic {estimated}"
        );
        Ok(())
    }
}
