//! Pretrain a static volume-plus-audio task, then read its frozen logits as choices.
mod calls;
mod data;

use super::{Engine, Position, Result, Shape};
use crate::{choice, random::Random, training};
use data::{LENGTH, Layout, OPTIONS, OUTCOME, Scene, Swap, VOCAB, WORDS};
use serde_json::{Value, json};
use std::{fs, path::Path};

const BATCH: usize = 32;
const EVERY: u32 = 250;
const TEST_LAYOUTS: usize = 8;

#[derive(Clone, Copy)]
enum Geometry {
    Four,
    NoLane,
    Linear,
}

impl Geometry {
    fn name(self) -> &'static str {
        match self {
            Self::Four => "4d",
            Self::NoLane => "no-lane",
            Self::Linear => "1d",
        }
    }
}

#[derive(Default)]
struct Score {
    cases: usize,
    correct: usize,
    voxel: usize,
    pcm: usize,
    brier: f64,
    subset_correct: usize,
    masks_checked: usize,
}

impl Score {
    fn record(&mut self, logits: &[f32], label: u32, check_masks: bool) -> Result<()> {
        let answer = choice::read(logits, &OPTIONS)?;
        let target = (label - OUTCOME) as usize;
        let predicted = (answer.token - OUTCOME) as usize;
        self.cases += 1;
        self.correct += usize::from(predicted == target);
        self.voxel += usize::from(predicted / 4 == target / 4);
        self.pcm += usize::from(predicted % 4 == target % 4);
        self.brier += answer
            .probabilities
            .iter()
            .enumerate()
            .map(|(i, &p)| (p - f64::from(u8::from(i == target))).powi(2))
            .sum::<f64>();
        if check_masks {
            let subset = [target ^ 2, target, target ^ 1, target ^ 4].map(|i| OPTIONS[i]);
            let filtered = choice::read(logits, &subset)?;
            self.subset_correct += usize::from(filtered.token == label);
            let denominator = subset
                .iter()
                .map(|&i| answer.probabilities[(i - OUTCOME) as usize])
                .sum::<f64>();
            let reversed = choice::read(logits, &[subset[3], subset[2], subset[1], subset[0]])?;
            let banned: Vec<_> = OPTIONS
                .into_iter()
                .filter(|&token| token != answer.token)
                .collect();
            if denominator == 0.0
                || !subset.contains(&filtered.token)
                || reversed.token != filtered.token
                || !banned.contains(&choice::read(logits, &banned)?.token)
                || (filtered.probabilities.iter().sum::<f64>() - 1.0).abs() > 1e-12
                || subset.iter().enumerate().any(|(i, &token)| {
                    let condition = answer.probabilities[(token - OUTCOME) as usize] / denominator;
                    (filtered.probabilities[i] - condition).abs() > 1e-12
                        || (filtered.probabilities[i] - reversed.probabilities[3 - i]).abs() > 1e-12
                })
            {
                return Err("inconsistent frozen choice mask".into());
            }
            self.masks_checked += 1;
        }
        Ok(())
    }

    fn json(&self) -> Value {
        json!({
            "cases": self.cases, "correct": self.correct, "voxel": self.voxel, "pcm": self.pcm,
            "brier": self.brier / self.cases as f64, "subset_correct": self.subset_correct,
            "masks_checked": self.masks_checked,
        })
    }
}

fn evaluate(
    model: &mut Engine,
    words: &[[u32; 2]; WORDS],
    geometry: Geometry,
    test: &[Scene],
    layouts: usize,
    check_masks: bool,
) -> Result<Score> {
    let book = calls::audio_book(model, words)?;
    let mut rng = Random::words(&[0x564f4556]);
    let mut score = Score::default();
    for _ in 0..layouts {
        let layout = Layout::sample(&mut rng);
        for cases in test.chunks(BATCH) {
            let logits = calls::logits(model, &book, cases, &layout, geometry)?;
            for (&scene, row) in cases.iter().zip(logits.chunks_exact(VOCAB)) {
                score.record(row, scene.answer(layout.choice), check_masks)?;
            }
        }
    }
    Ok(score)
}

fn interventions(
    model: &mut Engine,
    words: &[[u32; 2]; WORDS],
    test: &[Scene],
    swap: Swap,
) -> Result<Value> {
    let book = calls::audio_book(model, words)?;
    let mut rng = Random::words(&[0x564f4556]);
    let (mut pairs, mut correct) = (0, 0);
    let mut cases = Vec::with_capacity(BATCH);
    for _ in 0..TEST_LAYOUTS {
        let layout = Layout::sample(&mut rng);
        for chunk in test.chunks(BATCH / 2) {
            cases.clear();
            for &scene in chunk {
                if let Some(edited) = scene.replace(layout.choice, swap) {
                    cases.extend([scene, edited]);
                }
            }
            if cases.is_empty() {
                continue;
            }
            let logits = calls::logits(model, &book, &cases, &layout, Geometry::Four)?;
            for (twin, rows) in cases.chunks_exact(2).zip(logits.chunks_exact(2 * VOCAB)) {
                let a = choice::read(&rows[..VOCAB], &OPTIONS)?.token;
                let b = choice::read(&rows[VOCAB..], &OPTIONS)?.token;
                pairs += 1;
                correct += usize::from(
                    a == twin[0].answer(layout.choice) && b == twin[1].answer(layout.choice),
                );
            }
        }
    }
    Ok(json!({"pairs": pairs, "both_correct": correct}))
}

fn example_readout(model: &mut Engine, words: &[[u32; 2]; WORDS], scene: Scene) -> Result<Value> {
    let book = calls::audio_book(model, words)?;
    let layout = Layout::sample(&mut Random::words(&[0x564f4556]));
    let logits = calls::logits(model, &book, &[scene], &layout, Geometry::Four)?;
    let output = choice::read(&logits, &OPTIONS)?;
    let answer = |id| {
        let class = (id - OUTCOME) as usize;
        let word = words[class % WORDS].map(|n| n as u8);
        json!({"token": id, "voxel": class >= WORDS, "pcm16": i16::from_le_bytes(word)})
    };
    Ok(json!({
        "frame": layout.choice / 2, "channel": layout.choice % 2,
        "selected": answer(output.token), "expected": answer(scene.answer(layout.choice)),
        "options": OPTIONS.iter().zip(output.probabilities).map(|(&id, p)| {
            let mut option = answer(id);
            option["probability"] = json!(p);
            option
        }).collect::<Vec<_>>(),
    }))
}

fn train(
    model: &mut Engine,
    words: &[[u32; 2]; WORDS],
    geometry: Geometry,
    seed: u32,
    steps: u32,
    train: &[Scene],
    validation: &[Scene],
) -> Result<()> {
    let mut rng = Random::words(&[seed, 0x564f5452]);
    let mut batch = Vec::with_capacity(BATCH);
    let (mut loss, mut count) = (0.0, 0);
    for step in 1..=steps {
        let layout = Layout::sample(&mut rng);
        batch.clear();
        batch.extend((0..BATCH).map(|_| train[rng.below(train.len() as u32) as usize]));
        let nll = calls::loss_and_gradient(model, words, &batch, &layout, geometry)?;
        if !nll.is_finite() {
            return Err(format!("nonfinite volume-choice loss at update {step}").into());
        }
        model.adamw(step, training::rate(step, steps) as f32)?;
        loss += nll;
        count += 1;
        if step.is_multiple_of(EVERY) || step == steps {
            let validation = evaluate(model, words, geometry, validation, 4, false)?;
            eprintln!(
                "{}",
                json!({"step": step, "geometry": geometry.name(),
                "train_nll": loss / f64::from(count), "validation": validation.json()})
            );
            (loss, count) = (0.0, 0);
        }
    }
    Ok(())
}

pub fn run(seed: u32, steps: u32, out: &Path) -> Result<()> {
    if steps == 0 {
        return Err("expected positive volume-choice training steps".into());
    }
    let shape = Shape {
        vocab: VOCAB,
        width: 64,
        heads: 2,
        layers: 3,
        max_batch: BATCH,
        max_length: LENGTH,
        ffn_width: None,
        middle_passes: 1,
    };
    let words = data::byte_pairs()?;
    let [training, mut validation, test] = data::dataset();
    Random::words(&[0x564f564c]).shuffle(&mut validation);
    let sample = &validation[..256];
    fs::create_dir(out)?;
    let mut result = json!({
        "seed": seed, "steps": steps, "width": shape.width, "layers": shape.layers,
        "axes": ["depth","row","column","track"], "options": OPTIONS,
        "training": training.len(), "validation": validation.len(), "validation_sample": sample.len(),
        "test": test.len(), "test_layouts": TEST_LAYOUTS,
    });
    for geometry in [Geometry::Four, Geometry::NoLane, Geometry::Linear] {
        let mut model = Engine::with_position(shape, seed, Position::LeRope)?;
        result["gpu"] = json!(model.gpu());
        train(&mut model, &words, geometry, seed, steps, &training, sample)?;
        let checkpoint = model.weights()?;
        let score = evaluate(&mut model, &words, geometry, &test, TEST_LAYOUTS, true)?;
        result[geometry.name()] = score.json();
        if matches!(geometry, Geometry::Four) {
            result["swap_voxel"] = interventions(&mut model, &words, &test, Swap::Voxel)?;
            result["swap_channel"] = interventions(&mut model, &words, &test, Swap::Channel)?;
            result["swap_audio_frame"] = interventions(&mut model, &words, &test, Swap::Frame)?;
            result["example_readout"] = example_readout(&mut model, &words, test[0])?;
        }
        if checkpoint != model.weights()? {
            return Err("the choice readout changed the trained weights".into());
        }
    }
    result["frozen_readout"] = json!(true);
    eprintln!("{result}");
    fs::write(out.join("result.json"), serde_json::to_vec_pretty(&result)?)?;
    Ok(())
}
