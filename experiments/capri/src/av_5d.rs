//! Train a causal Capri to read a synchronized voxel and a PCM16 word.
mod data;

use crate::{
    Result,
    engine::{AxialYarn, Engine, Point, Position, Shape},
    random::Random,
};
use data::{AXES, CONTEXT, EXTENT, LENGTH, Layout, Scene, Swap, VOCAB};
use serde_json::{Value, json};
use std::{fs, num::NonZeroUsize, path::Path};

const BATCH: usize = 64;
const EVAL_LAYOUTS: usize = 8;
const CHECK_EVERY: u32 = 250;
const STRETCH: [usize; AXES] = [4, 2, 2, 2, 1];
const AXIS_NAMES: [&str; AXES] = ["time", "depth", "row", "column", "audio_lane"];

#[derive(Clone, Copy)]
enum Geometry {
    Five,
    Four,
    Linear,
}

impl Geometry {
    fn name(self) -> &'static str {
        match self {
            Self::Five => "5d",
            Self::Four => "4d",
            Self::Linear => "1d",
        }
    }

    fn train(
        self,
        model: &mut Engine,
        tokens: &[u32],
        labels: &[u32],
        points: &[Point<AXES>; LENGTH],
        step: u32,
        steps: u32,
    ) -> Result<f64> {
        match self {
            Self::Five => model.update_axial(tokens, labels, BATCH, points, step, steps),
            Self::Four => model.update_axial(tokens, labels, BATCH, &volume(points), step, steps),
            Self::Linear => model.update(tokens, labels, BATCH, LENGTH, step, steps),
        }
    }

    fn forward(
        self,
        model: &mut Engine,
        tokens: &[u32],
        labels: &[u32],
        points: &[Point<AXES>; LENGTH],
        view: View,
    ) -> Result<Vec<u32>> {
        let count = tokens.len() / LENGTH;
        match self {
            Self::Five => {
                if view.yarn {
                    model.forward_axial_yarn(tokens, labels, count, points, view.yarn())?;
                } else {
                    model.forward_axial(tokens, labels, count, points)?;
                }
            }
            Self::Four => model.forward_axial(tokens, labels, count, &volume(points))?,
            Self::Linear => model.forward(tokens, labels, count, LENGTH)?,
        }
        Ok(model.predictions.part(..tokens.len()).unwrap().read()?)
    }
}

fn volume(points: &[Point<AXES>; LENGTH]) -> [Point<4>; LENGTH] {
    points.map(|[t, z, y, x, _]| [t, z, y, x])
}

#[derive(Clone, Copy)]
struct View {
    extension: [usize; AXES],
    yarn: bool,
    dropped: Option<usize>,
}

impl View {
    const LOCAL: Self = Self {
        extension: [1; AXES],
        yarn: true,
        dropped: None,
    };

    fn yarn(self) -> AxialYarn<AXES> {
        AxialYarn {
            training_extent: EXTENT.map(|n| NonZeroUsize::new(n).unwrap()),
            document_extent: std::array::from_fn(|i| {
                NonZeroUsize::new(EXTENT[i] * self.extension[i]).unwrap()
            }),
            temperature_coefficient: 0.1,
        }
    }
}

#[derive(Default)]
struct Score {
    cases: usize,
    joint: usize,
    voxel: usize,
    pcm: usize,
    all_components: usize,
}

impl Score {
    fn record(&mut self, pred: &[u32], gold: &[u32]) {
        self.cases += 1;
        self.joint += usize::from(pred[0] == gold[0]);
        self.voxel += usize::from(pred[1] == gold[1]);
        self.pcm += usize::from(pred[2..4] == gold[2..4]);
        self.all_components += usize::from(pred[1..4] == gold[1..4]);
    }

    fn json(&self) -> Value {
        json!({
            "cases": self.cases, "joint": self.joint, "voxel": self.voxel, "pcm": self.pcm,
            "all_components": self.all_components,
        })
    }
}

fn evaluate(
    model: &mut Engine,
    geometry: Geometry,
    view: View,
    scenes: &[Scene],
    layouts: usize,
) -> Result<Score> {
    let mut rng = Random::words(&[0x41564556]);
    let (mut tokens, mut labels) = (Vec::new(), Vec::new());
    let mut score = Score::default();
    for _ in 0..layouts {
        let layout = Layout::sample(&mut rng, view.extension);
        let mut points = layout.points;
        if let Some(axis) = view.dropped {
            for point in &mut points {
                point[axis] = 0;
            }
        }
        for chunk in scenes.chunks(BATCH) {
            tokens.clear();
            labels.clear();
            for &scene in chunk {
                layout.append(scene, &mut tokens, &mut labels);
            }
            let predictions = geometry.forward(model, &tokens, &labels, &points, view)?;
            for (pred, label) in predictions
                .chunks_exact(LENGTH)
                .zip(labels.chunks_exact(LENGTH))
            {
                score.record(&pred[CONTEXT..], &label[CONTEXT..]);
            }
        }
    }
    Ok(score)
}

fn interventions(model: &mut Engine, scenes: &[Scene], swap: Swap) -> Result<Value> {
    let mut rng = Random::words(&[0x41564556]);
    let mut pairs = 0;
    let mut both_correct = 0;
    let mut changed = 0;
    let (mut tokens, mut labels) = (Vec::new(), Vec::new());
    for _ in 0..EVAL_LAYOUTS {
        let layout = Layout::sample(&mut rng, View::LOCAL.extension);
        for chunk in scenes.chunks(BATCH / 2) {
            tokens.clear();
            labels.clear();
            for &scene in chunk {
                if let Some(edited) = layout.counterfactual(scene, swap) {
                    layout.append(scene, &mut tokens, &mut labels);
                    layout.append(edited, &mut tokens, &mut labels);
                }
            }
            if tokens.is_empty() {
                continue;
            }
            let predictions =
                Geometry::Five.forward(model, &tokens, &labels, &layout.points, View::LOCAL)?;
            for (pred, label) in predictions
                .chunks_exact(2 * LENGTH)
                .zip(labels.chunks_exact(2 * LENGTH))
            {
                pairs += 1;
                changed += usize::from(pred[CONTEXT] != pred[LENGTH + CONTEXT]);
                both_correct += usize::from(
                    pred[CONTEXT] == label[CONTEXT]
                        && pred[LENGTH + CONTEXT] == label[LENGTH + CONTEXT],
                );
            }
        }
    }
    Ok(json!({"pairs": pairs, "both_correct": both_correct, "changed": changed}))
}

fn train(
    model: &mut Engine,
    geometry: Geometry,
    seed: u32,
    steps: u32,
    training: &[Scene],
    validation: &[Scene],
) -> Result<()> {
    let mut rng = Random::words(&[seed, 0x41565452]);
    let (mut tokens, mut labels) = (Vec::new(), Vec::new());
    let (mut loss, mut count) = (0.0, 0);
    for step in 1..=steps {
        let layout = Layout::sample(&mut rng, View::LOCAL.extension);
        tokens.clear();
        labels.clear();
        for _ in 0..BATCH {
            let scene = training[rng.below(training.len() as u32) as usize];
            layout.append(scene, &mut tokens, &mut labels);
        }
        loss += geometry.train(model, &tokens, &labels, &layout.points, step, steps)?;
        count += 1;
        if step.is_multiple_of(CHECK_EVERY) || step == steps {
            let validation = evaluate(model, geometry, View::LOCAL, validation, 4)?;
            eprintln!(
                "{}",
                json!({"geometry": geometry.name(), "step": step,
                    "train_nll": loss / f64::from(count), "validation": validation.json()}),
            );
            (loss, count) = (0.0, 0);
        }
    }
    Ok(())
}

pub fn run(seed: u32, steps: u32, out: &Path) -> Result<()> {
    if steps == 0 {
        return Err("expected positive audiovisual training updates".into());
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
    let [training, validation, test] = data::dataset()?;
    let mut fixed_validation = validation.clone();
    Random::words(&[0x4156564c]).shuffle(&mut fixed_validation);
    let validation_sample = &fixed_validation[..512];
    fs::create_dir(out)?;
    let mut result = json!({
        "axes": AXIS_NAMES, "seed": seed, "steps": steps, "width": shape.width,
        "layers": shape.layers, "heads": shape.heads, "batch": BATCH, "length": LENGTH,
        "training_sets": training.len(), "validation_sets": validation.len(),
        "validation_sample": validation_sample.len(), "test_sets": test.len(),
        "test_layouts": EVAL_LAYOUTS, "stretched_extents": STRETCH,
    });
    for geometry in [Geometry::Five, Geometry::Four, Geometry::Linear] {
        let mut model = Engine::with_position(shape, seed, Position::LeRope)?;
        result["gpu"] = json!(model.gpu());
        train(
            &mut model,
            geometry,
            seed,
            steps,
            &training,
            validation_sample,
        )?;
        let test_score = evaluate(&mut model, geometry, View::LOCAL, &test, EVAL_LAYOUTS)?;
        result[geometry.name()] = test_score.json();
        eprintln!(
            "{}",
            json!({ "geometry": geometry.name(), "test": test_score.json() })
        );
        if matches!(geometry, Geometry::Five) {
            for (axis, name) in AXIS_NAMES.iter().enumerate() {
                let view = View {
                    dropped: Some(axis),
                    ..View::LOCAL
                };
                result["drop_axis"][name] =
                    evaluate(&mut model, geometry, view, &test, EVAL_LAYOUTS)?.json();
            }
            let stretched = View {
                extension: STRETCH,
                ..View::LOCAL
            };
            result["stretched_yarn"] =
                evaluate(&mut model, geometry, stretched, &test, EVAL_LAYOUTS)?.json();
            result["stretched_raw"] = evaluate(
                &mut model,
                geometry,
                View {
                    yarn: false,
                    ..stretched
                },
                &test,
                EVAL_LAYOUTS,
            )?
            .json();
            result["swap_voxel"] = interventions(&mut model, &test, Swap::Video)?;
            result["swap_sound"] = interventions(&mut model, &test, Swap::Sound)?;
        }
    }
    eprintln!("{result}");
    fs::write(out.join("result.json"), serde_json::to_vec_pretty(&result)?)?;
    Ok(())
}
