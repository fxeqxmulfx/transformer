//! Forecast the last cell of successively larger seasonal time grids.
mod data;

use crate::{
    Result,
    engine::{AxialYarn, Engine, Point, Position, Shape, Yarn},
    random::Random,
};
use data::{VOCAB, Window};
use serde_json::{Value, json};
use source_codec::Tokenizer;
use std::{fs, num::NonZeroUsize, path::Path};

const BATCH: usize = 32;
const GRIDS: [Grid; 5] = [
    Grid {
        cycles: 2,
        period: 2,
    },
    Grid {
        cycles: 4,
        period: 2,
    },
    Grid {
        cycles: 4,
        period: 4,
    },
    Grid {
        cycles: 8,
        period: 4,
    },
    Grid {
        cycles: 8,
        period: 8,
    },
];

#[derive(Clone, Copy)]
struct Grid {
    cycles: usize,
    period: usize,
}

impl Grid {
    fn length(self) -> usize {
        self.cycles * self.period
    }

    fn points(self) -> Vec<Point> {
        (0..self.length())
            .map(|t| [(t / self.period) as i32, (t % self.period) as i32])
            .collect()
    }

    fn extents(self) -> [NonZeroUsize; 2] {
        [self.cycles, self.period].map(|n| NonZeroUsize::new(n).unwrap())
    }

    fn json(self) -> Value {
        json!([self.cycles, self.period])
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

    fn infer(
        self,
        engine: &mut Engine,
        prompts: &Batch,
        grid: Grid,
        points: &[Point],
        trained: Option<Grid>,
    ) -> Result<()> {
        let batch = prompts.labels.len() / grid.length();
        let (tokens, labels) = (&prompts.tokens, &prompts.labels);
        match (self, trained) {
            (Self::Linear, None) => engine.forward(tokens, labels, batch, grid.length()),
            (Self::Axial, None) => engine.forward_axial(tokens, labels, batch, points),
            (Self::Linear, Some(train)) => engine.forward_yarn(
                tokens,
                labels,
                batch,
                grid.length(),
                Yarn {
                    training_length: NonZeroUsize::new(train.length()).unwrap(),
                    temperature_coefficient: 0.1,
                },
            ),
            (Self::Axial, Some(train)) => engine.forward_axial_yarn(
                tokens,
                labels,
                batch,
                points,
                AxialYarn {
                    training_extent: train.extents(),
                    document_extent: grid.extents(),
                    temperature_coefficient: 0.1,
                },
            ),
        }
    }
}

#[derive(Default)]
struct Batch {
    tokens: Vec<u32>,
    labels: Vec<u32>,
}

impl Batch {
    fn clear(&mut self) {
        self.tokens.clear();
        self.labels.clear();
    }

    fn add(&mut self, window: &Window) {
        self.tokens.extend(&window.prompt);
        self.labels.resize(self.tokens.len() - 1, u32::MAX);
        self.labels.push(window.target);
    }
}

fn evaluate(
    engine: &mut Engine,
    mode: Geometry,
    data: &[Window],
    grid: Grid,
    trained: Option<Grid>,
) -> Result<Value> {
    let mut batch = Batch::default();
    let mut token_hits = 0;
    let mut value_hits = 0;
    let mut absolute_error = 0.0;
    let length = grid.length();
    let points = grid.points();
    for examples in data.chunks(BATCH) {
        batch.clear();
        for window in examples {
            batch.add(window);
        }
        mode.infer(engine, &batch, grid, &points, trained)?;
        let vocab = engine.config.vocab;
        let scores = engine
            .logits
            .part(..batch.tokens.len() * vocab)
            .unwrap()
            .read()?;
        for (window, series) in examples.iter().zip(scores.chunks_exact(length * vocab)) {
            let row = &series[(length - 1) * vocab..][..VOCAB];
            let best =
                (1..VOCAB).fold(0, |best, i| if row[i] > row[best] { i } else { best }) as u32;
            let value = window.forecast(best);
            token_hits += usize::from(best == window.target);
            value_hits += usize::from(value.round_ties_even() == window.future);
            absolute_error += (value - window.future).abs();
        }
    }
    Ok(json!({
        "examples": data.len(), "token_hits": token_hits, "value_hits": value_hits,
        "mae": absolute_error / data.len() as f64,
    }))
}

fn train_series(
    name: &str,
    mode: Geometry,
    seed: u32,
    per_grid: u32,
    budget: u32,
    datasets: &[[Vec<Window>; 3]],
) -> Result<Value> {
    let shape = Shape {
        vocab: VOCAB + 1,
        width: 32,
        heads: 1,
        layers: 1,
        max_batch: BATCH,
        max_length: GRIDS.last().unwrap().length(),
        ffn_width: None,
        middle_passes: 1,
    };
    let mut engine = Engine::with_position(shape, seed, Position::LeRope)?;
    let mut rng = Random::words(&[seed, 0x53454153]);
    let mut batch = Batch::default();
    let mut small_checkpoint = Vec::new();
    let mut after_training = Vec::new();
    for (stage, (grid, [train, validation, test])) in GRIDS.into_iter().zip(datasets).enumerate() {
        let points = grid.points();
        let start = stage as u32 * per_grid;
        let (mut loss, mut count) = (0.0, 0);
        for local in 1..=per_grid {
            let step = start + local;
            batch.clear();
            for _ in 0..BATCH {
                batch.add(&train[rng.below(train.len() as u32) as usize]);
            }
            loss += match mode {
                Geometry::Linear => engine.update(
                    &batch.tokens,
                    &batch.labels,
                    BATCH,
                    grid.length(),
                    step,
                    budget,
                )?,
                Geometry::Axial => engine.update_axial(
                    &batch.tokens,
                    &batch.labels,
                    BATCH,
                    &points,
                    step,
                    budget,
                )?,
            };
            count += 1;
            if local.is_multiple_of(200) || local == per_grid {
                let validation = evaluate(&mut engine, mode, validation, grid, Some(grid))?;
                eprintln!(
                    "{}",
                    json!({
                        "codec": name, "geometry": mode.name(), "grid": grid.json(), "step": step,
                        "stage_updates": local, "train_nll": loss / f64::from(count), "validation": validation,
                    })
                );
                (loss, count) = (0.0, 0);
            }
        }
        let test_score = evaluate(&mut engine, mode, test, grid, Some(grid))?;
        after_training.push(json!({"grid": grid.json(), "test": test_score}));
        if stage == 0 {
            for (target, [_, _, held]) in GRIDS.into_iter().zip(datasets) {
                let raw = evaluate(&mut engine, mode, held, target, None)?;
                let yarn = evaluate(&mut engine, mode, held, target, Some(grid))?;
                small_checkpoint.push(json!({"grid": target.json(), "raw": raw, "yarn": yarn}));
            }
        }
    }
    eprintln!(
        "{}",
        json!({"geometry": mode.name(), "codec": name,
        "after_training": after_training, "small_checkpoint": small_checkpoint})
    );
    Ok(
        json!({"gpu": engine.gpu(), "after_training": after_training,
        "small_checkpoint": small_checkpoint}),
    )
}

pub fn run(name: &str, seed: u32, per_grid: u32, out: &Path) -> Result<()> {
    let codec = match name {
        "lgt" => Tokenizer::Lgt,
        "mash" => Tokenizer::Mash,
        "mash-half" => Tokenizer::MashHalf,
        _ => return Err("expected forecast codec lgt, mash or mash-half".into()),
    };
    let budget = per_grid
        .checked_mul(GRIDS.len() as u32)
        .filter(|&n| n > 0)
        .ok_or("expected a positive nonoverflowing training budget")?;
    fs::create_dir(out)?;
    let datasets = GRIDS
        .into_iter()
        .map(|grid| data::dataset(grid, codec))
        .collect::<Result<Vec<_>>>()?;
    let linear = train_series(name, Geometry::Linear, seed, per_grid, budget, &datasets)?;
    let axial = train_series(name, Geometry::Axial, seed, per_grid, budget, &datasets)?;
    let sizes: Vec<_> = GRIDS.into_iter().zip(&datasets).map(|(grid, data)| json!({
        "grid": grid.json(), "training": data[0].len(), "validation": data[1].len(), "test": data[2].len(),
    })).collect();
    let result = json!({"codec": name, "seed": seed, "steps_per_grid": per_grid, "dataset": sizes,
        "linear": linear, "axial": axial});
    fs::write(out.join("result.json"), serde_json::to_vec_pretty(&result)?)?;
    Ok(())
}
