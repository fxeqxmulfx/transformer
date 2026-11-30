//! Positional readout on prompts that exchange two distinct values.
use crate::{
    Result,
    engine::{DEFAULT_MIDDLE_PASSES, Engine, Position, Shape},
    random::Random,
};
use serde_json::json;
use std::{
    fs,
    io::{BufWriter, Write},
    path::Path,
};

const VALUES: u32 = 16;
const FILLER: u32 = VALUES;
const QUERY: u32 = VALUES + 1;
const ZERO: u32 = QUERY + 1;
const BATCH: usize = 32;
const SCORE_EVERY: u32 = 50;
const VALIDATION_PAIRS_PER_LAG: usize = 32;
const TRAIN_STREAM: u32 = 0x50525452;
const VALIDATION_STREAM: u32 = 0x5052564c;
const RELAY_HOPS: usize = 4;

#[derive(Clone, Copy)]
struct Pair {
    target: u32,
    distractor: u32,
    distractor_lag: usize,
}

impl Pair {
    fn sample(rng: &mut Random, distractor_lag: usize) -> Self {
        let target = rng.below(VALUES);
        let other = rng.below(VALUES - 1);
        Self {
            target,
            distractor: other + u32::from(other >= target),
            distractor_lag,
        }
    }
}

#[derive(Default)]
struct Batch {
    tokens: Vec<u32>,
    labels: Vec<u32>,
}

#[derive(Clone, Copy)]
struct Layout {
    target_lag: usize,
    context: usize,
    teach_relays: bool,
    binary: bool,
}

impl Layout {
    fn answer(self, token: u32) -> u32 {
        if self.binary {
            ZERO + token / (VALUES / 2)
        } else {
            token
        }
    }
}

impl Batch {
    fn pack(&mut self, pairs: &[Pair], layout: Layout) {
        self.tokens.clear();
        self.labels.clear();
        for pair in pairs {
            for (target, distractor) in [
                (pair.target, pair.distractor),
                (pair.distractor, pair.target),
            ] {
                let start = self.tokens.len();
                let query = start + layout.context - 1;
                self.tokens.resize(start + layout.context, FILLER);
                self.tokens[query] = QUERY;
                self.tokens[query - layout.target_lag] = target;
                self.tokens[query - pair.distractor_lag] = distractor;
                self.labels.resize(query, u32::MAX);
                self.labels.push(layout.answer(target));
                if layout.teach_relays {
                    let first = if layout.binary { 2 } else { layout.context - 3 };
                    for relay in (first..layout.context - 1).step_by(2) {
                        self.labels[start + relay] = layout.answer(distractor);
                        self.labels[start + relay + 1] = layout.answer(target);
                    }
                }
            }
        }
    }
}

#[derive(Default)]
struct Score {
    pairs: usize,
    both_correct: usize,
    correct: usize,
    predictions_differ: usize,
}

fn score(engine: &mut Engine, pairs: &[Pair], layout: Layout) -> Result<Score> {
    let context = layout.context;
    let mut score = Score::default();
    let mut batch = Batch::default();
    for chunk in pairs.chunks(BATCH / 2) {
        batch.pack(chunk, layout);
        engine.forward(&batch.tokens, &batch.labels, 2 * chunk.len(), context)?;
        let predictions = engine
            .predictions
            .part(..batch.tokens.len())
            .unwrap()
            .read()?;
        for (i, pair) in chunk.iter().enumerate() {
            let a = predictions[(2 * i + 1) * context - 1];
            let b = predictions[(2 * i + 2) * context - 1];
            let a_correct = a == layout.answer(pair.target);
            let b_correct = b == layout.answer(pair.distractor);
            score.pairs += 1;
            score.both_correct += usize::from(a_correct && b_correct);
            score.correct += usize::from(a_correct) + usize::from(b_correct);
            score.predictions_differ += usize::from(a != b);
        }
    }
    Ok(score)
}

struct Experiment {
    shape: Shape,
    layout: Layout,
    distractor_lags: Vec<usize>,
    visibility: Option<Vec<Vec<usize>>>,
    training_pairs: Vec<Pair>,
    validation: Vec<Pair>,
    test: Vec<Pair>,
}

fn shape(context: usize, layers: usize, passes: usize) -> Shape {
    Shape {
        vocab: QUERY as usize + 1,
        width: 32,
        heads: 1,
        layers,
        max_batch: BATCH,
        max_length: context,
        ffn_width: None,
        middle_passes: passes,
    }
}

pub fn run(
    seed: u32,
    steps: u32,
    directory: &Path,
    lag: usize,
    context: usize,
    distractor: Option<usize>,
) -> Result<()> {
    if steps == 0 || !(3..=2048).contains(&context) || !(1..context).contains(&lag) {
        return Err(
            "expected positive updates, context 3..=2048 and a target lag within it".into(),
        );
    }
    // Close alternatives and alternatives near multiples of the fastest
    // band's initial period stress the same relative query in each prompt.
    let distractor_lags = if let Some(distractor) = distractor {
        if !(1..context).contains(&distractor) || distractor == lag {
            return Err(
                "expected a distractor lag distinct from the target within the context".into(),
            );
        }
        vec![distractor]
    } else {
        [lag - 1, lag + 1, lag + 6, lag + 12, lag + 18]
            .into_iter()
            .filter(|position| (1..context).contains(position))
            .collect()
    };
    let mut rng = Random::words(&[seed, VALIDATION_STREAM]);
    let mut validation = Vec::new();
    let mut test = Vec::new();
    for &distractor_lag in &distractor_lags {
        validation
            .extend((0..VALIDATION_PAIRS_PER_LAG).map(|_| Pair::sample(&mut rng, distractor_lag)));
        for target in 0..VALUES {
            for distractor in target + 1..VALUES {
                test.push(Pair {
                    target,
                    distractor,
                    distractor_lag,
                });
            }
        }
    }
    let experiment = Experiment {
        shape: shape(context, 1, DEFAULT_MIDDLE_PASSES),
        layout: Layout {
            target_lag: lag,
            context,
            teach_relays: false,
            binary: false,
        },
        distractor_lags,
        visibility: None,
        training_pairs: Vec::new(),
        validation,
        test,
    };
    compare(seed, steps, directory, &experiment)
}

pub fn run_relay(
    seed: u32,
    steps: u32,
    directory: &Path,
    layers: usize,
    passes: usize,
    binary: bool,
) -> Result<()> {
    if steps == 0 || layers == 0 || passes == 0 {
        return Err("expected positive updates, layers and middle passes".into());
    }
    let query = 2 * RELAY_HOPS;
    let context = query + 1;
    let layout = Layout {
        target_lag: query - 1,
        context,
        teach_relays: true,
        binary,
    };
    let mut visible = vec![vec![0], vec![1]];
    visible.extend((2..query).map(|row| vec![row - 2, row]));
    visible.push(vec![query - 2, query - 1, query]);
    let (mut training_pairs, mut validation, mut test) = (Vec::new(), Vec::new(), Vec::new());
    for target in 0..VALUES {
        for distractor in target + 1..VALUES {
            let pair = Pair {
                target,
                distractor,
                distractor_lag: query,
            };
            if binary {
                if layout.answer(target) != layout.answer(distractor) {
                    match (target + distractor) % (VALUES / 2) {
                        4 | 5 => validation.push(pair),
                        6 | 7 => test.push(pair),
                        _ => training_pairs.push(pair),
                    }
                }
            } else {
                let gap = distractor - target;
                match gap.min(VALUES - gap) {
                    3 => validation.push(pair),
                    4 | 8 => test.push(pair),
                    _ => training_pairs.push(pair),
                }
            }
        }
    }
    let mut shape = shape(context, layers, passes);
    if binary {
        shape.vocab += 2;
    }
    let experiment = Experiment {
        shape,
        layout,
        distractor_lags: vec![query],
        visibility: Some(visible),
        training_pairs,
        validation,
        test,
    };
    compare(seed, steps, directory, &experiment)
}

fn compare(seed: u32, steps: u32, directory: &Path, experiment: &Experiment) -> Result<()> {
    let shape = experiment.shape;
    let layout = experiment.layout;
    fs::create_dir(directory)?;
    let mut curve = BufWriter::new(fs::File::create(directory.join("validation.csv"))?);
    writeln!(
        curve,
        "position,step,pairs,both_correct,correct,predictions_differ"
    )?;
    let mut variants = Vec::new();
    for (position, name) in [
        (Position::NoPe, "nope"),
        (Position::Rope, "rope"),
        (Position::LeRope, "lerope"),
    ] {
        let mut engine =
            Engine::with_visibility(shape, seed, position, experiment.visibility.as_deref())?;
        let mut rng = Random::words(&[seed, TRAIN_STREAM]);
        let mut batch = Batch::default();
        let mut first_perfect = None;
        let mut last_imperfect = None;
        for step in 0..=steps {
            if step > 0 {
                let pairs: [Pair; BATCH / 2] = std::array::from_fn(|_| {
                    if experiment.training_pairs.is_empty() {
                        let chosen = rng.below(experiment.distractor_lags.len() as u32) as usize;
                        Pair::sample(&mut rng, experiment.distractor_lags[chosen])
                    } else {
                        let chosen = rng.below(experiment.training_pairs.len() as u32) as usize;
                        experiment.training_pairs[chosen]
                    }
                });
                batch.pack(&pairs, layout);
                engine.update(
                    &batch.tokens,
                    &batch.labels,
                    BATCH,
                    layout.context,
                    step,
                    steps,
                )?;
            }
            if step.is_multiple_of(SCORE_EVERY) || step == steps {
                let result = score(&mut engine, &experiment.validation, layout)?;
                if result.both_correct == result.pairs {
                    first_perfect.get_or_insert(step);
                } else {
                    last_imperfect = Some(step);
                }
                writeln!(
                    curve,
                    "{name},{step},{},{},{},{}",
                    result.pairs, result.both_correct, result.correct, result.predictions_differ
                )?;
                curve.flush()?;
            }
        }
        let result = score(&mut engine, &experiment.test, layout)?;
        let mut variant = json!({
            "position": name, "gpu": engine.gpu(), "pairs": result.pairs, "both_correct": result.both_correct,
            "correct": result.correct, "predictions_differ": result.predictions_differ,
            "first_perfect_validation": first_perfect, "last_imperfect_validation": last_imperfect,
            "log_frequency_offsets": engine.log_frequencies()?,
        });
        if layout.teach_relays && shape.layers >= 3 && shape.middle_passes > 1 {
            engine.set_middle_passes(1)?;
            let shallow = score(&mut engine, &experiment.test, layout)?;
            variant["one_pass"] = json!({
                "pairs": shallow.pairs, "both_correct": shallow.both_correct,
                "predictions_differ": shallow.predictions_differ,
            });
        }
        println!("{variant}");
        variants.push(variant);
    }
    let record = json!({
        "benchmark": if layout.teach_relays { "position-relay-v1" } else { "position-read-pair-v1" },
        "seed": seed, "steps": steps, "context": layout.context, "width": shape.width,
        "layers": shape.layers, "middle_passes": shape.middle_passes, "applications": shape.depth(),
        "batch": BATCH, "target_lag": layout.target_lag, "distractor_lags": experiment.distractor_lags,
        "visibility": experiment.visibility, "training_pairs": experiment.training_pairs.len(),
        "binary_labels": layout.binary,
        "validation_every": SCORE_EVERY,
        "optimizer": "adamw-wsd", "peak_lr": crate::training::PEAK_RATE, "variants": variants,
    });
    fs::write(
        directory.join("result.json"),
        serde_json::to_vec_pretty(&record)?,
    )?;
    Ok(())
}
