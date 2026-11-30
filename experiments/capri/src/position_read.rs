//! Single-layer readout on prompts that exchange two distinct values.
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
const BATCH: usize = 32;
const SCORE_EVERY: u32 = 50;
const VALIDATION_PAIRS_PER_LAG: usize = 32;
const TRAIN_STREAM: u32 = 0x50525452;
const VALIDATION_STREAM: u32 = 0x5052564c;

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

impl Batch {
    fn pack(&mut self, pairs: &[Pair], target_lag: usize, context: usize) {
        self.tokens.clear();
        self.labels.clear();
        for pair in pairs {
            for (target, distractor) in [
                (pair.target, pair.distractor),
                (pair.distractor, pair.target),
            ] {
                let start = self.tokens.len();
                let query = start + context - 1;
                self.tokens.resize(start + context, FILLER);
                self.tokens[query] = QUERY;
                self.tokens[query - target_lag] = target;
                self.tokens[query - pair.distractor_lag] = distractor;
                self.labels.resize(query, u32::MAX);
                self.labels.push(target);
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

fn score(engine: &mut Engine, pairs: &[Pair], target_lag: usize) -> Result<Score> {
    let context = engine.config.max_length;
    let mut score = Score::default();
    let mut batch = Batch::default();
    for chunk in pairs.chunks(BATCH / 2) {
        batch.pack(chunk, target_lag, context);
        engine.forward(&batch.tokens, &batch.labels, 2 * chunk.len(), context)?;
        let predictions = engine
            .predictions
            .part(..batch.tokens.len())
            .unwrap()
            .read()?;
        for (i, pair) in chunk.iter().enumerate() {
            let a = predictions[(2 * i + 1) * context - 1];
            let b = predictions[(2 * i + 2) * context - 1];
            let a_correct = a == pair.target;
            let b_correct = b == pair.distractor;
            score.pairs += 1;
            score.both_correct += usize::from(a_correct && b_correct);
            score.correct += usize::from(a_correct) + usize::from(b_correct);
            score.predictions_differ += usize::from(a != b);
        }
    }
    Ok(score)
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
    let shape = Shape {
        vocab: QUERY as usize + 1,
        width: 32,
        heads: 1,
        layers: 1,
        max_batch: BATCH,
        max_length: context,
        ffn_width: None,
        middle_passes: DEFAULT_MIDDLE_PASSES,
    };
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
        let mut engine = Engine::with_position(shape, seed, position)?;
        let mut rng = Random::words(&[seed, TRAIN_STREAM]);
        let mut batch = Batch::default();
        let mut first_perfect = None;
        let mut last_imperfect = None;
        for step in 0..=steps {
            if step > 0 {
                let pairs: [Pair; BATCH / 2] = std::array::from_fn(|_| {
                    let chosen = rng.below(distractor_lags.len() as u32) as usize;
                    Pair::sample(&mut rng, distractor_lags[chosen])
                });
                batch.pack(&pairs, lag, context);
                engine.update(&batch.tokens, &batch.labels, BATCH, context, step, steps)?;
            }
            if step.is_multiple_of(SCORE_EVERY) || step == steps {
                let result = score(&mut engine, &validation, lag)?;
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
        let result = score(&mut engine, &test, lag)?;
        let variant = json!({
            "position": name, "gpu": engine.gpu(), "pairs": result.pairs, "both_correct": result.both_correct,
            "correct": result.correct, "predictions_differ": result.predictions_differ,
            "first_perfect_validation": first_perfect, "last_imperfect_validation": last_imperfect,
            "log_frequency_offsets": engine.log_frequencies()?,
        });
        println!("{variant}");
        variants.push(variant);
    }
    let record = json!({
        "benchmark": "position-read-pair-v1", "seed": seed, "steps": steps,
        "context": context, "width": shape.width, "layers": shape.layers, "batch": BATCH,
        "target_lag": lag, "distractor_lags": distractor_lags, "validation_every": SCORE_EVERY,
        "optimizer": "adamw-wsd", "peak_lr": crate::training::PEAK_RATE, "variants": variants,
    });
    fs::write(
        directory.join("result.json"),
        serde_json::to_vec_pretty(&record)?,
    )?;
    Ok(())
}
