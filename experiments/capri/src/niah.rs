//! Token-level adaptation of the multi-key retrieval sweep in arXiv:2607.10134, §5.2.
use crate::{
    Result,
    engine::{Engine, Position, Shape},
    random::Random,
};
use serde_json::{Value, json};
use std::{fs, path::Path};

const KEYS: [usize; 5] = [2, 4, 8, 16, 32];
const DEPTHS: usize = 11;
const PER_CELL: usize = 32;
const BATCH: usize = 8;
const FILLERS: u32 = 31;
const QUERY: u32 = FILLERS;
const KEY_START: u32 = QUERY + 1;
const BANK: usize = 64;
const VALUE_START: u32 = KEY_START + BANK as u32;
const VOCAB: usize = VALUE_START as usize + BANK;
const MASK: u32 = u32::MAX;

#[derive(Default)]
struct Examples {
    tokens: Vec<u32>,
    labels: Vec<u32>,
}

impl Examples {
    fn clear(&mut self) {
        self.tokens.clear();
        self.labels.clear();
    }

    fn append(&mut self, length: usize, keys: usize, needle: usize, rng: &mut Random) {
        // Reserve the last two tokens for the query and use nonoverlapping
        // two-token slots so the needle can go at either edge of the haystack.
        let slots = length / 2 - 1;
        let distractors = rng.sample(slots - 1, keys - 1);
        let positions = std::iter::once(needle).chain(
            distractors
                .into_iter()
                .map(|slot| slot + usize::from(slot >= needle)),
        );
        let addresses = rng.sample(BANK, keys);
        let values = rng.sample(BANK, keys);
        let start = self.tokens.len();
        self.tokens
            .extend((0..length - 2).map(|_| rng.below(FILLERS)));
        for (pair, slot) in positions.enumerate() {
            self.tokens[start + 2 * slot] = KEY_START + addresses[pair] as u32;
            self.tokens[start + 2 * slot + 1] = VALUE_START + values[pair] as u32;
        }
        self.tokens.extend([QUERY, KEY_START + addresses[0] as u32]);
        self.labels.resize(start + length - 1, MASK);
        self.labels.push(VALUE_START + values[0] as u32);
    }
}

fn shape(length: usize) -> Shape {
    Shape {
        vocab: VOCAB,
        width: 64,
        heads: 2,
        hidden: 256,
        layers: 3,
        max_batch: BATCH,
        max_length: length,
    }
}

fn evaluate(engine: &mut Engine, seed: u32) -> Result<Vec<Value>> {
    let length = engine.config.max_length;
    let mut rng = Random::words(&[seed, 0x4556414c]);
    let mut groups = Vec::new();
    let mut examples = Examples::default();
    for keys in KEYS {
        let mut depths = Vec::new();
        let mut total_correct = 0;
        for depth in 0..DEPTHS {
            let mut correct = 0;
            let mut loss = 0.0;
            let needle = grid_slot(length, depth);
            for start in (0..PER_CELL).step_by(BATCH) {
                let batch = BATCH.min(PER_CELL - start);
                examples.clear();
                for _ in 0..batch {
                    examples.append(length, keys, needle, &mut rng);
                }
                engine.forward(&examples.tokens, &examples.labels, batch, length)?;
                let rows = batch * length;
                let predictions = engine.predictions.part(..rows).unwrap().read()?;
                let losses = engine.losses(rows)?;
                for row in (length - 1..rows).step_by(length) {
                    correct += usize::from(predictions[row] == examples.labels[row]);
                    loss += f64::from(losses[row]);
                }
            }
            if !loss.is_finite() {
                return Err(
                    format!("nonfinite evaluation loss at {keys} keys, depth {depth}/10").into(),
                );
            }
            total_correct += correct;
            depths.push(json!({
                "depth": depth as f64 / 10.0, "correct": correct, "examples": PER_CELL,
                "mean_nll": loss / PER_CELL as f64,
            }));
        }
        let count = DEPTHS * PER_CELL;
        groups.push(json!({
            "keys": keys, "correct": total_correct, "examples": count,
            "accuracy": total_correct as f64 / count as f64, "depths": depths,
        }));
    }
    Ok(groups)
}

fn grid_slot(length: usize, depth: usize) -> usize {
    let last_slot = length / 2 - 2;
    (last_slot * depth + (DEPTHS - 1) / 2) / (DEPTHS - 1)
}

fn train_variant(
    position: Position,
    name: &str,
    seed: u32,
    steps: u32,
    shape: Shape,
) -> Result<Value> {
    let mut engine = Engine::with_position(shape, seed, position)?;
    let mut random = Random::words(&[seed, 0x54524149]);
    let mut examples = Examples::default();
    let mut window_loss = 0.0;
    let mut window_steps = 0;
    for step in 1..=steps {
        examples.clear();
        for _ in 0..BATCH {
            let keys = KEYS[random.below(KEYS.len() as u32) as usize];
            // With uniform target placement, the locations of pairs alone
            // carry no information about which key will be queried.
            let slots = shape.max_length / 2 - 1;
            let needle = random.below(slots as u32) as usize;
            examples.append(shape.max_length, keys, needle, &mut random);
        }
        window_loss += engine.update(
            &examples.tokens,
            &examples.labels,
            BATCH,
            shape.max_length,
            step,
        )?;
        window_steps += 1;
        if step.is_multiple_of(100) || step == steps {
            eprintln!(
                "{}",
                json!({
                    "position": name, "step": step,
                    "train_mean_nll": window_loss / f64::from(window_steps),
                })
            );
            window_loss = 0.0;
            window_steps = 0;
        }
    }
    Ok(json!({
        "position": name, "gpu": engine.gpu(), "evaluations": evaluate(&mut engine, seed)?,
        "log_frequency_offsets": engine.log_frequencies()?,
    }))
}

pub fn run(seed: u32, steps: u32, length: usize, out: &Path) -> Result<()> {
    if steps == 0 {
        return Err("expected at least one training update".into());
    }
    if !(2 * (KEYS[KEYS.len() - 1] + 1)..=2048).contains(&length) || !length.is_multiple_of(2) {
        return Err("expected an even context length in 66..=2048".into());
    }
    let shape = shape(length);
    fs::create_dir(out)?;
    let mut variants = Vec::new();
    for (position, name) in [
        (Position::Rope, "rope"),
        (Position::PartialRope, "p-rope"),
        (Position::LeRope, "lerope"),
    ] {
        variants.push(train_variant(position, name, seed, steps, shape)?);
    }
    let record = json!({
        "benchmark": "lerope-niah-v1", "seed": seed, "steps": steps, "context": length,
        "batch": BATCH, "width": shape.width, "heads": shape.heads,
        "training_needle_positions": "uniform_slots",
        "layers": shape.layers, "executed_layers": shape.depth(), "variants": variants,
    });
    fs::write(
        out.join("result.pending"),
        serde_json::to_vec_pretty(&record)?,
    )?;
    fs::rename(out.join("result.pending"), out.join("result.json"))?;
    for variant in &variants {
        let summary: Vec<_> = variant["evaluations"]
            .as_array()
            .unwrap()
            .iter()
            .map(|group| {
                format!(
                    "{} keys {}/{}",
                    group["keys"], group["correct"], group["examples"]
                )
            })
            .collect();
        println!(
            "{}  {}",
            variant["position"].as_str().unwrap(),
            summary.join(", ")
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn grid_has_one_unambiguous_needle_per_prompt() {
        let mut rng = Random::new(42);
        let mut examples = Examples::default();
        let length = 128;
        assert_eq!(grid_slot(length, 0), 0);
        assert_eq!(grid_slot(length, 10), length / 2 - 2);
        for keys in KEYS {
            for depth in 0..DEPTHS {
                examples.clear();
                examples.append(length, keys, grid_slot(length, depth), &mut rng);
                assert_eq!(examples.tokens.len(), length);
                assert_eq!(examples.labels.len(), length);
                let (query, gold) = (examples.tokens[length - 1], examples.labels[length - 1]);
                assert_eq!(examples.tokens[length - 2], QUERY);
                assert!(examples.labels[..length - 1].iter().all(|&id| id == MASK));
                let haystack = &examples.tokens[..length - 2];
                let pairs: Vec<_> = haystack
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .filter(|slot| slot[0] >= KEY_START)
                    .collect();
                assert_eq!(pairs.len(), keys);
                assert_eq!(
                    pairs
                        .iter()
                        .map(|slot| slot[0])
                        .collect::<HashSet<_>>()
                        .len(),
                    keys
                );
                assert_eq!(
                    pairs
                        .iter()
                        .map(|slot| slot[1])
                        .collect::<HashSet<_>>()
                        .len(),
                    keys
                );
                assert!(
                    pairs
                        .iter()
                        .all(|slot| slot[0] < VALUE_START && slot[1] >= VALUE_START)
                );
                let last_slot = haystack.len() / 2 - 1;
                let needle = 2 * ((last_slot * depth + 5) / 10);
                assert_eq!(&haystack[needle..needle + 2], &[query, gold]);
            }
        }
    }
}
