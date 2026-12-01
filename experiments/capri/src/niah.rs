//! Token-level adaptation of the multi-key retrieval sweep in arXiv:2607.10134, §5.2.
use crate::{
    Result,
    engine::{Engine, Position, SQUARE_FFN_BUILD, Shape},
    random::Random,
};
use serde_json::{Value, json};
use std::{
    fs,
    io::{BufWriter, Write},
    path::Path,
};

const KEYS: [usize; 5] = [2, 4, 8, 16, 32];
const LEROPE_KEYS: [usize; 2] = [2, 4];
const LEROPE_SCORE_EVERY: u32 = 500;
const LEROPE_VALIDATION_STREAM: u32 = 0x56414c32;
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
const MULTI_QUERY_SLOTS: usize = 8;
const MIDDLE_REPLAY: &str = "additive-v1";
const FFN: &str = "projected-relu-he";

#[derive(Clone, Copy)]
struct Queries {
    slots: usize,
    limit: usize,
}

const SINGLE: Queries = Queries { slots: 1, limit: 1 };
const MATCHED_SINGLE: Queries = Queries {
    slots: MULTI_QUERY_SLOTS,
    limit: 1,
};
const MULTIPLE: Queries = Queries {
    slots: MULTI_QUERY_SLOTS,
    limit: MULTI_QUERY_SLOTS,
};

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

    fn append(
        &mut self,
        length: usize,
        keys: usize,
        needle: usize,
        queries: Queries,
        rng: &mut Random,
    ) -> (u32, u32) {
        // Keep pairs and queries in nonoverlapping two-token slots.
        let slots = length / 2 - queries.slots;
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
        for pair in 1..keys.min(queries.limit) {
            let at = start + length - 2 * (pair + 1);
            self.tokens[at] = QUERY;
            self.tokens[at + 1] = KEY_START + addresses[pair] as u32;
            self.labels[at + 1] = VALUE_START + values[pair] as u32;
        }
        (
            KEY_START + addresses[1] as u32,
            VALUE_START + values[1] as u32,
        )
    }
}

fn shape(length: usize) -> Shape {
    Shape {
        vocab: VOCAB,
        width: 64,
        heads: 2,
        layers: 3,
        max_batch: BATCH,
        max_length: length,
        ffn_width: None,
        middle_passes: crate::engine::DEFAULT_MIDDLE_PASSES,
    }
}

fn evaluate(engine: &mut Engine, seed: u32, query_swap: bool) -> Result<Vec<Value>> {
    evaluate_grid(engine, seed, query_swap, &KEYS, None)
}

fn evaluate_grid(
    engine: &mut Engine,
    seed: u32,
    query_swap: bool,
    key_counts: &[usize],
    mut recorded_predictions: Option<&mut Vec<u32>>,
) -> Result<Vec<Value>> {
    let length = engine.config.max_length;
    let mut rng = Random::words(&[seed, 0x4556414c]);
    let mut groups = Vec::new();
    let mut examples = Examples::default();
    for &keys in key_counts {
        let mut depths = Vec::new();
        let mut total_correct = 0;
        let (mut changed, mut both_correct, mut alternate_correct) = (0, 0, 0);
        for depth in 0..DEPTHS {
            let mut correct = 0;
            let mut loss = 0.0;
            let needle = grid_slot(length, depth);
            for start in (0..PER_CELL).step_by(BATCH) {
                let batch = BATCH.min(PER_CELL - start);
                examples.clear();
                let mut alternatives = [(0, 0); BATCH];
                for alternate in &mut alternatives[..batch] {
                    *alternate = examples.append(length, keys, needle, SINGLE, &mut rng);
                }
                engine.forward(&examples.tokens, &examples.labels, batch, length)?;
                let rows = batch * length;
                let predictions = engine.predictions.part(..rows).unwrap().read()?;
                let losses = engine.losses(rows)?;
                if let Some(recorded) = recorded_predictions.as_deref_mut() {
                    recorded.extend(predictions[length - 1..].iter().step_by(length));
                }
                for row in (length - 1..rows).step_by(length) {
                    correct += usize::from(predictions[row] == examples.labels[row]);
                    loss += f64::from(losses[row]);
                }
                if query_swap {
                    let original_correct: Vec<_> = (length - 1..rows)
                        .step_by(length)
                        .map(|row| predictions[row] == examples.labels[row])
                        .collect();
                    for (row, &(key, value)) in
                        (length - 1..rows).step_by(length).zip(&alternatives)
                    {
                        examples.tokens[row] = key;
                        examples.labels[row] = value;
                    }
                    engine.forward(&examples.tokens, &examples.labels, batch, length)?;
                    let swapped = engine.predictions.part(..rows).unwrap().read()?;
                    for (row, original) in (length - 1..rows).step_by(length).zip(original_correct)
                    {
                        let correct = swapped[row] == examples.labels[row];
                        changed += usize::from(swapped[row] != predictions[row]);
                        both_correct += usize::from(original && correct);
                        alternate_correct += usize::from(correct);
                    }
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
        let mut group = json!({
            "keys": keys, "correct": total_correct, "examples": count,
            "accuracy": total_correct as f64 / count as f64, "depths": depths,
        });
        if query_swap {
            group["query_swap"] = json!({
                "changed": changed, "both_correct": both_correct, "alternate_correct": alternate_correct,
            });
        }
        groups.push(group);
    }
    Ok(groups)
}

fn grid_slot(length: usize, depth: usize) -> usize {
    let last_slot = length / 2 - 2;
    (last_slot * depth + (DEPTHS - 1) / 2) / (DEPTHS - 1)
}

fn train(
    engine: &mut Engine,
    progress: (&str, &str),
    seed: u32,
    steps: u32,
    queries: Queries,
) -> Result<u64> {
    train_with_monitor(engine, progress, seed, steps, queries, &KEYS, |_, _| Ok(()))
}

fn train_with_monitor(
    engine: &mut Engine,
    progress: (&str, &str),
    seed: u32,
    steps: u32,
    queries: Queries,
    key_counts: &[usize],
    mut observe: impl FnMut(&mut Engine, u32) -> Result<()>,
) -> Result<u64> {
    let (field, name) = progress;
    let length = engine.config.max_length;
    let slots = length / 2 - queries.slots;
    let mut random = Random::words(&[seed, 0x54524149]);
    let mut examples = Examples::default();
    let mut window_loss = 0.0;
    let mut window_steps = 0;
    let mut supervised = 0;
    for step in 1..=steps {
        examples.clear();
        for _ in 0..BATCH {
            let keys = key_counts[random.below(key_counts.len() as u32) as usize];
            // With uniform target placement, the locations of pairs alone
            // carry no information about which key will be queried.
            let needle = random.below(slots as u32) as usize;
            examples.append(length, keys, needle, queries, &mut random);
            supervised += keys.min(queries.limit) as u64;
        }
        window_loss += engine.update(
            &examples.tokens,
            &examples.labels,
            BATCH,
            length,
            step,
            steps,
        )?;
        window_steps += 1;
        if step.is_multiple_of(100) || step == steps {
            eprintln!(
                "{}",
                json!({
                    field: name, "step": step, "lr": crate::training::rate(step, steps),
                    "train_mean_nll": window_loss / f64::from(window_steps),
                })
            );
            window_loss = 0.0;
            window_steps = 0;
        }
        observe(engine, step)?;
    }
    Ok(supervised)
}

fn validate(steps: u32, length: usize, slots: usize) -> Result<()> {
    validate_grid(steps, length, slots, KEYS[KEYS.len() - 1])
}

fn validate_grid(steps: u32, length: usize, slots: usize, maximum_keys: usize) -> Result<()> {
    if steps == 0 {
        return Err("expected at least one training update".into());
    }
    let minimum = 2 * (maximum_keys + slots);
    if !(minimum..=2048).contains(&length) || !length.is_multiple_of(2) {
        return Err(format!("expected an even context length in {minimum}..=2048").into());
    }
    Ok(())
}

fn save_report(out: &Path, record: &Value) -> Result<()> {
    fs::write(
        out.join("result.pending"),
        serde_json::to_vec_pretty(record)?,
    )?;
    Ok(fs::rename(
        out.join("result.pending"),
        out.join("result.json"),
    )?)
}

pub fn run(seed: u32, steps: u32, length: usize, out: &Path) -> Result<()> {
    validate(steps, length, SINGLE.slots)?;
    let shape = shape(length);
    fs::create_dir(out)?;
    let mut variants = Vec::new();
    for (position, name) in [
        (Position::Rope, "rope"),
        (Position::PartialRope, "p-rope"),
        (Position::LeRope, "lerope"),
    ] {
        let mut engine = Engine::with_position(shape, seed, position)?;
        train(&mut engine, ("position", name), seed, steps, SINGLE)?;
        variants.push(json!({
            "position": name, "gpu": engine.gpu(), "evaluations": evaluate(&mut engine, seed, false)?,
            "log_frequency_offsets": engine.log_frequencies()?,
        }));
    }
    let record = json!({
        "benchmark": "lerope-niah-v1", "middle_replay": MIDDLE_REPLAY, "ffn": FFN,
        "optimizer": "adamw-wsd", "peak_lr": crate::training::PEAK_RATE,
        "seed": seed, "steps": steps, "context": length,
        "batch": BATCH, "width": shape.width, "heads": shape.heads,
        "training_needle_positions": "uniform_slots",
        "layers": shape.layers, "executed_layers": shape.depth(), "variants": variants,
    });
    save_report(out, &record)?;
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

pub fn run_query_ablation(seed: u32, steps: u32, length: usize, out: &Path) -> Result<()> {
    validate(steps, length, MULTI_QUERY_SLOTS)?;
    let shape = shape(length);
    fs::create_dir(out)?;
    let mut variants = Vec::new();
    for (name, queries) in [("single", MATCHED_SINGLE), ("multiple", MULTIPLE)] {
        let mut engine = Engine::with_position(shape, seed, Position::Rope)?;
        let supervised = train(&mut engine, ("training", name), seed, steps, queries)?;
        let weights: Vec<_> = engine
            .weights()?
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let mut evaluations = Vec::new();
        for passes in 1..=3 {
            engine.set_middle_passes(passes)?;
            let groups = evaluate(&mut engine, seed, false)?;
            let correct: u64 = groups
                .iter()
                .map(|group| group["correct"].as_u64().unwrap())
                .sum();
            let count = KEYS.len() * DEPTHS * PER_CELL;
            println!("{name}  {passes} passes  {correct}/{count}");
            evaluations.push(json!({
                "passes": passes, "correct": correct, "examples": count, "groups": groups,
            }));
        }
        let digest = arithmetic::hash(&weights);
        fs::write(out.join(format!("{name}.f32")), weights)?;
        variants.push(json!({
            "training": name, "max_queries": queries.limit, "supervised_targets": supervised,
            "gpu": engine.gpu(), "weights_sha256": digest, "evaluations": evaluations,
        }));
    }
    save_report(
        out,
        &json!({
            "benchmark": "niah-query-ablation-v1", "middle_replay": MIDDLE_REPLAY, "ffn": FFN,
            "optimizer": "adamw-wsd", "peak_lr": crate::training::PEAK_RATE, "position": "rope", "seed": seed,
            "steps": steps, "context": length, "batch": BATCH, "width": shape.width,
            "heads": shape.heads, "layers": shape.layers, "trained_passes": 3,
            "training_query_slots": MULTI_QUERY_SLOTS, "variants": variants,
        }),
    )
}

/// Compare learned and fixed rotary frequencies on the same multi-query batches.
pub fn run_lerope_pair(seed: u32, steps: u32, length: usize, out: &Path) -> Result<()> {
    validate_grid(
        steps,
        length,
        MULTIPLE.slots,
        LEROPE_KEYS[LEROPE_KEYS.len() - 1],
    )?;
    let shape = shape(length);
    fs::create_dir(out)?;
    let mut curve = BufWriter::new(fs::File::create(out.join("validation.csv"))?);
    writeln!(curve, "position,step,keys,correct,examples")?;
    let mut variants = Vec::new();
    for (position, name) in [(Position::Rope, "rope"), (Position::LeRope, "lerope")] {
        let mut engine = Engine::with_position(shape, seed, position)?;
        let mut observe = |engine: &mut Engine, step: u32| -> Result<()> {
            if step.is_multiple_of(LEROPE_SCORE_EVERY) || step == steps {
                let groups = evaluate_grid(
                    engine,
                    seed ^ LEROPE_VALIDATION_STREAM,
                    false,
                    &LEROPE_KEYS,
                    None,
                )?;
                for group in groups {
                    writeln!(
                        curve,
                        "{name},{step},{},{},{}",
                        group["keys"], group["correct"], group["examples"]
                    )?;
                }
                curve.flush()?;
            }
            Ok(())
        };
        observe(&mut engine, 0)?;
        let supervised = train_with_monitor(
            &mut engine,
            ("position", name),
            seed,
            steps,
            MULTIPLE,
            &LEROPE_KEYS,
            observe,
        )?;
        let offsets = engine.log_frequencies()?;
        let mut predictions = Vec::new();
        let scores = evaluate_grid(
            &mut engine,
            seed,
            true,
            &LEROPE_KEYS,
            Some(&mut predictions),
        )?;
        let mut weights = engine.weights()?;
        let checkpoint: Vec<_> = weights
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        fs::write(out.join(format!("{name}.f32")), &checkpoint)?;
        let mut variant = json!({
            "position": name, "gpu": engine.gpu(), "supervised_targets": supervised,
            "weights_sha256": arithmetic::hash(&checkpoint), "evaluations": scores,
            "log_frequency_offsets": offsets,
        });
        if position == Position::LeRope {
            weights[engine.frequency_offsets()].fill(0.0);
            engine.restore(&weights)?;
            let mut zeroed = Vec::new();
            let scores = evaluate_grid(&mut engine, seed, true, &LEROPE_KEYS, Some(&mut zeroed))?;
            let changed = predictions
                .iter()
                .zip(zeroed)
                .filter(|(a, b)| *a != b)
                .count();
            variant["zero_offsets"] =
                json!({"predictions_changed": changed, "evaluations": scores});
        }
        variants.push(variant);
    }
    save_report(
        out,
        &json!({
            "benchmark": "niah-lerope-pair-v1", "ffn": FFN, "middle_replay": MIDDLE_REPLAY,
            "optimizer": "adamw-wsd", "peak_lr": crate::training::PEAK_RATE,
            "seed": seed, "steps": steps, "context": length, "batch": BATCH, "width": shape.width,
            "heads": shape.heads, "layers": shape.layers, "executed_layers": shape.depth(),
            "training_query_slots": MULTIPLE.slots, "validation_every": LEROPE_SCORE_EVERY,
            "keys": LEROPE_KEYS, "variants": variants,
        }),
    )
}

pub fn run_position_comparison(seed: u32, steps: u32, length: usize, out: &Path) -> Result<()> {
    validate(steps, length, MULTI_QUERY_SLOTS)?;
    let shape = shape(length);
    fs::create_dir(out)?;
    let mut variants = Vec::new();
    for (position, name) in [
        (Position::LeRope, "lerope"),
        (Position::InklingBias, "inkling-relative-bias"),
    ] {
        let mut engine = Engine::with_position(shape, seed, position)?;
        let supervised = train(&mut engine, ("position", name), seed, steps, MULTIPLE)?;
        let groups = evaluate(&mut engine, seed, true)?;
        let correct: u64 = groups
            .iter()
            .map(|row| row["correct"].as_u64().unwrap())
            .sum();
        let both: u64 = groups
            .iter()
            .map(|row| row["query_swap"]["both_correct"].as_u64().unwrap())
            .sum();
        let count = KEYS.len() * DEPTHS * PER_CELL;
        println!("{name}  exact {correct}/{count}  both keys {both}/{count}");
        variants.push(json!({
            "position": name, "gpu": engine.gpu(), "parameters": engine.weights()?.len() -
                if position == Position::InklingBias { shape.width / shape.heads / 2 } else { 0 },
            "supervised_targets": supervised, "examples": count, "correct": correct,
            "both_correct": both, "groups": groups,
        }));
    }
    save_report(
        out,
        &json!({
            "benchmark": "niah-inkling-vs-lerope-v1", "ffn": FFN, "middle_replay": MIDDLE_REPLAY,
            "optimizer": "adamw-wsd", "peak_lr": crate::training::PEAK_RATE,
            "seed": seed, "steps": steps, "context": length, "batch": BATCH, "width": shape.width,
            "heads": shape.heads, "layers": shape.layers, "executed_layers": shape.depth(),
            "training_query_slots": MULTI_QUERY_SLOTS, "variants": variants,
        }),
    )
}

pub fn query_swap(out: &Path) -> Result<()> {
    let record: Value = serde_json::from_slice(&fs::read(out.join("result.json"))?)?;
    if record["benchmark"] != "niah-query-ablation-v1" || record["position"] != "rope" {
        return Err("expected a fixed-RoPE NIAH query ablation".into());
    }
    let seed = u32::try_from(record["seed"].as_u64().ok_or("missing seed")?)?;
    let steps = u32::try_from(record["steps"].as_u64().ok_or("missing step count")?)?;
    let length = usize::try_from(record["context"].as_u64().ok_or("missing context")?)?;
    validate(steps, length, MULTI_QUERY_SLOTS)?;
    if record.get("middle_replay").is_none() {
        return Err("replay this gated Capri NIAH checkpoint with build be286aa2".into());
    }
    if record["middle_replay"] != MIDDLE_REPLAY {
        return Err("NIAH checkpoint uses a different middle replay".into());
    }
    if record.get("ffn").is_none() {
        return Err("replay this expanded-FFN Capri NIAH checkpoint with build 7f938a90".into());
    }
    if record["ffn"] == "square-relu-he" {
        return Err(
            format!("replay this Capri NIAH checkpoint with build {SQUARE_FFN_BUILD}").into(),
        );
    }
    if record["ffn"] != FFN {
        return Err("NIAH checkpoint uses a different Capri FFN".into());
    }
    let mut engine = Engine::with_position(shape(length), seed, Position::Rope)?;
    let mut measured = Vec::new();
    let variants = record["variants"]
        .as_array()
        .ok_or("missing training variants")?;
    for name in ["single", "multiple"] {
        let variant = variants
            .iter()
            .find(|item| item["training"] == name)
            .ok_or("missing arm")?;
        let saved = variant["evaluations"]
            .as_array()
            .and_then(|scores| scores.iter().find(|score| score["passes"] == 3))
            .ok_or("missing original three-pass evaluation")?;
        let bytes = fs::read(out.join(format!("{name}.f32")))?;
        let (words, tail) = bytes.as_chunks::<4>();
        if !tail.is_empty() || variant["weights_sha256"] != arithmetic::hash(&bytes) {
            return Err("invalid NIAH checkpoint weights".into());
        }
        let weights: Vec<_> = words.iter().copied().map(f32::from_le_bytes).collect();
        engine.restore(&weights)?;
        let groups = evaluate(&mut engine, seed, true)?;
        let original: Vec<_> = groups
            .iter()
            .cloned()
            .map(|mut group| {
                group.as_object_mut().unwrap().remove("query_swap");
                group
            })
            .collect();
        if saved["groups"] != json!(original) {
            return Err(format!("replayed scores differ for {name}").into());
        }
        measured.push(json!({
            "training": name, "weights_sha256": variant["weights_sha256"], "groups": groups,
        }));
    }
    println!(
        "{}",
        json!({
            "benchmark": "niah-query-swap-v1", "middle_replay": MIDDLE_REPLAY, "ffn": FFN,
            "seed": seed, "steps": steps, "context": length,
            "passes": 3, "variants": measured,
        })
    );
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
                let (alternate_key, alternate_value) =
                    examples.append(length, keys, grid_slot(length, depth), SINGLE, &mut rng);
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
                assert_ne!(alternate_key, query);
                assert_ne!(alternate_value, gold);
                assert!(
                    haystack
                        .as_chunks::<2>()
                        .0
                        .contains(&[alternate_key, alternate_value])
                );
            }
        }
    }

    #[test]
    fn paired_training_examples_share_the_haystack_and_gold_query() {
        let length = 128;
        let tail = length - 2 * MULTI_QUERY_SLOTS;
        let mut single_rng = Random::new(44);
        let mut multi_rng = Random::new(44);
        for keys in KEYS {
            let mut single = Examples::default();
            let mut multiple = Examples::default();
            single.append(length, keys, 17, MATCHED_SINGLE, &mut single_rng);
            multiple.append(length, keys, 17, MULTIPLE, &mut multi_rng);
            assert_eq!(single.tokens[..tail], multiple.tokens[..tail]);
            assert_eq!(single.tokens[length - 2..], multiple.tokens[length - 2..]);
            assert_eq!(single.labels[length - 1], multiple.labels[length - 1]);
            assert!(single.labels[..length - 1].iter().all(|&id| id == MASK));
            assert!(multiple.labels[..tail].iter().all(|&id| id == MASK));
            assert!(multiple.tokens[tail..].iter().all(|&id| id < VALUE_START));
            let mut queried = HashSet::new();
            for (slot, labels) in multiple.tokens[tail..]
                .as_chunks::<2>()
                .0
                .iter()
                .zip(multiple.labels[tail..].as_chunks::<2>().0)
            {
                assert_eq!(labels[0], MASK);
                if slot[0] == QUERY {
                    assert!(queried.insert(slot[1]));
                    assert!(
                        multiple.tokens[..tail]
                            .as_chunks::<2>()
                            .0
                            .contains(&[slot[1], labels[1]])
                    );
                } else {
                    assert_eq!(labels[1], MASK);
                }
            }
            assert_eq!(queried.len(), keys.min(MULTI_QUERY_SLOTS));
        }
    }
}
