//! Train-short, test-long retrieval with the inference recipe in LeRoPE §7 and Appendix D.2.
use crate::{
    Result,
    engine::{Engine, Position, Shape, Yarn},
    random::Random,
};
use serde_json::{Value, json};
use std::{fs, num::NonZeroUsize, path::Path};

const FILLERS: u32 = 4;
const SYMBOLS: u32 = 16;
const QUERY: u32 = FILLERS + SYMBOLS;
const BATCH: usize = 16;
const EXTENSIONS: [usize; 5] = [1, 2, 4, 8, 16];
const TEST_REPEATS: usize = 4;

fn pairs(residues: std::ops::Range<u32>) -> Vec<[u32; 2]> {
    (0..SYMBOLS)
        .flat_map(|a| (a + 1..SYMBOLS).map(move |b| [a, b]))
        .filter(|[a, b]| residues.contains(&((a + b) % 8)))
        .map(|[a, b]| [FILLERS + a, FILLERS + b])
        .collect()
}

#[derive(Default)]
struct Prompts {
    tokens: Vec<u32>,
    labels: Vec<u32>,
}

impl Prompts {
    fn clear(&mut self) {
        self.tokens.clear();
        self.labels.clear();
    }

    fn append(&mut self, fillers: &[u32], [target, distractor]: [u32; 2]) {
        let start = self.tokens.len();
        let length = fillers.len();
        self.tokens.extend_from_slice(fillers);
        self.tokens[start + length / 4 - 1] = target;
        self.tokens[start + 3 * length / 4 - 1] = distractor;
        self.tokens[start + length - 1] = QUERY;
        self.labels.resize(start + length - 1, u32::MAX);
        self.labels.push(target);
    }
}

fn evaluate(
    engine: &mut Engine,
    seed: u32,
    length: usize,
    yarn: Option<Yarn>,
    pairs: &[[u32; 2]],
) -> Result<Value> {
    let mut random = Random::words(&[seed, 0x54455354, length as u32]);
    let mut correct = 0;
    let mut both_correct = 0;
    let mut loss = 0.0;
    let mut prompts = Prompts::default();
    let mut fillers = vec![0; length];
    for _ in 0..TEST_REPEATS {
        for chunk in pairs.chunks(BATCH / 2) {
            prompts.clear();
            for &[a, b] in chunk {
                fillers.fill_with(|| random.below(FILLERS));
                prompts.append(&fillers, [a, b]);
                prompts.append(&fillers, [b, a]);
            }
            let batch = chunk.len() * 2;
            if let Some(yarn) = yarn {
                engine.forward_yarn(&prompts.tokens, &prompts.labels, batch, length, yarn)?;
            } else {
                engine.forward(&prompts.tokens, &prompts.labels, batch, length)?;
            }
            let rows = batch * length;
            let predicted = engine.predictions.part(..rows).unwrap().read()?;
            let losses = engine.losses(rows)?;
            for row in (length - 1..rows).step_by(2 * length) {
                let a = predicted[row] == prompts.labels[row];
                let b = predicted[row + length] == prompts.labels[row + length];
                correct += usize::from(a) + usize::from(b);
                both_correct += usize::from(a && b);
                loss += f64::from(losses[row]) + f64::from(losses[row + length]);
            }
        }
    }
    let count = pairs.len() * TEST_REPEATS;
    if !loss.is_finite() {
        return Err(format!("nonfinite retrieval loss at context {length}").into());
    }
    Ok(json!({
        "both_correct": both_correct, "pairs": count, "correct": correct,
        "prompts": 2 * count, "mean_nll": loss / (2 * count) as f64,
    }))
}

pub fn run(seed: u32, steps: u32, train_length: NonZeroUsize, out: &Path) -> Result<()> {
    run_configured(seed, steps, train_length, out, None)
}

struct MilliArm {
    name: String,
    layers: usize,
    position: Position,
    qk_norm: bool,
    ssmax: bool,
}

pub fn run_milli(
    seed: u32,
    steps: u32,
    train_length: NonZeroUsize,
    out: &Path,
    arm: &str,
    layers: usize,
) -> Result<()> {
    let (position, qk_norm, ssmax) = match arm {
        "full" => (Position::LeRope, true, true),
        "no-qk-norm" => (Position::LeRope, false, true),
        "softmax" => (Position::LeRope, true, false),
        "rope" => (Position::Rope, true, true),
        _ => return Err("expected full, no-qk-norm, softmax or rope".into()),
    };
    run_configured(
        seed,
        steps,
        train_length,
        out,
        Some(MilliArm {
            name: arm.into(),
            layers,
            position,
            qk_norm,
            ssmax,
        }),
    )
}

fn run_configured(
    seed: u32,
    steps: u32,
    train_length: NonZeroUsize,
    out: &Path,
    milli: Option<MilliArm>,
) -> Result<()> {
    let length = train_length.get();
    if steps == 0 || length < 8 || !length.is_multiple_of(4) {
        return Err(
            "expected positive updates and a training context divisible by four and at least eight"
                .into(),
        );
    }
    let max_length = length
        .checked_mul(EXTENSIONS[4])
        .ok_or("context length overflow")?;
    let shape = Shape {
        vocab: QUERY as usize + 1,
        width: 32,
        heads: 1,
        layers: milli.as_ref().map_or(1, |arm| arm.layers),
        max_batch: BATCH,
        max_length,
        ffn_width: None,
        middle_passes: if milli.is_some() {
            crate::engine::DEFAULT_MIDDLE_PASSES
        } else {
            1
        },
    };
    let training = pairs(0..5);
    let validation = pairs(5..6);
    let test = pairs(6..8);
    let mut engine = if let Some(arm) = &milli {
        Engine::milli(shape, seed, arm.position, None, arm.qk_norm, arm.ssmax)?
    } else {
        Engine::with_position(shape, seed, Position::LeRope)?
    };
    fs::create_dir(out)?;
    let mut random = Random::words(&[seed, 0x54524149]);
    let mut prompts = Prompts::default();
    let mut fillers = vec![0; length];
    let mut loss_sum = 0.0;
    let mut window = 0;
    let mut validation_curve = Vec::new();
    for step in 1..=steps {
        prompts.clear();
        for _ in 0..BATCH / 2 {
            let [a, b] = training[random.below(training.len() as u32) as usize];
            fillers.fill_with(|| random.below(FILLERS));
            prompts.append(&fillers, [a, b]);
            prompts.append(&fillers, [b, a]);
        }
        loss_sum += engine.update(&prompts.tokens, &prompts.labels, BATCH, length, step, steps)?;
        window += 1;
        if step.is_multiple_of(250) || step == steps {
            let score = evaluate(&mut engine, seed, length, None, &validation)?;
            let row = json!({"step": step, "train_nll": loss_sum / f64::from(window), "validation": score});
            eprintln!("{row}");
            validation_curve.push(row);
            loss_sum = 0.0;
            window = 0;
        }
    }
    let yarn = |temperature_coefficient| {
        Some(Yarn {
            training_length: train_length,
            temperature_coefficient,
        })
    };
    let mut results = Vec::new();
    for extension in EXTENSIONS {
        let length = extension * length;
        let naive = evaluate(&mut engine, seed, length, None, &test)?;
        let ntk = evaluate(&mut engine, seed, length, yarn(0.0), &test)?;
        let yarn = evaluate(&mut engine, seed, length, yarn(0.1), &test)?;
        let result = json!({"context": length, "naive": naive, "ntk_by_parts": ntk, "yarn": yarn});
        eprintln!("{result}");
        results.push(result);
    }
    let record = json!({
        "gpu": engine.gpu(), "seed": seed, "steps": steps, "train_context": length,
        "head_width": shape.width, "training_pairs": training.len(), "validation_pairs": validation.len(),
        "layers": shape.layers, "middle_passes": shape.middle_passes, "executed_layers": shape.depth(),
        "arm": milli.as_ref().map(|arm| &arm.name),
        "qk_norm": milli.as_ref().is_none_or(|arm| arm.qk_norm),
        "ssmax": milli.as_ref().is_none_or(|arm| arm.ssmax),
        "validation": validation_curve,
        "test_symbol_pairs": test.len(), "temperature_coefficient": 0.1,
        "log_frequency_offsets": engine.log_frequencies()?, "test": results,
    });
    fs::write(out.join("result.json"), serde_json::to_vec_pretty(&record)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn held_out_pairs_and_relative_lags_are_preserved() {
        let splits = [pairs(0..5), pairs(5..6), pairs(6..8)];
        assert_eq!(splits.each_ref().map(Vec::len), [74, 16, 30]);
        let all = splits.iter().flatten().copied().collect::<BTreeSet<_>>();
        assert_eq!(all.len(), 120);
        for split in &splits {
            let symbols = split.iter().flatten().copied().collect::<BTreeSet<_>>();
            assert_eq!(symbols.len() as u32, SYMBOLS);
        }
        let [a, b] = splits[2][0];
        let mut prompts = Prompts::default();
        for length in [8, 32] {
            prompts.clear();
            prompts.append(&vec![0; length], [a, b]);
            prompts.append(&vec![0; length], [b, a]);
            for (row, [target, distractor]) in [[a, b], [b, a]].into_iter().enumerate() {
                let end = (row + 1) * length - 1;
                assert_eq!(prompts.tokens[end - 3 * length / 4], target);
                assert_eq!(prompts.tokens[end - length / 4], distractor);
                assert_eq!(prompts.labels[end], target);
            }
        }
    }
}
