//! Controlled load tests for the two attention gains, with fixed weights.
use super::{Engine, Position, Result, Shape, Yarn};
use crate::random::Random;
use serde_json::{Value, json};
use std::{fs, num::NonZeroUsize, path::Path};

const WIDTH: usize = 32;
const BATCH: usize = 16;
const PAIRS: usize = 64;
const SHORT: usize = 8;
const LONG: usize = 128;
const QUERY: u32 = 4;
const ANSWER: u32 = 5;
const NEUTRAL: u32 = 7;
const READOUT: usize = 8;

#[derive(Clone, Copy)]
enum Probe {
    LargeKey,
    RepeatedKeys,
}

fn load_weights(engine: &mut Engine, probe: Probe, ssmax: bool) -> Result<()> {
    let mut weights = vec![0.0; engine.weights()?.len()];
    let p = engine.blocks[0];
    let width = engine.config.width;
    for i in [0, 1, 2, 3, 4, 7] {
        weights[i * width + i] = 1.0;
    }
    weights[ANSWER as usize * width + READOUT] = -1.0;
    weights[(ANSWER as usize + 1) * width + READOUT] = 1.0;

    // Use two slow bands, so the Q/K score gap is nearly constant across positions.
    let slow = width / 2 - 1;
    let cross = slow - 1;
    let stride = 3 * width;
    weights[QUERY as usize * stride + p.qkv + slow] = 1.0;
    let (target, other) = match probe {
        Probe::LargeKey => ([1.0, 0.0], [4.0, 8.0]),
        Probe::RepeatedKeys => {
            let cosine = 1.2 / (width as f32).sqrt();
            ([cosine, (1.0 - cosine * cosine).sqrt()], [0.0, 1.0])
        }
    };
    for row in 0..4 {
        let key = if row < 2 { target } else { other };
        weights[row * stride + p.qkv + width + slow] = key[0];
        weights[row * stride + p.qkv + width + cross] = key[1];
        weights[row * stride + p.qkv + 2 * width + READOUT] = if row % 2 == 0 { -1.0 } else { 1.0 };
    }
    weights[p.output + READOUT * width + READOUT] = 64.0;
    // Match the SSMax score scale at eight visible keys.
    weights[p.score_scales] = if ssmax { 1.0 } else { (SHORT as f32).ln() };
    engine.restore(&weights)
}

fn evaluate(engine: &mut Engine, seed: u32, probe: Probe, length: usize) -> Result<Value> {
    let mut rng = Random::words(&[seed, length as u32, 0x50524f42]);
    let mut tokens = vec![0; BATCH * length];
    let mut labels = vec![u32::MAX; BATCH * length];
    let mut both = 0;
    let mut correct = 0;
    let yarn = Yarn {
        training_length: NonZeroUsize::new(SHORT).unwrap(),
        temperature_coefficient: 0.1,
    };
    for _ in 0..PAIRS / (BATCH / 2) {
        for pair in 0..BATCH / 2 {
            let target = rng.below((length - 1) as u32) as usize;
            let other = rng.below((length - 2) as u32) as usize;
            let other = other + usize::from(other >= target);
            for sign in 0..2 {
                let row = (2 * pair + sign) * length;
                let bad = 3 - sign as u32;
                let filler = match probe {
                    Probe::LargeKey => NEUTRAL,
                    Probe::RepeatedKeys => bad,
                };
                tokens[row..row + length].fill(filler);
                tokens[row + target] = sign as u32;
                tokens[row + other] = bad;
                tokens[row + length - 1] = QUERY;
                labels[row + length - 1] = ANSWER + sign as u32;
            }
        }
        engine.forward_yarn(&tokens, &labels, BATCH, length, yarn)?;
        let prediction = engine.predictions.part(..tokens.len()).unwrap().read()?;
        for p in 0..BATCH / 2 {
            let index = (2 * p + 1) * length - 1;
            let a = prediction[index] == labels[index];
            let b = prediction[index + length] == labels[index + length];
            correct += usize::from(a) + usize::from(b);
            both += usize::from(a && b);
        }
    }
    Ok(json!({"context": length, "pairs": PAIRS, "both_correct": both, "correct": correct}))
}

pub fn run(seed: u32, out: &Path) -> Result<()> {
    let shape = Shape {
        vocab: 8,
        width: WIDTH,
        heads: 1,
        layers: 1,
        max_batch: BATCH,
        max_length: LONG,
        ffn_width: None,
        middle_passes: 1,
    };
    fs::create_dir(out)?;
    let mut scores = serde_json::Map::new();
    for (name, probe, qk_norm, ssmax, extents) in [
        ("qk-norm", Probe::LargeKey, true, true, &[SHORT][..]),
        ("raw-qk", Probe::LargeKey, false, true, &[SHORT][..]),
        ("ssmax", Probe::RepeatedKeys, true, true, &[SHORT, LONG][..]),
        (
            "matched-softmax",
            Probe::RepeatedKeys,
            true,
            false,
            &[SHORT, LONG][..],
        ),
    ] {
        let mut engine = Engine::milli(shape, seed, Position::LeRope, None, qk_norm, ssmax)?;
        load_weights(&mut engine, probe, ssmax)?;
        let result: Vec<_> = extents
            .iter()
            .map(|&length| evaluate(&mut engine, seed, probe, length))
            .collect::<Result<_>>()?;
        scores.insert(name.into(), json!(result));
    }
    let record =
        json!({"benchmark": "capri-milli-attention-probes-v1", "seed": seed, "scores": scores});
    fs::write(out.join("result.json"), serde_json::to_vec_pretty(&record)?)?;
    println!("{record}");
    Ok(())
}
