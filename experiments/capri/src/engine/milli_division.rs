//! Factorial ablation of the three residual RMSNorm sites in Capri-Milli attention.
use super::{Engine, Result, RotaryContext, Shape};
use crate::random::Random;
use serde_json::json;
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
    time::Instant,
};

const MODULUS: u32 = 97;
const BATCH: usize = 512;
const LENGTH: usize = 2;
type Example = [u32; 3];

fn split(seed: u32) -> (Vec<Example>, Vec<Example>) {
    let mut data: Vec<_> = (1..MODULUS)
        .flat_map(|b| (0..MODULUS).map(move |q| [(b * q) % MODULUS, b, q]))
        .collect();
    Random::words(&[seed, 0x73706c69]).shuffle(&mut data);
    let held_out = data.split_off(data.len() / 2);
    (data, held_out)
}

#[derive(Default)]
struct Batch {
    tokens: Vec<u32>,
    labels: Vec<u32>,
}

impl Batch {
    fn pack(&mut self, examples: impl IntoIterator<Item = Example>) {
        self.tokens.clear();
        self.labels.clear();
        for [a, b, q] in examples {
            self.tokens.extend([a, b]);
            self.labels.extend([u32::MAX, q]);
        }
    }

    fn size(&self) -> usize {
        self.tokens.len() / LENGTH
    }
}

fn evaluate(engine: &mut Engine, held_out: &[Example]) -> Result<(usize, f64)> {
    let mut pack = Batch::default();
    let mut correct = 0;
    let mut loss = 0.0;
    for batch in held_out.chunks(BATCH) {
        pack.pack(batch.iter().copied());
        engine.forward(&pack.tokens, &pack.labels, pack.size(), LENGTH)?;
        let predictions = engine
            .predictions
            .part(..pack.tokens.len())
            .unwrap()
            .read()?;
        correct += predictions
            .chunks_exact(LENGTH)
            .zip(batch)
            .filter(|(prediction, row)| prediction[1] == row[2])
            .count();
        loss += engine
            .losses(pack.tokens.len())?
            .into_iter()
            .map(f64::from)
            .sum::<f64>();
    }
    Ok((correct, loss / held_out.len() as f64))
}

pub(crate) fn run(
    mask: u8,
    depth: usize,
    seed: u32,
    budget: u32,
    peak_rate: f32,
    out: &Path,
) -> Result<()> {
    if ![32, 64, 128].contains(&depth) || budget == 0 || !peak_rate.is_finite() || peak_rate <= 0.0
    {
        return Err("expected depth 32, 64 or 128 and a positive budget and learning rate".into());
    }
    let shape = Shape {
        vocab: MODULUS as usize,
        width: 32,
        heads: 1,
        layers: depth,
        max_batch: BATCH,
        max_length: LENGTH,
        ffn_width: None,
        middle_passes: 1,
    };
    let mut engine = Engine::milli_attention_norms(shape, seed, mask)?;
    let (train, held_out) = split(seed);
    let mut sampler = Random::words(&[seed, 0x62617463]);
    let mut order: Vec<_> = (0..train.len()).collect();
    let mut start = order.len();
    let mut pack = Batch::default();
    fs::create_dir(out)?;
    let mut curve = BufWriter::new(File::create(out.join("curve.csv"))?);
    writeln!(
        curve,
        "step,train_batch_loss,held_out_correct,held_out_loss,seconds"
    )?;
    let started = Instant::now();
    let mut best = 0;
    let mut last = 0;
    let mut first_perfect = None;
    let mut status = "budget";
    let mut steps = 0;
    for step in 0..=budget {
        let mut batch_loss = None;
        if step > 0 {
            if start == order.len() {
                sampler.shuffle(&mut order);
                start = 0;
            }
            let end = (start + BATCH).min(order.len());
            pack.pack(order[start..end].iter().map(|&i| train[i]));
            start = end;
            let batch = engine.forward_batch(
                &pack.tokens,
                &pack.labels,
                pack.size(),
                LENGTH,
                RotaryContext::<2>::Linear,
            )?;
            let loss = engine.mean_loss(&pack.labels)?;
            if !loss.is_finite() {
                steps = step;
                status = "nonfinite_train_loss";
                break;
            }
            batch_loss = Some(loss);
            engine.backward(batch)?;
            let rate = peak_rate * step.min(10) as f32 / 10.0;
            if !engine.adamw_with_profile::<true>(step, rate)? {
                steps = step;
                status = "nonfinite_frequency_gradient";
                break;
            }
        }
        steps = step;
        if step.is_multiple_of(10) || step == budget {
            let (correct, loss) = evaluate(&mut engine, &held_out)?;
            if !loss.is_finite() {
                status = "nonfinite_held_out_loss";
                break;
            }
            last = correct;
            best = best.max(correct);
            let batch_loss = batch_loss.map_or_else(String::new, |loss| loss.to_string());
            let seconds = started.elapsed().as_secs_f64();
            writeln!(curve, "{step},{batch_loss},{correct},{loss},{seconds:.3}")?;
            curve.flush()?;
            eprintln!(
                "mask {mask}, depth {depth}, seed {seed}, step {step}: {correct}/{} ({seconds:.1}s)",
                held_out.len()
            );
            if correct == held_out.len() {
                status = "perfect";
                first_perfect = Some(step);
                break;
            }
        }
    }
    let result = json!({
        "mask": mask, "depth": depth, "seed": seed, "budget": budget, "peak_rate": peak_rate,
        "status": status, "step": steps, "first_perfect": first_perfect,
        "best_correct": best, "last_correct": last, "held_out": held_out.len(),
        "seconds": started.elapsed().as_secs_f64(), "gpu": engine.gpu(),
    });
    fs::write(out.join("result.tmp"), serde_json::to_vec_pretty(&result)?)?;
    fs::rename(out.join("result.tmp"), out.join("result.json"))?;
    Ok(())
}
