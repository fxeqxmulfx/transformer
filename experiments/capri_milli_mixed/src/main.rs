//! Capri-Milli v2 on `q = (a / b + c) mod 97` in Kernite: can attention carry the quotient, a
//! product of Dirichlet characters, into the sum, a product of additive ones?
//!
//! `train WIDTH HEADS FFN LAYERS UPDATES SEED [RATE [DECAY [OUT.bin]]]` trains on a random half of
//! the table, minibatches of 512 windows drawn with replacement, AdamW of `capri_milli_v2` on its
//! WSD schedule (1% warmup, 10% cosine cooldown), peak rate 3 · 10⁻³ and decay 10⁻⁴ unless given.
//! Every 250 updates it scores the first 16,384 triples of each half; at the end, both halves.
//!
//! `launches N ELEMENTS` times a launch, direct and as a call of a `kernite-graph` graph;
//! `gemms N [SPLITS]` times the BF16 tensor-core products of `tensor.rs` on the shapes of a block.

mod attend;
mod data;
mod engine;
mod gpu;
mod launches;
mod model;
mod rows;
mod tensor;
#[cfg(test)]
mod tests;

use data::{BATCH, Batches, Row, Split};
use engine::{AdamW, Engine};
use kernite_cuda::Cuda;
use model::Shape;
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const EVERY: usize = 250;
const SAMPLE: usize = 16_384;

/// The rate of update `step` (from 1) of `updates` as a fraction of the peak, as in
/// `capri_milli_v2.py`: a linear warmup over the first 1% of the updates, then 1, then a cosine to
/// 0 over the last 10%, the last update included.
fn wsd(step: usize, updates: usize) -> f64 {
    let warmup = ((0.01 * updates as f64).round() as usize).max(1);
    let cooldown = updates - (0.10 * updates as f64).round() as usize;
    if step > cooldown {
        0.5 * (1.0 + (std::f64::consts::PI * (step - cooldown) as f64 / (updates - cooldown) as f64).cos())
    } else {
        (step as f64 / warmup as f64).min(1.0)
    }
}

/// `hits/n loss` of `rows`.
fn scored(engine: &mut Engine, rows: &[Row]) -> Result<String> {
    let (hits, loss) = engine.score(rows)?;
    Ok(format!("{hits}/{} {:.4}", rows.len(), loss / rows.len() as f64))
}

fn train(args: &[String]) -> Result<()> {
    let [width, heads, ffn, layers, updates, seed, rest @ ..] = args else {
        return Err("usage: train WIDTH HEADS FFN LAYERS UPDATES SEED [RATE [DECAY [OUT.bin]]]".into());
    };
    let shape =
        Shape { width: width.parse()?, heads: heads.parse()?, ffn: ffn.parse()?, layers: layers.parse()? }.check()?;
    let (updates, seed): (usize, u32) = (updates.parse()?, seed.parse()?);
    let rate: f64 = rest.first().map_or(Ok(3e-3), |r| r.parse())?;
    let decay: f64 = rest.get(1).map_or(Ok(1e-4), |r| r.parse())?;
    let adamw = AdamW { decay, beta1: 0.9, beta2: 0.98, epsilon: 1e-8 };
    let split = Split::new(seed);
    let mut batches = Batches::new(seed);
    let cuda = Cuda::new()?;
    let mut engine = Engine::new(&cuda, shape, &data::initial(seed, shape), BATCH)?;
    println!("# {shape:?}, {} weights, seed {seed}, {updates} updates, rate {rate}, decay {decay}", shape.parameters());
    println!("# update  train sample: right/of loss  held-out sample: right/of loss  seconds");
    let (train, heldout) = (&split.train[..SAMPLE], &split.heldout[..SAMPLE]);
    let start = Instant::now();
    for step in 0..=updates {
        if step > 0 {
            let batch = batches.draw(&split.train);
            engine.forward(&batch)?;
            engine.backward(BATCH)?;
            engine.update(adamw, rate * wsd(step, updates))?;
        }
        if step % EVERY == 0 || step == updates {
            let (a, b) = (scored(&mut engine, train)?, scored(&mut engine, heldout)?);
            println!("{step:7}  {a}  {b}  {:.1}", start.elapsed().as_secs_f64());
        }
    }
    let (a, b) = (scored(&mut engine, &split.train)?, scored(&mut engine, &split.heldout)?);
    println!("# whole halves: train {a}  held out {b}");
    if let Some(out) = rest.get(2) {
        let bytes: Vec<u8> = engine.weights()?.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(out, bytes)?;
    }
    Ok(())
}

/// `bench WIDTH HEADS FFN LAYERS UPDATES`: the seconds per update, over `UPDATES` updates after two
/// unmeasured ones, inside the region that Nsight Systems and Nsight Compute are told to profile.
fn bench(args: &[String]) -> Result<()> {
    let [width, heads, ffn, layers, updates] = args else {
        return Err("usage: bench WIDTH HEADS FFN LAYERS UPDATES".into());
    };
    let shape =
        Shape { width: width.parse()?, heads: heads.parse()?, ffn: ffn.parse()?, layers: layers.parse()? }.check()?;
    let updates: usize = updates.parse()?;
    let (split, mut batches, cuda) = (Split::new(0), Batches::new(0), Cuda::new()?);
    let mut engine = Engine::new(&cuda, shape, &data::initial(0, shape), BATCH)?;
    let adamw = AdamW { decay: 1e-4, beta1: 0.9, beta2: 0.98, epsilon: 1e-8 };
    let mut step = |engine: &mut Engine| -> Result<()> {
        let batch = batches.draw(&split.train);
        engine.forward(&batch)?;
        engine.backward(BATCH)?;
        engine.update(adamw, 3e-3)
    };
    (0..2).try_for_each(|_| step(&mut engine))?;
    cuda.sync()?;
    let start = Instant::now();
    let mut failure = None;
    cuda.profile(|| {
        failure = (0..updates).try_for_each(|_| step(&mut engine)).err();
        cuda.sync()
    })?;
    if let Some(error) = failure {
        return Err(error);
    }
    println!("{shape:?}: {:.2} ms per update", start.elapsed().as_secs_f64() * 1e3 / updates as f64);
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("train") => train(&args[1..]),
        Some("bench") => bench(&args[1..]),
        Some("launches") => launches::launches(&args[1..]),
        Some("gemms") => launches::gemms(&args[1..]),
        _ => Err("usage: capri-milli-mixed train WIDTH HEADS FFN LAYERS UPDATES SEED [RATE [DECAY [OUT.bin]]]".into()),
    }
}
