//! Capri-Milli v2 on `q = (a / b + c) mod 97` in Kernite: can attention carry the quotient, a
//! product of Dirichlet characters, into the sum, a product of additive ones?
//!
//! `train WIDTH HEADS FFN LAYERS UPDATES SEED [RATE [DECAY [OUT.bin]]]` trains on a random half of
//! the table, minibatches of 512 windows drawn with replacement, AdamW of `capri_milli_v2` on its
//! WSD schedule (1% warmup, 10% cosine cooldown), peak rate 3 · 10⁻³ and decay 10⁻⁴ unless given.
//! Every 250 updates it scores the first 16,384 triples of each half; at the end, both halves.
//!
//! `recipe [--layers L] [--ffn F] [--updates N] [--batch B] [--rate R] [--decay W] [--seed S]
//! [--quotient-first [--learned A] | --quotient-only]` runs `capri_milli_v2.cu --divide` at width
//! 128 and 4 heads in the BF16 kernels of `recipe.rs`, each of which kernite proves safe, on the
//! halves and windows that program draws from the same seed, peak rate 10⁻² (that program's is
//! 3 · 10⁻³) and decay 0 (that program's is 10⁻⁴) unless given; `--quotient-only` asks `a / b`
//! alone, of half of the pairs, until it answers every pair of the other half.
//!
//! `recipe-bench [--layers L] [--ffn F] [--updates N] [--batch B]` times the updates of `recipe`,
//! 32 blocks of FFN 128 unless given, then one of its reports.
//!
//! `launches N ELEMENTS` times a launch, direct and as a call of a `kernite-graph` graph;
//! `gemms N [SPLITS]` times the BF16 tensor-core products of `tensor.rs` on the shapes of a block.

mod attend;
mod data;
mod engine;
mod gpu;
mod launches;
mod model;
mod recipe;
mod rows;
mod tensor;
#[cfg(test)]
mod tests;

use data::{BATCH, Batches, Divide, Row, Split};
use engine::{AdamW, Engine};
use kernite_cuda::Cuda;
use model::Shape;
use recipe::{NONE, Recipe};
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const EVERY: usize = 250;
const SAMPLE: usize = 16_384;
/// Windows a forward pass of `recipe` scores at a time, as `capri_milli_v2.cu --divide` does.
const SCORE_WINDOWS: usize = 4096;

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

/// AdamW's scalars of update `step` (from 1) of `updates`, as `finish_backward` and `adamw` of
/// `capri_milli_v2.cu` make them in FP32: the decay's shrink `1 − rate · decay`, the step
/// `rate / (1 − 0.9^step)` and `√(1 − 0.98^step)`.
fn scalars(step: usize, updates: usize, rate: f64, decay: f64) -> [f32; 3] {
    let lr = (rate * wsd(step, updates)) as f32;
    let bc1 = (1.0 - 0.9f64.powi(step as i32)) as f32;
    let root = (1.0 - 0.98f64.powi(step as i32)).sqrt() as f32;
    [1.0 - lr * decay as f32, lr / bc1, root]
}

/// The mean loss and the share answered of `rows`, asked `q` at `c`, or with `quotient`
/// `a / b = q − c` at `b`.
fn answered(model: &mut Recipe, rows: &[Row], quotient: bool) -> Result<(f64, f64)> {
    let p = model::P as u32;
    let windows: Vec<[u32; 3]> = rows.iter().map(|&[a, b, c, _]| [a, b, c]).collect();
    let targets: Vec<[u32; 3]> = rows
        .iter()
        .map(|&[_, _, c, q]| if quotient { [NONE, (q + p - c) % p, NONE] } else { [NONE, NONE, q] })
        .collect();
    let (loss, hits) = model.score(&windows, &targets)?;
    Ok((loss / rows.len() as f64, hits as f64 / rows.len() as f64))
}

/// The scores of a report of `recipe`, as `capri_milli_v2.cu --divide` prints them, and of
/// `--quotient-first` the pairs' first, which end phase 1 at update `step` once the share
/// answered reaches `learned`.
struct Phases {
    first: bool,
    learned: f64,
    switched: usize,
}

impl Phases {
    fn scores(&mut self, model: &mut Recipe, data: &Divide, count: usize, step: usize) -> Result<String> {
        let mut line = String::new();
        if self.first {
            let (pl, pa) = answered(model, &data.pairs, true)?;
            let phase = if self.switched > 0 { "phase 2" } else { "phase 1" };
            line = format!("{phase}  a/b {pl:.4} acc {pa:.4}  ");
            if self.switched == 0 && pa >= self.learned {
                self.switched = step;
                line = format!("phase 1  a/b {pl:.4} acc {pa:.4} learned, phase 2 next  ");
            }
        }
        let (sl, sa) = answered(model, &data.seen[..count], false)?;
        let (hl, ha) = answered(model, &data.held[..count], false)?;
        Ok(format!("{line}seen {sl:.4} acc {sa:.4}  held-out {hl:.4} acc {ha:.4}"))
    }

    /// Whether the windows of the next updates ask `a / b` at `b`.
    fn quotient(&self) -> bool {
        self.first && self.switched == 0
    }
}

/// What the windows of a run of `recipe` are drawn by.
struct Run {
    seed: u64,
    batch: usize,
    updates: usize,
    rate: f64,
    decay: f64,
    quotient: bool,
}

impl Run {
    /// The windows of updates `step + 1` to `step + n`, drawn from `from`, as `Recipe::load` takes
    /// them, asked `a / b` at `b` of `quotient` and `q` at `c` otherwise, and AdamW's scalars of each.
    fn windows(&self, from: &[Row], step: usize, n: usize) -> (Vec<u32>, Vec<u32>, Vec<f32>) {
        let (batch, p, half) = (self.batch, model::P as u32, from.len());
        let rows = 3 * batch;
        let (mut tokens, mut targets, mut hyper) = (vec![0; n * rows], vec![NONE; n * rows], Vec::with_capacity(3 * n));
        for j in 0..n {
            for w in 0..batch {
                let [a, b, c, q] = from[data::drawn(self.seed, (step + j) as u64, batch, w, half)];
                let at = j * rows + w;
                (tokens[at], tokens[at + batch], tokens[at + 2 * batch]) = (a, b, c);
                if self.quotient {
                    targets[at + batch] = (q + p - c) % p;
                } else {
                    targets[at + 2 * batch] = q;
                }
            }
            hyper.extend(scalars(step + j + 1, self.updates, self.rate, self.decay));
        }
        (tokens, targets, hyper)
    }
}

/// `recipe-bench [--layers L] [--ffn F] [--updates N] [--batch B]`: the milliseconds of an update of
/// `recipe` over `N` updates after two unmeasured ones, inside the region that Nsight Systems and
/// Nsight Compute are told to profile, then of one report's scores, of 16,384 windows of each half.
fn recipe_bench(args: &[String]) -> Result<()> {
    let (mut layers, mut ffn, mut updates, mut batch) = (32, 128, 500, 512);
    for pair in args.chunks(2) {
        let [name, value] = pair else { return Err(format!("recipe-bench: {} needs a value", pair[0]).into()) };
        match name.as_str() {
            "--layers" => layers = value.parse()?,
            "--ffn" => ffn = value.parse()?,
            "--updates" => updates = value.parse()?,
            "--batch" => batch = value.parse()?,
            other => return Err(format!("recipe-bench: unknown option {other}").into()),
        }
    }
    let shape = Shape { width: recipe::WIDTH, heads: recipe::HEADS, ffn, layers }.check()?;
    let data = Divide::new(0);
    let cuda = Cuda::new()?;
    let mut model = Recipe::new(&cuda, shape, &data::initial(0, shape), batch, SCORE_WINDOWS, EVERY)?;
    let run = Run { seed: 0, batch, updates: updates + 2, rate: 3e-3, decay: 1e-4, quotient: false };
    let (tokens, targets, hyper) = run.windows(&data.seen, 0, EVERY);
    model.load(&tokens, &targets, &hyper)?;
    (0..2).try_for_each(|j| model.update(j))?;
    cuda.sync()?;
    let start = Instant::now();
    let mut failure = None;
    cuda.profile(|| {
        failure = (0..updates).try_for_each(|j| model.update((j + 2) % EVERY)).err();
        cuda.sync()
    })?;
    if let Some(error) = failure {
        return Err(error);
    }
    let update = start.elapsed().as_secs_f64() * 1e3 / updates as f64;
    model.train_loss()?;
    let mut phases = Phases { first: false, learned: 1.0, switched: 0 };
    let start = Instant::now();
    phases.scores(&mut model, &data, SAMPLE.min(data.seen.len()), updates)?;
    let report = start.elapsed().as_secs_f64() * 1e3;
    let per = update + report / EVERY as f64;
    println!("{shape:?}, {batch} windows: {update:.3} ms an update, {report:.1} ms a report of every {EVERY}");
    println!("with reports {per:.3} ms an update: {:.1} s for 10,000 updates", per * 10.0);
    Ok(())
}

/// `recipe [--layers L] [--ffn F] [--updates N] [--batch B] [--rate R] [--decay W] [--seed S]
/// [--quotient-first [--learned A] | --quotient-only]`: `capri_milli_v2.cu --divide` at width 128
/// and 4 heads, on the same halves and windows from the same seed, in the BF16 kernels of
/// `recipe.rs`, peak rate 10⁻² and decay 0 unless given. `--quotient-only` asks `a / b` at
/// `b` alone, of windows `(a, b, 0)` drawn from a half of the 9,312 pairs, scores both halves of
/// the pairs every 250 updates, and stops at the first report that answers every pair held out.
fn recipe(args: &[String]) -> Result<()> {
    let (mut layers, mut ffn, mut updates, mut batch) = (2, 128, 10_000, 512);
    let (mut rate, mut decay, mut seed) = (1e-2, 0.0, 0u64);
    let mut phases = Phases { first: false, learned: 1.0, switched: 0 };
    let mut only = false;
    let mut i = 0;
    while i < args.len() {
        let value = || args.get(i + 1).ok_or_else(|| format!("{} needs a value", args[i]));
        match args[i].as_str() {
            "--layers" => layers = value()?.parse()?,
            "--ffn" => ffn = value()?.parse()?,
            "--updates" => updates = value()?.parse()?,
            "--batch" => batch = value()?.parse()?,
            "--rate" => rate = value()?.parse()?,
            "--decay" => decay = value()?.parse()?,
            "--seed" => seed = value()?.parse()?,
            "--learned" => phases.learned = value()?.parse()?,
            flag @ ("--quotient-first" | "--quotient-only") => {
                phases.first |= flag == "--quotient-first";
                only |= flag == "--quotient-only";
                i += 1;
                continue;
            }
            other => return Err(format!("recipe: unknown option {other}").into()),
        }
        i += 2;
    }
    if phases.first && only {
        return Err("recipe: --quotient-first and --quotient-only exclude each other".into());
    }
    let shape = Shape { width: recipe::WIDTH, heads: recipe::HEADS, ffn, layers }.check()?;
    let data = Divide::new(seed);
    let (trained, held) = data::pair_halves(&data.pairs, seed);
    let (half, p) = (data.seen.len(), model::P);
    println!("# Kernite BF16 recipe: {shape:?}, {} weights, seed {seed}, rate {rate}, decay {decay}", shape.parameters());
    if only {
        let epochs = (updates * batch) as f64 / trained.len() as f64;
        println!("a / b mod {p} at b alone: {} pairs trained, {} held out, {batch} windows an update, {updates} updates, {epochs:.0} epochs at most", trained.len(), held.len());
    } else {
        println!("(a / b + c) mod {p}: {} triples, {half} in each half, {batch} windows an update", 2 * half);
    }
    if phases.first {
        let (learned, pairs) = (phases.learned, data.pairs.len());
        println!("phase 1 asks a / b mod {p} at b until {learned:.4} of the {pairs} pairs are answered, phase 2 (a / b + c) at c");
    }
    let cuda = Cuda::new()?;
    let weights = data::initial(seed as u32, shape);
    let mut model = Recipe::new(&cuda, shape, &weights, batch, SCORE_WINDOWS, EVERY)?;
    let start = Instant::now();
    let mut step = 0;
    while step < updates {
        let n = EVERY.min(updates - step);
        let run = Run { seed, batch, updates, rate, decay, quotient: only || phases.quotient() };
        let (tokens, targets, hyper) = run.windows(if only { &trained } else { &data.seen }, step, n);
        model.load(&tokens, &targets, &hyper)?;
        (0..n).try_for_each(|j| model.update(j))?;
        step += n;
        if step % EVERY == 0 {
            let train = model.train_loss()? / (EVERY * batch) as f64;
            let seconds = start.elapsed().as_secs_f64();
            if only {
                let epoch = (step * batch) as f64 / trained.len() as f64;
                let ((tl, ta), (hl, ha)) = (answered(&mut model, &trained, true)?, answered(&mut model, &held, true)?);
                println!("{step:6}  epoch {epoch:7.0}  train {train:.4}  trained {tl:.4} acc {ta:.4}  held-out {hl:.4} acc {ha:.4}  {seconds:6.1} s");
                if ha >= 1.0 {
                    println!("every held-out pair answered at update {step}, epoch {epoch:.0}: stopped");
                    return Ok(());
                }
            } else {
                let line = phases.scores(&mut model, &data, SAMPLE.min(half), step)?;
                println!("{step:6}  train {train:.4}  {line}  {seconds:6.1} s");
            }
        }
    }
    if only {
        let ((tl, ta), (hl, ha)) = (answered(&mut model, &trained, true)?, answered(&mut model, &held, true)?);
        println!("final  trained {tl:.4} acc {ta:.4}  held-out {hl:.4} acc {ha:.4}");
        return Ok(());
    }
    println!("final  {}", phases.scores(&mut model, &data, half, step)?);
    if phases.first {
        match phases.switched {
            0 => println!("phase 1 never ended"),
            s => println!("phase 1 ended after update {s}"),
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("train") => train(&args[1..]),
        Some("bench") => bench(&args[1..]),
        Some("launches") => launches::launches(&args[1..]),
        Some("gemms") => launches::gemms(&args[1..]),
        Some("recipe") => recipe(&args[1..]),
        Some("recipe-bench") => recipe_bench(&args[1..]),
        _ => Err("usage: capri-milli-mixed train WIDTH HEADS FFN LAYERS UPDATES SEED [RATE [DECAY [OUT.bin]]]".into()),
    }
}
