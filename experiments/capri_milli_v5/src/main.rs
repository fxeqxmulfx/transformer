//! Capri-Milli v5: Capri-Milli v2 with the bounded SiLU of Capri-Milli v3 between Up and Down. Each of
//! the `layers` blocks runs once, with `γ = 1/√(2 · layers)`:
//!
//! ```text
//! x ← x + γ · RMSNorm(Out · attention(x))
//! x ← x + γ · RMSNorm(Down · f(Up · x)),      f(u) = 6 tanh(u / 6) σ(u)
//! ```
//!
//! Everything else is v2's: the attention, LeRoPE, SSMax, the tied table, the first weights, AdamW and
//! the schedule. The kernels are those of `capri_milli_mixed`. The task is `q = (a / b + c) mod 97`.
//!
//! `train [--width D] [--heads H] [--feed-forward F] [--layers L] [--windows B] [--updates N]
//! [--stop-at N] [--rate R] [--decay W] [--hide-pairs K] [--seed S] [--save DIRECTORY [--save-every N]]`
//! trains on half of the 903,264 triples and scores the first 16,384 of every set each 250 updates, and
//! whole sets at the end. `--updates` is the length of the schedule, `--stop-at` ends the run inside it.
//! `--hide-pairs K` holds out every triple of `K` pairs `(a / b, c)`.
//!
//! `evaluate DIRECTORY UPDATE` scores whole sets with the weights that `--save` wrote at `UPDATE`.

use capri_milli_mixed::Result;
use capri_milli_mixed::data::{self, Divide, Row};
use capri_milli_mixed::model::{Activation, Shape};
use capri_milli_mixed::recipe::{NONE, Recipe, Trainer};
use capri_milli_mixed::schedule::{scalars, wsd};
use kernite_cuda::Cuda;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Updates between two reports, which the GPU makes without waiting for the host.
const EVERY: usize = 250;
/// Triples of each set that a report scores.
const SAMPLE: usize = 16_384;
/// Windows of a forward pass that scores.
const SCORE_WINDOWS: usize = 4096;

/// Capri-Milli v5 on windows `a, b, c` of the 97 numbers.
fn capri_milli_v5(width: usize, heads: usize, feed_forward: usize, layers: usize) -> Result<Shape> {
    Shape::new(width, heads, feed_forward, layers).with_activation(Activation::BoundedSilu).check()
}

/// What `train` is asked for. The defaults are the recipe of the 32 v2 seeds of `capri_milli_convergence`.
struct Run {
    width: usize,
    heads: usize,
    feed_forward: usize,
    layers: usize,
    windows: usize,
    updates: usize,
    stop_at: usize,
    rate: f64,
    decay: f64,
    hide_pairs: usize,
    seed: u32,
    save: Option<PathBuf>,
    save_every: usize,
}

impl Run {
    fn parse(arguments: &[String]) -> Result<Self> {
        let mut run = Run {
            width: 128,
            heads: 4,
            feed_forward: 128,
            layers: 4,
            windows: 2048,
            updates: 441_047,
            stop_at: usize::MAX,
            rate: 1e-2,
            decay: 1e-2,
            hide_pairs: 500,
            seed: 0,
            save: None,
            save_every: 0,
        };
        for pair in arguments.chunks(2) {
            let [name, value] = pair else { return Err(format!("train: {} needs a value", pair[0]).into()) };
            match name.as_str() {
                "--width" => run.width = value.parse()?,
                "--heads" => run.heads = value.parse()?,
                "--feed-forward" => run.feed_forward = value.parse()?,
                "--layers" => run.layers = value.parse()?,
                "--windows" => run.windows = value.parse()?,
                "--updates" => run.updates = value.parse()?,
                "--stop-at" => run.stop_at = value.parse()?,
                "--rate" => run.rate = value.parse()?,
                "--decay" => run.decay = value.parse()?,
                "--hide-pairs" => run.hide_pairs = value.parse()?,
                "--seed" => run.seed = value.parse()?,
                "--save" => run.save = Some(value.into()),
                "--save-every" => run.save_every = value.parse()?,
                other => return Err(format!("train: unknown option {other}").into()),
            }
        }
        if run.windows == 0 || run.updates == 0 || run.stop_at == 0 {
            return Err("train: --windows, --updates and --stop-at are at least 1".into());
        }
        if run.hide_pairs > data::HALF / 96 {
            return Err(format!("train: --hide-pairs takes at most {} pairs", data::HALF / 96).into());
        }
        if !run.save_every.is_multiple_of(EVERY) || (run.save_every > 0 && run.save.is_none()) {
            return Err(format!("train: --save-every takes a multiple of {EVERY}, and --save").into());
        }
        Ok(run)
    }

    /// The tokens, the targets and AdamW's scalars of the `count` updates after update `done`, their rows by
    /// position, as `Recipe::load` takes them.
    fn batches(&self, seen: &[Row], done: usize, count: usize) -> (Vec<u32>, Vec<u32>, Vec<f32>) {
        let rows = 3 * self.windows;
        let (mut tokens, mut targets) = (vec![0; count * rows], vec![NONE; count * rows]);
        let mut hyper = Vec::with_capacity(3 * count);
        for update in 0..count {
            let first = update * rows;
            for window in 0..self.windows {
                let step = (done + update) as u64;
                let drawn = data::drawn(u64::from(self.seed), step, self.windows, window, seen.len());
                let [numerator, denominator, shift, answer] = seen[drawn];
                tokens[first + window] = numerator;
                tokens[first + self.windows + window] = denominator;
                tokens[first + 2 * self.windows + window] = shift;
                targets[first + 2 * self.windows + window] = answer;
            }
            let step = done + update + 1;
            hyper.extend(scalars(step, wsd(step, self.updates), self.rate, self.decay));
        }
        (tokens, targets, hyper)
    }
}

/// The mean loss of `rows` and the share of them answered.
fn answered(model: &mut Recipe, rows: &[Row]) -> Result<(f64, f64)> {
    let windows: Vec<_> = rows.iter().map(|&[a, b, c, _]| [a, b, c]).collect();
    let targets: Vec<_> = rows.iter().map(|&[_, _, _, answer]| [NONE, NONE, answer]).collect();
    let (loss, hits) = model.score(&windows, &targets)?;
    Ok((loss / rows.len() as f64, hits as f64 / rows.len() as f64))
}

/// The scores of the first `count` triples of the half trained on, of the held-out triples of its pairs
/// `(a / b, c)`, and of the hidden pairs, in the words of `capri-milli-mixed recipe`.
fn scores(model: &mut Recipe, data: &Divide, count: usize) -> Result<String> {
    let others = data.held.len() - data.hidden.len();
    let sets = [("seen", &data.seen[..]), ("held-out", &data.held[..others]), ("pairs", &data.hidden[..])];
    let mut line = Vec::new();
    for (name, rows) in sets.into_iter().filter(|(_, rows)| !rows.is_empty()) {
        let (loss, share) = answered(model, &rows[..count.min(rows.len())])?;
        line.push(format!("{name} {loss:.4} acc {share:.4}"));
    }
    Ok(line.join("  "))
}

/// Writes the FP32 weights after `update`, and the shape and seed they belong to, as `capri-milli-mixed
/// recipe --save` does, whose programs then read them.
fn save(directory: &Path, shape: Shape, run: &Run, update: usize, model: &Recipe) -> Result<()> {
    std::fs::create_dir_all(directory)?;
    let Shape { width, heads, ffn, layers, tokens, positions, activation } = shape;
    let hidden = if run.hide_pairs > 0 { format!(" hide {}", run.hide_pairs) } else { String::new() };
    let name = activation.name();
    std::fs::write(
        directory.join("shape.txt"),
        format!(
            "width {width} heads {heads} ffn {ffn} layers {layers} tokens {tokens} positions {positions} activation {name} seed {}{hidden}\n",
            run.seed
        ),
    )?;
    let bytes: Vec<u8> = model.weights()?.iter().flat_map(|weight| weight.to_le_bytes()).collect();
    Ok(std::fs::write(directory.join(format!("weights-{update}.f32")), bytes)?)
}

fn train(arguments: &[String]) -> Result<()> {
    let run = Run::parse(arguments)?;
    let shape = capri_milli_v5(run.width, run.heads, run.feed_forward, run.layers)?;
    let data = Divide::hiding(u64::from(run.seed), run.hide_pairs);
    println!(
        "# Capri-Milli v5: {shape:?}, {} weights, seed {}, rate {}, decay {}",
        shape.parameters(),
        run.seed,
        run.rate,
        run.decay
    );
    println!(
        "(a / b + c) mod 97: {} triples in each half, {} pairs (a / b, c) hidden, {} windows an update, a schedule of {} updates",
        data.seen.len(),
        run.hide_pairs,
        run.windows,
        run.updates
    );
    let cuda = Cuda::new()?;
    let weights = data::initial(run.seed, shape);
    let mut model =
        Recipe::new(&cuda, shape, &weights, run.windows, SCORE_WINDOWS, EVERY)?.with_trainer(Trainer::Fused);
    if let Some(directory) = &run.save {
        save(directory, shape, &run, 0, &model)?;
    }
    let (start, last) = (Instant::now(), run.updates.min(run.stop_at));
    let mut done = 0;
    while done < last {
        let count = EVERY.min(last - done);
        let (tokens, targets, hyper) = run.batches(&data.seen, done, count);
        model.load(&tokens, &targets, &hyper)?;
        (0..count).try_for_each(|update| model.update(update))?;
        done += count;
        let loss = model.train_loss()? / (count * run.windows) as f64;
        let line = scores(&mut model, &data, SAMPLE)?;
        println!("{done:6}  train {loss:.4}  {line}  {:6.1} s", start.elapsed().as_secs_f64());
        if let Some(directory) = &run.save
            && (done == last || (run.save_every > 0 && done.is_multiple_of(run.save_every)))
        {
            save(directory, shape, &run, done, &model)?;
        }
    }
    println!("final  {}", scores(&mut model, &data, usize::MAX)?);
    Ok(())
}

fn evaluate(arguments: &[String]) -> Result<()> {
    let [directory, update] = arguments else { return Err("usage: evaluate DIRECTORY UPDATE".into()) };
    let directory = Path::new(directory);
    let text = std::fs::read_to_string(directory.join("shape.txt"))?;
    let words: Vec<&str> = text.split_whitespace().collect();
    let fields: HashMap<&str, &str> = words.chunks_exact(2).map(|pair| (pair[0], pair[1])).collect();
    let number = |name: &str| -> Result<usize> {
        Ok(fields.get(name).ok_or_else(|| format!("shape.txt names no {name}"))?.parse()?)
    };
    if fields.get("activation") != Some(&Activation::BoundedSilu.name()) {
        return Err("shape.txt names no bounded-silu: these are not weights of v5".into());
    }
    let shape = capri_milli_v5(number("width")?, number("heads")?, number("ffn")?, number("layers")?)?;
    let hidden = if fields.contains_key("hide") { number("hide")? } else { 0 };
    let bytes = std::fs::read(directory.join(format!("weights-{update}.f32")))?;
    let weights: Vec<f32> =
        bytes.chunks_exact(4).map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]])).collect();
    if weights.len() != shape.parameters() {
        return Err(format!("{} weights for a model of {}", weights.len(), shape.parameters()).into());
    }
    let cuda = Cuda::new()?;
    let mut model = Recipe::new(&cuda, shape, &weights, SCORE_WINDOWS, SCORE_WINDOWS, 1)?;
    println!("{}", scores(&mut model, &Divide::hiding(number("seed")? as u64, hidden), usize::MAX)?);
    Ok(())
}

fn main() -> Result<()> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match arguments.first().map(String::as_str) {
        Some("train") => train(&arguments[1..]),
        Some("evaluate") => evaluate(&arguments[1..]),
        _ => Err("usage: capri-milli-v5 train [OPTIONS] | evaluate DIRECTORY UPDATE, see the head of main.rs".into()),
    }
}

#[cfg(test)]
mod tests;
