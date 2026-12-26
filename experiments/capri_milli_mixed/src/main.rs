//! Capri-Milli v2 on `q = (a / b + c) mod 97` in Kernite: can attention carry the quotient, a
//! product of Dirichlet characters, into the sum, a product of additive ones?
//!
//! `train WIDTH HEADS FFN LAYERS UPDATES SEED [RATE [DECAY [OUT.bin]]]` trains on a random half of
//! the table, minibatches of 512 windows drawn with replacement, AdamW of `capri_milli_v2` on its
//! WSD schedule (1% warmup, 10% cosine cooldown), peak rate 3 · 10⁻³ and decay 10⁻⁴ unless given.
//! Every 250 updates it scores the first 16,384 triples of each half; at the end, both halves.
//!
//! `recipe [--width D] [--heads H] [--layers L] [--ffn F] [--updates N | --epochs E] [--batch B]
//! [--rate R] [--decay W] [--seed S] [--quotient-first [--learned A] | --quotient-only |
//! --quotient-and-sum | --quotient-then-sum]` runs `capri_milli_v2.cu --divide`, at width 128 and
//! 4 heads unless given, in the BF16 kernels of `recipe.rs`, each of which kernite proves safe, on
//! the halves and windows that program draws from the same seed, peak rate 10⁻² (that program's
//! is 3 · 10⁻³) and decay 0 (that program's is 10⁻⁴) unless given.
//! `--quotient-only` asks `a / b` alone, of half of the pairs, until it answers every pair of the
//! other half; `--quotient-and-sum` asks `a / b` and `a + b` of half of the pairs, in windows
//! `BOS a op b q EOS`, until it answers every window of the other half; `--quotient-then-sum` asks
//! the same windows of `a / b` alone until it answers every held-out one, then of `a + b` alone.
//!
//! `analyze DIR STEP [OUT.json]` reads the model `recipe --save DIR` saved at update `STEP` on the
//! whole table, in binary64, in the additive and the Dirichlet basis; see `analysis.rs`.
//!
//! `figures DIR OUT.json` writes the data of the Field Notes note on the two bases from the ten
//! seeds of one `recipe --hold` cohort and their `analyze` outputs; see `figures.rs`.
//! `pairs-figures ROOT OUT.json` writes that of its section on hidden pairs from every finished
//! run of `recipe --hide-pairs` under `ROOT`.
//!
//! `bases DIR STEP [OUT.json]` asks in which basis the scores of a saved model are simplest, what they need
//! on the hidden half, which write makes their rest, and what the last layer's units read; see
//! `bases.rs`.
//!
//! `spectral DIR OUT.jsonl UPDATE...` splits the scores of the models saved at the updates into
//! orthogonal terms, every percent of them, with each one's lift of the answer; see `spectral.rs`.
//!
//! `drift path|steps|force DIR OUT.jsonl RATE DECAY ...` gives what the loss and what the decay do to the clock
//! and to the table of the pairs at the updates, and which part of the loss's residual does it; see
//! `drift.rs`.
//!
//! `recipe-bench [--width D] [--heads H] [--layers L] [--ffn F] [--updates N] [--batch B]` times
//! the updates of `recipe`, 32 blocks of width 128, 4 heads and FFN 128 unless given, then one of
//! its reports.
//!
//! `launches N ELEMENTS` times a launch, direct and as a call of a `kernite-graph` graph;
//! `gemms N [SPLITS [WARPS]]` times the BF16 tensor-core products of `tensor.rs` on the shapes of a block.

mod analysis;
mod attend;
mod bases;
mod cause;
mod data;
mod drift;
mod figures;
mod engine;
mod gpu;
mod launches;
mod law;
mod model;
mod recipe;
mod rows;
mod spectral;
mod tensor;
mod why;
#[cfg(test)]
mod tests;

use data::{BATCH, Batches, Divide, Row, Split};
use engine::{AdamW, Engine};
use kernite_cuda::Cuda;
use model::{Activation, Shape};
use recipe::{Decayed, NONE, Recipe, Trainer};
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
    warmed(step, updates, ((0.01 * updates as f64).round() as usize).max(1))
}

/// [`wsd`] with a warmup of `warmup` updates in place of the first 1%.
fn warmed(step: usize, updates: usize, warmup: usize) -> f64 {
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
        Shape::new(width.parse()?, heads.parse()?, ffn.parse()?, layers.parse()?).check()?;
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
        Shape::new(width.parse()?, heads.parse()?, ffn.parse()?, layers.parse()?).check()?;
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

/// AdamW's scalars of update `step` (from 1) at the fraction `peak` of the rate, as `finish_backward` and `adamw` of
/// `capri_milli_v2.cu` make them in FP32: the decay's shrink `1 − rate · decay`, the step
/// `rate / (1 − 0.9^step)` and `√(1 − 0.98^step)`.
fn scalars(step: usize, peak: f64, rate: f64, decay: f64) -> [f32; 3] {
    let lr = (rate * peak) as f32;
    let bc1 = (1.0 - 0.9f64.powi(step as i32)) as f32;
    let root = (1.0 - 0.98f64.powi(step as i32)).sqrt() as f32;
    [1.0 - lr * decay as f32, lr / bc1, root]
}

/// Window `[a, b, c]` of `row`, asked `q` at `c`, or with `quotient` `a / b = q − c` at `b`.
fn asked([a, b, c, q]: Row, quotient: bool) -> ([u32; 3], [u32; 3]) {
    let p = model::P as u32;
    ([a, b, c], if quotient { [NONE, (q + p - c) % p, NONE] } else { [NONE, NONE, q] })
}

/// Window `BOS a op b q EOS`, asked `q` at `b`, where it is the next token.
fn op_window(a: u32, op: u32, b: u32, q: u32) -> ([u32; data::OP_POSITIONS], [u32; data::OP_POSITIONS]) {
    ([data::BOS, a, op, b, q, data::EOS], [NONE, NONE, NONE, q, NONE, NONE])
}

/// The mean loss and the share answered of `windows` of `N` positions, each with its targets.
fn rated<const N: usize>(model: &mut Recipe, windows: &[([u32; N], [u32; N])]) -> Result<(f64, f64)> {
    let (tokens, targets): (Vec<_>, Vec<_>) = windows.iter().copied().unzip();
    let (loss, hits) = model.score(&tokens, &targets)?;
    Ok((loss / windows.len() as f64, hits as f64 / windows.len() as f64))
}

/// The mean loss and the share answered of `rows`, asked `q` at `c`, or with `quotient`
/// `a / b = q − c` at `b`.
fn answered(model: &mut Recipe, rows: &[Row], quotient: bool) -> Result<(f64, f64)> {
    let windows: Vec<_> = rows.iter().map(|&row| asked(row, quotient)).collect();
    rated(model, &windows)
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
    /// The report's line, and the share answered of the first `count` held-out triples.
    fn scores(&mut self, model: &mut Recipe, data: &Divide, count: usize, step: usize) -> Result<(String, f64)> {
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
        // The held-out triples of the pairs `(x, c)` the training half has, and apart those of
        // the pairs it lacks, at the end of the held-out half.
        let others = data.held.len() - data.hidden.len();
        let (hl, ha) = answered(model, &data.held[..count.min(others)], false)?;
        line = format!("{line}seen {sl:.4} acc {sa:.4}  held-out {hl:.4} acc {ha:.4}");
        if !data.hidden.is_empty() {
            let (pl, pa) = answered(model, &data.hidden[..count.min(data.hidden.len())], false)?;
            line = format!("{line}  pairs {pl:.4} acc {pa:.4}");
        }
        Ok((line, ha))
    }

    /// Whether the windows of the next updates ask `a / b` at `b`.
    fn quotient(&self) -> bool {
        self.first && self.switched == 0
    }
}

/// What follows the decay after the last update that has it.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Then {
    Nothing,
    /// The decay of some of the weights alone.
    Decay(Decayed),
    /// No decay, and a rate of the table and the matrices that grows by `1 / (1 − rate · decay)` an
    /// update. A weight whose scale the scores do not see then takes the path that it would take
    /// with the decay, in units of that growth, as AdamW's step does not see the scale of its
    /// gradient (Li and Arora, arXiv 1910.07454, for SGD); Up's scale is free to grow.
    Rate,
    /// No decay, and a rate of the table and the matrices that keeps its ratio to their root mean
    /// square, read every 250 updates, at this many times what it was at the last update with the
    /// decay; the gains' and the offsets' rate is the run's times the same number.
    Relative(f64),
}

/// What the windows of a run of `recipe` are drawn by.
struct Run {
    seed: u64,
    batch: usize,
    updates: usize,
    /// How many of the updates come on top of the schedule's, at its middle, so at the peak rate.
    longer: usize,
    /// The updates of the linear warmup, if not 1% of the schedule.
    warmup: Option<usize>,
    rate: f64,
    decay: f64,
    /// The last update with the decay of all of the table and the matrices; those after it have
    /// none, or what `then` says.
    decay_until: usize,
    then: Then,
    /// After which update how many windows of a batch are asked, the first ones; the others have no
    /// target. The mean of the loss is still over all, a scale that AdamW does not see.
    fewer: Option<(usize, usize)>,
    /// What the windows are drawn by in place of the seed.
    order: u64,
    /// The update that the moments start at 0 after.
    from: usize,
    /// The kernels and the orders of sums of the updates.
    trainer: Trainer,
}

impl Run {
    /// The rate of update `step` (from 1) as a fraction of the peak.
    fn peak(&self, step: usize) -> f64 {
        let updates = self.updates - self.longer;
        let step = step.min((updates / 2).max(step.saturating_sub(self.longer)));
        self.warmup.map_or_else(|| wsd(step, updates), |warmup| warmed(step, updates, warmup))
    }

    /// The windows with a target in update `step + 1`.
    fn asked(&self, step: usize) -> usize {
        self.fewer.map_or(self.batch, |(after, windows)| if step < after { self.batch } else { windows })
    }

    /// The windows of updates `step + 1` to `step + n`, of `N` positions, as `Recipe::load` takes
    /// them: `example(i)`, a window and its targets, of each `i` that `data::drawn` draws below
    /// `count`; and AdamW's scalars of each update.
    fn windows<const N: usize>(
        &self,
        count: usize,
        example: impl Fn(usize) -> ([u32; N], [u32; N]),
        step: usize,
        n: usize,
    ) -> (Vec<u32>, Vec<u32>, Vec<f32>) {
        let (batch, rows) = (self.batch, N * self.batch);
        let (mut tokens, mut targets, mut hyper) = (vec![0; n * rows], vec![NONE; n * rows], Vec::with_capacity(3 * n));
        for j in 0..n {
            let asked = self.asked(step + j);
            for w in 0..batch {
                let (x, y) = example(data::drawn(self.order, (step + j) as u64, batch, w, count));
                for t in 0..N {
                    tokens[j * rows + t * batch + w] = x[t];
                    if w < asked {
                        targets[j * rows + t * batch + w] = y[t];
                    }
                }
            }
            let decay = if step + j < self.decay_until || matches!(self.then, Then::Decay(_)) { self.decay } else { 0.0 };
            hyper.extend(scalars(step + j + 1 - self.from, self.peak(step + j + 1), self.rate, decay));
        }
        (tokens, targets, hyper)
    }

    /// With [`Then::Rate`], `hyper` of updates from `step + 1` with the growing rate, after
    /// `decay_until`.
    fn grown(&self, hyper: &[f32], step: usize) -> Option<Vec<f32>> {
        if self.then != Then::Rate || step < self.decay_until {
            return None;
        }
        let growth = |j: usize| (1.0 - self.rate * self.decay).powi(-((step + j + 1 - self.decay_until) as i32));
        let grown = |(j, scalars): (usize, &[f32])| [scalars[0], (f64::from(scalars[1]) * growth(j)) as f32, scalars[2]];
        Some(hyper.chunks(3).enumerate().flat_map(grown).collect())
    }
}

/// A task of `recipe --quotient-only` or `--quotient-and-sum`: its windows of `N` positions with
/// their targets, of the trained pairs and of the held-out ones.
struct Task<const N: usize> {
    name: &'static str,
    trained: Vec<([u32; N], [u32; N])>,
    held: Vec<([u32; N], [u32; N])>,
}

impl<const N: usize> Task<N> {
    fn new(name: &'static str, trained: &[Row], held: &[Row], window: impl Fn(Row) -> ([u32; N], [u32; N])) -> Self {
        let windows = |rows: &[Row]| rows.iter().map(|&row| window(row)).collect();
        Task { name, trained: windows(trained), held: windows(held) }
    }
}

/// The mean loss and the share answered of each task's trained windows and of its held-out ones,
/// and the share answered of each one's held-out windows.
fn task_scores<const N: usize>(model: &mut Recipe, tasks: &[Task<N>]) -> Result<(String, Vec<f64>)> {
    let (mut line, mut held) = (Vec::new(), Vec::new());
    for task in tasks {
        let ((tl, ta), (hl, ha)) = (rated(model, &task.trained)?, rated(model, &task.held)?);
        held.push(ha);
        line.push(format!("{}  trained {tl:.4} acc {ta:.4}  held-out {hl:.4} acc {ha:.4}", task.name));
    }
    Ok((line.join("  "), held))
}

/// `recipe` on the pairs: `run.updates` updates of windows drawn from the trained windows of
/// `tasks`, every task scored every 250 updates. Of all `together`, windows of every task, and a
/// stop at the first report that answers every held-out window; else in turn, windows of one task
/// until a report answers every held-out window of it, then of the next, and a stop when the last
/// is answered so. An epoch is a pass over the windows trained on at a time.
fn on_pairs<const N: usize>(cuda: &Cuda, shape: Shape, run: &Run, tasks: &[Task<N>], together: bool) -> Result<()> {
    let examples: Vec<_> = tasks.iter().flat_map(|task| task.trained.iter().copied()).collect();
    let weights = data::initial(run.seed as u32, shape);
    let mut model = Recipe::new(cuda, shape, &weights, run.batch, SCORE_WINDOWS, EVERY)?.with_trainer(run.trainer);
    let start = Instant::now();
    let (mut step, mut now) = (0, 0);
    while step < run.updates {
        let n = EVERY.min(run.updates - step);
        let from = if together { &examples } else { &tasks[now].trained };
        let (tokens, targets, hyper) = run.windows(from.len(), |i| from[i], step, n);
        model.load(&tokens, &targets, &hyper)?;
        (0..n).try_for_each(|j| model.update(j))?;
        step += n;
        if step % EVERY == 0 {
            let train = model.train_loss()? / (EVERY * run.batch) as f64;
            let epoch = (step * run.batch) as f64 / from.len() as f64;
            let (line, held) = task_scores(&mut model, tasks)?;
            let seconds = start.elapsed().as_secs_f64();
            println!("{step:6}  epoch {epoch:7.0}  train {train:.4}  {line}  {seconds:6.1} s");
            let (done, last) = if together { (held.iter().all(|&a| a >= 1.0), true) } else { (held[now] >= 1.0, now + 1 == tasks.len()) };
            if done && last {
                println!("every held-out window answered at update {step}, epoch {epoch:.0}: stopped");
                return Ok(());
            }
            if done {
                println!("every held-out {} answered at update {step}, epoch {epoch:.0}: {} next", tasks[now].name, tasks[now + 1].name);
                now += 1;
            }
        }
    }
    println!("final  {}", task_scores(&mut model, tasks)?.0);
    Ok(())
}

/// `recipe-bench [--width D] [--heads H] [--layers L] [--ffn F] [--updates N] [--batch B]`: the
/// milliseconds of an update of `recipe` over `N` updates after two unmeasured ones, inside the
/// region that Nsight Systems and Nsight Compute are told to profile, then of one report's scores,
/// of 16,384 windows of each half.
fn recipe_bench(args: &[String]) -> Result<()> {
    let (mut layers, mut ffn, mut updates, mut batch) = (32, 128, 500, 512);
    let (mut width, mut heads) = (128, 4);
    let mut activation = Activation::Silu;
    let mut trainer = Trainer::Recipe;
    for pair in args.chunks(2) {
        let [name, value] = pair else { return Err(format!("recipe-bench: {} needs a value", pair[0]).into()) };
        match name.as_str() {
            "--width" => width = value.parse()?,
            "--heads" => heads = value.parse()?,
            "--layers" => layers = value.parse()?,
            "--ffn" => ffn = value.parse()?,
            "--updates" => updates = value.parse()?,
            "--batch" => batch = value.parse()?,
            "--activation" => activation = Activation::named(value)?,
            "--trainer" => trainer = Trainer::named(value)?,
            other => return Err(format!("recipe-bench: unknown option {other}").into()),
        }
    }
    let shape = Shape::new(width, heads, ffn, layers).with_activation(activation).check()?;
    let data = Divide::new(0);
    let cuda = Cuda::new()?;
    let mut model = Recipe::new(&cuda, shape, &data::initial(0, shape), batch, SCORE_WINDOWS, EVERY)?.with_trainer(trainer);
    let run = Run { seed: 0, batch, updates: updates + 2, longer: 0, warmup: None, rate: 3e-3, decay: 1e-4, decay_until: usize::MAX, then: Then::Nothing, fewer: None, order: 0, from: 0, trainer };
    let (tokens, targets, hyper) = run.windows(data.seen.len(), |i| asked(data.seen[i], false), 0, EVERY);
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

/// The root mean square.
fn size(weights: &[f32]) -> f64 {
    (weights.iter().map(|&weight| f64::from(weight).powi(2)).sum::<f64>() / weights.len() as f64).sqrt()
}

/// Writes the model's FP32 masters to `dir/weights-{step}.f32`, little-endian in the order of
/// [`Shape`], and the shape and seed they belong to to `dir/shape.txt`.
fn saved(dir: &std::path::Path, shape: Shape, seed: u64, hide: &str, step: usize, model: &Recipe) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let (w, h, f, l, t, n) = (shape.width, shape.heads, shape.ffn, shape.layers, shape.tokens, shape.positions);
    let activation = shape.activation.name();
    std::fs::write(dir.join("shape.txt"), format!("width {w} heads {h} ffn {f} layers {l} tokens {t} positions {n} activation {activation} seed {seed}{hide}\n"))?;
    let bytes: Vec<u8> = model.weights()?.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(dir.join(format!("weights-{step}.f32")), bytes)?;
    Ok(())
}

fn saved_with_hidden_pairs(
    directory: &std::path::Path,
    shape: Shape,
    seed: u64,
    hidden_pairs: usize,
    step: usize,
    model: &Recipe,
) -> Result<()> {
    let hidden = if hidden_pairs > 0 { format!(" hide {hidden_pairs}") } else { String::new() };
    saved(directory, shape, seed, &hidden, step, model)
}

/// `recipe [--width D] [--heads H] [--layers L] [--ffn F] [--updates N | --epochs E] [--batch B]
/// [--rate R] [--decay W] [--seed S] [--quotient-first [--learned A] | --quotient-only |
/// --quotient-and-sum | --quotient-then-sum] [--save DIR [--save-every N]] [--hold A E]
/// [--hide-pairs K] [--decay-until N]`: `capri_milli_v2.cu --divide`, at width 128 and 4 heads
/// unless given, on the same halves and windows from the same seed, in the BF16 kernels of `recipe.rs`, peak rate 10⁻² and decay 0 unless given; `E`
/// epochs, passes over the windows trained on, set the updates in place of `N`.
/// `--quotient-only` and `--quotient-and-sum` train on a half of the 9,312 pairs, cut by the seed,
/// score both halves every 250 updates and stop at the first report that answers every held-out
/// window: the first asks `a / b` at `b` of `(a, b, 0)`, the second `q` at `b`, where it is the
/// next token, of the two windows of each pair, `BOS a / b q EOS` and `BOS a + b q EOS`.
/// `--quotient-then-sum` asks the second's windows in turn: those of `a / b` alone until a report
/// answers every held-out one, then those of `a + b` alone until it answers every held-out one.
/// Of the table, a report that answers each of its 16,384 held-out triples stops the run, or with
/// `--hold A E` the first report that ends `E` epochs of reports each answering more than `A` of
/// them; the final line scores both whole halves.
/// `--hide-pairs K` holds out every triple of `K` pairs `(x, c)` of quotient and shift, as
/// [`Divide::hiding`] chooses them; the reports score those apart, as `pairs`, and their
/// held-out accuracy is of the other held-out triples, and without `--hold` the run trains
/// its whole schedule. `--hide-by numerator` or `numerator-answer` hides pairs `(a, c)` or `(a, q)` in their place;
/// the programs that split the scores by the halves of `(x, c)` refuse such a run.
/// `--decay-until N` takes the decay away after update `N`. As a run is the same bit for bit every
/// time, it is then the run without the option up to update `N`, and differs from it by the decay
/// alone after it. With `--then-decay unseen` the decay stays on the weights whose scale the scores do
/// not depend on, with `--then-decay up` on Up alone, and with `--then-decay rate` on none, while the
/// rate of those weights grows in its place, and with `--then-decay relative:F` on none, while the rate
/// keeps at `F` times its ratio to the weights' size, see [`Then`]; `N` is then a multiple of 250.
/// `--then-batch N:WINDOWS` asks that many windows of each batch after update `N`.
/// `--from DIR:UPDATE` starts after update `UPDATE` of the same run from the weights saved in `DIR`, with the
/// moments at 0, `--order N` draws the batches by `N` in place of the seed, `--freeze GROUP` holds the
/// weights of one of [`drift::groups`], and `--stop-at N` ends the run after update `N`.
/// `--longer N` puts `N` more updates at the peak rate in the middle of the schedule; the first half of it
/// stays the same bit for bit.
/// `--start S` and `--split S` take the first weights, and the halves with their hidden pairs, of another seed
/// than `--seed`, which draws the batches unless `--order` does. `--warmup N` warms up over `N` updates in place of
/// 1% of the schedule. `--save-at N,N...` names more updates to save at. `--hold 2 1` never stops a run early.
/// `--save` writes the table run's FP32 weights to `DIR` at the start and the end, and every `N`
/// updates, a multiple of 250, if given; see [`saved`].
fn recipe(args: &[String]) -> Result<()> {
    let (mut layers, mut ffn, mut updates, mut batch) = (2, 128, 10_000, 512);
    let (mut width, mut heads) = (128, 4);
    let mut activation = Activation::Silu;
    let mut trainer = Trainer::Recipe;
    let (mut rate, mut decay, mut seed) = (1e-2, 0.0, 0u64);
    let mut phases = Phases { first: false, learned: 1.0, switched: 0 };
    let (mut only, mut both, mut then, mut epochs) = (false, false, false, None::<f64>);
    let (mut save, mut save_every) = (None::<std::path::PathBuf>, 0usize);
    let (mut hold, mut hide, mut decay_until) = (None::<(f64, f64)>, 0usize, usize::MAX);
    let (mut then_decay, mut longer, mut fewer) = (Then::Nothing, 0usize, None::<(usize, usize)>);
    let (mut source, mut order, mut frozen) = (None::<(std::path::PathBuf, usize)>, None::<u64>, None::<String>);
    let mut stop_at = usize::MAX;
    let (mut warmup, mut start_seed, mut split) = (None::<usize>, None::<u64>, None::<u64>);
    let (mut save_at, mut hide_by) = (Vec::<usize>::new(), None::<String>);
    let mut i = 0;
    while i < args.len() {
        let value = || args.get(i + 1).ok_or_else(|| format!("{} needs a value", args[i]));
        match args[i].as_str() {
            "--width" => width = value()?.parse()?,
            "--heads" => heads = value()?.parse()?,
            "--layers" => layers = value()?.parse()?,
            "--ffn" => ffn = value()?.parse()?,
            "--updates" => updates = value()?.parse()?,
            "--epochs" => epochs = Some(value()?.parse()?),
            "--batch" => batch = value()?.parse()?,
            "--activation" => activation = Activation::named(value()?)?,
            "--trainer" => trainer = Trainer::named(value()?)?,
            "--rate" => rate = value()?.parse()?,
            "--decay" => decay = value()?.parse()?,
            "--decay-until" => decay_until = value()?.parse()?,
            "--then-decay" => {
                then_decay = match value()?.as_str() {
                    "unseen" => Then::Decay(Decayed::Unseen),
                    "up" => Then::Decay(Decayed::Up),
                    "rate" => Then::Rate,
                    other => match other.strip_prefix("relative:") {
                        Some(times) => Then::Relative(times.parse()?),
                        None => return Err(format!("recipe: --then-decay {other} is not known").into()),
                    },
                }
            }
            "--then-batch" => {
                let (after, windows) = value()?.split_once(':').ok_or("recipe: --then-batch takes N:WINDOWS")?;
                fewer = Some((after.parse()?, windows.parse()?));
            }
            "--from" => {
                let (dir, update) = value()?.rsplit_once(':').ok_or("recipe: --from takes DIR:UPDATE")?;
                source = Some((dir.into(), update.parse()?));
            }
            "--order" => order = Some(value()?.parse()?),
            "--freeze" => frozen = Some(value()?.clone()),
            "--stop-at" => stop_at = value()?.parse()?,
            "--longer" => longer = value()?.parse()?,
            "--seed" => seed = value()?.parse()?,
            "--start" => start_seed = Some(value()?.parse()?),
            "--split" => split = Some(value()?.parse()?),
            "--warmup" => warmup = Some(value()?.parse()?),
            "--save-at" => save_at = value()?.split(',').map(str::parse).collect::<std::result::Result<_, _>>()?,
            "--learned" => phases.learned = value()?.parse()?,
            "--save" => save = Some(value()?.into()),
            "--save-every" => save_every = value()?.parse()?,
            "--hide-pairs" => hide = value()?.parse()?,
            "--hide-by" => hide_by = Some(value()?.clone()),
            "--hold" => {
                let epochs = args.get(i + 2).ok_or("--hold needs an accuracy and a number of epochs")?;
                hold = Some((value()?.parse()?, epochs.parse()?));
                i += 3;
                continue;
            }
            flag @ ("--quotient-first" | "--quotient-only" | "--quotient-and-sum" | "--quotient-then-sum") => {
                phases.first |= flag == "--quotient-first";
                only |= flag == "--quotient-only";
                both |= flag == "--quotient-and-sum";
                then |= flag == "--quotient-then-sum";
                i += 1;
                continue;
            }
            other => return Err(format!("recipe: unknown option {other}").into()),
        }
        i += 2;
    }
    if [phases.first, only, both, then].iter().filter(|&&flag| flag).count() > 1 {
        return Err("recipe: --quotient-first, --quotient-only, --quotient-and-sum and --quotient-then-sum exclude one another".into());
    }
    if save_every % EVERY != 0 {
        return Err(format!("recipe: --save-every must be a multiple of {EVERY}").into());
    }
    if save_at.iter().any(|update| update % EVERY != 0) {
        return Err(format!("recipe: --save-at takes multiples of {EVERY}").into());
    }
    if warmup == Some(0) {
        return Err("recipe: --warmup takes at least 1 update".into());
    }
    if (start_seed.is_some() || split.is_some() || !save_at.is_empty()) && (only || both || then) {
        return Err("recipe: --start, --split and --save-at are for the table of (a / b + c) mod 97".into());
    }
    if (save.is_some() || hold.is_some() || hide > 0) && (only || both || then) {
        return Err("recipe: --save, --hold and --hide-pairs are for the table of (a / b + c) mod 97".into());
    }
    if hide > model::P * model::P {
        return Err("recipe: --hide-pairs takes at most 9,409 pairs".into());
    }
    if fewer.is_some_and(|(after, windows)| after % EVERY != 0 || windows == 0 || windows > batch) {
        return Err(format!("recipe: --then-batch takes a multiple of {EVERY} and 1 to {batch} windows").into());
    }
    let from = source.as_ref().map_or(0, |source| source.1);
    if from % EVERY != 0 {
        return Err(format!("recipe: --from takes an update that is a multiple of {EVERY}").into());
    }
    if (source.is_some() || order.is_some() || frozen.is_some() || stop_at < usize::MAX) && (phases.first || only || both || then) {
        return Err("recipe: --from, --order, --freeze and --stop-at are for the table of (a / b + c) mod 97".into());
    }
    if then_decay != Then::Nothing && decay_until % EVERY != 0 {
        return Err(format!("recipe: --then-decay needs --decay-until at a multiple of {EVERY}").into());
    }
    let shape = Shape::new(width, heads, ffn, layers).with_activation(activation).check()?;
    // The seeds of the first weights and of the halves with their hidden pairs.
    let (start_seed, split) = (start_seed.unwrap_or(seed), split.unwrap_or(seed));
    let data = match hide_by.as_deref() {
        None => Divide::hiding(split, hide),
        Some("numerator") => Divide::hiding_by(split, hide, |&[a, _, c, _]| a as usize * model::P + c as usize),
        Some("numerator-answer") => Divide::hiding_by(split, hide, |&[a, _, _, q]| a as usize * model::P + q as usize),
        Some(other) => return Err(format!("recipe: --hide-by {other} is not known").into()),
    };
    // What `shape.txt` says of them.
    let mut hidden = if hide > 0 { format!(" hide {hide}") } else { String::new() };
    if let Some(name) = &hide_by {
        println!("the hidden pairs are by {name}, not (x, c)");
        hidden += &format!(" by {name}");
    }
    let (half, p) = (data.seen.len(), model::P);
    // The run, of `E` epochs of `examples` windows if given.
    let run = |examples: usize| {
        let updates = epochs.map_or(updates, |e| (e * examples as f64 / batch as f64).ceil() as usize);
        Run { seed, batch, updates: updates + longer, longer, warmup, rate, decay, decay_until, then: then_decay, fewer, order: order.unwrap_or(seed), from, trainer }
    };
    let header = |shape: Shape| {
        println!("# Kernite BF16 {} trainer: {shape:?}, {} weights, seed {seed}, rate {rate}, decay {decay}", trainer.name(), shape.parameters());
        if decay_until < usize::MAX {
            match then_decay {
                Then::Decay(kept) => println!("the decay is that of {kept:?} alone after update {decay_until}"),
                Then::Relative(times) => println!(
                    "the decay is 0 after update {decay_until}, and the rate {times} times itself over the weights' size"
                ),
                Then::Rate => println!("the decay is 0 after update {decay_until}, and the weights' rate grows in its place"),
                Then::Nothing => println!("the decay is 0 after update {decay_until}"),
            }
        }
    };
    if only || both || then {
        let (trained, held) = data::pair_halves(&data.pairs, seed);
        let (t, h) = (trained.len(), held.len());
        let cuda = Cuda::new()?;
        if only {
            let tasks = [Task::new("a/b", &trained, &held, |row| asked(row, true))];
            let run = run(t);
            header(shape);
            println!("a / b mod {p} at b alone, of windows (a, b, 0): {t} pairs trained, {h} held out");
            println!("{batch} windows an update, {} updates, {:.0} epochs of {t} windows at most", run.updates, (run.updates * batch) as f64 / t as f64);
            return on_pairs(&cuda, shape, &run, &tasks, true);
        }
        let shape = shape.window(data::TOKENS, data::OP_POSITIONS).check()?;
        let q = p as u32;
        let tasks = [
            Task::new("a/b", &trained, &held, |[a, b, _, quotient]| op_window(a, data::OVER, b, quotient)),
            Task::new("a+b", &trained, &held, |[a, b, _, _]| op_window(a, data::PLUS, b, (a + b) % q)),
        ];
        // An epoch, the windows trained on at a time: of both tasks, or of one.
        let windows = if then { t } else { 2 * t };
        let run = run(windows);
        header(shape);
        if then {
            println!("BOS a / b q EOS mod {p}, then BOS a + b q EOS once every held-out a / b is answered, q asked at b: {t} pairs trained, {h} held out");
        } else {
            println!("BOS a / b q EOS and BOS a + b q EOS mod {p}, q asked at b: {t} pairs trained, {h} held out, both windows of each");
        }
        println!("{batch} windows an update, {} updates, {:.0} epochs of {windows} windows at most", run.updates, (run.updates * batch) as f64 / windows as f64);
        return on_pairs(&cuda, shape, &run, &tasks, !then);
    }
    let run = run(half);
    header(shape);
    println!("(a / b + c) mod {p}: {} triples, {half} in each half, {batch} windows an update", 2 * half);
    if hide > 0 {
        println!("{hide} pairs (x, c) held out whole: their {} triples, reported as pairs", data.hidden.len());
    }
    if start_seed != seed || split != seed {
        println!("the first weights are of seed {start_seed}, the halves of seed {split}");
    }
    if let Some(warmup) = warmup {
        println!("the warmup takes {warmup} updates");
    }
    if phases.first {
        let (learned, pairs) = (phases.learned, data.pairs.len());
        println!("phase 1 asks a / b mod {p} at b until {learned:.4} of the {pairs} pairs are answered, phase 2 (a / b + c) at c");
    }
    let cuda = Cuda::new()?;
    let weights = match &source {
        Some((dir, update)) => {
            println!("from update {update} of {}, batches drawn by {}", dir.display(), run.order);
            drift::saved(dir, shape, *update)?
        }
        None => data::initial(start_seed as u32, shape),
    };
    let mut model = Recipe::new(&cuda, shape, &weights, batch, SCORE_WINDOWS, EVERY)?.with_trainer(run.trainer);
    if let Some(name) = &frozen {
        let groups = drift::groups(shape);
        let (_, range) = groups.iter().find(|group| group.0 == *name).ok_or(format!("recipe: no group {name}"))?;
        println!("the weights of {name} are held");
        model.freeze(range.clone());
    }
    if let Some(dir) = &save {
        saved(dir, shape, split, &hidden, from, &model)?;
    }
    let start = Instant::now();
    let mut step = from;
    // The update of the first report of the current streak above `--hold`'s accuracy.
    let mut above = None::<usize>;
    let epoch = |step: usize| (step * batch) as f64 / half as f64;
    // The weights' root mean square at the last update with the decay.
    let mut first_size = None::<f64>;
    let last = run.updates.min(stop_at);
    while step < last {
        let n = EVERY.min(last - step);
        let quotient = phases.quotient();
        if let Then::Decay(kept) = run.then
            && step == run.decay_until
        {
            model.decay_only(kept);
        }
        let (tokens, targets, mut hyper) = run.windows(half, |i| asked(data.seen[i], quotient), step, n);
        let mut of_weights = run.grown(&hyper, step);
        if let Then::Relative(times) = run.then
            && step >= run.decay_until
        {
            let size = size(&model.weights()?[..shape.gains()]);
            let first = *first_size.get_or_insert(size);
            let faster = |by: f64| hyper.chunks(3).flat_map(|h| [h[0], (f64::from(h[1]) * by) as f32, h[2]]).collect();
            (of_weights, hyper) = (Some(faster(times * size / first)), faster(times));
        }
        model.load(&tokens, &targets, &hyper)?;
        if let Some(of_weights) = of_weights {
            model.load_hyper_of_weights(&of_weights)?;
        }
        (0..n).try_for_each(|j| model.update(j))?;
        step += n;
        if step % EVERY == 0 {
            let train = model.train_loss()? / (EVERY * run.asked(step - 1)) as f64;
            let (line, held) = phases.scores(&mut model, &data, SAMPLE.min(half), step)?;
            println!("{step:6}  train {train:.4}  {line}  {:6.1} s", start.elapsed().as_secs_f64());
            if let Some(dir) = save.as_ref().filter(|_| (save_every > 0 && step % save_every == 0) || save_at.contains(&step)) {
                saved(dir, shape, split, &hidden, step, &model)?;
            }
            if let Some((accuracy, epochs)) = hold {
                let since = if held > accuracy { *above.get_or_insert(step) } else { above = None; continue };
                if epoch(step) - epoch(since) >= epochs {
                    let (from, now) = (epoch(since), epoch(step));
                    println!("held-out above {accuracy} in every report from update {since}, epoch {from:.0}, to update {step}, epoch {now:.0}: stopped");
                    break;
                }
            } else if held >= 1.0 && hide == 0 {
                println!("every held-out triple of the report answered at update {step}, epoch {:.0}: stopped", epoch(step));
                break;
            }
        }
    }
    println!("final  {}", phases.scores(&mut model, &data, half, step)?.0);
    if let Some(dir) = &save {
        saved(dir, shape, split, &hidden, step, &model)?;
    }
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
        Some("bases") => bases::bases(&args[1..]),
        Some("spectral") => spectral::spectral(&args[1..]),
        Some("drift") => drift::drift(&args[1..]),
        Some("cause") => cause::cause(&args[1..]),
        Some("law") => law::law(&args[1..]),
        Some("analyze") => analysis::analyze(&args[1..]),
        Some("figures") => figures::export(&args[1..]),
        Some("pairs-figures") => figures::export_pairs(&args[1..]),
        Some("why") => why::why(&args[1..]),
        Some("bench") => bench(&args[1..]),
        Some("launches") => launches::launches(&args[1..]),
        Some("gemms") => launches::gemms(&args[1..]),
        Some("recipe") => recipe(&args[1..]),
        Some("recipe-bench") => recipe_bench(&args[1..]),
        _ => Err("usage: capri-milli-mixed train WIDTH HEADS FFN LAYERS UPDATES SEED [RATE [DECAY [OUT.bin]]]".into()),
    }
}
