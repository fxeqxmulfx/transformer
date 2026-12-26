//! How fast training moves the clock and the table of the pairs, and what moves them, at the models that
//! `recipe --save DIR` wrote. The parts of the scores are those of `spectral.rs`.
//!
//! A part `A` of the scores `z(θ)` is their projection on a subspace of the functions of `(a, b, c, q)`,
//! so when the weights move by `δ`, half the sum of its squares changes by `⟨Jᵀ A, δ⟩`, `J` the
//! Jacobian of the scores: one backward pass over the whole table with `A` itself as the
//! cotangent gives `Jᵀ A`, and every `δ` then costs a dot product. Divided by `A`'s sum of squares it is
//! the change of the log of `A`'s size.
//!
//! `drift path DIR OUT.jsonl RATE DECAY GAP FROM TO`: the `δ` that training took over every `GAP`
//! updates from `FROM` to `TO`, split exactly in the decay's part, `−rate · decay` times the weights that
//! each update shrank, and the loss's, the rest. The change of `A` along each is by the trapezoid
//! rule, from `Jᵀ A` at both ends; `measured` is the change itself, which the two should add up to.
//!
//! `drift steps DIR OUT.jsonl RATE DECAY SAMPLES UPDATE...`: single updates of training, resumed from
//! the weights of `UPDATE` with fresh moments and left 250 updates to settle, then one of every 7. Of
//! each update, `slope` is `⟨Jᵀ A, δ⟩`, what its move does by the first order, and `bend` the rest of
//! the measured change, what it does by the curvature of the scores in the weights.
//!
//! `drift force DIR OUT.jsonl RATE DECAY UPDATE...`: the `δ` that the loss asks for at the update:
//! AdamW's step `rate · M Jᵀ r` by the mean gradient over every triple trained on, where the
//! residual `r = (onehot − softmax) / count` is minus the loss's gradient by the scores. AdamW's
//! preconditioner `M = 1 / (√v + ε)` is read off `PROBES` batches of the run passed through the model
//! with its weights held still. As `Jᵀ` is linear, the residual splits too: `force[A][B]` is what
//! the part `B` of the residual does to the part `A` of the scores, an entry of the neural tangent
//! kernel between the two, preconditioned. `groups` splits the sum over `B` by the weights that
//! move instead. `pull` is `⟨A, r⟩` over the triples trained on, with no network between: how fast the
//! loss falls as `A` grows by itself. `kernel[A][B]` is `rate · ⟨Jᵀ Â, M Jᵀ B̂⟩` with `Â` the part over its norm:
//! how fast a push along `B` moves `A`, whatever the loss asks for.
//!
//! The rates are of the log of the root mean square, per update.

use crate::Result;
use crate::analysis::{hidden_of, index, shape_of};
use crate::data::{Divide, Row, inverses};
use crate::model::{P, Shape};
use crate::recipe::{NONE, Recipe, Trainer};
use crate::spectral::{CLOCK, ORDER, PARTS, Spectrum, TABLE, TRIPLES, candidates, over_values, scored};
use crate::{Run, Then, asked};
use kernite_cuda::Cuda;
use serde_json::{Value, json};
use std::io::Write;
use std::path::Path;

/// Windows of a backward pass, as many as training has in an update.
pub(crate) const WINDOWS: usize = 2048;
/// The batches that the preconditioner is read off, and after how many the reading starts: AdamW's
/// second moment forgets a batch in about 50.
const PROBES: usize = 1000;
const SETTLE: usize = 250;
/// Updates of one `Recipe::load`.
pub(crate) const CHUNK: usize = 250;

/// The parts that are followed: the table, the clock's shape over the wrong candidates, and its spike
/// at the answer.
pub(crate) const FOLLOWED: [&str; 3] = ["table", "shape", "spike"];
/// The parts of the residual: those three, the other functions of `(x, c, q)`, and what depends on `a`
/// and `b` beyond `x`.
pub(crate) const SOURCES: [&str; 5] = ["table", "shape", "spike", "simple", "operands"];

/// A function of `(a, b, c, q)` for every triple, less its mean over `q`.
pub(crate) type Field = Vec<f32>;

/// The value of one of [`SOURCES`] among the `parts` of the candidate at `distance` from the answer, of a
/// field whose clock is `clock` at the answer.
fn chosen(source: usize, parts: &[f64; PARTS], distance: usize, clock: f64) -> f64 {
    // The spike is the function of the clock's value at the answer alone, with mean 0.
    let spike = if distance == 0 { clock } else { -clock / ORDER as f64 };
    match source {
        0 => parts[TABLE],
        1 => parts[CLOCK] - spike,
        2 => spike,
        3 => parts[CLOCK + 1..TABLE].iter().sum(),
        _ => parts[TABLE + 1..].iter().sum(),
    }
}

/// One of [`SOURCES`] of `field`, and its sum of squares.
pub(crate) fn component(field: &[f32], spectrum: &Spectrum, inverse: &[u32], source: usize) -> (Field, f64) {
    let by_numerator = over_values(|a| {
        let mut out = vec![0f32; ORDER * P * P];
        let mut squares = 0.0;
        for b in 1..P {
            let x = a * inverse[b] as usize % P;
            for c in 0..P {
                let row = candidates(field, a, b, c);
                for (q, &value) in row.iter().enumerate() {
                    let parts = spectrum.parts([a, b, c, x], q, f64::from(value));
                    let one = chosen(source, &parts, (q + 2 * P - x - c) % P, spectrum.clock[0]);
                    out[((b - 1) * P + c) * P + q] = one as f32;
                    squares += one * one;
                }
            }
        }
        (out, squares)
    });
    let squares = by_numerator.iter().map(|(_, squares)| squares).sum();
    (by_numerator.into_iter().flat_map(|(out, _)| out).collect(), squares)
}

/// The loss's residual `(onehot − softmax) / count` of the triples trained on, 0 of the others.
fn residual(scores: &[f32], trained: &[bool], inverse: &[u32]) -> Field {
    let count = trained.iter().filter(|&&one| one).count() as f64;
    let by_numerator = over_values(|a| {
        let mut out = vec![0f32; ORDER * P * P];
        for b in 1..P {
            for c in (0..P).filter(|&c| trained[index(a, b, c)]) {
                let row = candidates(scores, a, b, c);
                let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let weights: Vec<f64> = row.iter().map(|&z| f64::from(z - top).exp()).collect();
                let sum: f64 = weights.iter().sum();
                let answer = (a * inverse[b] as usize + c) % P;
                let to = &mut out[((b - 1) * P + c) * P..][..P];
                for (q, weight) in weights.iter().enumerate() {
                    to[q] = ((f64::from(u8::from(q == answer)) - weight / sum) / count) as f32;
                }
            }
        }
        out
    });
    by_numerator.concat()
}

/// `⟨a, b⟩` over the triples marked, or over all.
fn inner(a: &[f32], b: &[f32], marked: Option<&[bool]>) -> f64 {
    let row = |at: usize| {
        let (a, b) = (&a[at * P..][..P], &b[at * P..][..P]);
        a.iter().zip(b).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum::<f64>()
    };
    let of = |a: usize| -> f64 {
        let rows = a * ORDER * P..(a + 1) * ORDER * P;
        rows.filter(|&at| marked.is_none_or(|marked| marked[at])).map(row).sum()
    };
    over_values(of).iter().sum()
}

/// A model on the GPU with the table's windows in the order of [`index`].
pub(crate) struct Reader {
    pub(crate) recipe: Recipe,
    table: Vec<Row>,
}

impl Reader {
    /// `Jᵀ field`: the gradient by the weights of the sum over the table of `field · scores`.
    pub(crate) fn transposed(&mut self, field: &[f32]) -> Result<Vec<f64>> {
        let Reader { recipe, table } = self;
        // Backward passes run at the scale of a training batch's cotangents.
        let scale = (field.iter().copied().map(f32::abs).fold(0.0, f32::max) * WINDOWS as f32).max(f32::MIN_POSITIVE);
        let mut sum: Vec<f64> = Vec::new();
        for (rows, values) in table.chunks(WINDOWS).zip(field.chunks(WINDOWS * P)) {
            let mut tokens = vec![0u32; 3 * WINDOWS];
            for (w, row) in rows.iter().enumerate() {
                (0..3).for_each(|t| tokens[t * WINDOWS + w] = row[t]);
            }
            recipe.load(&tokens, &vec![NONE; 3 * WINDOWS], &[1.0, 0.0, 1.0])?;
            let mut cotangents: Vec<f32> = values.iter().map(|value| value / scale).collect();
            cotangents.resize(WINDOWS * P, 0.0);
            let gradient = recipe.transposed_jacobian(&cotangents)?;
            sum.resize(gradient.len(), 0.0);
            sum.iter_mut().zip(&gradient).for_each(|(sum, &one)| *sum += f64::from(one) * f64::from(scale));
        }
        Ok(sum)
    }

    /// AdamW's preconditioner at these weights, `1 / (√v + ε)`, and its step per unit of the rate,
    /// `m / (√v + ε)`, both means over the batches of `run` after update `update`, the weights held still.
    pub(crate) fn preconditioner(&mut self, run: &Run, trained: &[Row], update: usize) -> Result<(Vec<f64>, Vec<f64>)> {
        let recipe = &mut self.recipe;
        let (mut mean, mut step, mut count) = (Vec::new(), Vec::new(), 0.0);
        for start in (0..PROBES).step_by(CHUNK) {
            let (tokens, targets, _) = run.windows(trained.len(), |i| asked(trained[i], false), update + start, CHUNK);
            let still: Vec<f32> = (0..CHUNK).flat_map(|_| [1.0, 0.0, 1.0]).collect();
            recipe.load(&tokens, &targets, &still)?;
            for slot in 0..CHUNK {
                recipe.update(slot)?;
                let done = start + slot + 1;
                // The first moment forgets a batch in 10.
                if done <= SETTLE || done % 5 != 0 {
                    continue;
                }
                let (first, second) = recipe.moments()?;
                let corrections = (1.0 - 0.9f64.powi(done as i32), 1.0 - 0.98f64.powi(done as i32));
                mean.resize(first.len(), 0.0);
                step.resize(first.len(), 0.0);
                for (at, (&first, &second)) in first.iter().zip(&second).enumerate() {
                    let one = 1.0 / ((f64::from(second) / corrections.1).sqrt() + 1e-8);
                    mean[at] += one;
                    step[at] += one * f64::from(first) / corrections.0;
                }
                count += 1.0;
            }
        }
        mean.iter_mut().chain(&mut step).for_each(|sum| *sum /= count);
        // The gradient of the loss points up.
        step.iter_mut().for_each(|sum| *sum = -*sum);
        Ok((mean, step))
    }
}

pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// What is read of the model at one update: its weights, `Jᵀ A` and the sum of squares of each of
/// [`FOLLOWED`].
struct State {
    weights: Vec<f64>,
    gradients: Vec<Vec<f64>>,
    squares: Vec<f64>,
}

/// The weights that `recipe --save` wrote to `dir` at `update`.
pub(crate) fn saved(dir: &Path, shape: Shape, update: usize) -> Result<Vec<f32>> {
    let bytes = std::fs::read(dir.join(format!("weights-{update}.f32")))?;
    let weights: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|&word| f32::from_le_bytes(word)).collect();
    if weights.len() != shape.parameters() {
        return Err(format!("weights-{update}.f32 holds {} weights", weights.len()).into());
    }
    Ok(weights)
}

impl State {
    /// The change of the log of the size of the part `part` of [`FOLLOWED`] when the weights move by
    /// `delta`: `⟨Jᵀ A, δ⟩ / ‖A‖²`.
    fn change(&self, part: usize, delta: &[f64]) -> f64 {
        dot(&self.gradients[part], delta) / self.squares[part]
    }
}

/// How a run trains, as far as this reads it: a constant rate, so of the updates between the
/// warmup and the cooldown.
pub(crate) struct Training {
    pub(crate) rate: f64,
    pub(crate) decay: f64,
    pub(crate) trained: Vec<Row>,
    marks: Vec<bool>,
    pub(crate) run: Run,
}

impl Training {
    /// Loads the updates `done + 1` to `done + count` after the weights of `update`, with the moments at 0
    /// there, at the peak rate and on the batches of `run`.
    pub(crate) fn load(&self, recipe: &mut Recipe, run: &Run, update: usize, done: usize, count: usize) -> Result<()> {
        let shrink = 1.0 - (self.rate * self.decay) as f32;
        let example = |i: usize| asked(self.trained[i], false);
        let (tokens, targets, _) = run.windows(self.trained.len(), example, update + done, count);
        let hyper: Vec<f32> = (done + 1..=done + count)
            .flat_map(|step| {
                let (first, second) = (1.0 - 0.9f64.powi(step as i32), 1.0 - 0.98f64.powi(step as i32));
                [shrink, (self.rate / first) as f32, second.sqrt() as f32]
            })
            .collect();
        recipe.load(&tokens, &targets, &hyper)
    }
}

pub(crate) struct Readings<'a> {
    pub(crate) cuda: &'a Cuda,
    pub(crate) dir: &'a Path,
    pub(crate) shape: Shape,
    pub(crate) table: Vec<Row>,
    pub(crate) inverse: Vec<u32>,
}

impl Readings<'_> {
    /// The model of `weights` on the GPU.
    pub(crate) fn reader_of(&self, weights: &[f32]) -> Result<Reader> {
        let recipe = Recipe::new(self.cuda, self.shape, weights, WINDOWS, 64, CHUNK)?;
        Ok(Reader { recipe, table: self.table.clone() })
    }

    /// The model at `update` on the GPU.
    fn reader(&self, update: usize) -> Result<Reader> {
        self.reader_of(&saved(self.dir, self.shape, update)?)
    }

    /// The scores of the model of `weights`, and their spectrum.
    pub(crate) fn spectrum(&self, weights: &[f32]) -> Result<(Field, Spectrum)> {
        let scores = scored(self.cuda, weights, self.shape, &self.table)?;
        let spectrum = Spectrum::new(&scores, &self.inverse);
        Ok((scores, spectrum))
    }

    /// What is read of the model in `reader`, whose weights are `weights`, and its scores and their
    /// spectrum.
    fn state(&self, reader: &mut Reader, weights: &[f32]) -> Result<(State, Field, Spectrum)> {
        let (scores, spectrum) = self.spectrum(weights)?;
        let (mut gradients, mut squares) = (Vec::new(), Vec::new());
        for source in 0..FOLLOWED.len() {
            let (part, square) = component(&scores, &spectrum, &self.inverse, source);
            gradients.push(reader.transposed(&part)?);
            squares.push(square);
        }
        let weights = weights.iter().map(|&weight| f64::from(weight)).collect();
        Ok((State { weights, gradients, squares }, scores, spectrum))
    }

    /// The same of the model saved at `update`.
    fn saved_state(&self, update: usize) -> Result<State> {
        let weights = saved(self.dir, self.shape, update)?;
        Ok(self.state(&mut self.reader(update)?, &weights)?.0)
    }
}

/// A value for each of [`FOLLOWED`].
fn followed(value: impl Fn(usize) -> Value) -> Value {
    FOLLOWED.iter().enumerate().map(|(at, name)| (name.to_string(), value(at))).collect()
}

/// The groups of weights: the table's rows, then attention and FFN of each block, and the rest.
pub(crate) fn groups(shape: Shape) -> Vec<(String, std::ops::Range<usize>)> {
    let mut groups = vec![("rows".to_string(), 0..shape.q(0))];
    for l in 0..shape.layers {
        groups.push((format!("attention{l}"), shape.q(l)..shape.up(l)));
        groups.push((format!("ffn{l}"), shape.up(l)..shape.q(l + 1)));
    }
    groups.push(("gains".to_string(), shape.gains()..shape.offsets()));
    groups.push(("offsets".to_string(), shape.offsets()..shape.parameters()));
    groups
}

/// The root mean square of each part over the table.
fn sizes(squares: &[f64]) -> Value {
    followed(|part| json!((squares[part] / (TRIPLES * P) as f64).sqrt()))
}

/// `drift path`: one line for each `gap` updates.
fn path(on: &Readings, with: &Training, [gap, from, to]: [usize; 3], file: &mut std::fs::File) -> Result<()> {
    let mut here = on.saved_state(from)?;
    for update in (from..to).step_by(gap) {
        let there = on.saved_state(update + gap)?;
        let gaps = gap as f64;
        let both = here.weights.iter().zip(&there.weights);
        let shrinks = |at: usize, (a, b): (&f64, &f64)| {
            if at < on.shape.gains() { -with.rate * with.decay * (a + b) / 2.0 } else { 0.0 }
        };
        let by_decay: Vec<f64> = both.clone().enumerate().map(|(at, ends)| shrinks(at, ends)).collect();
        let by_loss: Vec<f64> = both.zip(&by_decay).map(|((a, b), decay)| (b - a) / gaps - decay).collect();
        let rates = followed(|part| {
            let of = |delta: &[f64]| (here.change(part, delta) + there.change(part, delta)) / 2.0;
            let measured = (there.squares[part] / here.squares[part]).ln() / 2.0 / gaps;
            json!({"loss": of(&by_loss), "decay": of(&by_decay), "measured": measured})
        });
        writeln!(file, "{}", json!({"update": update, "gap": gap, "size": sizes(&here.squares), "path": rates}))?;
        here = there;
    }
    Ok(())
}

/// `drift steps`: one line for each sampled update.
fn steps(on: &Readings, with: &Training, samples: usize, update: usize, file: &mut std::fs::File) -> Result<()> {
    const BETWEEN: usize = 7;
    let mut reader = on.reader(update)?;
    with.load(&mut reader.recipe, &with.run, update, 0, SETTLE)?;
    (0..SETTLE).try_for_each(|slot| reader.recipe.update(slot))?;
    for sample in 0..samples {
        let done = SETTLE + sample * BETWEEN;
        let before = reader.recipe.weights()?;
        let (here, _, _) = on.state(&mut reader, &before)?;
        with.load(&mut reader.recipe, &with.run, update, done, BETWEEN)?;
        reader.recipe.update(0)?;
        let after = reader.recipe.weights()?;
        let (scores, spectrum) = on.spectrum(&after)?;
        let delta: Vec<f64> = after.iter().zip(&before).map(|(a, b)| f64::from(*a) - f64::from(*b)).collect();
        let rates = followed(|part| {
            let square = component(&scores, &spectrum, &on.inverse, part).1;
            let (slope, measured) = (here.change(part, &delta), (square / here.squares[part]).ln() / 2.0);
            json!({"slope": slope, "bend": measured - slope, "measured": measured})
        });
        writeln!(file, "{}", json!({"update": update, "after": done, "size": sizes(&here.squares), "step": rates}))?;
        (1..BETWEEN).try_for_each(|slot| reader.recipe.update(slot))?;
    }
    Ok(())
}

/// `drift force`: one line.
fn force(on: &Readings, with: &Training, update: usize, file: &mut std::fs::File) -> Result<()> {
    let mut reader = on.reader(update)?;
    let (here, scores, spectrum) = on.state(&mut reader, &saved(on.dir, on.shape, update)?)?;
    let residual = residual(&scores, &with.marks, &on.inverse);
    let wanted = Spectrum::new(&residual, &on.inverse);
    let pull = followed(|part| {
        json!(inner(&component(&scores, &spectrum, &on.inverse, part).0, &residual, Some(&with.marks)))
    });
    let mut pushes = Vec::new();
    for source in 0..SOURCES.len() {
        pushes.push(reader.transposed(&component(&residual, &wanted, &on.inverse, source).0)?);
    }
    let raw = reader.transposed(&residual)?;
    let (preconditioner, step) = reader.preconditioner(&with.run, &with.trained, update)?;
    let by = |push: &[f64]| -> Vec<f64> { push.iter().zip(&preconditioner).map(|(g, m)| with.rate * g * m).collect() };
    let (pushes, whole): (Vec<Vec<f64>>, _) = (pushes.iter().map(|push| by(push)).collect(), by(&raw));
    let force = followed(|part| {
        let of = |delta: &[f64]| here.change(part, delta);
        let mut row: Value =
            SOURCES.iter().zip(&pushes).map(|(name, push)| (name.to_string(), json!(of(push)))).collect();
        row["all"] = json!(of(&whole));
        // The same from AdamW's own steps on the batches, which the moments of one batch tie together.
        row["batches"] = json!(with.rate * of(&step));
        row["unpreconditioned"] = json!(of(&raw));
        row
    });
    let kernel = followed(|part| {
        let one = |other: usize| {
            let (a, b) = (&here.gradients[part], &here.gradients[other]);
            let sum: f64 = a.iter().zip(b).zip(&preconditioner).map(|((a, b), m)| a * b * m).sum();
            with.rate * sum / (here.squares[part] * here.squares[other]).sqrt()
        };
        followed(|other| json!(one(other)))
    });
    let of_groups = followed(|part| {
        let one = |range: std::ops::Range<usize>| {
            dot(&here.gradients[part][range.clone()], &whole[range]) / here.squares[part]
        };
        groups(on.shape).into_iter().map(|(name, range)| (name, json!(one(range)))).collect()
    });
    let line = json!({"update": update, "size": sizes(&here.squares), "pull": pull, "force": force, "groups": of_groups,
        "kernel": kernel});
    writeln!(file, "{line}")?;
    Ok(())
}

/// The runs that `recipe --save` wrote to `dir`, and how they train.
pub(crate) fn opened<'a>(cuda: &'a Cuda, dir: &'a Path, rate: f64, decay: f64) -> Result<(Readings<'a>, Training)> {
    let (shape, seed) = shape_of(dir)?;
    let data = Divide::hiding(seed, hidden_of(dir)?);
    let mut marks = vec![false; TRIPLES];
    data.seen.iter().for_each(|row| marks[index(row[0] as usize, row[1] as usize, row[2] as usize)] = true);
    let mut table: Vec<Row> = data.seen.iter().chain(&data.held).copied().collect();
    table.sort_unstable_by_key(|row| index(row[0] as usize, row[1] as usize, row[2] as usize));
    let run = Run {
        seed,
        batch: WINDOWS,
        updates: 0,
        longer: 0,
        warmup: None,
        rate,
        decay,
        decay_until: usize::MAX,
        then: Then::Nothing,
        fewer: None,
        order: seed,
        from: 0,
        trainer: Trainer::Recipe,
    };
    let with = Training { rate, decay, trained: data.seen, marks, run };
    Ok((Readings { cuda, dir, shape, table, inverse: inverses() }, with))
}

pub fn drift(args: &[String]) -> Result<()> {
    let [mode, dir, out, rate, decay, rest @ ..] = args else {
        return Err("usage: drift path|steps|force DIR OUT.jsonl RATE DECAY ...".into());
    };
    let numbers = rest.iter().map(|text| text.parse()).collect::<std::result::Result<Vec<usize>, _>>()?;
    let cuda = Cuda::new()?;
    let (on, with) = opened(&cuda, Path::new(dir), rate.parse()?, decay.parse()?)?;
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(out)?;
    match (mode.as_str(), &numbers[..]) {
        ("path", &[gap, from, to]) if gap > 0 => path(&on, &with, [gap, from, to], &mut file),
        ("steps", [samples, updates @ ..]) => {
            updates.iter().try_for_each(|&update| steps(&on, &with, *samples, update, &mut file))
        }
        ("force", updates) => updates.iter().try_for_each(|&update| force(&on, &with, update, &mut file)),
        _ => Err("usage: drift path ... GAP FROM TO | steps ... SAMPLES UPDATE... | force ... UPDATE...".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The five sources of scores without structure add up to them and are orthogonal.
    #[test]
    fn the_sources_add_up_to_the_field() {
        let inverse = inverses();
        let noise = |seed: usize| crate::data::mix64(seed as u64) as f64 / u64::MAX as f64 - 0.5;
        let rows = over_values(|a| {
            let mut out = Vec::with_capacity(ORDER * P * P);
            for b in 1..P {
                let x = a * inverse[b] as usize % P;
                for c in 0..P {
                    let value = |q: usize| {
                        noise(index(a, b, c) * P + q)
                            + noise(1 << 40 | (x * P + c) * P + q)
                            + 3.0 * noise(2 << 40 | (q + 2 * P - x - c) % P)
                    };
                    let mean = (0..P).map(value).sum::<f64>() / P as f64;
                    out.extend((0..P).map(|q| (value(q) - mean) as f32));
                }
            }
            out
        });
        let field = rows.concat();
        let spectrum = Spectrum::new(&field, &inverse);
        let mut rest = field.clone();
        let mut squares = 0.0;
        for source in 0..SOURCES.len() {
            let (part, square) = component(&field, &spectrum, &inverse, source);
            let along = inner(&part, &field, None);
            assert!((along / square - 1.0).abs() < 1e-4, "{}: {along} of {square}", SOURCES[source]);
            rest.iter_mut().zip(&part).for_each(|(rest, part)| *rest -= part);
            squares += square;
        }
        assert!((squares / inner(&field, &field, None) - 1.0).abs() < 1e-5);
        assert!(rest.iter().all(|value| value.abs() < 1e-4));
    }

    /// The groups of weights are all of them, each once.
    #[test]
    fn the_groups_are_all_weights() {
        let shape = Shape::new(128, 4, 128, 4);
        let mut next = 0;
        for (name, range) in groups(shape) {
            assert_eq!(range.start, next, "{name}");
            next = range.end;
        }
        assert_eq!(next, shape.parameters());
    }
}
