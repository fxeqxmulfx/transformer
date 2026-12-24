//! Controls that the review of the track asked for: the derived push against the true first gradient, the couplings of three waves in the
//! slopes, and starts trained with a part of the first loss taken away, untouched or moved along the self copy alone.

use super::degree::folded;
use super::forms::{self, basis, centered, form_slopes, weighted, within};
use super::graph::Matrix;
use super::push::{ODD, both_halves, pushed_by, unit, wanted};
use super::reading::{self, correlation, mean_error};
use super::{FREQUENCIES, Fourier, ORDER, PLAIN, Start, Weights, file_name, load, log, seeds, shape, wide};
use crate::Result;
use crate::data::{self, P, Random, Row};
use crate::engine::{Engine, State};
use crate::race_causes::host::{Host, normalized, through_norm, turned};
use crate::waves;
use kernite_cuda::Cuda;
use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

/// Numbers by name, in the order in which the names came.
#[derive(Default)]
struct Columns(Vec<(String, Vec<f64>)>);

impl Columns {
    fn add(&mut self, name: String, value: f64) {
        match self.0.iter_mut().find(|(own, _)| *own == name) {
            Some((_, column)) => column.push(value),
            None => self.0.push((name, vec![value])),
        }
    }

    fn show(&self) {
        self.0.iter().for_each(|(name, column)| println!("{name},{},{}", column.len(), mean_error(column)));
    }
}

/// `sensitivity first SEEDS RECIPE`: the cosine between the first stride of the push, of the odd half of the activation alone and of both, and the
/// sign of the true gradient at the first weights, over the whole table and over the first minibatch.
pub fn first(starts: &str, recipe: &str) -> Result<()> {
    let (shape, fourier) = (shape(), Fourier::new());
    let halves = both_halves();
    println!("means of the slope and of the bend of the activation: {halves:.3?}");
    let mut columns = Columns::default();
    for seed in seeds(starts)? {
        let start = Start::new(seed, recipe, shape, &fourier)?;
        let whole = Start::new(seed, &format!("{recipe}+whole"), shape, &fourier)?;
        let host = Host::new(shape, start.params.clone());
        let mut table = vec![0.0f32; start.params.len()];
        for part in whole.cells.chunks(whole.cells.len().div_ceil(4)) {
            let share = part.len() as f32 / whole.cells.len() as f32;
            table.iter_mut().zip(host.gradient(part)).for_each(|(sum, slope)| *sum += share * slope);
        }
        let batch = host.gradient(&start.batches(1)[0]);
        let weights = Weights::new(&start.params, shape);
        for (name, halves) in [("odd half", ODD), ("both halves", halves)] {
            let push = pushed_by(&weights, 0.01, halves);
            let ways = [
                ("Up", shape.up(0)..shape.down(0), &push.up.values, &weights.up.values),
                ("Down", shape.down(0)..shape.parameters(), &push.down.values, &weights.down.values),
                ("rows", 0..shape.up(0), &push.rows, &weights.rows),
            ];
            for (part, range, last, first) in ways {
                let way: Vec<f64> = first.iter().zip(last).map(|(first, last)| first - last).collect();
                for (cells, gradient) in [("the whole table", &table), ("a minibatch", &batch)] {
                    let signs: Vec<f64> =
                        gradient[range.clone()].iter().map(|slope| f64::from(slope.signum())).collect();
                    columns.add(format!("{part}: {name} and {cells}"), cosine(&way, &signs));
                }
            }
        }
    }
    columns.show();
    Ok(())
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(left, right)| left * right).sum()
}

fn cosine(left: &[f64], right: &[f64]) -> f64 {
    dot(left, right) / (dot(left, left) * dot(right, right)).sqrt()
}

/// What the units read of every frequency 0 to 48 through the numerator and the divisor, and what they write: complex rows.
struct Read {
    numerator: Vec<Matrix>,
    divisor: Vec<Matrix>,
    candidate: Vec<Matrix>,
}

/// `J x` on every row, or its inverse.
fn turn(rows: &Matrix, sign: f64) -> Matrix {
    let values = rows.values.chunks_exact(2).flat_map(|pair| [-sign * pair[1], sign * pair[0]]).collect();
    Matrix::new(rows.rows, rows.columns, values)
}

impl Read {
    fn new(weights: &Weights, fourier: &Fourier) -> Self {
        let mut read = Self { numerator: Vec::new(), divisor: Vec::new(), candidate: Vec::new() };
        for frequency in 0..=FREQUENCIES {
            let wave = fourier.wave(&weights.rows, frequency);
            let mut found: [Matrix; 3] = std::array::from_fn(|_| Matrix::zeros(2, weights.up.columns));
            found[0].add_product(&wave, &weights.up);
            found[1].add_product(&turn(&wave, 1.0), &weights.up);
            found[2].add_product_back(&wave, &weights.down);
            let [numerator, divisor, candidate] = found;
            read.numerator.push(numerator);
            read.divisor.push(divisor);
            read.candidate.push(candidate);
        }
        read
    }

    /// The factor `z` of the coupling `Re Σ_i x_j(i) z(i)`: `z = y_l conj ŵ_k` with `l = k − j`, or, for `sum`, the conjugate of `y_l conj ŵ_k` with
    /// `l = k + j`. `from` names `y` and `other` the frequency `l` of `0..96`, which above 48 is the conjugate of `96 − l`.
    fn factor(&self, from: &[Matrix], other: usize, own: usize, sum: bool) -> Matrix {
        let sign = if other > FREQUENCIES { -1.0 } else { 1.0 };
        let (first, second) = (&from[folded(other)], &self.candidate[own]);
        let units = first.columns;
        let mut out = Matrix::zeros(2, units);
        for unit in 0..units {
            let (a, b) = (first.values[unit], sign * first.values[units + unit]);
            let (c, d) = (second.values[unit], -second.values[units + unit]);
            out.values[unit] = a * c - b * d;
            out.values[units + unit] = (a * d + b * c) * if sum { -1.0 } else { 1.0 };
        }
        out
    }
}

/// The slope of `Re Σ_i x_j(i) z(i)` in the wave `j` of the table; `x` is what the units read through the divisor when `divisor`.
fn along(up: &Matrix, factor: &Matrix, divisor: bool) -> Matrix {
    let mut out = Matrix::zeros(2, up.rows);
    out.add_product_back(factor, up);
    out.values[up.rows..].iter_mut().for_each(|value| *value = -*value);
    if divisor { turn(&out, -1.0) } else { out }
}

/// The couplings `x_j y_l conj ŵ_k`, by whether `x` and `y` are read through the divisor.
const COUPLINGS: [(&str, bool, bool); 4] =
    [("u u w", false, false), ("v v w", true, true), ("u v w", false, true), ("v u w", true, false)];

/// `sensitivity couplings DIR UPDATES SEEDS RECIPE`: the cosine between the slope of `F_k` in the wave `j` of the table and the direction that a coupling of the
/// waves `j`, `l` and `k` would give it, for `l = k − j`, `l = k + j` and an `l` drawn at random; the unit is a network. Then what
/// `relations` reads of such a direction: its share in the plane of `l`, which is nearly the chance.
pub fn couplings(directory: &Path, updates: usize, starts: &str, recipe: &str) -> Result<()> {
    let (shape, fourier) = (shape(), Fourier::new());
    let count = FREQUENCIES - 1;
    let mut columns = Columns::default();
    for seed in seeds(starts)? {
        let start = Start::new(seed, recipe, shape, &fourier)?;
        let weights = Weights::new(&start.params, shape);
        let read = Read::new(&weights, &fourier);
        let (_, slopes) = load(&file_name(directory, recipe, updates, seed))?;
        let mut random = Random(0x636f75706c650000 + u64::from(seed));
        let mut own = Columns::default();
        for (place, slope) in centered(slopes[..count].to_vec()).iter().enumerate() {
            let (frequency, slope) = (place + 1, wide(&slope[..shape.up(0)]));
            for other in (1..=count).filter(|other| *other != frequency) {
                let wave = fourier.wave(&slope, other).values;
                for sum in [false, true] {
                    let third = if sum { frequency + other } else { (frequency + ORDER - other) % ORDER };
                    if [0, FREQUENCIES].contains(&folded(third)) {
                        continue;
                    }
                    let chance = loop {
                        let chance = 1 + (random.next() % count as u64) as usize;
                        if ![folded(third), frequency, other].contains(&chance) {
                            break chance;
                        }
                    };
                    for (name, divisor, second) in COUPLINGS {
                        let from = if second { &read.divisor } else { &read.numerator };
                        for (which, third) in [(if sum { "k + j" } else { "k - j" }, third), ("any other", chance)] {
                            let way = along(&weights.up, &read.factor(from, third, frequency, sum), divisor);
                            let near = cosine(&wave, &way.values);
                            own.add(format!("{name} l = {which}: cosine"), near);
                            own.add(format!("{name} l = {which}: share of the square"), near * near);
                            if name == "u u w" && place % 8 == 0 {
                                let plane = fourier.wave(&weights.rows, folded(third));
                                let four = [plane.values.clone(), turn(&plane, 1.0).values].concat();
                                let plane = basis(four.chunks_exact(shape.width).map(<[f64]>::to_vec).collect());
                                let held: f64 =
                                    way.values.chunks_exact(shape.width).map(|half| within(&plane, half)).sum();
                                own.add(
                                    "what `relations` reads of a pure u u w in the plane of l".into(),
                                    held / forms::power(&way.values),
                                );
                            }
                        }
                    }
                }
            }
        }
        for (name, column) in own.0 {
            columns.add(name, column.iter().sum::<f64>() / column.len() as f64);
        }
    }
    println!("coupling,networks,mean");
    columns.0.iter().for_each(|(name, column)| {
        let count = column.len() as f64;
        let mean = column.iter().sum::<f64>() / count;
        let error = (column.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / (count - 1.0) / count).sqrt();
        println!("{name},{count},{mean:.4} ± {error:.4}");
    });
    Ok(())
}

/// The losses: `as-is`; `answer-a`, the class `q = a` out of the softmax wherever it is wrong; `vote-a` and `vote-b`, the
/// logits less `⟨r_a, r_q⟩` or less `⟨J r_b, r_q⟩`, the vote of one number, taken as a constant; `cut-a`, `vote-a` whose gradient does not reach the
/// rows through `⟨r_a, r_q⟩` either: the logits of a network that reads out `J r_b` and the block alone.
const LOSSES: [&str; 5] = ["as-is", "answer-a", "vote-a", "vote-b", "cut-a"];

/// `⟨r_a, r_q⟩` or `⟨J r_b, r_q⟩` for every pair of numbers.
fn votes(table: &[f32], width: usize, loss: &str) -> Vec<f32> {
    let (rows, _) = normalized(table, width);
    let first = if loss == "vote-b" { turned(&rows) } else { rows.clone() };
    let vote = |first: &[f32]| -> Vec<f32> {
        rows.chunks_exact(width).map(|row| row.iter().zip(first).map(|(row, first)| row * first).sum()).collect()
    };
    first.chunks_exact(width).flat_map(vote).collect()
}

/// The gradient of the mean loss of a batch in the logits.
fn errors(loss: &str, mut logits: Vec<f32>, batch: &[Row], votes: &[f32]) -> Vec<f32> {
    for (row, &[a, b, label]) in logits.chunks_exact_mut(P).zip(batch) {
        match loss {
            "answer-a" if a != label => row[a as usize] = f32::NEG_INFINITY,
            "vote-a" | "vote-b" | "cut-a" => {
                let number = if loss == "vote-b" { b } else { a } as usize;
                row.iter_mut().zip(&votes[number * P..]).for_each(|(value, vote)| *value -= vote);
            }
            _ => {}
        }
        let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        row.iter_mut().for_each(|value| *value = (*value - top).exp());
        let scale = 1.0 / (row.iter().sum::<f32>() * batch.len() as f32);
        row.iter_mut().for_each(|value| *value *= scale);
        row[label as usize] -= 1.0 / batch.len() as f32;
    }
    logits
}

/// What the errors of a batch send to the table through the votes `⟨r_a, r_q⟩` alone.
fn through_vote(table: &[f32], width: usize, errors: &[f32], batch: &[Row]) -> Vec<f32> {
    let (rows, scales) = normalized(table, width);
    let mut by_number = vec![0.0f32; P * P];
    for (row, &[a, _, _]) in errors.chunks_exact(P).zip(batch) {
        by_number[a as usize * P..][..P].iter_mut().zip(row).for_each(|(sum, error)| *sum += error);
    }
    let mut slopes = vec![0.0f32; P * width];
    for (place, &error) in by_number.iter().enumerate() {
        let (a, q) = (place / P, place % P);
        add_scaled(&mut slopes[a * width..][..width], &rows[q * width..][..width], error);
        add_scaled(&mut slopes[q * width..][..width], &rows[a * width..][..width], error);
    }
    for ((slope, row), &scale) in slopes.chunks_exact_mut(width).zip(rows.chunks_exact(width)).zip(&scales) {
        through_norm(row, scale, slope);
    }
    slopes
}

fn add_scaled(sum: &mut [f32], row: &[f32], factor: f32) {
    sum.iter_mut().zip(row).for_each(|(sum, value)| *sum += factor * value);
}

/// The weights after each of the updates `reads`, trained on the graphics card with one of `LOSSES`.
fn trained(
    engine: &mut Engine,
    first: &[f32],
    batches: &[Vec<Row>],
    reads: &[usize],
    loss: &str,
) -> Result<Vec<Vec<f32>>> {
    if loss == "as-is" {
        return super::on_card(engine, first, batches, reads);
    }
    let (zeros, shape) = (vec![0.0; first.len()], shape());
    let state = State { params: first.to_vec(), moments: zeros.clone(), variances: zeros, maxima: Vec::new(), step: 0 };
    engine.restore(&state)?;
    let mut found = Vec::new();
    for (place, batch) in batches.iter().enumerate() {
        engine.forward(batch)?;
        let table = if loss == "answer-a" { Vec::new() } else { engine.weights()?[..shape.up(0)].to_vec() };
        let votes = votes(&table, shape.width, loss);
        let errors = errors(loss, engine.read_logits(batch.len())?, batch, &votes);
        engine.backward_logits(&errors)?;
        if loss == "cut-a" {
            let mut gradient = engine.gradient()?;
            let through = through_vote(&table, shape.width, &errors, batch);
            gradient.iter_mut().zip(through).for_each(|(slope, vote)| *slope -= vote);
            engine.set_gradient(&gradient)?;
        }
        engine.update(PLAIN)?;
        if reads.contains(&(place + 1)) {
            found.push(engine.weights()?);
        }
    }
    Ok(found)
}

/// `way` less what of it lies along the others.
fn without(way: &[f32], others: &[&Vec<f32>]) -> Vec<f32> {
    let mut way = wide(way);
    let others = basis(others.iter().map(|other| wide(other)).collect());
    for _ in 0..2 {
        for other in &others {
            let along = dot(&way, other);
            way.iter_mut().zip(other).for_each(|(way, other)| *way -= along * other);
        }
    }
    way.into_iter().map(|value| value as f32).collect()
}

/// The ways of length 1 in `Up` and `Down`, by kind, for the waves of `wanted`: `against-copy` lowers the self copy and holds the sizes of `û`, `v̂` and `ŵ` to first
/// order, `with-copy` is the same way back, `size` raises `ln|û|² + ln|ŵ|²` and holds the copy, `own` is random inside the planes of the wave.
fn ways(start: &Start, seed: u32, fourier: &Fourier, kinds: &[&str]) -> Result<Vec<(String, usize, Vec<f32>)>> {
    let shape = shape();
    let weights = Weights::new(&start.params, shape);
    let slopes = |name: &str| -> Result<Vec<Vec<f32>>> {
        let mut all = form_slopes(&weights, fourier, name)?;
        all.iter_mut().for_each(|way| way[..shape.up(0)].fill(0.0));
        Ok(all)
    };
    let [copy, numerator, divisor, candidate] =
        [slopes("self-copy")?, slopes("numerator")?, slopes("divisor")?, slopes("candidate")?];
    let mut all = Vec::new();
    for frequency in wanted(seed, 2) {
        let at = frequency - 1;
        let sizes = [&numerator[at], &divisor[at], &candidate[at]];
        for &kind in kinds {
            let way = match kind {
                "with-copy" => without(&copy[at], &sizes),
                "against-copy" => without(&copy[at], &sizes).into_iter().map(|value| -value).collect(),
                "size" => {
                    let sum: Vec<f32> = numerator[at].iter().zip(&candidate[at]).map(|(u, w)| u + w).collect();
                    without(&sum, &[&copy[at]])
                }
                "own" => {
                    let wave = fourier.wave(&weights.rows, frequency).values;
                    let mut random = Random(u64::from(seed) * 1000 + frequency as u64);
                    let mut way = vec![0.0; start.params.len()];
                    for unit in 0..shape.hidden {
                        let dice = random.normals(4, 1.0);
                        for channel in 0..shape.width {
                            let (real, imaginary) = (wave[channel] as f32, wave[shape.width + channel] as f32);
                            way[shape.up(0) + channel * shape.hidden + unit] = dice[0] * real + dice[1] * imaginary;
                            way[shape.down(0) + unit * shape.width + channel] = dice[2] * real + dice[3] * imaginary;
                        }
                    }
                    way
                }
                _ => return Err(format!("no way is called {kind}").into()),
            };
            all.push((kind.to_string(), frequency, unit(way)));
        }
    }
    Ok(all)
}

/// `sensitivity losses OUT.csv UPDATES SEEDS RECIPE LOSS,... KIND,... STEP`: trains the starts with every loss, as they are (`base`) and moved by a
/// way of length `STEP` of each of the other kinds (`ways`). The runs are called `LOSS:base/SEED` and `LOSS:KIND-FREQUENCY/SEED`.
pub fn losses(out: &Path, updates: &str, starts: &str, recipe: &str, words: [&str; 3]) -> Result<()> {
    let [losses, kinds, step] = words;
    let (shape, fourier, step) = (shape(), Fourier::new(), step.parse::<f32>()?);
    let mut reads: Vec<usize> = updates.split(',').map(str::parse).collect::<std::result::Result<_, _>>()?;
    reads.sort_unstable();
    if let Some(loss) = losses.split(',').find(|loss| !LOSSES.contains(loss)) {
        return Err(format!("no loss is called {loss}").into());
    }
    let (mut file, done) = log(out)?;
    let cuda = Cuda::new()?;
    let mut engine = Engine::new(&cuda, shape, &data::initial(1, shape.width, shape.depth, shape.hidden))?;
    for seed in seeds(starts)? {
        let start = Start::new(seed, recipe, shape, &fourier)?;
        let batches = start.batches(*reads.last().ok_or("no updates")?);
        let mut jobs = Vec::new();
        if kinds.split(',').any(|kind| kind == "base") {
            jobs.push(("base".to_string(), start.params.clone()));
        }
        let moved: Vec<&str> = kinds.split(',').filter(|kind| *kind != "base").collect();
        if !moved.is_empty() {
            for (kind, frequency, way) in ways(&start, seed, &fourier, &moved)? {
                let first = start.params.iter().zip(&way).map(|(own, way)| own + step * way).collect();
                jobs.push((format!("{kind}-{frequency}"), first));
            }
        }
        for loss in losses.split(',') {
            for (kind, first) in &jobs {
                let run = format!("{loss}:{kind}/{seed}");
                if done.contains(&run) {
                    continue;
                }
                let found = trained(&mut engine, first, &batches, &reads, loss)?;
                let row =
                    |(params, &update): (&Vec<f32>, &usize)| waves::rows(&run, update, params, shape).join("\n") + "\n";
                file.write_all(found.iter().zip(&reads).map(row).collect::<String>().as_bytes())?;
            }
        }
    }
    Ok(())
}

/// `sensitivity dose SEEDS RECIPE KIND,... STEP NAME=WEIGHT,...`: by how many deviations over the 47 waves of the network a way moves the self copy, the sizes of `û` and `ŵ` and the formula of its wave.
pub fn dose(starts: &str, recipe: &str, kinds: &str, step: f32, formula: &str) -> Result<()> {
    let (shape, fourier) = (shape(), Fourier::new());
    let measures = ["self-copy=1", "numerator=1,candidate=1", formula].map(weighted);
    let kinds: Vec<&str> = kinds.split(',').collect();
    let mut columns = Columns::default();
    for seed in seeds(starts)? {
        let start = Start::new(seed, recipe, shape, &fourier)?;
        let read = |params: &[f32], measure: &Result<Vec<f64>>| -> Result<Vec<f64>> {
            let measure = measure.as_ref().map_err(ToString::to_string)?;
            forms::values(&Weights::new(params, shape), &fourier, measure)
        };
        let before: Vec<Vec<f64>> =
            measures.iter().map(|measure| read(&start.params, measure)).collect::<Result<_>>()?;
        for (kind, frequency, way) in ways(&start, seed, &fourier, &kinds)? {
            let first: Vec<f32> = start.params.iter().zip(&way).map(|(own, way)| own + step * way).collect();
            for ((name, measure), before) in ["self copy", "sizes", "formula"].iter().zip(&measures).zip(&before) {
                let after = read(&first, measure)?;
                let mean = before.iter().sum::<f64>() / before.len() as f64;
                let square = before.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / before.len() as f64;
                let change = after[frequency - 1] - before[frequency - 1];
                columns.add(format!("{kind}: {name}"), change / square.sqrt());
            }
        }
    }
    columns.show();
    Ok(())
}

/// `sensitivity lost FILE.csv SCORES.csv NAME=WEIGHT,...`: of the runs of `losses`: how minus the self copy and the formula of the first weights
/// correlate with the strengths under every loss, how alike these are to those of the untouched loss, and what the ways do to the
/// strength of their wave, less what they do to the other waves.
pub fn lost(file: &Path, scores: &Path, formula: &str) -> Result<()> {
    let (all, scores) = (reading::outcomes(file)?, forms::scores(scores)?);
    let formulas = [("minus the self copy", weighted("self-copy=-1")?), ("the formula", weighted(formula)?)];
    let mut columns = Columns::default();
    for (run, outcomes) in &all {
        let (name, seed) = run.split_once('/').ok_or("a run is NAME/SEED")?;
        let (loss, kind) = name.split_once(':').ok_or("a run is LOSS:KIND/SEED")?;
        for (update, outcome) in outcomes {
            let at = |run: String| all.get(&run).and_then(|run| run.get(update));
            if let Some((kind, frequency)) = kind.rsplit_once('-') {
                let place = frequency.parse::<usize>()? - 1;
                let Some(before) = at(format!("{loss}:base/{seed}")) else { continue };
                let changes: Vec<f64> =
                    outcome.strength.iter().zip(&before.strength).map(|(after, before)| after - before).collect();
                let others = (changes.iter().sum::<f64>() - changes[place]) / (changes.len() - 1) as f64;
                columns.add(format!("{update} {loss}: change by {kind}"), changes[place] - others);
                let share = outcome.table[place] - before.table[place];
                columns.add(format!("{update} {loss}: change of the logarithm of the table share by {kind}"), share);
                let won = if before.wins[place] > 0.0 { "won" } else { "lost" };
                columns.add(format!("{update} {loss}: {kind}: wins of those that {won} before"), outcome.wins[place]);
                continue;
            }
            if let Some(rows) = scores.iter().find(|(run, _)| run.ends_with(&format!("/{seed}"))).map(|(_, rows)| rows)
            {
                for (name, weights) in &formulas {
                    let score: Vec<f64> = rows.iter().map(|row| dot(row, weights)).collect();
                    columns.add(format!("{update} {loss}: {name}"), correlation(&score, &outcome.strength));
                }
            }
            if let Some(whole) = at(format!("as-is:base/{seed}")).filter(|_| loss != "as-is") {
                columns.add(
                    format!("{update} {loss}: strengths and the untouched ones"),
                    correlation(&outcome.strength, &whole.strength),
                );
            }
            let mean = outcome.strength.iter().sum::<f64>() / outcome.strength.len() as f64;
            columns.add(format!("{update} {loss}: mean strength"), mean);
        }
    }
    columns.0.sort_by(|one, other| one.0.cmp(&other.0));
    columns.show();
    Ok(())
}

/// `sensitivity raw OUT.csv UPDATE NAME SEEDS FILE-WITH-{S}`: the strengths of networks whose weights are a bare file of FP32 numbers, as the track `fit-learned` keeps them.
pub fn raw(out: &Path, update: usize, name: &str, starts: &str, file: &str) -> Result<()> {
    let (mut log, done) = log(out)?;
    let mut twice = BTreeMap::new();
    for seed in seeds(starts)? {
        let bytes = std::fs::read(file.replace("{S}", &seed.to_string()))?;
        let params: Vec<f32> =
            bytes.chunks_exact(4).map(|four| f32::from_le_bytes([four[0], four[1], four[2], four[3]])).collect();
        if params.len() != shape().parameters() {
            return Err(format!("{} numbers are no network", params.len()).into());
        }
        if let Some(other) = twice.insert(params[0].to_bits(), seed) {
            return Err(format!("{seed} and {other} are one network").into());
        }
        let run = format!("{name}/{seed}");
        if !done.contains(&run) {
            writeln!(log, "{}", waves::rows(&run, update, &params, shape()).join("\n"))?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A coupling is linear in the wave `j`: its value is the product of the wave with its slope.
    #[test]
    fn the_slope_of_a_coupling_gives_its_value() -> Result<()> {
        let (shape, fourier) = (shape(), Fourier::new());
        let weights = Weights::new(&Start::new(1001, "equal", shape, &fourier)?.params, shape);
        let read = Read::new(&weights, &fourier);
        let (own, other) = (31, 20);
        for sum in [false, true] {
            let third = if sum { own + other } else { own - other };
            for (name, divisor, second) in COUPLINGS {
                let from = if second { &read.divisor } else { &read.numerator };
                let factor = read.factor(from, third, own, sum);
                let first = if divisor { &read.divisor } else { &read.numerator };
                let (x, z) = (&first[other].values, &factor.values);
                let value: f64 = (0..128).map(|unit| x[unit] * z[unit] - x[128 + unit] * z[128 + unit]).sum();
                let slope = along(&weights.up, &factor, divisor);
                let back = dot(&slope.values, &fourier.wave(&weights.rows, other).values);
                assert!((value - back).abs() < 1e-6 * value.abs().max(1.0), "{name} {sum}: {value} {back}");
            }
        }
        Ok(())
    }

    /// The even half of the activation gives the first loss the sum over `a` of `u(a)² w(a)`, which is the couplings `u u w` of all waves with `j + l = k`.
    #[test]
    fn the_square_of_what_is_read_couples_three_waves() -> Result<()> {
        let (shape, fourier) = (shape(), Fourier::new());
        let weights = Weights::new(&Start::new(1001, "plain", shape, &fourier)?.params, shape);
        let read = Read::new(&weights, &fourier);
        let by_number = |waves: &[Matrix], unit: usize, step: usize| -> f64 {
            (0..=FREQUENCIES)
                .map(|frequency| {
                    let angle = std::f64::consts::TAU * (frequency * step % ORDER) as f64 / ORDER as f64;
                    let wave = &waves[frequency].values;
                    Fourier::scale(frequency) * (angle.cos() * wave[unit] - angle.sin() * wave[128 + unit])
                })
                .sum()
        };
        let mut whole = 0.0;
        for unit in 0..4 {
            for step in 0..ORDER {
                whole += by_number(&read.numerator, unit, step).powi(2) * by_number(&read.candidate, unit, step);
            }
        }
        // Over the 96 frequencies, each wave with its conjugate: `Σ_j Σ_k û_j û_{k−j} conj ŵ_k`.
        let complex = |waves: &[Matrix], frequency: usize, unit: usize| -> (f64, f64) {
            let (own, sign) = (folded(frequency), if frequency % ORDER > FREQUENCIES { -1.0 } else { 1.0 });
            let half = if own == 0 || own == FREQUENCIES { 1.0 } else { std::f64::consts::FRAC_1_SQRT_2 };
            (half * waves[own].values[unit], sign * half * waves[own].values[128 + unit])
        };
        let mut sum = 0.0;
        for unit in 0..4 {
            for own in 0..ORDER {
                let w = complex(&read.candidate, own, unit);
                for other in 0..ORDER {
                    let first = complex(&read.numerator, other, unit);
                    let second = complex(&read.numerator, own + ORDER - other, unit);
                    let pair = (first.0 * second.0 - first.1 * second.1, first.0 * second.1 + first.1 * second.0);
                    sum += (pair.0 * w.0 + pair.1 * w.1) / (ORDER as f64).sqrt();
                }
            }
        }
        assert!((whole - sum).abs() < 1e-6 * whole.abs().max(1.0), "{whole} {sum}");
        Ok(())
    }

    /// Logits that are nothing but the vote of `a` leave no error but the evenly shared one when this vote is taken away, and the errors of a row always add up to 0.
    #[test]
    fn the_vote_is_taken_away() {
        let shape = shape();
        let table = data::initial(1001, shape.width, 1, shape.hidden)[..shape.up(0)].to_vec();
        let batch: Vec<Row> = vec![[3, 5, 20], [7, 1, 7]];
        let votes = votes(&table, shape.width, "vote-a");
        assert!((votes[3 * P + 3] - 128.0).abs() < 0.5 && (votes[3 * P + 7] - votes[7 * P + 3]).abs() < 1e-3);
        let logits: Vec<f32> = [3, 7].iter().flat_map(|a| votes[a * P..][..P].to_vec()).collect();
        let even = errors("vote-a", logits.clone(), &batch, &votes);
        assert!(even[..P].iter().enumerate().all(|(q, x)| q == 20 || (x - 0.5 / P as f32).abs() < 1e-6));
        let hidden = errors("answer-a", logits, &batch, &[]);
        assert!(hidden[3] == 0.0 && hidden[P + 7].abs() < 1e-6);
        for row in even.chunks_exact(P).chain(hidden.chunks_exact(P)) {
            assert!(row.iter().sum::<f32>().abs() < 1e-6);
        }
    }

    /// What goes to the table through the vote of `a` is the slope of `Σ errors · ⟨r_a, r_q⟩`.
    #[test]
    fn the_path_of_the_vote_is_its_difference() {
        let shape = shape();
        let table = data::initial(1001, shape.width, 1, shape.hidden)[..shape.up(0)].to_vec();
        let batch: Vec<Row> = vec![[3, 5, 20], [7, 1, 7], [3, 9, 11]];
        let errors = Random(3).normals(3 * P, 1.0);
        let slopes = through_vote(&table, shape.width, &errors, &batch);
        let way = Random(4).normals(table.len(), 0.1);
        let value = |step: f32| -> f64 {
            let moved: Vec<f32> = table.iter().zip(&way).map(|(own, way)| own + step * way).collect();
            let votes = votes(&moved, shape.width, "vote-a");
            let row = |(row, cell): (&[f32], &Row)| dot(&wide(row), &wide(&votes[cell[0] as usize * P..][..P]));
            errors.chunks_exact(P).zip(&batch).map(row).sum()
        };
        let seen = (value(1e-2) - value(-1e-2)) / 2e-2;
        let foretold = dot(&wide(&slopes), &wide(&way));
        assert!((seen - foretold).abs() < 1e-2 * foretold.abs(), "{seen} {foretold}");
    }

    /// The way against the copy lowers it, holds the sizes and leaves the table as it is.
    #[test]
    fn the_ways_do_what_they_say() -> Result<()> {
        let (shape, fourier) = (shape(), Fourier::new());
        let start = Start::new(1001, "equal", shape, &fourier)?;
        let read = |params: &[f32], name: &str, frequency: usize| -> Result<f64> {
            Ok(forms::values(&Weights::new(params, shape), &fourier, &weighted(name)?)?[frequency - 1])
        };
        for (kind, frequency, way) in ways(&start, 1001, &fourier, &["against-copy", "with-copy", "size", "own"])? {
            assert!(way[..shape.up(0)].iter().all(|&value| value == 0.0));
            assert!((way.iter().map(|value| value * value).sum::<f32>() - 1.0).abs() < 1e-3);
            let change = |name: &str| -> Result<f64> {
                let moved = |step: f32| -> Vec<f32> {
                    start.params.iter().zip(&way).map(|(own, way)| own + step * way).collect()
                };
                Ok((read(&moved(0.03), name, frequency)? - read(&moved(-0.03), name, frequency)?) / 0.06)
            };
            let (copy, size) = (change("self-copy=1")?, change("numerator=1,candidate=1")?);
            match kind.as_str() {
                "against-copy" => assert!(copy < -5.0 && size.abs() < 0.1, "{copy} {size}"),
                "with-copy" => assert!(copy > 5.0 && size.abs() < 0.1, "{copy} {size}"),
                "size" => assert!(copy.abs() < 0.1 && size > 1.0, "{copy} {size}"),
                _ => {}
            }
        }
        Ok(())
    }
}
