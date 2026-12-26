//! S16 of `task.md`, track *fit-sensitivity*: how the strength of every frequency after some hundred updates
//! depends on the first weights, by training in reverse, and which formula of the first weights has these slopes
//! (`waves/fit-sensitivity.md`).

use crate::Result;
use crate::data::{self, P, Row, Sampler, Split};
use crate::engine::{AdamW, Engine, State};
use crate::model::Shape;
use crate::race_causes::host::{Host, normalized, through_norm};
use crate::spectrum::discrete_log;
use crate::waves;
use graph::{Graph, Matrix, Place};
use kernite_cuda::Cuda;
use reverse::Trajectory;
use std::f64::consts::TAU;
use std::io::Write;
use std::path::{Path, PathBuf};

mod controls;
mod degree;
mod forms;
mod graph;
mod push;
mod reading;
mod reverse;

const ORDER: usize = P - 1;
const FREQUENCIES: usize = ORDER / 2;
const PLAIN: AdamW = AdamW { rate: 1e-3, decay: 1e-2, beta1: 0.9, beta2: 0.98, epsilon: 1e-8 };
/// Threads of a job in the queue of the processor.
const THREADS: usize = 3;

fn shape() -> Shape {
    Shape { bound: Some(6.0), ..Shape::new(128, 1, 128) }
}

/// The waves of the 96 rows over the logarithm: `c_k Σ_t r_t e^{−2πikt/96}` for `k = 0..=48` as a complex row, with
/// `c_k` such that their squares add up to the power of the rows.
struct Fourier {
    /// The number whose logarithm is `t`.
    number: Vec<usize>,
    cosine: Vec<f64>,
    sine: Vec<f64>,
}

impl Fourier {
    fn new() -> Self {
        let (_, log) = discrete_log();
        let mut number = vec![0; ORDER];
        (1..P).for_each(|value| number[log[value]] = value);
        let angles = (0..ORDER).map(|step| TAU * step as f64 / ORDER as f64);
        Self { number, cosine: angles.clone().map(f64::cos).collect(), sine: angles.map(f64::sin).collect() }
    }

    fn scale(frequency: usize) -> f64 {
        let folded = if frequency == 0 || frequency == FREQUENCIES { 1.0 } else { 2.0 };
        (folded / ORDER as f64).sqrt()
    }

    fn wave(&self, rows: &[f64], frequency: usize) -> Matrix {
        let (width, scale) = (rows.len() / P, Self::scale(frequency));
        let mut values = vec![0.0; 2 * width];
        let (real, imaginary) = values.split_at_mut(width);
        for (place, &number) in self.number.iter().enumerate() {
            let step = frequency * place % ORDER;
            let (cosine, sine) = (scale * self.cosine[step], scale * self.sine[step]);
            let row = &rows[number * width..][..width];
            real.iter_mut().zip(row).for_each(|(sum, value)| *sum += cosine * value);
            imaginary.iter_mut().zip(row).for_each(|(sum, value)| *sum -= sine * value);
        }
        Matrix::new(2, width, values)
    }

    /// The matrix that takes the rows of the 97 numbers to the wave at `frequency`.
    fn projector(&self, frequency: usize) -> Matrix {
        let mut values = vec![0.0; 2 * P];
        for (place, &number) in self.number.iter().enumerate() {
            let step = frequency * place % ORDER;
            values[number] = Self::scale(frequency) * self.cosine[step];
            values[P + number] = -Self::scale(frequency) * self.sine[step];
        }
        Matrix::new(2, P, values)
    }

    /// `rows += ` the rows whose wave at `frequency` is `wave`: also the slope in the rows of a slope in the wave.
    fn add_rows(&self, rows: &mut [f64], wave: &Matrix, frequency: usize) {
        let (width, scale) = (wave.columns, Self::scale(frequency));
        let (real, imaginary) = wave.values.split_at(width);
        for (place, &number) in self.number.iter().enumerate() {
            let step = frequency * place % ORDER;
            let (cosine, sine) = (scale * self.cosine[step], scale * self.sine[step]);
            for ((sum, real), imaginary) in rows[number * width..][..width].iter_mut().zip(real).zip(imaginary) {
                *sum += cosine * real - sine * imaginary;
            }
        }
    }
}

/// The normalized rows, `Up` and `Down` of a network, for formulas.
struct Weights {
    rows: Vec<f64>,
    scales: Vec<f32>,
    up: Matrix,
    down: Matrix,
}

fn wide(values: &[f32]) -> Vec<f64> {
    values.iter().copied().map(f64::from).collect()
}

impl Weights {
    fn new(params: &[f32], shape: Shape) -> Self {
        let Shape { width, hidden, .. } = shape;
        let (rows, scales) = normalized(&params[..shape.up(0)], width);
        Self {
            rows: wide(&rows),
            scales,
            up: Matrix::new(width, hidden, wide(&params[shape.up(0)..shape.down(0)])),
            down: Matrix::new(hidden, width, wide(&params[shape.down(0)..])),
        }
    }

    /// The slopes in all weights of a number whose slopes in the rows, `Up` and `Down` are given.
    fn slopes(&self, [rows, up, down]: &[Matrix; 3]) -> Vec<f32> {
        let mut table: Vec<f32> = rows.values.iter().map(|&value| value as f32).collect();
        let width = rows.columns;
        for ((slope, row), &scale) in table.chunks_exact_mut(width).zip(self.rows.chunks_exact(width)).zip(&self.scales)
        {
            let row: Vec<f32> = row.iter().map(|&value| value as f32).collect();
            through_norm(&row, scale, slope);
        }
        table.extend(up.values.iter().chain(&down.values).map(|&value| value as f32));
        table
    }
}

/// The waves `û`, `v̂`, `ŵ` of the units at one frequency, on a tape.
struct Units {
    graph: Graph,
    /// The normalized rows, `Up` and `Down`.
    leaves: [Place; 3],
    /// The wave of the rows, and `J` of it.
    wave: Place,
    turned: Place,
    numerator: Place,
    divisor: Place,
    candidate: Place,
}

impl Units {
    fn new(weights: &Weights, fourier: &Fourier, frequency: usize) -> Self {
        let mut graph = Graph::default();
        let rows = graph.leaf(Matrix::new(P, weights.up.rows, weights.rows.clone()));
        let projector = graph.leaf(fourier.projector(frequency));
        let wave = graph.product(projector, rows);
        let (up, down) = (graph.leaf(weights.up.clone()), graph.leaf(weights.down.clone()));
        let turned = graph.turn(wave, 1.0);
        let (numerator, divisor) = (graph.product(wave, up), graph.product(turned, up));
        let candidate = graph.product_back(wave, down);
        Self { graph, leaves: [rows, up, down], wave, turned, numerator, divisor, candidate }
    }

    /// The logarithm of the sum over the units of `|û v̂ ŵ|`: the strength of the frequency.
    fn strength(&mut self) -> Place {
        let graph = &mut self.graph;
        let [first, second, third] = [self.numerator, self.divisor, self.candidate].map(|wave| graph.modulus(wave));
        let pair = graph.times(first, second);
        let sum = graph.dot(pair, third);
        graph.logarithm(sum)
    }

    fn slopes(&self, outcome: Place) -> [Matrix; 3] {
        self.graph.slopes(outcome, &self.leaves).try_into().expect("three leaves")
    }
}

/// The logarithms of the strengths of the 48 frequencies.
fn strengths(params: &[f32], shape: Shape, fourier: &Fourier) -> Vec<f64> {
    let weights = Weights::new(params, shape);
    (1..=FREQUENCIES)
        .map(|frequency| {
            let mut units = Units::new(&weights, fourier, frequency);
            let strength = units.strength();
            units.graph.value(strength)
        })
        .collect()
}

/// The table with the power of the frequencies 1 to 47 made equal, that of 48 half of it.
fn equalize(table: &mut [f32], width: usize, fourier: &Fourier) {
    let (rows, scales) = normalized(table, width);
    let mut rows = wide(&rows);
    for _ in 0..12 {
        let found: Vec<Matrix> = (1..=FREQUENCIES).map(|frequency| fourier.wave(&rows, frequency)).collect();
        let powers: Vec<f64> = found.iter().map(|wave| wave.values.iter().map(|value| value * value).sum()).collect();
        let mean = powers[..FREQUENCIES - 1].iter().sum::<f64>() / (FREQUENCIES - 1) as f64;
        for (place, (mut wave, power)) in found.into_iter().zip(powers).enumerate() {
            let wanted = if place + 1 == FREQUENCIES { mean / 2.0 } else { mean };
            let gain = (wanted / power).sqrt() - 1.0;
            wave.values.iter_mut().for_each(|value| *value *= gain);
            fourier.add_rows(&mut rows, &wave, place + 1);
        }
        for row in rows.chunks_exact_mut(width) {
            let root = (row.iter().map(|value| value * value).sum::<f64>() / width as f64).sqrt();
            row.iter_mut().for_each(|value| *value /= root);
        }
    }
    for ((table, row), scale) in table.chunks_exact_mut(width).zip(rows.chunks_exact(width)).zip(scales) {
        table.iter_mut().zip(row).for_each(|(table, row)| *table = *row as f32 * scale);
    }
}

/// Which of the frequencies 1 to 47, from place 0, the recipe `others` keeps: 24 of them, drawn by the seed.
fn kept(seed: u32) -> Vec<bool> {
    let mut all: Vec<bool> = (0..FREQUENCIES - 1).map(|place| place < FREQUENCIES / 2).collect();
    data::Random(0x6f74686572730000 + u64::from(seed)).shuffle(&mut all);
    all
}

/// The waves of `table` at the places that `taken` names are given over to those of `other`; the rows keep their lengths.
fn exchange(table: &mut [f32], other: &[f32], width: usize, fourier: &Fourier, taken: impl Fn(usize) -> bool) {
    let [(rows, scales), (others, _)] = [&*table, other].map(|table| normalized(table, width));
    let (mut rows, others) = (wide(&rows), wide(&others));
    for frequency in (1..FREQUENCIES).filter(|frequency| taken(frequency - 1)) {
        let (own, mut change) = (fourier.wave(&rows, frequency), fourier.wave(&others, frequency));
        change.values.iter_mut().zip(&own.values).for_each(|(change, own)| *change -= own);
        fourier.add_rows(&mut rows, &change, frequency);
    }
    for ((table, row), scale) in table.chunks_exact_mut(width).zip(rows.chunks_exact(width)).zip(scales) {
        table.iter_mut().zip(row).for_each(|(table, row)| *table = *row as f32 * scale);
    }
}

/// A network to train: its first weights, its cells and their order.
struct Start {
    params: Vec<f32>,
    cells: Vec<Row>,
    order: u32,
}

impl Start {
    /// The start of `seed`, changed by the words of `recipe`, joined by `+`, one after another: `plain`, `equal` (the
    /// row powers), `flip-PART` (its sign), `mix-PART:COSINE:SHIFT` (cosine times it, sine times that of the seed
    /// plus the shift), `others:SHIFT` (the waves outside `kept` from that seed), `half:SHIFT` (cells and order of another seed), `order:SHIFT`, `whole` (the whole table). A part is
    /// `table`, `up`, `down` or `units`.
    fn new(seed: u32, recipe: &str, shape: Shape, fourier: &Fourier) -> Result<Self> {
        let first = |seed| data::initial(seed, shape.width, shape.depth, shape.hidden);
        let mut params = first(seed);
        let (mut half, mut order, mut whole) = (seed, seed, false);
        for word in recipe.split('+') {
            let fields: Vec<&str> = word.split(':').collect();
            let part = |prefix: &str| -> Result<std::ops::Range<usize>> {
                Ok(match fields[0].strip_prefix(prefix) {
                    Some("table") => 0..shape.up(0),
                    Some("up") => shape.up(0)..shape.down(0),
                    Some("down") => shape.down(0)..shape.parameters(),
                    Some("units") => shape.up(0)..shape.parameters(),
                    _ => return Err(format!("{word} names no part").into()),
                })
            };
            match fields[..] {
                ["plain"] => {}
                ["equal"] => equalize(&mut params[..shape.up(0)], shape.width, fourier),
                ["whole"] => whole = true,
                ["others", shift] => {
                    let other = first(seed + shift.parse::<u32>()?);
                    let kept = kept(seed);
                    exchange(&mut params[..shape.up(0)], &other[..shape.up(0)], shape.width, fourier, |at| !kept[at]);
                }
                ["half", shift] => (half, order) = (half + shift.parse::<u32>()?, order + shift.parse::<u32>()?),
                ["order", shift] => order += shift.parse::<u32>()?,
                [flip] if flip.starts_with("flip-") => {
                    params[part("flip-")?].iter_mut().for_each(|value| *value = -*value)
                }
                [mix, cosine, shift] if mix.starts_with("mix-") => {
                    let cosine: f32 = cosine.parse()?;
                    let (sine, other) = ((1.0 - cosine * cosine).sqrt(), first(seed + shift.parse::<u32>()?));
                    let part = part("mix-")?;
                    let pairs = params[part.clone()].iter_mut().zip(&other[part]);
                    pairs.for_each(|(own, other)| *own = cosine * *own + sine * other);
                }
                _ => return Err(format!("no change is called {word}").into()),
            }
        }
        let split = Split::new(half);
        let mut cells = split.train;
        if whole {
            cells.extend(split.heldout);
        }
        Ok(Self { params, cells, order })
    }

    fn batches(&self, updates: usize) -> Vec<Vec<Row>> {
        let mut sampler = Sampler::new(self.order, self.cells.len());
        (0..updates).map(|_| sampler.next().iter().map(|&place| self.cells[place]).collect()).collect()
    }
}

/// `1001..1010,1015` as a list.
fn seeds(text: &str) -> Result<Vec<u32>> {
    let mut all = Vec::new();
    for field in text.split(',') {
        match field.split_once("..") {
            Some((from, to)) => all.extend(from.parse::<u32>()?..=to.parse()?),
            None => all.push(field.parse()?),
        }
    }
    Ok(all)
}

/// `sensitivity train OUT.csv UPDATES SEEDS RECIPE...`: trains every recipe of every seed on the graphics card and writes
/// the strengths of its frequencies (`waves`) after each of `UPDATES`, the run called `RECIPE/SEED`.
fn train(out: &Path, updates: &str, starts: &str, recipes: &[String]) -> Result<()> {
    let (shape, fourier) = (shape(), Fourier::new());
    let mut reads: Vec<usize> = updates.split(',').map(str::parse).collect::<std::result::Result<_, _>>()?;
    reads.sort_unstable();
    let (mut file, done) = log(out)?;
    let cuda = Cuda::new()?;
    let mut engine = Engine::new(&cuda, shape, &data::initial(1, shape.width, shape.depth, shape.hidden))?;
    for seed in seeds(starts)? {
        for recipe in recipes {
            let run = format!("{recipe}/{seed}");
            if done.contains(&run) {
                continue;
            }
            let start = Start::new(seed, recipe, shape, &fourier)?;
            let batches = start.batches(*reads.last().ok_or("no updates")?);
            let found = on_card(&mut engine, &start.params, &batches, &reads)?;
            let row =
                |(params, &update): (&Vec<f32>, &usize)| waves::rows(&run, update, params, shape).join("\n") + "\n";
            file.write_all(found.iter().zip(&reads).map(row).collect::<String>().as_bytes())?;
        }
    }
    Ok(())
}

/// The weights after each of the updates `reads`, trained on the graphics card.
fn on_card(engine: &mut Engine, first: &[f32], batches: &[Vec<Row>], reads: &[usize]) -> Result<Vec<Vec<f32>>> {
    let zeros = vec![0.0; first.len()];
    let state = State { params: first.to_vec(), moments: zeros.clone(), variances: zeros, maxima: Vec::new(), step: 0 };
    engine.restore(&state)?;
    let mut found = Vec::new();
    for (place, batch) in batches.iter().enumerate() {
        engine.forward(batch)?;
        engine.backward(batch.len())?;
        engine.update(PLAIN)?;
        if reads.contains(&(place + 1)) {
            found.push(engine.weights()?);
        }
    }
    Ok(found)
}

/// `sensitivity host OUT.csv UPDATES SEEDS RECIPE...`: the same on three threads of the processor.
fn train_host(out: &Path, updates: &str, starts: &str, recipes: &[String]) -> Result<()> {
    let (shape, fourier) = (shape(), Fourier::new());
    let mut reads: Vec<usize> = updates.split(',').map(str::parse).collect::<std::result::Result<_, _>>()?;
    reads.sort_unstable();
    let last = *reads.last().ok_or("no updates")?;
    let (mut file, done) = log(out)?;
    let mut runs = Vec::new();
    for seed in seeds(starts)? {
        runs.extend(
            recipes
                .iter()
                .map(|recipe| (seed, recipe))
                .filter(|(seed, recipe)| !done.contains(&format!("{recipe}/{seed}"))),
        );
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::scope(|scope| -> Result<()> {
        for _ in 0..THREADS {
            let (sender, next, runs, reads, fourier) = (sender.clone(), &next, &runs, &reads, &fourier);
            scope.spawn(move || {
                while let Some(&(seed, recipe)) = runs.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                    let rows = Start::new(seed, recipe, shape, fourier).map(|start| {
                        let found = Trajectory::passed(shape, &start.params, &start.batches(last), PLAIN, reads);
                        let row = |(params, &update): (&Vec<f32>, &usize)| {
                            waves::rows(&format!("{recipe}/{seed}"), update, params, shape).join("\n") + "\n"
                        };
                        found.iter().zip(reads).map(row).collect::<String>()
                    });
                    let _ = sender.send(rows.map_err(|error| error.to_string()));
                }
            });
        }
        drop(sender);
        for rows in receiver {
            file.write_all(rows?.as_bytes())?;
        }
        Ok(())
    })
}

/// A file of `waves` open at its end, and the runs that it has.
fn log(out: &Path) -> Result<(std::fs::File, std::collections::BTreeSet<String>)> {
    let known = std::fs::read_to_string(out).unwrap_or_default();
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(out)?;
    if known.is_empty() {
        writeln!(file, "{}", waves::HEADER)?;
    }
    Ok((file, known.lines().filter_map(|line| Some(line.split(',').next()?.to_string())).collect()))
}

/// The slopes of the 48 strengths after `updates` in the first weights, and the strengths.
fn gradient(start: &Start, shape: Shape, updates: usize, fourier: &Fourier) -> (Vec<f64>, Vec<Vec<f32>>) {
    let run = Trajectory::run(shape, &start.params, start.batches(updates), PLAIN);
    let weights = Weights::new(&run.last, shape);
    let read = |frequency: usize| {
        let mut units = Units::new(&weights, fourier, frequency);
        let strength = units.strength();
        (units.graph.value(strength), weights.slopes(&units.slopes(strength)))
    };
    let (values, slopes): (Vec<f64>, Vec<Vec<f32>>) = (1..=FREQUENCIES).map(read).unzip();
    let parts: Vec<Vec<Vec<f32>>> = std::thread::scope(|scope| {
        let workers: Vec<_> =
            slopes.chunks(FREQUENCIES.div_ceil(THREADS)).map(|part| scope.spawn(|| run.back(part.to_vec()))).collect();
        workers.into_iter().map(|worker| worker.join().expect("a worker goes back")).collect()
    });
    (values, parts.concat())
}

fn file_name(directory: &Path, recipe: &str, updates: usize, seed: u32) -> PathBuf {
    directory.join(format!("{recipe}-u{updates}-s{seed}.slopes"))
}

/// `sensitivity gradient DIR UPDATES SEEDS RECIPE`: the slopes of the strengths after `UPDATES` in the first weights, a file
/// for each seed: 48 strengths, then 48 rows of slopes, in FP32.
fn gradients(directory: &Path, updates: usize, starts: &str, recipe: &str) -> Result<()> {
    let (shape, fourier) = (shape(), Fourier::new());
    std::fs::create_dir_all(directory)?;
    for seed in seeds(starts)? {
        let path = file_name(directory, recipe, updates, seed);
        if path.exists() {
            continue;
        }
        let clock = std::time::Instant::now();
        let (values, slopes) = gradient(&Start::new(seed, recipe, shape, &fourier)?, shape, updates, &fourier);
        let mut bytes: Vec<u8> = values.iter().flat_map(|&value| (value as f32).to_le_bytes()).collect();
        slopes.iter().flatten().for_each(|value| bytes.extend(value.to_le_bytes()));
        std::fs::write(&path, bytes)?;
        println!("{} {:.0} s", path.display(), clock.elapsed().as_secs_f64());
    }
    Ok(())
}

/// The strengths and slopes of a file of `gradients`.
fn load(path: &Path) -> Result<(Vec<f64>, Vec<Vec<f32>>)> {
    let bytes = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let numbers: Vec<f32> =
        bytes.chunks_exact(4).map(|four| f32::from_le_bytes([four[0], four[1], four[2], four[3]])).collect();
    let (values, slopes) = numbers.split_at(FREQUENCIES);
    Ok((wide(values), slopes.chunks_exact(shape().parameters()).map(<[f32]>::to_vec).collect()))
}

/// `sensitivity check DIR UPDATES SEED RECIPE STEP,...`: the slopes of a file against differences of real runs, along
/// random directions of length 1 and along the slope of one frequency.
fn check(directory: &Path, updates: usize, seed: u32, recipe: &str, steps: &str) -> Result<()> {
    let (shape, fourier) = (shape(), Fourier::new());
    let start = Start::new(seed, recipe, shape, &fourier)?;
    let (_, slopes) = load(&file_name(directory, recipe, updates, seed))?;
    let batches = start.batches(updates);
    let unit = |mut values: Vec<f32>| {
        let size = values.iter().map(|value| value * value).sum::<f32>().sqrt();
        values.iter_mut().for_each(|value| *value /= size);
        values
    };
    let random = |place: u64| unit(data::Random(0x64697265637400 + place).normals(shape.parameters(), 1.0));
    let mut directions: Vec<(String, Vec<f32>)> =
        (0..3).map(|place| (format!("random-{place}"), random(place))).collect();
    directions.extend([4, 19].map(|place| (format!("slope-{}", place + 1), unit(slopes[place].clone()))));
    println!("direction,step,correlation,slope,rms_foretold,rms_seen");
    let steps: Vec<f32> = steps.split(',').map(str::parse).collect::<std::result::Result<_, _>>()?;
    let jobs: Vec<(&String, &Vec<f32>, f32)> = directions
        .iter()
        .flat_map(|(name, direction)| steps.iter().map(move |&step| (name, direction, step)))
        .collect();
    let one = |&(name, direction, step): &(&String, &Vec<f32>, f32)| -> String {
        let end = |sign: f32| {
            let first = start.params.iter().zip(direction).map(|(own, change)| own + sign * step * change).collect();
            let mut host = Host::new(shape, first);
            batches.iter().for_each(|batch| host.update(batch, PLAIN));
            strengths(&host.state().params, shape, &fourier)
        };
        let (plus, minus) = (end(1.0), end(-1.0));
        let seen: Vec<f64> =
            plus.iter().zip(&minus).map(|(plus, minus)| (plus - minus) / f64::from(2.0 * step)).collect();
        let dot = |slope: &Vec<f32>| slope.iter().zip(direction).map(|(slope, change)| f64::from(slope * change)).sum();
        let foretold: Vec<f64> = slopes.iter().map(dot).collect();
        let sum = |left: &[f64], right: &[f64]| left.iter().zip(right).map(|(left, right)| left * right).sum::<f64>();
        let (cross, own, other) = (sum(&seen, &foretold), sum(&foretold, &foretold), sum(&seen, &seen));
        let root = |square: f64| (square / FREQUENCIES as f64).sqrt();
        format!(
            "{name},{step},{:.4},{:.4},{:.4},{:.4}",
            cross / (own * other).sqrt(),
            cross / own,
            root(own),
            root(other)
        )
    };
    for jobs in jobs.chunks(THREADS) {
        let lines: Vec<String> = std::thread::scope(|scope| {
            let workers: Vec<_> = jobs.iter().map(|job| scope.spawn(|| one(job))).collect();
            workers.into_iter().map(|worker| worker.join().expect("a worker trains")).collect()
        });
        lines.iter().for_each(|line| println!("{line}"));
    }
    Ok(())
}

pub fn command(args: &[String]) -> Result<()> {
    let words: Vec<&str> = args.iter().map(String::as_str).collect();
    match words[..] {
        ["train", out, updates, starts, ..] => train(Path::new(out), updates, starts, &args[4..]),
        ["host", out, updates, starts, ..] => train_host(Path::new(out), updates, starts, &args[4..]),
        ["gradient", directory, updates, starts, recipe] => gradients(Path::new(directory), updates.parse()?, starts, recipe),
        ["check", directory, updates, seed, recipe, steps] => {
            check(Path::new(directory), updates.parse()?, seed.parse()?, recipe, steps)
        }
        ["compare", file, ..] => reading::compare(Path::new(file), &words[2..]),
        ["shares", directory, updates, starts, recipe] => {
            forms::shares(Path::new(directory), updates.parse()?, starts, recipe)
        }
        ["forms", directory, updates, starts, recipe, names] => {
            forms::fit(Path::new(directory), updates.parse()?, starts, recipe, names, 0.0)
        }
        ["forms", directory, updates, starts, recipe, names, push] => {
            forms::fit(Path::new(directory), updates.parse()?, starts, recipe, names, push.parse()?)
        }
        ["operator", directory, updates, starts, recipe] => {
            forms::operator(Path::new(directory), updates.parse()?, starts, recipe)
        }
        ["reach", directory, updates, starts, recipe, formula] => {
            forms::reach(Path::new(directory), updates.parse()?, starts, recipe, formula)
        }
        ["score", out, starts, recipe] => forms::score(Path::new(out), starts, recipe, 0.0),
        ["score", out, starts, recipe, push] => forms::score(Path::new(out), starts, recipe, push.parse()?),
        ["degree", directory, updates, starts, recipe] => {
            degree::degree(Path::new(directory), updates.parse()?, starts, recipe)
        }
        ["classes", file, base, up, down, both] => degree::sign_classes(Path::new(file), base, [up, down, both]),
        ["relations", directory, updates, starts, recipe] => {
            degree::relations(Path::new(directory), updates.parse()?, starts, recipe)
        }
        ["steer", out, directory, updates, starts, recipe, step, count, formula, kinds] => push::steer(
            Path::new(out),
            Path::new(directory),
            updates.parse()?,
            starts,
            recipe,
            step.parse()?,
            count.parse()?,
            formula,
            kinds,
        ),
        ["pushes", starts, ..] => push::pushes(starts, &words[2..]),
        ["valley", starts, recipe] => push::valley(starts, recipe),
        ["steered", base, recipe, file] => push::steered(Path::new(base), recipe, Path::new(file)),
        ["first", starts, recipe] => controls::first(starts, recipe),
        ["couplings", directory, updates, starts, recipe] => {
            controls::couplings(Path::new(directory), updates.parse()?, starts, recipe)
        }
        ["losses", out, updates, starts, recipe, losses, kinds, step] => {
            controls::losses(Path::new(out), updates, starts, recipe, [losses, kinds, step])
        }
        ["dose", starts, recipe, kinds, step, formula] => controls::dose(starts, recipe, kinds, step.parse()?, formula),
        ["lost", file, scores, formula] => controls::lost(Path::new(file), Path::new(scores), formula),
        ["raw", out, update, name, starts, file] => controls::raw(Path::new(out), update.parse()?, name, starts, file),
        ["judge", scores, outcomes, ..] => forms::judge(Path::new(scores), Path::new(outcomes), &words[3..]),
        _ => Err("sensitivity train|gradient|check|compare|shares|forms|operator|reach|score|judge|degree|classes|relations|steer|steered|first|couplings|losses|dose|lost|raw ...".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The waves hold all the power of the 96 rows and give the rows back.
    #[test]
    fn the_waves_are_the_rows() {
        let fourier = Fourier::new();
        let rows: Vec<f64> = (0..P * 6).map(|at| ((at * 7) % 13) as f64 - 6.0).collect();
        let mut back = vec![0.0; rows.len()];
        let mut power = 0.0;
        for frequency in 0..=FREQUENCIES {
            let wave = fourier.wave(&rows, frequency);
            power += wave.values.iter().map(|value| value * value).sum::<f64>();
            fourier.add_rows(&mut back, &wave, frequency);
        }
        assert!((power - rows[6..].iter().map(|value| value * value).sum::<f64>()).abs() < 1e-6);
        assert!(rows[6..].iter().zip(&back[6..]).all(|(own, back)| (own - back).abs() < 1e-9));
    }

    /// The strength is the `size` of `waves.rs`, up to one factor, 48 apart.
    #[test]
    fn the_strength_is_the_size_of_the_waves() {
        let shape = Shape::new(12, 1, 16);
        let params = data::initial(11, 12, 1, 16);
        let own = strengths(&params, shape, &Fourier::new());
        let sizes = waves::strengths(&params, shape);
        let gap = |place: usize| own[place] - sizes[place].size.ln();
        assert!((0..FREQUENCIES - 1).all(|place| (gap(place) - gap(0)).abs() < 1e-5));
    }

    /// `others` leaves the kept waves as they were, up to the lengths of the rows, and replaces the rest.
    #[test]
    fn other_waves_are_exchanged() -> Result<()> {
        let (shape, fourier, kept) = (shape(), Fourier::new(), kept(1001));
        let rows = |seed, recipe| -> Result<Vec<f64>> {
            Ok(Weights::new(&Start::new(seed, recipe, shape, &fourier)?.params, shape).rows)
        };
        let (own, other, mixed) = (rows(1001, "plain")?, rows(1501, "plain")?, rows(1001, "others:500")?);
        assert_eq!(kept.iter().filter(|kept| **kept).count(), 24);
        for (place, kept) in kept.iter().enumerate() {
            let [own, other, mixed] = [&own, &other, &mixed].map(|rows| fourier.wave(rows, place + 1).values);
            let near = |wave: &[f64]| reading::correlation(wave, &mixed);
            let (same, new) = if *kept { (near(&own), near(&other)) } else { (near(&other), near(&own)) };
            assert!(same > 0.98 && new < 0.5, "{place} {same} {new}");
        }
        Ok(())
    }

    #[test]
    fn equal_powers_are_equal() -> Result<()> {
        let (shape, fourier) = (shape(), Fourier::new());
        let start = Start::new(1001, "equal", shape, &fourier)?;
        let table: Vec<f64> = waves::strengths(&start.params, shape).iter().map(|strength| strength.table).collect();
        assert!(table[..47].iter().all(|share| (share / table[0] - 1.0).abs() < 1e-3), "{table:?}");
        Ok(())
    }

    /// The slopes of the strengths of the last weights in those weights, against differences.
    #[test]
    fn the_slopes_of_a_strength_are_differences() {
        let (shape, fourier) = (Shape::new(12, 1, 16), Fourier::new());
        let params = data::initial(11, 12, 1, 16);
        let weights = Weights::new(&params, shape);
        for frequency in [3, 48] {
            let mut units = Units::new(&weights, &fourier, frequency);
            let strength = units.strength();
            let slopes = weights.slopes(&units.slopes(strength));
            for at in [12 * 5 + 3, shape.up(0) + 40, shape.down(0) + 77] {
                let moved = |step: f32| {
                    let mut params = params.clone();
                    params[at] += step;
                    strengths(&params, shape, &fourier)[frequency - 1]
                };
                let numerical = (moved(1e-3) - moved(-1e-3)) / 2e-3;
                assert!(
                    (f64::from(slopes[at]) - numerical).abs() < 1e-2 * numerical.abs().max(0.05),
                    "{frequency} {at}"
                );
            }
        }
    }
}
