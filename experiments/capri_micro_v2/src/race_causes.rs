//! S16 of `task.md`, track *causes*: what decides which frequencies win, the start, the half that is
//! trained on or the batch order, and whether another recipe picks the same ones (`waves/causes.md`).
//!
//! `causes train DESIGN OUT` trains the networks of a design (`causes host`, without the graphics card), `causes read OUT.csv DIR` reads the strength
//! of every frequency in their checkpoints (`waves`), and `causes compare FILE.csv` compares the winners of
//! runs that share some of their causes.

use crate::Result;
use crate::data::{self, P, Random, Row, Sampler, Split};
use crate::engine::{AdamW, Engine, State};
use crate::model::Shape;
use crate::waves;
use kernite_cuda::Cuda;
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};

pub(crate) mod host;
mod origins;
mod score;
mod sufficient;
mod swap;

use host::Host;

const FREQUENCIES: usize = (P - 1) / 2;
const STARTS: std::ops::RangeInclusive<u32> = 1001..=1008;
const HALVES: std::ops::RangeInclusive<u32> = 101..=104;
const ORDERS: [u32; 2] = [201, 202];
/// After how many updates `switch` changes the half.
const SWITCHES: [usize; 6] = [50, 150, 300, 450, 900, 1500];
/// The percentages of the table, the starts, and the halves with their orders of `shares`.
const SHARES: [usize; 3] = [35, 50, 75];
const SHARE_STARTS: std::ops::RangeInclusive<u32> = 1009..=1024;
const SHARE_RUNS: [(u32, u32); 3] = [(301, 401), (302, 402), (301, 402)];
/// The updates of 300 epochs.
const UPDATES: usize = 3000;
/// The bound of bounded-silu.
const BOUND: f64 = 6.0;
const PLAIN: AdamW = AdamW { rate: 1e-3, decay: 1e-2, beta1: 0.9, beta2: 0.98, epsilon: 1e-8 };
const PERMUTATIONS: usize = 10_000;

/// What an update sees.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Sample {
    /// Minibatches of the training half.
    Half,
    /// The whole training half.
    WholeHalf,
    /// Minibatches of the whole table.
    Table,
    /// Minibatches of the first cells of the table in the order of the half, so many of them.
    First(usize),
}

/// One network to train.
#[derive(Clone, Debug)]
struct Job {
    label: String,
    /// The seeds that the number table, `Up` and `Down` are taken from.
    parts: [u32; 3],
    half: u32,
    order: u32,
    adamw: AdamW,
    bound: Option<f64>,
    sample: Sample,
    updates: usize,
    /// After how many updates another half takes over, and which.
    switch: Option<(usize, u32)>,
    /// The start whose table gives the powers of the waves, where it is not the one that gives their directions.
    powers: Option<u32>,
}

impl Job {
    fn plain(label: &str, start: u32, half: u32, order: u32) -> Self {
        Self {
            label: label.into(),
            parts: [start; 3],
            half,
            order,
            adamw: PLAIN,
            bound: Some(BOUND),
            sample: Sample::Half,
            updates: UPDATES,
            switch: None,
            powers: None,
        }
    }

    /// Its first weights.
    fn initial(&self) -> Vec<f32> {
        let params = initial(self.parts, shape(self));
        match self.powers {
            Some(giver) => swap::with_powers(params, &swap::row_powers(&initial([giver; 3], shape(self)))),
            None => params,
        }
    }

    /// The folder of its checkpoints below `out`: the label, then the seeds of its causes.
    fn folder(&self, out: &Path) -> PathBuf {
        let [table, up, down] = self.parts;
        out.join(&self.label).join(format!("{table}-{up}-{down}-{}-{}", self.half, self.order))
    }
}

/// The networks of a design of `waves/causes.md`.
fn design(name: &str) -> Result<Vec<Job>> {
    let mut jobs = Vec::new();
    match name {
        "crossed" => {
            for half in HALVES {
                for order in ORDERS {
                    jobs.extend(STARTS.map(|start| Job::plain("plain", start, half, order)));
                }
            }
        }
        // One network of `runs/race/seeds`, to compare its checkpoint with that of `train`.
        "repeat" => jobs.push(Job::plain("repeat", *STARTS.start(), *STARTS.start(), *STARTS.start())),
        "parts" => {
            for (place, label) in ["table", "up", "down"].into_iter().enumerate() {
                for start in STARTS {
                    let mut job = Job::plain(label, next_start(start), *HALVES.start(), ORDERS[0]);
                    job.parts[place] = start;
                    jobs.push(job);
                }
            }
        }
        "recipes" => {
            for label in ["push", "slow", "fast", "decay-free", "silu", "whole-half", "whole-table"] {
                for start in STARTS {
                    let mut job = Job::plain(label, start, *HALVES.start(), ORDERS[0]);
                    match label {
                        "push" => job.adamw.rate *= 1.001,
                        "slow" => (job.adamw.rate, job.updates) = (PLAIN.rate / 2.0, 2 * UPDATES),
                        "fast" => (job.adamw.rate, job.updates) = (PLAIN.rate * 2.0, UPDATES / 2),
                        "decay-free" => job.adamw.decay = 0.0,
                        "silu" => job.bound = None,
                        "whole-half" => job.sample = Sample::WholeHalf,
                        _ => job.sample = Sample::Table,
                    }
                    jobs.push(job);
                }
            }
        }
        "orders" => {
            for start in STARTS {
                let mut job = Job::plain("whole-table-order", start, *HALVES.start(), ORDERS[1]);
                job.sample = Sample::Table;
                jobs.push(job);
            }
        }
        "three-quarters" => {
            for half in HALVES.take(2) {
                for start in STARTS {
                    let mut job = Job::plain("three-quarters", start, half, ORDERS[0]);
                    job.sample = Sample::First(data::HALF * 3 / 2);
                    jobs.push(job);
                }
            }
        }
        // Other starts, halves and orders, on 35, 50 and 75% of the table: two runs of a start on other cells and one more order.
        "shares" => {
            for percent in SHARES {
                for (half, order) in SHARE_RUNS {
                    for start in SHARE_STARTS {
                        let mut job = Job::plain(&format!("cells-{percent}"), start, half, order);
                        job.sample = Sample::First(2 * data::HALF * percent / 100);
                        jobs.push(job);
                    }
                }
            }
        }
        "swap" => jobs = swap::jobs(),
        "swap-powers" => jobs = swap::power_jobs(),
        "swap-half" => jobs = swap::half_jobs(),
        "switch" => {
            for update in SWITCHES {
                for start in STARTS {
                    let mut job = Job::plain(&format!("switch-{update}"), start, *HALVES.start(), ORDERS[0]);
                    job.switch = Some((update, *HALVES.start() + 1));
                    jobs.push(job);
                }
            }
        }
        // Gradient descent with momentum: `descent:RATE:UPDATES[:START]`.
        name => {
            let fields: Vec<&str> = name.split(':').collect();
            let ["descent", rate, updates, only @ ..] = &fields[..] else {
                return Err(
                    "a design is crossed, repeat, parts, recipes, orders, three-quarters, shares, switch or descent:RATE:UPDATES[:START]"
                        .into(),
                );
            };
            let starts = match only {
                [] => STARTS.collect(),
                [start] => vec![start.parse()?],
                _ => return Err("descent takes one start".into()),
            };
            let (rate, updates): (f64, usize) = (rate.parse()?, updates.parse()?);
            for start in starts {
                let mut job = Job::plain(&format!("descent-{rate}"), start, *HALVES.start(), ORDERS[0]);
                job.adamw = AdamW { rate, decay: PLAIN.rate * PLAIN.decay / rate, epsilon: 1.0, ..PLAIN };
                job.updates = updates;
                jobs.push(job);
            }
        }
    }
    Ok(jobs)
}

/// The start after `start`, around the design's.
fn next_start(start: u32) -> u32 {
    if start == *STARTS.end() { *STARTS.start() } else { start + 1 }
}

/// The initial weights whose table, `Up` and `Down` come from three seeds.
fn initial(parts: [u32; 3], shape: Shape) -> Vec<f32> {
    let [table, up, down] = parts.map(|seed| data::initial(seed, shape.width, shape.depth, shape.hidden));
    [&table[..shape.up(0)], &up[shape.up(0)..shape.down(0)], &down[shape.down(0)..]].concat()
}

/// What trains a network: the graphics card or the processor.
trait Trainer {
    fn begin(&mut self, params: Vec<f32>) -> Result<()>;
    fn step(&mut self, batch: &[Row], adamw: AdamW) -> Result<()>;
    fn save(&self, path: &Path) -> Result<()>;
    fn weights(&self) -> Result<Vec<f32>>;
    fn answers(&mut self, cells: &[Row]) -> Result<(usize, f64)>;
}

impl Trainer for Engine {
    fn begin(&mut self, params: Vec<f32>) -> Result<()> {
        let zeros = vec![0.0; params.len()];
        self.restore(&State { params, moments: zeros.clone(), variances: zeros, maxima: Vec::new(), step: 0 })
    }

    fn step(&mut self, batch: &[Row], adamw: AdamW) -> Result<()> {
        self.forward(batch)?;
        self.backward(batch.len())?;
        self.update(adamw)
    }

    fn save(&self, path: &Path) -> Result<()> {
        self.state()?.save(path)
    }

    fn weights(&self) -> Result<Vec<f32>> {
        Engine::weights(self)
    }

    fn answers(&mut self, cells: &[Row]) -> Result<(usize, f64)> {
        self.score(cells)
    }
}

impl Trainer for Host {
    fn begin(&mut self, params: Vec<f32>) -> Result<()> {
        *self = Host::new(self.shape(), params);
        Ok(())
    }

    fn step(&mut self, batch: &[Row], adamw: AdamW) -> Result<()> {
        self.update(batch, adamw);
        Ok(())
    }

    fn save(&self, path: &Path) -> Result<()> {
        self.state().save(path)
    }

    fn weights(&self) -> Result<Vec<f32>> {
        Ok(self.state().params.clone())
    }

    fn answers(&mut self, cells: &[Row]) -> Result<(usize, f64)> {
        Ok(self.score(cells))
    }
}

/// Train one network, saving it after 15%, 30%, 50% and all of its updates; its scores at the end on the
/// training half and on the other one, as counts and mean losses.
fn train(trainer: &mut impl Trainer, job: &Job, folder: &Path) -> Result<[(usize, f64); 2]> {
    let mut split = Split::new(job.half);
    let mut cells: Vec<Row> = match job.sample {
        Sample::Table => split.train.iter().chain(&split.heldout).copied().collect(),
        Sample::First(count) => split.train.iter().chain(&split.heldout).copied().take(count).collect(),
        _ => split.train.clone(),
    };
    trainer.begin(job.initial())?;
    let mut sampler = Sampler::new(job.order, cells.len());
    std::fs::create_dir_all(folder)?;
    let saved = [3, 6, 10, 20].map(|twentieths| job.updates * twentieths / 20);
    for update in 1..=job.updates {
        if let Some((_, half)) = job.switch.filter(|&(last, _)| update == last + 1) {
            split = Split::new(half);
            (cells, sampler) = (split.train.clone(), Sampler::new(job.order, split.train.len()));
        }
        let batch: Vec<Row> = match job.sample {
            Sample::WholeHalf => cells.clone(),
            _ => sampler.next().iter().map(|&place| cells[place]).collect(),
        };
        trainer.step(&batch, job.adamw)?;
        if saved.contains(&update) {
            trainer.save(&folder.join(format!("e{update:05}.bin")))?;
        }
    }
    Ok([trainer.answers(&split.train)?, trainer.answers(&split.heldout)?])
}

const RUNS: &str = "label,run,updates,train_correct,train_loss,heldout_correct,heldout_loss,seconds";

/// The file of the runs' scores in `out`, open at its end.
fn scores(out: &Path) -> Result<std::fs::File> {
    std::fs::create_dir_all(out)?;
    let path = out.join("runs.csv");
    let fresh = !path.exists();
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
    if fresh {
        writeln!(file, "{RUNS}")?;
    }
    Ok(file)
}

/// The networks of a design, or `count` of them from place `from`, but for those whose last checkpoint is there.
fn missing(name: &str, out: &Path, (from, count): (usize, usize)) -> Result<Vec<Job>> {
    let mut jobs: Vec<Job> = design(name)?.into_iter().skip(from).take(count).collect();
    jobs.retain(|job| !job.folder(out).join(format!("e{:05}.bin", job.updates)).exists());
    Ok(jobs)
}

/// The network of a job.
fn shape(job: &Job) -> Shape {
    Shape { bound: job.bound, ..Shape::new(128, 1, 128) }
}

/// Train a job, and add its scores to `runs`.
fn finish(trainer: &mut impl Trainer, job: &Job, out: &Path, mut runs: &std::fs::File) -> Result<()> {
    let (folder, clock) = (job.folder(out), std::time::Instant::now());
    let [(train, train_loss), (heldout, heldout_loss)] = train(trainer, job, &folder)?;
    let run = folder.file_name().and_then(|name| name.to_str()).unwrap_or("");
    let seconds = clock.elapsed().as_secs_f64();
    let row = format!(
        "{},{run},{},{train},{train_loss:.4e},{heldout},{heldout_loss:.4e},{seconds:.1}\n",
        job.label, job.updates
    );
    runs.write_all(row.as_bytes())?;
    print!("{row}");
    Ok(())
}

/// `causes train DESIGN OUT [FROM COUNT]`: the networks of a design on the graphics card.
fn train_design(name: &str, out: &Path, places: (usize, usize)) -> Result<()> {
    let (runs, cuda) = (scores(out)?, Cuda::new()?);
    let mut engine: Option<(Shape, Engine)> = None;
    for job in missing(name, out, places)? {
        if engine.as_ref().is_none_or(|(built, _)| *built != shape(&job)) {
            engine = Some((shape(&job), Engine::new(&cuda, shape(&job), &job.initial())?));
        }
        finish(&mut engine.as_mut().expect("the engine was built above").1, &job, out, &runs)?;
    }
    Ok(())
}

/// `causes host DESIGN OUT [FROM COUNT]`: the same on three threads of the processor.
fn host_design(name: &str, out: &Path, places: (usize, usize)) -> Result<()> {
    let (runs, jobs) = (scores(out)?, missing(name, out, places)?);
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let work = || -> Result<()> {
            while let Some(job) = jobs.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                finish(&mut Host::new(shape(job), job.initial()), job, out, &runs)?;
            }
            Ok(())
        };
        let workers: Vec<_> = (0..3).map(|_| scope.spawn(work)).collect();
        workers.into_iter().try_for_each(|worker| worker.join().expect("a worker trains its networks"))
    })
}

/// `causes read OUT.csv DIR`: `waves` for every checkpoint `DIR/LABEL/RUN/e*.bin`, the run named `LABEL/RUN`.
fn read(out: &Path, directory: &Path) -> Result<()> {
    let mut files = Vec::new();
    for label in std::fs::read_dir(directory)? {
        let label = label?.path();
        for run in std::fs::read_dir(&label).into_iter().flatten() {
            for file in std::fs::read_dir(run?.path())? {
                files.push(file?.path());
            }
        }
    }
    files.sort();
    let named = |path: &Path| path.file_name().and_then(|name| name.to_str()).unwrap_or("").to_string();
    let one = |path: &PathBuf| -> Result<Vec<String>> {
        let run = path.parent().ok_or("a checkpoint lies in its run's folder")?;
        let label = named(run.parent().ok_or("a run lies in its label's folder")?);
        let update: usize = named(path).trim_start_matches('e').trim_end_matches(".bin").parse()?;
        let bound = (label != "silu").then_some(BOUND);
        let shape = Shape { bound, ..Shape::new(128, 1, 128) };
        Ok(waves::rows(&format!("{label}/{}", named(run)), update, &State::load(path)?.params, shape))
    };
    let mut output = std::io::BufWriter::new(std::fs::File::create(out)?);
    writeln!(output, "{}", waves::HEADER)?;
    for files in files.chunks(3) {
        let blocks: Vec<Result<Vec<String>>> = std::thread::scope(|scope| {
            let workers: Vec<_> = files.iter().map(|file| scope.spawn(move || one(file))).collect();
            workers.into_iter().map(|worker| worker.join().expect("a worker reads its file")).collect()
        });
        for block in blocks {
            for row in block? {
                writeln!(output, "{row}")?;
            }
        }
    }
    Ok(())
}

/// The outcome of one run at one time.
#[derive(Clone, Debug, PartialEq)]
struct Outcome {
    /// 1 for a frequency that wins, 0 for the others.
    wins: Vec<f64>,
    /// The share of each frequency in the power of the rows.
    shares: Vec<f64>,
    /// The drive of each frequency.
    drives: Vec<f64>,
    /// The strength of the units at each frequency, the sum of `A B C / 8`.
    sizes: Vec<f64>,
}

impl Outcome {
    fn empty() -> Self {
        let zeros = vec![0.0; FREQUENCIES];
        Self { wins: zeros.clone(), shares: zeros.clone(), drives: zeros.clone(), sizes: zeros }
    }

    /// Take in one row of `waves`: one frequency.
    fn read(&mut self, fields: &[&str]) -> Result<()> {
        let place = fields[2].parse::<usize>()? - 1;
        self.wins[place] = fields[9].parse()?;
        self.shares[place] = fields[3].parse()?;
        self.drives[place] = fields[4].parse()?;
        self.sizes[place] = fields[5].parse()?;
        Ok(())
    }
}

/// Its causes: the seeds of the table, `Up`, `Down`, the half and the batch order.
type Causes = [u32; 5];

/// The outcomes of `causes read`, by label and time (0 to 3, the fourth being the end), then by causes.
fn outcomes(text: &str) -> Result<BTreeMap<(String, usize), BTreeMap<Causes, Outcome>>> {
    let mut by_run: BTreeMap<(String, Causes), BTreeMap<usize, Outcome>> = BTreeMap::new();
    for line in text.lines().skip(1) {
        let fields: Vec<&str> = line.split(',').collect();
        let (label, run) = fields[0].split_once('/').ok_or("a run is LABEL/SEEDS")?;
        let seeds: Vec<u32> = run.split('-').map(str::parse).collect::<std::result::Result<_, _>>()?;
        let causes: Causes = seeds.try_into().map_err(|_| "a run has five seeds")?;
        let outcome =
            by_run.entry((label.into(), causes)).or_default().entry(fields[1].parse()?).or_insert_with(Outcome::empty);
        outcome.read(&fields)?;
    }
    let mut all: BTreeMap<(String, usize), BTreeMap<Causes, Outcome>> = BTreeMap::new();
    for ((label, causes), times) in by_run {
        for (time, outcome) in times.into_values().enumerate() {
            all.entry((label.clone(), time)).or_default().insert(causes, outcome);
        }
    }
    Ok(all)
}

/// Pearson's correlation, 0 when one side is constant.
fn correlation(first: &[f64], second: &[f64]) -> f64 {
    let count = first.len() as f64;
    let (mean, other) = (first.iter().sum::<f64>() / count, second.iter().sum::<f64>() / count);
    let product = |x: &[f64], x_mean: f64, y: &[f64], y_mean: f64| -> f64 {
        x.iter().zip(y).map(|(x, y)| (x - x_mean) * (y - y_mean)).sum()
    };
    let scale = (product(first, mean, first, mean) * product(second, other, second, other)).sqrt();
    if scale > 0.0 { product(first, mean, second, other) / scale } else { 0.0 }
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// The least and the largest value.
fn range(values: &[f64]) -> (f64, f64) {
    values.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), &value| (low.min(value), high.max(value)))
}

/// The crossed design: one outcome for each start, half and batch order.
struct Crossed {
    sizes: [usize; 3],
    /// `cells[(start · halves + half) · orders + order]`.
    cells: Vec<Outcome>,
}

impl Crossed {
    fn new(outcomes: &BTreeMap<Causes, Outcome>) -> Result<Self> {
        let levels = |place: usize| outcomes.keys().map(|causes| causes[place]).collect::<BTreeSet<u32>>();
        let sizes = [2, 3, 4].map(|place| levels(place).len());
        if outcomes.len() != sizes.iter().product::<usize>() {
            return Err("the crossed design is not complete".into());
        }
        // The keys are sorted by start, half and order, so the values come in the order of `cells`.
        Ok(Self { sizes, cells: outcomes.values().cloned().collect() })
    }

    fn levels(&self, cell: usize) -> [usize; 3] {
        let [_, halves, orders] = self.sizes;
        [cell / (halves * orders), cell / orders % halves, cell % orders]
    }

    /// `measure` of every pair of runs, as a full table.
    fn pairs(&self, measure: impl Fn(&Outcome, &Outcome) -> f64) -> Vec<Vec<f64>> {
        self.cells.iter().map(|first| self.cells.iter().map(|second| measure(first, second)).collect()).collect()
    }

    /// The mean of `pairs` over the pairs of places that agree in exactly the factors marked in `shared`,
    /// the run at each place being `placed[place]`; with `one`, over the pairs whose first place has that
    /// level of `one.0`.
    fn class(
        &self,
        pairs: &[Vec<f64>],
        shared: [bool; 3],
        placed: &[usize],
        one: Option<(usize, usize)>,
    ) -> (f64, usize) {
        let (mut sum, mut count) = (0.0, 0);
        for first in 0..self.cells.len() {
            let levels = self.levels(first);
            if one.is_some_and(|(factor, level)| levels[factor] != level) {
                continue;
            }
            for second in 0..self.cells.len() {
                let others = self.levels(second);
                if first != second && (0..3).all(|factor| (levels[factor] == others[factor]) == shared[factor]) {
                    sum += pairs[placed[first]][placed[second]];
                    count += 1;
                }
            }
        }
        (sum / count as f64, count / 2)
    }

    /// The runs at each place after the levels of `factor` are permuted within every combination of the
    /// other two.
    fn permuted(&self, factor: usize, random: &mut Random) -> Vec<usize> {
        let mut groups: BTreeMap<[usize; 3], Vec<usize>> = BTreeMap::new();
        for cell in 0..self.cells.len() {
            let mut key = self.levels(cell);
            key[factor] = 0;
            groups.entry(key).or_default().push(cell);
        }
        let mut placed = vec![0; self.cells.len()];
        for places in groups.values() {
            let mut runs = places.clone();
            random.shuffle(&mut runs);
            places.iter().zip(runs).for_each(|(&place, run)| placed[place] = run);
        }
        placed
    }

    /// How many pairs of a start and a frequency win in exactly `m` of the runs of that start, for `m` from 0.
    fn repeats(&self, placed: &[usize]) -> Vec<usize> {
        let runs = self.sizes[1] * self.sizes[2];
        let mut counts = vec![0; runs + 1];
        for places in placed.chunks(runs) {
            for frequency in 0..FREQUENCIES {
                counts[places.iter().filter(|&&place| self.cells[place].wins[frequency] > 0.0).count()] += 1;
            }
        }
        counts
    }

    /// The share of permutations of `factor` whose overlap in the class `shared` is at least the design's.
    fn chance(&self, pairs: &[Vec<f64>], shared: [bool; 3], factor: usize) -> f64 {
        let own: Vec<usize> = (0..self.cells.len()).collect();
        let actual = self.class(pairs, shared, &own, None).0;
        let mut random = Random(0x6361757365730001 ^ factor as u64);
        let as_large = (0..PERMUTATIONS)
            .filter(|_| self.class(pairs, shared, &self.permuted(factor, &mut random), None).0 >= actual - 1e-12)
            .count();
        (as_large + 1) as f64 / (PERMUTATIONS + 1) as f64
    }
}

/// Matched pairs `(first[i], second[i])` against the pairs of other places: the mean overlap of the matched
/// ones, its range, the mean of all others, and the share of permutations that match as well.
fn matched(first: &[&Outcome], second: &[&Outcome], measure: impl Fn(&Outcome, &Outcome) -> f64) -> [f64; 5] {
    let pairs: Vec<Vec<f64>> =
        first.iter().map(|first| second.iter().map(|second| measure(first, second)).collect()).collect();
    let count = first.len();
    let own: Vec<f64> = (0..count).map(|place| pairs[place][place]).collect();
    let others: Vec<f64> = (0..count)
        .flat_map(|place| (0..count).filter(move |&other| other != place).map(move |other| (place, other)))
        .map(|(place, other)| pairs[place][other])
        .collect();
    let mut random = Random(0x6361757365730002);
    let mut order: Vec<usize> = (0..count).collect();
    let actual: f64 = own.iter().sum();
    let as_large = (0..PERMUTATIONS)
        .filter(|_| {
            random.shuffle(&mut order);
            order.iter().enumerate().map(|(place, &other)| pairs[place][other]).sum::<f64>() >= actual - 1e-12
        })
        .count();
    let (low, high) = range(&own);
    [mean(&own), low, high, mean(&others), (as_large + 1) as f64 / (PERMUTATIONS + 1) as f64]
}

fn overlap(first: &Outcome, second: &Outcome) -> f64 {
    correlation(&first.wins, &second.wins)
}

fn agreement(first: &Outcome, second: &Outcome) -> f64 {
    correlation(&first.shares, &second.shares)
}

/// How many frequencies win in both.
fn common(first: &Outcome, second: &Outcome) -> f64 {
    first.wins.iter().zip(&second.wins).map(|(first, second)| first * second).sum()
}

/// `causes compare FILE.csv`: the tables of `waves/causes.md`.
fn compare(file: &Path) -> Result<()> {
    let all = outcomes(&std::fs::read_to_string(file)?)?;
    let last = 3;
    let plain = all.get(&("plain".to_string(), last)).ok_or("no plain runs")?;
    let sizes: Vec<f64> = plain.values().map(|outcome| outcome.wins.iter().sum()).collect();
    println!("{} plain runs, winners mean {:.2}, range {:?}", plain.len(), mean(&sizes), range(&sizes));
    let classes = [
        ("nothing", [false, false, false], None),
        ("batches", [false, false, true], Some(2)),
        ("half", [false, true, false], Some(1)),
        ("half, batches", [false, true, true], Some(2)),
        ("start", [true, false, false], Some(0)),
        ("start, batches", [true, false, true], Some(2)),
        ("start, half", [true, true, false], Some(0)),
    ];
    println!("time,shared,pairs,overlap,least of starts,most of starts,chance of overlap,agreement,common");
    for time in 0..=last {
        let crossed = Crossed::new(&all[&("plain".to_string(), time)])?;
        let own: Vec<usize> = (0..crossed.cells.len()).collect();
        let (overlaps, agreements, commons) = (crossed.pairs(overlap), crossed.pairs(agreement), crossed.pairs(common));
        for (name, shared, factor) in classes {
            let (value, count) = crossed.class(&overlaps, shared, &own, None);
            let by_start: Vec<f64> =
                (0..crossed.sizes[0]).map(|start| crossed.class(&overlaps, shared, &own, Some((0, start))).0).collect();
            let (low, high) = range(&by_start);
            let chance = factor.map_or("".into(), |factor| format!("{:.4}", crossed.chance(&overlaps, shared, factor)));
            println!(
                "{time},{name},{count},{value:.3},{low:.3},{high:.3},{chance},{:.3},{:.2}",
                crossed.class(&agreements, shared, &own, None).0,
                crossed.class(&commons, shared, &own, None).0
            );
        }
    }
    let crossed = Crossed::new(plain)?;
    let own: Vec<usize> = (0..crossed.cells.len()).collect();
    let overlaps = crossed.pairs(overlap);
    for (name, shared) in [("start", [true, false, false]), ("start and half", [true, true, false])] {
        let by_start: Vec<f64> =
            (0..crossed.sizes[0]).map(|start| crossed.class(&overlaps, shared, &own, Some((0, start))).0).collect();
        println!("overlap of the runs that share the {name}, by start: {by_start:.3?}");
    }
    println!("wins of a frequency in the runs of one start, from 0 to all: {:?}", crossed.repeats(&own));
    let mut random = Random(0x6361757365730003);
    let mut by_chance = vec![0.0; crossed.sizes[1] * crossed.sizes[2] + 1];
    for _ in 0..PERMUTATIONS {
        let counts = crossed.repeats(&crossed.permuted(0, &mut random));
        by_chance.iter_mut().zip(counts).for_each(|(sum, count)| *sum += count as f64 / PERMUTATIONS as f64);
    }
    println!("the same with the starts permuted: {by_chance:.2?}");
    println!("label,against,runs,winners,overlap,least,most,other starts,chance,agreement,other starts");
    let plain_on = |half: u32| -> Vec<&Outcome> {
        plain.iter().filter(|(causes, _)| causes[3..] == [half, ORDERS[0]]).map(|(_, run)| run).collect()
    };
    let base = plain_on(*HALVES.start());
    for ((label, time), runs) in &all {
        if *time == last && label == "three-quarters" {
            let crossed = Crossed::new(runs)?;
            let own: Vec<usize> = (0..crossed.cells.len()).collect();
            let (overlaps, agreements) = (crossed.pairs(overlap), crossed.pairs(agreement));
            for (name, shared) in
                [("nothing", [false, false, true]), ("half", [false, true, true]), ("start", [true, false, true])]
            {
                let (value, count) = crossed.class(&overlaps, shared, &own, None);
                let by_start: Vec<f64> = (0..crossed.sizes[0])
                    .map(|start| crossed.class(&overlaps, shared, &own, Some((0, start))).0)
                    .collect();
                let ((low, high), agreed) = (range(&by_start), crossed.class(&agreements, shared, &own, None).0);
                if name == "start" {
                    println!("{label}, by start: {by_start:.3?}");
                }
                println!(
                    "{label}, {name} shared: {count} pairs, overlap {value:.3} ({low:.3} to {high:.3}), agreement {agreed:.3}"
                );
            }
        }
        if *time != last || label == "plain" || runs.len() != base.len() {
            continue;
        }
        let place = ["table", "up", "down"].iter().position(|part| part == label);
        // Sorted by the seed of the table first; put them in the order of the start that gave the named part.
        let mut runs: Vec<(&Causes, &Outcome)> = runs.iter().collect();
        runs.sort_by_key(|(causes, _)| causes[place.unwrap_or(0)]);
        let own: Vec<&Outcome> = runs.iter().map(|(_, run)| *run).collect();
        let winners = mean(&own.iter().map(|run| run.wins.iter().sum()).collect::<Vec<f64>>());
        let mut sides = vec![("same start", base.clone())];
        if place.is_some() {
            let mut rest = base.clone();
            rest.rotate_left(1);
            sides = vec![("start of the one part", base.clone()), ("start of the two others", rest)];
        }
        if label.starts_with("switch") {
            sides = vec![("first half", base.clone()), ("second half", plain_on(*HALVES.start() + 1))];
        }
        if let Some(first) = all.get(&("whole-table".to_string(), last)).filter(|_| label == "whole-table-order") {
            sides.push(("other order on the whole table", first.values().collect()));
        }
        for (against, side) in sides {
            if label.starts_with("whole-table") {
                let by_start: Vec<f64> = own.iter().zip(&side).map(|(run, other)| overlap(run, other)).collect();
                println!("{label}, against {against}, by start: {by_start:.3?}");
            }
            let [value, low, high, others, chance] = matched(&own, &side, overlap);
            let [agreed, _, _, agreed_others, _] = matched(&own, &side, agreement);
            println!(
                "{label},{against},{},{winners:.2},{value:.3},{low:.3},{high:.3},{others:.3},{chance:.4},{agreed:.3},{agreed_others:.3}",
                own.len()
            );
        }
    }
    Ok(())
}

/// `causes train|host DESIGN OUT [FROM COUNT]`, `causes read OUT.csv DIR`, `causes compare FILE.csv`,
/// `causes origins FILE.csv...`, `causes push FILE.csv [CHECKPOINTS EPOCHS]`, `causes twins FIRST.csv SECOND.csv` or
/// `causes seeds WAVES.csv`.
pub fn command(args: &[String]) -> Result<()> {
    let words: Vec<&str> = args.iter().map(String::as_str).collect();
    match words[..] {
        ["train", name, out] => train_design(name, Path::new(out), (0, usize::MAX)),
        ["train", name, out, from, count] => train_design(name, Path::new(out), (from.parse()?, count.parse()?)),
        ["host", name, out] => host_design(name, Path::new(out), (0, usize::MAX)),
        ["host", name, out, from, count] => host_design(name, Path::new(out), (from.parse()?, count.parse()?)),
        ["read", out, directory] => read(Path::new(out), Path::new(directory)),
        ["compare", file] => compare(Path::new(file)),
        ["swap", folder] => swap::compare(Path::new(folder)),
        ["origins", ref files @ ..] if !files.is_empty() => origins::origins(files),
        ["twins", first, second] => origins::twins(first, second),
        ["seeds", file] => origins::seeds(file),
        ["push", file] => origins::push(file, None),
        ["push", file, folder, epochs] => origins::push(file, Some((folder, epochs))),
        ["sufficient", ref words @ ..] => sufficient::command(words),
        _ => Err("usage: causes train|host DESIGN OUT [FROM COUNT] | read OUT.csv DIR | compare FILE.csv | origins FILE.csv... | push FILE.csv [CHECKPOINTS EPOCHS] | twins FIRST.csv SECOND.csv | seeds WAVES.csv | swap FOLDER | sufficient ...".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The weights of three seeds come from the seed's own part, and with one seed they are the plain start.
    #[test]
    fn a_start_is_put_together_from_parts() {
        let shape = Shape::new(12, 1, 16);
        assert_eq!(initial([3, 3, 3], shape), data::initial(3, 12, 1, 16));
        let mixed = initial([3, 4, 5], shape);
        assert_eq!(mixed[..shape.up(0)], data::initial(3, 12, 1, 16)[..shape.up(0)]);
        assert_eq!(mixed[shape.up(0)..shape.down(0)], data::initial(4, 12, 1, 16)[shape.up(0)..shape.down(0)]);
        assert_eq!(mixed[shape.down(0)..], data::initial(5, 12, 1, 16)[shape.down(0)..]);
    }

    #[test]
    fn designs_have_their_sizes_and_distinct_folders() -> Result<()> {
        for (name, count) in [
            ("crossed", 64),
            ("parts", 24),
            ("recipes", 56),
            ("orders", 8),
            ("three-quarters", 16),
            ("switch", 48),
            ("shares", 144),
            ("descent:1:3000", 8),
        ] {
            let jobs = design(name)?;
            let folders: BTreeSet<PathBuf> = jobs.iter().map(|job| job.folder(Path::new("out"))).collect();
            assert_eq!((jobs.len(), folders.len()), (count, count), "{name}");
        }
        Ok(())
    }

    /// A crossed design of `effects`: an outcome with 1 at the levels' own places.
    fn planted(which: usize) -> Crossed {
        let sizes = [4, 3, 2];
        let cells = (0..24)
            .map(|cell| {
                let level = [cell / 6, cell / 2 % 3, cell % 2][which];
                let mut wins = vec![0.0; FREQUENCIES];
                (0..5).for_each(|place| wins[5 * level + place] = 1.0);
                Outcome { shares: wins.clone(), drives: wins.clone(), sizes: wins.clone(), wins }
            })
            .collect();
        Crossed { sizes, cells }
    }

    /// An outcome set by one factor alone: runs that share it agree fully, the others not, and the
    /// permutation test finds that factor and no other.
    #[test]
    fn the_deciding_factor_is_found() {
        let shared = [[true, false, false], [false, true, false]];
        for which in 0..2 {
            let crossed = planted(which);
            let pairs = crossed.pairs(overlap);
            let own: Vec<usize> = (0..24).collect();
            assert!((crossed.class(&pairs, shared[which], &own, None).0 - 1.0).abs() < 1e-12);
            assert!(crossed.class(&pairs, shared[1 - which], &own, None).0 < 0.0);
            assert!(crossed.chance(&pairs, shared[which], which) < 0.001);
            assert!(crossed.chance(&pairs, shared[1 - which], 1 - which) > 0.99);
            // Decided by the start: 5 frequencies of each of the 4 starts win in all 6 runs, the others in none.
            let repeats = crossed.repeats(&own);
            assert_eq!(repeats.iter().sum::<usize>(), 4 * FREQUENCIES);
            assert_eq!(repeats[6], if which == 0 { 20 } else { 0 });
        }
    }

    #[test]
    fn matched_pairs_are_told_from_others() {
        let crossed = planted(0);
        let first: Vec<&Outcome> = crossed.cells.iter().step_by(6).collect();
        let [value, low, high, others, chance] = matched(&first, &first, overlap);
        assert!((value - 1.0).abs() < 1e-12 && (low - 1.0).abs() < 1e-12 && (high - 1.0).abs() < 1e-12);
        // One order of four matches: 1/24.
        assert!(others < 0.0 && (chance - 1.0 / 24.0).abs() < 0.01, "{others} {chance}");
    }

    #[test]
    fn outcomes_are_read_by_label_time_and_causes() -> Result<()> {
        let mut text = format!("{}\n", waves::HEADER);
        for (update, winner) in [(450, 3), (3000, 7)] {
            for frequency in 1..=FREQUENCIES {
                let main = u8::from(frequency == winner);
                text += &format!("plain/1-1-1-2-3,{update},{frequency},0.5,0,0,0,0,0,{main}\n");
            }
        }
        let all = outcomes(&text)?;
        let late = &all[&("plain".to_string(), 1)][&[1, 1, 1, 2, 3]];
        assert_eq!((late.wins[6], late.wins.iter().sum::<f64>(), late.shares[0]), (1.0, 1.0, 0.5));
        Ok(())
    }
}
