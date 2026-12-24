//! S16 of `task.md`, planting: networks trained from starts that were changed on purpose, to ask whether
//! the start decides which waves a network ends with, and whether we can choose them.
//!
//! A plan holds a line for each network:
//!
//! ```text
//! ARM NETWORK ROWS/UNITS/SPLIT/BATCHES CHANGE...
//! ```
//!
//! `ROWS` and `UNITS` are the seeds of the table and of `Up` and `Down`, `SPLIT` and `BATCHES` those of
//! the data. The changes are made in their order, and each one that touches the rows leaves the power of
//! the 96 rows of the units as it was:
//!
//! - `gain:FACTOR:K+K+...` multiplies the part of frequency `K` in the rows by `FACTOR`;
//! - `noise:SIZE:SEED` adds a Gaussian table of `SIZE` times the norm of the rows;
//! - `turn:STEPS:K+K+...` moves the part of frequency `K` by `STEPS` along the discrete log;
//! - `profile:SEED` gives every frequency the power it has in the rows of `SEED`;
//! - `blind:K+K+...` takes out of `Up` and `Down` all they read of the part of frequency `K`.

use crate::data::{self, P, Sampler, Split};
use crate::engine::{AdamW, Engine};
use crate::explain::Spectrum;
use crate::model::{Shape, Variant};
use crate::recipe::Recipe;
use crate::{Result, waves};
use kernite_cuda::Cuda;
use std::io::Write;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

type Table = Vec<Vec<f64>>;

/// The highest frequency of the 96 units.
const HIGHEST: usize = (P - 1) / 2;

/// One change of the first weights.
#[derive(Clone, Debug, PartialEq)]
enum Change {
    Gain(f64, Vec<usize>),
    Noise(f64, u32),
    Turn(usize, Vec<usize>),
    Profile(u32),
    Blind(Vec<usize>),
}

fn frequencies(text: &str) -> Result<Vec<usize>> {
    let list: Vec<usize> = text.split('+').map(str::parse).collect::<std::result::Result<_, _>>()?;
    if list.iter().any(|&frequency| !(1..=HIGHEST).contains(&frequency)) {
        return Err(format!("{text}: a frequency is 1 to {HIGHEST}").into());
    }
    Ok(list)
}

impl std::str::FromStr for Change {
    type Err = Box<dyn std::error::Error + Send + Sync>;

    fn from_str(text: &str) -> Result<Self> {
        let fields: Vec<&str> = text.split(':').collect();
        match fields[..] {
            ["gain", factor, list] => Ok(Change::Gain(factor.parse()?, frequencies(list)?)),
            ["noise", size, seed] => Ok(Change::Noise(size.parse()?, seed.parse()?)),
            ["turn", steps, list] => Ok(Change::Turn(steps.parse()?, frequencies(list)?)),
            ["profile", seed] => Ok(Change::Profile(seed.parse()?)),
            ["blind", list] => Ok(Change::Blind(frequencies(list)?)),
            _ => Err(format!("{text}: no such change").into()),
        }
    }
}

/// A line of a plan.
#[derive(Clone, Debug)]
struct Planted {
    arm: String,
    network: String,
    /// The seeds of the rows, of `Up` and `Down`, of the split and of the minibatches.
    seeds: [u32; 4],
    changes: Vec<Change>,
    text: String,
}

fn plan(text: &str) -> Result<Vec<Planted>> {
    let read = |line: &str| -> Result<Planted> {
        let mut words = line.split_whitespace();
        let (Some(arm), Some(network), Some(seeds)) = (words.next(), words.next(), words.next()) else {
            return Err(format!("{line}: a line is ARM NETWORK ROWS/UNITS/SPLIT/BATCHES CHANGE...").into());
        };
        let seeds: Vec<u32> = seeds.split('/').map(str::parse).collect::<std::result::Result<_, _>>()?;
        let words: Vec<&str> = words.collect();
        Ok(Planted {
            arm: arm.into(),
            network: network.into(),
            seeds: seeds.try_into().map_err(|_| format!("{line}: four seeds"))?,
            changes: words.iter().map(|word| word.parse()).collect::<Result<_>>()?,
            text: words.join(" "),
        })
    };
    text.lines().filter(|line| !line.trim().is_empty() && !line.starts_with('#')).map(read).collect()
}

fn power(rows: &[Vec<f64>]) -> f64 {
    rows.iter().flatten().map(|value| value * value).sum()
}

fn rows_of(weights: &[f32], width: usize) -> Table {
    weights[..P * width].chunks(width).map(|row| row.iter().copied().map(f64::from).collect()).collect()
}

/// Takes out of each of the vectors `matrix[place(vector, channel)]` its part in the span of `directions`.
fn project_out(matrix: &mut [f32], directions: &[Vec<f64>], vectors: usize, place: impl Fn(usize, usize) -> usize) {
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for direction in directions {
        let mut rest = direction.clone();
        for known in &basis {
            let product: f64 = rest.iter().zip(known).map(|(value, other)| value * other).sum();
            rest.iter_mut().zip(known).for_each(|(value, other)| *value -= product * other);
        }
        let norm = rest.iter().map(|value| value * value).sum::<f64>().sqrt();
        if norm > 1e-9 {
            basis.push(rest.into_iter().map(|value| value / norm).collect());
        }
    }
    for vector in 0..vectors {
        for direction in &basis {
            let product: f64 = direction
                .iter()
                .enumerate()
                .map(|(channel, value)| value * f64::from(matrix[place(vector, channel)]))
                .sum();
            for (channel, value) in direction.iter().enumerate() {
                let weight = &mut matrix[place(vector, channel)];
                *weight = (f64::from(*weight) - product * value) as f32;
            }
        }
    }
}

/// The turn `J` of each pair of channels by a quarter, as the divisor is read (`model.rs`).
fn quarter(row: &[f64]) -> Vec<f64> {
    (0..row.len()).map(|channel| if channel % 2 == 0 { -row[channel + 1] } else { row[channel - 1] }).collect()
}

fn apply(weights: &mut [f32], shape: Shape, change: &Change) {
    let Shape { width, hidden, .. } = shape;
    let rows = rows_of(weights, width);
    let changed = match change {
        Change::Gain(factor, list) => {
            Spectrum::of(&rows).table(|frequency| (if list.contains(&frequency) { *factor } else { 1.0 }, 0))
        }
        Change::Turn(steps, list) => {
            Spectrum::of(&rows).table(|frequency| (1.0, if list.contains(&frequency) { *steps } else { 0 }))
        }
        Change::Profile(seed) => {
            let donor = Spectrum::of(&rows_of(&data::initial(*seed, width, shape.depth, hidden), width)).shares();
            let spectrum = Spectrum::of(&rows);
            let own = spectrum.shares();
            spectrum.table(|frequency| ((donor[frequency] / own[frequency]).sqrt(), 0))
        }
        Change::Noise(size, seed) => {
            let mut random = data::Random(u64::from(*seed) ^ 0x706c616e74000000);
            let mut noise: Table = random
                .normals(P * width, 1.0)
                .chunks(width)
                .map(|row| row.iter().copied().map(f64::from).collect())
                .collect();
            let factor = size * (power(&rows[1..]) / power(&noise[1..])).sqrt();
            for (row, noise) in rows.iter().zip(&mut noise) {
                row.iter().zip(noise).for_each(|(value, noise)| *noise = value + factor * *noise);
            }
            noise[0].clone_from(&rows[0]);
            noise
        }
        Change::Blind(list) => {
            let spectrum = Spectrum::of(&rows);
            let mut directions = Vec::new();
            for &frequency in list {
                let part = spectrum.table(|other| (f64::from(u8::from(other == frequency)), 0));
                // The parts of the rows of 1 and of 5 span the plane of the frequency.
                directions.extend([part[1].clone(), part[5].clone()]);
            }
            let turned: Vec<Vec<f64>> = directions.iter().map(|direction| quarter(direction)).collect();
            project_out(&mut weights[shape.down(0)..], &directions, hidden, |unit, channel| unit * width + channel);
            directions.extend(turned);
            let up = shape.up(0)..shape.down(0);
            project_out(&mut weights[up], &directions, hidden, |unit, channel| channel * hidden + unit);
            return;
        }
    };
    let factor = (power(&rows[1..]) / power(&changed[1..])).sqrt();
    for (number, row) in changed.iter().enumerate().skip(1) {
        for (weight, value) in weights[number * width..].iter_mut().zip(row) {
            *weight = (factor * value) as f32;
        }
    }
}

/// The first weights of a line of a plan, and the norm of what the changes did to them over the norm of
/// the rows.
fn start(planted: &Planted, shape: Shape) -> (Vec<f32>, f64) {
    let [rows, units, ..] = planted.seeds;
    let mut weights = data::initial(rows, shape.width, shape.depth, shape.hidden);
    let table = P * shape.width;
    if units != rows {
        weights[table..].copy_from_slice(&data::initial(units, shape.width, shape.depth, shape.hidden)[table..]);
    }
    let before = weights.clone();
    planted.changes.iter().for_each(|change| apply(&mut weights, shape, change));
    let square = |values: &mut dyn Iterator<Item = f64>| values.map(|value| value * value).sum::<f64>();
    let moved = square(&mut weights.iter().zip(&before).map(|(new, old)| f64::from(new - old)));
    let norm = square(&mut before[shape.width..table].iter().copied().map(f64::from));
    (weights, (moved / norm).sqrt())
}

const HEADER: &str = "arm,network,changes,change_size,train_correct,heldout_correct";

/// Trains one line of a plan and gives the rows of `waves::HEADER` at each of the epochs `read_at`.
fn grow(
    cuda: &Cuda,
    planted: &Planted,
    shape: Shape,
    (adamw, recipe): (AdamW, Recipe),
    (epochs, read_at): (usize, &[usize]),
) -> Result<Vec<String>> {
    let (weights, change_size) = start(planted, shape);
    let [.., split, batches] = planted.seeds;
    let split = Split::new(split);
    let mut sampler = Sampler::new(batches, split.train.len());
    let updates = split.train.len().div_ceil(data::BATCH);
    let mut engine = Engine::new(cuda, shape, &weights)?;
    let mut rows = Vec::new();
    let Planted { arm, network, text, .. } = planted;
    for epoch in 0..=epochs {
        if epoch > 0 {
            for _ in 0..updates {
                let batch: Vec<_> = sampler.next().iter().map(|&place| split.train[place]).collect();
                recipe.step(&mut engine, shape, &batch, adamw, epoch)?;
            }
        }
        if read_at.contains(&epoch) {
            let (train, _) = engine.score(&split.train)?;
            let (heldout, _) = engine.score(&split.heldout)?;
            let prefix = format!("{arm},{network},{text},{change_size:.4},{train},{heldout}");
            let read = waves::rows(network, epoch, &engine.weights()?, shape);
            rows.extend(read.into_iter().map(|row| format!("{prefix},{row}")));
        }
    }
    Ok(rows)
}

/// `planting`, `planting-odds` and `planting-sets`.
pub fn command(command: &str, args: &[String], variant: Variant) -> Result<()> {
    match command {
        "planting" => planting(args, variant),
        "planting-odds" => odds(args),
        _ => sets(args),
    }
}

/// `planting WIDTH 1 HIDDEN OUT.csv PLAN EPOCHS EPOCH,EPOCH,... THREADS RATE:DECAY:EPSILON`: trains the
/// networks of `PLAN` and writes the strength of each frequency at the listed epochs.
fn planting(args: &[String], variant: Variant) -> Result<()> {
    let [width, depth, hidden, out, file, epochs, read_at, threads, trial] = args else {
        return Err("usage: planting WIDTH 1 HIDDEN OUT.csv PLAN EPOCHS EPOCH,... THREADS RATE:DECAY:EPSILON".into());
    };
    let shape = Shape::parse(width, depth, hidden, variant)?;
    if shape.depth != 1 || variant.input_norm {
        return Err("planting reads one block under mask 643".into());
    }
    let networks = plan(&std::fs::read_to_string(file)?)?;
    let adamw = crate::adamw(trial)?;
    let epochs: usize = epochs.parse()?;
    let read_at: Vec<usize> = read_at.split(',').map(str::parse).collect::<std::result::Result<_, _>>()?;
    let mut file = std::io::BufWriter::new(std::fs::File::create(Path::new(out))?);
    writeln!(file, "{HEADER},{}", waves::HEADER)?;
    let (next, file) = (AtomicUsize::new(0), Mutex::new(file));
    let work = || -> Result<()> {
        let cuda = Cuda::new()?;
        while let Some(planted) = networks.get(next.fetch_add(1, Ordering::Relaxed)) {
            let rows = grow(&cuda, planted, shape, (adamw, Recipe::parse(trial)?), (epochs, &read_at))?;
            let mut file = file.lock().expect("the other threads write whole networks");
            for row in rows {
                writeln!(file, "{row}")?;
            }
            file.flush()?;
        }
        Ok(())
    };
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads.parse()?).map(|_| scope.spawn(work)).collect();
        workers.into_iter().map(|worker| worker.join().expect("a worker trains its networks")).collect()
    })
}

/// One frequency of one network: the logarithm of its amplitude in the rows at the start over that of the
/// mean of its network, the luck of its units (`lucks`), and whether it won.
#[derive(Clone, Copy, Debug)]
struct Ticket {
    network: usize,
    advantage: f64,
    /// `ln size - 3 · advantage` over its network's mean, and the drive over the size.
    units: [f64; 2],
    won: bool,
}

/// The distribution function of a standard Gaussian, to 1e-7 (Abramowitz and Stegun 26.2.17).
fn gaussian(value: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.231_641_9 * value.abs());
    let series = [0.319_381_530, -0.356_563_782, 1.781_477_937, -1.821_255_978, 1.330_274_429]
        .iter()
        .rev()
        .fold(0.0, |sum, term| (sum + term) * t);
    let upper = series * density(value);
    if value > 0.0 { 1.0 - upper } else { upper }
}

fn density(value: f64) -> f64 {
    (-value * value / 2.0).exp() / std::f64::consts::TAU.sqrt()
}

/// The largest-likelihood `slopes` of `P(won) = Φ(Σ slopes · causes)`, by Fisher scoring.
fn fit<const COUNT: usize>(trials: &[([f64; COUNT], bool)]) -> [f64; COUNT] {
    let mut slopes = [0.0; COUNT];
    for _ in 0..50 {
        // The information beside the gradient, for the elimination below.
        let mut system = vec![vec![0.0; COUNT + 1]; COUNT];
        for (causes, won) in trials {
            let score = causes.iter().zip(slopes).map(|(cause, slope)| cause * slope).sum::<f64>().clamp(-6.0, 6.0);
            let (chance, height) = (gaussian(score).clamp(1e-9, 1.0 - 1e-9), density(score));
            let weight = height / (chance * (1.0 - chance));
            let error = weight * (f64::from(u8::from(*won)) - chance);
            for (line, cause) in system.iter_mut().zip(causes) {
                line[COUNT] += error * cause;
                line.iter_mut().zip(causes).for_each(|(sum, other)| *sum += weight * height * cause * other);
            }
        }
        for pivot in 0..COUNT {
            let line: Vec<f64> = system[pivot].iter().map(|value| value / system[pivot][pivot]).collect();
            for (place, other) in system.iter_mut().enumerate() {
                let factor = other[pivot];
                if place == pivot {
                    other.clone_from(&line);
                } else {
                    other.iter_mut().zip(&line).for_each(|(value, own)| *value -= factor * own);
                }
            }
        }
        slopes.iter_mut().zip(&system).for_each(|(slope, line)| *slope += line[COUNT]);
    }
    slopes
}

/// The largest-likelihood `(level, slope)` of `P(won) = Φ(level + slope · advantage)`.
fn probit(tickets: &[Ticket]) -> (f64, f64) {
    let trials: Vec<_> = tickets.iter().map(|ticket| ([1.0, ticket.advantage], ticket.won)).collect();
    let [level, slope] = fit(&trials);
    (level, slope)
}

/// `planting-odds FILE.csv EPOCH KIND [ARM...]`: the chance to win against the amplitude in the rows at the
/// start, from a file of `waves` (`KIND` is `natural`) or of `planting` (`planted`: only the frequencies
/// named by a gain, of the arms named). Prints the probit fit with its 95% interval over networks drawn
/// again, and the wins in bins. Frequency 48, a single sign, is left out.
fn odds(args: &[String]) -> Result<()> {
    let [file, epoch, kind, arms @ ..] = args else {
        return Err("usage: planting-odds FILE.csv EPOCH natural|planted [ARM...]".into());
    };
    let planted = kind == "planted";
    let shift = if planted { HEADER.split(',').count() } else { 0 };
    let text = std::fs::read_to_string(file)?;
    // For each network, the share, the drive and the size at the start and the marks at `epoch`, by frequency.
    let mut networks: Vec<(String, [[f64; 3]; HIGHEST + 1], [Option<bool>; HIGHEST + 1], Vec<usize>)> = Vec::new();
    for line in text.lines().skip(1) {
        let fields: Vec<&str> = line.split(',').collect();
        if planted && !arms.is_empty() && !arms.iter().any(|arm| arm == fields[0]) {
            continue;
        }
        let key = if planted { fields[..3].join(",") } else { fields[0].to_string() };
        let place = networks.iter().position(|(name, ..)| *name == key).unwrap_or_else(|| {
            let mut chosen = Vec::new();
            if planted {
                for change in fields[2].split_whitespace() {
                    if let Ok(Change::Gain(_, list)) = change.parse() {
                        chosen.extend(list);
                    }
                }
            } else {
                chosen.extend(1..HIGHEST);
            }
            networks.push((key, [[0.0; 3]; HIGHEST + 1], [None; HIGHEST + 1], chosen));
            networks.len() - 1
        });
        let frequency: usize = fields[shift + 2].parse()?;
        if fields[shift + 1] == "0" {
            for (value, field) in networks[place].1[frequency].iter_mut().zip(&fields[shift + 3..]) {
                *value = field.parse()?;
            }
        }
        if fields[shift + 1] == *epoch {
            networks[place].2[frequency] = Some(fields[shift + 9] == "1");
        }
    }
    let mut tickets = Vec::new();
    for (network, (_, shares, marks, chosen)) in networks.iter().enumerate() {
        let mean = shares[1..HIGHEST].iter().map(|start| start[0]).sum::<f64>() / (HIGHEST - 1) as f64;
        let advantage = |frequency: usize| (shares[frequency][0] / mean).ln() / 2.0;
        let luck = |frequency: usize| shares[frequency][2].ln() - 3.0 * advantage(frequency);
        let mean_luck = (1..HIGHEST).map(luck).sum::<f64>() / (HIGHEST - 1) as f64;
        for &frequency in chosen.iter().filter(|&&frequency| frequency < HIGHEST) {
            if let Some(won) = marks[frequency] {
                let units = [luck(frequency) - mean_luck, shares[frequency][1] / shares[frequency][2]];
                tickets.push(Ticket { network, advantage: advantage(frequency), units, won });
            }
        }
    }
    report(&tickets, networks.len());
    Ok(())
}

fn report(tickets: &[Ticket], networks: usize) {
    let (level, slope) = probit(tickets);
    let mut random = data::Random(0x6f64647300000001);
    let mut drawn: Vec<(f64, f64)> = (0..400)
        .map(|_| {
            let mut again = Vec::with_capacity(tickets.len());
            for _ in 0..networks {
                let chosen = (random.next() % networks as u64) as usize;
                again.extend(tickets.iter().filter(|ticket| ticket.network == chosen));
            }
            probit(&again)
        })
        .filter(|(level, slope)| level.is_finite() && slope.is_finite())
        .collect();
    let bounds = |drawn: &mut Vec<(f64, f64)>, read: fn(&(f64, f64)) -> f64| {
        drawn.sort_by(|first, second| read(first).total_cmp(&read(second)));
        (read(&drawn[drawn.len() / 40]), read(&drawn[drawn.len() - 1 - drawn.len() / 40]))
    };
    let (slopes, levels) = (bounds(&mut drawn, |fit| fit.1), bounds(&mut drawn, |fit| fit.0));
    println!(
        "{networks} networks, {} frequencies, {} won: level {level:.3} [{:.3}, {:.3}], slope {slope:.2} [{:.2}, {:.2}]",
        tickets.len(),
        tickets.iter().filter(|ticket| ticket.won).count(),
        levels.0,
        levels.1,
        slopes.0,
        slopes.1
    );
    let spread = |read: &dyn Fn(&Ticket) -> f64| {
        let mean = tickets.iter().map(read).sum::<f64>() / tickets.len() as f64;
        (tickets.iter().map(|ticket| (read(ticket) - mean).powi(2)).sum::<f64>() / tickets.len() as f64).sqrt()
    };
    let spreads =
        [spread(&|ticket| ticket.advantage), spread(&|ticket| ticket.units[0]), spread(&|ticket| ticket.units[1])];
    let together = |tickets: &[&Ticket]| -> [f64; 4] {
        let row = |ticket: &&Ticket| ([1.0, ticket.advantage, ticket.units[0], ticket.units[1]], ticket.won);
        fit(&tickets.iter().map(row).collect::<Vec<_>>())
    };
    let slopes = together(&tickets.iter().collect::<Vec<_>>());
    let halves =
        [0, 1].map(|half| together(&tickets.iter().filter(|ticket| ticket.network % 2 == half).collect::<Vec<_>>()));
    for (place, name) in [(1, "the table's amplitude"), (2, "the units' size"), (3, "the units' phases")] {
        println!(
            "together: {name}: slope {:.2} (halves of the networks {:.2}, {:.2}), spread {:.4}, moves the score by {:.2}",
            slopes[place],
            halves[0][place],
            halves[1][place],
            spreads[place - 1],
            slopes[place] * spreads[place - 1]
        );
    }
    let edges = [-9.0, -0.5, -0.15, -0.1, -0.06, -0.03, 0.0, 0.03, 0.06, 0.1, 0.15, 0.25, 0.4, 0.6, 9.0];
    for edge in edges.windows(2) {
        let bin: Vec<&Ticket> =
            tickets.iter().filter(|ticket| (edge[0]..edge[1]).contains(&ticket.advantage)).collect();
        if !bin.is_empty() {
            let count = bin.len() as f64;
            let mean = bin.iter().map(|ticket| ticket.advantage).sum::<f64>() / count;
            let won = bin.iter().filter(|ticket| ticket.won).count();
            println!(
                "advantage {mean:+.3} (gain {:.2}): {won} of {} won, {:.3}; the fit says {:.3}",
                mean.exp(),
                bin.len(),
                won as f64 / count,
                gaussian(level + slope * mean)
            );
        }
    }
}

/// The winners of a network at one epoch with the drive of every frequency there and at an earlier one.
#[derive(Clone, Debug, Default)]
struct Outcome {
    won: Vec<usize>,
    drives: Vec<(usize, f64)>,
    last_drives: Vec<(usize, f64)>,
    /// The shares of the frequencies `1..=47` in the rows at the start.
    shares: Vec<(usize, f64)>,
    heldout: usize,
}

/// `(arm, network, changes)` and the outcome of each network of a file of `planting`, or `("", seed, "")`
/// and that of each run of a file of `waves`.
fn outcomes(file: &str, planted: bool, epoch: &str, drive_epoch: &str) -> Result<Vec<([String; 3], Outcome)>> {
    let shift = if planted { HEADER.split(',').count() } else { 0 };
    let mut all: Vec<([String; 3], Outcome)> = Vec::new();
    for line in std::fs::read_to_string(file)?.lines().skip(1) {
        let fields: Vec<&str> = line.split(',').collect();
        let key = if planted {
            [fields[0].to_string(), fields[1].to_string(), fields[2].to_string()]
        } else {
            // A run is named `...-sSEED-RATE_DECAY_EPSILON`.
            let seed = fields[0].split("-s").nth(1).and_then(|rest| rest.split('-').next()).ok_or("a run's name")?;
            [String::new(), seed.to_string(), String::new()]
        };
        let place = all.iter().rposition(|(name, _)| *name == key).unwrap_or_else(|| {
            all.push((key, Outcome::default()));
            all.len() - 1
        });
        let (outcome, frequency) = (&mut all[place].1, fields[shift + 2].parse()?);
        if fields[shift + 1] == drive_epoch {
            outcome.drives.push((frequency, fields[shift + 4].parse()?));
        }
        if fields[shift + 1] == "0" && frequency < HIGHEST {
            outcome.shares.push((frequency, fields[shift + 3].parse()?));
        }
        if fields[shift + 1] == epoch {
            outcome.last_drives.push((frequency, fields[shift + 4].parse()?));
            if planted {
                outcome.heldout = fields[5].parse()?;
            }
            if fields[shift + 9] == "1" {
                outcome.won.push(frequency);
            }
        }
    }
    Ok(all)
}

fn common(first: &[usize], second: &[usize]) -> usize {
    first.iter().filter(|frequency| second.contains(frequency)).count()
}

/// `planting-sets FILE.csv EPOCH WAVES.csv LEVEL SLOPE`: which frequencies won in each network of a plan, how many of
/// them were named by its changes, and how many the untouched networks `A` and `B` of its name
/// `A` or `A-B` had won with (`waves` at epochs 0, 100 and 300). Chance is the mean share of another
/// untouched network's winners. A newcomer won in neither; its rank is by the drive at epoch 100 in `A`
/// among the frequencies that lost there. The gap is the drive of the weakest named frequency against that
/// of the strongest other one at `EPOCH`. `LEVEL` and `SLOPE` are those of `planting-odds` on untouched
/// networks: with them, the wins they foretell for the named and for the other frequencies, 48 left out.
fn sets(args: &[String]) -> Result<()> {
    let [file, epoch, natural, level, slope] = args else {
        return Err("usage: planting-sets FILE.csv EPOCH WAVES.csv LEVEL SLOPE".into());
    };
    let (level, slope): (f64, f64) = (level.parse()?, slope.parse()?);
    let natural = outcomes(natural, false, "300", "100")?;
    let mut planted = outcomes(file, true, epoch, "100")?;
    planted.sort_by(|first, second| first.0.cmp(&second.0));
    let mut totals: Vec<(String, [usize; 11], [f64; 3], Vec<usize>)> = Vec::new();
    for ([arm, network, changes], outcome) in &planted {
        let mut named = Vec::new();
        for change in changes.split_whitespace() {
            if let Change::Gain(_, list) | Change::Blind(list) | Change::Turn(_, list) = change.parse()? {
                named.extend(list);
            }
        }
        named.sort_unstable();
        named.dedup();
        let own: Vec<&Outcome> = network
            .split('-')
            .map(|seed| natural.iter().find(|(key, _)| key[1] == *seed).map(|(_, outcome)| outcome))
            .collect::<Option<_>>()
            .unwrap_or_default();
        let kept = |place: usize| {
            own.get(place).map_or((0, 0), |other| {
                let others: Vec<usize> =
                    other.won.iter().copied().filter(|frequency| !named.contains(frequency)).collect();
                (common(&others, &outcome.won), others.len())
            })
        };
        let (first, second) = (kept(0), kept(1));
        let strangers: Vec<f64> = natural
            .iter()
            .filter(|(key, _)| !network.split('-').any(|seed| key[1] == seed))
            .map(|(_, other)| common(&other.won, &outcome.won) as f64 / other.won.len() as f64)
            .collect();
        let chance = strangers.iter().sum::<f64>() / strangers.len() as f64;
        let inside = common(&named, &outcome.won);
        let named_before = own.first().map_or(0, |other| common(&named, &other.won));
        let mut ranks = Vec::new();
        if let [other] = own[..] {
            let mut losers: Vec<(usize, f64)> =
                other.drives.iter().copied().filter(|(frequency, _)| !other.won.contains(frequency)).collect();
            losers.sort_by(|first, second| second.1.total_cmp(&first.1));
            let new =
                outcome.won.iter().filter(|frequency| !other.won.contains(frequency) && !named.contains(frequency));
            ranks.extend(
                new.filter_map(|new| losers.iter().position(|(frequency, _)| frequency == new)).map(|place| place + 1),
            );
        }
        let chosen = &named;
        let drives = |wanted: bool| {
            outcome
                .last_drives
                .iter()
                .filter(move |(frequency, _)| chosen.contains(frequency) == wanted)
                .map(|(_, drive)| *drive)
        };
        let gap = (drives(true).fold(f64::INFINITY, f64::min), drives(false).fold(f64::NEG_INFINITY, f64::max));
        let mean = outcome.shares.iter().map(|(_, share)| share).sum::<f64>() / outcome.shares.len() as f64;
        let mut foretold = [0.0; 2];
        for (frequency, share) in outcome.shares.iter().filter(|(_, share)| *share > 0.0) {
            foretold[usize::from(!named.contains(frequency))] += gaussian(level + slope * (share / mean).ln() / 2.0);
        }
        let others_won =
            outcome.won.iter().filter(|&&frequency| frequency < HIGHEST && !named.contains(&frequency)).count();
        let exact = usize::from(inside == named.len() && outcome.won.len() == named.len());
        println!(
            "{arm} {network}: named {named:?} won {:?}: {inside} of {} named ({named_before} untouched), {} others, kept {}/{} of A, {}/{} of B, chance {chance:.2}, newcomers' ranks {ranks:?}, drives {:.3} against {:.3}, held out {}",
            outcome.won,
            named.len(),
            outcome.won.len() - inside,
            first.0,
            first.1,
            second.0,
            second.1,
            gap.0,
            gap.1,
            outcome.heldout
        );
        if totals.last().is_none_or(|(name, ..)| name != arm) {
            totals.push((arm.clone(), [0; 11], [0.0; 3], Vec::new()));
        }
        let (_, sums, means, all_ranks) = totals.last_mut().expect("just pushed");
        let counts = [
            1,
            exact,
            inside,
            named.len(),
            named_before,
            first.0,
            first.1,
            second.0,
            second.1,
            usize::from(gap.0 > gap.1),
            others_won,
        ];
        sums.iter_mut().zip(counts).for_each(|(sum, count)| *sum += count);
        means.iter_mut().zip([chance, foretold[0], foretold[1]]).for_each(|(sum, value)| *sum += value);
        all_ranks.extend(ranks);
    }
    println!();
    for (
        arm,
        [networks, exact, inside, named, before, first, first_all, second, second_all, above, others],
        [chance, foretold, others_foretold],
        mut ranks,
    ) in totals
    {
        ranks.sort_unstable();
        let share = |part: usize, whole: usize| part as f64 / whole.max(1) as f64;
        println!(
            "{arm}: {networks} networks, exactly the named {exact}, named won {inside} of {named} = {:.2} (untouched {before} = {:.2}), kept of A {:.2}, of B {:.2}, chance {:.2}, {} newcomers of median rank {}, the named strongest in {above}; wins foretold {foretold:.1} of the named, {others_foretold:.1} of the others, which won {others}",
            share(inside, named),
            share(before, named),
            share(first, first_all),
            share(second, second_all),
            chance / networks as f64,
            ranks.len(),
            ranks.get(ranks.len() / 2).copied().unwrap_or(0)
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHAPE: (usize, usize) = (12, 16);

    fn shape() -> Shape {
        Shape::new(SHAPE.0, 1, SHAPE.1)
    }

    fn planted(changes: &str) -> Planted {
        plan(&format!("arm name 11/12/13/14 {changes}")).unwrap().remove(0)
    }

    /// A gain raises the amplitude of its frequencies by the factor against every other frequency, keeps
    /// the power of the rows, and leaves the row of 0, `Up` and `Down` alone.
    #[test]
    fn a_gain_keeps_the_power() {
        let (before, none) = start(&planted(""), shape());
        let (after, moved) = start(&planted("gain:1.5:3+14"), shape());
        assert_eq!(none, 0.0);
        assert!(moved > 0.0);
        let table = P * SHAPE.0;
        assert_eq!(before[..SHAPE.0], after[..SHAPE.0]);
        assert_eq!(before[table..], after[table..]);
        let (old, new) = (rows_of(&before, SHAPE.0), rows_of(&after, SHAPE.0));
        assert!((power(&old[1..]) / power(&new[1..]) - 1.0).abs() < 1e-6);
        let (old, new) = (Spectrum::of(&old).shares(), Spectrum::of(&new).shares());
        let ratio = |frequency: usize| (new[frequency] / old[frequency]).sqrt();
        assert!((ratio(3) / ratio(4) - 1.5).abs() < 1e-5 && (ratio(14) / ratio(48) - 1.5).abs() < 1e-5);
    }

    /// The rows come from the first seed and the units from the second, and a profile is the donor's.
    #[test]
    fn a_start_is_put_together_from_its_seeds() {
        let (width, hidden) = SHAPE;
        let table = P * width;
        let (weights, _) = start(&planted(""), shape());
        assert_eq!(weights[..table], data::initial(11, width, 1, hidden)[..table]);
        assert_eq!(weights[table..], data::initial(12, width, 1, hidden)[table..]);
        let (weights, _) = start(&planted("profile:99"), shape());
        let own = Spectrum::of(&rows_of(&weights, width)).shares();
        let donor = Spectrum::of(&rows_of(&data::initial(99, width, 1, hidden), width)).shares();
        assert!(own.iter().zip(&donor).all(|(own, donor)| (own - donor).abs() < 1e-6));
    }

    /// Noise and a turn keep the power; noise moves the rows by about its size; a turn keeps every share.
    #[test]
    fn the_shams_keep_the_power() {
        let (before, _) = start(&planted(""), shape());
        for (changes, size) in [("noise:0.05:7", Some(0.05)), ("turn:7:5", None)] {
            let (after, moved) = start(&planted(changes), shape());
            let (old, new) = (rows_of(&before, SHAPE.0), rows_of(&after, SHAPE.0));
            assert!((power(&old[1..]) / power(&new[1..]) - 1.0).abs() < 1e-6);
            match size {
                Some(size) => assert!((moved / size - 1.0).abs() < 0.05, "{moved}"),
                None => {
                    let (old, new) = (Spectrum::of(&old).shares(), Spectrum::of(&new).shares());
                    assert!(old.iter().zip(&new).all(|(old, new)| (old - new).abs() < 1e-6));
                }
            }
        }
    }

    /// Blind units read nothing of the frequency's part that was in the rows, in any role.
    #[test]
    fn blind_units_do_not_read_the_frequency() {
        let (weights, _) = start(&planted("blind:5"), shape());
        let strength = waves::strengths(&weights, shape())[4];
        let other = waves::strengths(&weights, shape())[5];
        // The rows are read normalized, which mixes the frequencies a little.
        assert!(
            strength.roles.iter().zip(other.roles).all(|(own, other)| *own < 0.35 * other),
            "{strength:?} {other:?}"
        );
    }

    /// The probit fit finds the chance the tickets were drawn with.
    #[test]
    fn the_fit_finds_the_odds() {
        let mut random = data::Random(5);
        let tickets: Vec<Ticket> = (0..40_000)
            .map(|place| {
                let advantage = random.unit() - 0.5;
                Ticket {
                    network: place / 40,
                    advantage,
                    units: [0.0; 2],
                    won: random.unit() < gaussian(-1.0 + 3.0 * advantage),
                }
            })
            .collect();
        let (level, slope) = probit(&tickets);
        assert!((level + 1.0).abs() < 0.03 && (slope - 3.0).abs() < 0.12, "{level} {slope}");
        assert!((gaussian(1.0) - 0.841_344_7).abs() < 1e-6 && (gaussian(-2.0) - 0.022_750_1).abs() < 1e-6);
    }

    #[test]
    fn a_plan_with_a_wrong_line_is_refused() {
        assert!(plan("arm name 1/2/3").is_err());
        assert!(plan("arm name 1/2/3/4 gain:2:49").is_err());
        assert!(plan("arm name 1/2/3/4 grow:2:4").is_err());
        assert_eq!(plan("# a note\n\narm name 1/2/3/4 gain:2:4 blind:3+5\n").unwrap()[0].changes.len(), 2);
    }
}
