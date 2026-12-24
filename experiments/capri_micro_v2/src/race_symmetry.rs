//! The symmetry behind the waves (S16 of `task.md`, `waves/symmetry.md`).
//!
//! A number enters the network through its row alone, so a permutation `σ` of the numbers that keeps
//! the table, `σ(a / b) = σ(a) / σ(b)`, carries a training run to a training run. On the 96 units these
//! are the 32 maps `x ↦ x^m`, `gcd(m, 96) = 1`, and they send the frequency `k` to `m k`. `orbit` trains
//! networks from starts changed by such maps, `compare` reads which frequencies they keep, and `push`
//! measures how much of the answer of training to a small change of one pattern of the table stays in that
//! pattern, for characters, additive waves and random patterns.

mod processor;

use crate::Result;
use crate::data::{self, BATCH, HALF, P, Random, Row, Sampler, Split};
use crate::engine::{AdamW, Engine, State};
use crate::model::Shape;
use crate::spectrum::discrete_log;
use crate::{explain, waves};
use kernite_cuda::Cuda;
use processor::Residual;
use std::f64::consts::TAU;
use std::io::Write;
use std::path::{Path, PathBuf};

/// The order of the unit group.
const ORDER: usize = P - 1;
/// The powers `m` with `gcd(m, 96) = 1`, one of each pair `±m`, without 1.
const POWERS: [usize; 15] = [5, 7, 11, 13, 17, 19, 23, 25, 29, 31, 35, 37, 41, 43, 47];
/// The epochs at which `orbit` saves a run.
const SAVED: [usize; 7] = [1, 5, 20, 50, 100, 200, 300];
/// A push shrinks its pattern by this share.
const PUSH: f64 = 0.1;
/// The updates of AdamW that a push is followed for.
const UPDATES: usize = 10;

/// The changes of a start that `orbit` trains from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Arm {
    Original,
    /// The rows and the cells carried by `x ↦ x^m`.
    Power,
    /// The rows alone carried by `x ↦ x^m`.
    PowerStart,
    /// The last bit of every weight flipped.
    Rounding,
    /// The channels turned by a random unitary matrix of the 64 pairs.
    Channels,
    /// The rows and the cells carried by `x ↦ g x`: the same start, cells and batches with the table
    /// `q = g a / b`, which moves the phases of the waves alone.
    Shift,
    /// `Shift` by `g = −1`, which turns the phase of every odd frequency by half a turn and no even one.
    Negative,
    /// The same start and cells in another order of the minibatches.
    Batches,
}

impl Arm {
    pub const ALL: [Arm; 8] = [
        Arm::Original,
        Arm::Power,
        Arm::PowerStart,
        Arm::Rounding,
        Arm::Channels,
        Arm::Shift,
        Arm::Negative,
        Arm::Batches,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Arm::Original => "original",
            Arm::Power => "power",
            Arm::PowerStart => "power-start",
            Arm::Rounding => "rounding",
            Arm::Channels => "channels",
            Arm::Shift => "shift",
            Arm::Negative => "negative",
            Arm::Batches => "batches",
        }
    }

    /// The arms of these names, all of them if there is none.
    fn named(names: &[String]) -> Vec<Arm> {
        Arm::ALL.into_iter().filter(|arm| names.is_empty() || names.iter().any(|name| name == arm.name())).collect()
    }

    /// The seed of the minibatches of a run.
    fn batches(self, seed: u32) -> u32 {
        if self == Arm::Batches { seed + 5000 } else { seed }
    }

    /// The discrete log of the factor by which the arm shifts the numbers.
    fn turn(self, place: usize) -> usize {
        match self {
            Arm::Shift => turn_of(place),
            Arm::Negative => ORDER / 2,
            _ => 0,
        }
    }
}

/// The power map that the run at `place` of the list of seeds uses.
fn power_of(place: usize) -> usize {
    POWERS[place % POWERS.len()]
}

/// The discrete log of the factor `g` that the run at `place` is shifted by.
fn turn_of(place: usize) -> usize {
    (35 * place + 11) % ORDER
}

/// `x ↦ x^power`, with 0 kept.
pub fn power_map(power: usize) -> Vec<usize> {
    (0..P).map(|number| (0..power).fold(1, |product, _| product * number % P)).collect()
}

/// `x ↦ x · 5^turn`.
pub fn shift_map(turn: usize) -> Vec<usize> {
    let factor = power_of_generator(turn);
    (0..P).map(|number| number * factor % P).collect()
}

fn power_of_generator(turn: usize) -> usize {
    let (generator, _) = discrete_log();
    (0..turn).fold(1, |product, _| product * generator % P)
}

/// The network whose row of `x` is the row of `map[x]`.
pub fn carried_weights(weights: &[f32], width: usize, map: &[usize]) -> Vec<f32> {
    let mut carried = Vec::with_capacity(weights.len());
    for &source in map {
        carried.extend_from_slice(&weights[source * width..][..width]);
    }
    carried.extend_from_slice(&weights[P * width..]);
    carried
}

/// The cells `(a, b)` with `(map[a], map[b])` in `cells`, in the same order, with the answers `a / b`.
pub fn carried_cells(cells: &[Row], map: &[usize]) -> Vec<Row> {
    let mut inverse = vec![0; P];
    for (number, &image) in map.iter().enumerate() {
        inverse[image] = number;
    }
    let carry = |&[numerator, divisor, _]: &Row| {
        let (numerator, divisor) = (inverse[numerator as usize], inverse[divisor as usize]);
        [numerator as u32, divisor as u32, quotient(numerator, divisor) as u32]
    };
    cells.iter().map(carry).collect()
}

fn quotient(numerator: usize, divisor: usize) -> usize {
    (0..P).find(|answer| answer * divisor % P == numerator).expect("a divisor other than 0")
}

/// The frequency `1..=48` that `k` becomes under `x ↦ x^power`.
pub fn image(frequency: usize, power: usize) -> usize {
    let place = frequency * power % ORDER;
    place.min(ORDER - place)
}

/// A random unitary matrix of `count` complex dimensions, by Gram–Schmidt on Gaussian rows.
fn unitary(count: usize, random: &mut Random) -> Vec<Vec<(f64, f64)>> {
    let mut rows: Vec<Vec<(f64, f64)>> = Vec::with_capacity(count);
    while rows.len() < count {
        let draws = random.normals(2 * count, 1.0);
        let mut row: Vec<(f64, f64)> = draws.chunks(2).map(|pair| (f64::from(pair[0]), f64::from(pair[1]))).collect();
        for _ in 0..2 {
            for other in &rows {
                let overlap = row.iter().zip(other).fold((0.0, 0.0), |sum, (value, unit)| {
                    (sum.0 + value.0 * unit.0 + value.1 * unit.1, sum.1 + value.1 * unit.0 - value.0 * unit.1)
                });
                for (value, unit) in row.iter_mut().zip(other) {
                    value.0 -= overlap.0 * unit.0 - overlap.1 * unit.1;
                    value.1 -= overlap.0 * unit.1 + overlap.1 * unit.0;
                }
            }
        }
        let length = row.iter().map(|value| value.0 * value.0 + value.1 * value.1).sum::<f64>().sqrt();
        rows.push(row.iter().map(|value| (value.0 / length, value.1 / length)).collect());
    }
    rows
}

/// The same function of `(a, b)` in other channels: every row of the table and of `Down` and every
/// column of `Up`, read as 64 complex numbers, is multiplied by one random unitary matrix. `J` is the
/// multiplication by `i`, so it commutes with it.
pub fn turned_channels(weights: &[f32], shape: Shape, seed: u64) -> Vec<f32> {
    let Shape { width, hidden, .. } = shape;
    assert!(shape.depth == 1, "one block");
    let matrix = unitary(width / 2, &mut Random(seed ^ 0x6368616e6e656c73));
    let turn = |vector: &[f32]| -> Vec<f32> {
        let mut out = vec![0.0; width];
        for (pair, row) in vector.chunks(2).zip(&matrix) {
            let (real, imaginary) = (f64::from(pair[0]), f64::from(pair[1]));
            for (place, unit) in row.iter().enumerate() {
                out[2 * place] += real * unit.0 - imaginary * unit.1;
                out[2 * place + 1] += real * unit.1 + imaginary * unit.0;
            }
        }
        out.into_iter().map(|value| value as f32).collect()
    };
    let mut turned: Vec<f32> = weights[..P * width].chunks(width).flat_map(turn).collect();
    turned.extend_from_slice(&weights[P * width..]);
    let (up, down) = (shape.up(0), shape.down(0));
    for unit in 0..hidden {
        let column: Vec<f32> = (0..width).map(|channel| weights[up + channel * hidden + unit]).collect();
        for (channel, value) in turn(&column).into_iter().enumerate() {
            turned[up + channel * hidden + unit] = value;
        }
        turned[down + unit * width..][..width].copy_from_slice(&turn(&weights[down + unit * width..][..width]));
    }
    turned
}

fn checkpoint_path(directory: &Path, seed: u32, arm: Arm, epoch: usize) -> PathBuf {
    directory.join(format!("s{seed}-{}", arm.name())).join(format!("e{epoch:05}.bin"))
}

/// Trains every arm of every seed for the last epoch of `SAVED`, and saves the weights at `SAVED`.
pub fn orbit(shape: Shape, directory: &Path, seeds: &[(usize, u32)], arms: &[Arm], adamw: AdamW) -> Result<()> {
    let cuda = Cuda::new()?;
    for &(place, seed) in seeds {
        for &arm in arms {
            let clock = std::time::Instant::now();
            let (weights, train, held) = changed(shape, place, seed, arm);
            let mut engine = Engine::new(&cuda, shape, &weights)?;
            let mut sampler = Sampler::new(arm.batches(seed), train.len());
            std::fs::create_dir_all(checkpoint_path(directory, seed, arm, 0).parent().ok_or("a directory")?)?;
            for epoch in 1..=SAVED[SAVED.len() - 1] {
                for _ in 0..train.len().div_ceil(BATCH) {
                    let batch: Vec<Row> = sampler.next().iter().map(|&cell| train[cell]).collect();
                    engine.forward(&batch)?;
                    engine.backward(batch.len())?;
                    engine.update(adamw)?;
                }
                if SAVED.contains(&epoch) {
                    engine.state()?.save(&checkpoint_path(directory, seed, arm, epoch))?;
                }
            }
            let ((trained, _), (answered, _)) = (engine.score(&train)?, engine.score(&held)?);
            println!(
                "seed {seed} {}: {trained}/{HALF} trained, {answered}/{HALF} held out, {:.1}s",
                arm.name(),
                clock.elapsed().as_secs_f64()
            );
        }
    }
    Ok(())
}

/// `2 |A ∩ B| / (|A| + |B|)`.
pub fn kept(first: &[usize], second: &[usize]) -> f64 {
    let common = first.iter().filter(|frequency| second.contains(frequency)).count();
    2.0 * common as f64 / (first.len() + second.len()) as f64
}

fn correlation(first: &[f64], second: &[f64]) -> f64 {
    let count = first.len() as f64;
    let (mean, other) = (first.iter().sum::<f64>() / count, second.iter().sum::<f64>() / count);
    let sum = |left: &[f64], a: f64, right: &[f64], b: f64| -> f64 {
        left.iter().zip(right).map(|(x, y)| (x - a) * (y - b)).sum()
    };
    sum(first, mean, second, other) / (sum(first, mean, first, mean) * sum(second, other, second, other)).sqrt()
}

/// The shares of the table at the frequencies `1..=48`.
fn shares(params: &[f32], shape: Shape) -> Vec<f64> {
    waves::strengths(params, shape).iter().map(|strength| strength.table).collect()
}

pub const COMPARE_HEADER: &str =
    "seed,arm,map,main_original,main,kept_image,kept_own,epoch,share_correlation,relative_distance";

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// Mean, least and largest.
fn spread(values: &[f64]) -> String {
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let (least, largest) =
        values.iter().fold((f64::MAX, f64::MIN), |(least, largest), &value| (least.min(value), largest.max(value)));
    format!("{mean:.3} ({least:.3} to {largest:.3})")
}

/// Reads the runs of `orbit`: how many main frequencies of the original each arm keeps, once as their
/// images under the power map and once as they are, with the correlation of the 48 shares of the table
/// and, where the weights of the two runs should agree, the distance between them over the distance
/// travelled. Chance is taken from pairs of different seeds, under every power map.
pub fn compare(shape: Shape, directory: &Path, seeds: &[(usize, u32)], out: &Path) -> Result<Vec<String>> {
    let last = SAVED[SAVED.len() - 1];
    let mut file = std::fs::File::create(out)?;
    writeln!(file, "{COMPARE_HEADER}")?;
    // A run of another arm or epoch than were made is passed over.
    let made = |seed: u32, arm: Arm, epoch: usize| checkpoint_path(directory, seed, arm, epoch).exists();
    let load = |seed: u32, arm: Arm, epoch: usize| -> Result<Vec<f32>> {
        Ok(State::load(&checkpoint_path(directory, seed, arm, epoch))?.params)
    };
    let join = |set: &[usize]| set.iter().map(usize::to_string).collect::<Vec<_>>().join(" ");
    let mut mains = Vec::new();
    // Per arm: kept as images, kept as they are, and by epoch the correlations and the distances.
    let arms = &Arm::ALL[1..];
    let mut images = vec![Vec::new(); arms.len()];
    let mut owns = vec![Vec::new(); arms.len()];
    let mut correlations = vec![vec![Vec::new(); SAVED.len()]; arms.len()];
    let mut distances = vec![vec![Vec::new(); SAVED.len()]; arms.len()];
    for &(place, seed) in seeds {
        let start = data::initial(seed, shape.width, shape.depth, shape.hidden);
        let original = explain::main_frequencies(&load(seed, Arm::Original, last)?, shape);
        let before: Vec<Option<Vec<f32>>> = SAVED
            .iter()
            .map(|&epoch| made(seed, Arm::Original, epoch).then(|| load(seed, Arm::Original, epoch)).transpose())
            .collect::<Result<_>>()?;
        for (index, &arm) in arms.iter().enumerate() {
            if !made(seed, arm, last) {
                continue;
            }
            let power = if matches!(arm, Arm::Power | Arm::PowerStart) { power_of(place) } else { 1 };
            let map = power_map(power);
            let main = explain::main_frequencies(&load(seed, arm, last)?, shape);
            let expected: Vec<usize> = original.iter().map(|&frequency| image(frequency, power)).collect();
            let (as_image, as_own) = (kept(&expected, &main), kept(&original, &main));
            images[index].push(as_image);
            owns[index].push(as_own);
            for (moment, &epoch) in SAVED.iter().enumerate() {
                let (Some(before), true) = (&before[moment], made(seed, arm, epoch)) else { continue };
                let params = load(seed, arm, epoch)?;
                let (known, found) = (shares(before, shape), shares(&params, shape));
                let pulled: Vec<f64> = (1..=ORDER / 2).map(|frequency| found[image(frequency, power) - 1]).collect();
                let agreement = correlation(&known, &pulled);
                correlations[index][moment].push(agreement);
                let distance = matches!(arm, Arm::Power | Arm::PowerStart | Arm::Rounding).then(|| {
                    let expected = carried_weights(before, shape.width, &map);
                    let begin = carried_weights(&start, shape.width, &map);
                    let apart = |first: &[f32], second: &[f32]| -> f64 {
                        first.iter().zip(second).map(|(x, y)| f64::from(x - y).powi(2)).sum::<f64>().sqrt()
                    };
                    apart(&params, &expected) / apart(&expected, &begin)
                });
                if let Some(distance) = distance {
                    distances[index][moment].push(distance);
                }
                writeln!(
                    file,
                    "{seed},{},{},{},{},{as_image:.4},{as_own:.4},{epoch},{agreement:.6},{}",
                    arm.name(),
                    if arm == Arm::Shift { turn_of(place) } else { power },
                    join(&original),
                    join(&main),
                    distance.map_or(String::new(), |value| format!("{value:.6e}"))
                )?;
            }
        }
        mains.push(original);
    }
    let mut lines = vec![format!(
        "main frequencies of the originals: {}",
        spread(&mains.iter().map(|set| set.len() as f64).collect::<Vec<_>>())
    )];
    for (index, arm) in arms.iter().enumerate() {
        lines.push(format!(
            "{}, {} seeds: kept {}, unmapped {}",
            arm.name(),
            images[index].len(),
            spread(&images[index]),
            spread(&owns[index])
        ));
        for (moment, epoch) in SAVED.iter().enumerate() {
            let distance = &distances[index][moment];
            let apart = if distance.is_empty() {
                String::new()
            } else {
                {
                    let median = median(distance.clone());
                    let largest = distance.iter().copied().fold(0.0, f64::max);
                    format!(", distance {median:.1e} (at most {largest:.1e})")
                }
            };
            lines.push(format!("  epoch {epoch}: correlation {}{apart}", spread(&correlations[index][moment])));
        }
    }
    // Chance, by pairs of networks: the mean over the 16 power maps.
    let mut chance = Vec::new();
    for (index, first) in mains.iter().enumerate() {
        for second in &mains[index + 1..] {
            let under = |power: usize| {
                let moved: Vec<usize> = first.iter().map(|&frequency| image(frequency, power)).collect();
                kept(&moved, second)
            };
            chance.push((under(1) + POWERS.iter().map(|&power| under(power)).sum::<f64>()) / 16.0);
        }
    }
    lines.push(format!("chance, {} pairs of seeds: {}", chance.len(), spread(&chance)));
    Ok(lines)
}

/// The three bases of functions of the 97 numbers whose patterns are pushed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Basis {
    /// `cos` and `sin` of `2πk log x / 96`, 0 at 0: 47 planes. `χ_48` is a single pattern, left out.
    Characters,
    /// `cos` and `sin` of `2πk x / 97`: 48 planes.
    Additive,
    /// 48 random planes orthogonal to the constant and to each other.
    Random,
}

impl Basis {
    pub const ALL: [Basis; 3] = [Basis::Characters, Basis::Additive, Basis::Random];

    pub fn name(self) -> &'static str {
        match self {
            Basis::Characters => "characters",
            Basis::Additive => "additive",
            Basis::Random => "random",
        }
    }

    /// Orthonormal pairs of patterns.
    pub fn planes(self, seed: u64) -> Vec<[Vec<f64>; 2]> {
        let (_, log) = discrete_log();
        match self {
            Basis::Characters => {
                let size = (2.0 / ORDER as f64).sqrt();
                let wave = |frequency: usize, quarter: f64| -> Vec<f64> {
                    let angle = |number: usize| TAU * ((frequency * log[number]) % ORDER) as f64 / ORDER as f64;
                    (0..P).map(|x| if x == 0 { 0.0 } else { size * (angle(x) - quarter).cos() }).collect()
                };
                (1..ORDER / 2).map(|frequency| [wave(frequency, 0.0), wave(frequency, TAU / 4.0)]).collect()
            }
            Basis::Additive => {
                let size = (2.0 / P as f64).sqrt();
                let wave = |frequency: usize, quarter: f64| -> Vec<f64> {
                    (0..P).map(|x| size * (TAU * ((frequency * x) % P) as f64 / P as f64 - quarter).cos()).collect()
                };
                (1..=P / 2).map(|frequency| [wave(frequency, 0.0), wave(frequency, TAU / 4.0)]).collect()
            }
            Basis::Random => {
                let mut random = Random(seed ^ 0x7061747465726e73);
                let mut patterns = vec![vec![1.0 / (P as f64).sqrt(); P]];
                while patterns.len() < P {
                    let mut pattern: Vec<f64> = random.normals(P, 1.0).into_iter().map(f64::from).collect();
                    for _ in 0..2 {
                        for other in &patterns {
                            let overlap: f64 = pattern.iter().zip(other).map(|(x, y)| x * y).sum();
                            pattern.iter_mut().zip(other).for_each(|(value, unit)| *value -= overlap * unit);
                        }
                    }
                    let length = pattern.iter().map(|value| value * value).sum::<f64>().sqrt();
                    patterns.push(pattern.iter().map(|value| value / length).collect());
                }
                patterns[1..].chunks(2).map(|pair| [pair[0].clone(), pair[1].clone()]).collect()
            }
        }
    }
}

/// The part of a `97 × width` table in a plane of patterns, as the two rows of coefficients.
fn coefficients(table: &[f64], width: usize, plane: &[Vec<f64>; 2]) -> [Vec<f64>; 2] {
    plane.each_ref().map(|pattern| {
        let mut sum = vec![0.0; width];
        for (weight, row) in pattern.iter().zip(table.chunks(width)) {
            sum.iter_mut().zip(row).for_each(|(total, value)| *total += weight * value);
        }
        sum
    })
}

fn power(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().map(|value| value * value).sum()
}

/// What a push is answered by.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Answer {
    /// The gradient of the mean loss of all the cells.
    Slope,
    /// The change of the table by `UPDATES` updates of AdamW on minibatches of the cells.
    Training,
}

fn answer(
    engine: &mut Engine,
    state: &State,
    params: Vec<f32>,
    cells: &[Row],
    kind: Answer,
    adamw: AdamW,
    width: usize,
) -> Result<Vec<f64>> {
    let begin: Vec<f32> = params[..P * width].to_vec();
    engine.restore(&State { params, ..state.clone() })?;
    match kind {
        Answer::Slope => {
            let mut sum = vec![0.0; P * width];
            for part in cells.chunks(HALF) {
                engine.forward(part)?;
                engine.backward(part.len())?;
                let share = part.len() as f64 / cells.len() as f64;
                sum.iter_mut().zip(engine.gradient()?).for_each(|(total, slope)| *total += share * f64::from(slope));
            }
            Ok(sum)
        }
        Answer::Training => {
            let mut sampler = Sampler::new(7, cells.len());
            for _ in 0..UPDATES {
                let batch: Vec<Row> = sampler.next().iter().map(|&cell| cells[cell]).collect();
                engine.forward(&batch)?;
                engine.backward(batch.len())?;
                engine.update(adamw)?;
            }
            Ok(engine
                .weights()?
                .iter()
                .zip(begin)
                .map(|(&after, before)| f64::from(after) - f64::from(before))
                .collect())
        }
    }
}

pub const PUSH_HEADER: &str = "seed,epoch,cells,answer,basis,plane,content,own,total,twice,thrice";

/// For every checkpoint: each plane of each basis is shrunk by `PUSH` in the table, and the answer of
/// one gradient or of `UPDATES` updates is split into the pushed plane (`own`) and the rest (`total`
/// counts both). `content` is the power of the table in the plane; `twice` and `thrice` the answer's
/// power at two and three times a character's frequency.
pub fn push(shape: Shape, files: &[PathBuf], adamw: AdamW, out: &Path) -> Result<()> {
    let width = shape.width;
    let cuda = Cuda::new()?;
    let mut engine = Engine::new(&cuda, shape, &data::initial(0, width, shape.depth, shape.hidden))?;
    let mut file = std::io::BufWriter::new(std::fs::File::create(out)?);
    writeln!(file, "{PUSH_HEADER}")?;
    for path in files {
        let (seed, epoch) = run_of(path)?;
        let state = State::load(path)?;
        let split = Split::new(seed);
        let whole: Vec<Row> = split.train.iter().chain(&split.heldout).copied().collect();
        let table: Vec<f64> = state.params[..P * width].iter().map(|&value| f64::from(value)).collect();
        let bases = Basis::ALL.map(|basis| (basis, basis.planes(u64::from(seed))));
        for (name, cells) in [("full", &whole), ("half", &split.train)] {
            for kind in [Answer::Slope, Answer::Training] {
                let still = answer(&mut engine, &state, state.params.clone(), cells, kind, adamw, width)?;
                for (basis, planes) in &bases {
                    for (place, plane) in planes.iter().enumerate() {
                        let content = coefficients(&table, width, plane);
                        let mut params = state.params.clone();
                        for (number, row) in params[..P * width].chunks_mut(width).enumerate() {
                            for (channel, value) in row.iter_mut().enumerate() {
                                let part =
                                    plane[0][number] * content[0][channel] + plane[1][number] * content[1][channel];
                                *value -= (PUSH * part) as f32;
                            }
                        }
                        let mut change = answer(&mut engine, &state, params, cells, kind, adamw, width)?;
                        change.iter_mut().zip(&still).for_each(|(value, base)| *value -= base);
                        let within = |plane: &[Vec<f64>; 2]| -> f64 {
                            power(coefficients(&change, width, plane).into_iter().flatten())
                        };
                        let harmonic = |times: usize| -> f64 {
                            let frequency = image(place + 1, times);
                            let own = *basis != Basis::Characters || frequency == 0 || frequency == ORDER / 2;
                            if own { 0.0 } else { within(&planes[frequency - 1]) }
                        };
                        writeln!(
                            file,
                            "{seed},{epoch},{name},{},{},{},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e}",
                            if kind == Answer::Slope { "slope" } else { "training" },
                            basis.name(),
                            place + 1,
                            power(content.iter().flatten().copied()),
                            within(plane),
                            power(change.iter().copied()),
                            harmonic(2),
                            harmonic(3)
                        )?;
                    }
                }
            }
        }
    }
    Ok(())
}

/// The seed and the epoch of `…-sSEED-…/eEPOCH.bin`.
fn run_of(path: &Path) -> Result<(u32, usize)> {
    let name = path.parent().and_then(Path::file_name).and_then(|name| name.to_str()).ok_or("a run's directory")?;
    let seed = name.split('-').find_map(|part| part.strip_prefix('s')?.parse().ok()).ok_or("a run named sSEED")?;
    let epoch = path.file_stem().and_then(|name| name.to_str()).and_then(|name| name.strip_prefix('e'));
    Ok((seed, epoch.ok_or("e*.bin")?.parse()?))
}

/// Reads the file of `push`. For each checkpoint's epoch, cells, answer and basis, over the seeds: the
/// power that stayed in the pushed planes over the whole, summed over the planes; its median over the
/// planes; and for the characters the parts at two and three times the frequency.
pub fn summarize_pushes(text: &str) -> Vec<String> {
    use std::collections::BTreeMap;
    let mut runs: BTreeMap<(String, String, usize, String), BTreeMap<u32, Vec<[f64; 4]>>> = BTreeMap::new();
    for line in text.lines().skip(1) {
        let fields: Vec<&str> = line.split(',').collect();
        let number = |place: usize| fields[place].parse::<f64>().expect("a number");
        let key = (fields[3].into(), fields[2].into(), number(1) as usize, fields[4].into());
        let run = runs.entry(key).or_default().entry(number(0) as u32).or_default();
        run.push([number(7), number(8), number(9), number(10)]);
    }
    let mut lines = vec![
        "answer,cells,epoch,basis: own share of the summed power | of the median plane | at twice | at thrice".into(),
    ];
    for ((kind, cells, epoch, basis), seeds) in runs {
        let mut columns = [const { Vec::new() }; 4];
        for planes in seeds.values() {
            let sum = |place: usize| planes.iter().map(|plane| plane[place]).sum::<f64>();
            let own = median(planes.iter().map(|plane| plane[0] / plane[1]).collect());
            let values = [sum(0) / sum(1), own, sum(2) / sum(1), sum(3) / sum(1)];
            columns.iter_mut().zip(values).for_each(|(column, value)| column.push(value));
        }
        let texts = columns.each_ref().map(|column| spread(column));
        lines.push(format!("{kind},{cells},{epoch},{basis}: {}", texts.join(" | ")));
    }
    lines
}

/// How uneven the counts of the frequencies are within the orbits of the power maps: over all of them,
/// `Σ (count − mean of the orbit)² / (mean (1 − mean / networks))`.
fn unevenness(sets: &[Vec<usize>]) -> f64 {
    let mut counts = [0.0; ORDER / 2 + 1];
    sets.iter().flatten().for_each(|&frequency| counts[frequency] += 1.0);
    let mut sum = 0.0;
    for divisor in 1..=ORDER / 2 {
        let orbit: Vec<f64> = (1..=ORDER / 2).filter(|&k| common_divisor(k) == divisor).map(|k| counts[k]).collect();
        let mean = orbit.iter().sum::<f64>() / orbit.len().max(1) as f64;
        if mean > 0.0 {
            sum += orbit.iter().map(|count| (count - mean).powi(2)).sum::<f64>()
                / (mean * (1.0 - mean / sets.len() as f64));
        }
    }
    sum
}

/// `gcd(frequency, 96)`.
fn common_divisor(frequency: usize) -> usize {
    (1..=frequency).rev().find(|divisor| frequency.is_multiple_of(*divisor) && ORDER.is_multiple_of(*divisor)).unwrap()
}

/// Reads the file of `waves` at one epoch: how often each frequency is main, by orbit, and whether the
/// law of the main frequencies is kept by the power maps. If it is, the sets may each be carried by a
/// random map without changing the law of `unevenness`, so its rank among such draws is uniform.
pub fn census(text: &str) -> Vec<String> {
    use std::collections::BTreeMap;
    let mut runs: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for line in text.lines().skip(1) {
        let fields: Vec<&str> = line.split(',').collect();
        let run = runs.entry(fields[0]).or_default();
        if fields[9] == "1" {
            run.push(fields[2].parse().expect("a frequency"));
        }
    }
    let sets: Vec<Vec<usize>> = runs.into_values().collect();
    let mut lines = vec![format!(
        "{} networks, main frequencies each: {}",
        sets.len(),
        spread(&sets.iter().map(|set| set.len() as f64).collect::<Vec<_>>())
    )];
    let count = |frequency: usize| sets.iter().filter(|set| set.contains(&frequency)).count();
    for divisor in (1..=ORDER / 2).filter(|&divisor| ORDER.is_multiple_of(divisor)) {
        let orbit: Vec<usize> = (1..=ORDER / 2).filter(|&frequency| common_divisor(frequency) == divisor).collect();
        let counts: Vec<String> = orbit.iter().map(|&frequency| format!("{frequency}:{}", count(frequency))).collect();
        let share =
            orbit.iter().map(|&frequency| count(frequency)).sum::<usize>() as f64 / (orbit.len() * sets.len()) as f64;
        lines.push(format!("gcd {divisor}: main in {share:.3} of the networks each; {}", counts.join(" ")));
    }
    let found = unevenness(&sets);
    let (mut random, draws) = (Random(0x6f72626974), 10_000);
    let mut drawn: Vec<f64> = (0..draws)
        .map(|_| {
            let moved: Vec<Vec<usize>> = sets
                .iter()
                .map(|set| {
                    let place = (random.next() % 16) as usize;
                    let power = if place == 15 { 1 } else { POWERS[place] };
                    set.iter().map(|&frequency| image(frequency, power)).collect()
                })
                .collect();
            unevenness(&moved)
        })
        .collect();
    drawn.sort_by(f64::total_cmp);
    let above = drawn.iter().filter(|&&value| value >= found).count() as f64 / draws as f64;
    lines.push(format!(
        "unevenness within the orbits {found:.1}; with every set carried by a random power map {:.1} ({:.1} to {:.1}, 95%); share at least as uneven {above:.3}",
        drawn[draws / 2],
        drawn[draws / 40],
        drawn[draws - draws / 40]
    ));
    let mut apart = [0usize; 2];
    for set in &sets {
        let fixed = POWERS
            .iter()
            .filter(|&&power| kept(&set.iter().map(|&k| image(k, power)).collect::<Vec<_>>(), set) == 1.0)
            .count();
        apart[usize::from(fixed > 0)] += 1;
    }
    lines.push(format!("sets that no power map but ±1 keeps: {}, kept by some: {}", apart[0], apart[1]));
    lines
}

/// The cells `(a, b, q)` of a table, each number by its discrete log.
type Cells = Vec<[usize; 3]>;

/// One unit alone: from Gaussian patterns of length 1 without constant part, `steps` normalized steps up
/// the gradient of `Σ u(a) v(b) w(q)` over the cells. Returns the three patterns.
fn climb(cells: &Cells, random: &mut Random, steps: usize) -> ([Vec<f64>; 3], [Vec<f64>; 3]) {
    let level = |pattern: &mut Vec<f64>| {
        let mean = pattern.iter().sum::<f64>() / ORDER as f64;
        pattern.iter_mut().for_each(|value| *value -= mean);
        let length = power(pattern.iter().copied()).sqrt();
        pattern.iter_mut().for_each(|value| *value /= length);
    };
    let mut patterns = [0; 3].map(|_| {
        let mut pattern: Vec<f64> = random.normals(ORDER, 1.0).into_iter().map(f64::from).collect();
        level(&mut pattern);
        pattern
    });
    let start = patterns.clone();
    // The step in units of the coupling of a wave.
    let step = 0.3 / (ORDER as f64 / 2.0).sqrt();
    for _ in 0..steps {
        let mut slopes = [0; 3].map(|_| vec![0.0; ORDER]);
        for &[numerator, divisor, candidate] in cells {
            let [first, second, third] = [patterns[0][numerator], patterns[1][divisor], patterns[2][candidate]];
            slopes[0][numerator] += second * third;
            slopes[1][divisor] += first * third;
            slopes[2][candidate] += first * second;
        }
        for (pattern, slope) in patterns.iter_mut().zip(&slopes) {
            pattern.iter_mut().zip(slope).for_each(|(value, slope)| *value += step * slope);
            level(pattern);
        }
    }
    (start, patterns)
}

/// The power of a pattern of length 1 at the frequencies `1..=48`.
fn powers(pattern: &[f64]) -> Vec<f64> {
    (1..=ORDER / 2)
        .map(|frequency| {
            let amplitude = explain::Wave::of(pattern, frequency).amplitude;
            amplitude * amplitude * ORDER as f64 / if frequency == ORDER / 2 { 1.0 } else { 2.0 }
        })
        .collect()
}

/// Climbs `units` units on the full table, on the half of each seed and on a table whose rows have their
/// answers in random orders, and tells where they end.
pub fn climbs(units: usize, seeds: &[(usize, u32)]) -> Vec<String> {
    let (_, log) = discrete_log();
    let place = |cells: &[Row]| -> Cells {
        cells.iter().filter(|cell| cell[0] != 0).map(|cell| cell.map(|number| log[number as usize])).collect()
    };
    let split = Split::new(1001);
    let full: Vec<Row> = split.train.iter().chain(&split.heldout).copied().collect();
    let mut random = Random(0x73756d6d6974);
    let mut spoiled = Vec::new();
    for numerator in 0..ORDER {
        let mut answers: Vec<usize> = (0..ORDER).collect();
        random.shuffle(&mut answers);
        spoiled.extend(answers.into_iter().enumerate().map(|(divisor, answer)| [numerator, divisor, answer]));
    }
    let mut tables = vec![("full table".to_string(), place(&full)), ("rows in random order".to_string(), spoiled)];
    tables.extend(seeds.iter().map(|&(_, seed)| (format!("half of seed {seed}"), place(&Split::new(seed).train))));
    let mut lines = Vec::new();
    for (name, cells) in &tables {
        let workers = 3;
        let ends: Vec<(usize, f64, bool)> = std::thread::scope(|scope| {
            let threads: Vec<_> = (0..workers)
                .map(|worker| {
                    scope.spawn(move || {
                        let mut random = Random(0x636c696d62 + worker as u64);
                        (0..units.div_ceil(workers))
                            .map(|_| {
                                let (start, end) = climb(cells, &mut random, 400);
                                let at = |patterns: &[Vec<f64>; 3]| patterns.each_ref().map(|pattern| powers(pattern));
                                let (start, end) = (at(&start), at(&end));
                                let best = |score: &dyn Fn(usize) -> f64| -> usize {
                                    (0..ORDER / 2)
                                        .max_by(|&x, &y| score(x).total_cmp(&score(y)))
                                        .expect("48 frequencies")
                                };
                                let pull = |place: usize| {
                                    let coupling = if place + 1 == ORDER / 2 { 2.0 } else { 1.0 };
                                    coupling * start.iter().map(|role| role[place]).product::<f64>()
                                };
                                let least = |place: usize| end.iter().map(|role| role[place]).fold(1.0, f64::min);
                                let winner = best(&least);
                                (winner + 1, least(winner), best(&pull) == winner)
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            threads.into_iter().flat_map(|thread| thread.join().expect("a climb")).collect()
        });
        let share = |test: &dyn Fn(&(usize, f64, bool)) -> bool| {
            ends.iter().filter(|end| test(end)).count() as f64 / ends.len() as f64
        };
        let mut counts = vec![0usize; ORDER / 2 + 1];
        ends.iter().for_each(|end| counts[end.0] += 1);
        let usual = &counts[1..ORDER / 2];
        lines.push(format!(
            "{name}, {} units: least power of a role in the winner's frequency ≥ 0.99 in {:.3}, ≥ 0.9 in {:.3}, ≥ 0.5 in {:.3}; the winner had the largest pull at the start in {:.3}; units at 48: {:.4}, at another: {:.4} ({:.4} to {:.4})",
            ends.len(),
            share(&|end| end.1 >= 0.99),
            share(&|end| end.1 >= 0.9),
            share(&|end| end.1 >= 0.5),
            share(&|end| end.2),
            counts[ORDER / 2] as f64 / ends.len() as f64,
            usual.iter().sum::<usize>() as f64 / (usual.len() * ends.len()) as f64,
            usual.iter().copied().min().unwrap_or(0) as f64 / ends.len() as f64,
            usual.iter().copied().max().unwrap_or(0) as f64 / ends.len() as f64,
        ));
    }
    lines
}

/// The planes of a basis on the 96 units alone, without constant part, so that a push of any of them
/// leaves the row of 0 and the mean row where they are. The additive waves lose their mean there and
/// stay orthogonal to within 2%.
fn unit_planes(basis: Basis, seed: u64) -> Vec<[Vec<f64>; 2]> {
    let mut planes = basis.planes(seed);
    if basis == Basis::Characters {
        return planes;
    }
    for plane in &mut planes {
        for place in 0..2 {
            let mut pattern = std::mem::take(&mut plane[place]);
            pattern[0] = 0.0;
            let mean = pattern.iter().sum::<f64>() / ORDER as f64;
            pattern[1..].iter_mut().for_each(|value| *value -= mean);
            if place == 1 {
                let overlap: f64 = pattern.iter().zip(&plane[0]).map(|(x, y)| x * y).sum();
                pattern.iter_mut().zip(&plane[0]).for_each(|(value, other)| *value -= overlap * other);
            }
            let length = power(pattern.iter().copied()).sqrt();
            plane[place] = pattern.into_iter().map(|value| value / length).collect();
        }
    }
    planes
}

pub const PULL_HEADER: &str = "seed,epoch,cells,residual,basis,own,total,push";

/// How the slope of the table's 96 rows answers a push of one pattern, on the processor: `count` planes of
/// each basis, each along one random direction of the channels, the same directions for the three bases, and
/// of a tenth of the RMS of the rows. Under `Residual::Table` only the table `q = a / b` pulls.
pub fn pull(shape: Shape, files: &[PathBuf], count: usize, out: &Path) -> Result<()> {
    let width = shape.width;
    let mut jobs = Vec::new();
    for path in files {
        for full in [true, false] {
            for residual in [Residual::Table, Residual::Loss] {
                jobs.push((path, full, residual));
            }
        }
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let work = || -> Result<Vec<String>> {
        let mut lines = Vec::new();
        while let Some(&(path, full, residual)) = jobs.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
            let (seed, epoch) = run_of(path)?;
            let weights = State::load(path)?.params;
            let split = Split::new(seed);
            let cells: Vec<Row> =
                if full { split.train.iter().chain(&split.heldout).copied().collect() } else { split.train };
            let slope = |weights: &[f32]| -> Vec<f64> {
                processor::gradient(weights, shape, &cells, residual)[..P * width]
                    .iter()
                    .map(|&value| f64::from(value))
                    .collect()
            };
            let still = slope(&weights);
            let mut random = Random(u64::from(seed) ^ 0x64697265637469);
            let planes = Basis::ALL.map(|basis| unit_planes(basis, u64::from(seed)));
            for draw in 0..count {
                let direction: Vec<f64> = random.normals(2 * width, 1.0).into_iter().map(f64::from).collect();
                let place = draw * 47 / count;
                for (basis, planes) in Basis::ALL.iter().zip(&planes) {
                    let plane = &planes[place];
                    let size = PUSH
                        * (power(weights[..P * width].iter().map(|&value| f64::from(value))) / (P * width) as f64)
                            .sqrt();
                    let mut pushed = weights.clone();
                    let mut push = 0.0;
                    for (number, row) in pushed[..P * width].chunks_mut(width).enumerate() {
                        for (channel, value) in row.iter_mut().enumerate() {
                            // √48: a plane's pattern then has RMS 1 over the numbers.
                            let part = 48f64.sqrt()
                                * size
                                * (plane[0][number] * direction[channel]
                                    + plane[1][number] * direction[width + channel]);
                            *value += part as f32;
                            push += part * part;
                        }
                    }
                    let mut change = slope(&pushed);
                    change.iter_mut().zip(&still).for_each(|(value, base)| *value -= base);
                    // The rows of the units without their mean.
                    change[..width].fill(0.0);
                    for channel in 0..width {
                        let mean = (1..P).map(|number| change[number * width + channel]).sum::<f64>() / ORDER as f64;
                        (1..P).for_each(|number| change[number * width + channel] -= mean);
                    }
                    let own = power(coefficients(&change, width, plane).into_iter().flatten());
                    lines.push(format!(
                        "{seed},{epoch},{},{},{},{own:.6e},{:.6e},{push:.6e}",
                        if full { "full" } else { "half" },
                        if residual == Residual::Table { "table" } else { "loss" },
                        basis.name(),
                        power(change.iter().copied())
                    ));
                }
            }
        }
        Ok(lines)
    };
    let blocks: Vec<Result<Vec<String>>> = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..3).map(|_| scope.spawn(work)).collect();
        threads.into_iter().map(|thread| thread.join().expect("a worker")).collect()
    });
    let mut file = std::fs::File::create(out)?;
    writeln!(file, "{PULL_HEADER}")?;
    let mut groups: std::collections::BTreeMap<
        (String, String, usize, String),
        std::collections::BTreeMap<u32, [f64; 3]>,
    > = std::collections::BTreeMap::new();
    for block in blocks {
        for line in block? {
            writeln!(file, "{line}")?;
            let fields: Vec<&str> = line.split(',').collect();
            let key = (fields[3].into(), fields[2].into(), fields[1].parse()?, fields[4].into());
            let sums = groups.entry(key).or_default().entry(fields[0].parse()?).or_default();
            for (sum, field) in sums.iter_mut().zip(&fields[5..]) {
                *sum += field.parse::<f64>()?;
            }
        }
    }
    println!("residual,cells,epoch,basis: own share | size of the answer per push");
    for ((residual, cells, epoch, basis), seeds) in groups {
        let shares: Vec<f64> = seeds.values().map(|sums| sums[0] / sums[1]).collect();
        let sizes: Vec<f64> = seeds.values().map(|sums| (sums[1] / sums[2]).sqrt()).collect();
        println!("{residual},{cells},{epoch},{basis}: {} | {:.2e}", spread(&shares), median(sizes));
    }
    Ok(())
}

/// `orbit` on the processor, for the arms that a GPU is not needed for: only the last epoch is saved.
pub fn orbit_plain(shape: Shape, directory: &Path, seeds: &[(usize, u32)], arms: &[Arm], adamw: AdamW) -> Result<()> {
    let jobs: Vec<((usize, u32), Arm)> =
        seeds.iter().flat_map(|&seed| arms.iter().map(move |&arm| (seed, arm))).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let work = || -> Result<()> {
        while let Some(&((place, seed), arm)) = jobs.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
            let clock = std::time::Instant::now();
            let (weights, train, _) = changed(shape, place, seed, arm);
            let mut trainer = processor::Trainer::new(weights);
            let mut sampler = Sampler::new(arm.batches(seed), train.len());
            std::fs::create_dir_all(checkpoint_path(directory, seed, arm, 0).parent().ok_or("a directory")?)?;
            for epoch in 1..=SAVED[SAVED.len() - 1] {
                for _ in 0..train.len().div_ceil(BATCH) {
                    let batch: Vec<Row> = sampler.next().iter().map(|&cell| train[cell]).collect();
                    trainer.update(shape, &batch, adamw);
                }
                if SAVED.contains(&epoch) {
                    let count = trainer.weights.len();
                    let state = State {
                        params: trainer.weights.clone(),
                        moments: vec![0.0; count],
                        variances: vec![0.0; count],
                        maxima: Vec::new(),
                        step: 0,
                    };
                    state.save(&checkpoint_path(directory, seed, arm, epoch))?;
                }
            }
            println!("seed {seed} {}: on the processor, {:.1}s", arm.name(), clock.elapsed().as_secs_f64());
        }
        Ok(())
    };
    std::thread::scope(|scope| {
        let threads: Vec<_> = (0..3).map(|_| scope.spawn(work)).collect();
        threads.into_iter().try_for_each(|thread| thread.join().expect("a worker"))
    })
}

/// The start of an arm, the cells it trains on and those held out.
fn changed(shape: Shape, place: usize, seed: u32, arm: Arm) -> (Vec<f32>, Vec<Row>, Vec<Row>) {
    let start = data::initial(seed, shape.width, shape.depth, shape.hidden);
    let split = Split::new(seed);
    let map = match arm {
        Arm::Power | Arm::PowerStart => power_map(power_of(place)),
        Arm::Shift | Arm::Negative => shift_map(arm.turn(place)),
        _ => (0..P).collect(),
    };
    let weights = match arm {
        Arm::Rounding => start.iter().map(|value| f32::from_bits(value.to_bits() ^ 1)).collect(),
        Arm::Channels => turned_channels(&start, shape, u64::from(seed)),
        _ => carried_weights(&start, shape.width, &map),
    };
    let carry = |cells: &[Row]| if arm == Arm::PowerStart { cells.to_vec() } else { carried_cells(cells, &map) };
    let (train, held) = (carry(&split.train), carry(&split.heldout));
    (weights, train, held)
}

/// The coupling of the table `q = a / b` on some cells, `Σ first(a) second(b) third(q)`, between all
/// planes of a basis: the share of its power on couplings of a pattern to itself, and the most that any
/// matching of the patterns of the three roles could put on its diagonal.
#[cfg(test)]
pub fn diagonal_share(cells: &[Row], groups: &[Vec<Vec<f64>>]) -> (f64, f64) {
    let patterns: Vec<(usize, &Vec<f64>)> =
        groups.iter().enumerate().flat_map(|(group, list)| list.iter().map(move |pattern| (group, pattern))).collect();
    let count = groups.len();
    let mut blocks = vec![0.0; count * count * count];
    for &(first, numerator) in &patterns {
        // Σ_a numerator(a) δ(q, a / b), a table over b and q.
        let mut table = vec![vec![0.0; P]; P];
        for &[a, b, q] in cells {
            table[b as usize][q as usize] += numerator[a as usize];
        }
        for &(second, divisor) in &patterns {
            let mut row = vec![0.0; P];
            for (weight, line) in divisor.iter().zip(&table) {
                row.iter_mut().zip(line).for_each(|(sum, value)| *sum += weight * value);
            }
            for &(third, candidate) in &patterns {
                let coupling: f64 = row.iter().zip(candidate).map(|(x, y)| x * y).sum();
                blocks[(first * count + second) * count + third] += coupling * coupling;
            }
        }
    }
    let total = cells.len() as f64;
    let own: f64 = (0..count).map(|place| blocks[(place * count + place) * count + place]).sum();
    let best: f64 = blocks.chunks(count * count).map(|part| part.iter().copied().fold(0.0, f64::max)).sum();
    (own / total, best / total)
}

/// `symmetry orbit WIDTH 1 HIDDEN DIR FIRST COUNT LR:WD:EPS`, `symmetry compare WIDTH 1 HIDDEN DIR
/// FIRST COUNT OUT.csv` on the seeds `FIRST..FIRST + COUNT` counted from 1001, and `symmetry push WIDTH 1
/// HIDDEN OUT.csv LR:WD:EPS FILE.bin...`, read by `symmetry shares WIDTH 1
/// HIDDEN OUT.csv`. `symmetry census WIDTH 1 HIDDEN WAVES.csv` counts the main frequencies by orbit,
/// and `symmetry climb WIDTH 1 HIDDEN UNITS FIRST COUNT` climbs with one unit at a
/// time. `symmetry orbit-plain … LR:WD:EPS ARM...` is `orbit` for some arms on the processor, and
/// `symmetry pull WIDTH 1 HIDDEN OUT.csv COUNT FILE.bin...` is the answer to `COUNT` pushes of each basis.
pub fn command(args: &[String], variant: crate::model::Variant) -> Result<()> {
    let usage = "usage: symmetry orbit WIDTH 1 HIDDEN DIR FIRST COUNT LR:WD:EPS | symmetry compare WIDTH 1 HIDDEN DIR FIRST COUNT OUT.csv | symmetry push WIDTH 1 HIDDEN OUT.csv LR:WD:EPS FILE.bin... | symmetry shares WIDTH 1 HIDDEN FILE.csv | symmetry census WIDTH 1 HIDDEN WAVES.csv | symmetry climb WIDTH 1 HIDDEN UNITS FIRST COUNT";
    let [mode, width, depth, hidden, rest @ ..] = args else {
        return Err(usage.into());
    };
    let shape = Shape::parse(width, depth, hidden, variant)?;
    if shape.depth != 1 || variant.input_norm {
        return Err("symmetry reads one block under mask 643".into());
    }
    let seeds = |first: &String, count: &String| -> Result<Vec<(usize, u32)>> {
        let (first, count): (u32, u32) = (first.parse()?, count.parse()?);
        Ok((first..first + count).map(|seed| ((seed - 1001) as usize, seed)).collect())
    };
    match (mode.as_str(), rest) {
        ("orbit", [directory, first, count, trial, arms @ ..]) => {
            orbit(shape, Path::new(directory), &seeds(first, count)?, &Arm::named(arms), crate::adamw(trial)?)
        }
        ("compare", [directory, first, count, out]) => {
            for line in compare(shape, Path::new(directory), &seeds(first, count)?, Path::new(out))? {
                println!("{line}");
            }
            Ok(())
        }
        ("shares", [file]) => {
            summarize_pushes(&std::fs::read_to_string(file)?).iter().for_each(|line| println!("{line}"));
            Ok(())
        }
        ("census", [file]) => {
            census(&std::fs::read_to_string(file)?).iter().for_each(|line| println!("{line}"));
            Ok(())
        }
        ("climb", [units, first, count]) => {
            climbs(units.parse()?, &seeds(first, count)?).iter().for_each(|line| println!("{line}"));
            Ok(())
        }
        ("orbit-plain", [directory, first, count, trial, arms @ ..]) => {
            orbit_plain(shape, Path::new(directory), &seeds(first, count)?, &Arm::named(arms), crate::adamw(trial)?)
        }
        ("pull", [out, count, files @ ..]) if !files.is_empty() => {
            let files: Vec<PathBuf> = files.iter().map(PathBuf::from).collect();
            pull(shape, &files, count.parse()?, Path::new(out))
        }
        ("push", [out, trial, files @ ..]) if !files.is_empty() => {
            let files: Vec<PathBuf> = files.iter().map(PathBuf::from).collect();
            push(shape, &files, crate::adamw(trial)?, Path::new(out))
        }
        _ => Err(usage.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model;

    /// Exactly 32 of the maps `x ↦ c x^m` keep the table, the power maps, and they part the 48
    /// frequencies by `gcd(k, 96)` into 11 orbits.
    #[test]
    fn the_power_maps_keep_the_table() {
        let mut keeping = 0;
        for power in 1..ORDER {
            for turn in 0..ORDER {
                let (map, factor) = (power_map(power), shift_map(turn));
                let whole: Vec<usize> = map.iter().map(|&value| factor[value]).collect();
                let keeps =
                    (1..P).all(|a| (1..P).step_by(7).all(|b| whole[a] == whole[quotient_fast(a, b)] * whole[b] % P));
                keeping += usize::from(
                    keeps && (1..P).map(|x| whole[x]).collect::<std::collections::HashSet<_>>().len() == ORDER,
                );
            }
        }
        assert_eq!(keeping, 32);
        let orbits: std::collections::BTreeSet<Vec<usize>> = (1..=ORDER / 2)
            .map(|frequency| {
                let mut orbit: Vec<usize> = POWERS.iter().chain(&[1]).map(|&power| image(frequency, power)).collect();
                orbit.sort_unstable();
                orbit.dedup();
                orbit
            })
            .collect();
        let mut sizes: Vec<usize> = orbits.iter().map(Vec::len).collect();
        sizes.sort_unstable();
        assert_eq!(sizes, [1, 1, 1, 1, 2, 2, 4, 4, 8, 8, 16]);
    }

    fn quotient_fast(numerator: usize, divisor: usize) -> usize {
        let inverse = (0..P - 2).fold(1, |product, _| product * divisor % P);
        numerator * inverse % P
    }

    /// The carried network gives `(a, b, q)` the logit that the old one gives `(σa, σb, σq)`, the
    /// carried cells are the ones it should be trained on, and a wave of frequency `k` is one of `m k`.
    #[test]
    fn a_power_map_carries_the_network() {
        let shape = Shape { bound: Some(6.0), ..Shape::new(12, 1, 16) };
        let weights = data::initial(11, 12, 1, 16);
        let map = power_map(5);
        let wide = |weights: &[f32]| weights.iter().map(|&value| f64::from(value)).collect::<Vec<f64>>();
        let (old, new) = (wide(&weights), wide(&carried_weights(&weights, 12, &map)));
        for [a, b, _] in [[3, 5, 0], [96, 1, 0], [0, 40, 0]] {
            let carried = model::logits(&new, shape, a, b);
            let known = model::logits(&old, shape, map[a as usize] as u32, map[b as usize] as u32);
            assert!((0..P).all(|q| (carried[q] - known[map[q]]).abs() < 1e-11));
        }
        let split = Split::new(11);
        for (cell, before) in carried_cells(&split.train, &map).iter().zip(&split.train) {
            assert!((0..3).all(|role| map[cell[role] as usize] == before[role] as usize));
        }
        let (before, after) =
            (waves::strengths(&weights, shape), waves::strengths(&carried_weights(&weights, 12, &map), shape));
        for frequency in 1..=ORDER / 2 {
            let (old, new) = (before[frequency - 1], after[image(frequency, 5) - 1]);
            assert!((old.table - new.table).abs() < 1e-12 && (old.drive - new.drive).abs() < 1e-9);
        }
        // A shift moves the phases alone.
        let shifted = waves::strengths(&carried_weights(&weights, 12, &shift_map(11)), shape);
        assert!(
            before
                .iter()
                .zip(&shifted)
                .all(|(old, new)| (old.table - new.table).abs() < 1e-12 && (old.size - new.size).abs() < 1e-9)
        );
        assert!(before.iter().zip(&shifted).any(|(old, new)| (old.drive - new.drive).abs() > 1e-3));
    }

    /// Turned channels leave every logit where it was.
    #[test]
    fn turned_channels_compute_the_same_logits() {
        let shape = Shape { bound: Some(6.0), ..Shape::new(12, 1, 16) };
        let weights = data::initial(11, 12, 1, 16);
        let turned = turned_channels(&weights, shape, 3);
        assert!(weights.iter().zip(&turned).take(P * 12).any(|(x, y)| (x - y).abs() > 0.1));
        let wide = |weights: &[f32]| weights.iter().map(|&value| f64::from(value)).collect::<Vec<f64>>();
        for (a, b) in [(3, 5), (96, 1), (0, 40)] {
            let pairs =
                model::logits(&wide(&weights), shape, a, b).into_iter().zip(model::logits(&wide(&turned), shape, a, b));
            assert!(pairs.into_iter().all(|(old, new)| (old - new).abs() < 1e-4));
        }
    }

    /// The planes of each basis are orthonormal. The coupling of the table is diagonal in the
    /// characters: all of its power on the full table, `|S| / 96²` on part of it. In the other two bases
    /// no matching of patterns puts a twentieth of it on the diagonal.
    #[test]
    fn the_table_couples_only_characters_to_themselves() {
        let cells: Vec<Row> = Split::new(11).train.into_iter().filter(|cell| cell[0] != 0).collect();
        let full: Vec<Row> = (1..P as u32)
            .flat_map(|a| (1..P as u32).map(move |b| [a, b, quotient_fast(a as usize, b as usize) as u32]))
            .collect();
        let (_, log) = discrete_log();
        for basis in Basis::ALL {
            let planes = basis.planes(5);
            let mut groups: Vec<Vec<Vec<f64>>> =
                planes.into_iter().map(|[first, second]| vec![first, second]).collect();
            if basis == Basis::Characters {
                let size = 1.0 / (ORDER as f64).sqrt();
                let sign = |x: usize| if log[x] % 2 == 0 { size } else { -size };
                groups.push(vec![(0..P).map(|x| if x == 0 { 0.0 } else { sign(x) }).collect()]);
                groups.push(vec![(0..P).map(|x| if x == 0 { 0.0 } else { size }).collect()]);
                groups.push(vec![(0..P).map(|x| f64::from(u8::from(x == 0))).collect()]);
            } else {
                groups.push(vec![vec![1.0 / (P as f64).sqrt(); P]]);
            }
            let flat: Vec<&Vec<f64>> = groups.iter().flatten().collect();
            assert_eq!(flat.len(), P);
            for (place, first) in flat.iter().enumerate() {
                for (other, second) in flat.iter().enumerate() {
                    let overlap: f64 = first.iter().zip(second.iter()).map(|(x, y)| x * y).sum();
                    assert!((overlap - f64::from(u8::from(place == other))).abs() < 1e-12);
                }
            }
            let (own, best) = diagonal_share(&full, &groups);
            let (part, best_part) = diagonal_share(&cells, &groups);
            println!("{}: full {own:.4}, best {best:.4}; half {part:.4}, best {best_part:.4}", basis.name());
            if basis == Basis::Characters {
                assert!((own - 1.0).abs() < 1e-9, "{own}");
                let expected = cells.len() as f64 / full.len() as f64;
                assert!((part - expected).abs() < 0.01, "{part} against {expected}");
            } else {
                assert!(best < 0.05 && best_part < 0.05, "{best} {best_part}");
            }
        }
    }
}
