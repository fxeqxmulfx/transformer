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
use crate::{explain, neurons, waves};
use kernite_cuda::Cuda;
use processor::{Part, Residual, Terms, WHOLE};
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
    /// The same start on another half of the table, its cells in the same order of the list.
    Half,
}

impl Arm {
    pub const ALL: [Arm; 9] = [
        Arm::Original,
        Arm::Power,
        Arm::PowerStart,
        Arm::Rounding,
        Arm::Channels,
        Arm::Shift,
        Arm::Negative,
        Arm::Batches,
        Arm::Half,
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
            Arm::Half => "half",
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

pub const COMPARE_HEADER: &str = "seed,arm,map,main_original,main,kept_image,kept_own,kept_image_without_48,epoch,share_correlation,relative_distance";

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

/// Mean with its standard error over the networks, and how many they are.
fn mean_and_error(values: &[f64]) -> String {
    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    let variance = values.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / (count - 1.0);
    format!("{mean:+.3}, standard error {:.3}, {count} networks", (variance / count).sqrt())
}

/// `chi_48`, the sign wave, is fixed by every power map and is a winner in half of the networks.
fn without_sign(set: &[usize]) -> Vec<usize> {
    set.iter().copied().filter(|&frequency| frequency != ORDER / 2).collect()
}

/// The last epoch of one run of `orbit` beside its original.
struct Pair {
    seed: u32,
    arm: Arm,
    power: usize,
    turn: usize,
    original: Vec<usize>,
    main: Vec<usize>,
    /// The shares of the units' strength at `1..=48` in the original, and here at their images.
    strengths: [Vec<f64>; 2],
    /// The drive of the start at `1..=48`: the sum over the units of `A B C / 8` times the cosine of the phase.
    drive: Vec<f64>,
}

impl Pair {
    /// The correlation of the two runs' strengths over the frequencies `1..=47` that `chosen` takes.
    fn agreement(&self, chosen: impl Fn(usize) -> bool) -> f64 {
        let [first, second] = self.strengths.each_ref().map(|strengths| -> Vec<f64> {
            (1..ORDER / 2).filter(|&frequency| chosen(frequency)).map(|frequency| strengths[frequency - 1]).collect()
        });
        correlation(&first, &second)
    }

    /// The correlations, over the frequencies `1..=47` that `chosen` takes, of the start's drive with the
    /// strength in the original, with the strength here, and with the strength that this run lost against the
    /// original. Where an arm turns a drive over, the last is positive if the drive of the start had a part in the
    /// strength.
    fn by_drive(&self, chosen: impl Fn(usize) -> bool) -> [f64; 3] {
        let over: Vec<usize> = (1..ORDER / 2).filter(|&frequency| chosen(frequency)).collect();
        let at = |values: &[f64]| over.iter().map(|&frequency| values[frequency - 1]).collect::<Vec<f64>>();
        let [drive, first, second] = [&self.drive, &self.strengths[0], &self.strengths[1]].map(|values| at(values));
        let lost: Vec<f64> = first.iter().zip(&second).map(|(before, after)| before - after).collect();
        [&first, &second, &lost].map(|strengths| correlation(&drive, strengths))
    }

    /// How much better the strengths agree over the even frequencies than over the odd ones.
    fn even_less_odd(&self) -> f64 {
        self.agreement(|frequency| frequency % 2 == 0) - self.agreement(|frequency| frequency % 2 == 1)
    }

    fn images(&self) -> Vec<usize> {
        self.original.iter().map(|&frequency| image(frequency, self.power)).collect()
    }

    /// The cosine of the angle by which the arm turned the phase of the drive at a frequency.
    fn turned(&self, frequency: usize) -> f64 {
        (TAU * (frequency * self.turn % ORDER) as f64 / ORDER as f64).cos()
    }

    /// Of the original's winners whose phase was turned by a cosine in `range`, 48 left out: how many
    /// are winners here, and how many there are.
    fn survivors(&self, range: (f64, f64)) -> (usize, usize) {
        let there: Vec<usize> = without_sign(&self.original)
            .into_iter()
            .filter(|&frequency| (range.0..range.1).contains(&self.turned(frequency)))
            .collect();
        (there.iter().filter(|frequency| self.main.contains(frequency)).count(), there.len())
    }
}

/// Reads the runs of `orbit`: how many main frequencies of the original each arm keeps, once as their
/// images under the power map and once as they are, with the correlation of the 48 shares of the table
/// and, where the weights of the two runs should agree, the distance between them over the distance
/// travelled. Then the differences of the arms on the same seeds, and the winners kept by the turn of
/// their phases. Chance is taken from pairs of different seeds, under every power map.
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
    let mut originals: Vec<Vec<f64>> = Vec::new();
    let mut pairs: Vec<Pair> = Vec::new();
    // Per arm and epoch the correlations and the distances.
    let arms = &Arm::ALL[1..];
    let mut correlations = vec![vec![Vec::new(); SAVED.len()]; arms.len()];
    let mut distances = vec![vec![Vec::new(); SAVED.len()]; arms.len()];
    for &(place, seed) in seeds {
        if !made(seed, Arm::Original, last) {
            continue;
        }
        let start = data::initial(seed, shape.width, shape.depth, shape.hidden);
        let ended = load(seed, Arm::Original, last)?;
        let original = explain::main_frequencies(&ended, shape);
        let strong = strength_shares(&ended, shape)[1..].to_vec();
        let drive: Vec<f64> = waves::strengths(&start, shape).iter().map(|strength| strength.drive).collect();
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
            let ended = load(seed, arm, last)?;
            let (main, found) = (explain::main_frequencies(&ended, shape), strength_shares(&ended, shape));
            let there = (1..=ORDER / 2).map(|frequency| found[image(frequency, power)]).collect();
            let strengths = [strong.clone(), there];
            let pair = Pair {
                seed,
                arm,
                power,
                turn: arm.turn(place),
                original: original.clone(),
                main,
                strengths,
                drive: drive.clone(),
            };
            let (as_image, as_own) = (kept(&pair.images(), &pair.main), kept(&original, &pair.main));
            let bare = kept(&without_sign(&pair.images()), &without_sign(&pair.main));
            for (moment, &epoch) in SAVED.iter().enumerate() {
                let (Some(before), true) = (&before[moment], made(seed, arm, epoch)) else { continue };
                let params = load(seed, arm, epoch)?;
                let (known, found) = (shares(before, shape), shares(&params, shape));
                let pulled: Vec<f64> = (1..=ORDER / 2).map(|frequency| found[image(frequency, power) - 1]).collect();
                let agreement = correlation(&known, &pulled);
                correlations[index][moment].push(agreement);
                let distance = matches!(arm, Arm::Power | Arm::PowerStart | Arm::Rounding | Arm::Batches).then(|| {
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
                    "{seed},{},{},{},{},{as_image:.4},{as_own:.4},{bare:.4},{epoch},{agreement:.6},{}",
                    arm.name(),
                    if pair.turn > 0 { pair.turn } else { power },
                    join(&original),
                    join(&pair.main),
                    distance.map_or(String::new(), |value| format!("{value:.6e}"))
                )?;
            }
            pairs.push(pair);
        }
        mains.push(original);
        originals.push(strong);
    }
    let mut lines = vec![format!(
        "main frequencies of the originals: {}",
        spread(&mains.iter().map(|set| set.len() as f64).collect::<Vec<_>>())
    )];
    for (index, &arm) in arms.iter().enumerate() {
        let own: Vec<&Pair> = pairs.iter().filter(|pair| pair.arm == arm).collect();
        if own.is_empty() {
            continue;
        }
        let over = |measure: &dyn Fn(&Pair) -> f64| own.iter().map(|pair| measure(pair)).collect::<Vec<f64>>();
        let images = over(&|pair| kept(&pair.images(), &pair.main));
        lines.push(format!(
            "{}, {} seeds: kept {}, median {:.3}",
            arm.name(),
            own.len(),
            spread(&images),
            median(images.clone())
        ));
        lines.push(format!(
            "  without 48 {}; against K itself {}, without 48 {}; share of K that the map leaves in place {}, without 48 {}",
            spread(&over(&|pair| kept(&without_sign(&pair.images()), &without_sign(&pair.main)))),
            spread(&over(&|pair| kept(&pair.original, &pair.main))),
            spread(&over(&|pair| kept(&without_sign(&pair.original), &without_sign(&pair.main)))),
            spread(&over(&|pair| fixed_share(&pair.original, pair.power))),
            spread(&over(&|pair| fixed_share(&without_sign(&pair.original), pair.power)))
        ));
        lines.push(format!(
            "  correlation of the strengths, 48 left out: {}, median {:.3}",
            spread(&over(&|pair| pair.agreement(|_| true))),
            median(over(&|pair| pair.agreement(|_| true)))
        ));
        if own.len() > 1 {
            lines.push(format!(
                "  the same over the even frequencies less over the odd ones: {}; correlation of the start's drive with the strength lost: {}",
                mean_and_error(&over(&|pair| pair.even_less_odd())),
                mean_and_error(&over(&|pair| pair.by_drive(|_| true)[2]))
            ));
        }
        for (moment, epoch) in SAVED.iter().enumerate() {
            if correlations[index][moment].is_empty() {
                continue;
            }
            let distance = &distances[index][moment];
            let apart = if distance.is_empty() {
                String::new()
            } else {
                let largest = distance.iter().copied().fold(0.0, f64::max);
                format!(", distance {:.1e} (at most {largest:.1e})", median(distance.clone()))
            };
            lines.push(format!("  epoch {epoch}: correlation {}{apart}", spread(&correlations[index][moment])));
        }
    }
    // The arms against each other on the seeds that both have.
    let controls = [Arm::Batches, Arm::Channels, Arm::Shift];
    for (place, &more) in controls.iter().enumerate() {
        for &less in controls[place + 1..].iter().chain(&[Arm::PowerStart]) {
            let differences: Vec<f64> = pairs
                .iter()
                .filter(|pair| pair.arm == more)
                .filter_map(|pair| {
                    let other = pairs.iter().find(|other| other.arm == less && other.seed == pair.seed)?;
                    Some(kept(&pair.images(), &pair.main) - kept(&other.images(), &other.main))
                })
                .collect();
            if differences.len() > 1 {
                lines.push(format!("kept, {} less {}: {}", more.name(), less.name(), mean_and_error(&differences)));
            }
        }
    }
    for (arm, ranges) in
        [(Arm::Shift, &[(-1.1, -0.5), (-0.5, 0.5), (0.5, 1.1)][..]), (Arm::Negative, &[(-1.1, 0.0), (0.0, 1.1)][..])]
    {
        for &range in ranges {
            let (kept, all) = pairs.iter().filter(|pair| pair.arm == arm).fold((0, 0), |sum, pair| {
                let (kept, all) = pair.survivors(range);
                (sum.0 + kept, sum.1 + all)
            });
            lines.push(format!(
                "{}: winners but 48 whose phase was turned by a cosine in {range:?}: {kept} of {all} kept",
                arm.name()
            ));
        }
    }
    let differences: Vec<f64> = pairs
        .iter()
        .filter(|pair| pair.arm == Arm::Negative)
        .filter_map(|pair| {
            let ((odd, odds), (even, evens)) = (pair.survivors((-1.1, 0.0)), pair.survivors((0.0, 1.1)));
            (odds > 0 && evens > 0).then(|| even as f64 / evens as f64 - odd as f64 / odds as f64)
        })
        .collect();
    if differences.len() > 1 {
        lines.push(format!(
            "negative: share of even winners kept less that of odd ones: {}",
            mean_and_error(&differences)
        ));
    }
    // The odd frequencies, whose phases `negative` turns over, beside the even ones, and the same in `half`,
    // where no phase is turned.
    let parity = [("even", 0), ("odd", 1)];
    let by_parity = |pair: &Pair| parity.map(|(_, rest)| pair.agreement(|frequency| frequency % 2 == rest));
    for arm in [Arm::Negative, Arm::Half] {
        let own: Vec<&Pair> = pairs.iter().filter(|pair| pair.arm == arm).collect();
        if own.len() < 2 {
            continue;
        }
        let over = |measure: fn([f64; 2]) -> f64| own.iter().map(|pair| measure(by_parity(pair))).collect::<Vec<_>>();
        lines.push(format!(
            "{}: correlation of the strengths over the even frequencies {}, over the odd ones {}, difference {}",
            arm.name(),
            spread(&over(|[even, _]| even)),
            spread(&over(|[_, odd]| odd)),
            mean_and_error(&over(|[even, odd]| even - odd))
        ));
        for (name, rest) in parity {
            let by_drive: Vec<[f64; 3]> =
                own.iter().map(|pair| pair.by_drive(|frequency| frequency % 2 == rest)).collect();
            let of = |place: usize| mean_and_error(&by_drive.iter().map(|values| values[place]).collect::<Vec<_>>());
            let counts = [true, false].map(|with| {
                own.iter().fold((0, 0), |sum, pair| {
                    let there = without_sign(&pair.original)
                        .into_iter()
                        .filter(|&frequency| frequency % 2 == rest && (pair.drive[frequency - 1] > 0.0) == with);
                    there.fold(sum, |sum, frequency| (sum.0 + usize::from(pair.main.contains(&frequency)), sum.1 + 1))
                })
            });
            lines.push(format!(
                "{}, {name} frequencies: correlation of the start's drive with the strength in the original {}, in the arm {}, lost {}; winners kept, {} of {} with a positive drive at the start and {} of {} with a negative one",
                arm.name(), of(0), of(1), of(2), counts[0].0, counts[0].1, counts[1].0, counts[1].1
            ));
        }
    }
    let beside: Vec<[f64; 2]> = pairs
        .iter()
        .filter(|pair| pair.arm == Arm::Half)
        .filter_map(|pair| {
            let turned = pairs.iter().find(|other| other.arm == Arm::Negative && other.seed == pair.seed)?;
            let (half, negative) = (by_parity(pair), by_parity(turned));
            Some([half[0] - negative[0], half[1] - negative[1]])
        })
        .collect();
    if beside.len() > 1 {
        lines.push(format!(
            "correlation of the strengths, half less negative on the same seeds: even frequencies {}, odd ones {}, odd less even {}",
            mean_and_error(&beside.iter().map(|pair| pair[0]).collect::<Vec<_>>()),
            mean_and_error(&beside.iter().map(|pair| pair[1]).collect::<Vec<_>>()),
            mean_and_error(&beside.iter().map(|pair| pair[1] - pair[0]).collect::<Vec<_>>())
        ));
    }
    let mut strangers = Vec::new();
    for (place, first) in originals.iter().enumerate() {
        for second in &originals[..place] {
            strangers.push(correlation(&first[..ORDER / 2 - 1], &second[..ORDER / 2 - 1]));
        }
    }
    if !strangers.is_empty() {
        lines.push(format!("chance, correlation of the strengths of two seeds: {}", spread(&strangers)));
    }
    // Chance, by pairs of networks: the mean over the 16 power maps.
    for (name, sets) in
        [("all", mains.clone()), ("without 48", mains.iter().map(|set| without_sign(set)).collect::<Vec<_>>())]
    {
        let mut chance = Vec::new();
        for (index, first) in sets.iter().enumerate() {
            for second in &sets[index + 1..] {
                let under = |power: usize| {
                    let moved: Vec<usize> = first.iter().map(|&frequency| image(frequency, power)).collect();
                    kept(&moved, second)
                };
                chance.push((under(1) + POWERS.iter().map(|&power| under(power)).sum::<f64>()) / 16.0);
            }
        }
        lines.push(format!("chance, {name}, {} pairs of seeds: {}", chance.len(), spread(&chance)));
    }
    Ok(lines)
}

/// The share of a set of frequencies that `x ↦ x^power` leaves where they are.
fn fixed_share(set: &[usize], power: usize) -> f64 {
    set.iter().filter(|&&frequency| image(frequency, power) == frequency).count() as f64 / set.len() as f64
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

/// Whether the law of the sets is kept by the power maps. If it is, the sets may each be carried by a
/// random map without changing the law of `unevenness`, so its rank among such draws is uniform.
fn test_of_the_maps(sets: &[Vec<usize>], draws: usize) -> String {
    let found = unevenness(sets);
    let mut random = Random(0x6f72626974);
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
    format!(
        "unevenness within the orbits {found:.1}; with every set carried by a random power map {:.1} ({:.1} to {:.1}, 95%); share at least as uneven {above:.3}",
        drawn[draws / 2],
        drawn[draws / 40],
        drawn[draws - draws / 40]
    )
}

/// `work` on every job, on three threads, in the order of the jobs.
fn in_parallel<Job: Sync, Answer: Send>(jobs: &[Job], work: impl Fn(&Job) -> Answer + Sync) -> Vec<Answer> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let worker = || {
        let mut done = Vec::new();
        loop {
            let place = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let Some(job) = jobs.get(place) else { break done };
            done.push((place, work(job)));
        }
    };
    let mut all: Vec<(usize, Answer)> = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..3).map(|_| scope.spawn(worker)).collect();
        threads.into_iter().flat_map(|thread| thread.join().expect("a worker")).collect()
    });
    all.sort_by_key(|done| done.0);
    all.into_iter().map(|done| done.1).collect()
}

/// The share of the units' strength at every frequency, 0 for the constant, by the dominant frequency of
/// `u` (`explain::main_frequencies` takes those of at least 5%).
fn strength_shares(params: &[f32], shape: Shape) -> Vec<f64> {
    let mut shares = vec![0.0; ORDER / 2 + 1];
    for unit in neurons::units(params, shape) {
        shares[unit.k[0]] += unit.strength;
    }
    let total: f64 = shares.iter().sum();
    shares.iter().map(|share| share / total).collect()
}

/// How the count of the winners depends on the threshold that makes a frequency one: for 48 and the other
/// frequencies, by the share of the units' strength, with the law of the power maps tested at each threshold;
/// then the shares themselves and the place of 48 among the winners.
pub fn thresholds(shape: Shape, files: &[PathBuf]) -> Result<Vec<String>> {
    let read = |path: &PathBuf| State::load(path).map(|state| strength_shares(&state.params, shape));
    let all: Vec<Vec<f64>> = in_parallel(files, |path| read(path).expect("a checkpoint"));
    let count = all.len() as f64;
    let sign = ORDER / 2;
    let mut lines = vec!["least share: winners a network; 48 in, another in, ratio; the power maps".to_string()];
    for least in [0.01, 0.02, 0.03, 0.05, 0.07, 0.08, 0.10, 0.12] {
        let sets: Vec<Vec<usize>> =
            all.iter().map(|shares| (1..=sign).filter(|&frequency| shares[frequency] >= least).collect()).collect();
        let at = |frequency: usize| sets.iter().filter(|set| set.contains(&frequency)).count() as f64 / count;
        let another = (1..sign).map(at).sum::<f64>() / (sign - 1) as f64;
        lines.push(format!(
            "{least:.2}: {}; {:.3}, {another:.3}, {:.2}; {}",
            spread(&sets.iter().map(|set| set.len() as f64).collect::<Vec<_>>()),
            at(sign),
            at(sign) / another,
            test_of_the_maps(&sets, 2000)
        ));
    }
    let own: Vec<f64> = all.iter().map(|shares| shares[sign]).collect();
    let others: Vec<f64> = all.iter().map(|shares| shares[1..sign].iter().sum::<f64>() / (sign - 1) as f64).collect();
    lines.push(format!("share of the strength at 48 {}; at another {}", spread(&own), spread(&others)));
    let main = |shares: &Vec<f64>, frequency: usize| shares[frequency] >= explain::MAIN_SHARE;
    let with: Vec<&Vec<f64>> = all.iter().filter(|shares| main(shares, sign)).collect();
    let place = |shares: &&Vec<f64>| 1 + shares[1..sign].iter().filter(|&&share| share > shares[sign]).count();
    let places: Vec<f64> = with.iter().map(|shares| place(shares) as f64).collect();
    let weakest = with
        .iter()
        .filter(|shares| (1..sign).all(|frequency| !main(shares, frequency) || shares[frequency] > shares[sign]))
        .count();
    lines.push(format!(
        "where 48 is main, {} networks: its share {}, that of another main frequency {}; its place {}; the weakest of the main ones in {weakest}",
        with.len(),
        spread(&with.iter().map(|shares| shares[sign]).collect::<Vec<_>>()),
        spread(
            &all.iter()
                .flat_map(|shares| (1..sign).filter(|&frequency| main(shares, frequency)).map(|place| shares[place]))
                .collect::<Vec<_>>()
        ),
        spread(&places)
    ));
    Ok(lines)
}

/// Which quantity of an early checkpoint tells the winners of the last one: for every network the share of
/// its pairs of a winner and a loser, 48 left out, that the quantity puts in order, chance 0.5; and, without a
/// threshold, its correlation with the last strengths over the frequencies `1..=47`, the odd and the even ones,
/// chance 0.
pub fn order(shape: Shape, epochs: &[usize], files: &[PathBuf]) -> Result<Vec<String>> {
    type Score = fn(&waves::Strength) -> f64;
    let scores: [(&str, Score); 7] = [
        ("power of the rows", |strength| strength.table),
        ("size, the amplitudes of the units without phases", |strength| strength.size),
        ("power of u", |strength| strength.roles[0]),
        ("power of v", |strength| strength.roles[1]),
        ("power of w", |strength| strength.roles[2]),
        ("drive, amplitudes and phases", |strength| strength.drive),
        ("drive / size, the phases alone", |strength| strength.drive / strength.size),
    ];
    let last = in_parallel(files, |path| {
        let params = State::load(path).expect("a checkpoint").params;
        (explain::main_frequencies(&params, shape), strength_shares(&params, shape))
    });
    let mut lines = Vec::new();
    for &epoch in epochs {
        let early = in_parallel(files, |path| {
            let path = path.with_file_name(format!("e{epoch:05}.bin"));
            State::load(&path).map(|state| waves::strengths(&state.params, shape)).expect("a checkpoint")
        });
        for (name, score) in &scores {
            let ordered: Vec<f64> = early
                .iter()
                .zip(&last)
                .map(|(strengths, (main, _))| {
                    let (mut right, mut all) = (0.0, 0.0);
                    for &winner in main.iter().filter(|&&frequency| frequency != ORDER / 2) {
                        for loser in (1..ORDER / 2).filter(|frequency| !main.contains(frequency)) {
                            let (first, second) = (score(&strengths[winner - 1]), score(&strengths[loser - 1]));
                            right += f64::from(u8::from(first > second));
                            all += 1.0;
                        }
                    }
                    right / all
                })
                .collect();
            lines.push(format!(
                "epoch {epoch}, {name}: {}, median {:.3}, {} networks",
                spread(&ordered),
                median(ordered.clone()),
                ordered.len()
            ));
            let linked = |step: usize, first: usize| -> String {
                let over: Vec<usize> = (first..ORDER / 2).step_by(step).collect();
                let link = |(strengths, (_, shares)): (&Vec<waves::Strength>, &(Vec<usize>, Vec<f64>))| {
                    let early: Vec<f64> = over.iter().map(|&frequency| score(&strengths[frequency - 1])).collect();
                    correlation(&early, &over.iter().map(|&frequency| shares[frequency]).collect::<Vec<f64>>())
                };
                mean_and_error(&early.iter().zip(&last).map(link).collect::<Vec<f64>>())
            };
            lines.push(format!(
                "  correlation with the last strengths {}; odd frequencies {}; even {}",
                linked(1, 1),
                linked(2, 1),
                linked(2, 2)
            ));
        }
    }
    Ok(lines)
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
    lines.push(test_of_the_maps(&sets, 10_000));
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

/// One unit alone: from Gaussian patterns of length 1, `steps` normalized steps up the gradient of
/// `Σ u(a) v(b) w(q)` over the cells; `level` takes the constant part out of every pattern after each step.
/// Returns the three patterns at the start and at the end.
fn climb(cells: &Cells, random: &mut Random, steps: usize, level: bool) -> ([Vec<f64>; 3], [Vec<f64>; 3]) {
    let fit = |pattern: &mut Vec<f64>| {
        if level {
            let mean = pattern.iter().sum::<f64>() / ORDER as f64;
            pattern.iter_mut().for_each(|value| *value -= mean);
        }
        let length = power(pattern.iter().copied()).sqrt();
        pattern.iter_mut().for_each(|value| *value /= length);
    };
    let mut patterns = [0; 3].map(|_| {
        let mut pattern: Vec<f64> = random.normals(ORDER, 1.0).into_iter().map(f64::from).collect();
        fit(&mut pattern);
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
            fit(pattern);
        }
    }
    (start, patterns)
}

/// The power of a pattern of length 1 in the constant and at the frequencies `1..=48`.
fn powers(pattern: &[f64]) -> Vec<f64> {
    let constant = pattern.iter().sum::<f64>().powi(2) / ORDER as f64;
    let waves = (1..=ORDER / 2).map(|frequency| {
        let amplitude = explain::Wave::of(pattern, frequency).amplitude;
        amplitude * amplitude * ORDER as f64 / if frequency == ORDER / 2 { 1.0 } else { 2.0 }
    });
    std::iter::once(constant).chain(waves).collect()
}

/// Where one climb of `climbs` ends.
struct End {
    /// The frequency, 0 for the constant, that has the most of the role where it has least, and that power.
    winner: usize,
    least: f64,
    /// Whether the winner had the largest pull at the start.
    foretold: bool,
    /// `Σ u v w` over the cells.
    coupling: f64,
    pattern: Vec<f64>,
}

/// Climbs `units` units on the full table, on the half of each seed and on three tables whose rows have
/// their answers in random orders, and tells where they end. A table without a group has no waves to end
/// in; what can be told apart there is whether units meet: an end is met if another of the first 600
/// units has the same `u` up to its sign, `|⟨u, u'⟩| ≥ 0.95`.
pub fn climbs(units: usize, seeds: &[(usize, u32)]) -> Vec<String> {
    let (_, log) = discrete_log();
    let place = |cells: &[Row]| -> Cells {
        cells.iter().filter(|cell| cell[0] != 0).map(|cell| cell.map(|number| log[number as usize])).collect()
    };
    let split = Split::new(1001);
    let full: Vec<Row> = split.train.iter().chain(&split.heldout).copied().collect();
    let mut random = Random(0x73756d6d6974);
    let mut tables = vec![
        ("full table".to_string(), place(&full), true),
        ("full table, the constant left in".to_string(), place(&full), false),
    ];
    for draw in 1..=3 {
        let mut spoiled = Vec::new();
        for numerator in 0..ORDER {
            let mut answers: Vec<usize> = (0..ORDER).collect();
            random.shuffle(&mut answers);
            spoiled.extend(answers.into_iter().enumerate().map(|(divisor, answer)| [numerator, divisor, answer]));
        }
        tables.push((format!("rows in random order {draw}"), spoiled, true));
    }
    for &(_, seed) in seeds {
        for level in [true, false] {
            let name = format!("half of seed {seed}{}", if level { "" } else { ", the constant left in" });
            tables.push((name, place(&Split::new(seed).train), level));
        }
    }
    let mut lines = Vec::new();
    for (name, cells, level) in &tables {
        let blocks = in_parallel(&[0u64, 1, 2], |&block| {
            let mut random = Random(0x636c696d62 + block);
            let mut ends = Vec::new();
            for _ in 0..units.div_ceil(3) {
                let (start, end) = climb(cells, &mut random, 400, *level);
                let coupling = cells.iter().map(|&[a, b, q]| end[0][a] * end[1][b] * end[2][q]).sum();
                let [start, reached] = [&start, &end].map(|patterns| patterns.each_ref().map(|role| powers(role)));
                let best = |score: &dyn Fn(usize) -> f64| -> usize {
                    (0..=ORDER / 2).max_by(|&x, &y| score(x).total_cmp(&score(y))).expect("49 patterns")
                };
                // A pattern that is its own conjugate couples twice as strongly in power.
                let pull = |place: usize| {
                    let coupling = if place.is_multiple_of(ORDER / 2) { 2.0 } else { 1.0 };
                    coupling * start.iter().map(|role| role[place]).product::<f64>()
                };
                let least = |place: usize| reached.iter().map(|role| role[place]).fold(1.0, f64::min);
                let winner = best(&least);
                let [pattern, ..] = end;
                ends.push(End { winner, least: least(winner), foretold: best(&pull) == winner, coupling, pattern });
            }
            ends
        });
        let ends: Vec<End> = blocks.into_iter().flatten().collect();
        let share =
            |test: &dyn Fn(&End) -> bool| ends.iter().filter(|end| test(end)).count() as f64 / ends.len() as f64;
        let mut counts = vec![0usize; ORDER / 2 + 1];
        ends.iter().for_each(|end| counts[end.winner] += 1);
        let usual = &counts[1..ORDER / 2];
        let some = &ends[..ends.len().min(600)];
        let met = (0..some.len())
            .filter(|&own| {
                (0..some.len()).any(|other| {
                    let overlap: f64 = some[own].pattern.iter().zip(&some[other].pattern).map(|(x, y)| x * y).sum();
                    other != own && overlap.abs() >= 0.95
                })
            })
            .count();
        lines.push(format!(
            "{name}, {} units: least power of a role in the winner's frequency ≥ 0.99 in {:.3}, ≥ 0.9 in {:.3}, ≥ 0.5 in {:.3}; the winner had the largest pull at the start in {:.3}; units at the constant: {:.4}, at 48: {:.4}, at another: {:.4} ({:.4} to {:.4}); coupling at the end {}; ends met by another unit: {:.3}",
            ends.len(),
            share(&|end| end.least >= 0.99),
            share(&|end| end.least >= 0.9),
            share(&|end| end.least >= 0.5),
            share(&|end| end.foretold),
            counts[0] as f64 / ends.len() as f64,
            counts[ORDER / 2] as f64 / ends.len() as f64,
            usual.iter().sum::<usize>() as f64 / (usual.len() * ends.len()) as f64,
            usual.iter().copied().min().unwrap_or(0) as f64 / ends.len() as f64,
            usual.iter().copied().max().unwrap_or(0) as f64 / ends.len() as f64,
            spread(&ends.iter().map(|end| end.coupling).collect::<Vec<_>>()),
            met as f64 / some.len() as f64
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

pub const PULL_HEADER: &str = "seed,epoch,cells,answer,basis,own,total,push,along";

/// The slopes whose answers `pull` measures: their names, the residual, the terms of the logits and the
/// share of the rows' RMS that is pushed. `past`, `odd` and `even` add up to `table, scales held`.
fn pulls<'a>(scales: &'a [f32], residuals: &'a [f32]) -> [(&'static str, Residual<'a>, Terms<'a>, f64); 8] {
    let part = |past: bool, part: Part| Terms { past, part, scales: Some(scales) };
    [
        ("table", Residual::Table, WHOLE, PUSH),
        ("table scales held", Residual::Table, part(true, Part::Whole), PUSH),
        ("table past the block", Residual::Table, part(true, Part::Absent), PUSH),
        ("table odd part", Residual::Table, part(false, Part::Odd), PUSH),
        ("table even part", Residual::Table, part(false, Part::Even), PUSH),
        ("loss", Residual::Loss, WHOLE, PUSH),
        ("loss answers held", Residual::Held(residuals), WHOLE, PUSH),
        ("loss a fifth of the push", Residual::Loss, WHOLE, PUSH / 5.0),
    ]
}

/// How the slope of the table's 96 rows answers a push of one pattern, on the processor: `count` planes of
/// each basis, each along one random direction of the channels, the same directions for the three bases, and
/// of a tenth of the RMS of the rows. Under `Residual::Table` only the table `q = a / b` pulls. The answer
/// `along` the push is positive where the slope undoes it.
pub fn pull(shape: Shape, files: &[PathBuf], count: usize, out: &Path) -> Result<()> {
    let width = shape.width;
    let jobs: Vec<(&PathBuf, bool)> = files.iter().flat_map(|path| [(path, true), (path, false)]).collect();
    let work = |&(path, full): &(&PathBuf, bool)| -> Result<Vec<String>> {
        let mut lines = Vec::new();
        let (seed, epoch) = run_of(path)?;
        let weights = State::load(path)?.params;
        let split = Split::new(seed);
        let cells: Vec<Row> =
            if full { split.train.iter().chain(&split.heldout).copied().collect() } else { split.train };
        let known = processor::slopes(&weights, shape, &cells, Residual::Loss, WHOLE);
        if epoch == 0 {
            let scale = known.scales.iter().sum::<f32>() / known.scales.len() as f32;
            println!("seed {seed}, epoch 0: mean scale of the write {scale:.4}");
        }
        let rms = (power(weights[..P * width].iter().map(|&value| f64::from(value))) / (P * width) as f64).sqrt();
        let planes = Basis::ALL.map(|basis| unit_planes(basis, u64::from(seed)));
        for (name, residual, terms, part) in pulls(&known.scales, &known.residuals) {
            let slope = |weights: &[f32]| -> Vec<f64> {
                let slopes = processor::slopes(weights, shape, &cells, residual, terms).weights;
                slopes[..P * width].iter().map(|&value| f64::from(value)).collect()
            };
            let still = slope(&weights);
            let mut random = Random(u64::from(seed) ^ 0x64697265637469);
            for draw in 0..count {
                let direction: Vec<f64> = random.normals(2 * width, 1.0).into_iter().map(f64::from).collect();
                let place = draw * 47 / count;
                for (basis, planes) in Basis::ALL.iter().zip(&planes) {
                    let plane = &planes[place];
                    // √48: a plane's pattern then has RMS 1 over the numbers.
                    let size = 48f64.sqrt() * part * rms;
                    let push: Vec<f64> = (0..P * width)
                        .map(|at| {
                            let (number, channel) = (at / width, at % width);
                            let along = plane[0][number] * direction[channel];
                            size * (along + plane[1][number] * direction[width + channel])
                        })
                        .collect();
                    let mut pushed = weights.clone();
                    pushed.iter_mut().zip(&push).for_each(|(value, step)| *value += *step as f32);
                    let mut change = slope(&pushed);
                    change.iter_mut().zip(&still).for_each(|(value, base)| *value -= base);
                    // The rows of the units without their mean.
                    change[..width].fill(0.0);
                    for channel in 0..width {
                        let mean = (1..P).map(|number| change[number * width + channel]).sum::<f64>() / ORDER as f64;
                        (1..P).for_each(|number| change[number * width + channel] -= mean);
                    }
                    let own = power(coefficients(&change, width, plane).into_iter().flatten());
                    let along: f64 = change.iter().zip(&push).map(|(value, step)| value * step).sum();
                    lines.push(format!(
                        "{seed},{epoch},{},{name},{},{own:.6e},{:.6e},{:.6e},{along:.6e}",
                        if full { "full" } else { "half" },
                        basis.name(),
                        power(change.iter().copied()),
                        power(push.iter().copied())
                    ));
                }
            }
        }
        Ok(lines)
    };
    let mut file = std::fs::File::create(out)?;
    writeln!(file, "{PULL_HEADER}")?;
    let mut text = String::new();
    for block in in_parallel(&jobs, |job| work(job).map_err(|error| error.to_string())) {
        for line in block? {
            writeln!(file, "{line}")?;
            text += &(line + "\n");
        }
    }
    summarize_pulls(&text)?.iter().for_each(|line| println!("{line}"));
    Ok(())
}

/// By answer, cells, epoch and basis, over the seeds: the share of the answer's power in the pushed
/// plane; and per unit of the push the size of the answer, of its part outside the plane, and along the push.
fn summarize_pulls(text: &str) -> Result<Vec<String>> {
    use std::collections::BTreeMap;
    let mut groups: BTreeMap<(String, String, usize, String), BTreeMap<u32, [f64; 4]>> = BTreeMap::new();
    for line in text.lines() {
        let fields: Vec<&str> = line.split(',').collect();
        let key = (fields[3].into(), fields[2].into(), fields[1].parse()?, fields[4].into());
        let sums = groups.entry(key).or_default().entry(fields[0].parse()?).or_default();
        for (sum, field) in sums.iter_mut().zip(&fields[5..]) {
            *sum += field.parse::<f64>()?;
        }
    }
    let mut lines = vec!["answer,cells,epoch,basis: own share | size | size outside the plane | along the push".into()];
    for ((answer, cells, epoch, basis), seeds) in groups {
        let over = |measure: &dyn Fn(&[f64; 4]) -> f64| spread(&seeds.values().map(measure).collect::<Vec<_>>());
        lines.push(format!(
            "{answer},{cells},{epoch},{basis}: {} | {} | {} | {}",
            over(&|sums| sums[0] / sums[1]),
            over(&|sums| (sums[1] / sums[2]).sqrt()),
            over(&|sums| ((sums[1] - sums[0]) / sums[2]).sqrt()),
            over(&|sums| sums[3] / sums[2])
        ));
    }
    Ok(lines)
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
    let split = Split::new(if arm == Arm::Half { seed + 7000 } else { seed });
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
/// `symmetry thresholds … FILE.bin...` counts the winners by the threshold that makes one, and `symmetry order …
/// EPOCH,... FILE.bin...` asks which quantity of an earlier checkpoint in the same directory tells them.
pub fn command(args: &[String], variant: crate::model::Variant) -> Result<()> {
    let usage = "usage: symmetry orbit WIDTH 1 HIDDEN DIR FIRST COUNT LR:WD:EPS [ARM...] | symmetry compare WIDTH 1 HIDDEN DIR FIRST COUNT OUT.csv | symmetry push WIDTH 1 HIDDEN OUT.csv LR:WD:EPS FILE.bin... | symmetry shares WIDTH 1 HIDDEN FILE.csv | symmetry census WIDTH 1 HIDDEN WAVES.csv | symmetry thresholds WIDTH 1 HIDDEN FILE.bin... | symmetry order WIDTH 1 HIDDEN EPOCH,... FILE.bin... | symmetry climb WIDTH 1 HIDDEN UNITS FIRST COUNT | symmetry pull WIDTH 1 HIDDEN OUT.csv COUNT FILE.bin...";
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
        ("thresholds", files) if !files.is_empty() => {
            let files: Vec<PathBuf> = files.iter().map(PathBuf::from).collect();
            thresholds(shape, &files)?.iter().for_each(|line| println!("{line}"));
            Ok(())
        }
        ("order", [epochs, files @ ..]) if !files.is_empty() => {
            let epochs = epochs.split(',').map(str::parse).collect::<std::result::Result<Vec<usize>, _>>()?;
            let files: Vec<PathBuf> = files.iter().map(PathBuf::from).collect();
            order(shape, &epochs, &files)?.iter().for_each(|line| println!("{line}"));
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
        // Half a turn of the logarithm turns the drive over at every odd frequency and leaves it at the even ones.
        let negative = waves::strengths(&carried_weights(&weights, 12, &shift_map(ORDER / 2)), shape);
        for frequency in 1..=ORDER / 2 {
            let sign = if frequency % 2 == 1 { -1.0 } else { 1.0 };
            assert!((negative[frequency - 1].drive - sign * before[frequency - 1].drive).abs() < 1e-9);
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

    /// A strength that is the start's drive, and is turned over with it at the odd frequencies alone, is read as
    /// that: the drive goes with the strength in the original everywhere, against it in the arm at the odd
    /// frequencies, and with the strength lost there. No odd winner whose drive fell is kept.
    #[test]
    fn a_drive_turned_over_is_found_in_the_strengths() {
        let drive: Vec<f64> = (1..=ORDER / 2).map(|frequency| (frequency * frequency % 7) as f64 - 3.0).collect();
        let after = drive.iter().enumerate().map(|(place, &value)| if place % 2 == 0 { -value } else { value });
        let after: Vec<f64> = after.collect();
        let winners = |strengths: &[f64]| (1..=ORDER / 2).filter(|&k| strengths[k - 1] > 0.5).collect::<Vec<usize>>();
        let pair = Pair {
            seed: 1,
            arm: Arm::Negative,
            power: 1,
            turn: ORDER / 2,
            original: winners(&drive),
            main: winners(&after),
            strengths: [drive.clone(), after],
            drive,
        };
        let odd = pair.by_drive(|frequency| frequency % 2 == 1);
        assert!([1.0, -1.0, 1.0].iter().zip(odd).all(|(expected, found)| (expected - found).abs() < 1e-12));
        let even = pair.by_drive(|frequency| frequency % 2 == 0);
        assert!((even[0] - 1.0).abs() < 1e-12 && (even[1] - 1.0).abs() < 1e-12);
        assert!((pair.even_less_odd() - 2.0).abs() < 1e-12);
        let ((odd, odds), (even, evens)) = (pair.survivors((-1.1, 0.0)), pair.survivors((0.0, 1.1)));
        assert!(odd == 0 && odds > 0 && even == evens && evens > 0);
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
