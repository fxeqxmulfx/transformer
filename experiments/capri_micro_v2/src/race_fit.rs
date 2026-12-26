//! S16 of `task.md`, track *fit-learned*: with the powers of the 48 waves made equal in the first table, what in the
//! first weights still tells the winners (`waves/fit-learned.md`).
//!
//! `fit train DIR ARM FROM COUNT` trains the networks on the graphics card (`fit host`: on the processor), `fit read DIR OUT.csv FROM COUNT` writes the
//! quantities of every wave in their checkpoints (`quantities.rs`), `fit learn` and `fit chain` say what foretells what
//! (`learn.rs`).

use crate::Result;
use crate::data::{self, BATCH, P, Row, Sampler, Split};
use crate::engine::{AdamW, Engine, State};
use crate::model::Shape;
use crate::race_causes::host::Host;
use crate::spectrum::discrete_log;
use kernite_cuda::Cuda;
use std::path::{Path, PathBuf};

mod learn;
mod plant;
mod quantities;
mod rules;

const WIDTH: usize = 128;
const HIDDEN: usize = 128;
/// The number of units modulo 97, the length of a wave's period.
const ORDER: usize = P - 1;
const FREQUENCIES: usize = ORDER / 2;
const PLAIN: AdamW = AdamW { rate: 1e-3, decay: 1e-2, beta1: 0.9, beta2: 0.98, epsilon: 1e-8 };
/// The epochs after which the arms `first` and `whole` are saved.
const SAVED: [usize; 11] = [1, 2, 3, 5, 8, 12, 20, 30, 45, 70, 100];
/// Updates in an epoch of a half; the whole table is given as many.
const UPDATES: usize = data::HALF.div_ceil(BATCH);
/// What is added to the start's seed for the half and the batches of the second twin.
const OTHER: u32 = 4000;

fn shape() -> Shape {
    Shape { bound: Some(6.0), ..Shape::new(WIDTH, 1, HIDDEN) }
}

type Complex = (f64, f64);

/// The numbers `5^0, 5^1, ...`: the place of each logarithm.
fn numbers_by_logarithm() -> Vec<usize> {
    let (_, logarithm) = discrete_log();
    let mut numbers = vec![0; ORDER];
    (1..P).for_each(|number| numbers[logarithm[number]] = number);
    numbers
}

/// `cos` and `sin` of `2πt/96`.
fn circle() -> Vec<Complex> {
    (0..ORDER)
        .map(|place| {
            let angle = std::f64::consts::TAU * place as f64 / ORDER as f64;
            (angle.cos(), angle.sin())
        })
        .collect()
}

/// The amplitudes of the waves `0..=48` in rows of `columns` numbers, one for each logarithm: the rows are
/// `Σ_k Re(e_k ω^{kt})`, `ω = e^{2πi/96}`, with `e_0` and `e_48` real.
fn amplitudes(rows: &[f64], columns: usize) -> Vec<Vec<Complex>> {
    let circle = circle();
    (0..=FREQUENCIES)
        .map(|frequency| {
            let weight = if frequency == 0 || frequency == FREQUENCIES { 1.0 } else { 2.0 } / ORDER as f64;
            let mut wave = vec![(0.0, 0.0); columns];
            for (time, row) in rows.chunks_exact(columns).enumerate() {
                let (cosine, sine) = circle[frequency * time % ORDER];
                for (sum, value) in wave.iter_mut().zip(row) {
                    sum.0 += weight * cosine * value;
                    sum.1 -= weight * sine * value;
                }
            }
            wave
        })
        .collect()
}

fn power(wave: &[Complex]) -> f64 {
    wave.iter().map(|value| value.0 * value.0 + value.1 * value.1).sum()
}

/// Gives the waves of the normalized rows equal powers, 48 half of the others' (it has one real pattern where they have
/// two); the constant, the row of 0 and the length of every raw row stay.
fn equalize(table: &mut [f32]) {
    let (numbers, circle) = (numbers_by_logarithm(), circle());
    let mut rows: Vec<Vec<f64>> =
        table.chunks_exact(WIDTH).map(|row| row.iter().map(|&value| f64::from(value)).collect()).collect();
    let length = |row: &[f64]| row.iter().map(|value| value * value).sum::<f64>().sqrt();
    let lengths: Vec<f64> = rows.iter().map(|row| length(row)).collect();
    let unit = |row: &mut Vec<f64>| {
        let length = length(row);
        row.iter_mut().for_each(|value| *value /= length);
    };
    for _ in 0..60 {
        rows.iter_mut().for_each(unit);
        let ordered: Vec<f64> = numbers.iter().flat_map(|&number| rows[number].iter().copied()).collect();
        let waves = amplitudes(&ordered, WIDTH);
        // The mean of |e|²/2 over a period is a wave's power, |e|² for 48.
        let shares: Vec<f64> = (1..=FREQUENCIES).map(|frequency| power(&waves[frequency]) / 2.0).collect();
        let mean = (shares[..FREQUENCIES - 1].iter().sum::<f64>() + 2.0 * shares[FREQUENCIES - 1])
            / (FREQUENCIES as f64 - 0.5);
        for (time, &number) in numbers.iter().enumerate() {
            for frequency in 1..=FREQUENCIES {
                let wanted = if frequency == FREQUENCIES { mean / 4.0 } else { mean };
                let change = (wanted / shares[frequency - 1]).sqrt() - 1.0;
                let (cosine, sine) = circle[frequency * time % ORDER];
                for (value, wave) in rows[number].iter_mut().zip(&waves[frequency]) {
                    *value += change * (wave.0 * cosine - wave.1 * sine);
                }
            }
        }
    }
    rows.iter_mut().for_each(unit);
    for ((target, row), length) in table.chunks_exact_mut(WIDTH).zip(&rows).zip(lengths) {
        target.iter_mut().zip(row).for_each(|(target, value)| *target = (value * length) as f32);
    }
}

/// The first weights of a seed with the powers of the waves made equal.
fn even_start(seed: u32) -> Vec<f32> {
    let mut weights = data::initial(seed, WIDTH, 1, HIDDEN);
    equalize(&mut weights[..P * WIDTH]);
    weights
}

/// What a network of a start is trained on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arm {
    /// Half and batches of the start's own seed.
    First,
    /// Another half in another order.
    Second,
    /// The whole table, as many updates.
    Whole,
    /// As `First`, from a start whose self copies are shuffled among the waves (`plant.rs`).
    Copies,
    /// As `First`, from a start whose waves are turned, half to cosines and half to sines.
    Turned,
    /// As `First`, from a start in which six waves get the lowest copies and are turned to cosines.
    Planted,
    /// As `First`, from a start in which half of the waves, drawn at random, are turned by random angles.
    Partly,
    /// As `First`, from a start whose rows are renamed `x → 5^τ x`: the wave `k` turns by `2πkτ/96`, and nothing else changes.
    Shifted,
    /// As `First`, from a start whose waves get as much noise as `Partly` puts on those it leaves alone.
    Shaken,
    /// As `Whole`, in another order: what the batches alone change.
    Again,
    /// The starts of `Partly` and of `Shifted` on the whole table, with the batches of `Whole`.
    PartlyWhole,
    ShiftedWhole,
    /// On the whole table, with the batches of `Whole`: every wave turned by a random angle; 24 waves drawn at random with their sign changed;
    /// the rows renamed `x → −x`, which changes the sign of the odd waves; every row with its sign changed.
    AllTurnedWhole,
    SignsWhole,
    ReversedWhole,
    NegatedWhole,
    /// The first weights of a shared network as they are, with another half in another order.
    Twin,
    /// The shared networks of the first round, with their natural powers; they are only read.
    Natural,
}

const ARMS: [Arm; 18] = [
    Arm::First,
    Arm::Second,
    Arm::Whole,
    Arm::Copies,
    Arm::Turned,
    Arm::Planted,
    Arm::Partly,
    Arm::Shifted,
    Arm::Shaken,
    Arm::Again,
    Arm::PartlyWhole,
    Arm::ShiftedWhole,
    Arm::AllTurnedWhole,
    Arm::SignsWhole,
    Arm::ReversedWhole,
    Arm::NegatedWhole,
    Arm::Twin,
    Arm::Natural,
];

impl Arm {
    fn name(self) -> &'static str {
        match self {
            Arm::First => "first",
            Arm::Second => "second",
            Arm::Whole => "whole",
            Arm::Copies => "copies",
            Arm::Turned => "turned",
            Arm::Planted => "planted",
            Arm::Partly => "partly",
            Arm::Shifted => "shifted",
            Arm::Shaken => "shaken",
            Arm::Again => "again",
            Arm::PartlyWhole => "partly-whole",
            Arm::ShiftedWhole => "shifted-whole",
            Arm::AllTurnedWhole => "all-turned-whole",
            Arm::SignsWhole => "signs-whole",
            Arm::ReversedWhole => "reversed-whole",
            Arm::NegatedWhole => "negated-whole",
            Arm::Twin => "twin",
            Arm::Natural => "natural",
        }
    }

    fn saved(self) -> &'static [usize] {
        let on_the_way = matches!(self, Arm::First | Arm::Whole | Arm::Partly | Arm::Shifted)
            || (self.is_whole() && self != Arm::Again);
        if on_the_way { &SAVED } else { &SAVED[SAVED.len() - 1..] }
    }

    /// Whether the arm is trained on the whole table.
    fn is_whole(self) -> bool {
        matches!(self, Arm::Whole | Arm::Again) || self.name().ends_with("-whole")
    }

    fn cells(self, seed: u32) -> (Vec<Row>, Sampler) {
        let own = match self {
            Arm::Again => seed + 2 * OTHER,
            Arm::Second | Arm::Twin => seed + OTHER,
            _ if self.is_whole() => seed + OTHER,
            _ => seed,
        };
        let split = Split::new(own);
        let mut cells = split.train;
        if self.is_whole() {
            cells.extend(split.heldout);
        }
        let count = cells.len();
        (cells, Sampler::new(own, count))
    }

    fn file(self, directory: &Path, seed: u32, epoch: usize) -> PathBuf {
        if self == Arm::Natural {
            let run = format!("bounded-6-w128-d1-h128-s{seed}-0.001_0.01_1e-8");
            return directory.join(self.name()).join(run).join(format!("e{epoch:05}.bin"));
        }
        directory.join(self.name()).join(format!("s{seed}-e{epoch:03}.weights"))
    }
}

fn save(path: &Path, weights: &[f32]) -> Result<()> {
    Ok(std::fs::write(path, weights.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<u8>>())?)
}

fn load(path: &Path) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    Ok(bytes.chunks_exact(4).map(|word| f32::from_le_bytes(word.try_into().expect("four bytes"))).collect())
}

/// The weights of a network after `epoch` epochs, its start for 0.
fn weights_at(directory: &Path, arm: Arm, seed: u32, epoch: usize) -> Result<Vec<f32>> {
    if arm == Arm::Natural {
        return Ok(State::load(&arm.file(directory, seed, epoch))?.params);
    }
    if epoch == 0 { Ok(even_start(seed)) } else { load(&arm.file(directory, seed, epoch)) }
}

/// Whatever trains: the graphics card or the processor.
trait Trainer {
    fn begin(&mut self, weights: Vec<f32>) -> Result<()>;
    fn step(&mut self, batch: &[Row]) -> Result<()>;
    fn weights(&self) -> Result<Vec<f32>>;
}

impl Trainer for Engine {
    fn begin(&mut self, params: Vec<f32>) -> Result<()> {
        let zeros = vec![0.0; params.len()];
        self.restore(&State { params, moments: zeros.clone(), variances: zeros, maxima: Vec::new(), step: 0 })
    }

    fn step(&mut self, batch: &[Row]) -> Result<()> {
        self.forward(batch)?;
        self.backward(batch.len())?;
        self.update(PLAIN)
    }

    fn weights(&self) -> Result<Vec<f32>> {
        Engine::weights(self)
    }
}

impl Trainer for Host {
    fn begin(&mut self, weights: Vec<f32>) -> Result<()> {
        *self = Host::new(shape(), weights);
        Ok(())
    }

    fn step(&mut self, batch: &[Row]) -> Result<()> {
        self.update(batch, PLAIN);
        Ok(())
    }

    fn weights(&self) -> Result<Vec<f32>> {
        Ok(self.state().params.clone())
    }
}

/// Trains one network of a start to epoch 100, or on to the epoch `last`, and saves it on the way.
fn train(trainer: &mut impl Trainer, directory: &Path, seed: u32, arm: Arm, last: Option<usize>) -> Result<()> {
    let clock = std::time::Instant::now();
    let mut saved = arm.saved().to_vec();
    saved.extend(last);
    let end = *saved.last().expect("every arm is saved");
    if arm.file(directory, seed, end).exists() {
        return Ok(());
    }
    trainer.begin(plant::start(arm, seed))?;
    let (cells, mut sampler) = arm.cells(seed);
    for epoch in 1..=end {
        for _ in 0..UPDATES {
            let batch: Vec<Row> = sampler.next().iter().map(|&place| cells[place]).collect();
            trainer.step(&batch)?;
        }
        if saved.contains(&epoch) {
            save(&arm.file(directory, seed, epoch), &trainer.weights()?)?;
        }
    }
    println!("{} {seed} {:.1} s", arm.name(), clock.elapsed().as_secs_f64());
    Ok(())
}

/// `fit train|host DIR ARM FROM COUNT [LAST]`: the network `ARM` of each start, on the graphics card or on three threads
/// of the processor.
fn train_all(directory: &Path, seeds: std::ops::Range<u32>, arm: Arm, last: Option<usize>, card: bool) -> Result<()> {
    if arm == Arm::Natural {
        return Err("the shared networks are only read".into());
    }
    std::fs::create_dir_all(directory.join(arm.name()))?;
    if card {
        let mut engine = Engine::new(&Cuda::new()?, shape(), &even_start(seeds.start))?;
        return seeds.into_iter().try_for_each(|seed| train(&mut engine, directory, seed, arm, last));
    }
    let next = std::sync::atomic::AtomicU32::new(seeds.start);
    std::thread::scope(|scope| {
        let work = || -> Result<()> {
            let mut host = Host::new(shape(), even_start(seeds.start));
            loop {
                let seed = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if seed >= seeds.end {
                    return Ok(());
                }
                train(&mut host, directory, seed, arm, last)?;
            }
        };
        let workers: Vec<_> = (0..3).map(|_| scope.spawn(work)).collect();
        workers.into_iter().try_for_each(|worker| worker.join().expect("a worker trains its networks"))
    })
}

pub fn command(args: &[String]) -> Result<()> {
    let words: Vec<&str> = args.iter().map(String::as_str).collect();
    let seeds = |from: &str, count: &str| -> Result<std::ops::Range<u32>> {
        let from: u32 = from.parse()?;
        Ok(from..from + count.parse::<u32>()?)
    };
    match words[..] {
        [how @ ("train" | "host"), directory, arm, from, count, ref last @ ..] if last.len() < 2 => {
            let arm = ARMS.into_iter().find(|known| known.name() == arm).ok_or_else(|| {
                format!("an arm is one of {}", ARMS.map(Arm::name).join(", "))
            })?;
            let last = last.first().map(|last| last.parse()).transpose()?;
            train_all(Path::new(directory), seeds(from, count)?, arm, last, how == "train")
        }
        ["read", directory, out, from, count] => {
            quantities::read(Path::new(directory), Path::new(out), seeds(from, count)?)
        }
        ["effects", directory, from, count] => plant::effects(Path::new(directory), seeds(from, count)?),
        ["parting", directory, arm, from, count] => {
            let arm = ARMS.into_iter().find(|known| known.name() == arm).ok_or("no such arm")?;
            plant::parting(Path::new(directory), arm, seeds(from, count)?)
        }
        ["kept", from, count] => {
            plant::kept(seeds(from, count)?);
            Ok(())
        }
        ["rules", from, count] => {
            rules::compare(seeds(from, count)?);
            Ok(())
        }
        ["imitate", out, from, count] => rules::imitate(Path::new(out), seeds(from, count)?),
        ["learn", ref rest @ ..] => learn::command(rest),
        _ => Err("usage: fit train|host DIR ARM FROM COUNT [LAST] | read DIR OUT.csv FROM COUNT | effects DIR FROM COUNT | parting DIR ARM FROM COUNT | kept FROM COUNT | rules FROM COUNT | imitate OUT.csv FROM COUNT | learn ...".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn powers(weights: &[f32]) -> Vec<f64> {
        let rows: Vec<f64> = numbers_by_logarithm()
            .iter()
            .flat_map(|&number| {
                let row: Vec<f64> = weights[number * WIDTH..][..WIDTH].iter().map(|&value| f64::from(value)).collect();
                crate::model::rms_norm(&row)
            })
            .collect();
        amplitudes(&rows, WIDTH).iter().map(|wave| power(wave)).collect()
    }

    /// The start keeps `Up`, `Down`, the row of 0 and the raw lengths, and its waves end equal.
    #[test]
    fn the_powers_of_an_even_start_are_equal() {
        let (plain, even) = (data::initial(5, WIDTH, 1, HIDDEN), even_start(5));
        assert_eq!(plain[P * WIDTH..], even[P * WIDTH..]);
        for (first, second) in plain[..P * WIDTH].chunks(WIDTH).zip(even.chunks(WIDTH)) {
            let length = |row: &[f32]| row.iter().map(|value| value * value).sum::<f32>();
            assert!((length(first) / length(second) - 1.0).abs() < 1e-5);
        }
        let powers = powers(&even);
        for frequency in 1..FREQUENCIES {
            assert!(
                (powers[frequency] / powers[1] - 1.0).abs() < 1e-4,
                "{frequency}: {}",
                powers[frequency] / powers[1]
            );
        }
        assert!((powers[FREQUENCIES] / powers[1] - 0.25).abs() < 1e-4, "{}", powers[FREQUENCIES] / powers[1]);
    }

    /// The waves of a row add up to it.
    #[test]
    fn the_waves_add_up_to_the_rows() {
        let rows: Vec<f64> = data::Random(9).normals(ORDER * 2, 1.0).into_iter().map(f64::from).collect();
        let (waves, circle) = (amplitudes(&rows, 2), circle());
        for time in [0, 7, 95] {
            for column in 0..2 {
                let sum: f64 = (0..=FREQUENCIES)
                    .map(|frequency| {
                        let (cosine, sine) = circle[frequency * time % ORDER];
                        waves[frequency][column].0 * cosine - waves[frequency][column].1 * sine
                    })
                    .sum();
                assert!((sum - rows[time * 2 + column]).abs() < 1e-9);
            }
        }
    }
}
