//! What is read of one network of `capri_milli_mixed`: its clock, and the functions of its feed-forward units at `b`.

use crate::{
    model::{Earlier, Model, Program, UNITS, WIDTH, matrices_at, product},
    spectrum::{FREQUENCIES, ORDER, logarithms},
    split::{DENOMINATORS, MODULUS, TRIPLES},
};
use std::{f64::consts::TAU, path::Path, sync::Mutex, thread};

const UNIT_NUMBERS: usize = MODULUS + 3;

/// The blocks whose feed-forward at `b` is read by a later one.
pub const BLOCKS: usize = 3;

/// A unit of a feed-forward at `b`.
#[derive(Clone, Debug, PartialEq)]
pub struct Unit {
    /// The square of what it writes with the value 1, as a part of the variance of the stream.
    pub written: f64,
    /// Its mean over the pairs of each quotient.
    pub means: Vec<f64>,
    /// The sum of the squares of its values at all pairs less their mean.
    pub whole: f64,
    /// The same for the pairs with `a ≠ 0`.
    pub beside_zero: f64,
}

pub struct Reading {
    /// The share of all triples that are answered right.
    pub right: f64,
    /// The shares of the 48 waves in the clock.
    pub waves: Vec<f64>,
    pub units: Vec<Unit>,
}

/// The mean score at each distance from the answer, and the number of right answers.
struct Clock {
    means: Vec<f64>,
    right: usize,
}

impl Reading {
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let mut numbers = vec![self.right];
        numbers.extend(&self.waves);
        for unit in &self.units {
            numbers.extend([unit.written, unit.whole, unit.beside_zero]);
            numbers.extend(&unit.means);
        }
        std::fs::write(path, numbers.iter().flat_map(|number: &f64| number.to_le_bytes()).collect::<Vec<u8>>())
    }

    pub fn load(path: &Path) -> std::io::Result<Self> {
        let bytes = std::fs::read(path)?;
        let numbers: Vec<f64> =
            bytes.chunks_exact(8).map(|part| f64::from_le_bytes(part.try_into().unwrap())).collect();
        let (waves, units) = numbers[1..].split_at(FREQUENCIES);
        let unit =
            |part: &[f64]| Unit { written: part[0], whole: part[1], beside_zero: part[2], means: part[3..].to_vec() };
        Ok(Self {
            right: numbers[0],
            waves: waves.to_vec(),
            units: units.chunks_exact(UNIT_NUMBERS).map(unit).collect(),
        })
    }
}

pub fn read(path: &Path, threads: usize) -> std::io::Result<Reading> {
    let parameters = parameters(path)?;
    let model = Model::new(&parameters, Program::Mixed);
    let clock = read_clock(&model, threads);
    Ok(Reading {
        right: clock.right as f64 / TRIPLES as f64,
        waves: wave_shares(&clock.means),
        units: read_units(&model, &parameters, unit_of_table),
    })
}

/// What `reading` makes of each unit of a weight file. It gets the values of the unit at all pairs and the square of what
/// the unit writes with the value 1, as a part of the variance of the stream.
pub fn of_units<T>(path: &Path, reading: impl Fn(&[f64], f64) -> T) -> std::io::Result<Vec<T>> {
    let parameters = parameters(path)?;
    Ok(read_units(&Model::new(&parameters, Program::Mixed), &parameters, reading))
}

pub(crate) fn parameters(path: &Path) -> std::io::Result<Vec<f32>> {
    let bytes = std::fs::read(path)?;
    Ok(bytes.chunks_exact(4).map(|part| f32::from_le_bytes([part[0], part[1], part[2], part[3]])).collect())
}

fn read_clock(model: &Model, threads: usize) -> Clock {
    let mut numerators = model.look_up(0..MODULUS);
    let first = model.advance(&mut numerators, &[], |_, _| ());
    let total = Mutex::new(Clock { means: vec![0.0; MODULUS], right: 0 });
    let next = Mutex::new(1..MODULUS);
    let work = || {
        let mut own = Clock { means: vec![0.0; MODULUS], right: 0 };
        while let Some(denominator) = { next.lock().unwrap().next() } {
            for quotient in 0..MODULUS {
                let numerator = Earlier { memory: &first, row: quotient * denominator % MODULUS };
                add_pair(model, numerator, denominator, quotient, &mut own);
            }
        }
        let mut total = total.lock().unwrap();
        total.means.iter_mut().zip(&own.means).for_each(|(sum, value)| *sum += value / TRIPLES as f64);
        total.right += own.right;
    };
    thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(work);
        }
    });
    total.into_inner().unwrap()
}

fn add_pair(model: &Model, numerator: Earlier, denominator: usize, quotient: usize, clock: &mut Clock) {
    let mut row = model.look_up([denominator].into_iter());
    let earlier = [numerator];
    let second = model.advance(&mut row, &earlier, |_, _| ());
    let [numerator] = earlier;
    let mut rows = model.look_up(0..MODULUS);
    model.advance(&mut rows, &[numerator, Earlier { memory: &second, row: 0 }], |_, _| ());
    for (summand, row) in rows.chunks_exact(WIDTH).enumerate() {
        let scores: Vec<f64> = model.table.chunks_exact(WIDTH).map(|class| f64::from(product(row, class))).collect();
        let mean = scores.iter().sum::<f64>() / MODULUS as f64;
        let answer = (quotient + summand) % MODULUS;
        for (class, score) in scores.iter().enumerate() {
            clock.means[(class + MODULUS - answer) % MODULUS] += score - mean;
        }
        let wrong = scores.iter().enumerate().any(|(class, &score)| class != answer && score >= scores[answer]);
        clock.right += usize::from(!wrong);
    }
}

/// The shares of the 48 waves in the clock: its value at distance 0 set to the mean over the others, as in the track
/// `clock-waves`.
fn wave_shares(means: &[f64]) -> Vec<f64> {
    let level = means[1..].iter().sum::<f64>() / DENOMINATORS as f64;
    let shape: Vec<f64> =
        means.iter().enumerate().map(|(place, mean)| if place == 0 { 0.0 } else { mean - level }).collect();
    let powers: Vec<f64> = (1..=FREQUENCIES).map(|wave| power(&shape, |place| wave * place, MODULUS)).collect();
    let total: f64 = powers.iter().sum();
    powers.iter().map(|power| power / total).collect()
}

/// The squared modulus of the sum of the values, each turned by `turns` steps of a full circle of `period` steps.
pub fn power(values: &[f64], turns: impl Fn(usize) -> usize, period: usize) -> f64 {
    let (mut cosine, mut sine) = (0.0, 0.0);
    for (place, value) in values.iter().enumerate() {
        let angle = TAU * (turns(place) % period) as f64 / period as f64;
        cosine += value * angle.cos();
        sine += value * angle.sin();
    }
    cosine * cosine + sine * sine
}

fn read_units<T>(model: &Model, parameters: &[f32], reading: impl Fn(&[f64], f64) -> T) -> Vec<T> {
    let mut numerators = model.look_up(0..MODULUS);
    let first = model.advance(&mut numerators, &[], |_, _| ());
    // The stream at `b` after the attention of each block, by numerator and denominator.
    let mut streams = vec![Vec::with_capacity(MODULUS * DENOMINATORS * WIDTH); BLOCKS];
    for numerator in 0..MODULUS {
        let mut rows = model.look_up(1..MODULUS);
        model.advance(&mut rows, &[Earlier { memory: &first, row: numerator }], |state, rows| {
            if state % 2 == 1 && state / 2 < BLOCKS {
                streams[state / 2].extend_from_slice(rows);
            }
        });
    }
    let reading = &reading;
    streams.iter().enumerate().flat_map(|(block, stream)| units_of_block(parameters, block, stream, reading)).collect()
}

fn units_of_block<T>(parameters: &[f32], block: usize, stream: &[f32], reading: impl Fn(&[f64], f64) -> T) -> Vec<T> {
    let [_, _, up, down] = matrices_at(block);
    let weights = |unit: usize| &parameters[up + unit * WIDTH..up + (unit + 1) * WIDTH];
    let column = |unit: usize| (0..WIDTH).map(move |channel| f64::from(parameters[down + channel * UNITS + unit]));
    let tables: Vec<Vec<f64>> = (0..UNITS)
        .map(|unit| {
            let inputs = stream.chunks_exact(WIDTH).map(|row| f64::from(product(row, weights(unit))));
            inputs.map(|input| input / (1.0 + (-input).exp())).collect()
        })
        .collect();
    // The mean square of what the block writes before it is normalized, per channel.
    let square: f64 = (0..WIDTH)
        .map(|channel| {
            let row = &parameters[down + channel * UNITS..down + (channel + 1) * UNITS];
            let write = |place: usize| -> f64 {
                tables.iter().zip(row).map(|(table, &weight)| table[place] * f64::from(weight)).sum()
            };
            (0..tables[0].len()).map(|place| write(place).powi(2)).sum::<f64>()
        })
        .sum::<f64>()
        / (WIDTH * tables[0].len()) as f64;
    tables
        .iter()
        .enumerate()
        .map(|(unit, table)| {
            let length: f64 = column(unit).map(|weight| weight * weight).sum();
            reading(table, length / (WIDTH as f64 * square))
        })
        .collect()
}

/// A unit by its values at all pairs, by numerator and denominator from 1 on.
pub fn unit_of_table(table: &[f64], written: f64) -> Unit {
    let mut means = vec![0.0; MODULUS];
    table.iter().zip(quotients()).for_each(|(value, quotient)| means[quotient] += value / DENOMINATORS as f64);
    let spread = |values: &[f64]| {
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        values.iter().map(|value| (value - mean).powi(2)).sum::<f64>()
    };
    Unit { written, means, whole: spread(table), beside_zero: spread(&table[DENOMINATORS..]) }
}

impl Unit {
    fn level_beside_zero(&self) -> f64 {
        self.means[1..].iter().sum::<f64>() / ORDER as f64
    }

    /// The part of the variance of the stream at `b` that its function of the quotient writes, for quotients not 0.
    pub fn size(&self) -> f64 {
        let level = self.level_beside_zero();
        self.means[1..].iter().map(|mean| (mean - level).powi(2)).sum::<f64>() / ORDER as f64 * self.written
    }

    /// The shares of the characters 1 to 48, each with its conjugate, in its function of the quotient.
    pub fn shares(&self) -> Vec<f64> {
        let (level, logarithms) = (self.level_beside_zero(), logarithms());
        let function: Vec<f64> = self.means[1..].iter().map(|mean| mean - level).collect();
        let square: f64 = function.iter().map(|value| value * value).sum();
        if square == 0.0 {
            return vec![0.0; FREQUENCIES];
        }
        let share = |character: usize| {
            let mirrors = if 2 * character == ORDER { 1.0 } else { 2.0 };
            mirrors * power(&function, |place| character * logarithms[place + 1], ORDER) / (ORDER as f64 * square)
        };
        (1..=FREQUENCIES).map(share).collect()
    }

    /// How well it serves each of the 48 waves, `1` for the most that a product `f(a) g(b)` can; without `zero` its
    /// values at `a = 0` are set to its mean over the other pairs.
    pub fn service(&self, zero: bool) -> Vec<f64> {
        let level = if zero { self.means.iter().sum::<f64>() / MODULUS as f64 } else { self.level_beside_zero() };
        // The sum over the pairs of one quotient is all that a wave of the quotient sees.
        let mut sums: Vec<f64> = self.means.iter().map(|mean| (mean - level) * DENOMINATORS as f64).collect();
        if !zero {
            sums[0] = 0.0;
        }
        let whole = if zero { self.whole } else { self.beside_zero };
        if whole == 0.0 {
            return vec![0.0; FREQUENCIES];
        }
        (1..=FREQUENCIES).map(|wave| power(&sums, |place| wave * place, MODULUS) / (MODULUS as f64 * whole)).collect()
    }
}

/// The quotient of each pair, in the order of the tables.
pub fn quotients() -> Vec<usize> {
    let mut quotients = vec![0; MODULUS * DENOMINATORS];
    for quotient in 0..MODULUS {
        for denominator in 1..MODULUS {
            quotients[quotient * denominator % MODULUS * DENOMINATORS + denominator - 1] = quotient;
        }
    }
    quotients
}
