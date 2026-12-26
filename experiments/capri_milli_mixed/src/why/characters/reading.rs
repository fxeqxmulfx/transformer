//! `why characters read OUT.jsonl DIR [UPDATE...]`: one line of JSON for each of the updates that the run of
//! `DIR` was saved at, all of them if none is given, appended to `OUT.jsonl`. It takes the
//! residual stream after the table and after each write of each block over the 9,216 windows `(a, b)` of two numbers that are
//! not 0, at the position of `b` (`states`) and at that of `c` (`at_c`), and gives of each state
//!
//! - `variance`, its variance summed over the channels, and `quotient`, the share of it that is a function of
//!   `x = a / b`. A state that has nothing to do with `x` gives 95 / 9,215 = 0.0103 by chance. The windows with
//!   `a = 0` are out, as a network that only knows `0 / b = 0` has a state of its own for them, which is a
//!   function of `x` too;
//! - `characters`, the shares of the power of that function in the characters 1 to 48 of the group of the 96
//!   numbers that are not 0, each with its mirror `96 − k`; they add up to 1;
//! - `waves`, those of the same function in the additive waves 1 to 48, each with `97 − k`, with its mean in the
//!   place of its value at `x = 0`.
//!
//! At `c` the function is one of `x` and `c`: it is read at six `c`, each as above, their powers and variances added up.
//! `table` gives the same two spectra of the 97 normalized rows of the table, as functions of the number, and `common`, the
//! share of the power of the 96 rows of the numbers that are not 0 that lies in their mean, which no character has; and
//! `log` what `DIR/train.log` says of the update, if there is one: the loss of the last 250 updates, `train`, and the
//! shares answered of the triples trained on, `seen`, of the other held-out ones, `held`, and of the hidden pairs, `pairs`.

use super::passes::Passes;
use crate::Result;
use crate::analysis::{logs, shape_of, weights_of};
use crate::data::inverses;
use crate::model::{self, P, Shape};
use serde_json::{Value, json};
use std::f64::consts::TAU;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

/// The frequencies of either basis, each with its mirror.
pub(super) const FREQUENCIES: usize = 48;
/// The order of the multiplicative group.
pub(super) const ORDER: usize = P - 1;

/// The threads that a job may use, as its `RAYON_NUM_THREADS` says, else 6.
pub(super) fn threads() -> usize {
    std::env::var("RAYON_NUM_THREADS").ok().and_then(|count| count.parse().ok()).unwrap_or(6)
}

/// The power of `function`, given on the numbers `0..P`, over the `numbers` at each frequency 1 to 48 of the
/// `period`, each with its mirror: the mean over the numbers of the square of that part, summed over the
/// channels. `place` puts a number on the circle of `period` places, one number a place.
fn powers(function: &[Vec<f64>], numbers: &[usize], place: impl Fn(usize) -> usize, period: usize) -> Vec<f64> {
    let channels = function[0].len();
    let count = numbers.len() as f64;
    (1..=FREQUENCIES)
        .map(|frequency| {
            let (mut cosine_sums, mut sine_sums) = (vec![0.0; channels], vec![0.0; channels]);
            for &number in numbers {
                let (sine, cosine) = (TAU * (frequency * place(number) % period) as f64 / period as f64).sin_cos();
                for (channel, value) in function[number].iter().enumerate() {
                    cosine_sums[channel] += value * cosine;
                    sine_sums[channel] += value * sine;
                }
            }
            let square: f64 = cosine_sums.iter().chain(&sine_sums).map(|sum| (sum / count).powi(2)).sum();
            if 2 * frequency == period { square } else { 2.0 * square }
        })
        .collect()
}

/// The powers of a function of the numbers at each character 1 to 48, over the numbers that are not 0.
pub(super) fn character_powers(function: &[Vec<f64>], logarithms: &[usize]) -> Vec<f64> {
    powers(function, &(1..P).collect::<Vec<_>>(), |number| logarithms[number], ORDER)
}

/// The powers of a function of the numbers at each additive wave 1 to 48.
pub(super) fn wave_powers(function: &[Vec<f64>]) -> Vec<f64> {
    powers(function, &(0..P).collect::<Vec<_>>(), |number| number, P)
}

fn shares(powers: &[f64]) -> Vec<f64> {
    let total: f64 = powers.iter().sum();
    powers.iter().map(|power| if total > 0.0 { power / total } else { 0.0 }).collect()
}

/// The share of the rows' power, over the numbers that are not 0, that lies in their mean.
fn common(rows: &[Vec<f64>]) -> f64 {
    let rows = &rows[1..];
    let power: f64 = rows.iter().flatten().map(|value| value * value).sum::<f64>() / rows.len() as f64;
    let mean = |channel: usize| rows.iter().map(|row| row[channel]).sum::<f64>() / rows.len() as f64;
    (0..rows[0].len()).map(|channel| mean(channel).powi(2)).sum::<f64>() / power
}

/// Five digits, for a file of tens of thousands of numbers.
fn rounded(values: &[f64]) -> Vec<f64> {
    values.iter().map(|value| (value * 1e5).round() / 1e5).collect()
}

/// The numbers `c` that the windows read at the position of `c` end with, six of the 97, drawn once for good.
pub(super) const SHIFTS: [usize; 6] = [5, 22, 38, 61, 74, 93];

/// One state over the windows with `a ≠ 0` and one `c`: its mean at each quotient, and at the quotient 0 the mean of
/// those means; its variance, and the part of it that is a function of the quotient.
pub(super) struct State {
    pub(super) of_quotient: Vec<Vec<f64>>,
    pub(super) variance: f64,
    pub(super) between: f64,
}

/// Sums of a state over windows: by quotient and channel, of the values and of their squares.
#[derive(Clone)]
struct Sums {
    by_quotient: Vec<Vec<f64>>,
    squares: f64,
}

impl Sums {
    fn add(&mut self, quotient: usize, state: &[f32]) {
        self.squares += state.iter().map(|&value| f64::from(value).powi(2)).sum::<f64>();
        self.by_quotient[quotient].iter_mut().zip(state).for_each(|(sum, &value)| *sum += f64::from(value));
    }

    fn merge(&mut self, other: &Sums) {
        self.squares += other.squares;
        for (into, from) in self.by_quotient.iter_mut().zip(&other.by_quotient) {
            into.iter_mut().zip(from).for_each(|(into, from)| *into += from);
        }
    }
}

impl State {
    /// Every quotient has 96 windows.
    fn new(sums: &Sums) -> Self {
        let (windows, quotients) = ((ORDER * ORDER) as f64, ORDER as f64);
        let mut of_quotient: Vec<Vec<f64>> =
            sums.by_quotient.iter().map(|sum| sum.iter().map(|value| value / quotients).collect()).collect();
        let (mut between, mut mean_square) = (0.0, 0.0);
        for channel in 0..of_quotient[0].len() {
            let mean = of_quotient[1..].iter().map(|values| values[channel]).sum::<f64>() / quotients;
            mean_square += mean * mean;
            between += of_quotient[1..].iter().map(|values| (values[channel] - mean).powi(2)).sum::<f64>() / quotients;
            of_quotient[0][channel] = mean;
        }
        State { of_quotient, variance: sums.squares / windows - mean_square, between }
    }
}

/// The states of all windows of two numbers that are not 0: at the position of `b`, by the place in the stream (after
/// the table and after each write), and at the position of `c`, by the place and then by the one of [`SHIFTS`].
pub(super) fn states(weights: &[f64], shape: Shape) -> (Vec<State>, Vec<Vec<State>>) {
    let (inverse, next, passes) = (inverses(), AtomicUsize::new(1), Passes::new(weights, shape));
    let places = 2 * shape.layers + 1;
    // The position of `b`, then that of `c` with each shift.
    let empty =
        || vec![Sums { by_quotient: vec![vec![0.0; shape.width]; P], squares: 0.0 }; places * (1 + SHIFTS.len())];
    let parts: Vec<Vec<Sums>> = std::thread::scope(|scope| {
        let work = || {
            let mut sums = empty();
            loop {
                let numerator = next.fetch_add(1, Ordering::Relaxed);
                if numerator >= P {
                    return sums;
                }
                let (_, of_first) = passes.states(numerator, &[]);
                for denominator in 1..P {
                    let quotient = numerator * inverse[denominator] as usize % P;
                    let (second, of_second) = passes.states(denominator, &[&of_first]);
                    let thirds = SHIFTS.iter().map(|&shift| passes.states(shift, &[&of_first, &of_second]).0);
                    for (states, sums) in std::iter::once(second).chain(thirds).zip(sums.chunks_mut(places)) {
                        states.iter().zip(sums).for_each(|(state, sums)| sums.add(quotient, state));
                    }
                }
            }
        };
        let workers: Vec<_> = (0..threads()).map(|_| scope.spawn(work)).collect();
        workers.into_iter().map(|worker| worker.join().unwrap()).collect()
    });
    let mut total = empty();
    for part in &parts {
        total.iter_mut().zip(part).for_each(|(into, from)| into.merge(from));
    }
    let mut all: Vec<State> = total.iter().map(State::new).collect();
    let mut at_shifts = all.split_off(places);
    let mut by_place: Vec<Vec<State>> = (0..places).map(|_| Vec::new()).collect();
    for (at, state) in at_shifts.drain(..).enumerate() {
        by_place[at % places].push(state);
    }
    (all, by_place)
}

/// The shares of the power of functions of the numbers, taken together, in the characters and in the waves.
pub(super) fn spectra(functions: &[&[Vec<f64>]], logarithms: &[usize]) -> (Vec<f64>, Vec<f64>) {
    let together = |powers: &dyn Fn(&[Vec<f64>]) -> Vec<f64>| {
        let mut sum = vec![0.0; FREQUENCIES];
        functions
            .iter()
            .for_each(|function| sum.iter_mut().zip(powers(function)).for_each(|(sum, power)| *sum += power));
        shares(&sum)
    };
    (together(&|function| character_powers(function, logarithms)), together(&wave_powers))
}

/// The line of a state, or of the states of one place with each shift.
fn line(states: &[&State], logarithms: &[usize]) -> Value {
    let functions: Vec<&[Vec<f64>]> = states.iter().map(|state| &state.of_quotient[..]).collect();
    let (characters, waves) = spectra(&functions, logarithms);
    let variance: f64 = states.iter().map(|state| state.variance).sum();
    let quotient = if variance > 1e-9 { states.iter().map(|state| state.between).sum::<f64>() / variance } else { 0.0 };
    json!({ "variance": variance / states.len() as f64, "quotient": quotient,
        "characters": rounded(&characters), "waves": rounded(&waves) })
}

/// The updates that the run of `folder` was saved at, in their order.
pub(super) fn saved_updates(folder: &Path) -> Result<Vec<usize>> {
    let mut updates = Vec::new();
    for entry in std::fs::read_dir(folder)? {
        let name = entry?.file_name().to_string_lossy().into_owned();
        if let Some(update) = name.strip_prefix("weights-").and_then(|rest| rest.strip_suffix(".f32")) {
            updates.push(update.parse()?);
        }
    }
    updates.sort_unstable();
    Ok(updates)
}

/// What the log of a run says of an update, `null` if it has no line for it.
fn logged(log: &str, update: usize) -> Value {
    let update = update.to_string();
    let Some(line) = log.lines().find(|line| line.split_whitespace().next() == Some(&update)) else {
        return Value::Null;
    };
    let words: Vec<&str> = line.split_whitespace().collect();
    let after = |name: &str, places: usize| -> Option<f64> {
        words.get(words.iter().position(|word| *word == name)? + places)?.parse().ok()
    };
    json!({ "train": after("train", 1), "seen": after("seen", 3), "held": after("held-out", 3), "pairs": after("pairs", 3) })
}

pub(super) fn read(args: &[String]) -> Result<()> {
    let [out, folder, updates @ ..] = args else {
        return Err("usage: why characters read OUT.jsonl DIR [UPDATE...]".into());
    };
    let folder = Path::new(folder);
    let name = folder.file_name().ok_or("why characters read: DIR has no name")?.to_string_lossy();
    let updates = if updates.is_empty() {
        saved_updates(folder)?
    } else {
        updates.iter().map(|update| update.parse()).collect::<std::result::Result<Vec<usize>, _>>()?
    };
    let (shape, seed) = shape_of(folder)?;
    let log = std::fs::read_to_string(folder.join("train.log")).unwrap_or_default();
    let logarithms = logs();
    for update in updates {
        let weights = weights_of(folder, update, shape)?;
        let rows = model::rows(&weights, shape);
        let (characters, waves) = spectra(&[&rows], &logarithms);
        let (at_b, at_c) = states(&weights, shape);
        let at_b: Vec<Value> = at_b.iter().map(|state| line(&[state], &logarithms)).collect();
        let at_c: Vec<Value> =
            at_c.iter().map(|states| line(&states.iter().collect::<Vec<_>>(), &logarithms)).collect();
        let line = json!({ "run": name, "seed": seed, "update": update, "log": logged(&log, update), "states": at_b, "at_c": at_c,
            "table": { "characters": rounded(&characters), "waves": rounded(&waves), "common": common(&rows) } });
        // One write of a whole line, so that several readers may append to one file.
        std::fs::OpenOptions::new().create(true).append(true).open(out)?.write_all(format!("{line}\n").as_bytes())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A character alone has all of its power in itself, a wave spreads it evenly over the characters that are
    /// not even or over the even ones, and the powers add up to the variance over the numbers.
    #[test]
    fn spectra_of_functions_with_known_ones() {
        let logarithms = logs();
        let angle =
            |frequency: usize, place: usize, period: usize| TAU * (frequency * place % period) as f64 / period as f64;
        let character: Vec<Vec<f64>> = (0..P)
            .map(|number| vec![if number == 0 { 0.0 } else { angle(7, logarithms[number], ORDER).cos() }])
            .collect();
        let (characters, _) = spectra(&[&character], &logarithms);
        assert!((characters[6] - 1.0).abs() < 1e-12);
        let wave: Vec<Vec<f64>> = (0..P).map(|number| vec![angle(5, number, P).cos()]).collect();
        let (characters, waves) = spectra(&[&wave], &logarithms);
        assert!((waves[4] - 1.0).abs() < 1e-12);
        // The cosine is even: characters 2, 4, ... 46 share it evenly, and 48, which is real, takes half as much.
        assert!((characters[1] - 2.0 / 47.0).abs() < 1e-3 && characters[0] < 1e-12, "{characters:?}");
        assert!((characters[47] - 1.0 / 47.0).abs() < 1e-3);
        assert!((common(&vec![vec![3.0, 4.0]; P]) - 1.0).abs() < 1e-12 && common(&character) < 1e-12);
        let powers: f64 = wave_powers(&wave).iter().sum();
        assert!((powers - 0.5).abs() < 1e-12);
    }

    /// The states of `model::trace` averaged by hand at one quotient, at both positions, and a table's row at the first
    /// state, which has nothing to do with the quotient.
    #[test]
    fn states_are_the_means_over_the_windows_of_a_quotient() {
        let shape = Shape::new(32, 2, 32, 2);
        let weights: Vec<f64> = crate::data::initial(3, shape).iter().map(|&weight| f64::from(weight)).collect();
        let (at_b, at_c) = states(&weights, shape);
        let quotient = 5;
        let mut means = vec![vec![0.0; shape.width]; 2];
        for denominator in 1..P {
            let numerator = quotient * denominator % P;
            let trace = model::trace(&weights, shape, &[numerator as u32, denominator as u32, SHIFTS[4] as u32]);
            for (mean, state) in means.iter_mut().zip(&trace.states[3][1..]) {
                mean.iter_mut().zip(state).for_each(|(sum, value)| *sum += value / ORDER as f64);
            }
        }
        for (mean, state) in means.iter().zip([&at_b[3], &at_c[3][4]]) {
            assert!(mean.iter().zip(&state.of_quotient[quotient]).all(|(mean, value)| (mean - value).abs() < 1e-5));
        }
        assert!(at_b[0].between / at_b[0].variance < 1e-6);
        let share = at_b[4].between / at_b[4].variance;
        assert!(share > 0.0 && share < 0.05);
    }
}
