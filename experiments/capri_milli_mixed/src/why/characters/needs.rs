//! `why characters needs first|UPDATE DIR...`: which of the answers of a saved model need what the position of `b` knows of the
//! quotient `x = a / b`. One line for the model of each run `DIR` at the update, or at the first saved one whose line in
//! `DIR/train.log` has a fifth of the triples trained on answered, then a count over the runs.
//!
//! The windows are those of [`super::reading`]: `a` and `b` not 0, and the six `c`. A state at `b` is written as its mean, a function of `x`
//! with mean 0, and the rest. What `c` reads of `b`, the keys and values of all blocks, is made of changed states; the states at `b`
//! themselves are always those of the plain pass. The shares of right answers:
//!
//! - `plain`, nothing changed;
//! - `without`, the function of `x` taken out of the states at `b`;
//! - `beside`, the control of the same size: the same function added, in other channels;
//! - `another`, the function at another quotient, `x · 5^13`, in its place, which changes every character; `taken over` is the
//!   share that then answers for that other quotient;
//! - `b alone`, the states at `b` averaged over `a`, so that `b` tells `c` of itself and nothing of `a`;
//! - `a unseen`, those at `a` averaged over `a`, so that `c` knows of `a` only through `b`.
//!
//! `slips` are the shares of the plain wrong answers that take `x` for `x` times a number of an order that divides 2, 3, 4 and 8, which is all that a
//! network that has only characters divisible by that number can mistake; by chance 0.01, 0.02, 0.03 and 0.07.
//!
//! `x at b` and `x at c` are the shares of the variance that the function of `x` has before the last block at `b` and after the second
//! block at `c`, first of all of it, then of what is no function of `a` alone or of `b` alone, where chance gives 95 / 9,025 = 0.0105. At `b` the
//! number `b` itself has most of the variance, at a fixed `c` nothing of the kind is there, so only the second pair can be compared.

use super::passes::{Given, Passes};
use super::reading::{ORDER, SHIFTS, saved_updates, threads};
use crate::Result;
use crate::analysis::{logs, shape_of, weights_of};
use crate::data::inverses;
use crate::model::{P, Shape};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

/// The places of the states that [`super::winners`] looks at, at `b` and at `c`.
const AT_B: usize = 6;
const AT_C: usize = 4;
/// The share of the triples trained on that counts as the first good answers.
const FIRST: f64 = 0.2;
/// The ways to answer: plain, without, beside, another, b alone, a unseen; the last count is of the answers for another quotient.
const WAYS: usize = 6;
/// The orders of the numbers that a slip is a factor of.
const SLIPS: [usize; 4] = [2, 3, 4, 8];

/// A state summed by `a`, by `b` and by `x`, and its squares.
#[derive(Clone)]
struct Sums {
    by: [Vec<Vec<f64>>; 3],
    squares: f64,
}

impl Sums {
    fn new(width: usize) -> Self {
        Sums { by: std::array::from_fn(|_| vec![vec![0.0; width]; P]), squares: 0.0 }
    }

    fn add(&mut self, numbers: [usize; 3], state: &[f32]) {
        self.squares += state.iter().map(|&value| f64::from(value).powi(2)).sum::<f64>();
        for (by, number) in self.by.iter_mut().zip(numbers) {
            by[number].iter_mut().zip(state).for_each(|(sum, &value)| *sum += f64::from(value));
        }
    }

    fn merge(&mut self, other: &Sums) {
        self.squares += other.squares;
        for (into, from) in self.by.iter_mut().flatten().flatten().zip(other.by.iter().flatten().flatten()) {
            *into += from;
        }
    }

    /// The variance, and what the functions of `a`, of `b` and of `x` have of it. Two of the three numbers fix the third and every pair of
    /// them comes once, so that the three parts and the rest are orthogonal.
    fn parts(&self) -> [f64; 4] {
        let quotients = ORDER as f64;
        let width = self.by[0][0].len();
        let mean = |channel: usize| self.by[0][1..].iter().map(|sum| sum[channel]).sum::<f64>() / quotients.powi(2);
        let means: Vec<f64> = (0..width).map(mean).collect();
        let part = |by: &Vec<Vec<f64>>| {
            let square = |sum: &Vec<f64>| {
                sum.iter().zip(&means).map(|(sum, mean)| (sum / quotients - mean).powi(2)).sum::<f64>()
            };
            by[1..].iter().map(square).sum::<f64>() / quotients
        };
        let variance = self.squares / quotients.powi(2) - means.iter().map(|mean| mean * mean).sum::<f64>();
        [variance, part(&self.by[0]), part(&self.by[1]), part(&self.by[2])]
    }
}

/// The share of the function of `x` in all of the variance and in the joint part of it.
fn shares(parts: &[f64; 4]) -> [f64; 2] {
    let [variance, first, second, quotient] = parts;
    [quotient / variance.max(1e-12), quotient / (variance - first - second).max(1e-12)]
}

/// Sums of states, right answers of each way, and the wrong ones of the plain way by the order of [`SLIPS`], then all of them.
type Counts = (Vec<Sums>, [usize; WAYS + 1], [usize; SLIPS.len() + 1]);

/// Whether a wrong answer takes the quotient for its product with a number whose order divides `order`.
fn slipped(answered: usize, quotient: usize, order: usize, logarithms: &[usize]) -> bool {
    answered != 0 && (logarithms[answered] + ORDER - logarithms[quotient]) % (ORDER / order) == 0
}

struct Needs {
    right: [f64; WAYS],
    slips: [f64; SLIPS.len()],
    taken_over: f64,
    at_b: [f64; 2],
    at_c: [f64; 2],
}

/// The mean of states, by the place.
fn mean<'a>(all: impl ExactSizeIterator<Item = &'a Vec<Vec<f32>>>) -> Vec<Vec<f32>> {
    let count = all.len() as f64;
    let mut sums: Vec<Vec<f64>> = Vec::new();
    for states in all {
        if sums.is_empty() {
            sums = states.iter().map(|state| vec![0.0; state.len()]).collect();
        }
        for (sum, &value) in sums.iter_mut().flatten().zip(states.iter().flatten()) {
            *sum += f64::from(value);
        }
    }
    sums.iter().map(|sum| sum.iter().map(|value| (value / count) as f32).collect()).collect()
}

/// `states` with `scale` times the part at each place added, read in the channel that `channel` names.
fn moved(states: &[Vec<f32>], part: &[Vec<f32>], scale: f32, channel: impl Fn(usize) -> usize) -> Vec<Vec<f32>> {
    let add = |(state, part): (&Vec<f32>, &Vec<f32>)| {
        state.iter().enumerate().map(|(i, value)| value + scale * part[channel(i)]).collect()
    };
    states.iter().zip(part).map(add).collect()
}

/// For each quotient, the function of `x` in the states at `b`, `states[a][b]`, by the place; its mean over the quotients is 0.
fn functions_of_quotient(states: &[Vec<Vec<Vec<f32>>>]) -> Vec<Vec<Vec<f32>>> {
    let numerator = |quotient: usize, denominator: usize| quotient * denominator % P;
    let mut functions: Vec<Vec<Vec<f32>>> = (0..P)
        .map(|quotient| {
            // The quotient 0 has no window here and gets those of 1, which nobody reads.
            let quotient = quotient.max(1);
            mean((1..P).map(|denominator| &states[numerator(quotient, denominator)][denominator]))
        })
        .collect();
    let middle = mean(functions[1..].iter());
    functions.iter_mut().for_each(|function| *function = moved(function, &middle, -1.0, |channel| channel));
    functions
}

fn needs(weights: &[f64], shape: Shape) -> Needs {
    let (passes, inverse, logarithms) = (Passes::new(weights, shape), inverses(), logs());
    let turn = (1..P).find(|&number| logarithms[number] == 13).unwrap_or(1);
    let firsts: Vec<(Vec<Vec<f32>>, Given)> = (0..P).map(|number| passes.states(number, &[])).collect();
    let no_first = passes.given(&mean(firsts[1..].iter().map(|(states, _)| states)), 0);
    let at_b = |first: &(Vec<Vec<f32>>, Given)| (0..P).map(|second| passes.states(second, &[&first.1]).0).collect();
    let seconds: Vec<Vec<Vec<Vec<f32>>>> = firsts.iter().map(at_b).collect();
    let functions = functions_of_quotient(&seconds);
    let alone: Vec<Given> =
        (0..P).map(|second| passes.given(&mean(seconds[1..].iter().map(|of_a| &of_a[second])), 1)).collect();
    let next = AtomicUsize::new(1);
    // The sums at `b`, then those at `c` with each shift, and the right answers.
    let empty = || -> Counts { (vec![Sums::new(shape.width); 1 + SHIFTS.len()], [0; WAYS + 1], [0; SLIPS.len() + 1]) };
    let work = || {
        let (mut sums, mut right, mut slips) = empty();
        loop {
            let first = next.fetch_add(1, Ordering::Relaxed);
            if first >= P {
                return (sums, right, slips);
            }
            for second in 1..P {
                let quotient = first * inverse[second] as usize % P;
                let other = quotient * turn % P;
                let (states, own) = (&seconds[first][second], &functions[quotient]);
                let without = moved(states, own, -1.0, |channel| channel);
                let beside = moved(states, own, 1.0, |channel| (channel * 37 + 11) % shape.width);
                let another = moved(&without, &functions[other], 1.0, |channel| channel);
                let of_first = &firsts[first].1;
                let read = |states: &[Vec<f32>]| passes.given(states, 1);
                let (plain, without, beside, another) = (read(states), read(&without), read(&beside), read(&another));
                let ways: [[&Given; 2]; WAYS] = [
                    [of_first, &plain],
                    [of_first, &without],
                    [of_first, &beside],
                    [of_first, &another],
                    [of_first, &alone[second]],
                    [&no_first, &plain],
                ];
                sums[0].add([first, second, quotient], &states[AT_B]);
                for (shift, sums) in SHIFTS.iter().zip(&mut sums[1..]) {
                    for (way, given) in ways.iter().enumerate() {
                        let (third, _) = passes.states(*shift, given);
                        let answer = passes.answer(&third[third.len() - 1]);
                        right[way] += usize::from(answer == (quotient + shift) % P);
                        if way == 0 && answer != (quotient + shift) % P {
                            let answered = (answer + P - shift) % P;
                            let slip = |order: &usize| slipped(answered, quotient, *order, &logarithms);
                            slips.iter_mut().zip(&SLIPS).for_each(|(sum, order)| *sum += usize::from(slip(order)));
                            slips[SLIPS.len()] += 1;
                        }
                        if way == 0 {
                            sums.add([first, second, quotient], &third[AT_C]);
                        }
                        if way == 3 {
                            right[WAYS] += usize::from(answer == (other + shift) % P);
                        }
                    }
                }
            }
        }
    };
    let parts: Vec<_> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads()).map(|_| scope.spawn(work)).collect();
        workers.into_iter().map(|worker| worker.join().unwrap()).collect()
    });
    let (mut sums, mut right, mut slips) = empty();
    for (part, counts, slipped) in &parts {
        slips.iter_mut().zip(slipped).for_each(|(into, from)| *into += from);
        sums.iter_mut().zip(part).for_each(|(into, from)| into.merge(from));
        right.iter_mut().zip(counts).for_each(|(into, from)| *into += from);
    }
    let share = |count: usize| count as f64 / (ORDER * ORDER * SHIFTS.len()) as f64;
    let mut at_c = [0.0; 4];
    for sums in &sums[1..] {
        at_c.iter_mut().zip(sums.parts()).for_each(|(sum, part)| *sum += part);
    }
    Needs {
        slips: std::array::from_fn(|order| slips[order] as f64 / slips[SLIPS.len()].max(1) as f64),
        right: std::array::from_fn(|way| share(right[way])),
        taken_over: share(right[WAYS]),
        at_b: shares(&sums[0].parts()),
        at_c: shares(&at_c),
    }
}

/// The share answered of the triples trained on at an update, by the log of the run.
fn seen(log: &str, update: usize) -> Option<f64> {
    let update = update.to_string();
    let line = log.lines().find(|line| line.split_whitespace().next() == Some(&update))?;
    let words: Vec<&str> = line.split_whitespace().collect();
    words.get(words.iter().position(|&word| word == "seen")? + 3)?.parse().ok()
}

pub(super) fn print(args: &[String]) -> Result<()> {
    let [when, folders @ ..] = args else { return Err("usage: why characters needs first|UPDATE DIR...".into()) };
    println!(
        "run update: plain; kept of it without, beside, another (taken over), b alone, a unseen; x at b, at c, of all and of the joint variance; slips of order 2, 3, 4, 8"
    );
    let (mut kept, mut kept_alone) = (Vec::new(), Vec::new());
    for folder in folders {
        let folder = Path::new(folder);
        let log = std::fs::read_to_string(folder.join("train.log")).unwrap_or_default();
        let update = if when == "first" {
            let good = |&update: &usize| seen(&log, update).is_some_and(|seen| seen >= FIRST);
            saved_updates(folder)?.into_iter().find(good)
        } else {
            Some(when.parse()?)
        };
        let Some(update) = update else {
            println!("  {}: none", folder.display());
            continue;
        };
        let (shape, _) = shape_of(folder)?;
        let found = needs(&weights_of(folder, update, shape)?, shape);
        let plain = found.right[0];
        let of_plain = |way: usize| found.right[way] / plain.max(1e-9);
        println!(
            "  {} {update}: {plain:.3}; {:.3} {:.3} {:.3} ({:.3}) {:.3} {:.3}; {:.4} {:.4}, {:.4} {:.4}; {:.2?}",
            folder.file_name().unwrap_or_default().to_string_lossy(),
            of_plain(1),
            of_plain(2),
            of_plain(3),
            found.taken_over / plain.max(1e-9),
            of_plain(4),
            of_plain(5),
            found.at_b[0],
            found.at_c[0],
            found.at_b[1],
            found.at_c[1],
            found.slips
        );
        kept.push(of_plain(1));
        kept_alone.push(of_plain(4));
    }
    for (name, kept) in [("without x at b", &kept), ("with b alone", &kept_alone)] {
        let count = |test: &dyn Fn(f64) -> bool| kept.iter().filter(|&&share| test(share)).count();
        println!(
            "{name}, of {} runs: {} keep 0.95 or more, {} from 0.5 to 0.95, {} less than half",
            kept.len(),
            count(&|share| share >= 0.95),
            count(&|share| (0.5..0.95).contains(&share)),
            count(&|share| share < 0.5)
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A state made of known functions of `a`, of `b`, of `x` and of `a · b` has the shares that it was given.
    #[test]
    fn the_parts_of_a_state_are_told_apart() {
        let (logarithms, inverse) = (logs(), inverses());
        let wave = |place: usize| (std::f64::consts::TAU * place as f64 / ORDER as f64).cos() * 2f64.sqrt();
        let mut sums = Sums::new(1);
        for first in 1..P {
            for second in 1..P {
                let quotient = first * inverse[second] as usize % P;
                let (one, other) = (logarithms[first], logarithms[second]);
                let value =
                    5.0 + 3.0 * wave(one) + 2.0 * wave(other) + wave(7 * logarithms[quotient]) + wave(one + other);
                sums.add([first, second, quotient], &[value as f32]);
            }
        }
        let parts = sums.parts();
        for (part, wanted) in parts.iter().zip([15.0, 9.0, 4.0, 1.0]) {
            assert!((part - wanted).abs() < 1e-4, "{parts:?}");
        }
        assert!((shares(&parts)[1] - 0.5).abs() < 1e-4);
    }

    #[test]
    fn slips_by_the_order_of_the_factor() {
        let logarithms = logs();
        // 96 = -1 has order 2, 22 = 5^24 or 5^72 order 4, 35 and 61 order 3.
        assert_eq!((22 * 22 % P, 35 * 35 * 35 % P), (96, 1));
        let orders = |factor: usize| SLIPS.map(|order| slipped(7 * factor % P, 7, order, &logarithms));
        assert_eq!(orders(96), [true, false, true, true]);
        assert_eq!((orders(22), orders(35)), ([false, false, true, true], [false, true, false, false]));
        assert_eq!((orders(5), slipped(0, 7, 2, &logarithms)), ([false; 4], false));
    }

    /// The function of `x` in states that are one plus a function of `b` is found, and nothing of it is left when it is taken out.
    #[test]
    fn the_function_of_the_quotient_is_taken_out() {
        let inverse = inverses();
        let value = |quotient: usize| if quotient < 40 { 1.0 } else { -0.5 };
        let states: Vec<Vec<Vec<Vec<f32>>>> = (0..P)
            .map(|first| {
                (0..P)
                    .map(|second| vec![vec![value(first * inverse[second] as usize % P) + second as f32, 1.0]])
                    .collect()
            })
            .collect();
        let functions = functions_of_quotient(&states);
        assert!((functions[3][0][0] - functions[80][0][0] - 1.5).abs() < 1e-4 && functions[3][0][1].abs() < 1e-6);
        let bare: Vec<Vec<Vec<Vec<f32>>>> = (0..P)
            .map(|first| {
                let of = |second: usize| &functions[(first * inverse[second] as usize % P).max(1)];
                (0..P).map(|second| moved(&states[first][second], of(second), -1.0, |channel| channel)).collect()
            })
            .collect();
        let left = functions_of_quotient(&bare);
        assert!(left[1..].iter().flatten().flatten().all(|value| value.abs() < 1e-4));
    }
}
