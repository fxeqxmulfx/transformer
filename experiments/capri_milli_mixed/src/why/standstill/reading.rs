//! What a model knows of `x = a / b`: at `c` by the lift of the answer, split over the characters of `x`,
//! and at `b` by the part of the state that is a function of `x`.
//!
//! The lift is the mean score of the answer less its mean score had `x` been any other nonzero residue, over the
//! triples of `a ≠ 0`. Of `D(x, d)`, the mean score of the candidate `c + d` over `c` and `b`, it is the mean of the
//! diagonal less the mean of all entries, so it is the sum over the characters `χ` of `x` of
//! `lift(χ) = mean over x and d of D(x, d) χ̄(x) χ(d)`. While the softmax is near what `c` alone gives, the loss falls by the lift to
//! first order: every other function of the scores that `x` enters has mean 0 at the answer.

use super::{Result, spread};
use crate::analysis::logs;
use crate::data::{Divide, inverses};
use crate::model::{P, Shape, rows, scores, trace};
use crate::recipe::Recipe;
use serde_json::{Value, json};
use std::f64::consts::TAU;

/// The order of the group of the nonzero residues.
pub const ORDER: usize = P - 1;
/// The characters up to complex conjugation, but for the constant one: of orders `ORDER / gcd(ORDER, index)`.
pub const PAIRS: usize = ORDER / 2;
/// Windows of a forward pass.
const WINDOWS: usize = 4096;

/// The cosines and the sines of `ORDER` equal parts of a turn.
struct Turns {
    cosine: Vec<f64>,
    sine: Vec<f64>,
}

impl Turns {
    fn new() -> Self {
        let angle = |part: usize| TAU * part as f64 / ORDER as f64;
        Self {
            cosine: (0..ORDER).map(|part| angle(part).cos()).collect(),
            sine: (0..ORDER).map(|part| angle(part).sin()).collect(),
        }
    }

    /// `mean over n of values[n] exp(−2πi · index · n / ORDER)`.
    fn coefficient(&self, values: impl Iterator<Item = f64>, index: usize) -> (f64, f64) {
        let (mut real, mut imaginary) = (0.0, 0.0);
        for (n, value) in values.enumerate() {
            let part = index * n % ORDER;
            real += value * self.cosine[part];
            imaginary -= value * self.sine[part];
        }
        (real / ORDER as f64, imaginary / ORDER as f64)
    }
}

/// The lift of the answer and its parts.
pub struct Lift {
    /// Of `x ≠ 0`, the sum of `characters`.
    pub total: f64,
    /// Of each pair of characters `χ, χ̄` of index 1 to 48, the pair's sum; 48 is its own conjugate.
    pub characters: Vec<f64>,
    /// The root mean square over the pairs `χ ≠ ψ` of what `lift` gives with `χ̄(x) ψ(d)`, of a pair of characters: what
    /// chance gives an entry of `characters`.
    pub chance: f64,
}

impl Lift {
    /// The lift of a score `distance(x, d)` of the candidate `c + d` at the quotient `x`, a mean over `c`.
    pub fn of(distance: &[f64]) -> Self {
        let (log, turns) = (logs(), Turns::new());
        let mut power = [0usize; ORDER];
        (1..P).for_each(|value| power[log[value]] = value);
        // The coefficients of each `x` along `d`, then along `x`.
        let rows: Vec<Vec<(f64, f64)>> = (0..ORDER)
            .map(|n| {
                let row = |m: usize| distance[power[n] * P + power[m]];
                (0..ORDER).map(|index| turns.coefficient((0..ORDER).map(row), index)).collect()
            })
            .collect();
        // Of `χ̄(x) ψ(d)`, `x`'s character of index `one` and `d`'s of `other`: the conjugate of `d`'s coefficient
        // times `χ̄(x)`, meaned.
        let entry = |one: usize, other: usize| {
            let (mut real, mut imaginary) = (0.0, 0.0);
            for (n, row) in rows.iter().enumerate() {
                let (cosine, sine) = (turns.cosine[one * n % ORDER], turns.sine[one * n % ORDER]);
                let (re, im) = (row[other].0, -row[other].1);
                real += re * cosine + im * sine;
                imaginary += im * cosine - re * sine;
            }
            // `coefficient` took the mean over `d`.
            (real / ORDER as f64, imaginary / ORDER as f64)
        };
        let both = |index: usize| if index == PAIRS { 1.0 } else { 2.0 };
        let characters: Vec<f64> = (1..=PAIRS).map(|index| both(index) * entry(index, index).0).collect();
        let (mut squares, mut count) = (0.0, 0);
        for one in 1..PAIRS {
            for other in (1..ORDER).filter(|&other| other != one && other != ORDER - one) {
                squares += (2.0 * entry(one, other).0).powi(2);
                count += 1;
            }
        }
        Self { total: characters.iter().sum(), characters, chance: (squares / count as f64).sqrt() }
    }

    pub fn value(&self) -> Value {
        json!({"lift": self.total, "chance": self.chance, "characters": self.characters})
    }
}

/// Which triples `a, b, c` a run trains on, by their index in the table.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Seen,
    /// Held out, of a pair `(x, c)` that is trained on.
    Held,
    /// Of a hidden pair.
    Hidden,
}

/// The kinds of the triples of a run.
pub fn kinds(data: &Divide) -> Vec<Kind> {
    let mut kinds = vec![Kind::Held; P * ORDER * P];
    let at = |row: &[u32; 4]| ((row[0] as usize * ORDER + row[1] as usize) - 1) * P + row[2] as usize;
    data.seen.iter().for_each(|row| kinds[at(row)] = Kind::Seen);
    data.hidden.iter().for_each(|row| kinds[at(row)] = Kind::Hidden);
    kinds
}

/// What the scores of a model are over the table, each score less the mean over the candidates.
pub struct Survey {
    /// The mean over `b` and `c` of the score of the candidate `c + d` at the quotient `x`, `P × P`, less what `a` and `b` give by
    /// themselves, of all triples, of those trained on and of the held-out ones of the same pairs. Of `x = 0` it is 0.
    pub distance: [Vec<f64>; 3],
    /// The scores' means over `b`, over `a ≠ 0` and over both, by `(a, c, q)`, `(b, c, q)` and `(c, q)`.
    pub by_numerator: Vec<f64>,
    pub by_denominator: Vec<f64>,
    pub by_shift: Vec<f64>,
    /// The mean square of the scores of `a ≠ 0`, and of its parts: that of `c` alone, what `a` and what `b` adds to it by itself,
    /// and what depends on `a` and `b` jointly.
    pub all: f64,
    pub parts: [f64; 4],
    /// Of `x = 0`, the mean score of the answer `c` less its mean score at the other `x`.
    pub zero: f64,
}

impl Survey {
    /// Of the model of `recipe`, over the whole table.
    pub fn of(recipe: &mut Recipe, kinds: &[Kind], threads: usize) -> Result<Self> {
        let triples = P * ORDER * P;
        let mut scores = Vec::with_capacity(triples * P);
        for start in (0..triples).step_by(WINDOWS) {
            let end = triples.min(start + WINDOWS);
            let windows: Vec<[u32; 3]> = (start..end).map(|at| triple(at).map(|token| token as u32)).collect();
            scores.extend_from_slice(&recipe.last_logits(&windows)?);
        }
        Ok(Self::new(&scores, &(0..P).collect::<Vec<_>>(), kinds, threads))
    }

    /// Of the model of `weights` in binary64, on the processor, over the shifts `c` of `shifts` alone.
    pub fn slowly(weights: &[f32], shape: Shape, shifts: &[usize], kinds: &[Kind], threads: usize) -> Self {
        let weights: Vec<f64> = weights.iter().map(|&weight| f64::from(weight)).collect();
        let rows = rows(&weights, shape);
        let of_numerator: Vec<Vec<f32>> = spread(P, threads, |a| {
            let windows = (1..P).flat_map(|b| shifts.iter().map(move |&c| [a as u32, b as u32, c as u32]));
            let last = |window: [u32; 3]| scores(&rows, &trace(&weights, shape, &window).states[2 * shape.layers][2]);
            windows.flat_map(|window| last(window).into_iter().map(|score| score as f32)).collect()
        });
        Self::new(&of_numerator.concat(), shifts, kinds, threads)
    }

    /// Of `scores(a, b, c, q)`, `b` from 1 and `c` in the order of `shifts`.
    pub fn new(scores: &[f32], shifts: &[usize], kinds: &[Kind], threads: usize) -> Self {
        let count = shifts.len();
        let inverse = inverses();
        // The scores of `(a, b)`, by `c` and `q`, and the mean over the candidates of each row.
        let of_pair = |a: usize, b: usize| &scores[(a * ORDER + b - 1) * count * P..][..count * P];
        let row_means: Vec<Vec<f64>> = spread(P, threads, |a| {
            let mean = |row: &[f32]| row.iter().map(|&score| f64::from(score)).sum::<f64>() / P as f64;
            (1..P).flat_map(|b| of_pair(a, b).chunks(P).map(mean)).collect()
        });
        let add = |sums: &mut [f64], a: usize, b: usize| {
            for ((sums, row), mean) in
                sums.chunks_mut(P).zip(of_pair(a, b).chunks(P)).zip(&row_means[a][(b - 1) * count..])
            {
                sums.iter_mut().zip(row).for_each(|(sum, &score)| *sum += f64::from(score) - mean);
            }
        };
        let meaned = |mut sums: Vec<f64>| {
            sums.iter_mut().for_each(|sum| *sum /= ORDER as f64);
            sums
        };
        let by_numerator = spread(P, threads, |a| {
            let mut sums = vec![0.0; count * P];
            (1..P).for_each(|b| add(&mut sums, a, b));
            meaned(sums)
        });
        let by_denominator = spread(ORDER, threads, |b| {
            let mut sums = vec![0.0; count * P];
            (1..P).for_each(|a| add(&mut sums, a, b + 1));
            meaned(sums)
        });
        let by_shift: Vec<f64> =
            (0..count * P).map(|at| by_denominator.iter().map(|means| means[at]).sum::<f64>() / ORDER as f64).collect();
        // Of each numerator, the sums of squares and the sums by `x` and `d` of each kind of triples, with their counts.
        let rest = spread(P, threads, |a| {
            let (mut all, mut joint) = (0.0, 0.0);
            let mut sums = vec![[0.0f64; 3]; P * P];
            let mut counts = vec![[0usize; 3]; P];
            for b in (1..P).filter(|_| a > 0) {
                let x = a * inverse[b] as usize % P;
                for (at, &c) in shifts.iter().enumerate() {
                    let kind = match kinds[(a * ORDER + b - 1) * P + c] {
                        Kind::Seen => Some(1),
                        Kind::Held => Some(2),
                        Kind::Hidden => None,
                    };
                    counts[x][0] += 1;
                    kind.iter().for_each(|&kind| counts[x][kind] += 1);
                    let (row, mean) = (&of_pair(a, b)[at * P..][..P], row_means[a][(b - 1) * count + at]);
                    for q in 0..P {
                        let score = f64::from(row[q]) - mean;
                        let place = at * P + q;
                        let value = score - by_numerator[a][place] - by_denominator[b - 1][place] + by_shift[place];
                        all += score * score;
                        joint += value * value;
                        let to = &mut sums[x * P + (q + P - c) % P];
                        to[0] += value;
                        kind.iter().for_each(|&kind| to[kind] += value);
                    }
                }
            }
            (all, joint, sums, counts)
        });
        let distance = [0, 1, 2].map(|kind| {
            let one = |at: usize| {
                let taken: usize = rest.iter().map(|(_, _, _, counts)| counts[at / P][kind]).sum();
                rest.iter().map(|(_, _, sums, _)| sums[at][kind]).sum::<f64>() / taken.max(1) as f64
            };
            (0..P * P).map(one).collect()
        });
        let scores = (count * P) as f64;
        let square = |values: &[f64]| values.iter().map(|value| value * value).sum::<f64>() / scores;
        let shift = square(&by_shift);
        let of_means = |means: &[Vec<f64>]| means.iter().map(|means| square(means)).sum::<f64>() / ORDER as f64 - shift;
        let of_all = |sum: f64| sum / (scores * (ORDER * ORDER) as f64);
        let parts = [
            shift,
            of_means(&by_numerator[1..]),
            of_means(&by_denominator),
            of_all(rest.iter().map(|one| one.1).sum()),
        ];
        let at_answer =
            |means: &[f64]| shifts.iter().enumerate().map(|(at, &c)| means[at * P + c]).sum::<f64>() / count as f64;
        Self {
            distance,
            zero: at_answer(&by_numerator[0]) - at_answer(&by_shift),
            by_numerator: by_numerator.concat(),
            by_denominator: by_denominator.concat(),
            by_shift,
            all: of_all(rest.iter().map(|one| one.0).sum()),
            parts,
        }
    }

    pub fn value(&self) -> Value {
        let [all, seen, held] = [0, 1, 2].map(|kind| Lift::of(&self.distance[kind]).value());
        let [shift, numerator, denominator, joint] = self.parts;
        json!({"all": all, "seen": seen, "held": held, "zero": self.zero,
            "squares": {"all": self.all, "shift": shift, "numerator": numerator, "denominator": denominator, "joint": joint}})
    }
}

/// The triple `a, b, c` of index `at` of the table.
pub fn triple(at: usize) -> [usize; 3] {
    [at / P / ORDER, at / P % ORDER + 1, at % P]
}

/// The state at `b` after a write, of `a ≠ 0`, as mean squares over the pairs `(a, b)` summed over the channels.
struct Operands {
    /// Of the state.
    all: f64,
    /// Of what is no sum of a function of `a` and one of `b`.
    joint: f64,
    /// Of the part of it that is a function of `x`, by the pairs of characters of `x`.
    characters: Vec<f64>,
}

impl Operands {
    /// Of the `channels` numbers of each pair, the pairs by `log a`, then by `log b`.
    fn of(states: &[f64], channels: usize) -> Self {
        let turns = Turns::new();
        let state = |a: usize, b: usize, channel: usize| states[(a * ORDER + b) * channels + channel];
        let mut out = Self { all: 0.0, joint: 0.0, characters: vec![0.0; PAIRS] };
        let mean = |value: &dyn Fn(usize) -> f64| (0..ORDER).map(value).sum::<f64>() / ORDER as f64;
        for channel in 0..channels {
            let by_numerator: Vec<f64> = (0..ORDER).map(|a| mean(&|b| state(a, b, channel))).collect();
            let by_denominator: Vec<f64> = (0..ORDER).map(|b| mean(&|a| state(a, b, channel))).collect();
            let by_quotient: Vec<f64> = (0..ORDER).map(|x| mean(&|b| state((x + b) % ORDER, b, channel))).collect();
            let square = |values: &[f64]| mean(&|at| values[at] * values[at]);
            let all = mean(&|a| mean(&|b| state(a, b, channel).powi(2)));
            let level = mean(&|a| by_numerator[a]);
            out.all += all;
            out.joint += all - square(&by_numerator) - square(&by_denominator) + level * level;
            for (at, power) in out.characters.iter_mut().enumerate() {
                let (real, imaginary) = turns.coefficient(by_quotient.iter().copied(), at + 1);
                let both = if at + 1 == PAIRS { 1.0 } else { 2.0 };
                *power += both * (real * real + imaginary * imaginary);
            }
        }
        out
    }

    /// `characters` in units of what chance gives: the joint part spread evenly over the `95²` pairs of characters of `a` and
    /// of `b`.
    fn value(&self) -> Value {
        let even = self.joint / ((ORDER - 1) * (ORDER - 1)) as f64;
        let times = |(at, power): (usize, &f64)| power / (even * if at + 1 == PAIRS { 1.0 } else { 2.0 });
        json!({"joint": self.joint / self.all, "quotient": self.characters.iter().sum::<f64>() / self.all,
            "times_chance": self.characters.iter().enumerate().map(times).collect::<Vec<_>>()})
    }
}

/// The state at `b` after the table and each write, or with a `shift` that at `c = shift`.
fn operands(weights: &[f32], shape: Shape, shift: Option<u32>, threads: usize) -> Vec<Operands> {
    let weights: Vec<f64> = weights.iter().map(|&weight| f64::from(weight)).collect();
    let log = logs();
    let mut power = [0usize; ORDER];
    (1..P).for_each(|value| power[log[value]] = value);
    let writes = 2 * shape.layers + 1;
    let of_numerator: Vec<Vec<Vec<f64>>> = spread(ORDER, threads, |a| {
        let mut out = vec![Vec::with_capacity(ORDER * shape.width); writes];
        for b in 0..ORDER {
            let window: Vec<u32> = [power[a] as u32, power[b] as u32].into_iter().chain(shift).collect();
            let states = trace(&weights, shape, &window).states;
            out.iter_mut().zip(states).for_each(|(out, state)| out.extend_from_slice(&state[window.len() - 1]));
        }
        out
    });
    spread(writes, threads, |write| {
        let states: Vec<f64> = of_numerator.iter().flat_map(|one| one[write].iter().copied()).collect();
        Operands::of(&states, shape.width)
    })
}

/// What is read of the state at `b` of the model of `weights`, or with a `shift` at `c = shift`.
pub fn state(weights: &[f32], shape: Shape, shift: Option<u32>, threads: usize) -> Value {
    json!({"shift": shift,
        "writes": operands(weights, shape, shift, threads).iter().map(Operands::value).collect::<Vec<_>>()})
}

/// The table's rows of the numbers: the share of their power about their mean, of the 96 nonzero numbers, in each pair of characters, and that
/// of the 97 numbers in each pair of additive waves; and `apart`, the part of the normed rows' mean square that they do not share.
pub fn rows_of_table(weights: &[f32], shape: Shape) -> Value {
    let (log, turns) = (logs(), Turns::new());
    let mut power = [0usize; ORDER];
    (1..P).for_each(|value| power[log[value]] = value);
    let entry = |number: usize, channel: usize| f64::from(weights[number * shape.width + channel]);
    let (mut characters, mut waves) = (vec![0.0; PAIRS], vec![0.0; PAIRS]);
    for channel in 0..shape.width {
        for index in 1..=PAIRS {
            let (real, imaginary) = turns.coefficient(power.iter().map(|&number| entry(number, channel)), index);
            characters[index - 1] += if index == PAIRS { 1.0 } else { 2.0 } * (real * real + imaginary * imaginary);
            let wave = |part: fn(f64) -> f64| {
                (0..P).map(|v| entry(v, channel) * part(TAU * (index * v % P) as f64 / P as f64)).sum::<f64>()
            };
            waves[index - 1] += wave(f64::cos).powi(2) + wave(f64::sin).powi(2);
        }
    }
    let shares = |powers: Vec<f64>| {
        let all: f64 = powers.iter().sum();
        powers.into_iter().map(|power| power / all).collect::<Vec<_>>()
    };
    // The rows as the network reads them, each at a mean square of 1.
    let normed: Vec<Vec<f64>> = (0..P)
        .map(|v| {
            let row: Vec<f64> = (0..shape.width).map(|channel| entry(v, channel)).collect();
            crate::model::rms_norm(&row, crate::model::ROW_EPS)
        })
        .collect();
    let mean = |channel: usize| normed.iter().map(|row| row[channel]).sum::<f64>() / P as f64;
    let alike = (0..shape.width).map(|channel| mean(channel).powi(2)).sum::<f64>() / shape.width as f64;
    json!({"characters": shares(characters), "waves": shares(waves), "apart": 1.0 - alike})
}

/// `weights` with the part of the table's rows in one pair of characters, of index `index`, made so large that its share of the power of the
/// 96 nonzero numbers about their mean is `share`. With a `scramble` the character is taken of `π(v)`, a permutation of these
/// numbers drawn by it: a function as large and as rough that has nothing to do with division.
pub fn implanted(weights: &mut [f32], shape: Shape, index: usize, share: f64, scramble: Option<u64>) {
    let log = logs();
    let mut order: Vec<usize> = (1..P).collect();
    if let Some(seed) = scramble {
        crate::data::Random(seed ^ 0x726f7773).shuffle(&mut order);
    }
    let turn = |v: usize| TAU * (index * log[order[v - 1]] % ORDER) as f64 / ORDER as f64;
    let entry = |weights: &[f32], v: usize, channel: usize| f64::from(weights[v * shape.width + channel]);
    let waves: Vec<fn(f64) -> f64> = if index == PAIRS { vec![f64::cos] } else { vec![f64::cos, f64::sin] };
    let norm = if index == PAIRS { ORDER as f64 } else { ORDER as f64 / 2.0 };
    let part: Vec<Vec<f64>> = (0..shape.width)
        .map(|channel| {
            let of =
                |wave: &fn(f64) -> f64| (1..P).map(|v| entry(weights, v, channel) * wave(turn(v))).sum::<f64>() / norm;
            waves.iter().map(of).collect()
        })
        .collect();
    let value = |v: usize, channel: usize| {
        waves.iter().zip(&part[channel]).map(|(wave, size)| wave(turn(v)) * size).sum::<f64>()
    };
    let (mut own, mut all) = (0.0, 0.0);
    for channel in 0..shape.width {
        let mean = (1..P).map(|v| entry(weights, v, channel)).sum::<f64>() / ORDER as f64;
        own += (1..P).map(|v| value(v, channel).powi(2)).sum::<f64>();
        all += (1..P).map(|v| (entry(weights, v, channel) - mean).powi(2)).sum::<f64>();
    }
    // Of the share `s` after a growth of the part by `g`: `g² own = s (all − own + g² own)`.
    let growth = (share * (all - own) / ((1.0 - share) * own)).sqrt() - 1.0;
    for v in 1..P {
        (0..shape.width).for_each(|channel| weights[v * shape.width + channel] += (growth * value(v, channel)) as f32);
    }
}

/// The table with the differences of its rows of the numbers from their mean made so large that `apart` of their mean square is not shared, at
/// the size that the table had; or `turned`, the mean row laid in a direction drawn at random, at its length, the differences as they are.
pub fn part_rows(weights: &mut [f32], shape: Shape, apart: f64) {
    let (mean, size) = mean_row(weights, shape);
    let shared = mean.iter().map(|one| one * one).sum::<f64>() * P as f64;
    let (own, all) = ((size - shared) / size, size);
    let growth = (apart * (1.0 - own) / ((1.0 - apart) * own)).sqrt();
    each_entry(weights, shape, |value, channel| mean[channel] + growth * (value - mean[channel]));
    let back = (all / mean_row(weights, shape).1).sqrt();
    each_entry(weights, shape, |value, _| value * back);
}

pub fn turn_rows(weights: &mut [f32], shape: Shape, seed: u64) {
    let (mean, _) = mean_row(weights, shape);
    let other = crate::data::Random(seed ^ 0x7475726e).normals(shape.width, 1.0);
    let length = |row: &mut dyn Iterator<Item = f64>| row.map(|one| one * one).sum::<f64>().sqrt();
    let times = length(&mut mean.iter().copied()) / length(&mut other.iter().map(|&one| f64::from(one)));
    each_entry(weights, shape, |value, channel| value - mean[channel] + times * f64::from(other[channel]));
}

/// The mean of the rows of the numbers, and the sum of the squares of all their entries.
fn mean_row(weights: &[f32], shape: Shape) -> (Vec<f64>, f64) {
    let rows = &weights[..P * shape.width];
    let entry = |v: usize, channel: usize| f64::from(rows[v * shape.width + channel]);
    let mean = (0..shape.width).map(|channel| (0..P).map(|v| entry(v, channel)).sum::<f64>() / P as f64).collect();
    (mean, rows.iter().map(|&one| f64::from(one).powi(2)).sum())
}

fn each_entry(weights: &mut [f32], shape: Shape, value: impl Fn(f64, usize) -> f64) {
    for (at, weight) in weights[..P * shape.width].iter_mut().enumerate() {
        *weight = value(f64::from(*weight), at % shape.width) as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A score with one character of `x` in it lifts the answer by that character alone, and one with a character of `x`
    /// against another of `d`, or of `x` or `d` alone, by nothing.
    #[test]
    fn a_character_lifts_by_itself() {
        let log = logs();
        let angle = |index: usize, value: usize| TAU * (index * log[value]) as f64 / ORDER as f64;
        let score = |x: usize, d: usize| match (x, d) {
            (0, 0) => 5.0,
            (0, _) | (_, 0) => 0.0,
            _ => {
                0.7 * (angle(5, d) - angle(5, x)).cos() + (angle(7, d) - angle(11, x)).cos() + 3.0 * (d % 3) as f64
                    - (x % 4) as f64
            }
        };
        let distance: Vec<f64> = (0..P * P).map(|at| score(at / P, at % P)).collect();
        let lift = Lift::of(&distance);
        assert!((lift.characters[4] - 0.7).abs() < 1e-9, "{}", lift.characters[4]);
        assert!(lift.characters.iter().enumerate().all(|(at, value)| at == 4 || value.abs() < 1e-9));
        assert!((lift.total - 0.7).abs() < 1e-9 && lift.chance > 0.01);
        let direct: f64 = (1..P).map(|x| score(x, x)).sum::<f64>() / 96.0;
        let all: f64 = (1..P).flat_map(|x| (1..P).map(move |d| (x, d))).map(|(x, d)| score(x, d)).sum::<f64>() / 9216.0;
        assert!((lift.total - (direct - all)).abs() < 1e-9);
    }

    /// The part of `x` is found in its character, sums of functions of `a` and of `b` are no part of it, and a joint
    /// function without order gives once what chance does.
    #[test]
    fn the_quotient_is_found_at_b() {
        let mut random = crate::data::Random(5);
        let noise = random.normals(ORDER * ORDER * 64, 1.0);
        let of = |size: f64, rough: f64| {
            let state = |a: usize, b: usize, channel: usize| {
                let turn = TAU * (9 * (a + ORDER - b) + channel) as f64 / ORDER as f64;
                size * turn.cos()
                    + (a * a % 7) as f64
                    + (b * b % 5) as f64
                    + rough * f64::from(noise[(a * ORDER + b) * 64 + channel])
            };
            let states: Vec<f64> =
                (0..ORDER * ORDER * 64).map(|at| state(at / 64 / ORDER, at / 64 % ORDER, at % 64)).collect();
            Operands::of(&states, 64)
        };
        let clean = of(0.5, 0.0);
        assert!((clean.characters[8] / clean.joint - 1.0).abs() < 1e-9 && (clean.joint - 64.0 * 0.125).abs() < 1e-9);
        let rough = of(0.0, 1.0).value();
        let times: Vec<f64> =
            rough["times_chance"].as_array().unwrap().iter().map(|one| one.as_f64().unwrap()).collect();
        assert!((times.iter().sum::<f64>() / 48.0 - 1.0).abs() < 0.1, "{times:?}");
    }

    /// The parts of the scores' mean square are those of a sum of functions of `c`, of `a` and `c`, of `b` and `c`, and of all;
    /// and a score of the answer on the triples trained on alone lifts these alone.
    #[test]
    fn the_parts_of_the_scores_are_found() {
        let shifts = [3usize, 40];
        let sign = |high: bool| if high { 1.0 } else { -1.0 };
        // Half of the triples of each `x`, of each `a` and of each `b`.
        let kinds: Vec<Kind> = (0..P * ORDER * P)
            .map(triple)
            .map(|[a, b, _]| if (logs()[a] + 2 * logs()[b]) % 4 < 2 { Kind::Seen } else { Kind::Held })
            .collect();
        let inverse = inverses();
        let scores = |memory: f64| -> Vec<f32> {
            let mut scores = Vec::new();
            for a in 0..P {
                for b in 1..P {
                    for c in shifts {
                        let answer = (a * inverse[b] as usize + c) % P;
                        let (of_a, of_b) = (sign(a > 48), sign(b > 48));
                        let size = 2.0 + 3.0 * of_a + 5.0 * of_b + 7.0 * of_a * of_b;
                        let seen = kinds[(a * ORDER + b - 1) * P + c] == Kind::Seen;
                        scores.extend((0..P).map(|q| {
                            let shape = if q == c { 1.0 } else { -1.0 / 96.0 };
                            let known = if seen && q == answer { memory } else { 0.0 };
                            (size * shape + 11.0 * of_a + known) as f32
                        }));
                    }
                }
            }
            scores
        };
        // The square of the shape's mean over the candidates.
        let size = (1.0 + 1.0 / 96.0) / 97.0;
        let survey = Survey::new(&scores(0.0), &shifts, &kinds, 3);
        for (part, want) in survey.parts.iter().zip([4.0, 9.0, 25.0, 49.0]) {
            assert!((part / size - want).abs() < 1e-3, "{} for {want}", part / size);
        }
        let of = |survey: &Survey, kind: usize| Lift::of(&survey.distance[kind]).total;
        assert!((0..3).all(|kind| of(&survey, kind).abs() < 0.02), "{}", of(&survey, 0));
        let survey = Survey::new(&scores(4.0), &shifts, &kinds, 3);
        // Of the memory, 4 on half of the triples, what `a`, `b` and `c` give by themselves is not lifted.
        let lifts = [0, 1, 2].map(|kind| of(&survey, kind));
        assert!(lifts[1] > 3.5 && lifts[2].abs() < 0.2 && (lifts[0] - 2.0).abs() < 0.1, "{lifts:?}");
    }

    /// The implant has the share asked for and leaves the other characters' parts as they are; the scrambled one gives no character so much.
    #[test]
    fn the_implant_has_the_share_asked_for() {
        let shape = Shape::new(128, 4, 128, 2);
        let first = crate::data::initial(3, shape);
        for index in [11, 48] {
            let shares = |scramble: Option<u64>| -> Vec<f64> {
                let mut weights = first.clone();
                implanted(&mut weights, shape, index, 0.08, scramble);
                let value = rows_of_table(&weights, shape);
                value["characters"].as_array().unwrap().iter().map(|one| one.as_f64().unwrap()).collect()
            };
            let (own, scrambled) = (shares(None), shares(Some(1)));
            assert!((own[index - 1] - 0.08).abs() < 1e-3, "{}", own[index - 1]);
            assert!(scrambled.iter().all(|&share| share < 0.04), "{scrambled:?}");
            assert!((own.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        }
    }

    /// The rows are parted as far as asked, at the size of the table; and a turn of their mean leaves them as far apart as they were.
    #[test]
    fn the_rows_are_parted_as_asked() {
        let shape = Shape::new(128, 4, 128, 2);
        let mut weights = crate::data::initial(3, shape);
        let apart = |weights: &[f32]| rows_of_table(weights, shape)["apart"].as_f64().unwrap();
        let size = mean_row(&weights, shape).1;
        assert!((apart(&weights) - 96.0 / 97.0).abs() < 0.01);
        for value in [0.1, 0.22] {
            part_rows(&mut weights, shape, value);
            assert!((apart(&weights) - value).abs() < 0.01, "{}", apart(&weights));
            assert!((mean_row(&weights, shape).1 / size - 1.0).abs() < 1e-3);
        }
        let mean = mean_row(&weights, shape).0;
        turn_rows(&mut weights, shape, 1);
        let turned = mean_row(&weights, shape).0;
        assert!((apart(&weights) - 0.22).abs() < 0.02);
        let product = |one: &[f64], other: &[f64]| one.iter().zip(other).map(|(a, b)| a * b).sum::<f64>();
        assert!((product(&turned, &turned) / product(&mean, &mean) - 1.0).abs() < 1e-3);
        assert!(product(&turned, &mean).abs() < 0.3 * product(&mean, &mean));
    }
}
