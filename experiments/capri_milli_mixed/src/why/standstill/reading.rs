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
use crate::data::inverses;
use crate::model::{P, Shape, trace};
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
    /// Of `x = 0`: the mean score of the answer `c` less its mean score at the other `x`.
    pub zero: f64,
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
        let column = (1..P).map(|x| distance[x * P]).sum::<f64>() / ORDER as f64;
        Self {
            total: characters.iter().sum(),
            characters,
            chance: (squares / count as f64).sqrt(),
            zero: distance[0] - column,
        }
    }

    pub fn value(&self) -> Value {
        json!({"lift": self.total, "lift_zero": self.zero, "chance": self.chance, "characters": self.characters})
    }
}

/// `D(x, d)`, the mean over `c` and `b` of the score of the candidate `c + d` less the mean of the candidates, of the
/// quotient `x`, `P × P`.
pub fn distances(recipe: &mut Recipe) -> Result<Vec<f64>> {
    let inverse = inverses();
    let mut sums = vec![0.0; P * P];
    let mut windows = Vec::with_capacity(WINDOWS);
    let triples = P * ORDER * P;
    for start in (0..triples).step_by(WINDOWS) {
        windows.clear();
        windows.extend(
            (start..triples.min(start + WINDOWS))
                .map(|at| [at / P / ORDER, at / P % ORDER + 1, at % P].map(|token| token as u32)),
        );
        for (&[a, b, c], scores) in windows.iter().zip(recipe.last_logits(&windows)?.chunks(P)) {
            let x = (a * inverse[b as usize]) as usize % P;
            let mean = scores.iter().map(|&score| f64::from(score)).sum::<f64>() / P as f64;
            let row = &mut sums[x * P..(x + 1) * P];
            // The candidate `c + d`, `d` from 0.
            let turned = scores[c as usize..].iter().chain(&scores[..c as usize]);
            row.iter_mut().zip(turned).for_each(|(sum, &score)| *sum += f64::from(score) - mean);
        }
    }
    sums.iter_mut().for_each(|sum| *sum /= (ORDER * P) as f64);
    Ok(sums)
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
        assert!((lift.zero - 5.0).abs() < 1e-9);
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
}
