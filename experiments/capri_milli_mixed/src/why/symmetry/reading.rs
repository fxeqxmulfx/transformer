//! What a network trained on a rule has made of it: the answers on the whole table, how much of its scores is a clock of the
//! rule's own group, and in which basis it holds the quotient where the last block reads it.

use super::rules::{Table, left};
use super::training::{directory, left_state, shape};
use super::{HIDDEN, named, side_by_side};
use crate::Result;
use crate::analysis::logs;
use crate::data::Random;
use crate::model::{P, trace};
use crate::recipe::{Recipe, Trainer};
use kernite_cuda::Cuda;
use std::f64::consts::TAU;

/// Windows of a scoring pass.
const WINDOWS: usize = 8192;

/// The triples `(a, b, c)` by `a`, `b` from 1, and `c`.
fn triples() -> Vec<[u32; 3]> {
    let p = P as u32;
    (0..p).flat_map(|a| (1..p).flat_map(move |b| (0..p).map(move |c| [a, b, c]))).collect()
}

fn place(&[a, b, c, _]: &[u32; 4]) -> usize {
    (a as usize * (P - 1) + b as usize - 1) * P + c as usize
}

/// Shares of the mean square of the scores, each triple's less their mean.
#[derive(Debug, Default, Clone, Copy)]
pub struct Shares {
    /// Of what is a function of `(x, c, q)`, and in it of `q` with at most one of `x` and `c`.
    pub of_quotient: f64,
    pub simple: f64,
    /// Of the function of the distance from the answer in the group: its value at the answer against an equal one at all others,
    /// and the rest of it, its shape over the wrong candidates.
    pub spike: f64,
    pub shape: f64,
    /// The shape under foreign names of the candidates, which no group of the rule stands behind.
    pub foreign: f64,
}

/// The mean of the scores over the 96 pairs `(a, b)` of each quotient, at `(x · 97 + c) · 97 + q`, and the sum of all squares.
fn averaged(table: &Table, scores: &[f32]) -> (Vec<f64>, f64) {
    let (mut mean, mut total) = (vec![0.0; P * P * P], 0.0);
    for (row, triple) in scores.chunks(P).zip(triples()) {
        let cell = table.cell(&[triple[0], triple[1], triple[2], 0]);
        let level = row.iter().map(|&score| f64::from(score)).sum::<f64>() / P as f64;
        for (sum, &score) in mean[cell * P..][..P].iter_mut().zip(row) {
            let score = f64::from(score) - level;
            total += score * score;
            *sum += score / (P - 1) as f64;
        }
    }
    (mean, total)
}

/// The shares of the spike and of the shape of the mean of `mean` over the cells at each `distance(answer, q)`.
fn clock(table: &Table, mean: &[f64], total: f64, distance: impl Fn(usize, usize) -> Option<usize>) -> (f64, f64) {
    let (mut sums, mut counts) = ([0.0; P], [0.0; P]);
    for (at, value) in mean.iter().enumerate() {
        if let Some(distance) = distance(table.answer[at / P], at % P) {
            sums[distance] += value;
            counts[distance] += 1.0;
        }
    }
    let count: f64 = counts.iter().sum();
    let level = sums.iter().sum::<f64>() / count;
    let others = (sums[1..].iter().sum::<f64>()) / (count - counts[0]);
    let spike = counts[0] * (sums[0] / counts[0] - level).powi(2) + (count - counts[0]) * (others - level).powi(2);
    let shape: f64 =
        (1..P).filter(|&at| counts[at] > 0.0).map(|at| counts[at] * (sums[at] / counts[at] - others).powi(2)).sum();
    // Each cell stands for its 96 pairs (a, b).
    let each = (P - 1) as f64 / total;
    (spike * each, shape * each)
}

pub fn shares(table: &Table, scores: &[f32], seed: u64) -> Shares {
    let (mean, total) = averaged(table, scores);
    let (mut candidate, mut quotient, mut shift) = (vec![0.0; P], vec![0.0; P * P], vec![0.0; P * P]);
    for (at, value) in mean.iter().enumerate() {
        let (x, c, q) = (at / (P * P), at / P % P, at % P);
        candidate[q] += value / (P * P) as f64;
        quotient[x * P + q] += value / P as f64;
        shift[c * P + q] += value / P as f64;
    }
    let simple: f64 = (0..mean.len())
        .map(|at| {
            let (x, c, q) = (at / (P * P), at / P % P, at % P);
            (quotient[x * P + q] + shift[c * P + q] - candidate[q]).powi(2)
        })
        .sum();
    let each = (P - 1) as f64 / total;
    let mut foreign: Vec<usize> = (0..P).collect();
    Random(seed ^ 0x666f_7265_6967_6e).shuffle(&mut foreign);
    let (spike, shape) = match table.names {
        Some(_) => clock(table, &mean, total, |right, q| table.distance(right, q)),
        None => (clock(table, &mean, total, |right, q| Some(usize::from(right != q))).0, f64::NAN),
    };
    Shares {
        of_quotient: mean.iter().map(|value| value * value).sum::<f64>() * each,
        simple: simple * each,
        spike,
        shape,
        foreign: clock(table, &mean, total, |right, q| Some((foreign[q] + P - foreign[right]) % P)).1,
    }
}

/// Of the vectors `of[value]`, less their mean, the share of the power in the six strongest frequencies of `turn(value)`
/// turns of `period`; values without a turn are left out.
fn strongest(of: &[Vec<f64>], turn: impl Fn(usize) -> Option<usize>, period: usize) -> f64 {
    let places: Vec<(usize, usize)> = (0..of.len()).filter_map(|value| Some((value, turn(value)?))).collect();
    let width = of[0].len();
    let mut level = vec![0.0; width];
    places
        .iter()
        .for_each(|&(value, _)| level.iter_mut().zip(&of[value]).for_each(|(m, x)| *m += x / places.len() as f64));
    let mut powers: Vec<f64> = (1..=period / 2)
        .map(|frequency| {
            let (mut real, mut imaginary) = (vec![0.0; width], vec![0.0; width]);
            for &(value, turn) in &places {
                let (sine, cosine) = (TAU * (frequency * turn % period) as f64 / period as f64).sin_cos();
                for (channel, x) in of[value].iter().enumerate() {
                    real[channel] += (x - level[channel]) * cosine;
                    imaginary[channel] += (x - level[channel]) * sine;
                }
            }
            let power: f64 = real.iter().chain(&imaginary).map(|part| part * part).sum();
            if 2 * frequency == period { power / 2.0 } else { power }
        })
        .collect();
    let all: f64 = powers.iter().sum();
    powers.sort_by(|a, b| b.total_cmp(a));
    powers[..6].iter().sum::<f64>() / all
}

/// How the state at `b` holds the quotient after the block `blocks`: the share of its variance that is a function of `x`, and
/// of that the share in the six strongest waves of the rule's names of `x` and in the six strongest characters.
fn quotient_at_b(table: &Table, weights: &[f64], blocks: usize) -> [f64; 3] {
    let numerators: Vec<u32> = (0..P as u32).collect();
    let states = side_by_side(&numerators, |&a| {
        (1..P as u32).map(|b| trace(weights, shape(), &[a, b]).states[2 * blocks][1].clone()).collect::<Vec<_>>()
    });
    let width = shape().width;
    let (mut of_quotient, mut level) = (vec![vec![0.0; width]; P], vec![0.0; width]);
    let count = (P * (P - 1)) as f64;
    let mut square = 0.0;
    for (a, row) in states.iter().enumerate() {
        for (b, state) in row.iter().enumerate() {
            let x = table.quotient[a * P + b + 1];
            for (channel, value) in state.iter().enumerate() {
                of_quotient[x][channel] += value / (P - 1) as f64;
                level[channel] += value / count;
                square += value * value / count;
            }
        }
    }
    let variance = square - level.iter().map(|value| value * value).sum::<f64>();
    let apart = |mean: &Vec<f64>| mean.iter().zip(&level).map(|(x, m)| (x - m).powi(2)).sum::<f64>();
    let explained = of_quotient.iter().map(apart).sum::<f64>() / P as f64;
    let log = logs();
    let name = |x: usize| match (table.rule.is_dihedral(), &table.names) {
        (false, Some([left, _])) => Some(left[x]),
        _ => Some(x),
    };
    let waves = strongest(&of_quotient, name, P);
    let characters = strongest(&of_quotient, |x| (x > 0).then(|| log[x]), P - 1);
    [explained / variance, waves, characters]
}

/// The share right of the hidden triples when only the symbols count that the row and the column of the pair lack among the
/// pairs seen, and what a guess among those symbols gives.
fn among_the_left(table: &Table, scores: &[f32], hidden: &[[u32; 4]]) -> (f64, f64) {
    let mut open = vec![false; P * P];
    hidden.iter().for_each(|row| open[table.cell(row)] = true);
    let (mut right, mut chance) = (0.0, 0.0);
    for row in hidden {
        let symbols = left(&table.answer, &open, table.cell(row));
        let own = &scores[place(row) * P..][..P];
        let best = symbols.iter().copied().max_by(|&a, &b| own[a].total_cmp(&own[b]));
        right += f64::from(u8::from(best == Some(row[3] as usize)));
        chance += 1.0 / symbols.len().max(1) as f64;
    }
    (right / hidden.len() as f64, chance / hidden.len() as f64)
}

pub fn read(args: &[String]) -> Result<()> {
    let cuda = Cuda::new()?;
    println!(
        "run | update | right: seen, other held-out, hidden | hidden among the symbols left, a guess | shares: of (x, c, q), simple, spike, shape, foreign shape | x at b after blocks 1, 2, 3: share, six waves, six characters"
    );
    for name in args {
        let (rule, seed) = named(name)?;
        let table = Table::new(rule, seed);
        let (update, state) = left_state(&directory(rule, seed))?.ok_or_else(|| format!("{name} has no state"))?;
        let weights = &state[..shape().parameters()];
        let mut model = Recipe::new(&cuda, shape(), weights, 64, WINDOWS, 1)?.with_trainer(Trainer::Fused);
        let scores = model.last_logits(&triples())?;
        let data = table.halves(seed, HIDDEN);
        let right = |rows: &[[u32; 4]]| {
            let best = |row: &[f32]| (0..P).max_by(|&a, &b| row[a].total_cmp(&row[b]).then(b.cmp(&a)));
            let hits = rows.iter().filter(|row| best(&scores[place(row) * P..][..P]) == Some(row[3] as usize)).count();
            hits as f64 / rows.len() as f64
        };
        let others = &data.held[..data.held.len() - data.hidden.len()];
        let (left, guess) = among_the_left(&table, &scores, &data.hidden);
        let of = shares(&table, &scores, seed);
        let wide: Vec<f64> = weights.iter().map(|&weight| f64::from(weight)).collect();
        let at_b =
            [1, 2, 3].map(|blocks| quotient_at_b(&table, &wide, blocks).map(|share| format!("{share:.3}")).join(" "));
        println!(
            "{name} | {update} | {:.4}, {:.4}, {:.4} | {left:.4}, {guess:.4} | {:.3}, {:.3}, {:.3}, {:.3}, {:.4} | {}",
            right(&data.seen),
            right(others),
            right(&data.hidden),
            of.of_quotient,
            of.simple,
            of.spike,
            of.shape,
            of.foreign,
            at_b.join("; "),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::rules::Rule;
    use super::*;

    /// Scores made of known parts give the parts' shares: a wave of the distance in the rule's group, a spike and a part of `a`.
    #[test]
    fn the_shares_are_those_put_in() {
        for rule in [Rule::Plain, Rule::Renamed, Rule::Dihedral, Rule::Latin] {
            let table = Table::new(rule, 5);
            let wave = |right: usize, q: usize| {
                table.distance(right, q).map_or(0.0, |at| (TAU * 7.0 * at as f64 / P as f64).cos())
            };
            let scores: Vec<f32> = triples()
                .iter()
                .flat_map(|&[a, b, c]| {
                    let right = table.answer[table.cell(&[a, b, c, 0])];
                    (0..P).map(move |q| (a, right, q))
                })
                .map(|(a, right, q)| {
                    let beyond = (TAU * (3 * a as usize + q) as f64 / P as f64).cos();
                    (wave(right, q) + beyond + if right == q { 3.0 } else { 0.0 }) as f32
                })
                .collect();
            let of = shares(&table, &scores, 5);
            let rest = 1.0 - of.of_quotient;
            // The wave and the part of `a` have the mean square 1/2 each; a is no function of x, up to a = 0.
            if rule == Rule::Plain || rule == Rule::Renamed {
                assert!((of.shape - rest).abs() < 0.03, "{rule:?}: {of:?}");
                assert!((of.spike + of.shape + rest - 1.0).abs() < 0.03, "{rule:?}: {of:?}");
            }
            if rule == Rule::Dihedral {
                assert!((of.shape / rest - 1.0).abs() < 0.1, "{of:?}");
            }
            assert!(of.foreign < 0.03 && of.simple < 0.03, "{rule:?}: {of:?}");
        }
    }

    /// A wave is found under its own names, a character under the logarithm, and neither by the other.
    #[test]
    fn a_wave_and_a_character_are_told_apart() {
        let table = Table::new(Rule::Renamed, 5);
        let [names, _] = table.names.as_ref().unwrap();
        let log = logs();
        let turned = |turn: usize, period: usize| vec![(TAU * (11 * turn % period) as f64 / period as f64).cos()];
        let wave: Vec<Vec<f64>> = (0..P).map(|x| turned(names[x], P)).collect();
        let character: Vec<Vec<f64>> = (0..P).map(|x| if x == 0 { vec![0.0] } else { turned(log[x], P - 1) }).collect();
        let by_wave = |of: &[Vec<f64>]| strongest(of, |x| Some(names[x]), P);
        let by_character = |of: &[Vec<f64>]| strongest(of, |x| (x > 0).then(|| log[x]), P - 1);
        assert!(by_wave(&wave) > 0.999 && by_character(&character) > 0.999);
        assert!(by_wave(&character) < 0.5 && by_character(&wave) < 0.5);
    }
}
