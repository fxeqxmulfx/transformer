//! What is read of a model's weights: their sizes, the bases of the table's rows, how much of the state at `b` is a
//! function of `x = a / b`, and the parts of the scores at `c`, those of `spectral.rs`, from a sample of the table.
//!
//! For each of the 9,409 pairs `(x, c)` two samples of [`DRAWS`] denominators `b` each give two estimates of the scores' mean
//! over the pairs `(a, b)` of the quotient. The noise of the one is independent of the noise of the other, so the mean product of
//! a part of the one with the same part of the other is the part's mean square with no bias, where the square of one estimate
//! would count the noise too.

use super::network::{Network, Position};
use crate::Result;
use crate::analysis::logs;
use crate::data::{inverses, mix64};
use crate::model::{P, ROW_EPS, Shape, rms_norm};
use serde_json::{Value, json};
use std::f64::consts::TAU;

/// Denominators of one sample of a pair `(x, c)`.
const DRAWS: usize = 4;
/// The order of the multiplicative group.
const ORDER: usize = P - 1;
const FREQUENCIES: usize = ORDER / 2;
/// The parts of the mean over `(a, b)`, as `spectral.rs` has them, but for `quotientDifference`, which has the
/// Dirichlet clock in it.
pub const PARTS: [&str; 8] =
    ["clock", "candidate", "quotient", "shift", "answer", "quotientDifference", "shiftDifference", "pairs"];

/// Calls `work` on `0..count` on the threads that the job was given, and returns the results in their order.
pub fn in_parallel<T: Send>(count: usize, work: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let threads = std::env::var("RAYON_NUM_THREADS").ok().and_then(|text| text.parse().ok()).unwrap_or(4);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut results: Vec<(usize, T)> = std::thread::scope(|scope| {
        let one = || {
            let mut done = Vec::new();
            loop {
                let item = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if item >= count {
                    return done;
                }
                done.push((item, work(item)));
            }
        };
        let workers: Vec<_> = (0..threads).map(|_| scope.spawn(one)).collect();
        workers.into_iter().flat_map(|worker| worker.join().unwrap()).collect()
    });
    results.sort_by_key(|(item, _)| *item);
    results.into_iter().map(|(_, result)| result).collect()
}

/// The parts of two coordinates or fewer of a function `G(x, c, q)` whose mean over `q` is 0.
struct Simple {
    clock: Vec<f64>,
    candidate: Vec<f64>,
    quotient: Vec<f64>,
    shift: Vec<f64>,
    answer: Vec<f64>,
    quotient_difference: Vec<f64>,
    shift_difference: Vec<f64>,
}

impl Simple {
    fn new(mean: &[f64]) -> Self {
        let (cells, each) = ((P * P) as f64, P as f64);
        let square = || vec![0.0; P * P];
        let (mut clock, mut candidate) = (vec![0.0; P], vec![0.0; P]);
        let (mut quotient, mut shift, mut answer) = (square(), square(), square());
        let (mut quotient_difference, mut shift_difference) = (square(), square());
        for x in 0..P {
            for c in 0..P {
                let s = (x + c) % P;
                for q in 0..P {
                    let value = mean[(x * P + c) * P + q];
                    clock[(q + P - s) % P] += value / cells;
                    candidate[q] += value / cells;
                    quotient[x * P + q] += value / each;
                    shift[c * P + q] += value / each;
                    answer[s * P + q] += value / each;
                    quotient_difference[x * P + (q + P - c) % P] += value / each;
                    shift_difference[c * P + (q + P - x) % P] += value / each;
                }
            }
        }
        let column =
            |table: &[f64], difference: usize| (0..P).map(|row| table[row * P + difference]).sum::<f64>() / each;
        let of_difference: Vec<f64> = (0..P).map(|difference| column(&quotient_difference, difference)).collect();
        let of_rest: Vec<f64> = (0..P).map(|difference| column(&shift_difference, difference)).collect();
        for row in 0..P {
            for difference in 0..P {
                let at = row * P + difference;
                let own = clock[(difference + P - row) % P];
                quotient[at] -= candidate[difference];
                shift[at] -= candidate[difference];
                answer[at] -= candidate[difference] + own;
                quotient_difference[at] -= of_difference[difference] + own;
                shift_difference[at] -= of_rest[difference] + own;
            }
        }
        Simple { clock, candidate, quotient, shift, answer, quotient_difference, shift_difference }
    }

    fn at(&self, x: usize, c: usize, q: usize) -> [f64; 7] {
        let s = (x + c) % P;
        [
            self.clock[(q + P - s) % P],
            self.candidate[q],
            self.quotient[x * P + q],
            self.shift[c * P + q],
            self.answer[s * P + q],
            self.quotient_difference[x * P + (q + P - c) % P],
            self.shift_difference[c * P + (q + P - x) % P],
        ]
    }

    /// The clock less its spike: what it gives the wrong candidates.
    fn shape(&self) -> Vec<f64> {
        (1..P).map(|distance| self.clock[distance] + self.clock[0] / ORDER as f64).collect()
    }
}

/// The parts of the scores `scores(a, b, c)`, and what they are made from.
pub struct Scores {
    /// The scores' mean square, less each triple's mean.
    pub total: f64,
    /// The mean square of each of [`PARTS`], with no bias; it can fall below 0 by its noise.
    pub parts: [f64; 8],
    /// The mean square of the clock's shape over the wrong candidates.
    pub shape: f64,
}

/// The parts of the scores that `scores_of(x, [(a, b); 2 · DRAWS] of each c)` gives, a row of 97 for each.
pub fn parts_of(scores: impl Fn(usize, usize, usize) -> Vec<f32> + Sync) -> Scores {
    let by_quotient = in_parallel(P, |x| {
        let (mut halves, mut square) = ([vec![0.0; P * P], vec![0.0; P * P]], 0.0);
        for c in 0..P {
            for (draw, b) in denominators(x, c).into_iter().enumerate() {
                let row = scores(x * b % P, b, c);
                let mean = row.iter().map(|&score| f64::from(score)).sum::<f64>() / P as f64;
                for (sum, &score) in halves[draw % 2][c * P..][..P].iter_mut().zip(&row) {
                    let score = f64::from(score) - mean;
                    *sum += score / DRAWS as f64;
                    square += score * score;
                }
            }
        }
        (halves, square)
    });
    let count = (P * P * P) as f64;
    let total = by_quotient.iter().map(|(_, square)| square).sum::<f64>() / (count * 2.0 * DRAWS as f64);
    let [one, other] = [0, 1]
        .map(|half| -> Vec<f64> { by_quotient.iter().flat_map(|(halves, _)| halves[half].iter().copied()).collect() });
    let (first, second) = (Simple::new(&one), Simple::new(&other));
    let mut parts = [0.0; 8];
    for x in 0..P {
        for c in 0..P {
            for q in 0..P {
                let at = (x * P + c) * P + q;
                let (left, right) = (first.at(x, c, q), second.at(x, c, q));
                left.iter().zip(&right).zip(&mut parts).for_each(|((left, right), part)| *part += left * right / count);
                parts[7] += (one[at] - left.iter().sum::<f64>()) * (other[at] - right.iter().sum::<f64>()) / count;
            }
        }
    }
    let shape = first.shape().iter().zip(second.shape()).map(|(left, right)| left * right).sum::<f64>() / P as f64;
    Scores { total, parts, shape }
}

/// `2 · DRAWS` different denominators for the pair `(x, c)`, always the same.
fn denominators(x: usize, c: usize) -> Vec<usize> {
    let mut chosen = Vec::with_capacity(2 * DRAWS);
    let mut state = mix64((x * P + c) as u64 ^ 0x666f726574656c6c);
    while chosen.len() < 2 * DRAWS {
        state = mix64(state);
        let b = 1 + (state % ORDER as u64) as usize;
        if !chosen.contains(&b) {
            chosen.push(b);
        }
    }
    chosen
}

/// The power of `rows`, less their mean, at each frequency from 1 to 48 with its mirror, as a share of `total`: `turns(v)` is the
/// place of row `v` on a circle of `period`, or `None` to leave the row out.
fn spectrum(rows: &[Vec<f64>], turns: impl Fn(usize) -> Option<usize>, period: usize, total: Option<f64>) -> Vec<f64> {
    let placed: Vec<(usize, &Vec<f64>)> =
        rows.iter().enumerate().filter_map(|(at, row)| Some((turns(at)?, row))).collect();
    let width = rows[0].len();
    let mut mean = vec![0.0; width];
    placed
        .iter()
        .for_each(|(_, row)| mean.iter_mut().zip(*row).for_each(|(sum, value)| *sum += value / placed.len() as f64));
    let power: f64 =
        placed.iter().flat_map(|(_, row)| row.iter().zip(&mean)).map(|(value, mean)| (value - mean).powi(2)).sum();
    let total = total.unwrap_or(power);
    (1..=FREQUENCIES)
        .map(|frequency| {
            let (mut real, mut imaginary) = (vec![0.0; width], vec![0.0; width]);
            for (place, row) in &placed {
                let (sine, cosine) = (TAU * (frequency * place % period) as f64 / period as f64).sin_cos();
                for (at, value) in row.iter().enumerate() {
                    real[at] += value * cosine;
                    imaginary[at] += value * sine;
                }
            }
            let square: f64 =
                real.iter().zip(&imaginary).map(|(real, imaginary)| real * real + imaginary * imaginary).sum();
            let mirrors = if 2 * frequency == period { 1.0 } else { 2.0 };
            mirrors * square / (period as f64 * total)
        })
        .collect()
}

/// What the state at `b` after the last write says of `x`: the share of its variance over the 9,312 pairs `(a, b)` that is a
/// function of `x`, and the shares of the variance that each character of `x ≠ 0` has.
fn at_denominator(states: &[Vec<f32>], inverse: &[u32], log: &[usize]) -> (f64, Vec<f64>) {
    let width = states[0].len();
    let mut means = vec![vec![0.0; width]; P];
    let mut mean = vec![0.0; width];
    for (at, state) in states.iter().enumerate() {
        let x = at / ORDER * inverse[at % ORDER + 1] as usize % P;
        for (channel, &value) in state.iter().enumerate() {
            means[x][channel] += f64::from(value) / ORDER as f64;
            mean[channel] += f64::from(value) / states.len() as f64;
        }
    }
    let far = |value: f64, channel: usize| (value - mean[channel]).powi(2);
    let all: f64 = states
        .iter()
        .flat_map(|state| state.iter().enumerate())
        .map(|(channel, &value)| far(f64::from(value), channel))
        .sum();
    let between: f64 =
        means.iter().flat_map(|row| row.iter().enumerate()).map(|(channel, &value)| far(value, channel)).sum::<f64>();
    let share = ORDER as f64 * between / all;
    (share, spectrum(&means, |x| (x > 0).then(|| log[x]), ORDER, Some(all / ORDER as f64)))
}

fn size(weights: &[f32]) -> f64 {
    (weights.iter().map(|&weight| f64::from(weight).powi(2)).sum::<f64>() / weights.len() as f64).sqrt()
}

/// The rows of the table, normalized as the network reads them.
pub fn normalized_rows(weights: &[f32], shape: Shape) -> Vec<Vec<f64>> {
    let row = |number: usize| {
        let wide: Vec<f64> =
            weights[number * shape.width..][..shape.width].iter().map(|&weight| f64::from(weight)).collect();
        rms_norm(&wide, ROW_EPS)
    };
    (0..P).map(row).collect()
}

/// The shares of the power of the table's rows, normalized as the network reads them and less their mean, in each character of `v ≠ 0`.
pub fn rows_by_character(weights: &[f32], shape: Shape) -> Vec<f64> {
    let log = logs();
    spectrum(&normalized_rows(weights, shape), |v| (v > 0).then(|| log[v]), ORDER, None)
}

/// Everything read of the model of `weights` at `update`, a line of JSON.
pub fn read(weights: &[f32], shape: Shape, update: usize) -> Value {
    let (inverse, log) = (inverses(), logs());
    let network = Network::new(weights, shape);
    let firsts: Vec<Position> = (0..P).map(|a| network.read(a, &[])).collect();
    let seconds = in_parallel(P * ORDER, |at| network.read(at % ORDER + 1, &[&firsts[at / ORDER]]));
    let states: Vec<Vec<f32>> = seconds.iter().map(|second| second.state.clone()).collect();
    let (of_quotient, by_character) = at_denominator(&states, &inverse, &log);
    let scores = parts_of(|a, b, c| {
        let last = network.read(c, &[&firsts[a], &seconds[a * ORDER + b - 1]]);
        network.scores(&last.state)
    });
    let rows: Vec<Vec<f64>> =
        network.rows.iter().map(|row| row.iter().map(|&value| f64::from(value)).collect()).collect();
    let groups: Value =
        crate::drift::groups(shape).into_iter().map(|(name, range)| (name, json!(size(&weights[range])))).collect();
    let ups: Vec<f32> =
        (0..shape.layers).flat_map(|layer| weights[shape.up(layer)..shape.down(layer)].iter().copied()).collect();
    let gains = &weights[shape.gains()..shape.offsets()];
    json!({
        "update": update,
        "sizes": groups,
        "matrices": size(&weights[..shape.gains()]),
        "up": size(&ups),
        "gain": gains.iter().map(|&gain| f64::from(gain)).sum::<f64>() / gains.len() as f64,
        "tableCharacters": rows_by_character(weights, shape),
        "tableWaves": spectrum(&rows, Some, P, None),
        "quotientAtDenominator": of_quotient,
        "charactersAtDenominator": by_character,
        "scores": {
            "meanSquare": scores.total,
            "shape": scores.shape,
            "parts": PARTS.iter().zip(scores.parts).map(|(name, part)| (name.to_string(), json!(part))).collect::<Value>(),
        },
    })
}

/// Where a character shows first: the shares of the variance in each character of `v ≠ 0` of the table's rows; of the state at `a` after the last write; of
/// what the state at `b` after the last write has of `a` alone and of `b` alone, their means over the other; and of its function of `x`, each over the variance
/// of that function itself.
pub fn precursors(weights: &[f32], shape: Shape) -> [Vec<f64>; 5] {
    let (inverse, log) = (inverses(), logs());
    let network = Network::new(weights, shape);
    let firsts: Vec<Position> = (0..P).map(|a| network.read(a, &[])).collect();
    let seconds = in_parallel(P * ORDER, |at| network.read(at % ORDER + 1, &[&firsts[at / ORDER]]).state);
    let wide = |state: &[f32]| state.iter().map(|&value| f64::from(value)).collect::<Vec<f64>>();
    let mut means = vec![vec![vec![0.0; shape.width]; P]; 3];
    for (at, state) in seconds.iter().enumerate() {
        let (a, b) = (at / ORDER, at % ORDER + 1);
        if a == 0 {
            continue;
        }
        for (table, number) in means.iter_mut().zip([a, b, a * inverse[b] as usize % P]) {
            table[number].iter_mut().zip(state).for_each(|(sum, &value)| *sum += f64::from(value) / ORDER as f64);
        }
    }
    let of = |rows: &[Vec<f64>]| spectrum(rows, |v| (v > 0).then(|| log[v]), ORDER, None);
    let at_numerator: Vec<Vec<f64>> = firsts.iter().map(|first| wide(&first.state)).collect();
    [rows_by_character(weights, shape), of(&at_numerator), of(&means[0]), of(&means[1]), of(&means[2])]
}

/// How much of a table of vectors over a grid of `sides` depends on which of its coordinates: the share of its variance that each set of
/// coordinates has beyond the sets inside it, `shares[mask]`, `mask` with bit `i` set for coordinate `i`. The functional ANOVA of a balanced table.
pub fn anova(table: &[Vec<f32>], sides: &[usize]) -> Vec<f64> {
    let (width, sets) = (table[0].len(), 1usize << sides.len());
    // The place of an entry among the means over the coordinates outside `mask`.
    let place = |mut at: usize, mask: usize| {
        let mut place = 0;
        for (coordinate, side) in sides.iter().enumerate().rev() {
            if mask >> coordinate & 1 == 1 {
                place = place * side + at % side;
            }
            at /= side;
        }
        place
    };
    // The mean square of the means that keep the coordinates of `mask` is the sum of the parts of all sets inside it.
    let squares: Vec<f64> = (0..sets)
        .map(|mask| {
            let kept: usize =
                sides.iter().enumerate().filter(|(at, _)| mask >> at & 1 == 1).map(|(_, side)| side).product();
            let mut means = vec![0.0; kept * width];
            for (at, row) in table.iter().enumerate() {
                let from = place(at, mask) * width;
                means[from..from + width].iter_mut().zip(row).for_each(|(sum, &value)| *sum += f64::from(value));
            }
            let count = (table.len() / kept) as f64;
            means.iter().map(|sum| (sum / count).powi(2)).sum::<f64>() / kept as f64
        })
        .collect();
    let mut parts = vec![0.0; sets];
    for mask in 0..sets {
        let inside: f64 = (0..mask).filter(|other| other & mask == *other).map(|other| parts[other]).sum();
        parts[mask] = squares[mask] - inside;
    }
    let variance: f64 = parts[1..].iter().sum();
    parts.iter().map(|part| part / variance).collect()
}

/// What the states know of the operands: at `b`, for the row and after every write, the shares of the variance over the pairs `a, b ≠ 0` that are of `a` alone, of
/// `b` alone and of both, and the share that is a function of `x`; at `c` after the last write and in the scores the shares of every set of `a`, `b` and `c` over a grid
/// of 16 values of each.
pub fn flows(weights: &[f32], shape: Shape, update: usize) -> Value {
    const SIDE: usize = 16;
    let network = Network::new(weights, shape);
    let firsts: Vec<Position> = (0..P).map(|a| network.read(a, &[])).collect();
    let states = in_parallel(ORDER * ORDER, |at| {
        let mut states = Vec::new();
        network.read_through(at % ORDER + 1, &[&firsts[at / ORDER + 1]], |state| states.push(state.to_vec()));
        states
    });
    let at_denominator = in_parallel(2 * shape.layers + 1, |write| {
        let table: Vec<Vec<f32>> = states.iter().map(|states| states[write].clone()).collect();
        let shares = anova(&table, &[ORDER, ORDER]);
        // The mean over the pairs of each quotient, by putting `x` in the place of `a`.
        let by_quotient: Vec<Vec<f32>> = (0..ORDER * ORDER)
            .map(|at| {
                let (x, b) = (at / ORDER + 1, at % ORDER + 1);
                table[(x * b % P - 1) * ORDER + b - 1].clone()
            })
            .collect();
        json!([shares[1], shares[2], shares[3], anova(&by_quotient, &[ORDER, ORDER])[1]])
    });
    let numbers: Vec<usize> = (0..SIDE).map(|at| 1 + 6 * at).collect();
    let last = in_parallel(SIDE * SIDE, |at| {
        let (a, b) = (numbers[at / SIDE], numbers[at % SIDE]);
        let second = network.read(b, &[&firsts[a]]);
        numbers.iter().map(|&c| network.read(c, &[&firsts[a], &second]).state).collect::<Vec<_>>()
    })
    .concat();
    let scores: Vec<Vec<f32>> = last.iter().map(|state| network.scores(state)).collect();
    let (gains, offsets) = (&weights[shape.gains()..shape.offsets()], &weights[shape.offsets()..]);
    json!({"update": update, "atDenominator": at_denominator, "atShift": anova(&last, &[SIDE; 3]), "scores": anova(&scores, &[SIDE; 3]),
        "gains": gains, "offsets": offsets})
}

/// The characters of what the first block makes of the rows: of each head's query, key and value and of the units the shares of the variance over `v ≠ 0`.
pub fn first_block(weights: &[f32], shape: Shape, update: usize) -> Value {
    let log = logs();
    let made = Network::new(weights, shape).first_block();
    let spectra: Value = made
        .into_iter()
        .map(|(name, rows)| {
            let wide: Vec<Vec<f64>> =
                rows.iter().map(|row| row.iter().map(|&value| f64::from(value)).collect()).collect();
            (name, json!(spectrum(&wide, |v| (v > 0).then(|| log[v]), ORDER, None)))
        })
        .collect();
    json!({"update": update, "spectra": spectra})
}

/// The weights that `recipe --save` wrote.
pub fn weights_at(dir: &std::path::Path, shape: Shape, update: usize) -> Result<Vec<f32>> {
    crate::drift::saved(dir, shape, update)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A number from −√3 to √3 that looks drawn, of mean square 1.
    fn noise(seed: usize) -> f64 {
        (mix64(seed as u64) as f64 / u64::MAX as f64 - 0.5) * 12f64.sqrt()
    }

    /// Scores made of a clock of mean square 2, a table of the pairs of 3, a function of `x` and the candidate of 0.5, and a
    /// part of all of `a`, `b` and `c` of 4: each comes back, and the last only in the total.
    #[test]
    fn the_parts_of_a_made_up_score_come_back() {
        let inverse = inverses();
        let scores = parts_of(|a, b, c| {
            let x = a * inverse[b] as usize % P;
            (0..P)
                .map(|q| {
                    let distance = (q + 2 * P - x - c) % P;
                    let clock = 2.0 * (TAU * (5 * distance % P) as f64 / P as f64).cos();
                    let table = 3f64.sqrt() * noise((x * P + c) * P + q);
                    let quotient = 0.5f64.sqrt() * noise(1 << 30 | (x * P + q));
                    let operands = 2.0 * noise(1 << 40 | (((a * P + b) * P + c) * P + q));
                    (clock + table + quotient + operands) as f32
                })
                .collect()
        });
        let close = |value: f64, expected: f64, slack: f64| {
            assert!((value - expected).abs() < slack, "{value}, not {expected}")
        };
        close(scores.total, 9.5, 0.2);
        close(scores.parts[0], 2.0, 0.02);
        close(scores.parts[2], 0.5, 0.03);
        // Of a table drawn at random the mean over the candidates and the simpler parts, 479 of its 9,409 dimensions for each
        // candidate, have their share.
        close(scores.parts[7], 3.0 * 96.0 / 97.0 * (1.0 - 479.0 / 9409.0), 0.05);
        [1, 3, 4, 5, 6].iter().for_each(|&part| close(scores.parts[part], 0.0, 0.05));
        // The clock's value at the answer, 2, is its spike; the rest is the shape.
        let spike = 4.0 * (1.0 + 1.0 / 96.0) / 97.0;
        close(scores.shape, 2.0 - spike, 0.02);
    }

    /// `u(i) + v(j) + w(i) z(j)` on a grid of 6 by 8, each factor of mean 0.
    #[test]
    fn the_parts_of_a_grid_come_back() {
        let wave = |at: usize, side: usize| (TAU * at as f64 / side as f64).cos();
        let entry = |i: usize, j: usize| 3.0 * wave(i, 6) + 2.0 * wave(j, 8) + 2.0 * wave(2 * i, 6) * wave(j, 8) + 5.0;
        let table: Vec<Vec<f32>> = (0..48).map(|at| vec![entry(at / 8, at % 8) as f32]).collect();
        let shares = anova(&table, &[6, 8]);
        // The mean squares are 9 / 2, 4 / 2 and 4 / 4.
        [(1, 4.5), (2, 2.0), (3, 1.0)]
            .iter()
            .for_each(|&(mask, part)| assert!((shares[mask] - part / 7.5).abs() < 1e-6));
    }

    /// A state at `b` that is one character of `x` in two channels, and as much again of a function of `b` in a third.
    #[test]
    fn a_character_at_the_denominator_is_found() {
        let (inverse, log) = (inverses(), logs());
        let states: Vec<Vec<f32>> = (0..P * ORDER)
            .map(|at| {
                let (a, b) = (at / ORDER, at % ORDER + 1);
                let x = a * inverse[b] as usize % P;
                let angle = TAU * (7 * log[x]) as f64 / ORDER as f64;
                let character = if x > 0 { [angle.cos(), angle.sin()] } else { [0.0, 0.0] };
                vec![character[0] as f32, character[1] as f32, noise(b) as f32]
            })
            .collect();
        let (share, characters) = at_denominator(&states, &inverse, &log);
        assert!((share - 0.5).abs() < 0.08, "{share}");
        let best = (0..FREQUENCIES).max_by(|&one, &other| characters[one].total_cmp(&characters[other])).unwrap();
        assert_eq!(best + 1, 7);
        assert!((characters[best] - share).abs() < 0.02, "{} of {share}", characters[best]);
    }
}
