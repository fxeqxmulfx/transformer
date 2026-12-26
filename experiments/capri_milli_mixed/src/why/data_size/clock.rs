//! The clock's part of the scores, read from a sample of triples: the function of `q − x − c`.

use crate::data::Row;
use crate::model::P;
use std::f64::consts::TAU;

pub fn windows(rows: &[Row]) -> Vec<[u32; 3]> {
    rows.iter().map(|&[a, b, c, _]| [a, b, c]).collect()
}

/// The mean scores by the distance `q − x − c`, each triple's less their mean over the candidates, and the sum of all
/// the squares of the scores.
pub fn of_distance(logits: &[f32], rows: &[Row]) -> ([f64; P], f64) {
    let (mut of_distance, mut square) = ([0.0; P], 0.0);
    for (scores, row) in logits.chunks(P).zip(rows) {
        let mean = scores.iter().map(|&score| f64::from(score)).sum::<f64>() / P as f64;
        for (candidate, &score) in scores.iter().enumerate() {
            let score = f64::from(score) - mean;
            of_distance[(candidate + P - row[3] as usize) % P] += score;
            square += score * score;
        }
    }
    (of_distance.map(|sum| sum / rows.len() as f64), square)
}

/// The shares of the scores' mean square, less each triple's mean over the candidates, that the function of the
/// distance `q − x − c` has: of its shape over the 96 wrong candidates, and of its spike at the answer. They are
/// `spectral`'s `clock` in two orthogonal parts, from a sample in place of the whole table: scores without a clock
/// give about one over the number of triples.
pub fn shares(logits: &[f32], rows: &[Row]) -> [f64; 2] {
    let (clock, square) = of_distance(logits, rows);
    let wrong = clock[1..].iter().sum::<f64>() / (P - 1) as f64;
    let shape: f64 = clock[1..].iter().map(|value| (value - wrong).powi(2)).sum();
    let spike = clock[0].powi(2) + (P - 1) as f64 * wrong.powi(2);
    [shape, spike].map(|part| part * rows.len() as f64 / square)
}

type Complex = [f64; 2];

/// `Σ one conj(other)`.
fn inner(one: &[Complex], other: &[Complex]) -> Complex {
    one.iter().zip(other).fold([0.0; 2], |[real, imaginary], (one, other)| {
        [real + one[0] * other[0] + one[1] * other[1], imaginary + one[1] * other[0] - one[0] * other[1]]
    })
}

/// Takes the part of `values` along `direction` away, and gives its coefficient.
fn taken(values: &mut [Complex], direction: &[Complex]) -> Complex {
    let [real, imaginary] = inner(values, direction).map(|part| part / inner(direction, direction)[0]);
    values.iter_mut().zip(direction).for_each(|(value, &[cos, sin])| {
        *value = [value[0] - real * cos + imaginary * sin, value[1] - real * sin - imaginary * cos];
    });
    [real, imaginary]
}

/// The shares of the scores that functions of one input at most have, those of `q`, `q − x`, `q − c`, `q − 2x` and
/// `q − 2c`, each less those before it, and what the shape of the clock, without its spike, adds to them. Where all pairs `(x, c)` occur the
/// second is the first of [`shares`]. Where few values of `c` do, `q − x` alone tells which candidates are possible,
/// and a part of what `shares` calls the clock is no more than that.
pub fn beyond(logits: &[f32], rows: &[Row]) -> ([f64; 5], f64) {
    let square = of_distance(logits, rows).1;
    let turns: Vec<Complex> =
        (0..P).map(|at| TAU * at as f64 / P as f64).map(|angle| [angle.cos(), angle.sin()]).collect();
    let pairs: Vec<[usize; 2]> = rows.iter().map(super::pair).collect();
    let least = 1e-6 * rows.len() as f64;
    let (mut lone, mut adds) = ([0.0; 5], Vec::new());
    // Half of the waves; the others are their conjugates.
    for wave in 1..=P / 2 {
        // What the function of `q − at` with this wave alone is, over the rows; `at` is `of[0] x + of[1] c`.
        let along = |of: [usize; 2]| -> Vec<Complex> {
            pairs.iter().map(|&[x, c]| turns[wave * (of[0] * x + of[1] * c) % P]).collect()
        };
        let transform = |scores: &[f32]| {
            scores.iter().enumerate().fold([0.0; 2], |sum: Complex, (candidate, &score)| {
                let [cos, sin] = turns[wave * candidate % P];
                [sum[0] + f64::from(score) * cos, sum[1] + f64::from(score) * sin]
            })
        };
        let mut scores: Vec<Complex> = logits.chunks(P).map(transform).collect();
        let mut clock = along([1, 1]);
        let mut directions: Vec<Vec<Complex>> = Vec::new();
        for (own, of) in lone.iter_mut().zip([[0, 0], [1, 0], [0, 1], [2, 0], [0, 2]]) {
            let mut direction = along(of);
            for other in &directions {
                taken(&mut direction, other);
            }
            let size = inner(&direction, &direction)[0];
            // The functions of an input that takes one or two values are among those before.
            if size > least {
                taken(&mut clock, &direction);
                *own += taken(&mut scores, &direction).iter().map(|part| part * part).sum::<f64>() * size;
                directions.push(direction);
            }
        }
        let size = inner(&clock, &clock)[0];
        adds.push((if size > least { taken(&mut scores, &clock) } else { [0.0; 2] }, size));
    }
    // A spike at the answer has the same coefficient in every wave.
    let spike = adds.iter().map(|(part, _)| part[0]).sum::<f64>() / adds.len() as f64;
    let adds: f64 = adds.iter().map(|(part, size)| ((part[0] - spike).powi(2) + part[1].powi(2)) * size).sum();
    let share = |part: f64| 2.0 * part / (P as f64 * square);
    (lone.map(share), share(adds))
}

/// The share of each of the 48 waves, `1` first, in the variance of a function of a residue.
pub fn powers(values: &[f64; P]) -> Vec<f64> {
    let power = |wave: usize| {
        let angle = |at: usize| TAU * (wave * at % P) as f64 / P as f64;
        let part =
            |turn: fn(f64) -> f64| values.iter().enumerate().map(|(at, value)| value * turn(angle(at))).sum::<f64>();
        part(f64::cos).powi(2) + part(f64::sin).powi(2)
    };
    let powers: Vec<f64> = (1..=P / 2).map(power).collect();
    let total: f64 = powers.iter().sum();
    powers.into_iter().map(|power| power / total).collect()
}

/// The waves by their powers, the largest first.
pub fn ranked(powers: &[f64]) -> Vec<usize> {
    let mut waves: Vec<usize> = (1..=powers.len()).collect();
    waves.sort_by(|&one, &other| powers[other - 1].total_cmp(&powers[one - 1]));
    waves
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{Divide, mix64};

    /// The shares of the scores `value(x, c, q)` on 4,096 triples.
    fn of(value: impl Fn(usize, usize, usize) -> f64) -> [f64; 2] {
        let rows = &Divide::new(1).seen[..4096];
        let scores = rows.iter().flat_map(|row| {
            let [x, c] = super::super::pair(row);
            (0..P).map(move |q| (x, c, q)).map(|(x, c, q)| value(x, c, q) as f32).collect::<Vec<_>>()
        });
        shares(&scores.collect::<Vec<_>>(), rows)
    }

    fn wave(x: usize, c: usize, q: usize) -> f64 {
        (TAU * (5 * (q + 2 * P - x - c) % P) as f64 / P as f64).cos()
    }

    /// Of variance 1/2, a draw of its own for each pair and candidate.
    fn table(x: usize, c: usize, q: usize) -> f64 {
        let draw = mix64((x * P * P + c * P + q) as u64) >> 40;
        (draw as f64 / 16777216.0 - 0.5) * 6f64.sqrt()
    }

    #[test]
    fn known_scores_have_their_shares() {
        let near = |got: [f64; 2], want: [f64; 2]| {
            assert!(got.iter().zip(want).all(|(got, want)| (got - want).abs() < 0.01), "{got:?} {want:?}");
        };
        // A wave is 1 at the answer, so its spike has (1 + 1/96) / (97/2) of it.
        let spike = (1.0 + 1.0 / 96.0) / 48.5;
        near(of(wave), [1.0 - spike, spike]);
        near(of(|x, c, q| f64::from(u8::from((x + c) % P == q))), [0.0, 1.0]);
        near(of(table), [0.0, 0.0]);
        near(of(|x, c, q| wave(x, c, q) + table(x, c, q)), [0.5 - spike / 2.0, spike / 2.0]);
        near(of(|x, _, q| ((q * x) % P) as f64), [0.0, 0.0]);
    }

    #[test]
    fn the_clock_adds_to_what_one_input_tells() {
        use super::super::choice::{Choice, Table};
        let near = |got: [f64; 2], want: [f64; 2], name: &str| {
            assert!(got.iter().zip(want).all(|(got, want)| (got - want).abs() < 0.015), "{name}: {got:?} {want:?}");
        };
        let read = |choice: Choice, value: &dyn Fn(usize, usize, usize) -> f64| {
            let rows = Table::new(choice).unwrap().sample(1, 4096);
            let scores = |row: &Row| {
                let [x, c] = super::super::pair(row);
                let values: Vec<f64> = (0..P).map(|q| value(x, c, q)).collect();
                let mean = values.iter().sum::<f64>() / P as f64;
                values.into_iter().map(move |value| (value - mean) as f32).collect::<Vec<_>>()
            };
            let (lone, adds) = beyond(&rows.iter().flat_map(scores).collect::<Vec<_>>(), &rows);
            [lone.iter().sum(), adds]
        };
        let spike = (1.0 + 1.0 / 96.0) / 48.5;
        let plain = Choice::plain(3);
        near(read(plain, &wave), [0.0, 1.0 - spike], "a wave on all pairs");
        near(read(plain, &|x, c, q| wave(x, c, q) + table(x, c, q)), [0.0, 0.5 - spike / 2.0], "a wave and a table");
        let columns = Choice { shifts: 24, hide: 0, triples: 105_936, ..plain };
        for (tilt, name) in [(0, "columns"), (96, "diagonals"), (1, "sums")] {
            let choice = Choice { tilt, ..columns };
            let mut occurs = [false; P];
            let seen = Table::new(choice).unwrap().seen;
            seen.iter().for_each(|row| occurs[choice.few(super::super::pair(row))] = true);
            assert_eq!(occurs.iter().filter(|&&is| is).count(), 24);
            // That the answer is one of the 24 that occur with this `x`.
            let hint = |x: usize, _: usize, q: usize| f64::from(u8::from(occurs[choice.few([x, (q + P - x) % P])]));
            near(read(choice, &hint), [1.0, 0.0], name);
            // Such a function has `|p̂(5)|²` of the clock's wave, `p` the shares of the values that occur. On the diagonals
            // both inputs have one, not orthogonal to the other.
            let part = |turn: fn(f64) -> f64| {
                let one = |at: usize| f64::from(u8::from(occurs[at])) * turn(TAU * (5 * at % P) as f64 / P as f64);
                (0..P).map(one).sum::<f64>() / 24.0
            };
            let one = part(f64::cos).powi(2) + part(f64::sin).powi(2);
            let got = read(choice, &wave);
            let known = if tilt == 96 { got[0] } else { one };
            assert!(known >= one);
            near(got, [known, (1.0 - known) * (1.0 - spike)], name);
        }
    }

    #[test]
    fn the_waves_are_ranked_by_power() {
        let values: [f64; P] = std::array::from_fn(|at| {
            let wave = |wave: usize| (TAU * (wave * at) as f64 / P as f64 + 0.3).cos();
            2.0 * wave(7) + wave(40) + 5.0
        });
        let powers = powers(&values);
        assert!((powers[6] - 0.8).abs() < 1e-9 && (powers[39] - 0.2).abs() < 1e-9);
        assert_eq!(ranked(&powers)[..2], [7, 40]);
    }
}
