//! `why feedback-loop parts NAME=DIR:UPDATE...`: what the scores of saved models hold beside the clock that the springs see, on the
//! processor alone. A spring sees the mean over the rows, one function of `q − x − c`. A clock whose size or phase hangs on
//! `x` has no such mean and passes it by.
//!
//! The scores of [`DRAWS`] triples of each pair `(x, c)`, less their mean over the candidates `q`, are averaged and transformed
//! over `(Z/97)³`. A frequency `(of x, of c, of q)` falls into one of [`CLASSES`]. The program prints the root mean square of each
//! class and how far the tables of the models go together.
//!
//! After the program that the reviewer of this track wrote.

use crate::Result;
use crate::analysis::{shape_of, weights_of};
use crate::data::Random;
use crate::model::{P, rows, scores, trace};
use std::f64::consts::TAU;
use std::path::Path;

/// Triples of a pair that are read, and the threads that read them.
const DRAWS: usize = 6;
const THREADS: usize = 6;

/// The clock, functions of `x` and `q − c`, of `c` and `q − x`, of `x + c` and `q`, of `q` with `x` or `c` alone, and all others.
const CLASSES: [&str; 6] = ["clock", "clock by x", "clock by c", "of the sum", "of one", "table"];
const TABLE: usize = 5;

/// The class of a wave, none for the frequency 0 of the candidate, which the scores do not have.
fn class([of_x, of_c, of_q]: [usize; 3]) -> Option<usize> {
    let against = (P - of_q) % P;
    let class = match (of_x == against, of_c == against) {
        _ if of_q == 0 => return None,
        (true, true) => 0,
        _ if of_x == 0 || of_c == 0 => 4,
        (false, true) => 1,
        (true, false) => 2,
        _ if of_x == of_c => 3,
        _ => TABLE,
    };
    Some(class)
}

/// `work` of `0..P` on [`THREADS`] threads, in order.
fn over_values<T: Send>(work: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let take = || {
        let value = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        (value < P).then(|| (value, work(value)))
    };
    let mut done: Vec<(usize, T)> = std::thread::scope(|scope| {
        let workers: Vec<_> =
            (0..THREADS).map(|_| scope.spawn(|| std::iter::from_fn(&take).collect::<Vec<_>>())).collect();
        workers.into_iter().flat_map(|worker| worker.join().unwrap()).collect()
    });
    done.sort_by_key(|one| one.0);
    done.into_iter().map(|one| one.1).collect()
}

/// The transform of a field on `(Z/97)³`, by the frequencies in the order of its places, divided by their number: `[real, imaginary]`.
fn transform(field: &[f64]) -> Vec<[f64; 2]> {
    let turns: Vec<[f64; 2]> = (0..P)
        .map(|step| {
            let (sine, cosine) = (TAU * step as f64 / P as f64).sin_cos();
            [cosine, -sine]
        })
        .collect();
    let mut now: Vec<[f64; 2]> = field.iter().map(|&value| [value, 0.0]).collect();
    // Each turn transforms the last place and makes it the first.
    for _ in 0..3 {
        let one = |row: &[[f64; 2]], frequency: usize| {
            let mut sum = [0.0; 2];
            for (at, value) in row.iter().enumerate() {
                let turn = turns[frequency * at % P];
                sum[0] += (value[0] * turn[0] - value[1] * turn[1]) / P as f64;
                sum[1] += (value[0] * turn[1] + value[1] * turn[0]) / P as f64;
            }
            sum
        };
        now = over_values(|frequency| now.chunks(P).map(|row| one(row, frequency)).collect::<Vec<_>>()).concat();
    }
    now
}

/// The mean scores of the pairs, `x`, `c` and candidate by candidate, less the mean of each row.
fn field(weights: &[f64], shape: crate::model::Shape) -> Vec<f64> {
    let table = rows(weights, shape);
    let of = |x: usize| {
        let mut out = Vec::with_capacity(P * P);
        for c in 0..P {
            let mut random = Random((x * P + c) as u64 ^ 0x7061697273);
            let mut sums = vec![0.0; P];
            for _ in 0..DRAWS {
                let b = 1 + random.below(P - 1);
                let window = [(x * b % P) as u32, b as u32, c as u32];
                let row = scores(&table, &trace(weights, shape, &window).states[2 * shape.layers][2]);
                let mean = row.iter().sum::<f64>() / P as f64;
                sums.iter_mut().zip(&row).for_each(|(sum, value)| *sum += (value - mean) / DRAWS as f64);
            }
            out.extend(sums);
        }
        out
    };
    over_values(of).concat()
}

/// The mean square of each class.
fn squares(waves: &[[f64; 2]]) -> [f64; CLASSES.len()] {
    let mut squares = [0.0; CLASSES.len()];
    for (at, value) in waves.iter().enumerate() {
        if let Some(class) = class([at / (P * P), at / P % P, at % P]) {
            squares[class] += value[0] * value[0] + value[1] * value[1];
        }
    }
    squares
}

pub fn parts(models: &[String]) -> Result<()> {
    let mut tables: Vec<(&str, Vec<[f64; 2]>)> = Vec::new();
    for model in models {
        let usage = "why feedback-loop parts: NAME=DIR:UPDATE...";
        let (name, place) = model.split_once('=').ok_or(usage)?;
        let (dir, update) = place.rsplit_once(':').ok_or(usage)?;
        let shape = shape_of(Path::new(dir))?.0;
        let mut waves = transform(&field(&weights_of(Path::new(dir), update.parse()?, shape)?, shape));
        let each: String = CLASSES
            .iter()
            .zip(squares(&waves))
            .map(|(class, square)| format!("  {class} {:.3}", square.sqrt()))
            .collect();
        println!("{name:20}{each}");
        for (at, value) in waves.iter_mut().enumerate() {
            if class([at / (P * P), at / P % P, at % P]) != Some(TABLE) {
                *value = [0.0; 2];
            }
        }
        tables.push((name, waves));
    }
    println!("cosines of the tables");
    let inner = |one: &[[f64; 2]], other: &[[f64; 2]]| {
        one.iter().zip(other).map(|(one, other)| one[0] * other[0] + one[1] * other[1]).sum::<f64>()
    };
    for (name, one) in &tables {
        let cosine = |other: &[[f64; 2]]| inner(one, other) / (inner(one, one) * inner(other, other)).sqrt();
        let each: String = tables.iter().map(|(_, other)| format!(" {:5.2}", cosine(other))).collect();
        println!("{name:20}{each}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Waves of known size go to their classes: a clock, one that turns its sign with `x`, a function of `x` and `q`, one of
    /// `x + c` and `q`, and one of the table.
    #[test]
    fn waves_go_to_their_classes() {
        let wave = |at: usize| (TAU * (at % P) as f64 / P as f64).cos();
        let value = |at: usize| {
            let (x, c, q) = (at / (P * P), at / P % P, at % P);
            let distance = q + 2 * P - x - c;
            2.0 * wave(5 * distance)
                + 0.5 * wave(3 * x) * wave(7 * distance)
                + 1.5 * wave(2 * (q + x))
                + 0.8 * wave(4 * (x + c) + 9 * q)
                + 0.6 * wave(4 * x + 5 * c + 6 * q)
        };
        let field: Vec<f64> = (0..P * P * P).map(value).collect();
        let want = [2.0, 0.5 * 0.5 / 4.0, 0.0, 0.8 * 0.8 / 2.0, 1.5 * 1.5 / 2.0, 0.6 * 0.6 / 2.0];
        let got = squares(&transform(&field));
        assert!(got.iter().zip(want).all(|(got, want)| (got - want).abs() < 1e-9), "{got:?} for {want:?}");
    }
}
