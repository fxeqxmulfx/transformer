//! The waves of a model: the additive spectrum of the table's rows and of the clock.
//!
//! The clock is `F(d)`, the mean over all pairs `(x, c)` of the score of the candidate `d` past the answer. It
//! is read from [`DENOMINATORS`] denominators `b` of each of the 9,409 pairs, in place of all 96: a function of `x`, `c` and
//! `q` falls out of the mean exactly, as over the whole table, and only what depends on `a` and `b` beyond `x` leaves
//! noise.

use crate::Result;
use crate::analysis::shape_of;
use crate::data::Random;
use crate::drift::saved;
use crate::model::{self, P, Shape};
use crate::why::clock_waves::forward::Forward;
use serde_json::json;
use std::f64::consts::TAU;
use std::io::Write;
use std::path::Path;

/// The frequencies from 1 to 48, each with its mirror.
pub(super) const FREQUENCIES: usize = (P - 1) / 2;
/// Denominators read of each pair.
pub(super) const DENOMINATORS: usize = 4;

/// The windows `[a, b, c]` read, by `x`, then `c`, then their denominators.
pub(super) fn windows() -> Vec<[u32; 3]> {
    let mut random = Random(0x636c6f636b776176);
    let mut windows = Vec::with_capacity(P * P * DENOMINATORS);
    for x in 0..P {
        for c in 0..P {
            for _ in 0..DENOMINATORS {
                let b = 1 + random.below(P - 1);
                windows.push([(x * b % P) as u32, b as u32, c as u32]);
            }
        }
    }
    windows
}

/// The file that a run whose denominators are called by their inverses has beside its weights.
pub(super) const INVERSES: &str = "denominators-are-inverses.txt";

/// The [`windows`] as the run of `dir` calls the numbers.
pub(super) fn windows_of(dir: &Path) -> Result<Vec<[u32; 3]>> {
    let (inverse, renamed) = (crate::data::inverses(), dir.join(INVERSES).try_exists()?);
    let name = |b: u32| if renamed { inverse[b as usize] } else { b };
    Ok(windows().into_iter().map(|[a, b, c]| [a, name(b), c]).collect())
}

/// The mean scores `G(x, c, q)` over the denominators read, less each triple's mean over the candidates, and the mean square of
/// the noise that reading some denominators in place of all leaves in them.
pub(super) fn means(logits: &[f32]) -> (Vec<f64>, f64) {
    let mut noise = 0.0;
    let mut means = Vec::with_capacity(P * P * P);
    let count = DENOMINATORS as f64;
    for rows in logits.chunks(DENOMINATORS * P) {
        let centred: Vec<f64> = rows
            .chunks(P)
            .flat_map(|row| {
                let level = row.iter().map(|&score| f64::from(score)).sum::<f64>() / P as f64;
                row.iter().map(move |&score| f64::from(score) - level)
            })
            .collect();
        for q in 0..P {
            let of = |window: usize| centred[window * P + q];
            let mean = (0..DENOMINATORS).map(of).sum::<f64>() / count;
            noise += (0..DENOMINATORS).map(|window| (of(window) - mean).powi(2)).sum::<f64>() / (count - 1.0) / count;
            means.push(mean);
        }
    }
    (means, noise / (P * P * P) as f64)
}

/// The cosine and sine sums `Σ v(n) e^(−2πi k n / 97)` of each frequency `k` from 1 to 48.
pub(super) fn transform(values: &[f64]) -> Vec<(f64, f64)> {
    (1..=FREQUENCIES)
        .map(|frequency| {
            values.iter().enumerate().fold((0.0, 0.0), |(real, imaginary), (at, value)| {
                let angle = TAU * (frequency * at % P) as f64 / P as f64;
                (real + value * angle.cos(), imaginary - value * angle.sin())
            })
        })
        .collect()
}

/// What is read of the mean scores `G(x, c, q)`: the clock, and the mean squares over the pairs and the candidates of
/// the clock's shape over the wrong candidates and of the table of the pairs, as `spectral` defines them.
pub(super) struct Clock {
    pub(super) clock: Vec<f64>,
    pub(super) shape: f64,
    pub(super) table: f64,
    pub(super) all: f64,
}

impl Clock {
    /// Of the means and their noise, which is all but wholly in the table.
    pub(super) fn of(mean: &[f64], noise: f64) -> Self {
        let (each, cells) = (P as f64, (P * P) as f64);
        // The tables of two coordinates, each a mean over the third: of `(x, q)`, `(c, q)`, `(s, q)`, `(x, q − c)` and
        // `(c, q − x)`.
        let mut tables = vec![vec![0.0; P * P]; 5];
        let mut clock = vec![0.0; P];
        for x in 0..P {
            for c in 0..P {
                let answer = (x + c) % P;
                for (q, value) in mean[(x * P + c) * P..][..P].iter().enumerate() {
                    clock[(q + P - answer) % P] += value / cells;
                    let places = [(x, q), (c, q), (answer, q), (x, (q + P - c) % P), (c, (q + P - x) % P)];
                    tables.iter_mut().zip(places).for_each(|(table, (row, at))| table[row * P + at] += value / each);
                }
            }
        }
        // The functions of `q`, of `q − c` and of `q − x` alone are each in two of the tables.
        let square = |values: &[f64]| values.iter().map(|value| value * value).sum::<f64>() / values.len() as f64;
        let columns = |table: &[f64]| -> Vec<f64> {
            (0..P).map(|at| (0..P).map(|row| table[row * P + at]).sum::<f64>() / each).collect()
        };
        let all = square(mean) - noise;
        let clocks = square(&clock);
        let candidate = square(&columns(&tables[0]));
        let (of_shift, of_quotient) = (square(&columns(&tables[3])), square(&columns(&tables[4])));
        // By orthogonality: `q`, `xq`, `cq`, `sq` less the clock, and the two differences less theirs.
        let known = square(&tables[0]) + square(&tables[1]) - candidate + square(&tables[2]) - candidate - clocks
            + square(&tables[3])
            - of_shift
            - clocks
            + square(&tables[4])
            - of_quotient
            - clocks
            + clocks;
        let wrong = clock[1..].iter().sum::<f64>() / (each - 1.0);
        let shape = clock[1..].iter().map(|value| (value - wrong).powi(2)).sum::<f64>() / each;
        Clock { shape, table: all - known, all, clock }
    }

    /// The amplitude of each wave `cos(2π k d / 97)` in the clock, positive when it is highest at the answer.
    pub(super) fn waves(&self) -> Vec<f64> {
        transform(&self.clock).iter().map(|(real, _)| 2.0 * real / P as f64).collect()
    }

    /// The same of `sin(2π k d / 97)`.
    pub(super) fn sines(&self) -> Vec<f64> {
        transform(&self.clock).iter().map(|(_, imaginary)| -2.0 * imaginary / P as f64).collect()
    }
}

/// The share of the variance over the 97 numbers that each frequency holds of the normalized rows.
pub(super) fn row_powers(weights: &[f32], shape: Shape) -> Vec<f64> {
    let weights: Vec<f64> = weights[..P * shape.width].iter().map(|&weight| f64::from(weight)).collect();
    let rows = model::rows(&weights, shape);
    let mut powers = vec![0.0; FREQUENCIES];
    for channel in 0..shape.width {
        let column: Vec<f64> = rows.iter().map(|row| row[channel]).collect();
        powers
            .iter_mut()
            .zip(transform(&column))
            .for_each(|(power, (real, imaginary))| *power += real * real + imaginary * imaginary);
    }
    let total: f64 = powers.iter().sum();
    powers.iter().map(|power| power / total).collect()
}

/// The clock of the model of `weights`.
pub(super) fn clock_of(weights: &[f32], shape: Shape, windows: &[[u32; 3]]) -> Clock {
    let (mean, noise) = means(&Forward::new(weights, shape).scores(windows));
    Clock::of(&mean, noise)
}

/// The updates of the weights saved in `dir`, in order.
pub(super) fn updates_of(dir: &Path) -> Result<Vec<usize>> {
    let mut updates = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let name = entry?.file_name().to_string_lossy().into_owned();
        if let Some(update) = name.strip_prefix("weights-").and_then(|rest| rest.strip_suffix(".f32")) {
            updates.push(update.parse()?);
        }
    }
    updates.sort_unstable();
    Ok(updates)
}

/// `read OUT.jsonl DIR[:UPDATE,...]...`: of every model a line with the powers of its rows, `rows`, the amplitudes of
/// the clock's waves, `cosines` and `sines`, and the mean squares of the clock's `shape`, of the `table` of the pairs and of
/// `all`.
pub fn read(args: &[String]) -> Result<()> {
    let [out, sources @ ..] = args else { return Err("usage: read OUT.jsonl DIR[:UPDATE,...]...".into()) };
    let mut file = std::io::BufWriter::new(std::fs::File::create(out)?);
    let rounded = |values: Vec<f64>| -> Vec<f64> { values.iter().map(|value| (value * 1e6).round() / 1e6).collect() };
    for source in sources {
        let (dir, updates) = match source.split_once(':') {
            Some((dir, updates)) => (dir, updates.split(',').map(str::parse).collect::<std::result::Result<_, _>>()?),
            None => (source.as_str(), updates_of(Path::new(source))?),
        };
        let shape = shape_of(Path::new(dir))?.0;
        let windows = windows_of(Path::new(dir))?;
        for update in updates {
            let weights = saved(Path::new(dir), shape, update)?;
            let clock = clock_of(&weights, shape, &windows);
            let line = json!({"run": dir, "update": update, "rows": rounded(row_powers(&weights, shape)),
                "cosines": rounded(clock.waves()), "sines": rounded(clock.sines()), "answer": clock.clock[0],
                "shape": clock.shape, "table": clock.table, "all": clock.all});
            writeln!(file, "{line}")?;
        }
        file.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Scores made of two waves of the clock, a table of the pairs, and functions of `(x, q)` and `(c, q − x)`: the
    /// reading finds each.
    #[test]
    fn a_planted_clock_is_read() {
        let mut random = Random(5);
        let mut noise = || random.unit() - 0.5;
        let by_quotient: Vec<f64> = (0..P * P).map(|_| noise()).collect();
        let by_difference: Vec<f64> = (0..P * P).map(|_| noise()).collect();
        let table: Vec<f64> = (0..P * P * P).map(|_| 6.0 * noise()).collect();
        let mut mean = vec![0.0; P * P * P];
        for x in 0..P {
            for c in 0..P {
                for q in 0..P {
                    let turn = |frequency: usize| (TAU * (frequency * (q + 2 * P - x - c) % P) as f64 / P as f64).cos();
                    mean[(x * P + c) * P + q] = 3.0 * turn(13)
                        + 2.0 * turn(42)
                        + table[(x * P + c) * P + q]
                        + by_quotient[x * P + q]
                        + by_difference[c * P + (q + P - x) % P];
                }
                let row = &mut mean[(x * P + c) * P..][..P];
                let level = row.iter().sum::<f64>() / P as f64;
                row.iter_mut().for_each(|value| *value -= level);
            }
        }
        let clock = Clock::of(&mean, 0.0);
        for (at, wave) in clock.waves().iter().enumerate() {
            let wanted = [(13, 3.0), (42, 2.0)]
                .iter()
                .find(|(frequency, _)| *frequency == at + 1)
                .map_or(0.0, |(_, size)| *size);
            assert!((wave - wanted).abs() < 0.03, "frequency {}: {wave}", at + 1);
        }
        assert!(clock.sines().iter().all(|wave| wave.abs() < 0.03));
        // The table's cells have the variance 36 / 12, of which the five tables of two coordinates and the mean over the
        // candidates take a 97th each.
        assert!((clock.table - 3.0 * (1.0 - 6.0 / 97.0)).abs() < 0.05, "{}", clock.table);
        let whole = (9.0 + 4.0) / 2.0;
        assert!((clock.shape / (whole - 25.0 / 97.0) - 1.0).abs() < 0.03, "{}", clock.shape);
    }

    /// A row that is a wave of one frequency has all its power there, and the rows of the start spread it evenly.
    #[test]
    fn the_powers_of_the_rows_are_read() {
        let shape = Shape::new(32, 2, 64, 1);
        let mut weights = vec![0f32; shape.parameters()];
        for number in 0..P {
            for channel in 0..32 {
                let angle = TAU * (7 * number) as f64 / P as f64 + channel as f64;
                weights[number * 32 + channel] = angle.cos() as f32;
            }
        }
        let powers = row_powers(&weights, shape);
        assert!(powers[6] > 0.95, "{}", powers[6]);
        let even = row_powers(&crate::data::initial(3, Shape::new(128, 4, 128, 4)), Shape::new(128, 4, 128, 4));
        assert!((even.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        assert!(even.iter().all(|power| (0.01..0.035).contains(power)));
    }

    /// Every pair `(x, c)` comes with its denominators, and `a = x b`.
    #[test]
    fn the_windows_cover_the_pairs() {
        let windows = windows();
        assert_eq!(windows.len(), P * P * DENOMINATORS);
        for (at, &[a, b, c]) in windows.iter().enumerate() {
            let (x, shift) = (at / DENOMINATORS / P, at / DENOMINATORS % P);
            assert!(b > 0 && c as usize == shift && a as usize == x * b as usize % P);
        }
    }
}
