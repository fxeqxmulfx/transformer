//! The rows of the table as functions of their numbers: what they say of the logarithms, and tables made to say it.
//!
//! `why division-first letters DIR[:UPDATE,UPDATE...]...` prints, of each model saved, the shares of the centered power of the rows
//! of the 96 nonzero numbers at their three strongest characters, and of all 97 rows at their three strongest additive waves, and how much
//! of the rows' mean square is that centered power.
//! Rows without any order give each of the 48 characters, with its conjugate, about 2.1%, the last 1.05%.

use super::reading::updates_of;
use super::readout::powers;
use crate::Result;
use crate::analysis::shape_of;
use crate::data::Random;
use crate::drift::saved;
use crate::model::{P, ROW_EPS, Shape, rms_norm};
use crate::spectral::ORDER;
use std::f64::consts::TAU;
use std::path::Path;

/// A table to start from in the place of the seed's own.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Letters {
    /// Characters of the numbers.
    Characters,
    /// The very same rows, dealt to the nonzero numbers in another order.
    Shuffled,
    /// Additive waves of the numbers.
    Waves,
}

impl Letters {
    pub(super) fn named(name: &str) -> Result<Self> {
        match name {
            "characters" => Ok(Letters::Characters),
            "shuffled" => Ok(Letters::Shuffled),
            "waves" => Ok(Letters::Waves),
            other => Err(format!("no table {other}: characters, shuffled or waves").into()),
        }
    }

    /// Puts half of the power of the rows of the 96 nonzero numbers of `weights` into [`FREQUENCIES`] characters or waves
    /// of the number, drawn by the seed with a random direction for each cosine and sine. The other half stays
    /// the seed's own row, and so does the row of 0. The rows keep their mean square of `1 / width`.
    pub(super) fn write(self, weights: &mut [f32], shape: Shape, seed: u64) {
        let width = shape.width;
        let mut random = Random(seed ^ 0x6c65747465727301);
        let mut numbers: Vec<usize> = (1..ORDER / 2).collect();
        random.shuffle(&mut numbers);
        let directions = random.normals(2 * FREQUENCIES * width, (width as f64).sqrt().recip());
        let mut order: Vec<usize> = (0..ORDER).collect();
        let mut dealt = order.clone();
        random.shuffle(&mut dealt);
        if self == Letters::Shuffled {
            order = dealt;
        }
        for (log, &number) in powers().iter().enumerate() {
            let row = &mut weights[number * width..][..width];
            row.iter_mut().for_each(|value| *value *= 0.5f32.sqrt());
            for (at, frequency) in numbers[..FREQUENCIES].iter().enumerate() {
                let turns = match self {
                    Letters::Waves => (frequency * number % P) as f64 / P as f64,
                    _ => (frequency * order[log] % ORDER) as f64 / ORDER as f64,
                };
                let (sine, cosine) = (TAU * turns).sin_cos();
                let (along, across) = directions[2 * at * width..][..2 * width].split_at(width);
                // Each frequency has mean square `1 / width` over its period.
                let scale = (2.0 * FREQUENCIES as f64).sqrt().recip();
                for (entry, value) in row.iter_mut().enumerate() {
                    let wave = cosine * f64::from(along[entry]) + sine * f64::from(across[entry]);
                    *value += (scale * wave) as f32;
                }
            }
        }
    }
}

/// How many characters or waves a made table has.
const FREQUENCIES: usize = 4;

/// `cos` and `sin` of the frequency `frequency` over `period` at each place.
fn turns(frequency: usize, period: usize) -> Vec<[f64; 2]> {
    (0..period)
        .map(|at| {
            let (sine, cosine) = (TAU * (frequency * at % period) as f64 / period as f64).sin_cos();
            [cosine, sine]
        })
        .collect()
}

/// The sums of `rows` with the cosine and with the sine of `turns`, a number for each entry of a row.
fn sums(rows: &[Vec<f64>], turns: &[[f64; 2]]) -> [Vec<f64>; 2] {
    let mut sums = [vec![0f64; rows[0].len()], vec![0f64; rows[0].len()]];
    for (row, turn) in rows.iter().zip(turns) {
        for (part, sum) in sums.iter_mut().enumerate() {
            sum.iter_mut().zip(row).for_each(|(sum, one)| *sum += turn[part] * one);
        }
    }
    sums
}

/// How often a frequency counts, with its mirror.
fn mirrored(frequency: usize, period: usize) -> f64 {
    if 2 * frequency == period { 1.0 } else { 2.0 }
}

/// The centered power of `rows`.
fn spread(rows: &[Vec<f64>]) -> f64 {
    let mean = |entry: usize| rows.iter().map(|row| row[entry]).sum::<f64>() / rows.len() as f64;
    (0..rows[0].len())
        .map(|entry| (entry, mean(entry)))
        .fold(0.0, |total, (entry, mean)| total + rows.iter().map(|row| (row[entry] - mean).powi(2)).sum::<f64>())
}

/// The share of the centered power of `rows` at each frequency from 1 to half of their number, with its mirror.
fn spectrum(rows: &[Vec<f64>]) -> Vec<f64> {
    let (period, total) = (rows.len(), spread(rows));
    (1..=period / 2)
        .map(|frequency| {
            let power: f64 = sums(rows, &turns(frequency, period)).iter().flatten().map(|one| one * one).sum();
            power * mirrored(frequency, period) / (period as f64 * total)
        })
        .collect()
}

/// The row of `number` as the network reads it.
fn normalized(weights: &[f32], shape: Shape, number: usize) -> Vec<f64> {
    let row = &weights[number * shape.width..][..shape.width];
    rms_norm(&row.iter().map(|&one| f64::from(one)).collect::<Vec<_>>(), ROW_EPS)
}

/// The shares of the characters 1 to 48 in the normalized rows of the nonzero numbers, and of the additive waves
/// 1 to 48 in those of all the numbers.
pub(super) fn spectra(weights: &[f32], shape: Shape) -> [Vec<f64>; 2] {
    [powers(), (0..P).collect()]
        .map(|numbers| spectrum(&numbers.iter().map(|&number| normalized(weights, shape, number)).collect::<Vec<_>>()))
}

/// The share of the mean square of the normalized rows that they do not all share.
pub(super) fn apart(weights: &[f32], shape: Shape) -> f64 {
    let rows: Vec<Vec<f64>> = (0..P).map(|number| normalized(weights, shape, number)).collect();
    spread(&rows) / rows.iter().flatten().map(|one| one * one).sum::<f64>()
}

/// What the characters of the nonzero numbers have of the centered power of their normalized rows beyond the share `most` each, half of
/// it for 48, which is its own conjugate: a row for each logarithm, and the share of the power that they are.
pub(super) fn beyond(weights: &[f32], shape: Shape, most: f64) -> (Vec<Vec<f64>>, f64) {
    let rows: Vec<Vec<f64>> = powers().iter().map(|&number| normalized(weights, shape, number)).collect();
    let mut parts = vec![vec![0f64; shape.width]; ORDER];
    for (at, share) in spectrum(&rows).into_iter().enumerate() {
        let (turns, counted) = (turns(at + 1, ORDER), mirrored(at + 1, ORDER));
        let most = most * counted / 2.0;
        if share <= most {
            continue;
        }
        let [along, across] = sums(&rows, &turns);
        let scale = counted / ORDER as f64 * (1.0 - (most / share).sqrt());
        for (part, [cosine, sine]) in parts.iter_mut().zip(&turns) {
            for (entry, value) in part.iter_mut().enumerate() {
                *value += scale * (cosine * along[entry] + sine * across[entry]);
            }
        }
    }
    let share = parts.iter().flatten().map(|one| one * one).sum::<f64>() / spread(&rows);
    (parts, share)
}

/// Takes `parts`, a row for each logarithm, from the normalized rows of the numbers with the logarithms `order`. Every row keeps its size.
pub(super) fn take(weights: &mut [f32], shape: Shape, parts: &[Vec<f64>], order: &[usize]) {
    let powers = powers();
    for (part, &log) in parts.iter().zip(order) {
        let number = powers[log];
        let less: Vec<f64> =
            normalized(weights, shape, number).iter().zip(part).map(|(one, part)| one - part).collect();
        let row = &mut weights[number * shape.width..][..shape.width];
        let square: f64 = row.iter().map(|&one| f64::from(one).powi(2)).sum();
        let scale = (square / less.iter().map(|one| one * one).sum::<f64>()).sqrt();
        row.iter_mut().zip(less).for_each(|(to, one)| *to = (one * scale) as f32);
    }
}

pub(super) fn run(args: &[String]) -> Result<()> {
    for directory in args {
        let (path, updates) = match directory.split_once(':') {
            Some((path, updates)) => {
                (Path::new(path), updates.split(',').map(str::parse).collect::<std::result::Result<_, _>>()?)
            }
            None => (Path::new(directory), updates_of(Path::new(directory))?),
        };
        let shape = shape_of(path)?.0;
        for update in updates {
            let weights = saved(path, shape, update)?;
            let told = spectra(&weights, shape).map(|shares| {
                let mut ranked: Vec<(usize, f64)> = shares.into_iter().enumerate().collect();
                ranked.sort_by(|one, other| other.1.total_cmp(&one.1));
                let of = |(at, share): &(usize, f64)| format!("{:>2}: {:4.1}%", at + 1, 100.0 * share);
                ranked[..3].iter().map(of).collect::<Vec<_>>().join("  ")
            });
            println!(
                "{} {update:>6}  characters {}   waves {}   apart {:.3}",
                path.display(),
                told[0],
                told[1],
                apart(&weights, shape)
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::initial;

    /// The seed's own rows have no order; the made tables have half of their power in four characters, in four waves
    /// or, dealt in another order, in nothing, and the three keep the size of the rows.
    #[test]
    fn the_made_tables_say_what_their_name_says() {
        let shape = Shape::new(128, 4, 128, 4);
        let own = initial(3, shape);
        let four = |shares: &[f64]| {
            let mut sorted = shares.to_vec();
            sorted.sort_by(|one, other| other.total_cmp(one));
            sorted[..4].iter().sum::<f64>()
        };
        let read = |weights: &[f32]| spectra(weights, shape).map(|shares| four(&shares));
        assert!(read(&own).iter().all(|&share| share < 0.12), "{:?}", read(&own));
        let sum: f64 = spectra(&own, shape)[0].iter().sum();
        assert!((sum - 1.0).abs() < 1e-9, "{sum}");
        for letters in [Letters::Characters, Letters::Shuffled, Letters::Waves] {
            let mut weights = own.clone();
            letters.write(&mut weights, shape, 3);
            let [characters, waves] = read(&weights);
            let high = |share: f64| (0.45..0.65).contains(&share);
            assert_eq!((high(characters), high(waves)), (letters == Letters::Characters, letters == Letters::Waves));
            assert!(characters.max(waves) < 0.65 && characters.min(waves) < 0.2, "{letters:?} {characters} {waves}");
            let square = |weights: &[f32]| weights[..P * 128].iter().map(|&one| f64::from(one).powi(2)).sum::<f64>();
            assert!((square(&weights) / square(&own) - 1.0).abs() < 0.1);
            // Only the table changes, and not the row of 0.
            assert_eq!(weights[..128], own[..128]);
            assert_eq!(weights[P * 128..], own[P * 128..]);
        }
    }

    /// The cap takes the four characters of a made table, an eighth of the power each, down to it and nothing else, and leaves rows without order, whose characters
    /// are below it, as they are. The same parts taken from the rows of other numbers leave the four where they were.
    #[test]
    fn the_cap_takes_the_characters_down_to_it() {
        let shape = Shape::new(128, 4, 128, 4);
        let own = initial(3, shape);
        assert_eq!(beyond(&own, shape, 0.05).1, 0.0);
        let mut made = own.clone();
        Letters::Characters.write(&mut made, shape, 3);
        let (parts, share) = beyond(&made, shape, 0.026);
        let highest = |weights: &[f32]| spectra(weights, shape)[0].iter().copied().fold(0.0, f64::max);
        assert!((0.12..0.25).contains(&share) && highest(&made) > 0.1, "{share} {}", highest(&made));
        let (mut capped, mut dealt) = (made.clone(), made.clone());
        let order: Vec<usize> = (0..ORDER).collect();
        // A step makes the shares of a smaller whole, so the first one stops a little above the cap.
        for _ in 0..6 {
            let parts = beyond(&capped, shape, 0.026).0;
            take(&mut capped, shape, &parts, &order);
        }
        assert!(highest(&capped) < 0.027, "{}", highest(&capped));
        let mut other = order.clone();
        Random(5).shuffle(&mut other);
        take(&mut dealt, shape, &parts, &other);
        assert!(highest(&dealt) > 0.06, "{}", highest(&dealt));
        let square = |weights: &[f32], number: usize| -> f64 {
            weights[number * 128..][..128].iter().map(|&one| f64::from(one).powi(2)).sum()
        };
        assert!((0..P).all(|number| (square(&capped, number) / square(&made, number) - 1.0).abs() < 1e-4));
        assert_eq!((&capped[..128], &capped[P * 128..]), (&made[..128], &made[P * 128..]));
        // Character 48 is one real function, which chance gives half as much.
        let sign = |weights: &[f32]| spectra(weights, shape)[0][47];
        assert!(sign(&own) < 0.015, "{}", sign(&own));
    }
}
