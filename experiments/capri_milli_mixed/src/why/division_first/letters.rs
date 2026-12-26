//! The rows of the table as functions of their numbers: what they say of the logarithms, and tables made to say it.
//!
//! `why division-first letters DIR[:UPDATE,UPDATE...]...` prints, of each model saved, the shares of the centered power of the rows
//! of the 96 nonzero numbers at their three strongest characters, and of all 97 rows at their three strongest additive waves.
//! Rows without any order give each of the 48 characters, with its conjugate, about 2.1%, the last 1.05%.

use super::reading::updates_of;
use super::shares::powers;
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

/// The share of the centered power of `rows` at each frequency from 1 to half of their number, with its mirror.
fn spectrum(rows: &[Vec<f64>]) -> Vec<f64> {
    let (period, width) = (rows.len(), rows[0].len());
    let mut mean = vec![0f64; width];
    rows.iter().for_each(|row| mean.iter_mut().zip(row).for_each(|(sum, one)| *sum += one / period as f64));
    let total: f64 = rows.iter().flat_map(|row| row.iter().zip(&mean).map(|(one, mean)| (one - mean).powi(2))).sum();
    (1..=period / 2)
        .map(|frequency| {
            let (mut real, mut imaginary) = (vec![0f64; width], vec![0f64; width]);
            for (at, row) in rows.iter().enumerate() {
                let (sine, cosine) = (TAU * (frequency * at % period) as f64 / period as f64).sin_cos();
                for (entry, one) in row.iter().enumerate() {
                    real[entry] += cosine * one;
                    imaginary[entry] += sine * one;
                }
            }
            let power: f64 = real.iter().chain(&imaginary).map(|one| one * one).sum();
            power * if 2 * frequency == period { 1.0 } else { 2.0 } / (period as f64 * total)
        })
        .collect()
}

/// The shares of the characters 1 to 48 in the normalized rows of the nonzero numbers, and of the additive waves
/// 1 to 48 in those of all the numbers.
pub(super) fn spectra(weights: &[f32], shape: Shape) -> [Vec<f64>; 2] {
    let row = |number: usize| -> Vec<f64> {
        let row = &weights[number * shape.width..][..shape.width];
        rms_norm(&row.iter().map(|&one| f64::from(one)).collect::<Vec<_>>(), ROW_EPS)
    };
    [powers().iter().map(|&number| row(number)).collect::<Vec<_>>(), (0..P).map(row).collect()]
        .map(|rows| spectrum(&rows))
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
            let told = spectra(&saved(path, shape, update)?, shape).map(|shares| {
                let mut ranked: Vec<(usize, f64)> = shares.into_iter().enumerate().collect();
                ranked.sort_by(|one, other| other.1.total_cmp(&one.1));
                let of = |(at, share): &(usize, f64)| format!("{:>2}: {:4.1}%", at + 1, 100.0 * share);
                ranked[..3].iter().map(of).collect::<Vec<_>>().join("  ")
            });
            println!("{} {update:>6}  characters {}   waves {}", path.display(), told[0], told[1]);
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
}
