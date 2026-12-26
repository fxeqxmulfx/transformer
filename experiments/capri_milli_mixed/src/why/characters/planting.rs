//! `why characters plant FROM:UPDATE INTO FACTOR CHARACTER,CHARACTER... [noise SEED]` writes a start of
//! `recipe --from INTO:UPDATE`: the model of `FROM` at the update with those characters of its table changed, all else
//! the same bit for bit. The part of the 96 normalized rows of the numbers that are not 0 which lies in the
//! characters, each with its mirror, is multiplied by the factor (0 takes it away), then each row gets its old
//! length back. A FACTOR `share:S` brings each of the characters to the share `S` of the table's power in place of a common
//! factor. With `noise SEED` the rows get normal noise in place of that, as long as the change that the factor makes: the
//! control of the same size.

use super::reading::{ORDER, character_powers};
use crate::Result;
use crate::analysis::{logs, shape_of, weights_of};
use crate::data::Random;
use crate::model::{self, P};
use std::f64::consts::TAU;
use std::path::Path;

/// The part of the rows of the numbers 1 to 96 that lies in the characters, each with its mirror; 0 for the number 0.
fn part_in(rows: &[Vec<f64>], characters: &[usize], logarithms: &[usize]) -> Vec<Vec<f64>> {
    let channels = rows[0].len();
    let mut part = vec![vec![0.0; channels]; P];
    for &character in characters {
        let scale = if 2 * character == ORDER { 1.0 } else { 2.0 } / ORDER as f64;
        let angle = |number: usize| TAU * (character * logarithms[number] % ORDER) as f64 / ORDER as f64;
        let (mut cosine_sums, mut sine_sums) = (vec![0.0; channels], vec![0.0; channels]);
        for number in 1..P {
            for channel in 0..channels {
                cosine_sums[channel] += scale * rows[number][channel] * angle(number).cos();
                sine_sums[channel] += scale * rows[number][channel] * angle(number).sin();
            }
        }
        for number in 1..P {
            for channel in 0..channels {
                part[number][channel] +=
                    cosine_sums[channel] * angle(number).cos() + sine_sums[channel] * angle(number).sin();
            }
        }
    }
    part
}

fn length(row: &[f64]) -> f64 {
    row.iter().map(|value| value * value).sum::<f64>().sqrt()
}

/// The rows with `change` added to each, brought back to the lengths that they had.
fn changed(rows: &[Vec<f64>], change: &[Vec<f64>]) -> Vec<Vec<f64>> {
    rows.iter()
        .zip(change)
        .map(|(row, change)| {
            let sum: Vec<f64> = row.iter().zip(change).map(|(value, change)| value + change).collect();
            let scale = length(row) / length(&sum).max(1e-12);
            sum.iter().map(|value| value * scale).collect()
        })
        .collect()
}

fn distance(rows: &[Vec<f64>], others: &[Vec<f64>]) -> f64 {
    let square =
        |(row, other): (&Vec<f64>, &Vec<f64>)| row.iter().zip(other).map(|(a, b)| (a - b).powi(2)).sum::<f64>();
    rows.iter().zip(others).map(square).sum::<f64>().sqrt()
}

/// The rows with the part of each character times its factor.
fn planted(rows: &[Vec<f64>], factors: &[(usize, f64)], logarithms: &[usize]) -> Vec<Vec<f64>> {
    let mut change = vec![vec![0.0; rows[0].len()]; P];
    for &(character, factor) in factors {
        let part = part_in(rows, &[character], logarithms);
        change.iter_mut().flatten().zip(part.iter().flatten()).for_each(|(sum, value)| *sum += (factor - 1.0) * value);
    }
    changed(rows, &change)
}

/// The factors that bring each of the characters to the share of the rows' power, the others kept as they are.
fn factors_to(rows: &[Vec<f64>], characters: &[usize], share: f64, logarithms: &[usize]) -> Vec<(usize, f64)> {
    let powers = character_powers(rows, logarithms);
    let others = powers.iter().sum::<f64>() - characters.iter().map(|&character| powers[character - 1]).sum::<f64>();
    let wanted = share * others / (1.0 - share * characters.len() as f64);
    characters.iter().map(|&character| (character, (wanted / powers[character - 1]).sqrt())).collect()
}

/// The rows of the numbers that are not 0 moved by normal noise over a distance of `size`.
fn noisy(rows: &[Vec<f64>], size: f64, seed: u64) -> Vec<Vec<f64>> {
    let channels = rows[0].len();
    let noise = Random(seed ^ 0x6e6f697365000001).normals(P * channels, 1.0);
    let change = |scale: f64| -> Vec<Vec<f64>> {
        (0..P)
            .map(|number| {
                let row = &noise[number * channels..(number + 1) * channels];
                row.iter().map(|&value| if number == 0 { 0.0 } else { scale * f64::from(value) }).collect()
            })
            .collect()
    };
    // The distance grows with the scale, so halve the interval that has the asked one.
    let (mut low, mut high) = (0.0, 100.0);
    for _ in 0..60 {
        let middle = (low + high) / 2.0;
        if distance(rows, &changed(rows, &change(middle))) < size { low = middle } else { high = middle }
    }
    changed(rows, &change(low))
}

pub(super) fn plant(args: &[String]) -> Result<()> {
    let [source, into, factor, characters, rest @ ..] = args else {
        return Err("usage: why characters plant FROM:UPDATE INTO FACTOR CHARACTER,... [noise SEED]".into());
    };
    let (from, update) = source.rsplit_once(':').ok_or("why characters plant: FROM:UPDATE")?;
    let (from, into, update): (_, _, usize) = (Path::new(from), Path::new(into), update.parse()?);
    let characters: Vec<usize> = characters.split(',').map(str::parse).collect::<std::result::Result<_, _>>()?;
    if characters.iter().any(|character| !(1..=ORDER / 2).contains(character)) {
        return Err("why characters plant: a character is 1 to 48".into());
    }
    let (shape, _) = shape_of(from)?;
    let weights = weights_of(from, update, shape)?;
    let logarithms = logs();
    let rows = model::rows(&weights, shape);
    let factors = match factor.strip_prefix("share:") {
        Some(share) => factors_to(&rows, &characters, share.parse()?, &logarithms),
        None => {
            let factor = factor.parse()?;
            characters.iter().map(|&character| (character, factor)).collect()
        }
    };
    let aimed = planted(&rows, &factors, &logarithms);
    let size = distance(&rows, &aimed);
    let new = match rest {
        [] => aimed,
        [word, seed] if word == "noise" => noisy(&rows, size, seed.parse()?),
        _ => return Err("why characters plant: after the characters only `noise SEED`".into()),
    };
    let share = |rows: &[Vec<f64>]| {
        let powers = character_powers(rows, &logarithms);
        let total: f64 = powers.iter().sum();
        characters
            .iter()
            .map(|&character| format!("{character}:{:.3}", powers[character - 1] / total))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let all = rows[1..].iter().map(|row| length(row).powi(2)).sum::<f64>().sqrt();
    println!(
        "moved by {:.4} of the rows' length; shares of the table's power {} -> {}",
        distance(&rows, &new) / all,
        share(&rows),
        share(&new)
    );
    let mut bytes = std::fs::read(from.join(format!("weights-{update}.f32")))?;
    for number in 1..P {
        // The model sees a row's direction alone, so its own length stays.
        let place = number * shape.width;
        let scale = length(&weights[place..place + shape.width]) / length(&new[number]);
        for channel in 0..shape.width {
            let value = (new[number][channel] * scale) as f32;
            bytes[4 * (place + channel)..][..4].copy_from_slice(&value.to_le_bytes());
        }
    }
    std::fs::create_dir_all(into)?;
    std::fs::copy(from.join("shape.txt"), into.join("shape.txt"))?;
    std::fs::write(into.join(format!("weights-{update}.f32")), bytes)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A planted character has its power multiplied by the square of the factor against the others, one planted
    /// by 0 is gone, and the noise is as long as the change it stands for and favours no character.
    #[test]
    fn planting_moves_the_asked_characters_alone() {
        let logarithms = logs();
        let channels = 4096;
        let draws = Random(5).normals(P * channels, 1.0);
        let rows: Vec<Vec<f64>> =
            draws.chunks(channels).map(|row| row.iter().map(|&value| f64::from(value)).collect()).collect();
        let powers = |rows: &[Vec<f64>]| character_powers(rows, &logarithms);
        let (before, after) = (powers(&rows), powers(&planted(&rows, &[(7, 2.0), (48, 2.0)], &logarithms)));
        let ratio = |character: usize| after[character - 1] / before[character - 1] * before[10] / after[10];
        assert!((ratio(7) - 4.0).abs() < 0.05 && (ratio(48) - 4.0).abs() < 0.05, "{} {}", ratio(7), ratio(48));
        assert!((ratio(20) - 1.0).abs() < 0.02);
        let without = planted(&rows, &[(7, 0.0)], &logarithms);
        assert!(powers(&without)[6] < 1e-3 * before[6]);
        let size = distance(&rows, &planted(&rows, &[(7, 2.0), (48, 2.0)], &logarithms));
        let moved = noisy(&rows, size, 1);
        assert!((distance(&rows, &moved) / size - 1.0).abs() < 1e-6);
        let shares = powers(&planted(&rows, &factors_to(&rows, &[5, 48], 0.1, &logarithms), &logarithms));
        let total: f64 = shares.iter().sum();
        assert!((shares[4] / total - 0.1).abs() < 5e-3 && (shares[47] / total - 0.1).abs() < 5e-3);
        let noise = powers(&moved);
        assert!((noise[6] / before[6] - noise[19] / before[19]).abs() < 0.05);
    }
}
