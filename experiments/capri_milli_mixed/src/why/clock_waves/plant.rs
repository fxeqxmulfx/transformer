//! Starts with some additive waves of the table's rows made larger or smaller, and starts moved as far by noise.

use super::read::FREQUENCIES;
use crate::Result;
use crate::analysis::shape_of;
use crate::data::Random;
use crate::drift::saved;
use crate::model::P;
use std::f64::consts::TAU;
use std::path::Path;

/// The rows with the wave of each frequency `k` times `gains[k − 1]`, brought back to their size, and how far that
/// moved them against their size.
pub(super) fn scaled(rows: &[f32], width: usize, gains: &[f64]) -> (Vec<f32>, f64) {
    let turns: Vec<(f64, f64)> = (0..P).map(|step| (TAU * step as f64 / P as f64).sin_cos()).collect();
    let mut out: Vec<f64> = rows.iter().map(|&value| f64::from(value)).collect();
    for channel in 0..width {
        for (at, gain) in gains.iter().enumerate().filter(|(_, gain)| **gain != 1.0) {
            let (mut cosine, mut sine) = (0.0, 0.0);
            for number in 0..P {
                let (s, c) = turns[(at + 1) * number % P];
                let value = f64::from(rows[number * width + channel]);
                (cosine, sine) = (cosine + 2.0 / P as f64 * value * c, sine + 2.0 / P as f64 * value * s);
            }
            for number in 0..P {
                let (s, c) = turns[(at + 1) * number % P];
                out[number * width + channel] += (gain - 1.0) * (cosine * c + sine * s);
            }
        }
    }
    resized(rows, out)
}

/// The rows with noise of `distance` times their size, brought back to their size, and how far that moved them.
pub(super) fn shaken(rows: &[f32], distance: f64, random: &mut Random) -> (Vec<f32>, f64) {
    let size = square(rows.iter().map(|&value| f64::from(value))) / rows.len() as f64;
    let noise = random.normals(rows.len(), distance * size.sqrt());
    resized(rows, rows.iter().zip(noise).map(|(&row, noise)| f64::from(row) + f64::from(noise)).collect())
}

fn square(values: impl Iterator<Item = f64>) -> f64 {
    values.map(|value| value * value).sum()
}

fn resized(rows: &[f32], out: Vec<f64>) -> (Vec<f32>, f64) {
    let size = square(rows.iter().map(|&value| f64::from(value)));
    let scale = (size / square(out.iter().copied())).sqrt();
    let out: Vec<f32> = out.into_iter().map(|value| (scale * value) as f32).collect();
    let moved = square(out.iter().zip(rows).map(|(&new, &old)| f64::from(new) - f64::from(old)));
    (out, (moved / size).sqrt())
}

/// `plant DIR:UPDATE OUT WAVES:GAIN...` or `plant DIR:UPDATE OUT noise:DISTANCE:SEED`: writes the weights of `UPDATE` with their
/// rows changed to `OUT`, for `recipe --from OUT:UPDATE`. `WAVES` are frequencies from 1 to 48 with commas between.
pub fn plant(args: &[String]) -> Result<()> {
    let [from, out, changes @ ..] = args else { return Err("usage: plant DIR:UPDATE OUT WAVES:GAIN...".into()) };
    let (dir, update) = from.rsplit_once(':').ok_or("plant: DIR:UPDATE")?;
    let (dir, update, out) = (Path::new(dir), update.parse()?, Path::new(out));
    let shape = shape_of(dir)?.0;
    let mut weights = saved(dir, shape, update)?;
    let rows = weights[..P * shape.width].to_vec();
    let (changed, moved) = match changes[0].split(':').collect::<Vec<_>>()[..] {
        ["noise", distance, seed] => shaken(&rows, distance.parse()?, &mut Random(seed.parse()?)),
        _ => {
            let mut gains = [1.0; FREQUENCIES];
            for change in changes {
                let (waves, gain) = change.split_once(':').ok_or("plant: WAVES:GAIN")?;
                for wave in waves.split(',') {
                    let wave: usize = wave.parse()?;
                    *gains.get_mut(wave.wrapping_sub(1)).ok_or("plant: frequencies are 1 to 48")? = gain.parse()?;
                }
            }
            scaled(&rows, shape.width, &gains)
        }
    };
    weights[..P * shape.width].copy_from_slice(&changed);
    std::fs::create_dir_all(out)?;
    std::fs::copy(dir.join("shape.txt"), out.join("shape.txt"))?;
    let bytes: Vec<u8> = weights.iter().flat_map(|weight| weight.to_le_bytes()).collect();
    std::fs::write(out.join(format!("weights-{update}.f32")), bytes)?;
    std::fs::write(out.join("plan.txt"), format!("{from} {} moved the rows by {moved:.3} of their size\n", changes.join(" ")))?;
    println!("{from} {}: the rows moved by {moved:.3} of their size", changes.join(" "));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::read::row_powers;
    use super::*;
    use crate::data::initial;
    use crate::model::Shape;

    /// A wave made twice as large has four times its power against the others, one taken out has none, and the size stays.
    #[test]
    fn a_wave_is_planted_and_taken_out() {
        let shape = Shape::new(128, 4, 128, 1);
        let mut weights = initial(4, shape);
        let before = row_powers(&weights, shape);
        let rows = weights[..P * 128].to_vec();
        let mut gains = [1.0; FREQUENCIES];
        (gains[12], gains[41]) = (2.0, 0.0);
        let (changed, moved) = scaled(&rows, 128, &gains);
        assert!((square(changed.iter().map(|&value| f64::from(value))) / square(rows.iter().map(|&value| f64::from(value))) - 1.0).abs() < 1e-5);
        weights[..P * 128].copy_from_slice(&changed);
        let after = row_powers(&weights, shape);
        // The rows are normed one by one after the change, which spreads a little of it.
        assert!((after[12] / after[5] / (before[12] / before[5]) / 4.0 - 1.0).abs() < 0.1);
        assert!(after[41] < 0.05 * before[41]);
        let (_, by_noise) = shaken(&rows, moved, &mut Random(3));
        assert!((by_noise / moved - 1.0).abs() < 0.05, "{by_noise} for {moved}");
    }
}
