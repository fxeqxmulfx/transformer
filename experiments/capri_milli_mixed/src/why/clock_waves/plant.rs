//! Starts with some additive waves of the table's rows made larger or smaller, and starts moved as far by noise.

use super::census::relations;
use super::read::{FREQUENCIES, clock_of, row_powers, windows};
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

/// The waves of `clock`, the amplitudes of its cosines, from the largest on.
fn leading(clock: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..clock.len()).collect();
    order.sort_by(|a, b| clock[*b].total_cmp(&clock[*a]));
    order
}

/// Of each wave, in how many sums `k ± i ± j = 0` it is with two of `others`.
pub(super) fn company(others: &[usize]) -> Vec<usize> {
    (0..FREQUENCIES)
        .map(|wave| {
            let mut sums = 0;
            for (at, &one) in others.iter().enumerate() {
                for &two in &others[at + 1..] {
                    let mut set = [wave, one, two];
                    set.sort_unstable();
                    sums += usize::from(one != wave && two != wave && relations(&set, 1).0 == 1);
                }
            }
            sums
        })
        .collect()
}

/// The gain of each wave that `change` asks for, of a model whose rows have `powers` and whose clock has the cosines `clock`:
///
/// - `draw:COUNT*GAIN,COUNT*GAIN...:SEED`: so many waves drawn by the seed times each gain;
/// - `few:GAIN`: the 4 largest waves of the clock times the gain, the next 12 over it;
/// - `many:GAIN`: the 4 largest over the gain, the next 12 times it;
/// - `company:GAIN` and `alone:GAIN`: three waves outside the 8 largest of the clock, those with the most and with the fewest sums with two
///   of the 8 among the 20 whose power in the rows is nearest to the middle, times the gain;
/// - `WAVES:GAIN`, frequencies from 1 to 48 with commas between, times the gain.
pub(super) fn gains(change: &str, powers: &[f64], clock: &dyn Fn() -> Vec<f64>) -> Result<Vec<f64>> {
    let mut gains = vec![1.0; FREQUENCIES];
    match change.split(':').collect::<Vec<_>>()[..] {
        ["draw", parts, seed] => {
            let mut order: Vec<usize> = (0..FREQUENCIES).collect();
            Random(0x647261776e ^ seed.parse::<u64>()?).shuffle(&mut order);
            let mut order = order.into_iter();
            for part in parts.split(',') {
                let (count, gain) = part.split_once('*').ok_or("plant: draw:COUNT*GAIN,...:SEED")?;
                for wave in order.by_ref().take(count.parse()?) {
                    gains[wave] = gain.parse()?;
                }
            }
        }
        [kind @ ("few" | "many"), gain] => {
            let gain = gain.parse::<f64>()?.powi(if kind == "few" { 1 } else { -1 });
            let order = leading(&clock());
            order[..4].iter().for_each(|&wave| gains[wave] = gain);
            order[4..16].iter().for_each(|&wave| gains[wave] = 1.0 / gain);
        }
        [kind @ ("company" | "alone"), gain] => {
            let order = leading(&clock());
            let sums = company(&order[..8]);
            let mut others = order[8..].to_vec();
            others.sort_by(|a, b| powers[*a].total_cmp(&powers[*b]));
            let mut others = others[10..30].to_vec();
            others.sort_by_key(|&wave| if kind == "company" { usize::MAX - sums[wave] } else { sums[wave] });
            others[..3].iter().for_each(|&wave| gains[wave] = gain.parse().unwrap_or(1.0));
        }
        [waves, gain] => {
            for wave in waves.split(',') {
                let wave: usize = wave.parse()?;
                *gains.get_mut(wave.wrapping_sub(1)).ok_or("plant: frequencies are 1 to 48")? = gain.parse()?;
            }
        }
        _ => return Err(format!("plant: no change {change}").into()),
    }
    Ok(gains)
}

/// The gains that `plant` wrote to `dir/plan.txt`, wave by wave.
pub(super) fn planned(dir: &Path) -> Result<Vec<f64>> {
    let text = std::fs::read_to_string(dir.join("plan.txt"))?;
    let line = text.lines().nth(1).ok_or("plan.txt ends early")?;
    Ok(line.split_whitespace().map(str::parse).collect::<std::result::Result<_, _>>()?)
}

/// `plant DIR:UPDATE OUT CHANGE`: writes the weights of `UPDATE` with their rows changed to `OUT`, for `recipe --from OUT:UPDATE`, and
/// the change beside them. `CHANGE` is `noise:DISTANCE:SEED`, `none`, `shuffled:SEED`, which gives the rows to other numbers by a permutation drawn by
/// the seed, so that all that is left of their geometry is not in additive waves any more, or one of [`gains`].
pub fn plant(args: &[String]) -> Result<()> {
    let [from, out, change] = args else { return Err("usage: plant DIR:UPDATE OUT CHANGE".into()) };
    let (dir, update) = from.rsplit_once(':').ok_or("plant: DIR:UPDATE")?;
    let (dir, update, out) = (Path::new(dir), update.parse()?, Path::new(out));
    let shape = shape_of(dir)?.0;
    let mut weights = saved(dir, shape, update)?;
    let rows = weights[..P * shape.width].to_vec();
    let mut by = vec![1.0; FREQUENCIES];
    let (changed, moved) = match change.split(':').collect::<Vec<_>>()[..] {
        ["none"] => (rows, 0.0),
        ["noise", distance, seed] => shaken(&rows, distance.parse()?, &mut Random(seed.parse()?)),
        ["shuffled", seed] => {
            let mut numbers: Vec<usize> = (0..P).collect();
            Random(0x73687566666c65 ^ seed.parse::<u64>()?).shuffle(&mut numbers);
            resized(
                &rows,
                numbers
                    .iter()
                    .flat_map(|&number| {
                        rows[number * shape.width..][..shape.width].iter().map(|&value| f64::from(value))
                    })
                    .collect(),
            )
        }
        _ => {
            by = gains(change, &row_powers(&weights, shape), &|| clock_of(&weights, shape, &windows()).waves())?;
            scaled(&rows, shape.width, &by)
        }
    };
    weights[..P * shape.width].copy_from_slice(&changed);
    std::fs::create_dir_all(out)?;
    std::fs::copy(dir.join("shape.txt"), out.join("shape.txt"))?;
    let bytes: Vec<u8> = weights.iter().flat_map(|weight| weight.to_le_bytes()).collect();
    std::fs::write(out.join(format!("weights-{update}.f32")), bytes)?;
    let line = format!("{from} {change} moved the rows by {moved:.3} of their size");
    let list: Vec<String> = by.iter().map(|gain| format!("{gain:.4}")).collect();
    std::fs::write(out.join("plan.txt"), format!("{line}\n{}\n", list.join(" ")))?;
    println!(
        "{line}: {}",
        (0..FREQUENCIES)
            .filter(|&at| by[at] != 1.0)
            .map(|at| format!("{}:{:.2}", at + 1, by[at]))
            .collect::<Vec<_>>()
            .join(" ")
    );
    Ok(())
}

#[cfg(test)]
mod tests {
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
        assert!(
            (square(changed.iter().map(|&value| f64::from(value)))
                / square(rows.iter().map(|&value| f64::from(value)))
                - 1.0)
                .abs()
                < 1e-5
        );
        weights[..P * 128].copy_from_slice(&changed);
        let after = row_powers(&weights, shape);
        // The rows are normed one by one after the change, which spreads a little of it.
        assert!((after[12] / after[5] / (before[12] / before[5]) / 4.0 - 1.0).abs() < 0.1);
        assert!(after[41] < 0.05 * before[41]);
        let (_, by_noise) = shaken(&rows, moved, &mut Random(3));
        assert!((by_noise / moved - 1.0).abs() < 0.05, "{by_noise} for {moved}");
    }
}
