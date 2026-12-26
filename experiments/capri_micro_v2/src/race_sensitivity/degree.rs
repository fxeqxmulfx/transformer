//! What the slopes and the changed starts say about the outcome as a function of Gaussian first weights: its mean
//! degree, its classes under sign flips, and which waves a slope points to.

use super::forms::{basis, centered, power, within};
use super::reading::{self, correlation, mean_error};
use super::{FREQUENCIES, Fourier, Start, Weights, file_name, load, seeds, shape, wide};
use crate::Result;
use std::path::Path;

/// `sensitivity degree DIR UPDATES SEEDS RECIPE`: the square of the slopes over 128 times the variance of the outcome, for each part of the
/// weights: the mean degree `Σ d W_d` of the outcome in this part, when the part is Gaussian of variance `1/128`. The
/// table is also given without the slope of a wave along itself, which equal powers rule out.
pub fn degree(directory: &Path, updates: usize, starts: &str, recipe: &str) -> Result<()> {
    let (shape, fourier) = (shape(), Fourier::new());
    let count = (FREQUENCIES - 1) as f64;
    let mut squares = [const { Vec::new() }; 4];
    let mut variances = Vec::new();
    for seed in seeds(starts)? {
        let start = Start::new(seed, recipe, shape, &fourier)?;
        let weights = Weights::new(&start.params, shape);
        let (values, slopes) = load(&file_name(directory, recipe, updates, seed))?;
        let values = &values[..FREQUENCIES - 1];
        let mean = values.iter().sum::<f64>() / count;
        variances.push(values.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / count);
        let mut found = [0.0; 4];
        for (place, slope) in centered(slopes[..FREQUENCIES - 1].to_vec()).iter().enumerate() {
            let slope = wide(slope);
            let own = fourier.wave(&weights.rows, place + 1).values;
            let wave = fourier.wave(&slope[..shape.up(0)], place + 1).values;
            let along = own.iter().zip(&wave).map(|(own, slope)| own * slope).sum::<f64>();
            found[0] += power(&slope[..shape.up(0)]);
            found[1] -= along * along / power(&own);
            found[2] += power(&slope[shape.up(0)..shape.down(0)]);
            found[3] += power(&slope[shape.down(0)..]);
        }
        found[1] += found[0];
        found.iter().zip(&mut squares).for_each(|(value, column)| column.push(value / count / shape.width as f64));
    }
    // The ratio of the two means, not the mean of the ratios: the variance of one network is noisy.
    let variance = variances.iter().sum::<f64>() / variances.len() as f64;
    println!("variance of the outcome {}", mean_error(&variances));
    for (name, column) in ["table", "table at right angles to the wave", "Up", "Down"].iter().zip(&squares) {
        let over: Vec<f64> = column.iter().map(|value| value / variance).collect();
        println!("mean degree in {name}: {}", mean_error(&over));
    }
    Ok(())
}

/// The shares of the four classes from the correlations of the start with the ones that have `Up`, `Down` or both turned
/// round: even in both, odd in both, odd in `Up` alone, odd in `Down` alone.
pub fn classes([up, down, both]: [f64; 3]) -> [f64; 4] {
    [
        (1.0 + up + down + both) / 4.0,
        (1.0 - up - down + both) / 4.0,
        (1.0 - up + down - both) / 4.0,
        (1.0 + up - down - both) / 4.0,
    ]
}

/// `sensitivity classes FILE.csv BASE UP DOWN BOTH`: the classes, from the runs of these recipes, at each update.
pub fn sign_classes(file: &Path, base: &str, flips: [&str; 3]) -> Result<()> {
    let all = reading::outcomes(file)?;
    let seeds: Vec<&str> = all.keys().filter_map(|run| run.strip_prefix(base)?.strip_prefix('/')).collect();
    let updates: Vec<usize> = all[&format!("{base}/{}", seeds[0])].keys().copied().collect();
    println!("update,networks,even in both,odd in both,odd in Up alone,odd in Down alone");
    for update in updates {
        let mut columns = [const { Vec::new() }; 4];
        for seed in &seeds {
            let own = &all[&format!("{base}/{seed}")][&update].strength;
            let near = |recipe: &str| -> Option<f64> {
                Some(correlation(own, &all.get(&format!("{recipe}/{seed}"))?.get(&update)?.strength))
            };
            let [Some(up), Some(down), Some(both)] = flips.map(near) else { continue };
            classes([up, down, both]).iter().zip(&mut columns).for_each(|(share, column)| column.push(*share));
        }
        println!("{update},{},{}", columns[0].len(), columns.each_ref().map(|column| mean_error(column)).join(","));
    }
    Ok(())
}

/// The frequency of the product of two waves, one of them conjugated or not: `j − k` or `j + k`, folded into `0..=48`.
pub fn folded(frequency: usize) -> usize {
    let turns = frequency % (2 * FREQUENCIES);
    turns.min(2 * FREQUENCIES - turns)
}

/// `sensitivity relations DIR UPDATES SEEDS RECIPE`: the slope of `F_k` in the wave `j ≠ k` of the table is a pair of vectors of 128
/// channels. Which share of its square lies in the planes of the waves `m` (each with its turn by `J`, 4 dimensions of 128, chance 0.031),
/// for `m = k`, `m = j`, `m = j ± k` and all other `m`? The same for the slopes in `Up` and `Down` with `m = k`, `2k` and others.
pub fn relations(directory: &Path, updates: usize, starts: &str, recipe: &str) -> Result<()> {
    let (shape, fourier) = (shape(), Fourier::new());
    let (width, count) = (shape.width, FREQUENCIES - 1);
    const NAMES: [&str; 7] = [
        "other waves of the table: the plane of k",
        "the plane of j",
        "the planes of j + k and j - k, each",
        "every other plane",
        "Up and Down: the plane of k",
        "the plane of 2k",
        "every other plane",
    ];
    let mut columns = [const { Vec::new() }; NAMES.len()];
    for seed in seeds(starts)? {
        let start = Start::new(seed, recipe, shape, &fourier)?;
        let weights = Weights::new(&start.params, shape);
        let (_, slopes) = load(&file_name(directory, recipe, updates, seed))?;
        let planes: Vec<Vec<Vec<f64>>> = (0..=FREQUENCIES)
            .map(|frequency| {
                let wave = fourier.wave(&weights.rows, frequency).values;
                let turned: Vec<f64> = wave.chunks_exact(2).flat_map(|pair| [-pair[1], pair[0]]).collect();
                basis(wave.chunks_exact(width).chain(turned.chunks_exact(width)).map(<[f64]>::to_vec).collect())
            })
            .collect();
        // The square in the planes and the square that a plane could have had, by relation.
        let mut sums = [[0.0f64; 2]; NAMES.len()];
        for (place, slope) in centered(slopes[..count].to_vec()).iter().enumerate() {
            let (own, slope) = (place + 1, wide(slope));
            let mut read = |vector: &[f64], relation: &dyn Fn(usize) -> usize| {
                let whole = power(vector);
                for (frequency, plane) in planes.iter().enumerate().skip(1).take(count) {
                    let sum = &mut sums[relation(frequency)];
                    sum[0] += within(plane, vector);
                    sum[1] += whole;
                }
            };
            for other in (1..=count).filter(|other| *other != own) {
                let wave = fourier.wave(&slope[..shape.up(0)], other).values;
                let relation = |frequency: usize| {
                    if frequency == own {
                        0
                    } else if frequency == other {
                        1
                    } else if [folded(own + other), folded(own + 2 * FREQUENCIES - other)].contains(&frequency) {
                        2
                    } else {
                        3
                    }
                };
                wave.chunks_exact(width).for_each(|half| read(half, &relation));
            }
            let relation = |frequency: usize| {
                if frequency == own {
                    4
                } else if frequency == folded(2 * own) {
                    5
                } else {
                    6
                }
            };
            let (up, down) = (&slope[shape.up(0)..shape.down(0)], &slope[shape.down(0)..]);
            for unit in 0..shape.hidden {
                let column: Vec<f64> = (0..width).map(|row| up[row * shape.hidden + unit]).collect();
                read(&column, &relation);
                read(&down[unit * width..][..width], &relation);
            }
        }
        sums.iter().zip(&mut columns).for_each(|(sum, column)| column.push(sum[0] / sum[1]));
    }
    for (name, column) in NAMES.iter().zip(&columns) {
        println!("{name}: {}", mean_error(column));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sum of one term of each class, with independent terms, gives its shares back.
    #[test]
    fn classes_of_a_sum() {
        let shares = [0.4, 0.3, 0.2, 0.1];
        let near = |signs: [f64; 4]| shares.iter().zip(signs).map(|(share, sign)| share * sign).sum::<f64>();
        let found = classes([near([1.0, -1.0, -1.0, 1.0]), near([1.0, -1.0, 1.0, -1.0]), near([1.0, 1.0, -1.0, -1.0])]);
        assert!(found.iter().zip(shares).all(|(found, share)| (found - share).abs() < 1e-12), "{found:?}");
    }

    #[test]
    fn products_of_waves_are_folded() {
        assert_eq!([folded(3 + 5), folded(40 + 47), folded(3 + 96 - 5)], [8, 9, 2]);
    }
}
