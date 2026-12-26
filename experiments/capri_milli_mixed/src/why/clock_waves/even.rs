//! Does the network know `x` and `1 / x` apart?
//!
//! At `c` the first two tokens stand alike: the attention there adds up what `a` and `b` give, by one matrix. Out of a sum `f(a) + f(b)` the next layer can
//! make `cos θ(a) cos θ(b) + sin θ(a) sin θ(b) = cos θ(a / b)`, `θ` the angle of a character, but `sin θ(a / b) = sin θ(a) cos θ(b) − cos θ(a) sin θ(b)` changes its
//! sign when `a` and `b` change places. So a network that treats the two alike knows functions of `x` that are even under `x → 1 / x`, and no others.
//! With the denominators called by their inverses `x` is a product, and the two change places without any effect on it.

use super::census::{mean_error, reports};
use super::forward::Forward;
use super::read::{DENOMINATORS, updates_of, windows_of};
use crate::Result;
use crate::analysis::shape_of;
use crate::data::inverses;
use crate::drift::saved;
use crate::model::P;
use std::path::Path;

/// Of the states at `c`, one of each window of [`windows_of`], `width` numbers each, their mean over the windows of each quotient `x ≠ 0`: the share of its
/// variance over `x` that is even under `x → 1 / x`, 48 / 95 by chance, and the share that it has of the variance of the states; the share of the character "is `x` a
/// square", which is its own mirror and even in any case, and the even share of the rest, 1 / 2 by chance. The noise of
/// reading some denominators in place of all is taken off, by the spread within the windows of one pair `(x, c)`.
fn even_share(states: &[f32], width: usize) -> [f64; 4] {
    let inverse = inverses();
    let mut is_square = [false; P];
    (1..P).for_each(|root| is_square[root * root % P] = true);
    let mut squares_part = 0.0;
    let each = (P * DENOMINATORS) as f64;
    let (mut even, mut odd, mut noise, mut all) = (0.0, 0.0, 0.0, 0.0);
    for channel in 0..width {
        let value = |window: usize| f64::from(states[window * width + channel]);
        let mut means = vec![0.0; P];
        let (mut squares, mut within) = (0.0, 0.0);
        for (number, mean) in means.iter_mut().enumerate().skip(1) {
            for shift in 0..P {
                let cell: Vec<f64> =
                    (0..DENOMINATORS).map(|at| value((number * P + shift) * DENOMINATORS + at)).collect();
                let level = cell.iter().sum::<f64>() / DENOMINATORS as f64;
                within += cell.iter().map(|one| (one - level).powi(2)).sum::<f64>();
                squares += cell.iter().map(|one| one * one).sum::<f64>();
                *mean += level / P as f64;
            }
        }
        let quotients = (P - 1) as f64;
        let level = means[1..].iter().sum::<f64>() / quotients;
        all += squares / quotients / each - level * level;
        // The variance of a mean over the denominators read.
        noise += within / (quotients * P as f64 * (DENOMINATORS - 1) as f64) / each;
        let by_square: f64 =
            (1..P).map(|number| if is_square[number] { means[number] } else { -means[number] }).sum::<f64>()
                / quotients;
        squares_part += by_square * by_square * quotients;
        for number in 1..P {
            let (own, other) = (means[number] - level, means[inverse[number] as usize] - level);
            even += ((own + other) / 2.0).powi(2);
            odd += ((own - other) / 2.0).powi(2);
        }
    }
    // Of the 95 directions of a function of `x` of mean 0, 48 are even: `1` and `−1` are their own inverses.
    let (even, odd) = (even - 48.0 * noise, odd - 47.0 * noise);
    let (power, squares_part) = (even + odd, squares_part - noise);
    [even / power, power / (P - 1) as f64 / all, squares_part / power, (even - squares_part) / (power - squares_part)]
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;
    if values.len() % 2 == 1 { values[middle] } else { (values[middle - 1] + values[middle]) / 2.0 }
}

/// `even DIR[:UPDATE,...]...`: of each model, all that a run saved or those of the updates given, the shares of [`even_share`] after every block. Then over the runs the same in
/// the first model at or after the report with 10% of the other held-out triples right.
pub fn even(args: &[String]) -> Result<()> {
    println!(
        "run, update, held-out and hidden pairs right; after each block at c the share of the mean state of x that is even under x -> 1/x (0.505 by chance), in brackets its share of the state's variance; then the share of the character of the squares, and the even share of the rest (0.5 by chance)"
    );
    let mut exits: Vec<Vec<[f64; 4]>> = Vec::new();
    for source in args {
        let (dir, updates) = match source.split_once(':') {
            Some((dir, updates)) => (dir, updates.split(',').map(str::parse).collect::<std::result::Result<_, _>>()?),
            None => (source.as_str(), updates_of(Path::new(source))?),
        };
        let shape = shape_of(Path::new(dir))?.0;
        let (windows, reports) = (windows_of(Path::new(dir))?, reports(Path::new(dir))?);
        let exit = reports.iter().find(|report| report.1 >= 0.1).map(|report| report.0);
        let mut left = false;
        for update in updates {
            let states = Forward::new(&saved(Path::new(dir), shape, update)?, shape).states(&windows);
            let (layers, width) = (shape.layers, shape.width);
            let shares: Vec<[f64; 4]> = (0..layers)
                .map(|layer| {
                    let of_layer: Vec<f32> = states
                        .chunks(layers * width)
                        .flat_map(|window| window[layer * width..][..width].iter().copied())
                        .collect();
                    even_share(&of_layer, width)
                })
                .collect();
            let (_, held, pairs) = reports.iter().find(|report| report.0 >= update).copied().unwrap_or_default();
            let names: Vec<String> = shares
                .iter()
                .map(|[even, of, squares, rest]| format!("{even:.3} ({of:.3}) {squares:.3} {rest:.3}"))
                .collect();
            println!("{dir} {update} {:.1} {:.1}  {}", 100.0 * held, 100.0 * pairs, names.join(" | "));
            if !left && exit.is_some_and(|exit| update >= exit) {
                left = true;
                exits.push(shares);
            }
        }
    }
    println!(
        "\n{} runs at their exit from the standstill, after each block: median, least and greatest, mean",
        exits.len()
    );
    for layer in 0..exits.first().map_or(0, Vec::len) {
        for (name, which) in [("even share", 0), ("squares", 2), ("even share of the rest", 3)] {
            let mut shares: Vec<f64> = exits.iter().map(|shares| shares[layer][which]).collect();
            let (mean, error) = mean_error(&shares);
            let middle = median(&mut shares);
            println!(
                "  {} {name}: {middle:.3}, {:.3} to {:.3}, {mean:.3} ± {error:.3}",
                layer + 1,
                shares[0],
                shares[shares.len() - 1]
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::Random;

    /// States with a function of `x` of a known even share, one of `c`, and noise.
    #[test]
    fn the_even_share_of_a_planted_function_is_read() {
        let (width, inverse) = (16, inverses());
        let mut random = Random(8);
        let (mut quotients, mut shifts) = (vec![0.0; P * width], vec![0.0; P * width]);
        quotients.iter_mut().chain(&mut shifts).for_each(|value| *value = random.unit() - 0.5);
        // Three quarters of the way from any function to its even part.
        let at = |number: usize, channel: usize| {
            let (own, other) =
                (quotients[number * width + channel], quotients[inverse[number] as usize * width + channel]);
            0.5 * (own + other) + 0.25 * (own - other)
        };
        let mut states = Vec::with_capacity(P * P * DENOMINATORS * width);
        for number in 0..P {
            for shift in 0..P {
                for _ in 0..DENOMINATORS {
                    for channel in 0..width {
                        let noise = 3.0 * (random.unit() - 0.5);
                        states.push((at(number, channel) + shifts[shift * width + channel] + noise) as f32);
                    }
                }
            }
        }
        let [even, of, squares, _] = even_share(&states, width);
        assert!(squares.abs() < 0.05, "{squares}");
        // The odd part is a quarter in power: 1 / (1 + 47 / 48 / 4).
        assert!((even - 0.803).abs() < 0.03, "{even}");
        assert!((of - 0.625 / (0.625 + 1.0 + 9.0)).abs() < 0.02, "{of}");
    }
}
