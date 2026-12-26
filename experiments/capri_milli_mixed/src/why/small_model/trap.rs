//! The standstill under AdamW and noise, in its smallest form: one planted product.
//!
//! Three vectors `x`, `y`, `z` of `WIDTH` weights each, and a loss `−x₀ y₀ z₀`, so that only their first weights matter. Each gradient has a draw of its
//! batch on top, of the size `noise · |y| |z|` for `x` and so on, `| |` the root mean square, as the draw goes by the same factors as the slope. Trained by AdamW.
//!
//! While the draw is the larger, AdamW divides by it, and `u = x₀ / |x|` and its like follow, in the time `t = rate · decay · updates`,
//!
//! `u' = G v w − u + √2 · white noise`,  `G = g / √(rate · decay)`,  `g = √2 / noise`.
//!
//! For AdamW moves a weight by `rate` times the draw over its size, so its walk has the variance `rate²` an update (the momentum spreads a draw over ten updates and
//! leaves their sum as it is), the weights rest at `|x|² = rate / (2 decay)`, and the slope moves `x₀` by `rate · v w / noise`. Without `G` each is a draw from the
//! normal distribution, renewed in the time 1.
//! With it `u v w` has a hill of the height `1 / (2 G²)` at `u = v = w = 1 / G`, and past it all three run away. So the wait is a function of
//! `G` and of the number of products that try, over `rate · decay`; for a high hill it goes as `e^(1 / (2 G²)) = e^(rate · decay / (2 g²))`.

use super::training::{Optimizer, Steps};
use super::{Options, side_by_side};
use crate::Result;
use crate::data::Random;
use serde_json::json;

/// The weights of a vector.
const WIDTH: usize = 32;

/// Pairs of normal draws in binary64.
struct Normal {
    random: Random,
    kept: Option<f64>,
}

impl Normal {
    fn new(seed: u64) -> Self {
        Self { random: Random(seed ^ 0x736d616c6c000004), kept: None }
    }

    fn draw(&mut self) -> f64 {
        if let Some(kept) = self.kept.take() {
            return kept;
        }
        let radius = (-2.0 * (1.0 - self.random.unit()).ln()).sqrt();
        let (sine, cosine) = (std::f64::consts::TAU * self.random.unit()).sin_cos();
        self.kept = Some(radius * sine);
        radius * cosine
    }
}

/// The time at which the first of `tries` triples of the equation runs away, past 30 times the typical size, from a normal start; infinite after `last`.
pub fn wait(gain: f64, tries: usize, last: f64, seed: u64) -> f64 {
    let mut normal = Normal::new(seed);
    let triples = (0..tries).map(|_| std::array::from_fn(|_| normal.draw())).collect();
    runaway(gain, triples, last, normal)
}

/// The time at which a triple planted at `u = v = w = size` runs away.
pub fn planted(gain: f64, size: f64, last: f64, seed: u64) -> f64 {
    runaway(gain, vec![[size; 3]], last, Normal::new(seed))
}

fn runaway(gain: f64, mut triples: Vec<[f64; 3]>, last: f64, mut normal: Normal) -> f64 {
    let mut time = 0.0;
    while time < last {
        // A step in which the largest number moves by a tenth at most.
        let largest = triples.iter().flatten().fold(1.0f64, |largest, value| largest.max(value.abs()));
        if largest > 30.0 {
            return time;
        }
        let step = 0.02 / (1.0 + gain * largest);
        let kick = (2.0 * step).sqrt();
        for triple in &mut triples {
            let [u, v, w] = *triple;
            let next =
                |own: f64, one: f64, other: f64, draw: f64| own + step * (gain * one * other - own) + kick * draw;
            *triple = [next(u, v, w, normal.draw()), next(v, u, w, normal.draw()), next(w, u, v, normal.draw())];
        }
        time += step;
    }
    f64::INFINITY
}

/// The update at which one planted product of [`WIDTH`] trained by AdamW from weights of the deviation `start` has all first weights past 10 times
/// the root mean square of the others; infinite after `last`.
pub fn trained(noise: f64, rate: f64, decay: f64, start: f64, last: usize, seed: u64) -> f64 {
    let mut normal = Normal::new(seed);
    let mut weights: Vec<f64> = (0..3 * WIDTH).map(|_| start * normal.draw()).collect();
    let mut steps = Steps::new(Optimizer::Adam, weights.len());
    let mut gradient = vec![0.0; weights.len()];
    for update in 0..last {
        let sizes: [f64; 3] = std::array::from_fn(|i| {
            let rest = &weights[i * WIDTH + 1..(i + 1) * WIDTH];
            (rest.iter().map(|weight| weight * weight).sum::<f64>() / rest.len() as f64).sqrt()
        });
        let first: [f64; 3] = std::array::from_fn(|i| weights[i * WIDTH]);
        if (0..3).all(|i| first[i].abs() > 10.0 * sizes[i]) {
            return update as f64;
        }
        for i in 0..3 {
            let (one, other) = ((i + 1) % 3, (i + 2) % 3);
            let draw = noise * sizes[one] * sizes[other];
            gradient[i * WIDTH..(i + 1) * WIDTH].iter_mut().for_each(|push| *push = draw * normal.draw());
            gradient[i * WIDTH] -= first[one] * first[other];
        }
        steps.update(&mut weights, &gradient, rate, decay);
    }
    f64::INFINITY
}

/// The gain `g` of a noise: `G = g / √(rate · decay)`.
pub fn gain(noise: f64) -> f64 {
    2.0f64.sqrt() / noise
}

fn quantiles(mut values: Vec<f64>) -> [Option<f64>; 3] {
    values.sort_by(f64::total_cmp);
    [0.1, 0.5, 0.9]
        .map(|part| values[(part * (values.len() - 1) as f64).round() as usize])
        .map(|value| value.is_finite().then_some(value))
}

/// `trap [--name value]...`: for each `--gains G,G...` and `--tries M,M...` the 10%, 50% and 90% waits over `--draws` draws. With `--noise N` the planted product
/// itself, at `--rates` and `--decays`, beside what the equation says of it. Only `rate · decay` counts there, the same run at another scale of the weights, so each
/// product is run once. With `--plants S,S...` the share of the triples planted at `u = v = w = S` that run away by `--last`.
pub fn trap(args: &[String]) -> Result<()> {
    let mut options = Options::new(args)?;
    let list = |text: String| text.split(',').map(str::parse).collect::<std::result::Result<Vec<f64>, _>>();
    let gains = list(options.take("gains", "0.4,0.5,0.7,1,1.4,2,3,5".to_string())?)?;
    let tries = list(options.take("tries", "1,30,1000".to_string())?)?;
    let (draws, threads) = (options.take("draws", 60usize)?, options.take("threads", 4usize)?);
    let last = options.take("last", 200.0f64)?;
    let noise = options.take("noise", 0.0f64)?;
    let rates = list(options.take("rates", "0.01".to_string())?)?;
    let decays = list(options.take("decays", "0.01".to_string())?)?;
    let plants = list(options.take("plants", "0".to_string())?)?;
    options.finish()?;
    if plants != [0.0] {
        for &gain in &gains {
            for &size in &plants {
                let waits = side_by_side(draws, threads, |draw| planted(gain, size, last, draw as u64));
                let gone = waits.iter().filter(|wait| wait.is_finite()).count();
                println!("{}", json!({"gain": gain, "rim": 1.0 / gain, "size": size, "gone": gone, "of": draws}));
            }
        }
        return Ok(());
    }
    if noise == 0.0 {
        for &tries in &tries {
            for &gain in &gains {
                let waits = side_by_side(draws, threads, |draw| wait(gain, tries as usize, last, draw as u64));
                println!("{}", json!({"gain": gain, "tries": tries, "waits": quantiles(waits)}));
            }
        }
        return Ok(());
    }
    let mut units: Vec<f64> = Vec::new();
    for &rate in &rates {
        for &decay in &decays {
            let unit = rate * decay;
            if units.iter().any(|other| (other / unit - 1.0).abs() < 1e-9) {
                continue;
            }
            units.push(unit);
            let gain = gain(noise) / unit.sqrt();
            let came = side_by_side(draws, threads, |draw| {
                trained(noise, rate, decay, (rate / (2.0 * decay)).sqrt(), (last / unit) as usize, draw as u64) * unit
            });
            let foretold = side_by_side(draws, threads, |draw| wait(gain, 1, last, 1000 + draw as u64));
            println!(
                "{}",
                json!({"rate": rate, "decay": decay, "gain": gain, "came": quantiles(came), "foretold": quantiles(foretold)})
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Without a slope the numbers are normal draws, and nothing runs away; with a strong one from a start near `u = v = w` the wait is that of
    /// `u' = G u² − u`, `−ln (1 − 1 / (G u))`.
    #[test]
    fn the_wait_of_the_equation() {
        assert_eq!(wait(0.0, 10, 20.0, 1), f64::INFINITY);
        // `G` = 200: the noise and the decay hardly come in, and the median wait is that of three draws, about `1.6 / G`.
        let mut waits: Vec<f64> = (0..101).map(|seed| wait(200.0, 1, 10.0, seed)).collect();
        waits.sort_by(f64::total_cmp);
        assert!((0.8..3.0).contains(&(waits[50] * 200.0)), "{}", waits[50] * 200.0);
    }

    /// At a gain of 0.05 the rim is at 20, far above the draws: from half of it no triple runs away and from twice it all do.
    #[test]
    fn a_triple_grows_above_the_rim_alone() {
        let gone = |size: f64| (0..40).filter(|&seed| planted(0.05, size, 5.0, seed).is_finite()).count();
        assert_eq!((gone(10.0), gone(40.0)), (0, 40));
    }
}
