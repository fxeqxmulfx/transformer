//! `why batch-noise path OUT.jsonl WINDOWS PASSES DRAWS SETTLE LENGTH PROBE DIR:UPDATE...`: is what fills AdamW's denominator the
//! draw of the batches or the weights' own swing across the steep directions?
//!
//! Each model trains on at rate 0.01 and decay 0.01 with `PASSES` passes of `WINDOWS` windows an update, drawn by `DRAWS` (`fresh` or `cycle`), `SETTLE` updates for
//! the moments and the swing to settle and `LENGTH` more that are read. At each of these the gradient `G` of the loss over
//! one set of `PROBE · WINDOWS` triples, the same all along, stands beside the gradient `g` of the update's own batch.
//! With `N²` the mean square of a weight's `g` along the path, and all means over the weights of the table and the
//! matrices:
//!
//! - `noise` is the mean of `(g − G)² / N²`, the share of the draw;
//! - `lags` holds the mean of `G(t) G(t + k) / N²` for each `k` of [`LAGS`]. Its first is the share of the gradient of the
//!   loss itself. What the first has over the ones far off is swing: a gradient that turned round since. Where it is
//!   below 0 the weights have gone over to the other side;
//! - `lasting` is the mean of the products of `G`'s means over the two halves of the path, over `N²`: what of the
//!   gradient stays, the slope of the road and not of its walls;
//! - `steps` is the same mean of products of two updates' moves `k` apart, over their mean square.
//! - `corrected` is `noise` and the first of `lags` without what the fixed triples' own draw adds to them, by [`corrected`]. The other `lags` hold at
//!   most as much of it as the first.
//! - `again`, of a cycle shorter than `LENGTH`, is the product of the draws `g − G` of one batch and of the same batch a pass later, over
//!   the mean square of the draws: 1 if the batch pulls the same way again, 0 if the weights have moved so far that its pull is new.

use super::{DECAY, Draws, HIDDEN, Order, RATE, UPDATES, place, saved, shape, windows_of};
use crate::analysis::shape_of;
use crate::data::Divide;
use crate::recipe::accumulate::Total;
use crate::recipe::{Recipe, Trainer};
use crate::{Result, scalars, size, wsd};
use kernite_cuda::Cuda;
use serde_json::{Value, json};
use std::io::Write;

/// How far apart the gradients of a pair are, in updates.
const LAGS: [usize; 13] = [0, 1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50, 80];

/// The mean over the weights of the mean over `t` of `one(t) · other(t + lag)`, over the weight's `scale`.
fn lagged(rows: &[Vec<f32>], lag: usize, scale: &[f64]) -> f64 {
    let mut sums = vec![0.0; scale.len()];
    let pairs = rows.len().saturating_sub(lag);
    for (one, other) in rows.iter().zip(rows.iter().skip(lag)) {
        sums.iter_mut().zip(one.iter().zip(other)).for_each(|(sum, (a, b))| *sum += f64::from(*a) * f64::from(*b));
    }
    over(&sums, scale) / pairs.max(1) as f64
}

/// The mean of `values / scale` over the weights whose scale is above 0.
fn over(values: &[f64], scale: &[f64]) -> f64 {
    let moving = scale.iter().filter(|one| **one > 0.0).count().max(1) as f64;
    values.iter().zip(scale).filter(|(_, scale)| **scale > 0.0).map(|(value, scale)| value / scale).sum::<f64>()
        / moving
}

/// The mean of `rows`, weight by weight.
fn mean_of(rows: &[Vec<f32>]) -> Vec<f64> {
    let mut sums = vec![0.0; rows[0].len()];
    rows.iter().for_each(|row| sums.iter_mut().zip(row).for_each(|(sum, one)| *sum += f64::from(*one)));
    sums.iter().map(|sum| sum / rows.len() as f64).collect()
}

/// The mean square of `rows`, weight by weight.
fn squares_of(rows: &[Vec<f32>]) -> Vec<f64> {
    let mut sums = vec![0.0; rows[0].len()];
    rows.iter().for_each(|row| sums.iter_mut().zip(row).for_each(|(sum, one)| *sum += f64::from(*one).powi(2)));
    sums.iter().map(|sum| sum / rows.len() as f64).collect()
}

/// What the paths say: the batches' gradients, those of the probe and the updates' moves, and after how many updates a batch
/// comes again.
fn read(batches: &[Vec<f32>], probes: &[Vec<f32>], moves: &[Vec<f32>], period: Option<usize>) -> Value {
    let scale = squares_of(batches);
    let apart: Vec<Vec<f32>> =
        batches.iter().zip(probes).map(|(one, other)| one.iter().zip(other).map(|(g, h)| g - h).collect()).collect();
    let lags: Vec<usize> = LAGS.into_iter().filter(|lag| 2 * lag <= probes.len()).collect();
    let (early, late) = probes.split_at(probes.len() / 2);
    let halves: Vec<f64> = mean_of(early).iter().zip(mean_of(late)).map(|(one, other)| one * other).collect();
    let far = squares_of(moves);
    let drawn = squares_of(&apart);
    json!({
        "noise": over(&drawn, &scale),
        "again": period.filter(|period| *period < probes.len()).map(|period| lagged(&apart, period, &drawn)),
        "lag": lags,
        "lags": lags.iter().map(|&lag| lagged(probes, lag, &scale)).collect::<Vec<_>>(),
        "lasting": over(&halves, &scale),
        "steps": lags.iter().map(|&lag| lagged(moves, lag, &far)).collect::<Vec<_>>(),
    })
}

/// The shares of the draw and of the gradient of the loss, out of `noise` and the first of `lags`, which are read against the gradient
/// of `probe` triples and not of all: with `D` the draw's share for `windows` windows, theirs is `D · windows / probe`, and both hold it.
pub fn corrected(noise: f64, first: f64, windows: f64, probe: f64) -> [f64; 2] {
    let draw = noise / (1.0 + windows / probe);
    [draw, first - draw * windows / probe]
}

/// `shares PATH.jsonl...`: the corrected shares of the lines that `path` wrote.
pub fn shares(files: &[String]) -> Result<()> {
    println!("{:32} {:>7}   draw  gradient  its products 1, 2, 4 updates apart    loss  one", "model", "windows");
    for file in files {
        for line in std::fs::read_to_string(file)?.lines() {
            let line: Value = serde_json::from_str(line)?;
            let number = |name: &str| line[name].as_f64().unwrap_or(f64::NAN);
            let lag = |at: usize| line["lags"][at].as_f64().unwrap_or(f64::NAN);
            let [draw, gradient] = corrected(number("noise"), lag(0), number("windows"), number("probe"));
            println!(
                "{:32} {:>7}  {draw:.3}     {gradient:.3}  {:.3} {:.3} {:.3}  {:.3}  {:.2e}",
                line["model"].as_str().unwrap_or(""),
                number("windows"),
                lag(1),
                lag(2),
                lag(4),
                number("loss"),
                number("one")
            );
        }
    }
    Ok(())
}

pub fn path(args: &[String]) -> Result<()> {
    let [out, windows, passes, draws, settle, length, probe, models @ ..] = args else {
        return Err(
            "usage: why batch-noise path OUT.jsonl WINDOWS PASSES DRAWS SETTLE LENGTH PROBE DIR:UPDATE...".into()
        );
    };
    let (windows, passes, settle): (usize, usize, usize) = (windows.parse()?, passes.parse()?, settle.parse()?);
    let (length, probe): (usize, usize) = (length.parse()?, probe.parse()?);
    let draws = Draws::named(draws)?;
    if windows * passes * length * probe == 0 {
        return Err("batch-noise path: windows, passes, length and probe above 0".into());
    }
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(out)?;
    let (cuda, shape) = (Cuda::new()?, shape());
    let count = shape.gains();
    for model in models {
        let (dir, from) = place(model)?;
        let seed = shape_of(&dir)?.1;
        let data = Divide::hiding(seed, HIDDEN);
        let weights = saved(&dir, shape, from)?;
        let order = Order::new(draws, 1000 + seed, windows * passes, data.seen.len());
        let still = Order::new(Draws::Cycle, 2000 + seed, windows * probe, data.seen.len());
        let mut recipe =
            Recipe::new(&cuda, shape, &weights, windows, windows, passes + probe)?.with_trainer(Trainer::Fused);
        let mut total = Total::new(&cuda, &recipe)?;
        // The slots of the update first, those of the probe after them, where the updates' windows do not reach.
        let (mut tokens, mut targets) = windows_of(&order, &data.seen, 0, 1, passes);
        let (more, asks) = windows_of(&still, &data.seen, 0, 1, probe);
        tokens.extend(more);
        targets.extend(asks);
        recipe.load(&tokens, &targets, &[1.0; 3])?;
        let (mut batches, mut probes, mut moves) = (Vec::new(), Vec::new(), Vec::new());
        let (mut before, mut loss) = (weights, 0.0);
        for step in 0..settle + length {
            let (tokens, targets) = windows_of(&order, &data.seen, step, 1, passes);
            recipe.load(&tokens, &targets, &scalars(step + 1, wsd(from + step + 1, UPDATES), RATE, DECAY))?;
            if step >= settle {
                if step == settle {
                    before = recipe.weights()?;
                }
                recipe.train_loss()?;
                let mut gradient = recipe.loss_gradient_over(passes..passes + probe, &mut total)?;
                loss += recipe.train_loss()? / (windows * probe * length) as f64;
                gradient.truncate(count);
                probes.push(gradient);
                let mut gradient = recipe.loss_gradient_over(0..passes, &mut total)?;
                gradient.truncate(count);
                batches.push(gradient);
            }
            recipe.update_over(0..passes, 0, &mut total)?;
            if step >= settle {
                let after = recipe.weights()?;
                moves.push(after[..count].iter().zip(&before[..count]).map(|(one, other)| one - other).collect());
                before = after;
            }
        }
        let far = moves.iter().map(|one: &Vec<f32>| size(one).powi(2)).sum::<f64>() / length as f64;
        let mut line = json!({"model": model, "windows": windows * passes, "draws": format!("{draws:?}"), "settle": settle, "length": length,
            "probe": windows * probe, "loss": loss, "size": size(&before[..count]),
            "one": far.sqrt() / size(&before[..count])});
        let readings = read(&batches, &probes, &moves, (draws == Draws::Cycle).then(|| order.period()));
        let [noise, first] = [&readings["noise"], &readings["lags"][0]].map(|one| one.as_f64().unwrap_or(f64::NAN));
        line["corrected"] = json!(corrected(noise, first, (windows * passes) as f64, (windows * probe) as f64));
        for (key, value) in readings.as_object().into_iter().flatten() {
            line[key] = value.clone();
        }
        println!("{line}");
        writeln!(file, "{line}")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::Random;

    /// Batches of 4 and a probe of 8 draws of variance 4 about a gradient of 1: the shares of the draw and of the gradient are 1/2 each, and
    /// the probe's own draw adds half as much as the batch's to both readings.
    #[test]
    fn the_draw_of_the_fixed_triples_is_taken_out() {
        let mut random = Random(3);
        let mut mean = |of: usize| -> f32 { 1.0 + 2.0 * random.normals(of, 1.0).iter().sum::<f32>() / of as f32 };
        let count = 10_000;
        let probe: Vec<f32> = (0..count).map(|_| mean(8)).collect();
        let batches: Vec<Vec<f32>> = (0..400).map(|_| (0..count).map(|_| mean(4)).collect()).collect();
        let readings = read(&batches, &vec![probe; 400], &batches, None);
        let [noise, first] = [&readings["noise"], &readings["lags"][0]].map(|one| one.as_f64().unwrap());
        assert!((noise - 0.75).abs() < 0.02 && (first - 0.75).abs() < 0.02, "{noise} {first}");
        let [draw, gradient] = corrected(noise, first, 4.0, 8.0);
        assert!((draw - 0.5).abs() < 0.02 && (gradient - 0.5).abs() < 0.02, "{draw} {gradient}");
    }

    /// A wall `h y² / 2` alone, without a batch's draw: a gradient that changes its sign at every update is all swing, and
    /// a gradient that stays is all slope.
    #[test]
    fn the_swing_and_the_slope_are_told_apart() {
        let (length, mut random) = (10_000, Random(5));
        let draws: Vec<Vec<f32>> = (0..length).map(|_| random.normals(2, 1.0)).collect();
        // The first weight swings by 3, the second stays at 2; the batches add a draw of variance 1.
        let probes: Vec<Vec<f32>> = (0..length).map(|step| vec![if step % 2 == 0 { 3.0 } else { -3.0 }, 2.0]).collect();
        let batches: Vec<Vec<f32>> = probes
            .iter()
            .zip(&draws)
            .map(|(probe, draw)| probe.iter().zip(draw).map(|(one, other)| one + other).collect())
            .collect();
        let readings = read(&batches, &probes, &probes, Some(1));
        let near = |name: &str, want: f64| {
            let got = readings[name].as_f64().unwrap();
            assert!((got - want).abs() < 0.02, "{name}: {got} for {want}");
        };
        // The shares of the draw are 1/10 and 1/5, of the swing 9/10 and 0, of the slope 0 and 4/5.
        near("noise", 0.15);
        near("lasting", 0.4);
        // The draws are new at every update.
        near("again", 0.0);
        let lags: Vec<f64> = readings["lags"].as_array().unwrap().iter().map(|lag| lag.as_f64().unwrap()).collect();
        assert!(
            (lags[0] - 0.85).abs() < 0.02 && (lags[1] + 0.05).abs() < 0.02 && (lags[2] - 0.85).abs() < 0.02,
            "{lags:?}"
        );
        let steps: Vec<f64> = readings["steps"].as_array().unwrap().iter().map(|lag| lag.as_f64().unwrap()).collect();
        assert!((steps[0] - 1.0).abs() < 1e-9 && steps[1].abs() < 0.02, "{steps:?}");
    }
}
