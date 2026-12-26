//! A character of the table's rows made larger or smaller by hand, noise as large in its place, and what that does to the time of the first character.

use super::decided::reports_of;
use super::features::{AT_RANDOM, excess, excesses};
use super::fits::mean;
use super::growth::{rows_of, slope};
use super::lines;
use super::reading::{normalized_rows, rows_by_character, weights_at};
use super::record::reports;
use super::tell::Awaited;
use crate::Result;
use crate::analysis::logs;
use crate::data::Random;
use crate::model::{P, Shape};
use serde_json::{Value, json};
use std::f64::consts::TAU;
use std::path::Path;

/// The order of the multiplicative group.
const ORDER: usize = P - 1;
/// The draws of the bootstrap over the seeds.
const DRAWS: usize = 2000;
/// A character is seen to grow from this much above its share at random, as in `growth.rs`.
const SEEN_FROM: f64 = 0.006;
/// Below this rate, a thousand updates, a character has all but stopped growing and its rate foretells nothing. Set after the runs: 48 is at 0.09 and
/// -0.08 in two seeds, the others at 0.42 to 0.83.
const STOPPED: f64 = 0.2;

/// Which character is changed.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Which {
    /// The one with the largest excess in the model that is changed.
    Leading,
    /// The one with the largest excess in the run itself at its first saved update from its first character on.
    Winner,
    /// The one whose share is nearest to that of the winner, a control of the same size.
    Other,
    Frequency(usize),
}

/// `rows WHICH FACTOR` or `noise WHICH FACTOR` of the command.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Push {
    pub which: Which,
    pub factor: f64,
    /// Noise as large as the change, in place of the change.
    pub noise: bool,
}

impl Push {
    pub fn named(word: &str, which: &str, factor: &str) -> Result<Self> {
        let which = match which {
            "leading" => Which::Leading,
            "winner" => Which::Winner,
            "other" => Which::Other,
            frequency => Which::Frequency(frequency.parse()?),
        };
        Ok(Push { which, factor: factor.parse()?, noise: word == "noise" })
    }

    /// The frequency that is meant, in the model `weights` of the run `dir`.
    fn frequency(self, weights: &[f32], shape: Shape, dir: &Path) -> Result<usize> {
        let winner = || -> Result<usize> {
            Ok(winner(dir, shape)?.ok_or("why foretelling: nothing saved after the first character")?)
        };
        Ok(match self.which {
            Which::Leading => excess(&rows_by_character(weights, shape)).1,
            Which::Winner => winner()?,
            Which::Other => nearest(&rows_by_character(weights, shape), winner()?),
            Which::Frequency(frequency) => frequency,
        })
    }

    /// The model with its rows changed, and a record of the change.
    pub fn applied(self, weights: &[f32], shape: Shape, dir: &Path, seed: u64) -> Result<(Vec<f32>, Value)> {
        let frequency = self.frequency(weights, shape, dir)?;
        let after = changed(weights, shape, frequency, self.factor, self.noise.then_some(seed));
        let share = |weights: &[f32]| rows_by_character(weights, shape)[frequency - 1];
        let record = json!({"character": frequency, "factor": self.factor, "noise": self.noise, "other": self.which == Which::Other,
            "before": share(weights), "after": share(&after)});
        Ok((after, record))
    }
}

/// The frequency, other than `frequency`, whose share is nearest to its share.
fn nearest(shares: &[f64], frequency: usize) -> usize {
    let apart = |at: usize| (shares[at - 1] - shares[frequency - 1]).abs();
    let others = (1..=shares.len()).filter(|&at| at != frequency);
    others.min_by(|&one, &other| apart(one).total_cmp(&apart(other))).unwrap_or(frequency)
}

/// The leading character of the rows of the run `dir` at the first saved update from its first character on.
pub fn winner(dir: &Path, shape: Shape) -> Result<Option<usize>> {
    let from = Awaited::Character.time(&reports(dir)?);
    let saved = std::fs::read_dir(dir)?.filter_map(|entry| {
        let name = entry.ok()?.file_name().into_string().ok()?;
        name.strip_prefix("weights-")?.strip_suffix(".f32")?.parse::<usize>().ok()
    });
    let Some(update) = saved.filter(|&update| update >= from).min() else { return Ok(None) };
    Ok(Some(excess(&rows_by_character(&weights_at(dir, shape, update)?, shape)).1))
}

/// The part of the rows, one for each `v`, that is the character of frequency `frequency` and its mirror: 0 at `v = 0`.
fn part_of(rows: &[Vec<f64>], frequency: usize) -> Vec<Vec<f64>> {
    let (log, width) = (logs(), rows[0].len());
    let waves: Vec<(f64, f64)> = (0..P)
        .map(|v| (TAU * (frequency * log[v] % ORDER) as f64 / ORDER as f64).sin_cos())
        .map(|(sine, cosine)| (cosine, sine))
        .collect();
    let along = |channel: usize| {
        (1..P).fold((0.0, 0.0), |(real, imaginary), v| {
            (real + rows[v][channel] * waves[v].0, imaginary + rows[v][channel] * waves[v].1)
        })
    };
    let mirrors = if 2 * frequency == ORDER { 1.0 } else { 2.0 };
    let sums: Vec<(f64, f64)> = (0..width).map(along).collect();
    (0..P)
        .map(|v| {
            let of =
                |&(real, imaginary): &(f64, f64)| mirrors / ORDER as f64 * (real * waves[v].0 + imaginary * waves[v].1);
            sums.iter().map(|sum| if v == 0 { 0.0 } else { of(sum) }).collect()
        })
        .collect()
}

/// Noise over the rows `v ≠ 0`, less its mean over them, with the sum of squares `square`.
fn noise(width: usize, square: f64, seed: u64) -> Vec<Vec<f64>> {
    let drawn = Random(seed ^ 0x6e6f697365).normals(ORDER * width, 1.0);
    let middle: Vec<f64> = (0..width)
        .map(|channel| (0..ORDER).map(|v| f64::from(drawn[v * width + channel])).sum::<f64>() / ORDER as f64)
        .collect();
    let mut rows = vec![vec![0.0; width]];
    rows.extend(
        drawn.chunks(width).map(|row| row.iter().zip(&middle).map(|(&one, mean)| f64::from(one) - mean).collect()),
    );
    let scale = (square / rows.iter().flatten().map(|value| value * value).sum::<f64>()).sqrt();
    rows.iter_mut().flatten().for_each(|value| *value *= scale);
    rows
}

/// The weights with the part of the rows, as the network reads them, in the character `frequency` times `factor`, or with noise as large as that
/// change added in its place. Each row keeps the size that it has in the weights.
fn changed(weights: &[f32], shape: Shape, frequency: usize, factor: f64, noise_seed: Option<u64>) -> Vec<f32> {
    let rows = normalized_rows(weights, shape);
    let mut change = part_of(&rows, frequency);
    change.iter_mut().flatten().for_each(|value| *value *= factor - 1.0);
    if let Some(seed) = noise_seed {
        change = noise(shape.width, change.iter().flatten().map(|value| value * value).sum(), seed);
    }
    let length = |row: &[f64]| row.iter().map(|value| value * value).sum::<f64>().sqrt();
    let mut weights = weights.to_vec();
    for (v, (row, change)) in rows.iter().zip(&change).enumerate().skip(1) {
        let place = &mut weights[v * shape.width..][..shape.width];
        let wide: Vec<f64> = place.iter().map(|&weight| f64::from(weight)).collect();
        let after: Vec<f64> = row.iter().zip(change).map(|(value, change)| value + change).collect();
        let scale = length(&wide) / length(&after);
        place.iter_mut().zip(&after).for_each(|(weight, value)| *weight = (value * scale) as f32);
    }
    weights
}

/// How fast the logarithm of the excess of `frequency` grows, a thousand updates, from the first report where it is seen on; `None` with fewer than
/// three reports.
fn rate(rows: &[Vec<f64>], frequency: usize) -> Option<f64> {
    let own: Vec<f64> = rows.iter().map(|row| excesses(row)[frequency - 1]).collect();
    let from = own.iter().position(|&one| one >= SEEN_FROM)?;
    let logs: Vec<f64> = own[from..].iter().map(|one| one.max(SEEN_FROM / 5.0).ln()).collect();
    let places: Vec<f64> = (0..logs.len()).map(|at| at as f64 * crate::EVERY as f64 / 1000.0).collect();
    (logs.len() > 2).then(|| slope(&places, &logs))
}

/// The arms: the character made larger, smaller, noise as large as the former, the character taken out, and another one taken out.
const NAMES: [&str; 5] = ["larger", "smaller", "noise", "without it", "without another"];

/// The runs from one model: the time of the first character in each arm, `None` where that was not run, and the leading character then.
struct Arms {
    run: String,
    own: f64,
    character: usize,
    before: f64,
    times: [Option<f64>; 5],
    first: [Option<usize>; 5],
    /// How fast the character grows in the arm with noise.
    rate: Option<f64>,
    /// The share of the character in the first three arms: when it was changed and at each report after.
    shares: [Vec<f64>; 3],
    /// `ln` of the factor of the larger over that of the smaller.
    apart: f64,
}

impl Arms {
    /// The rate, unless the character has all but stopped growing.
    fn growing(&self) -> Option<f64> {
        self.rate.filter(|&rate| rate >= STOPPED)
    }
}

/// The arm of a record of [`Push::applied`].
fn arm_of(push: &Value, factor: f64) -> usize {
    match (push["noise"] == json!(true), push["other"] == json!(true)) {
        (true, _) => 2,
        (_, true) => 4,
        _ if factor == 0.0 => 3,
        _ => usize::from(factor < 1.0),
    }
}

fn arms(runs: &Path, files: &[String]) -> Result<Vec<Arms>> {
    let mut all: Vec<Arms> = Vec::new();
    for line in files.iter().map(|file| lines(Path::new(file))).collect::<Result<Vec<_>>>()?.concat() {
        let run = line["run"].as_str().unwrap_or("").to_string();
        let push = &line["push"];
        let (Some(character), Some(factor)) = (push["character"].as_u64(), push["factor"].as_f64()) else { continue };
        let which = arm_of(push, factor);
        let (own_reports, rows) = (reports_of(&line), rows_of(&line));
        let last = own_reports.last().map_or(0, |report| report.update);
        let at = match all.iter().position(|one| one.run == run) {
            Some(at) => at,
            None => {
                all.push(Arms {
                    own: Awaited::Character.time(&reports(&runs.join(&run))?) as f64,
                    run,
                    character: 0,
                    before: f64::NAN,
                    times: [None; 5],
                    first: [None; 5],
                    rate: None,
                    shares: Default::default(),
                    apart: 0.0,
                });
                all.len() - 1
            }
        };
        let one = &mut all[at];
        // A run that was stopped before its first character counts with its last update.
        one.times[which] = Some(Awaited::Character.when(&own_reports).unwrap_or(last) as f64);
        one.first[which] = rows.last().map(|row| excess(row).1);
        if which != 4 {
            (one.character, one.before) = (character as usize, push["before"].as_f64().unwrap_or(f64::NAN));
        }
        if let Some(shares) = one.shares.get_mut(which) {
            let after = push["after"].as_f64().unwrap_or(f64::NAN);
            *shares = std::iter::once(after).chain(rows.iter().map(|row| row[character as usize - 1])).collect();
        }
        match which {
            0 => one.apart += factor.ln(),
            1 => one.apart -= factor.ln(),
            2 => one.rate = rate(&rows, character as usize),
            _ => {}
        }
    }
    Ok(all)
}

/// The mean of `values` and the middle 95% of it over draws of them.
fn drawn(values: &[f64]) -> (f64, [f64; 2]) {
    let mut random = Random(0x707573686564);
    let mut means: Vec<f64> = (0..DRAWS)
        .map(|_| mean(&values.iter().map(|_| values[random.below(values.len())]).collect::<Vec<_>>()))
        .collect();
    means.sort_by(f64::total_cmp);
    (mean(values), [means[DRAWS / 40], means[DRAWS - 1 - DRAWS / 40]])
}

/// `pushed`: the first character of the runs whose rows were changed, the differences between the arms, and how large they would be if the whole of what
/// grows were in the rows: a character that grows by `e^(rate)` a thousand updates and is made `factor` times as large, in power its square, is `2 ln factor / rate`
/// ahead. The rate is that of the arm with noise.
pub fn pushed(runs: &Path, files: &[String]) -> Result<()> {
    let all = arms(runs, files)?;
    println!(
        "the first character, thousands of updates: the run; {}, each with the leading character then; the rate a thousand",
        NAMES.join(", ")
    );
    let foretold = |one: &Arms| one.growing().map(|rate| 2000.0 * one.apart / rate);
    for one in &all {
        let shown: String = one
            .times
            .iter()
            .zip(&one.first)
            .map(|(time, first)| match (time, first) {
                (Some(time), Some(first)) => format!("  {:6.2} {first:2}", time / 1000.0),
                _ => "       - -".to_string(),
            })
            .collect();
        println!(
            "  {}  {:6.2}  character {:2} at {:.3}{shown}  {:5.2}",
            one.run,
            one.own / 1000.0,
            one.character,
            one.before,
            one.rate.unwrap_or(f64::NAN)
        );
    }
    let show = |name: &str, values: Vec<f64>| {
        if values.len() < 3 {
            return;
        }
        let (middle, [low, high]) = drawn(&values);
        let (over, under) =
            (values.iter().filter(|&&one| one > 0.0).count(), values.iter().filter(|&&one| one < 0.0).count());
        println!(
            "  {name:32} {middle:6.0} [{low:6.0}, {high:6.0}], above 0 in {over} and below in {under} of {}",
            values.len()
        );
    };
    let less = |one: usize, other: usize| -> Vec<f64> {
        all.iter().filter_map(|arms| Some(arms.times[one]? - arms.times[other]?)).collect()
    };
    for (one, other) in [(1, 0), (2, 0), (1, 2), (3, 4)] {
        show(&format!("{} less {}", NAMES[one], NAMES[other]), less(one, other));
    }
    for arm in 0..NAMES.len() {
        show(
            &format!("{} less the run", NAMES[arm]),
            all.iter().filter_map(|arms| Some(arms.times[arm]? - arms.own)).collect(),
        );
        let first: Vec<bool> = all.iter().filter_map(|arms| Some(arms.first[arm]? == arms.character)).collect();
        if !first.is_empty() {
            let kept = first.iter().filter(|&&kept| kept).count();
            println!("  {}: the character leads at the first character in {kept} of {}", NAMES[arm], first.len());
        }
    }
    let both: Vec<(f64, f64)> = all
        .iter()
        .filter_map(|arms| {
            let wait = foretold(arms)?;
            Some((arms.times[1]? - arms.times[0]?, wait))
        })
        .collect();
    if both.len() > 2 {
        let (seen, told): (Vec<f64>, Vec<f64>) = both.into_iter().unzip();
        let (middle, [low, high]) = drawn(&told);
        println!(
            "  smaller less larger foretold {middle:.0} [{low:.0}, {high:.0}] and found {:.0} in the {} seeds with a rate: {:.2} of it",
            mean(&seen),
            seen.len(),
            mean(&seen) / middle
        );
    }
    returned(&all);
    let changed = |arms: &&Arms| arms.first[3].is_some() && arms.first[3] != arms.first[4];
    let apart = |arms: &Arms| Some(arms.times[3]? - arms.times[4]?);
    show("the same, another one leading", all.iter().filter(changed).filter_map(apart).collect());
    Ok(())
}

/// How the change of a share goes back: `ln` of the share of the larger over that of the smaller, in the mean; and how far apart the excesses that are left
/// 1,000 updates later stand, in updates, at the rate of the arm with noise.
fn returned(all: &[Arms]) {
    let both: Vec<&Arms> = all.iter().filter(|arms| !arms.shares[0].is_empty() && !arms.shares[1].is_empty()).collect();
    if both.is_empty() {
        return;
    }
    let ratio = |at: usize| -> Vec<f64> {
        let of = |arms: &&Arms| Some((arms.shares[0].get(at)? / arms.shares[1].get(at)?).ln());
        both.iter().filter_map(of).collect()
    };
    let shown: String =
        [0, 1, 2, 4, 8].iter().map(|&at| format!("  {:.2} after {}", mean(&ratio(at)), at * crate::EVERY)).collect();
    println!("  ln of the larger share over the smaller, in the mean:{shown}");
    let left = |arms: &&Arms| {
        let random = if 2 * arms.character == ORDER { AT_RANDOM / 2.0 } else { AT_RANDOM };
        let excess = |arm: usize| Some((arms.shares[arm].get(4)? - random).max(SEEN_FROM / 5.0));
        let lead = 1000.0 * (excess(0)? / excess(1)?).ln() / arms.growing()?;
        Some((lead, arms.times[1]? - arms.times[0]?))
    };
    let (told, seen): (Vec<f64>, Vec<f64>) = both.iter().filter_map(left).unzip();
    if told.len() > 2 {
        let (middle, [low, high]) = drawn(&told);
        println!(
            "  smaller less larger by what is left after 1,000 updates {middle:.0} [{low:.0}, {high:.0}], found {:.0} in those {} seeds",
            mean(&seen),
            told.len()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn share(weights: &[f32], shape: Shape, frequency: usize) -> f64 {
        rows_by_character(weights, shape)[frequency - 1]
    }

    /// The part is a projection: taken twice it is itself, and the 48 parts and the mean give the rows back.
    #[test]
    fn the_parts_add_up_to_the_rows() {
        let shape = Shape::new(32, 2, 48, 1);
        let rows = normalized_rows(&crate::data::initial(4, shape), shape);
        let part = part_of(&rows, 17);
        let again = part_of(&part, 17);
        assert!(part.iter().flatten().zip(again.iter().flatten()).all(|(one, other)| (one - other).abs() < 1e-9));
        let mut sum = vec![vec![0.0; 32]; P];
        for frequency in 1..=ORDER / 2 {
            let part = part_of(&rows, frequency);
            sum.iter_mut().flatten().zip(part.iter().flatten()).for_each(|(sum, value)| *sum += value);
        }
        for channel in 0..32 {
            let middle = mean(&rows[1..].iter().map(|row| row[channel]).collect::<Vec<_>>());
            assert!((1..P).all(|v| (sum[v][channel] + middle - rows[v][channel]).abs() < 1e-9));
        }
    }

    /// Twice as large in amplitude is four times in power: a share `s` becomes near `4 s / (1 + 3 s)`; noise as large leaves it near where it was.
    #[test]
    fn a_character_is_made_larger_and_noise_leaves_it() {
        let shape = Shape::new(32, 2, 48, 1);
        let weights = crate::data::initial(4, shape);
        for frequency in [17, 48] {
            let before = share(&weights, shape, frequency);
            let after = share(&changed(&weights, shape, frequency, 2.0, None), shape, frequency);
            let expected = 4.0 * before / (1.0 + 3.0 * before);
            assert!((after / expected - 1.0).abs() < 0.1, "{before} {after} {expected}");
            let with_noise = share(&changed(&weights, shape, frequency, 2.0, Some(1)), shape, frequency);
            assert!((with_noise / before - 1.0).abs() < 0.3, "{before} {with_noise}");
        }
        // With the factor 1 nothing is changed but the last bit, and the other weights never are.
        let same = changed(&weights, shape, 17, 1.0, None);
        assert!(weights.iter().zip(&same).all(|(one, other)| (one - other).abs() < 1e-6));
        let after = changed(&weights, shape, 17, 2.0, None);
        assert_eq!(weights[P * shape.width..], after[P * shape.width..]);
        let size = |weights: &[f32]| weights[..P * shape.width].iter().map(|&one| f64::from(one).powi(2)).sum::<f64>();
        assert!((size(&after) / size(&weights) - 1.0).abs() < 1e-6);
    }

    /// The noise is as large as the change that it stands for.
    #[test]
    fn the_noise_has_the_size_asked_for() {
        let rows = noise(32, 7.0, 3);
        assert!((rows.iter().flatten().map(|value| value * value).sum::<f64>() - 7.0).abs() < 1e-9);
        assert!(rows[0].iter().all(|&value| value == 0.0));
    }

    /// A character taken out leaves no share, and the control is the one with a share next to it.
    #[test]
    fn a_character_is_taken_out_and_its_control_is_of_its_size() {
        let shape = Shape::new(32, 2, 48, 1);
        let weights = crate::data::initial(4, shape);
        assert!(share(&changed(&weights, shape, 17, 0.0, None), shape, 17) < 1e-3);
        assert_eq!(nearest(&[0.3, 0.1, 0.25, 0.9], 1), 3);
        let push = Push::named("rows", "other", "0").unwrap();
        assert_eq!(push, Push { which: Which::Other, factor: 0.0, noise: false });
        let arm = |noise: bool, other: bool, factor: f64| arm_of(&json!({"noise": noise, "other": other}), factor);
        assert_eq!([arm(false, false, 1.5), arm(false, false, 0.7), arm(true, false, 1.5)], [0, 1, 2]);
        assert_eq!([arm(false, false, 0.0), arm(false, true, 0.0)], [3, 4]);
    }

    /// An excess that doubles every 1,000 updates from 0.01.
    #[test]
    fn the_rate_is_read_off_the_rows() {
        let rows: Vec<Vec<f64>> = (0..8)
            .map(|at| {
                (0..48)
                    .map(|k| if k == 6 { 2.0 / 96.0 + 0.01 * 2f64.powf(at as f64 / 4.0) } else { 2.0 / 96.0 })
                    .collect()
            })
            .collect();
        assert!((rate(&rows, 7).unwrap() - 2f64.ln()).abs() < 1e-9);
        assert!(rate(&rows, 8).is_none());
    }
}
