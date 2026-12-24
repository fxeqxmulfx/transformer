//! S16 of `task.md`, the census (`waves/census.md`): over many networks that differ by their seed, which
//! multiplicative frequencies win, how many, and with whom.
//!
//! The power map `x → x^m`, `m` coprime to 96, maps the table of `a / b` onto itself and frequency `k` to
//! `m k`, and the law of the initial rows, of the split and of the batches does not see it. So a set of
//! winners `S` is as likely as `m S`: the rates are equal within a class of `gcd(k, 96)`, and pairs are
//! counted by their orbits under the 16 maps. Every p-value is the share of a null's draws, never a formula.

use crate::data::{HALF, P, Random, Split};
use crate::engine::State;
use crate::explain::{Activation, Change, Network, Scale};
use crate::model::{self, Shape};
use crate::neurons;
use crate::spectrum::discrete_log;
use std::collections::BTreeMap;
use std::f64::consts::TAU;
use std::fmt::Write;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// The order of the unit group.
const ORDER: usize = P - 1;
/// The folded frequencies are `1..=48`.
const FREQUENCIES: usize = ORDER / 2;
/// The draws of each null.
const DRAWS: usize = 2000;
/// A frequency has entered or left only if it held less than this share of the size on the other side.
const FAINT: f64 = 0.025;

pub fn greatest_common_divisor(left: usize, right: usize) -> usize {
    if right == 0 { left } else { greatest_common_divisor(right, left % right) }
}

/// The frequency in `0..=48` with the same cosine as `frequency`.
pub fn fold(frequency: usize) -> usize {
    let rest = frequency % ORDER;
    rest.min(ORDER - rest)
}

/// The power maps up to sign: the 16 numbers below 48 that are coprime to 96.
pub fn power_maps() -> Vec<usize> {
    (1..FREQUENCIES).filter(|&power| greatest_common_divisor(power, ORDER) == 1).collect()
}

/// A set of folded frequencies, one bit each.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Set(u64);

impl Set {
    pub fn of(members: impl IntoIterator<Item = usize>) -> Self {
        Set(members.into_iter().fold(0, |bits, frequency| bits | 1 << frequency))
    }

    pub fn holds(self, frequency: usize) -> bool {
        self.0 >> frequency & 1 == 1
    }

    pub fn count(self) -> usize {
        self.0.count_ones() as usize
    }

    pub fn members(self) -> Vec<usize> {
        (1..=FREQUENCIES).filter(|&frequency| self.holds(frequency)).collect()
    }

    fn turned(self, frequency: usize) -> Self {
        Set(self.0 ^ 1 << frequency)
    }

    pub fn mapped(self, power: usize) -> Self {
        Set::of(self.members().into_iter().map(|frequency| fold(power * frequency)))
    }
}

/// `min_t Σ_k weight_k (1 − cos(2πkt/96)) / Σ_k weight_k`: how far the clock of these waves keeps the
/// nearest rival from the answer.
pub fn least_gap(waves: &[(usize, f64)]) -> f64 {
    let total: f64 = waves.iter().map(|wave| wave.1).sum();
    (1..=FREQUENCIES)
        .map(|offset| {
            let height = |&(frequency, weight): &(usize, f64)| {
                weight * (1.0 - (TAU * (frequency * offset % ORDER) as f64 / ORDER as f64).cos())
            };
            waves.iter().map(height).sum::<f64>()
        })
        .fold(f64::INFINITY, f64::min)
        / total
}

fn even_gap(set: Set) -> f64 {
    least_gap(&set.members().into_iter().map(|frequency| (frequency, 1.0)).collect::<Vec<_>>())
}

fn below(random: &mut Random, count: usize) -> usize {
    // The bias of the remainder is below 2^-50 for the counts used here.
    (random.next() % count as u64) as usize
}

/// `count` different frequencies, all sets alike.
fn uniform_set(random: &mut Random, count: usize) -> Set {
    let mut all: Vec<usize> = (1..=FREQUENCIES).collect();
    random.shuffle(&mut all);
    Set::of(all[..count].iter().copied())
}

/// Exchanges between two networks that keep each network's count and each frequency's wins: `tries`
/// draws of two networks and two frequencies.
fn exchange(sets: &mut [Set], tries: usize, random: &mut Random) {
    for _ in 0..tries {
        let (first, second) = (below(random, sets.len()), below(random, sets.len()));
        let (own, other) = (1 + below(random, FREQUENCIES), 1 + below(random, FREQUENCIES));
        let (left, right) = (sets[first], sets[second]);
        if left.holds(own) && !left.holds(other) && right.holds(other) && !right.holds(own) {
            sets[first] = left.turned(own).turned(other);
            sets[second] = right.turned(own).turned(other);
        }
    }
}

/// `DRAWS` tables of winners with the margins of `sets`.
fn exchanged(sets: &[Set], random: &mut Random) -> Vec<Vec<Set>> {
    let mut current = sets.to_vec();
    let sweep = 60 * sets.len() * FREQUENCIES / 4;
    exchange(&mut current, 10 * sweep, random);
    (0..DRAWS)
        .map(|_| {
            exchange(&mut current, sweep, random);
            current.clone()
        })
        .collect()
}

/// The orbit of every unordered pair of frequencies under the power maps, and each orbit's least pair.
pub struct Pairs {
    place: Vec<usize>,
    pub least: Vec<(usize, usize)>,
}

impl Pairs {
    pub fn new() -> Self {
        let mut pairs = Pairs { place: vec![usize::MAX; (FREQUENCIES + 1) * (FREQUENCIES + 1)], least: Vec::new() };
        for left in 1..=FREQUENCIES {
            for right in left + 1..=FREQUENCIES {
                if pairs.of(left, right) != usize::MAX {
                    continue;
                }
                for power in power_maps() {
                    let (one, two) = (fold(power * left), fold(power * right));
                    for (one, two) in [(one, two), (two, one)] {
                        pairs.place[one * (FREQUENCIES + 1) + two] = pairs.least.len();
                    }
                }
                pairs.least.push((left, right));
            }
        }
        pairs
    }

    pub fn of(&self, left: usize, right: usize) -> usize {
        self.place[left * (FREQUENCIES + 1) + right]
    }

    /// The networks' winning pairs in each orbit.
    fn counts(&self, sets: &[Set]) -> Vec<f64> {
        let mut counts = vec![0.0; self.least.len()];
        for set in sets {
            let members = set.members();
            for (place, &left) in members.iter().enumerate() {
                for &right in &members[place + 1..] {
                    counts[self.of(left, right)] += 1.0;
                }
            }
        }
        counts
    }
}

/// The relations between winners that a coupling of waves could favour or forbid.
const RELATIONS: [&str; 9] = [
    "k and 2k",
    "k and 3k",
    "k and 48 - k",
    "k and k + 32",
    "k and k + 24",
    "k1 + k2 + k3 = 0",
    "k1 + k2 = 2 k3",
    "k1 + k2 + k3 + k4 = 0",
    "k1 + k2 = 48 + k3",
];

/// How often each of `RELATIONS` holds among the winners of the networks, signs free, members different.
fn relations(sets: &[Set]) -> Vec<f64> {
    let mut counts = vec![0.0; RELATIONS.len()];
    let near = |left: usize, right: usize| [left + right, left + ORDER - right].map(fold);
    for &set in sets {
        let members = set.members();
        for (place, &left) in members.iter().enumerate() {
            for (next, &right) in members.iter().enumerate().skip(place + 1) {
                let apart = near(left, right);
                let is = |power: usize| fold(power * left) == right || fold(power * right) == left;
                let holds = [is(2), is(3), apart.contains(&48), apart.contains(&32), apart.contains(&24)];
                for (count, holds) in counts.iter_mut().zip(holds) {
                    *count += f64::from(u8::from(holds));
                }
                for &third in &members[next + 1..] {
                    counts[5] += f64::from(u8::from(apart.contains(&third)));
                    counts[8] += f64::from(u8::from(apart.map(|sum| 48 - sum).contains(&third)));
                    for (one, two, middle) in [(left, right, third), (left, third, right), (right, third, left)] {
                        counts[6] += f64::from(u8::from(near(one, two).contains(&fold(2 * middle))));
                    }
                    for &fourth in members.iter().filter(|&&fourth| fourth > third) {
                        let other = near(third, fourth);
                        counts[7] += f64::from(u8::from(apart.iter().any(|sum| other.contains(sum))));
                    }
                }
            }
        }
    }
    counts
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn deviation(values: &[f64]) -> f64 {
    let center = mean(values);
    (values.iter().map(|value| (value - center).powi(2)).sum::<f64>() / (values.len() as f64 - 1.0)).sqrt()
}

/// The value below which a share `share` of `values` lies.
fn quantile(values: &[f64], share: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted.get(((sorted.len() as f64 * share) as usize).min(sorted.len().saturating_sub(1))).copied().unwrap_or(f64::NAN)
}

/// Median with the 10% and 90% quantiles.
fn spread(values: &[f64]) -> String {
    format!("{:.3} ({:.3} to {:.3})", quantile(values, 0.5), quantile(values, 0.1), quantile(values, 0.9))
}

/// The ranks of `values`, ties shared.
fn ranks(values: &[f64]) -> Vec<f64> {
    let rank = |value: &f64| {
        let lower = values.iter().filter(|other| *other < value).count() as f64;
        lower + values.iter().filter(|other| *other == value).count() as f64 / 2.0
    };
    values.iter().map(rank).collect()
}

fn correlation(left: &[f64], right: &[f64]) -> f64 {
    let (one, two) = (mean(left), mean(right));
    let sum = |f: &dyn Fn(f64, f64) -> f64| left.iter().zip(right).map(|(x, y)| f(x - one, y - two)).sum::<f64>();
    sum(&|x, y| x * y) / (sum(&|x, _| x * x) * sum(&|_, y| y * y)).sqrt()
}

/// The rank correlation of `left` and `right` with the ranks of `fixed` taken out of both.
fn partial(left: &[f64], right: &[f64], fixed: &[f64]) -> f64 {
    let (left, right, fixed) = (ranks(left), ranks(right), ranks(fixed));
    let (direct, one, two) = (correlation(&left, &right), correlation(&left, &fixed), correlation(&right, &fixed));
    (direct - one * two) / ((1.0 - one * one) * (1.0 - two * two)).sqrt()
}

/// The two-sided p-value of a rank correlation, by shuffling one side.
fn shuffled(left: &[f64], right: &[f64], random: &mut Random) -> f64 {
    let (left, mut right) = (ranks(left), ranks(right));
    let seen = correlation(&left, &right).abs();
    let beyond = (0..DRAWS)
        .filter(|_| {
            random.shuffle(&mut right);
            correlation(&left, &right).abs() >= seen
        })
        .count();
    (beyond + 1) as f64 / (DRAWS + 1) as f64
}

/// The share of `null` that lies below `value`, ties counted half.
fn percentile(value: f64, null: &[f64]) -> f64 {
    let below = null.iter().filter(|&&other| other < value - 1e-12).count() as f64;
    let same = null.iter().filter(|&&other| (other - value).abs() <= 1e-12).count() as f64;
    (below + same / 2.0) / null.len() as f64
}

/// One frequency of one checkpoint, as `waves` wrote it.
#[derive(Clone, Copy, Debug, Default)]
struct Reading {
    table: f64,
    drive: f64,
    size: f64,
    main: bool,
}

/// The checkpoints of one network by epoch, `1..=48` at the places `0..48`.
type Run = BTreeMap<usize, Vec<Reading>>;

/// The seed in a run's name: the digits after the last `-s`.
fn seed_of(run: &str) -> Option<u32> {
    run.rsplit_once("-s")?.1.split('-').next()?.parse().ok()
}

/// The runs of a file of `waves`, by seed.
fn read_waves(path: &str) -> Result<BTreeMap<u32, Run>> {
    let mut runs: BTreeMap<u32, Run> = BTreeMap::new();
    for line in std::fs::read_to_string(path)?.lines().skip(1) {
        let fields: Vec<&str> = line.split(',').collect();
        let seed = seed_of(fields[0]).ok_or("a run's name ends in -sSEED-TRIAL")?;
        let frequency: usize = fields[2].parse()?;
        let checkpoint = runs.entry(seed).or_default().entry(fields[1].parse()?).or_default();
        checkpoint.resize(FREQUENCIES, Reading::default());
        checkpoint[frequency - 1] = Reading {
            table: fields[3].parse()?,
            drive: fields[4].parse()?,
            size: fields[5].parse()?,
            main: fields[9] == "1",
        };
    }
    Ok(runs)
}

/// The held-out half through training: `(epoch, right, loss)` of each seed, from a curves file of `train`.
fn read_curves(path: &str) -> Result<BTreeMap<u32, Vec<(usize, usize, f64)>>> {
    let mut curves: BTreeMap<u32, Vec<_>> = BTreeMap::new();
    for line in std::fs::read_to_string(path)?.lines().skip(1) {
        let fields: Vec<&str> = line.split(',').collect();
        let [seed, epoch, right, loss] = [3, 7, 10, 11].map(|place| fields.get(place).copied().unwrap_or(""));
        if let Ok(loss) = loss.parse() {
            curves.entry(seed.parse()?).or_default().push((epoch.parse()?, right.parse()?, loss));
        }
    }
    Ok(curves)
}

fn winners(checkpoint: &[Reading]) -> Set {
    Set::of((1..=FREQUENCIES).filter(|&frequency| checkpoint[frequency - 1].main))
}

/// The second definition: at least `2/48` of the power of the rows that is not in their constant.
fn winners_of_the_table(checkpoint: &[Reading]) -> Set {
    let total: f64 = checkpoint.iter().map(|reading| reading.table).sum();
    Set::of((1..=FREQUENCIES).filter(|&frequency| checkpoint[frequency - 1].table >= 2.0 / 48.0 * total))
}

/// The share of the units' size at `frequency`.
fn share(checkpoint: &[Reading], frequency: usize) -> f64 {
    checkpoint[frequency - 1].size / checkpoint.iter().map(|reading| reading.size).sum::<f64>()
}

/// Wins by frequency and by class, the count and its spread.
fn rates(name: &str, sets: &[Set], random: &mut Random, text: &mut String) -> Result<()> {
    let networks = sets.len() as f64;
    let wins = |sets: &[Set]| -> Vec<f64> {
        (1..=FREQUENCIES).map(|frequency| sets.iter().filter(|set| set.holds(frequency)).count() as f64).collect()
    };
    let class = |frequency: usize| greatest_common_divisor(frequency, ORDER);
    let classes: Vec<usize> = (1..=FREQUENCIES).filter(|&divisor| ORDER.is_multiple_of(divisor)).collect();
    let members = |divisor: usize| (1..=FREQUENCIES).filter(move |&frequency| class(frequency) == divisor);
    let class_rate = |wins: &[f64], divisor: usize| mean(&members(divisor).map(|k| wins[k - 1]).collect::<Vec<_>>());
    // The departure from equal wins within the classes, and from equal wins of all.
    let within = |wins: &[f64]| -> f64 {
        let one = |frequency: usize| {
            let expected = class_rate(wins, class(frequency));
            if expected > 0.0 { (wins[frequency - 1] - expected).powi(2) / expected } else { 0.0 }
        };
        (1..=FREQUENCIES).map(one).sum()
    };
    let between = |wins: &[f64]| -> f64 {
        let expected = mean(wins);
        let one = |&divisor: &usize| {
            members(divisor).count() as f64 * (class_rate(wins, divisor) - expected).powi(2) / expected
        };
        classes.iter().map(one).sum()
    };
    let seen = wins(sets);
    let maps = power_maps();
    let mapped: Vec<Vec<f64>> = (0..DRAWS)
        .map(|_| wins(&sets.iter().map(|set| set.mapped(maps[below(random, maps.len())])).collect::<Vec<_>>()))
        .collect();
    let uniform: Vec<Vec<f64>> = (0..DRAWS)
        .map(|_| wins(&sets.iter().map(|set| uniform_set(random, set.count())).collect::<Vec<_>>()))
        .collect();
    let beyond = |value: f64, null: &[f64]| {
        (null.iter().filter(|&&other| other >= value).count() + 1) as f64 / (null.len() + 1) as f64
    };
    let null_within: Vec<f64> = mapped.iter().map(|wins| within(wins)).collect();
    let null_between: Vec<f64> = uniform.iter().map(|wins| between(wins)).collect();
    writeln!(text, "\n== {name}: {networks} networks\nwins of k = 1..48: {seen:?}")?;
    writeln!(
        text,
        "within classes: chi square {:.1}, under random power maps {}, p {:.4}",
        within(&seen),
        spread(&null_within),
        beyond(within(&seen), &null_within)
    )?;
    writeln!(
        text,
        "between classes: chi square {:.1}, under uniform sets of the same counts {}, p {:.4}",
        between(&seen),
        spread(&null_between),
        beyond(between(&seen), &null_between)
    )?;
    writeln!(text, "gcd  members  wins a frequency (standard error over networks)  against gcd 1  uniform sets' 95%  p")?;
    for &divisor in &classes {
        let size = members(divisor).count() as f64;
        let each: Vec<f64> =
            sets.iter().map(|set| members(divisor).filter(|&k| set.holds(k)).count() as f64 / size).collect();
        let null: Vec<f64> = uniform.iter().map(|wins| class_rate(wins, divisor) / networks).collect();
        let place = percentile(mean(&each), &null);
        writeln!(
            text,
            "{divisor:>3}  {size:>7}  {:.3} ({:.3})  {:.2}  {:.3} to {:.3}  {:.4}",
            mean(&each),
            deviation(&each) / networks.sqrt(),
            mean(&each) / (class_rate(&seen, 1) / networks),
            quantile(&null, 0.025),
            quantile(&null, 0.975),
            (2.0 * place.min(1.0 - place)).max(1.0 / DRAWS as f64)
        )?;
    }
    let counts: Vec<f64> = sets.iter().map(|set| set.count() as f64).collect();
    let mut histogram = BTreeMap::new();
    for set in sets {
        *histogram.entry(set.count()).or_insert(0) += 1;
    }
    // Independent frequencies, each with its own rate.
    let independent: f64 = seen.iter().map(|wins| wins / networks * (1.0 - wins / networks)).sum();
    let variance = deviation(&counts).powi(2);
    let mut draws = Vec::new();
    for _ in 0..DRAWS {
        let draw: Vec<f64> = sets.iter().map(|_| counts[below(random, sets.len())]).collect();
        draws.push(deviation(&draw).powi(2) / independent);
    }
    writeln!(
        text,
        "count: mean {:.2}, deviation {:.2}, histogram {histogram:?}\nvariance {variance:.2} against {independent:.2} \
         of independent frequencies: ratio {:.2} (bootstrap 95% {:.2} to {:.2})",
        mean(&counts),
        variance.sqrt(),
        variance / independent,
        quantile(&draws, 0.025),
        quantile(&draws, 0.975)
    )?;
    Ok(())
}

/// Pairs by orbit and the named relations against `null`, corrected by the largest |z| of each draw.
fn company(name: &str, sets: &[Set], null: &[Vec<Set>], text: &mut String) -> Result<()> {
    let pairs = Pairs::new();
    let mut table = |title: &str, labels: &[String], count: &dyn Fn(&[Set]) -> Vec<f64>, shown: usize| -> Result<()> {
        let seen = count(sets);
        let draws: Vec<Vec<f64>> = null.iter().map(|sets| count(sets)).collect();
        // Rows that the null almost never fills have no z.
        let columns: Vec<(usize, f64, f64)> = (0..labels.len())
            .map(|place| {
                let column: Vec<f64> = draws.iter().map(|draw| draw[place]).collect();
                (place, mean(&column), deviation(&column))
            })
            .filter(|&(_, center, _)| center >= 5.0)
            .collect();
        let largest = |counts: &[f64]| {
            columns.iter().map(|&(place, center, width)| ((counts[place] - center) / width).abs()).fold(0.0, f64::max)
        };
        let null_largest: Vec<f64> = draws.iter().map(|draw| largest(draw)).collect();
        let score = |&(place, center, width): &(usize, f64, f64)| (seen[place] - center) / width;
        writeln!(
            text,
            "\n== {name}, {title}: {} tested with at least 5 expected, largest |z| {:.2}, the null's 95% {:.2}; \
             root mean square z {:.2}, the null's {}",
            columns.len(),
            largest(&seen),
            quantile(&null_largest, 0.95),
            mean(&columns.iter().map(|column| score(column).powi(2)).collect::<Vec<_>>()).sqrt(),
            spread(
                &draws
                    .iter()
                    .map(|draw| {
                        let square = |&(place, center, width): &(usize, f64, f64)| ((draw[place] - center) / width).powi(2);
                        mean(&columns.iter().map(square).collect::<Vec<_>>()).sqrt()
                    })
                    .collect::<Vec<_>>()
            )
        )?;
        let mut order = columns.clone();
        order.sort_by(|left, right| score(right).abs().total_cmp(&score(left).abs()));
        writeln!(text, "what  seen  expected  ratio  z  p of the largest |z|")?;
        for column in order.iter().take(shown) {
            let (place, center, _) = *column;
            let beyond = null_largest.iter().filter(|&&other| other >= score(column).abs()).count() + 1;
            writeln!(
                text,
                "{}  {}  {center:.1}  {:.2}  {:+.2}  {:.4}",
                labels[place],
                seen[place],
                seen[place] / center,
                score(column),
                beyond as f64 / (DRAWS + 1) as f64
            )?;
        }
        Ok(())
    };
    let names: Vec<String> = pairs.least.iter().map(|(left, right)| format!("orbit of {left} and {right}")).collect();
    table("pairs by orbit", &names, &|sets| pairs.counts(sets), 8)?;
    table("relations", &RELATIONS.map(String::from), &relations, RELATIONS.len())?;
    Ok(())
}

/// The gaps of the networks' sets against the null's sets of the same network.
fn gaps(name: &str, checkpoints: &[&Vec<Reading>], null: &[Vec<Set>], random: &mut Random, text: &mut String) -> Result<()> {
    let (mut even, mut weighed, mut gaps) = (Vec::new(), Vec::new(), Vec::new());
    for (network, checkpoint) in checkpoints.iter().enumerate() {
        let set = winners(checkpoint);
        let null_sets = null.iter().step_by(4).map(|sets| sets[network]);
        gaps.push(even_gap(set));
        even.push(percentile(even_gap(set), &null_sets.clone().map(even_gap).collect::<Vec<_>>()));
        let mut drives: Vec<f64> = set.members().iter().map(|&k| checkpoint[k - 1].drive).collect();
        let own: Vec<(usize, f64)> = set.members().into_iter().zip(drives.iter().copied()).collect();
        let other: Vec<f64> = null_sets
            .map(|set| {
                random.shuffle(&mut drives);
                least_gap(&set.members().into_iter().zip(drives.iter().copied()).collect::<Vec<_>>())
            })
            .collect();
        weighed.push(percentile(least_gap(&own), &other));
    }
    let width = 1.0 / (12.0 * checkpoints.len() as f64).sqrt();
    writeln!(text, "\n== {name}, least gap of the winners, waves alike: {}", spread(&gaps))?;
    for (title, values) in [("waves alike", &even), ("weighed by the drive", &weighed)] {
        writeln!(
            text,
            "percentile among random sets of the network's count, {title}: mean {:.3} (chance 0.5, deviation {width:.3}, z {:+.2}), {}",
            mean(values),
            (mean(values) - 0.5) / width,
            spread(values)
        )?;
    }
    Ok(())
}

/// The first epoch with a share `share` of the held-out cells right.
fn crossing(curve: &[(usize, usize, f64)], share: f64) -> Option<usize> {
    curve.iter().find(|point| point.1 as f64 >= share * HALF as f64).map(|point| point.0)
}

/// Does the gap of the set at `epoch` say when the network learns?
fn learning(
    epoch: usize,
    runs: &BTreeMap<u32, Run>,
    curves: &BTreeMap<u32, Vec<(usize, usize, f64)>>,
    random: &mut Random,
    text: &mut String,
) -> Result<()> {
    let (mut gap, mut count, mut half, mut most, mut late) = (vec![], vec![], vec![], vec![], vec![]);
    for (seed, run) in runs {
        let (Some(checkpoint), Some(curve)) = (run.get(&epoch), curves.get(seed)) else { continue };
        let set = winners(checkpoint);
        gap.push(even_gap(set));
        count.push(set.count() as f64);
        // A network that never crosses comes after all that do.
        half.push(crossing(curve, 0.5).map_or(1e9, |epoch| epoch as f64));
        most.push(crossing(curve, 0.9).map_or(1e9, |epoch| epoch as f64));
        late.push(curve.iter().find(|point| point.0 == 300).map_or(f64::NAN, |point| point.2));
    }
    writeln!(text, "\n== gap of the set at epoch {epoch} against learning, {} networks", gap.len())?;
    for (name, values) in
        [("epoch of half held out", &half), ("epoch of 90% held out", &most), ("held-out loss at 300", &late)]
    {
        writeln!(
            text,
            "{name}: {}; rank correlation with the gap {:+.3} (p {:.4}), with the count {:+.3} (p {:.4}), with the gap at a \
             fixed count {:+.3}",
            spread(values),
            correlation(&ranks(&gap), &ranks(values)),
            shuffled(&gap, values, random),
            correlation(&ranks(&count), &ranks(values)),
            shuffled(&count, values, random),
            partial(&gap, values, &count)
        )?;
    }
    Ok(())
}

/// What enters and leaves the sets between two saved epochs, and what it does to the gap.
fn changes(from: usize, to: usize, runs: &BTreeMap<u32, Run>, random: &mut Random, text: &mut String) -> Result<()> {
    let (mut entered, mut left, mut gap, mut moved) = (vec![], vec![], vec![], vec![]);
    let (mut kept, mut networks, mut changed) = (vec![], 0, 0);
    for run in runs.values() {
        let (Some(before), Some(after)) = (run.get(&from), run.get(&to)) else { continue };
        let (old, new) = (winners(before), winners(after));
        networks += 1;
        changed += usize::from(old != new);
        kept.push(old.members().iter().filter(|&&k| new.holds(k)).count() as f64 / old.count() as f64);
        let mut events = 0;
        for frequency in 1..=FREQUENCIES {
            let rivals = |member: bool| {
                (1..=FREQUENCIES).filter(move |&k| old.holds(k) == member).map(move |k| even_gap(old.turned(k))).collect::<Vec<_>>()
            };
            if new.holds(frequency) && !old.holds(frequency) && share(before, frequency) < FAINT {
                entered.push(percentile(even_gap(old.turned(frequency)), &rivals(false)));
                events += 1;
            }
            if old.holds(frequency) && !new.holds(frequency) && share(after, frequency) < FAINT && old.count() > 1 {
                left.push(percentile(even_gap(old.turned(frequency)), &rivals(true)));
                events += 1;
            }
        }
        gap.push(even_gap(old));
        moved.push(f64::from(events));
    }
    if networks == 0 {
        return Ok(());
    }
    writeln!(
        text,
        "\n== from epoch {from} to {to}: {changed} of {networks} networks change their set, {:.0}% of the winners stay; clear \
         changes: {} enter, {} leave",
        100.0 * mean(&kept),
        entered.len(),
        left.len()
    )?;
    for (name, values) in [("enters, among all that could", &entered), ("leaves, among the winners", &left)] {
        if values.len() > 1 {
            writeln!(
                text,
                "percentile of the gap that is left when a frequency {name}: mean {:.3} (chance 0.5, z {:+.2})",
                mean(values),
                (mean(values) - 0.5) * (12.0 * values.len() as f64).sqrt()
            )?;
        }
    }
    writeln!(
        text,
        "rank correlation of the gap at {from} with the clear changes {:+.3} (p {:.4})",
        correlation(&ranks(&gap), &ranks(&moved)),
        shuffled(&gap, &moved, random)
    )?;
    Ok(())
}

/// One cell in so many of the training half is read for the pressure.
const SKIP: usize = 4;

/// The pressure on every frequency and the units that hold it, of one checkpoint: `1 − Σ_t p_t cos(2πkt/96)`,
/// the rate at which a little more of the wave `cos(k(α − β − γ))` in the logits lowers the cross-entropy, a
/// mean over training cells with `a ≠ 0`; and the units whose `u`, `v` and `w` all peak at `k`.
pub fn pressures(params: &[f32], shape: Shape, seed: u32) -> (Vec<f64>, Vec<usize>) {
    let weights: Vec<f64> = params.iter().copied().map(f64::from).collect();
    let rows = (0..P).map(|number| model::rms_norm(&weights[number * shape.width..][..shape.width])).collect();
    let network = Network::new(&weights, shape, [&rows; 3]);
    let whole = Change { activation: Activation::Whole, past: true, block: true, scale: Scale::Own };
    let (_, log) = discrete_log();
    // The softmax by the offset of the candidate from the answer, 0 the answer itself.
    let mut offsets = vec![0.0; ORDER];
    let mut cells = 0.0;
    for &[a, b, quotient] in Split::new(seed).train.iter().filter(|row| row[0] != 0).step_by(SKIP) {
        let logits = network.logits(a as usize, b as usize, whole);
        let largest = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = logits.iter().map(|value| (value - largest).exp()).collect();
        let total: f64 = weights.iter().sum();
        for candidate in 1..P {
            offsets[(log[candidate] + ORDER - log[quotient as usize]) % ORDER] += weights[candidate] / total;
        }
        cells += 1.0;
    }
    let pressure = (1..=FREQUENCIES).map(|frequency| pull(&offsets, frequency, cells)).collect();
    let mut units = vec![0; FREQUENCIES];
    for unit in neurons::units(params, shape) {
        if unit.k[0] == unit.k[1] && unit.k[1] == unit.k[2] {
            units[unit.k[0] - 1] += 1;
        }
    }
    (pressure, units)
}

/// `1 − Σ_t p_t cos(2πkt/96)`, `p` the `offsets` over `cells`.
fn pull(offsets: &[f64], frequency: usize, cells: f64) -> f64 {
    let wave = |place: usize| (TAU * (frequency * place % ORDER) as f64 / ORDER as f64).cos();
    1.0 - offsets.iter().enumerate().map(|(place, share)| share * wave(place)).sum::<f64>() / cells
}

pub const PRESSURE_HEADER: &str = "run,epoch,frequency,pressure,units";

/// The rows of `pressures` for the checkpoint file `path`, its run named by its folder as in `waves`.
pub fn pressure_rows(path: &std::path::Path, shape: Shape) -> Result<Vec<String>> {
    let name = |part: Option<&std::ffi::OsStr>| part.and_then(|name| name.to_str()).unwrap_or("").to_string();
    let run = name(path.parent().and_then(|folder| folder.file_name()));
    let epoch: usize = name(path.file_stem()).trim_start_matches('e').parse()?;
    let seed = seed_of(&run).ok_or("a run's name ends in -sSEED-TRIAL")?;
    let (pressure, units) = pressures(&State::load(path)?.params, shape, seed);
    let row = |(place, (pressure, units)): (usize, (&f64, &usize))| {
        format!("{run},{epoch},{},{pressure:.6},{units}", place + 1)
    };
    Ok(pressure.iter().zip(&units).enumerate().map(row).collect())
}

/// The largest frequencies among which the growth is compared.
const RACERS: usize = 24;

/// Does the pressure say which waves grow? And how many units does each class of frequencies hold?
/// `file` is what `census pressure` wrote for the same networks.
pub fn interplay(waves_file: &str, file: &str) -> Result<String> {
    let runs = read_waves(waves_file)?;
    let mut readings: BTreeMap<(u32, usize), Vec<(f64, f64)>> = BTreeMap::new();
    for line in std::fs::read_to_string(file)?.lines().skip(1) {
        let fields: Vec<&str> = line.split(',').collect();
        let seed = seed_of(fields[0]).ok_or("a run's name ends in -sSEED-TRIAL")?;
        readings.entry((seed, fields[1].parse()?)).or_default().push((fields[3].parse()?, fields[4].parse()?));
    }
    let mut text = String::new();
    let mut epochs: Vec<usize> = readings.keys().map(|key| key.1).collect();
    epochs.sort_unstable();
    epochs.dedup();
    writeln!(text, "units whose three waves peak at one frequency: all, and a frequency of each class over one of gcd 1")?;
    writeln!(text, "epoch  networks  units  gcd 2  3  4  6  8  12  16  24  32  48  (standard error of 48)")?;
    for &epoch in &epochs {
        let networks: Vec<&Vec<(f64, f64)>> =
            readings.iter().filter(|(key, _)| key.1 == epoch).map(|(_, readings)| readings).collect();
        let rate = |divisor: usize| -> Vec<f64> {
            let members: Vec<usize> =
                (1..=FREQUENCIES).filter(|&k| greatest_common_divisor(k, ORDER) == divisor).collect();
            let one = |readings: &&Vec<(f64, f64)>| mean(&members.iter().map(|&k| readings[k - 1].1).collect::<Vec<_>>());
            networks.iter().map(one).collect()
        };
        let base = mean(&rate(1));
        let all: Vec<f64> = networks.iter().map(|readings| readings.iter().map(|reading| reading.1).sum()).collect();
        write!(text, "{epoch:>5}  {:>4}  {:.1}", networks.len(), mean(&all))?;
        for divisor in [2, 3, 4, 6, 8, 12, 16, 24, 32, 48] {
            write!(text, "  {:.2}", mean(&rate(divisor)) / base)?;
        }
        writeln!(text, "  ({:.2})", deviation(&rate(48)) / (networks.len() as f64).sqrt() / base)?;
    }
    writeln!(
        text,
        "\npressure and the growth of the drive to the next saved epoch, over the {RACERS} largest frequencies of a network: \
         mean over networks of the rank correlation at a fixed present drive\nfrom  to  networks  deviation of the \
         pressure  own pressure (standard error)  the next network's pressure (standard error)  own, without 48 (standard error)"
    )?;
    for &from in &epochs {
        let (mut own, mut other, mut without, mut wide, mut next) = (vec![], vec![], vec![], vec![], 0);
        let seeds: Vec<u32> = runs.keys().copied().filter(|&seed| readings.contains_key(&(seed, from))).collect();
        for (place, seed) in seeds.iter().enumerate() {
            let run = &runs[seed];
            let Some((&to, after)) = run.range(from + 1..).next() else { continue };
            next = to;
            let before = &run[&from];
            let measure = |pressure: &[(f64, f64)], skipped: usize| {
                let mut order: Vec<usize> = (1..=FREQUENCIES).filter(|&k| k != skipped).collect();
                order.sort_by(|&left, &right| before[right - 1].size.total_cmp(&before[left - 1].size));
                order.truncate(RACERS);
                let column = |read: &dyn Fn(usize) -> f64| order.iter().map(|&k| read(k)).collect::<Vec<f64>>();
                let growth = column(&|k| after[k - 1].size.ln() - before[k - 1].size.ln());
                partial(&column(&|k| pressure[k - 1].0), &growth, &column(&|k| before[k - 1].size))
            };
            let mine = &readings[&(*seed, from)];
            own.push(measure(mine, 0));
            without.push(measure(mine, 48));
            other.push(measure(&readings[&(seeds[(place + 1) % seeds.len()], from)], 0));
            wide.push(deviation(&mine.iter().map(|reading| reading.0).collect::<Vec<_>>()));
        }
        if own.len() > 1 {
            let error = |values: &[f64]| deviation(values) / (values.len() as f64).sqrt();
            writeln!(
                text,
                "{from:>4}  {next}  {}  {:.4}  {:+.3} ({:.3})  {:+.3} ({:.3})  {:+.3} ({:.3})",
                own.len(),
                mean(&wide),
                mean(&own),
                error(&own),
                mean(&other),
                error(&other),
                mean(&without),
                error(&without)
            )?;
        }
    }
    Ok(text)
}

/// The numbers `1..=96` as the elements `(i, j)` of `Z/2 × Z/48`, `x = 1 + 48 i + j`: the answer to `a / b`.
fn divided(a: usize, b: usize) -> usize {
    if a == 0 {
        return 0;
    }
    let ((i, j), (k, l)) = (((a - 1) / 48, (a - 1) % 48), ((b - 1) / 48, (b - 1) % 48));
    1 + 48 * ((i + k) % 2) + (j + 48 - l) % 48
}

/// The table of division in `Z/2 × Z/48` for `train --table`, 0 divided by anything being 0.
pub fn group_table() -> String {
    let row = |a: usize| (1..P).map(|b| divided(a, b).to_string()).collect::<Vec<_>>().join(" ") + "\n";
    (0..P).map(row).collect()
}

/// The characters `(−1)^{m i} e^{2πi n j / 48}` of `Z/2 × Z/48` up to conjugation: 3 real ones, then 46 others.
fn group_characters() -> Vec<(usize, usize)> {
    [(1, 0), (0, 24), (1, 24)].into_iter().chain((0..2).flat_map(|m| (1..24).map(move |n| (m, n)))).collect()
}

/// The characters of `Z/2 × Z/48` that hold at least 5% of the units' strength, as `explain::main_frequencies`
/// tells it for `Z/96`: a unit belongs to the character with the most power in its `u`.
pub fn group_winners(params: &[f32], shape: Shape) -> Vec<(usize, usize)> {
    let weights: Vec<f64> = params.iter().copied().map(f64::from).collect();
    let (_, log) = discrete_log();
    let characters = group_characters();
    let mut strength = vec![0.0; characters.len()];
    for signals in neurons::signals(&weights, shape) {
        let power = |&(m, n): &(usize, usize)| -> f64 {
            let mut sum = (0.0, 0.0);
            for x in 0..ORDER {
                let angle = TAU * ((24 * m * (x / 48) + n * (x % 48)) % 48) as f64 / 48.0;
                let value = signals[0][log[x + 1]];
                sum = (sum.0 + value * angle.cos(), sum.1 + value * angle.sin());
            }
            let folded = if n % 24 == 0 { 1.0 } else { 2.0 };
            folded * (sum.0 * sum.0 + sum.1 * sum.1)
        };
        let powers: Vec<f64> = characters.iter().map(power).collect();
        let own = (0..powers.len()).max_by(|&left, &right| powers[left].total_cmp(&powers[right])).unwrap();
        let size = |signal: &Vec<f64>| (signal.iter().map(|value| value * value).sum::<f64>() / ORDER as f64).sqrt();
        strength[own] += signals.iter().map(size).product::<f64>();
    }
    let total: f64 = strength.iter().sum();
    characters.into_iter().zip(strength).filter(|(_, strength)| *strength >= 0.05 * total).map(|(own, _)| own).collect()
}

/// A unit's three waves of one frequency as complex numbers, or as real ones at frequency 48.
type Trio = [(f64, f64); 3];

/// The rate at which gradient ascent on `Re(u v̄ w̄)` moves the waves, times `pace`.
fn ascent([u, v, w]: Trio, pace: f64) -> Trio {
    [
        (pace * (v.0 * w.0 - v.1 * w.1), pace * (v.0 * w.1 + v.1 * w.0)),
        (pace * (u.0 * w.0 + u.1 * w.1), pace * (u.1 * w.0 - u.0 * w.1)),
        (pace * (u.0 * v.0 + u.1 * v.1), pace * (u.1 * v.0 - u.0 * v.1)),
    ]
}

/// The time after which the waves have grown without bound.
fn escape(mut waves: Trio, pace: f64) -> f64 {
    let step = |waves: Trio, rate: Trio, time: f64| -> Trio {
        std::array::from_fn(|role| (waves[role].0 + time * rate[role].0, waves[role].1 + time * rate[role].1))
    };
    let mut time = 0.0;
    loop {
        let largest = waves.iter().map(|wave| wave.0.hypot(wave.1)).fold(0.0, f64::max);
        if largest > 60.0 || time > 60.0 {
            return time;
        }
        let length = 0.05 / (pace * largest);
        let middle = step(waves, ascent(waves, pace), length / 2.0);
        waves = step(waves, ascent(middle, pace), length);
        time += length;
    }
}

/// How often one hidden unit ends at frequency 48, over how often it ends at one of the others, if every
/// frequency grows by itself from random weights while the softmax is even and the rows stand still.
///
/// In random rows of variance `σ²` the coefficients of `cos` and `sin` have variance `2σ²/96` each and that of
/// the sign wave `σ²/96`; a step of `Up` or `Down` moves a unit's coefficient by the gradient times the same
/// variances. In units of `√(σ²/96)` and with `A B C / 8` and `A B C / 2` for the clock's amplitude: other
/// waves start at `(N + iN) √2` and move at `v w / 4`, that of 48 starts at `N` and moves at `v w / 2`. Both have
/// the same `pace · rms`; the sign wave has no phase to turn and a longer tail.
pub fn unit_race(units: usize, random: &mut Random) -> f64 {
    let mut sign = 0;
    for _ in 0..units {
        let real = random.normals(4, 1.0);
        let own = escape([0, 1, 2].map(|role| (f64::from(real[role]), 0.0)), 0.5);
        let others = (1..FREQUENCIES).map(|_| {
            let draws = random.normals(6, 2.0_f64.sqrt());
            escape([0, 1, 2].map(|role| (f64::from(draws[2 * role]), f64::from(draws[2 * role + 1]))), 0.25)
        });
        sign += usize::from(own < others.fold(f64::INFINITY, f64::min));
    }
    let share = sign as f64 / units as f64;
    share / ((1.0 - share) / (FREQUENCIES - 1) as f64)
}

/// The census of the networks in `waves_file` (`waves`) with the curves of `curves_file` (`train`).
pub fn report(waves_file: &str, curves_file: &str, epoch: usize) -> Result<String> {
    let (runs, curves) = (read_waves(waves_file)?, read_curves(curves_file)?);
    let mut random = Random(0x63656e737573);
    let mut text = String::new();
    let at = |epoch: usize| -> Vec<&Vec<Reading>> { runs.values().filter_map(|run| run.get(&epoch)).collect() };
    let epochs: Vec<usize> = runs.values().next().ok_or("no run")?.keys().copied().collect();
    let sets_at = |epoch: usize| -> Vec<Set> { at(epoch).into_iter().map(|readings| winners(readings)).collect() };
    let last = sets_at(epoch);
    writeln!(text, "epoch  networks  winners (deviation)  share of the size they hold  also winners at {epoch}  by chance")?;
    for &time in &epochs {
        let (mut counts, mut held, mut stay, mut chance) = (vec![], vec![], vec![], vec![]);
        for run in runs.values() {
            let (Some(now), Some(end)) = (run.get(&time), run.get(&epoch)) else { continue };
            let (set, end) = (winners(now), winners(end));
            counts.push(set.count() as f64);
            held.push(set.members().iter().map(|&k| share(now, k)).sum::<f64>());
            if set.count() > 0 {
                stay.push(set.members().iter().filter(|&&k| end.holds(k)).count() as f64 / set.count() as f64);
                chance.push(end.count() as f64 / FREQUENCIES as f64);
            }
        }
        if counts.len() > 1 {
            writeln!(
                text,
                "{time:>5}  {:>4}  {:.2} ({:.2})  {:.3}  {:.3}  {:.3}",
                counts.len(),
                mean(&counts),
                deviation(&counts),
                mean(&held),
                mean(&stay),
                mean(&chance)
            )?;
        }
    }
    rates(&format!("winners at {epoch}, by the units"), &last, &mut random, &mut text)?;
    let by_table: Vec<Set> = at(epoch).into_iter().map(|readings| winners_of_the_table(readings)).collect();
    rates(&format!("winners at {epoch}, by the table"), &by_table, &mut random, &mut text)?;
    let null = exchanged(&last, &mut random);
    company(&format!("winners at {epoch}"), &last, &null, &mut text)?;
    gaps(&format!("winners at {epoch}"), &at(epoch), &null, &mut random, &mut text)?;
    for time in [100, epoch] {
        learning(time, &runs, &curves, &mut random, &mut text)?;
    }
    for pair in epochs.windows(2).filter(|pair| pair[0] >= 45) {
        changes(pair[0], pair[1], &runs, &mut random, &mut text)?;
    }
    if epoch > 100 {
        changes(100, epoch, &runs, &mut random, &mut text)?;
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data;

    /// 11 classes with 16, 8, 8, 4, 4, 2, 2 and four times 1 frequencies, and the orbits cover all pairs.
    #[test]
    fn the_power_maps_keep_the_classes() {
        assert_eq!(power_maps().len(), 16);
        let class = |frequency: usize| greatest_common_divisor(frequency, 96);
        for power in power_maps() {
            let mut images: Vec<usize> = (1..=48).map(|frequency| fold(power * frequency)).collect();
            assert!((1..=48).all(|frequency| class(images[frequency - 1]) == class(frequency)));
            images.sort_unstable();
            assert!(images.into_iter().eq(1..=48));
        }
        let sizes = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48]
            .map(|divisor| (1..=48).filter(|&frequency| class(frequency) == divisor).count());
        assert_eq!(sizes, [16, 8, 8, 4, 4, 2, 2, 1, 1, 1, 1]);
        let pairs = Pairs::new();
        let all = (1..=48).flat_map(|left| (left + 1..=48).map(move |right| (left, right)));
        assert!(all.clone().all(|(left, right)| pairs.of(left, right) < pairs.least.len()));
        assert_eq!(pairs.of(1, 2), pairs.of(fold(5), fold(10)));
        assert_ne!(pairs.of(1, 2), pairs.of(1, 3));
    }

    #[test]
    fn a_set_keeps_its_members() {
        let set = Set::of([3, 48, 7]);
        assert_eq!((set.members(), set.count()), (vec![3, 7, 48], 3));
        assert_eq!(set.mapped(5).members(), vec![15, 35, 48]);
        assert_eq!(set.turned(7), Set::of([3, 48]));
    }

    /// The waves 1 and 2 are nearest at offset 1; without an odd wave offset 48 is not told apart.
    #[test]
    fn the_gap_is_the_nearest_rival() {
        let expected = 1.0 - ((TAU / 96.0).cos() + (2.0 * TAU / 96.0).cos()) / 2.0;
        assert!((even_gap(Set::of([1, 2])) - expected).abs() < 1e-12);
        assert!(even_gap(Set::of([2, 4, 10, 46])).abs() < 1e-12);
        let power = Set::of([5, 9, 14, 32]);
        assert!((even_gap(power) - even_gap(power.mapped(7))).abs() < 1e-12);
    }

    #[test]
    fn exchanges_keep_both_margins() {
        let mut random = Random(5);
        let sets: Vec<Set> = (0..30).map(|network| uniform_set(&mut random, 4 + network % 5)).collect();
        let mut moved = sets.clone();
        exchange(&mut moved, 20_000, &mut random);
        let wins = |sets: &[Set]| -> Vec<usize> {
            (1..=48).map(|frequency| sets.iter().filter(|set| set.holds(frequency)).count()).collect()
        };
        assert_eq!(wins(&sets), wins(&moved));
        assert!(sets.iter().zip(&moved).all(|(before, after)| before.count() == after.count()));
        assert!(sets.iter().zip(&moved).filter(|(before, after)| before != after).count() > 25);
    }

    #[test]
    fn relations_are_counted_with_free_signs() {
        // 5 + 7 = 12, and 3 is related to none.
        let counts = relations(&[Set::of([5, 7, 12])]);
        assert_eq!((counts[5], counts[0], counts[7]), (1.0, 0.0, 0.0));
        // 40 + 30 + 26 = 96, 40 = −2 · 28 mod 96, and 20 = 48 − 28.
        assert_eq!(relations(&[Set::of([40, 30, 26])])[5], 1.0);
        assert_eq!(relations(&[Set::of([40, 28])])[0], 1.0);
        assert_eq!(relations(&[Set::of([20, 28])])[2], 1.0);
        // 1 + 10 = 4 + 7.
        assert_eq!(relations(&[Set::of([1, 4, 7, 10])])[7], 1.0);
    }

    #[test]
    fn a_planted_attraction_is_found_and_uniform_sets_are_not() {
        let mut random = Random(9);
        let plain: Vec<Set> = (0..150).map(|_| uniform_set(&mut random, 7)).collect();
        let doubled: Vec<Set> = plain
            .iter()
            .map(|set| {
                let first = set.members()[below(&mut random, 7)];
                let partner = fold(2 * first);
                if partner == 0 || set.holds(partner) { *set } else { set.turned(set.members()[0]).turned(partner) }
            })
            .collect();
        for (sets, found) in [(&plain, false), (&doubled, true)] {
            let null = exchanged(sets, &mut random);
            let seen = relations(sets)[0];
            let beyond = null.iter().filter(|sets| relations(sets)[0] >= seen).count();
            assert_eq!(beyond * 100 < null.len(), found, "{beyond} of {} beyond {seen}", null.len());
        }
    }


    /// Three equal real waves `x' = x² / 2` escape at `2 / x`; a turn of the phases that keeps
    /// `φ_u − φ_v − φ_w` changes nothing, and opposed waves turn before they grow.
    #[test]
    fn the_escape_of_a_unit() {
        assert!((escape([(1.0, 0.0); 3], 0.5) - 2.0).abs() < 0.05);
        let wave = |amplitude: f64, phase: f64| (amplitude * phase.cos(), amplitude * phase.sin());
        let one = escape([wave(2.0, 0.9), wave(1.5, 0.4), wave(1.0, 0.5)], 0.25);
        let two = escape([wave(2.0, 0.0), wave(1.5, 0.0), wave(1.0, 0.0)], 0.25);
        let opposed = escape([wave(2.0, 3.0), wave(1.5, 0.0), wave(1.0, 0.0)], 0.25);
        assert!((one - two).abs() < 1e-6 && opposed > 1.5 * two, "{one} {two} {opposed}");
    }

    /// `cargo test --release -- --ignored print_unit_race --nocapture`.
    #[test]
    #[ignore = "prints the odds of frequency 48 in one unit"]
    fn print_unit_race() {
        for seed in [1, 2, 3] {
            println!("odds of 48 against another frequency: {:.2}", unit_race(20_000, &mut Random(seed)));
        }
    }

    /// The pressure is the slope of the cross-entropy: a wave `e cos(kt)` added to the logits of a clock
    /// changes `ln Σ exp z − z_0` by `−e` times it. With an even softmax it is 1 for every frequency.
    #[test]
    fn the_pressure_is_the_slope_of_the_loss() {
        let waves = [(5, 1.2), (13, 0.7), (18, 0.9)];
        let logit = |offset: usize, extra: (usize, f64)| -> f64 {
            let wave = |(k, height): (usize, f64)| height * (TAU * (k * offset) as f64 / 96.0).cos();
            waves.iter().copied().chain([extra]).map(wave).sum()
        };
        let loss = |extra: (usize, f64)| {
            (0..96).map(|offset| logit(offset, extra).exp()).sum::<f64>().ln() - logit(0, extra)
        };
        let total: f64 = (0..96).map(|offset| logit(offset, (1, 0.0)).exp()).sum();
        let offsets: Vec<f64> = (0..96).map(|offset| logit(offset, (1, 0.0)).exp() / total).collect();
        for frequency in [5, 7, 8, 48] {
            let slope = (loss((frequency, 1e-5)) - loss((frequency, -1e-5))) / 2e-5;
            assert!((slope + pull(&offsets, frequency, 1.0)).abs() < 1e-8, "{frequency}");
            assert!((pull(&[1.0 / 96.0; 96], frequency, 1.0) - 1.0).abs() < 1e-12);
        }
        // 5 + 13 = 18 adds to zero: without the third wave the pressure on 18 is lower than on 7.
        let pair = |offset: usize| -> f64 { (0.8 * (TAU * (5 * offset) as f64 / 96.0).cos() + 0.8 * (TAU * (13 * offset) as f64 / 96.0).cos()).exp() };
        let total: f64 = (0..96).map(pair).sum();
        let offsets: Vec<f64> = (0..96).map(|offset| pair(offset) / total).collect();
        assert!(pull(&offsets, 18, 1.0) < pull(&offsets, 7, 1.0) - 0.05);
    }

    /// With all candidates' rows alike the softmax is even over the candidates, and every pressure is 1.
    #[test]
    fn the_pressure_of_alike_rows_is_one() {
        let shape = Shape::new(12, 1, 16);
        let mut params = data::initial(11, 12, 1, 16);
        let first = params[..12].to_vec();
        for row in params[..P * 12].chunks_mut(12) {
            row.copy_from_slice(&first);
        }
        let (pressure, _) = pressures(&params, shape, 11);
        assert!(pressure.iter().all(|value| (value - 1.0).abs() < 1e-9), "{pressure:?}");
    }

    /// The table is a group's division: every row and column holds each answer once, `(a / b) = q` gives
    /// `a / q = b`, and every nontrivial character of `Z/2 × Z/48` is counted once.
    #[test]
    fn the_group_table_divides() {
        for a in 1..P {
            let mut row: Vec<usize> = (1..P).map(|b| divided(a, b)).collect();
            assert!((1..P).all(|b| divided(a, divided(a, b)) == b && divided(b, b) == 1));
            row.sort_unstable();
            assert!(row.into_iter().eq(1..P));
        }
        assert_eq!(group_table().split_whitespace().count(), 97 * 96);
        let characters = group_characters();
        assert_eq!(characters.iter().map(|&(_, n)| if n % 24 == 0 { 1 } else { 2 }).sum::<usize>(), 95);
        // Rows that hold the sign of `i` alone: the units read nothing else.
        let shape = Shape::new(12, 1, 16);
        let mut params = data::initial(11, 12, 1, 16);
        let row = params[..12].to_vec();
        for x in 0..96 {
            for channel in 0..12 {
                params[(x + 1) * 12 + channel] = if x < 48 { row[channel] } else { -row[channel] };
            }
        }
        assert_eq!(group_winners(&params, shape), vec![(1, 0)]);
    }
    #[test]
    fn ranks_and_percentiles_share_their_ties() {
        assert_eq!(ranks(&[3.0, 1.0, 3.0]), vec![2.0, 0.5, 2.0]);
        assert_eq!(percentile(2.0, &[1.0, 2.0, 3.0, 4.0]), 0.375);
        assert_eq!(seed_of("bounded-6-w128-d1-h128-s1007-0.001_0.01_1e-8"), Some(1007));
        assert!((correlation(&[1.0, 2.0, 3.0], &[2.0, 4.0, 6.0]) - 1.0).abs() < 1e-12);
    }
}
