//! Which characters came when, from the lines that `why characters read` wrote.
//!
//! Every command takes a position, `b`, `c` or `any`: the state at `b` before the last of four blocks, which the last attention at `c`
//! can read, the state at `c` after the second block, or that at `c` where one of its characters leads and else that at `b` if the function
//! of the quotient has [`THERE`] of the variance there too, so that a run whose quotient is made at `b` is not taken for one without. A reading of a run *has characters* there if one of them holds
//! [`LEADS`] of the power of the function of the quotient or more, where an even spread gives each 1/48 = 0.021, and if
//! that function is not nothing: at `c` it has [`THERE`] of the variance or more, twice what chance gives. That one *leads*, and those with [`WINS`] or more are its *winners*. `divisor` is the greatest number that divides 96 and all of the
//! winners: `x` and `x · 5^(96 / divisor)` then look the same through them, so that they tell the quotient up to `divisor` numbers.
//!
//! `why characters story b|c|any READINGS.jsonl...` prints of each run every reading, with the share answered of the triples
//! trained on, and in which order the characters came to win.
//!
//! `why characters census b|c|any FOLDER ARM` takes the runs `FOLDER/ARM-s*.jsonl` and prints of each its first leader with its place in
//! the tables before, whether the share answered keeps to `1 / divisor`, and how long the table keeps the shares of the first one.
//!
//! `why characters roads FOLDER ARM RUNS` prints of each run which part of the variance is a function of `x` at `b` and at `c` when 0.2 of
//! the triples trained on are first answered, what holds `x` at `b` at updates 50,000 and 160,000, and from the log
//! `RUNS/s*/train.log` whether it had a table stage: the held-out triples passed 90% before the hidden pairs passed 10%.
//!
//! `why characters compare b|c|any UPDATE FOLDER ARM ARM` pairs the runs of two arms that have one seed, the second arm may be several, `ARM,ARM`,
//! and prints how far they have the same winners at the update, or at the last reading of each run with `last` in its place: the correlation over the 48 characters
//! of winning (0 on the mean for sets drawn at random, 1 for equal ones), of the shares, and of the shares of the
//! table's power; how often the same character led first; and the same of the pairs of runs of different seeds, which is what
//! nothing shared gives. `chance` is how often seeds matched at random agree as well as the right ones, of 10,000 draws.

use crate::Result;
use crate::data::Random;
use serde_json::Value;
use std::path::{Path, PathBuf};

const LEADS: f64 = 0.20;
const WINS: f64 = 0.05;
const THERE: f64 = 0.02;
/// The character of order 2 is real, so that by chance it has half the power of another.
const REAL: usize = 48;
/// The states of a line of `read` that belong to a position, and the place of the one that is looked at.
fn place_of(position: &str) -> Result<(&'static str, usize)> {
    match position {
        "b" => Ok(("states", 6)),
        "c" => Ok(("at_c", 4)),
        other => Err(format!("why characters: a position is b, c or any, not {other}").into()),
    }
}

pub(super) struct Reading {
    pub(super) update: usize,
    pub(super) loss: f64,
    pub(super) seen: f64,
    pub(super) quotient: f64,
    /// The share of the variance that a function of the quotient must have for the reading to count.
    pub(super) least: f64,
    pub(super) characters: Vec<f64>,
    pub(super) waves: Vec<f64>,
    pub(super) table: Vec<f64>,
}

fn numbers(value: &Value) -> Vec<f64> {
    value.as_array().map_or(Vec::new(), |values| values.iter().map(|value| value.as_f64().unwrap_or(0.0)).collect())
}

/// The readings of one run, in the order of their updates.
pub(super) fn readings(file: &Path, position: &str) -> Result<Vec<Reading>> {
    if position != "any" {
        return readings_at(file, position);
    }
    let either = |(at_c, mut at_b): (Reading, Reading)| {
        at_b.least = THERE;
        if at_c.leader().is_none() && at_b.leader().is_some() { at_b } else { at_c }
    };
    Ok(readings_at(file, "c")?.into_iter().zip(readings_at(file, "b")?).map(either).collect())
}

fn readings_at(file: &Path, position: &str) -> Result<Vec<Reading>> {
    let (states, place) = place_of(position)?;
    let mut readings = Vec::new();
    for line in std::fs::read_to_string(file)?.lines() {
        let line: Value = serde_json::from_str(line)?;
        let state = &line[states][place];
        readings.push(Reading {
            update: line["update"].as_u64().ok_or("a reading has no update")? as usize,
            loss: line["log"]["train"].as_f64().unwrap_or(f64::NAN),
            seen: line["log"]["seen"].as_f64().unwrap_or(f64::NAN),
            quotient: state["quotient"].as_f64().unwrap_or(0.0),
            least: if position == "c" { THERE } else { 0.0 },
            characters: numbers(&state["characters"]),
            waves: numbers(&state["waves"]),
            table: numbers(&line["table"]["characters"]),
        });
    }
    readings.sort_by_key(|reading| reading.update);
    Ok(readings)
}

/// The places of the values in falling order, counted from 1 as characters are.
pub(super) fn ranked(values: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (1..=values.len()).collect();
    order.sort_by(|&one, &other| values[other - 1].total_cmp(&values[one - 1]));
    order
}

impl Reading {
    /// The character that leads, if the reading has characters.
    pub(super) fn leader(&self) -> Option<usize> {
        let first = ranked(&self.characters)[0];
        (self.characters[first - 1] >= LEADS && self.quotient >= self.least).then_some(first)
    }

    /// The winners, the strongest first; none if no character leads.
    pub(super) fn winners(&self) -> Vec<usize> {
        if self.leader().is_none() {
            return Vec::new();
        }
        ranked(&self.characters).into_iter().filter(|character| self.characters[character - 1] >= WINS).collect()
    }
}

fn common_divisor(one: usize, other: usize) -> usize {
    if other == 0 { one } else { common_divisor(other, one % other) }
}

/// The greatest number that divides 96 and all of the characters.
pub(super) fn divisor(characters: &[usize]) -> usize {
    characters.iter().fold(96, |divisor, &character| common_divisor(divisor, character))
}

fn listed(values: &[f64], count: usize, least: f64) -> String {
    let strong = ranked(values).into_iter().take(count).filter(|place| values[place - 1] >= least);
    strong.map(|place| format!("{place}:{:.0}", 100.0 * values[place - 1])).collect::<Vec<_>>().join(" ")
}

pub(super) fn story(args: &[String]) -> Result<()> {
    let [position, files @ ..] = args else {
        return Err("usage: why characters story b|c|any READINGS.jsonl...".into());
    };
    for file in files {
        let readings = readings(Path::new(file), position)?;
        println!("{file}");
        println!("  update   loss   seen  1/divisor  quotient  winners at {position} | waves | table");
        let mut came: Vec<(usize, usize)> = Vec::new();
        for reading in &readings {
            let winners = reading.winners();
            for &winner in &winners {
                if came.iter().all(|&(known, _)| known != winner) {
                    came.push((winner, reading.update));
                }
            }
            let share =
                if winners.is_empty() { "    -".into() } else { format!("{:.3}", 1.0 / divisor(&winners) as f64) };
            println!(
                "  {:6} {:6.3} {:6.3}      {share}    {:6.3}  {} | {} | {}",
                reading.update,
                reading.loss,
                reading.seen,
                reading.quotient,
                if winners.is_empty() { "-".into() } else { listed(&reading.characters, 8, WINS) },
                listed(&reading.waves, 4, 0.08),
                listed(&reading.table, 5, 0.04)
            );
        }
        let order: Vec<String> = came.iter().map(|(character, update)| format!("{character} at {update}")).collect();
        println!("  came: {}", order.join(", "));
    }
    Ok(())
}

/// Pearson's correlation, none if one side is constant.
pub(super) fn correlation(one: &[f64], other: &[f64]) -> Option<f64> {
    let count = one.len() as f64;
    let (mean_one, mean_other) = (one.iter().sum::<f64>() / count, other.iter().sum::<f64>() / count);
    let product: f64 = one.iter().zip(other).map(|(a, b)| (a - mean_one) * (b - mean_other)).sum();
    let squares = |values: &[f64], mean: f64| values.iter().map(|value| (value - mean).powi(2)).sum::<f64>();
    let size = (squares(one, mean_one) * squares(other, mean_other)).sqrt();
    (size > 0.0).then(|| product / size)
}

/// The runs `folder/arm-s*.jsonl`, each with the number after its last `s`.
fn runs(folder: &str, arm: &str) -> Result<Vec<(u64, PathBuf)>> {
    let mut runs = Vec::new();
    for entry in std::fs::read_dir(folder)? {
        let path = entry?.path();
        let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
        let seed = name
            .strip_prefix(arm)
            .and_then(|rest| rest.strip_prefix("-s"))
            .and_then(|rest| rest.strip_suffix(".jsonl"));
        if let Some(seed) = seed.and_then(|seed| seed.parse().ok()) {
            runs.push((seed, path));
        }
    }
    runs.sort();
    Ok(runs)
}

/// The share of the other characters that a character is stronger than in a table, the real one counted twice.
fn standing(shares: &[f64], character: usize) -> f64 {
    let mut values = shares.to_vec();
    if let Some(real) = values.get_mut(REAL - 1) {
        *real *= 2.0;
    }
    let below = values.iter().filter(|&&value| value < values[character - 1]).count();
    below as f64 / (values.len() - 1) as f64
}

/// `mean ± standard error` of the values, and how many they are.
fn summary(values: &[f64]) -> String {
    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    let variance = values.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / (count - 1.0).max(1.0);
    format!("{mean:.3} ± {:.3} of {}", (variance / count).sqrt(), values.len())
}

/// `frequency` folded into 0 to 48, as `k` and `96 − k` are one character.
fn folded(frequency: usize) -> usize {
    (frequency % 96).min(96 - frequency % 96)
}

/// Whether one of two characters is twice or three times the other.
fn related(one: usize, other: usize) -> bool {
    [2, 3].iter().any(|times| folded(times * one) == other || folded(times * other) == one)
}

/// Of a set of winners with two or more besides 48, or with 24, whether two of them add up to 48, 24 with itself.
fn partners(winners: &[usize]) -> Option<(Vec<usize>, bool)> {
    let others: Vec<usize> = winners.iter().copied().filter(|&winner| winner != REAL).collect();
    if !winners.contains(&REAL) || (others.len() < 2 && !others.contains(&(REAL / 2))) {
        return None;
    }
    let found = others.iter().any(|&one| others.contains(&(REAL - one)));
    Some((winners.to_vec(), found))
}

/// How often a set of `count` of the 47 characters beside 48, drawn evenly, has 24 or two that add up to 48: it has not if it takes no more than
/// one of each of the 23 pairs, `C(23, count) · 2^count` sets of `C(47, count)`.
fn chance_of_partners(count: usize) -> f64 {
    let without = (0..count).map(|taken| 2.0 * (23.0 - taken as f64).max(0.0) / (47.0 - taken as f64)).product::<f64>();
    1.0 - without
}

/// The first update of a log after which the share answered of `name` is above `least`.
fn passed(log: &str, name: &str, least: f64) -> Option<usize> {
    log.lines().find_map(|line| {
        let words: Vec<&str> = line.split_whitespace().collect();
        let share: f64 = words.get(words.iter().position(|word| *word == name)? + 3)?.parse().ok()?;
        (share > least).then(|| words[0].parse().ok()).flatten()
    })
}

pub(super) fn roads(args: &[String]) -> Result<()> {
    let [folder, arm, logs] = args else { return Err("usage: why characters roads FOLDER ARM RUNS".into()) };
    let (mut apart, mut agree, mut counted) = (0, 0, 0);
    println!("run: x at b, at c when 0.2 of the seen are first answered; at b at 50,000 and 160,000; a table stage");
    let runs = runs(folder, arm)?;
    for (seed, file) in &runs {
        let (at_b, at_c) = (readings(file, "b")?, readings(file, "c")?);
        let first = at_c.iter().position(|reading| reading.seen >= 0.2);
        let shares = first.map(|first| (at_b[first].quotient, at_c[first].quotient));
        apart += usize::from(shares.is_some_and(|(at_b, at_c)| at_b <= 0.02 && at_c >= 0.5));
        let holder = |update: usize| {
            let reading = at_b.iter().find(|reading| reading.update == update)?;
            let wave = ranked(&reading.waves)[0];
            Some(match reading.leader() {
                Some(character) => format!("character {character} ({:.2})", reading.characters[character - 1]),
                None if reading.waves[wave - 1] >= 0.1 => format!("wave {wave} ({:.2})", reading.waves[wave - 1]),
                None => "neither".into(),
            })
        };
        let log = std::fs::read_to_string(Path::new(logs).join(format!("s{seed}")).join("train.log"))?;
        let (held, pairs) = (passed(&log, "held-out", 0.9), passed(&log, "pairs", 0.1));
        let table = match (held, pairs) {
            (Some(held), Some(pairs)) => Some(held < pairs),
            (Some(_), None) => Some(true),
            (None, Some(_)) => Some(false),
            (None, None) => None,
        };
        let led = at_b.iter().find(|reading| reading.update == 50_000).map(|reading| reading.leader().is_some());
        if let (Some(table), Some(led)) = (table, led) {
            counted += 1;
            agree += usize::from(table == led);
        }
        println!(
            "  {arm}-s{seed}: {shares:.3?}; {:?}, {:?}; {table:?} ({held:?}, {pairs:?})",
            holder(50_000),
            holder(160_000)
        );
    }
    println!("x at c (0.5 or more) and not at b (0.02 or less): {apart} of {}", runs.len());
    println!("a leader at b at 50,000 goes with a table stage, none with none: {agree} of {counted}");
    Ok(())
}

pub(super) fn census(args: &[String]) -> Result<()> {
    let [position, folder, arm] = args else { return Err("usage: why characters census b|c|any FOLDER ARM".into()) };
    let updates_of_table = [1_000, 2_000, 5_000, 7_500, 10_000, 20_000];
    let (mut at_start, mut before, mut kept) = (Vec::new(), Vec::new(), vec![Vec::new(); updates_of_table.len()]);
    let leads = [2_500, 5_000, 7_500, 10_000];
    let mut ahead = vec![Vec::new(); leads.len()];
    let (mut under, mut of_divisor, mut second) = (0, 0, [Vec::new(), Vec::new()]);
    let (mut sums, mut sums_of_two, mut chances) = (Vec::new(), Vec::new(), Vec::new());
    println!(
        "run: first leader at update (its divisor), standing in the first table and in the last before; first winners; second 5,000 updates on; under 1/divisor + 0.12; two that add up to 48 in the first set that could"
    );
    for (seed, file) in runs(folder, arm)? {
        let readings = readings(&file, position)?;
        let first_table = &readings[0].table;
        for (kept, update) in kept.iter_mut().zip(updates_of_table) {
            kept.extend(
                readings
                    .iter()
                    .find(|reading| reading.update == update)
                    .and_then(|reading| correlation(&first_table[..REAL - 1], &reading.table[..REAL - 1])),
            );
        }
        let Some(led) = readings.iter().position(|reading| reading.leader().is_some()) else {
            println!("  {arm}-s{seed}: none leads");
            continue;
        };
        let reading = &readings[led];
        let leader = reading.leader().unwrap_or_default();
        let last = &readings[led.saturating_sub(1)];
        at_start.push(standing(first_table, leader));
        before.push(standing(&last.table, leader));
        for (ahead, lead) in ahead.iter_mut().zip(leads) {
            let earlier = readings.iter().find(|earlier| earlier.update + lead == reading.update);
            ahead.extend(earlier.map(|earlier| standing(&earlier.table, leader)));
        }
        let with_divisor: Vec<(f64, f64)> = readings
            .iter()
            .filter(|reading| !reading.winners().is_empty() && !reading.seen.is_nan())
            .map(|reading| (divisor(&reading.winners()) as f64, reading.seen))
            .filter(|&(divisor, _)| divisor > 1.0)
            .collect();
        let fitting = with_divisor.iter().filter(|(divisor, seen)| *seen <= 1.0 / divisor + 0.12).count();
        (under, of_divisor) = (under + fitting, of_divisor + with_divisor.len());
        let later = readings.iter().find(|later| later.update >= reading.update + 5_000);
        let pair = later.map(|later| ranked(&later.characters)).map(|ranked| (ranked[0], ranked[1]));
        second[usize::from(leader == REAL)].extend(pair.map(|(one, other)| f64::from(u8::from(related(one, other)))));
        let partners = readings.iter().find_map(|reading| partners(&reading.winners()));
        if leader == REAL {
            sums.extend(partners.as_ref().map(|(_, found)| f64::from(u8::from(*found))));
            if let Some((winners, found)) = partners.as_ref().filter(|(winners, _)| winners.len() > 2) {
                sums_of_two.push(f64::from(u8::from(*found)));
                chances.push(chance_of_partners(winners.len() - 1));
            }
        }
        println!(
            "  {arm}-s{seed}: {leader} at {} ({}), {:.2}, {:.2}; {:?}; {pair:?}; {fitting} of {}; {partners:?}",
            reading.update,
            divisor(&[leader]),
            standing(first_table, leader),
            standing(&last.table, leader),
            reading.winners(),
            with_divisor.len()
        );
    }
    println!(
        "standing of the first leader in the first table {}, in the last table before {} (chance 0.5)",
        summary(&at_start),
        summary(&before)
    );
    for (ahead, lead) in ahead.iter().zip(leads) {
        println!("standing of the first leader in the table {lead} updates before it leads {}", summary(ahead));
    }
    println!("share answered at most 1/divisor + 0.12 in {under} of {of_divisor} readings with a divisor above 1");
    println!(
        "the two strongest 5,000 updates on are twice or three times one another: {} led first by 48, {} by others",
        summary(&second[1]),
        summary(&second[0])
    );
    println!(
        "of the runs that 48 leads first, the first set with two others or 24 has two that add up to 48: {}",
        summary(&sums)
    );
    println!(
        "  the same of the sets with two others or more: {}, chance {:.3}",
        summary(&sums_of_two),
        chances.iter().sum::<f64>() / chances.len().max(1) as f64
    );
    for (kept, update) in kept.iter().zip(updates_of_table) {
        println!("the table's shares at {update} correlate with the first ones by {}", summary(kept));
    }
    Ok(())
}

/// What `compare` looks at in a run: winning, the shares and the table's shares at the update, and who led first.
struct Outcome {
    seed: u64,
    winning: Vec<f64>,
    shares: Vec<f64>,
    table: Vec<f64>,
    first: Option<usize>,
}

fn outcomes(position: &str, folder: &str, arm: &str, update: Option<usize>) -> Result<Vec<Outcome>> {
    let mut outcomes = Vec::new();
    for (seed, file) in runs(folder, arm)? {
        let readings = readings(&file, position)?;
        let Some(end) = update.or(readings.last().map(|reading| reading.update)) else { continue };
        let first = readings.iter().filter(|reading| reading.update <= end).find_map(Reading::leader);
        let Some(reading) = readings.into_iter().find(|reading| reading.update == end) else { continue };
        let winners = reading.winners();
        let winning =
            (1..=reading.characters.len()).map(|character| f64::from(u8::from(winners.contains(&character)))).collect();
        println!(
            "  {arm}-s{seed}: first {first:?}, winners {winners:?}, divisor {}, seen {:.3}",
            divisor(&winners),
            reading.seen
        );
        outcomes.push(Outcome { seed, winning, shares: reading.characters, table: reading.table, first });
    }
    Ok(outcomes)
}

pub(super) fn compare(args: &[String]) -> Result<()> {
    let [position, update, folder, one, other] = args else {
        return Err("usage: why characters compare b|c|any UPDATE FOLDER ARM ARM".into());
    };
    let at = if update == "last" { None } else { Some(update.parse()?) };
    let ones = outcomes(position, folder, one, at)?;
    let mut others = Vec::new();
    for arm in other.split(',') {
        others.extend(outcomes(position, folder, arm, at)?);
    }
    let pairs: Vec<(&Outcome, &Outcome)> =
        others.iter().filter_map(|other| Some((ones.iter().find(|one| one.seed == other.seed)?, other))).collect();
    let measures: [(&str, fn(&Outcome, &Outcome) -> Option<f64>); 4] = [
        ("winning", |one, other| correlation(&one.winning, &other.winning)),
        ("shares", |one, other| correlation(&one.shares, &other.shares)),
        ("shares of the table", |one, other| correlation(&one.table[..REAL - 1], &other.table[..REAL - 1])),
        ("the same first leader", |one, other| Some(f64::from(u8::from(one.first? == other.first?)))),
    ];
    println!("{} pairs of runs of one seed, {one} and {other}, at {position}, update {update}", pairs.len());
    for (name, measure) in measures {
        let mean = |values: &[f64]| values.iter().sum::<f64>() / values.len().max(1) as f64;
        let own: Vec<f64> = pairs.iter().filter_map(|(one, other)| measure(one, other)).collect();
        let strange: Vec<f64> = (0..pairs.len())
            .flat_map(|i| (0..pairs.len()).map(move |j| (i, j)))
            .filter(|&(i, j)| pairs[i].0.seed != pairs[j].0.seed)
            .filter_map(|(i, j)| measure(pairs[i].0, pairs[j].1))
            .collect();
        let deviation =
            (own.iter().map(|value| (value - mean(&own)).powi(2)).sum::<f64>() / (own.len().max(2) - 1) as f64).sqrt();
        let (mut random, mut order) = (Random(1), (0..pairs.len()).collect::<Vec<_>>());
        let mut as_well = 0;
        for _ in 0..10_000 {
            random.shuffle(&mut order);
            let matched: Vec<f64> = (0..pairs.len()).filter_map(|i| measure(pairs[i].0, pairs[order[i]].1)).collect();
            as_well += usize::from(mean(&matched) >= mean(&own) - 1e-12);
        }
        println!(
            "  {name}: {:.2} ± {:.2} (from {:.2} to {:.2}, {} pairs), different seeds {:.2}, chance {:.4}",
            mean(&own),
            deviation / (own.len().max(1) as f64).sqrt(),
            own.iter().copied().fold(f64::INFINITY, f64::min),
            own.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            own.len(),
            mean(&strange),
            as_well as f64 / 10_000.0
        );
        let each = pairs.iter().filter_map(|(one, other)| Some(format!("{} {:.2}", one.seed, measure(one, other)?)));
        println!("    {}", each.collect::<Vec<_>>().join(", "));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn families_and_standings() {
        // 2 · 43 = 96 − 10, 3 · 43 = 96 + 33 and 2 · 28 = 96 − 40.
        assert!(related(43, 10) && related(33, 43) && related(28, 40) && !related(43, 28));
        assert_eq!(partners(&[48, 31, 17]), Some((vec![48, 31, 17], true)));
        assert_eq!((partners(&[48, 31]), partners(&[48, 24]).is_some_and(|(_, found)| found)), (None, true));
        // Of the 1,081 pairs 23 add up to 48 and 46 have 24.
        assert!(
            (chance_of_partners(2) - 69.0 / 1081.0).abs() < 1e-12 && (chance_of_partners(1) - 1.0 / 47.0).abs() < 1e-12
        );
        let log = "  250  train 4.5  seen 4.5 acc 0.02  held-out 4.5 acc 0.02  pairs 5.0 acc 0.01  0.2 s\n  500  train 1.0  seen 1.0 acc 0.95  held-out 1.1 acc 0.93  pairs 9.0 acc 0.01  0.4 s\n";
        assert_eq!((passed(log, "held-out", 0.9), passed(log, "pairs", 0.1)), (Some(500), None));
        assert_eq!((standing(&[0.1, 0.4, 0.2], 2), standing(&[0.1, 0.4, 0.2], 3)), (1.0, 0.5));
    }

    #[test]
    fn winners_and_their_divisor() {
        let mut characters = vec![0.0; 48];
        (characters[27], characters[39], characters[11], characters[4]) = (0.7, 0.16, 0.06, 0.04);
        let empty = Vec::new;
        let mut reading = Reading {
            update: 0,
            loss: 0.0,
            seen: 0.0,
            quotient: 0.0,
            least: 0.0,
            characters,
            waves: empty(),
            table: empty(),
        };
        assert_eq!((reading.leader(), reading.winners()), (Some(28), vec![28, 40, 12]));
        assert_eq!((divisor(&[28, 40, 12]), divisor(&[39, 48]), divisor(&[48]), divisor(&[28, 23])), (4, 3, 48, 1));
        reading.least = THERE;
        assert!(reading.leader().is_none());
        (reading.least, reading.characters[27]) = (0.0, 0.19);
        assert!(reading.leader().is_none() && reading.winners().is_empty());
        assert!((correlation(&[1.0, 2.0, 3.0], &[3.0, 5.0, 7.0]).unwrap() - 1.0).abs() < 1e-12);
    }
}
