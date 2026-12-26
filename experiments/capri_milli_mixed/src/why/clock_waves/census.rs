//! What the readings of [`super::read`] say over the seeds: which waves win, with whom, when they can be told, and
//! whether their number goes along with the time of the switch.

use super::company::even_rank;
use super::read::FREQUENCIES;
use crate::Result;
use crate::data::Random;
use crate::model::P;
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;

/// The share of the clock's power from which on a wave counts as a winner.
pub(super) const MARK: f64 = 0.05;
/// Random multiples, or random sets, of a test.
const DRAWS: usize = 10_000;

/// The waves of a model at one update, as `read` wrote them.
#[derive(Clone)]
pub(super) struct Reading {
    pub(super) rows: Vec<f64>,
    /// The share of each frequency in the clock's power.
    pub(super) clock: Vec<f64>,
    /// The amplitude of each cosine.
    pub(super) cosines: Vec<f64>,
    pub(super) shape: f64,
    pub(super) table: f64,
}

/// The readings of a run by their updates.
pub(super) type Readings = BTreeMap<usize, Reading>;

/// The runs of `files`, by their directories.
pub(super) fn readings(files: &[&String]) -> Result<BTreeMap<String, Readings>> {
    let mut runs = BTreeMap::<String, Readings>::new();
    for file in files {
        for line in std::fs::read_to_string(file)?.lines() {
            let line: Value = serde_json::from_str(line)?;
            let list = |name: &str| -> Result<Vec<f64>> {
                let values = line[name].as_array().ok_or_else(|| format!("{file}: no {name}"))?;
                Ok(values.iter().filter_map(Value::as_f64).collect())
            };
            let number = |name: &str| line[name].as_f64().ok_or_else(|| format!("{file}: no {name}"));
            let (cosines, sines) = (list("cosines")?, list("sines")?);
            let powers: Vec<f64> =
                cosines.iter().zip(&sines).map(|(cosine, sine)| cosine * cosine + sine * sine).collect();
            let total: f64 = powers.iter().sum();
            let clock = powers.iter().map(|power| power / total).collect();
            let reading =
                Reading { rows: list("rows")?, clock, cosines, shape: number("shape")?, table: number("table")? };
            let run = line["run"].as_str().ok_or("a reading without its run")?.to_string();
            runs.entry(run).or_default().insert(number("update")? as usize, reading);
        }
    }
    Ok(runs)
}

/// A report of `recipe`: the update, and the shares answered of the other held-out triples and of the hidden pairs.
pub(super) fn reports(dir: &Path) -> Result<Vec<(usize, f64, f64)>> {
    let text = std::fs::read_to_string(dir.join("train.log"))?;
    let mut reports = Vec::new();
    for line in text.lines() {
        let words: Vec<&str> = line.split_whitespace().collect();
        let after = |name: &str| {
            words.iter().position(|word| *word == name).and_then(|at| words.get(at + 3)?.parse::<f64>().ok())
        };
        if let (Some(Ok(update)), Some(held), Some(pairs)) =
            (words.first().map(|word| word.parse()), after("held-out"), after("pairs"))
        {
            reports.push((update, held, pairs));
        }
    }
    Ok(reports)
}

/// The first report in which the hidden pairs are above `share`.
pub(super) fn switched(reports: &[(usize, f64, f64)], share: f64) -> Option<usize> {
    reports.iter().find(|report| report.2 >= share).map(|report| report.0)
}

/// Which waves, counted from 0 for the frequency 1, hold [`MARK`] of `shares`.
pub(super) fn winners(shares: &[f64]) -> Vec<usize> {
    (0..shares.len()).filter(|&at| shares[at] >= MARK).collect()
}

/// The wave whose frequency is that of `at` times `factor`. The map is a symmetry of the second step alone, `q = x + c`, and not of a run: see
/// [`super::favoured`].
pub(super) fn multiple(at: usize, factor: usize) -> usize {
    let product = (at + 1) * factor % P;
    product.min(P - product) - 1
}

/// How well `values` tell the waves of `chosen` from the others: the share of pairs in the right order, 0.5 by chance.
pub(super) fn area(values: &[f64], chosen: &[usize]) -> f64 {
    let (mut right, mut pairs) = (0.0, 0.0);
    for &one in chosen {
        for other in (0..values.len()).filter(|other| !chosen.contains(other)) {
            pairs += 1.0;
            right += if values[one] > values[other] {
                1.0
            } else if values[one] == values[other] {
                0.5
            } else {
                0.0
            };
        }
    }
    right / pairs
}

/// The mean and its standard error.
pub(super) fn mean_error(values: &[f64]) -> (f64, f64) {
    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    let variance = values.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / (count - 1.0).max(1.0);
    (mean, (variance / count).sqrt())
}

fn ranks(values: &[f64]) -> Vec<f64> {
    let below = |value: f64| values.iter().filter(|&&other| other < value).count() as f64;
    let same = |value: f64| values.iter().filter(|&&other| other == value).count() as f64;
    values.iter().map(|&value| below(value) + (same(value) - 1.0) / 2.0).collect()
}

/// Spearman's rank correlation.
pub(super) fn rank_correlation(first: &[f64], second: &[f64]) -> f64 {
    let (first, second) = (ranks(first), ranks(second));
    let (a, b) = (mean_error(&first).0, mean_error(&second).0);
    let sum = |f: &dyn Fn(f64, f64) -> f64| first.iter().zip(&second).map(|(x, y)| f(x - a, y - b)).sum::<f64>();
    sum(&|x, y| x * y) / (sum(&|x, _| x * x) * sum(&|_, y| y * y)).sqrt()
}

/// The chi-square of the counts of the 48 waves in `sets` against even counts, and the share of random multiples of the sets
/// that reach it: a test against waves that all win alike, which keeps the relations within a set.
pub(super) fn evenness(sets: &[Vec<usize>], random: &mut Random) -> (f64, f64) {
    let all: usize = sets.iter().map(Vec::len).sum();
    let even = all as f64 / FREQUENCIES as f64;
    let square = |spin: &mut dyn FnMut() -> usize| {
        let mut counts = [0f64; FREQUENCIES];
        sets.iter().for_each(|set| {
            let factor = spin();
            set.iter().for_each(|&at| counts[multiple(at, factor)] += 1.0);
        });
        counts.iter().map(|count| (count - even).powi(2) / even).sum::<f64>()
    };
    let seen = square(&mut || 1);
    let reached = (0..DRAWS).filter(|_| square(&mut || 1 + random.below(P - 1)) >= seen).count();
    (seen, (reached + 1) as f64 / (DRAWS + 1) as f64)
}

/// How many relations the frequencies of `set` have: sums `k1 ± k2 ± k3 = 0` of three, and pairs with `k2 = ± factor · k1`.
pub(super) fn relations(set: &[usize], factor: usize) -> (usize, usize) {
    let (mut sums, mut multiples) = (0, 0);
    for (i, &one) in set.iter().enumerate() {
        for (j, &two) in set.iter().enumerate().skip(i + 1) {
            for &three in &set[j + 1..] {
                let (one, two, three) = (one + 1, two + 1, three + 1);
                sums += usize::from(one + two == three || one + two + three == P);
            }
            multiples += usize::from(multiple(one, factor) == two || multiple(two, factor) == one);
        }
    }
    (sums, multiples)
}

/// Prints how many relations the sets have, against random sets of the same sizes.
pub(super) fn relations_of(sets: &[Vec<usize>], random: &mut Random) {
    let drawn = |random: &mut Random| -> Vec<Vec<usize>> {
        let mut all: Vec<usize> = (0..FREQUENCIES).collect();
        let mut one = |size: usize| {
            random.shuffle(&mut all);
            let mut set = all[..size].to_vec();
            set.sort_unstable();
            set
        };
        sets.iter().map(|set| one(set.len())).collect()
    };
    let count = |sets: &[Vec<usize>], factor: usize| -> [f64; 2] {
        let both =
            sets.iter().map(|set| relations(set, factor)).fold((0, 0), |sum, one| (sum.0 + one.0, sum.1 + one.1));
        [both.0 as f64, both.1 as f64]
    };
    for (name, factor, which) in
        [("sums of three", 1, 0), ("doublings", 2, 1), ("triplings", 3, 1), ("fourfolds", 4, 1), ("fivefolds", 5, 1)]
    {
        let seen = count(sets, factor)[which];
        let chance: Vec<f64> = (0..DRAWS / 5).map(|_| count(&drawn(random), factor)[which]).collect();
        let (mean, _) = mean_error(&chance);
        let spread = (chance.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / chance.len() as f64).sqrt();
        let beyond = chance.iter().filter(|value| (*value - mean).abs() >= (seen - mean).abs()).count();
        println!(
            "  {name}: {seen} seen, {mean:.1} ± {spread:.1} in random sets, p {:.4}",
            (beyond + 1) as f64 / (chance.len() + 1) as f64
        );
    }
}

/// `census READINGS.jsonl...`: of the runs whose last model has 90% of the hidden pairs right.
pub fn census(args: &[String]) -> Result<()> {
    let runs = readings(&args.iter().collect::<Vec<_>>())?;
    let mut random = Random(0x63656e737573);
    let mut done = Vec::new();
    println!("run, 90% of the other held-out, 10%, 50%, 90% of the hidden pairs; winners at the end by their size");
    for (run, readings) in &runs {
        let reports = reports(Path::new(run))?;
        let (&last, reading) = readings.last_key_value().ok_or("a run without readings")?;
        let right = reports.iter().filter(|report| report.0 <= last).next_back().map_or(0.0, |report| report.2);
        let mut won = winners(&reading.clock);
        let held = reports.iter().find(|report| report.1 >= 0.9).map(|report| report.0);
        let times = [0.1, 0.5, 0.9].map(|share| switched(&reports, share));
        let show = |time: Option<usize>| time.map_or("-".into(), |time| format!("{:.2}", time as f64 / 1000.0));
        won.sort_by(|a, b| reading.clock[*b].total_cmp(&reading.clock[*a]));
        let names: Vec<String> = won.iter().map(|&at| format!("{}:{:.2}", at + 1, reading.cosines[at])).collect();
        let name = Path::new(run).file_name().map_or(run.clone(), |name| name.to_string_lossy().into_owned());
        println!(
            "{name:>8} {:>7} {:>7} {:>7} {:>7}  {last}, {:.1}% right, share {:.2}, {} waves: {}",
            show(held),
            show(times[0]),
            show(times[1]),
            show(times[2]),
            100.0 * right,
            reading.shape / (reading.shape + reading.table),
            won.len(),
            names.join(" ")
        );
        won.sort_unstable();
        if let (true, Some(time)) = (right >= 0.9, times[0]) {
            done.push((readings, won, time, reports, run.contains("hidden-pairs")));
        }
    }
    let sets: Vec<Vec<usize>> = done.iter().map(|one| one.1.clone()).collect();
    if sets.len() < 3 {
        return Ok(());
    }
    let sizes: Vec<f64> = sets.iter().map(|set| set.len() as f64).collect();
    let (mean, error) = mean_error(&sizes);
    println!("\n{} runs on the clock, {mean:.2} ± {error:.2} winners", sets.len());
    let mut counts = [0usize; FREQUENCIES];
    sets.iter().flatten().for_each(|&at| counts[at] += 1);
    println!("wins of each frequency from 1 on: {counts:?}");
    let (square, chance) = evenness(&sets, &mut random);
    println!("chi-square against even counts {square:.1}, 47 degrees; random multiples reach it with {chance:.3}");
    relations_of(&sets, &mut random);
    let times: Vec<f64> = done.iter().map(|one| one.2 as f64).collect();
    println!(
        "number of winners against the time of 10% of the hidden pairs: rank correlation {:.2} over {}",
        rank_correlation(&sizes, &times),
        sizes.len()
    );
    // A run left by a rule if the hidden pairs pass 10% before the other held-out triples pass 90%. The recorded runs are of an earlier build
    // and read at 441,047, the cohort at 160,000.
    let every: &[bool] = &[true, false];
    for (name, by_rule, recorded) in [
        ("by a rule", true, every),
        ("with a table stage", false, every),
        ("recorded, by a rule", true, &every[..1]),
        ("recorded, with a table stage", false, &every[..1]),
        ("cohort, by a rule", true, &every[1..]),
        ("cohort, with a table stage", false, &every[1..]),
    ] {
        let picked = done.iter().zip(&sizes).filter(|(one, _)| {
            let held = one.3.iter().find(|report| report.1 >= 0.9).map_or(usize::MAX, |report| report.0);
            (one.2 < held) == by_rule && recorded.contains(&one.4)
        });
        let picked: Vec<_> = picked.collect();
        let own: Vec<Vec<usize>> = picked.iter().map(|(one, _)| one.1.clone()).collect();
        let (sizes, times): (Vec<f64>, Vec<f64>) = picked.iter().map(|(one, size)| (**size, one.2 as f64)).unzip();
        if sizes.len() > 1 {
            let (mean, error) = mean_error(&sizes);
            println!(
                "{name}: {} runs, {mean:.2} ± {error:.2} winners, against the time {:.2}",
                sizes.len(),
                rank_correlation(&sizes, &times)
            );
            relations_of(&own, &mut random);
        }
    }
    let spread: Vec<f64> = done
        .iter()
        .map(|one| {
            let last = one.0.last_key_value().unwrap().1;
            1.0 / last.clock.iter().map(|share| share * share).sum::<f64>()
        })
        .collect();
    println!(
        "effective number 1 / Σ share²: {:.2} ± {:.2}, against the time {:.2}",
        mean_error(&spread).0,
        mean_error(&spread).1,
        rank_correlation(&spread, &times)
    );
    // When the winners can be told, at the updates that all runs have and at their own switch.
    println!(
        "\nupdate, runs, area under the curve of the rows' power and of the clock's cosine, chance 0.5; share of the clock's leading waves that win"
    );
    let mut updates = BTreeMap::<usize, usize>::new();
    done.iter().flat_map(|one| one.0.keys()).for_each(|&update| *updates.entry(update).or_default() += 1);
    let line = |name: String, picked: &[(&Reading, &Vec<usize>)]| {
        let of = |values: &dyn Fn(&Reading) -> Vec<f64>| -> (f64, f64) {
            mean_error(&picked.iter().map(|(reading, won)| area(&values(reading), won)).collect::<Vec<_>>())
        };
        let leading: Vec<f64> = picked
            .iter()
            .map(|(reading, won)| {
                let mut order: Vec<usize> = (0..FREQUENCIES).collect();
                order.sort_by(|a, b| reading.cosines[*b].total_cmp(&reading.cosines[*a]));
                order[..won.len()].iter().filter(|at| won.contains(at)).count() as f64 / won.len() as f64
            })
            .collect();
        let (rows, clock, leading) =
            (of(&|reading| reading.rows.clone()), of(&|reading| reading.cosines.clone()), mean_error(&leading));
        println!(
            "{name:>12} {:>3}  rows {:.3} ± {:.3}  clock {:.3} ± {:.3}  leading {:.2} ± {:.2}",
            picked.len(),
            rows.0,
            rows.1,
            clock.0,
            clock.1,
            leading.0,
            leading.1
        );
    };
    for (&update, _) in updates.iter().filter(|(_, count)| **count >= done.len().min(3)) {
        let picked: Vec<(&Reading, &Vec<usize>)> =
            done.iter().filter_map(|one| Some((one.0.get(&update)?, &one.1))).collect();
        line(update.to_string(), &picked);
    }
    // The last readings at or before the stages of each run.
    for (name, share, of_pairs) in
        [("exit", 0.1, false), ("90% held", 0.9, false), ("10% pairs", 0.1, true), ("90% pairs", 0.9, true)]
    {
        let picked: Vec<(&Reading, &Vec<usize>)> = done
            .iter()
            .filter_map(|one| {
                let time = one.3.iter().find(|report| (if of_pairs { report.2 } else { report.1 }) >= share)?.0;
                Some((one.0.range(1..=time).next_back()?.1, &one.1))
            })
            .collect();
        if picked.len() > 1 {
            line(name.to_string(), &picked);
        }
    }
    // The start's rows against the winners of other seeds, which are drawn from the same favoured waves.
    let starts: Vec<(&Reading, &Vec<usize>)> = done.iter().filter_map(|one| Some((one.0.get(&0)?, &one.1))).collect();
    if !starts.is_empty() {
        let mean = |order: &[usize]| {
            starts.iter().zip(order).map(|((reading, _), &of)| area(&reading.rows, starts[of].1)).sum::<f64>()
                / starts.len() as f64
        };
        let mut order: Vec<usize> = (0..starts.len()).collect();
        let seen = mean(&order);
        let drawn: Vec<f64> = (0..DRAWS)
            .map(|_| {
                random.shuffle(&mut order);
                mean(&order)
            })
            .collect();
        println!(
            "rows of update 0: {seen:.3}, for the winners of other seeds {:.3}, which reach it with p {:.4}",
            mean_error(&drawn).0,
            (drawn.iter().filter(|value| **value >= seen).count() + 1) as f64 / (DRAWS + 1) as f64
        );
    }
    Ok(())
}

/// `memory READINGS.jsonl...`: over all runs, how far the powers of the waves in the rows still go with those of the first rows, how
/// far the rows and the clock go together, and how many sums of three the eight largest waves of the clock have, and which share of random eights has a lower loss (see [`even_rank`]).
pub fn memory(args: &[String]) -> Result<()> {
    let mut random = Random(0x6d656d6f7279);
    let runs = readings(&args.iter().collect::<Vec<_>>())?;
    let mut updates: Vec<usize> = runs.values().flat_map(|readings| readings.keys().copied()).collect();
    updates.sort_unstable();
    updates.dedup();
    // Of 17,296 sets of three frequencies, the ones with a sum.
    let all: Vec<usize> = (0..FREQUENCIES).collect();
    let chance = 56.0 * relations(&all, 1).0 as f64 / 17_296.0;
    println!(
        "update, runs, rank correlation of the rows with the first rows, and with the clock; sums of three among the clock's eight largest, by chance {chance:.2}"
    );
    for update in updates {
        let (mut first, mut both, mut sums, mut even) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for readings in runs.values() {
            let (Some(start), Some(now)) = (readings.get(&0), readings.get(&update)) else { continue };
            first.push(rank_correlation(&start.rows, &now.rows));
            both.push(rank_correlation(&now.rows, &now.cosines));
            let mut order = all.clone();
            order.sort_by(|a, b| now.cosines[*b].total_cmp(&now.cosines[*a]));
            order.truncate(8);
            order.sort_unstable();
            sums.push(relations(&order, 1).0 as f64);
            even.push(even_rank(&order, &mut random));
        }
        let ((first, first_error), (both, both_error), (sums, sums_error)) =
            (mean_error(&first), mean_error(&both), mean_error(&sums));
        let (even, even_error) = mean_error(&even);
        println!(
            "{update:>8} {:>3}  first rows {first:+.3} ± {first_error:.3}  clock {both:+.3} ± {both_error:.3}  sums {sums:.2} ± {sums_error:.2}  loss rank {even:.3} ± {even_error:.3}",
            runs.len()
        );
    }
    Ok(())
}

/// `course READINGS.jsonl...`: of every run and update what is right, the clock's share, how well the rows and the clock tell the
/// waves that win in its last model, and the six largest waves of the clock with their amplitudes.
pub fn course(args: &[String]) -> Result<()> {
    for (run, readings) in readings(&args.iter().collect::<Vec<_>>())? {
        let reports = reports(Path::new(&run))?;
        let won = winners(&readings.last_key_value().ok_or("a run without readings")?.1.clock);
        println!("{run}: {:?} win", won.iter().map(|at| at + 1).collect::<Vec<_>>());
        println!("  update   held  pairs  shape  table   rows  clock  largest waves");
        for (update, reading) in &readings {
            let (_, held, pairs) = reports.iter().find(|report| report.0 >= *update).copied().unwrap_or_default();
            let mut order: Vec<usize> = (0..FREQUENCIES).collect();
            order.sort_by(|a, b| reading.cosines[*b].total_cmp(&reading.cosines[*a]));
            let mark = |at: usize| if won.contains(&at) { "*" } else { "" };
            let largest: Vec<String> =
                order[..8].iter().map(|&at| format!("{}{}:{:.2}", at + 1, mark(at), reading.cosines[at])).collect();
            println!(
                "{update:>8} {:>6.1} {:>6.1} {:>6.2} {:>6.2} {:>6.3} {:>6.3}  {}",
                100.0 * held,
                100.0 * pairs,
                reading.shape.sqrt(),
                reading.table.max(0.0).sqrt(),
                area(&reading.rows, &won),
                area(&reading.cosines, &won),
                largest.join(" ")
            );
        }
    }
    Ok(())
}

/// `outcome STARTS READINGS.jsonl...`: of the runs that started from `STARTS/NAME`, `NAME` their directory's, what became of the waves
/// that `plant` raised and cut there: how well the rows and the clock of each update tell them from the untouched ones, one line a run.
pub fn outcome(args: &[String]) -> Result<()> {
    let [starts, files @ ..] = args else { return Err("usage: outcome STARTS READINGS.jsonl...".into()) };
    println!(
        "run, update, share answered of the held-out and the hidden pairs; area of the raised over the untouched waves in the rows and the clock; of the cut ones"
    );
    let mut groups = BTreeMap::<(String, usize), Vec<[f64; 4]>>::new();
    for (run, readings) in readings(&files.iter().collect::<Vec<_>>())? {
        let name = Path::new(&run).file_name().ok_or("a run without a name")?.to_string_lossy().into_owned();
        let gains = super::plant::planned(&Path::new(starts).join(&name))?;
        let of =
            |test: &dyn Fn(f64) -> bool| -> Vec<usize> { (0..FREQUENCIES).filter(|&at| test(gains[at])).collect() };
        let (raised, cut, free) = (of(&|gain| gain > 1.0), of(&|gain| gain < 1.0), of(&|gain| gain == 1.0));
        let reports = reports(Path::new(&run))?;
        // Of the waves of `some` against the untouched ones alone.
        let over = |values: &[f64], some: &[usize]| -> f64 {
            let picked: Vec<f64> = some.iter().chain(&free).map(|&at| values[at]).collect();
            area(&picked, &(0..some.len()).collect::<Vec<_>>())
        };
        for (update, reading) in &readings {
            let (_, held, pairs) = reports.iter().find(|report| report.0 >= *update).copied().unwrap_or_default();
            let areas = [
                over(&reading.rows, &raised),
                over(&reading.cosines, &raised),
                over(&reading.rows, &cut),
                over(&reading.cosines, &cut),
            ];
            println!(
                "{name:>16} {update:>7} {:>5.1} {:>5.1}  raised {:.2} {:.2}  cut {:.2} {:.2}",
                100.0 * held,
                100.0 * pairs,
                areas[0],
                areas[1],
                areas[2],
                areas[3]
            );
            let arm = name.rsplit_once('-').map_or(name.clone(), |(arm, _)| arm.to_string());
            groups.entry((arm, *update)).or_default().push(areas);
        }
    }
    println!("\narm, update, runs: the means");
    for ((arm, update), areas) in groups {
        let of = |at: usize| mean_error(&areas.iter().map(|one| one[at]).collect::<Vec<_>>());
        let show = |at: usize| format!("{:.3} ± {:.3}", of(at).0, of(at).1);
        println!(
            "{arm:>12} {update:>7} {:>2}  raised, rows {} clock {}  cut, rows {} clock {}",
            areas.len(),
            show(0),
            show(1),
            show(2),
            show(3)
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relations_and_multiples_are_counted() {
        // 13 + 36 + 48 = 97, 42 · 2 = 84 = −13, and 13 · 3 = 39.
        let set: Vec<usize> = [13, 36, 42, 48].iter().map(|frequency| frequency - 1).collect();
        assert_eq!(relations(&set, 2), (1, 1));
        assert_eq!(relations(&[12, 38], 3), (0, 1));
        let mut seen: Vec<usize> = (0..FREQUENCIES).map(|at| multiple(at, 5)).collect();
        seen.sort_unstable();
        assert_eq!(seen, (0..FREQUENCIES).collect::<Vec<_>>());
    }

    #[test]
    fn areas_and_ranks_are_right() {
        let values = [0.1, 0.9, 0.5, 0.3];
        assert_eq!(area(&values, &[1, 2]), 1.0);
        assert_eq!(area(&values, &[0]), 0.0);
        assert_eq!(area(&values, &[1, 0]), 0.5);
        assert!((rank_correlation(&[1.0, 2.0, 3.0], &[10.0, 20.0, 900.0]) - 1.0).abs() < 1e-12);
    }

    /// Sets that always hold one frequency are found out, and even ones are not.
    #[test]
    fn a_favoured_frequency_is_found() {
        let mut random = Random(1);
        let favoured: Vec<Vec<usize>> = (0..20).map(|_| vec![7, 8 + random.below(20), 30 + random.below(18)]).collect();
        assert!(evenness(&favoured, &mut random).1 < 0.001);
        let even: Vec<Vec<usize>> =
            (0..20).map(|_| (0..3).map(|part| 16 * part + random.below(16)).collect()).collect();
        assert!(evenness(&even, &mut random).1 > 0.01);
    }
}
