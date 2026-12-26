//! `why division-first exits PLAIN ROOT ARM...`: the exits of the arms, the runs `ROOT/ARM/sSEED`, beside those of the plain
//! runs `PLAIN/sSEED` of the same seeds, and their ratios.
//!
//! `why division-first order READINGS.jsonl DIR...`: of each run, what the last model before the exit and the first
//! after it know of the quotient by the lines that `read` wrote, and the first models that pass the marks.

use super::reading::lines_of;
use super::training::LEFT;
use crate::Result;
use serde_json::Value;
use std::path::Path;

/// The readout from which a character counts as readable.
const READABLE: f64 = 0.4;

/// A stricter mark than [`LEFT`], set after two runs that are asked something at `b` had passed that one by drift, without
/// leaving: what they know at `b` answers a few windows more, `c = 0` say, and their standstill is lower.
const CLEAR: f64 = 4.35;

/// The reports of a log: the update, and the loss and the accuracy on the held-out triples.
pub(super) struct Report {
    update: usize,
    loss: f64,
    accuracy: f64,
}

pub(super) fn reports(log: &str) -> Vec<Report> {
    log.lines()
        .filter_map(|line| {
            let words: Vec<&str> = line.split_whitespace().collect();
            let at = words.iter().position(|&word| word == "held-out")?;
            Some(Report {
                update: words[0].parse().ok()?,
                loss: words.get(at + 1)?.parse().ok()?,
                accuracy: words.get(at + 3)?.parse().ok()?,
            })
        })
        .collect()
}

/// The first phase's length, as the first line of an arm's log has it; 0 of any other log.
fn first_phase(log: &str) -> usize {
    let words = log.lines().next().and_then(|line| line.split_once("first phase "));
    words.and_then(|(_, rest)| rest.split(' ').next()?.parse().ok()).unwrap_or(0)
}

/// The updates after the first phase until the first report below [`LEFT`], below [`CLEAR`] and with half of the answers right.
fn exits(directory: &Path) -> Result<([Option<usize>; 3], usize)> {
    let log = std::fs::read_to_string(directory.join("train.log"))?;
    let (first, reports) = (first_phase(&log), reports(&log));
    let of = |test: &dyn Fn(&Report) -> bool| {
        reports.iter().find(|one| one.update > first && test(one)).map(|one| one.update - first)
    };
    let last = reports.last().map_or(0, |one| one.update - first);
    Ok(([of(&|one| one.loss < LEFT), of(&|one| one.loss < CLEAR), of(&|one| one.accuracy >= 0.5)], last))
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let half = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) { (sorted[half - 1] + sorted[half]) / 2.0 } else { sorted[half] }
}

pub(super) fn run_exits(args: &[String]) -> Result<()> {
    let [plain, root, arms @ ..] = args else {
        return Err("usage: why division-first exits PLAIN ROOT ARM...".into());
    };
    for arm in arms {
        let mut seeds: Vec<u64> = std::fs::read_dir(Path::new(root).join(arm))?
            .filter_map(|entry| entry.ok()?.file_name().to_str()?.strip_prefix('s')?.parse().ok())
            .collect();
        seeds.sort_unstable();
        println!("{arm}");
        for (mark, name) in [(0, LEFT), (1, CLEAR)] {
            let (mut waits, mut ratios, mut told) = (Vec::new(), Vec::new(), Vec::new());
            for seed in &seeds {
                let (exits_of_arm, last) = exits(&Path::new(root).join(arm).join(format!("s{seed}")))?;
                // A run that never passed the mark counts as if it had at its end, a lower bound.
                let wait = exits_of_arm[mark].unwrap_or(last) as f64;
                let bound = if exits_of_arm[mark].is_none() { ">" } else { "" };
                waits.push(wait);
                let of_plain =
                    exits(&Path::new(plain).join(format!("s{seed}"))).ok().and_then(|(exits, _)| exits[mark]);
                let ratio = of_plain.map(|plain| wait / plain as f64);
                ratios.extend(ratio);
                let ratio = ratio.map_or("-".to_string(), |ratio| format!("{ratio:.2}"));
                told.push(format!("s{seed} {bound}{wait} ({ratio})"));
            }
            let summary = |values: &[f64], digits: usize| {
                let (low, high) =
                    values.iter().fold((f64::MAX, f64::MIN), |(low, high), &one| (low.min(one), high.max(one)));
                format!("{:.digits$}, {low:.digits$} to {high:.digits$}", median(values))
            };
            println!(
                "  below {name}: median {}; over the plain run's {}",
                summary(&waits, 0),
                if ratios.is_empty() { "-".to_string() } else { summary(&ratios, 2) }
            );
            println!("    {}", told.join("  "));
        }
    }
    Ok(())
}

/// What a line of `read` says: the best readout at `b`, at `c`, and the route.
struct Known {
    update: usize,
    at_second: f64,
    at_shift: f64,
    route: f64,
    /// The loss of the triples of `routes`.
    loss: f64,
}

fn known(line: &Value) -> Known {
    let of = |readout: &Value, name: &str| readout[name][0][1].as_f64().unwrap_or(f64::MIN);
    let best = |readout: &Value| of(readout, "characters").max(of(readout, "waves"));
    let blocks = line["readable"]["b"].as_array().unwrap();
    let loss = |name: &str| line["routes"][name][1].as_f64().unwrap();
    Known {
        update: line["update"].as_u64().unwrap() as usize,
        at_second: blocks.iter().map(best).fold(f64::MIN, f64::max),
        at_shift: best(&line["readable"]["c"]),
        route: (loss("other") - loss("same")) / (loss("other") - loss("intact")),
        loss: loss("intact"),
    }
}

pub(super) fn run_order(args: &[String]) -> Result<()> {
    let [readings, directories @ ..] = args else {
        return Err("usage: why division-first order READINGS.jsonl DIR...".into());
    };
    let lines = lines_of(Path::new(readings))?;
    println!(
        "run   exit | last model before: update, best readout at b, at c | first after: update, at b, at c, route F | first model readable at c, at b, F over 1/2, loss below {LEFT}"
    );
    // Before the exit readable at `b`, at `c`; after it at `b`, at `c`, better at `c` than at `b`, `F` below 0.2.
    let mut counts = [0; 6];
    let mut runs = 0;
    for directory in directories {
        let mut of_run: Vec<Known> =
            lines.iter().filter(|line| line["directory"] == directory.trim_end_matches('/')).map(known).collect();
        of_run.sort_by_key(|one| one.update);
        let Some(exit) = exits(Path::new(directory))?.0[0] else {
            println!("{directory} never left");
            continue;
        };
        let first = |test: &dyn Fn(&Known) -> bool| {
            of_run.iter().find(|one| test(one)).map_or("-".to_string(), |one| one.update.to_string())
        };
        let (before, after) =
            (of_run.iter().rfind(|one| one.update < exit), of_run.iter().find(|one| one.update >= exit));
        let (Some(before), Some(after)) = (before, after) else {
            println!("{directory} has no models on both sides of its exit");
            continue;
        };
        runs += 1;
        let tests = [
            before.at_second >= READABLE,
            before.at_shift >= READABLE,
            after.at_second >= READABLE,
            after.at_shift >= READABLE,
            after.at_shift > after.at_second,
            after.route < 0.2,
        ];
        counts.iter_mut().zip(tests).for_each(|(count, test)| *count += usize::from(test));
        println!(
            "{}  {exit:>6} | {:>6} {:>6.2} {:>6.2} | {:>6} {:>6.2} {:>6.2} {:>6.2} | {:>6} {:>6} {:>6} {:>6}",
            directory.trim_end_matches('/').rsplit('/').next().unwrap_or(directory),
            before.update,
            before.at_second,
            before.at_shift,
            after.update,
            after.at_second,
            after.at_shift,
            after.route,
            first(&|one| one.at_shift >= READABLE),
            first(&|one| one.at_second >= READABLE),
            // Where swapping the quotient does no harm there is no route to share out.
            first(&|one| one.route >= 0.5 && one.loss < LEFT),
            first(&|one| one.loss < LEFT),
        );
    }
    let [second, shift, second_after, shift_after, better, unused] = counts;
    println!(
        "of {runs} runs: before the exit readable at b in {second}, at c in {shift}; after it at b in {second_after}, at c in {shift_after}, better at c in {better}, F below 0.2 in {unused}"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOG: &str = "# arm then-sum, seed 3, first phase 500 updates, cap 40000\n   250  train 9.0  seen 1.0 acc 0.5  held-out 4.0000 acc 0.5000  pairs 1.0 acc 0.1  beside 1 acc 1  0.2 s\n   750  train 9.0  seen 1.0 acc 0.5  held-out 4.6000 acc 0.0200  pairs 1.0 acc 0.1  0.2 s\n  1000  train 9.0  seen 1.0 acc 0.5  held-out 4.4000 acc 0.0300  pairs 1.0 acc 0.1  0.2 s\n  1250  train 9.0  seen 1.0 acc 0.5  held-out 3.0000 acc 0.5000  pairs 1.0 acc 0.1  0.2 s\n";

    /// The exit is counted from the end of the first phase, and the reports of that phase are none.
    #[test]
    fn the_exits_are_read_from_a_log() {
        let directory = std::env::temp_dir().join("division-first-exits-test");
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(directory.join("train.log"), LOG).unwrap();
        assert_eq!(exits(&directory).unwrap(), ([Some(500), Some(750), Some(750)], 750));
        assert_eq!(reports(LOG).len(), 4);
        assert_eq!((median(&[3.0, 1.0, 2.0]), median(&[4.0, 1.0, 2.0, 3.0])), (2.0, 2.5));
        std::fs::remove_dir_all(&directory).unwrap();
    }
}
