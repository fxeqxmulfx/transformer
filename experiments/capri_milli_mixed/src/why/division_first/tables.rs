//! `why division-first exits PLAIN ROOT ARM...`: the exits of the arms, the runs `ROOT/ARM/sSEED`, beside those of the plain
//! runs `PLAIN/sSEED` of the same seeds, and their ratios.
//!
//! `why division-first order READINGS.jsonl DIR...`: of each run, what the last model before the exit and the first
//! after it know of the quotient by the lines that `read` wrote, the counts over the runs at each of [`MARKS`], and the first models that pass [`MARKS`] at `b` and at `c`.
//!
//! `why division-first roads READINGS.jsonl DIR...`: how each run left the standstill, by its first model after the exit.

use super::reading::{largest, lines_of};
use super::readout::classes;
use super::training::LEFT;
use crate::Result;
use crate::spectral::ORDER;
use serde_json::Value;
use std::path::Path;

/// The readouts from which a function of the quotient counts as readable. The middle one was chosen after a few seeds had been looked at, the other two when the
/// review asked what hangs on it.
const MARKS: [f64; 3] = [0.1, 0.4, 0.8];
const MARK: f64 = MARKS[1];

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

/// The update that the waits of a run are counted from, as the first line of an arm's log has it: the end of its first phase, or its start from
/// a saved model; 0 of any other log.
fn counted_from(log: &str) -> usize {
    let first_line = log.lines().next().unwrap_or("");
    let after = |words: &str| {
        let (_, rest) = first_line.split_once(words)?;
        rest.split(' ').next()?.parse().ok()
    };
    after("first phase ").unwrap_or(0).max(after(", from ").unwrap_or(0))
}

/// The updates of a run from the change to the plain windows until the first report below [`LEFT`], below [`CLEAR`] and with half of the answers right.
struct Exits {
    from: usize,
    waits: [Option<usize>; 3],
    last: usize,
}

fn exits(directory: &Path) -> Result<Exits> {
    let log = std::fs::read_to_string(directory.join("train.log"))?;
    let (from, reports) = (counted_from(&log), reports(&log));
    let of = |test: &dyn Fn(&Report) -> bool| {
        reports.iter().find(|one| one.update > from && test(one)).map(|one| one.update - from)
    };
    let waits = [of(&|one| one.loss < LEFT), of(&|one| one.loss < CLEAR), of(&|one| one.accuracy >= 0.5)];
    Ok(Exits { from, waits, last: reports.last().map_or(0, |one| one.update - from) })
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
                let of_arm = exits(&Path::new(root).join(arm).join(format!("s{seed}")))?;
                // A run that never passed the mark counts as if it had at its end, a lower bound.
                let wait = of_arm.waits[mark].unwrap_or(of_arm.last) as f64;
                let bound = if of_arm.waits[mark].is_none() { ">" } else { "" };
                waits.push(wait);
                let of_plain = exits(&Path::new(plain).join(format!("s{seed}"))).ok().and_then(|one| one.waits[mark]);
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

/// A readout of `read`: the characters 1 to 48 of the quotient, its waves 1 to 48, and the best of the decoy's functions.
struct Readout {
    quotient: Vec<f64>,
    decoy: f64,
}

impl Readout {
    fn of(line: &Value) -> Self {
        let quotient = line["quotient"].as_array().unwrap().iter().map(|one| one.as_f64().unwrap()).collect();
        Readout { quotient, decoy: line["decoy"].as_f64().unwrap() }
    }

    fn best(&self) -> f64 {
        largest(&self.quotient).1
    }

    /// Whether some function of the quotient passes the mark, and none of the decoy's does.
    fn passes(&self, mark: f64) -> bool {
        self.best() >= mark && self.decoy < mark
    }

    /// The best function and its readout: a character `x` or a wave `w`.
    fn named(&self) -> String {
        let (at, best) = largest(&self.quotient);
        if at > ORDER / 2 { format!("w{:<2} {best:5.2}", at - ORDER / 2) } else { format!("x{at:<2} {best:5.2}") }
    }
}

/// What a line of `read` says. At `b` it is the readout after the block where the quotient is read best.
struct Known {
    update: usize,
    at_second: Readout,
    at_shift: Readout,
    across: Readout,
    route: f64,
    /// The loss and the share answered of the triples of the run's reports.
    loss: f64,
    accuracy: f64,
    character: (u64, f64),
    wave: (u64, f64),
    apart: f64,
}

fn known(line: &Value) -> Known {
    let loss = |name: &str| line["routes"][name].as_f64().unwrap();
    let blocks = line["readable"]["b"].as_array().unwrap().iter().map(Readout::of);
    let strongest = |name: &str| {
        let pair = &line["table"][name];
        (pair[0].as_u64().unwrap(), pair[1].as_f64().unwrap())
    };
    Known {
        update: line["update"].as_u64().unwrap() as usize,
        at_second: blocks.max_by(|one, other| one.best().total_cmp(&other.best())).unwrap(),
        at_shift: Readout::of(&line["readable"]["c"]),
        across: Readout::of(&line["readable"]["across"]),
        route: (loss("other") - loss("same")) / (loss("other") - loss("intact")),
        loss: line["held"]["loss"].as_f64().unwrap(),
        accuracy: line["held"]["accuracy"].as_f64().unwrap(),
        character: strongest("character"),
        wave: strongest("wave"),
        apart: line["table"]["apart"].as_f64().unwrap(),
    }
}

/// The readings of the models of a run, in the order of the updates.
fn readings_of(lines: &[Value], directory: &str) -> Vec<Known> {
    let mut of_run: Vec<Known> = lines.iter().filter(|line| line["directory"] == directory).map(known).collect();
    of_run.sort_by_key(|one| one.update);
    of_run
}

/// The exit of the run in `directory` as an update.
fn exit_of(directory: &str) -> Result<Option<usize>> {
    let exits = exits(Path::new(directory))?;
    Ok(exits.waits[0].map(|wait| wait + exits.from))
}

pub(super) fn run_order(args: &[String]) -> Result<()> {
    let [readings, directories @ ..] = args else {
        return Err("usage: why division-first order READINGS.jsonl DIR...".into());
    };
    let lines = lines_of(Path::new(readings))?;
    println!(
        "run     exit | last model before: update, best at b, at c | first after: update, at b, at c, classes at c, across c, F | first model readable at c, at b at {MARKS:?} | loss below {LEFT}"
    );
    // At each mark: before the exit readable at `b`, at `c`, after it at `b`, at `c`, across `c`; and with the decoy left out of it, after at `b`, at `c`.
    let mut counts = [[0; 7]; MARKS.len()];
    let (mut runs, mut better, mut unused, mut sign, mut used) = (0, 0, 0, 0, 0);
    for directory in directories {
        let directory = directory.trim_end_matches('/');
        let of_run = readings_of(&lines, directory);
        let Some(exit) = exit_of(directory)? else {
            println!("{directory} never left");
            continue;
        };
        let (before, after) =
            (of_run.iter().rfind(|one| one.update < exit), of_run.iter().find(|one| one.update >= exit));
        let (Some(before), Some(after)) = (before, after) else {
            println!("{directory} has no models on both sides of its exit");
            continue;
        };
        runs += 1;
        for (counts, mark) in counts.iter_mut().zip(MARKS) {
            let tests = [
                before.at_second.passes(mark),
                before.at_shift.passes(mark),
                after.at_second.passes(mark),
                after.at_shift.passes(mark),
                after.across.passes(mark),
                after.at_second.best() >= mark,
                after.at_shift.best() >= mark,
            ];
            counts.iter_mut().zip(tests).for_each(|(count, test)| *count += usize::from(test));
        }
        let told = classes(&after.at_shift.quotient, MARK);
        better += usize::from(after.at_shift.best() > after.at_second.best());
        unused += usize::from(after.route < 0.2);
        used += usize::from(after.route > 0.5);
        sign += usize::from(told == 2);
        let first = |test: &dyn Fn(&Known) -> bool| {
            of_run.iter().find(|one| test(one)).map_or("-".to_string(), |one| one.update.to_string())
        };
        let firsts: Vec<String> = MARKS
            .iter()
            .map(|&mark| {
                format!(
                    "{:>6} {:>6}",
                    first(&|one| one.at_shift.passes(mark)),
                    first(&|one| one.at_second.passes(mark))
                )
            })
            .collect();
        println!(
            "{:>5} {exit:>6} | {:>6} {} {} | {:>6} {} {} {told:>3} {:>5.2} {:>5.2} | {} | {:>6}",
            directory.rsplit('/').next().unwrap_or(directory),
            before.update,
            before.at_second.named(),
            before.at_shift.named(),
            after.update,
            after.at_second.named(),
            after.at_shift.named(),
            after.across.best(),
            after.route,
            firsts.join(" | "),
            first(&|one| one.loss < LEFT),
        );
    }
    for (counts, mark) in counts.iter().zip(MARKS) {
        let [second, shift, second_after, shift_after, across, second_all, shift_all] = counts;
        println!(
            "at {mark}, of {runs} runs: before the exit readable at b in {second}, at c in {shift}; after it at b in {second_after}, at c in {shift_after}, across c in {across}; with those whose decoy passes too, at b in {second_all}, at c in {shift_all}"
        );
    }
    println!(
        "after the exit better at c in {better}, F below 0.2 in {unused}, above 0.5 in {used}; at c the characters that pass {MARK} tell two classes apart in {sign}"
    );
    Ok(())
}

/// How `c` comes by the quotient in a model, and which.
fn road(one: &Known) -> &'static str {
    let at_second = largest(&one.at_second.quotient).0 > ORDER / 2;
    match (one.route >= 0.5, at_second, classes(&one.at_shift.quotient, MARK)) {
        (true, true, _) => "wave from b",
        (true, false, _) => "character from b",
        (false, _, 1) => "unread",
        (false, _, 2) => "sign made at c",
        (false, ..) => "made at c",
    }
}

pub(super) fn run_roads(args: &[String]) -> Result<()> {
    let [readings, directories @ ..] = args else {
        return Err("usage: why division-first roads READINGS.jsonl DIR...".into());
    };
    let lines = lines_of(Path::new(readings))?;
    println!(
        "run | exit | model | table: character, wave, apart | best at b, at c, classes | F | loss, answered | road"
    );
    for directory in directories {
        let directory = directory.trim_end_matches('/');
        let (of_run, exit) = (readings_of(&lines, directory), exit_of(directory)?);
        let Some(one) = of_run.iter().find(|one| one.update >= exit.unwrap_or(0)).filter(|_| exit.is_some()) else {
            println!(
                "{directory} | {} | no model read after it",
                exit.map_or("never".to_string(), |at| at.to_string())
            );
            continue;
        };
        let share = |(number, share): (u64, f64)| format!("{number:>2} {:4.1}%", 100.0 * share);
        println!(
            "{directory} | {:>6} | {:>6} | x{} w{} {:.2} | {} {} {:>3} | {:>5.2} | {:.2} {:4.1}% | {}",
            exit.unwrap(),
            one.update,
            share(one.character),
            share(one.wave),
            one.apart,
            one.at_second.named(),
            one.at_shift.named(),
            classes(&one.at_shift.quotient, MARK),
            one.route,
            one.loss,
            100.0 * one.accuracy,
            road(one)
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOG: &str = "# arm then-sum, seed 3, first phase 500 updates, cap 40000\n   250  train 9.0  seen 1.0 acc 0.5  held-out 4.0000 acc 0.5000  pairs 1.0 acc 0.1  beside 1 acc 1  0.2 s\n   750  train 9.0  seen 1.0 acc 0.5  held-out 4.6000 acc 0.0200  pairs 1.0 acc 0.1  0.2 s\n  1000  train 9.0  seen 1.0 acc 0.5  held-out 4.4000 acc 0.0300  pairs 1.0 acc 0.1  0.2 s\n  1250  train 9.0  seen 1.0 acc 0.5  held-out 3.0000 acc 0.5000  pairs 1.0 acc 0.1  0.2 s\n";

    /// The exit is counted from the end of the first phase, or from the start of a run that has none, and the reports before it are none.
    #[test]
    fn the_exits_are_read_from_a_log() {
        let directory = std::env::temp_dir().join("division-first-exits-test");
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(directory.join("train.log"), LOG).unwrap();
        let read = exits(&directory).unwrap();
        assert_eq!((read.from, read.waits, read.last), (500, [Some(500), Some(750), Some(750)], 750));
        std::fs::remove_dir_all(&directory).unwrap();
        assert_eq!(reports(LOG).len(), 4);
        assert_eq!((median(&[3.0, 1.0, 2.0]), median(&[4.0, 1.0, 2.0, 3.0])), (2.0, 2.5));
        let from = |first: usize, from: usize| {
            format!("# arm plain, seed 3, first phase {first} updates, cap 40000, from {from}\n")
        };
        assert_eq!(
            (counted_from(&from(0, 7500)), counted_from(&from(5000, 0)), counted_from("  250  train")),
            (7500, 5000, 0)
        );
    }
}
