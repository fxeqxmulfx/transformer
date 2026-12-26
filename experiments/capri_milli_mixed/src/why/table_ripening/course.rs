//! How the readings of the table move over a stretch of training, in the runs that switch and in those that stand still beside them.

use super::foretell::{correlation, switch};
use crate::Result;
use serde_json::Value;
use std::path::Path;

/// A run counts from where it knows this share of the pairs trained on.
const KNOWN: f64 = 0.8;
/// The last reading of a run that switches is at least this many updates before the switch.
const BEFORE: usize = 5_000;

/// The readings that are followed, by their paths, and whether a stretch is given by their quotient or by their difference.
const FOLLOWED: [(&str, &str, bool); 7] = [
    ("along q", "/keysOf/q", true),
    ("along c", "/keysOf/c", true),
    ("along x", "/keysOf/x", true),
    ("rank by x", "/rank/x", true),
    ("size", "/table", true),
    ("rewriting", "/withBefore", false),
    ("clock's share", "/share", true),
];

/// The pace is read from this share of the clock on: below it the reading of one model is off by as much as it moves in 10,000 updates.
const FROM: f64 = 0.03;
/// The number of the law in `capri_milli_mixed/README.md`, from its seed 4, for a thousand updates.
const COMMON: f64 = 0.63;

/// How long the clock's share still needs from `share` to a half, times its pace `g`, if `ln (s / (1 − s))` grows by `g s` a thousand updates.
fn road(share: f64) -> f64 {
    1.0 / share - 2.0 + ((1.0 - share) / share).ln()
}

/// The pace `g` over a stretch between two of `points`, the update and the share of each.
fn pace(first: (usize, f64), last: (usize, f64)) -> f64 {
    (road(first.1) - road(last.1)) * 1000.0 / (last.0 - first.0) as f64
}

/// Of a run its name, the update of its switch, and its readings where it has a table and no switch yet.
pub(super) struct Course {
    name: String,
    switch: Option<usize>,
    lines: Vec<Value>,
}

impl Course {
    pub(super) fn new(readings: &str, log: &str) -> Result<Self> {
        let at = switch(log).0;
        let mut lines = Vec::new();
        for line in readings.lines() {
            let line: Value = serde_json::from_str(line)?;
            let in_time = at.is_none_or(|at| update_of(&line) + BEFORE <= at);
            if in_time && line["rightSeen"].as_f64().unwrap_or(0.0) >= KNOWN {
                lines.push(line);
            }
        }
        let name = lines.first().map_or(String::new(), |line| line["run"].as_str().unwrap_or("").to_string());
        Ok(Course { name, switch: at, lines })
    }

    /// The pairs of readings `span` updates apart, by their places.
    fn stretches(&self, span: usize) -> Vec<(usize, usize)> {
        let at = |update: usize| self.lines.iter().position(|line| update_of(line) == update);
        (0..self.lines.len()).filter_map(|first| Some((first, at(update_of(&self.lines[first]) + span)?))).collect()
    }

    /// The update and the clock's share of each reading from [`FROM`] on.
    fn shares(&self) -> Vec<(usize, f64)> {
        let of = |line: &Value| (update_of(line), line["share"].as_f64().unwrap_or(0.0));
        self.lines.iter().map(of).skip_while(|point| point.1 < FROM).collect()
    }

    /// How each of [`FOLLOWED`] moves from the reading `first` to the reading `last`; NaN where one of the two lacks it.
    fn moves(&self, (first, last): (usize, usize)) -> [f64; FOLLOWED.len()] {
        FOLLOWED.map(|(_, path, quotient)| {
            let of = |at: usize| self.lines[at].pointer(path).and_then(Value::as_f64).unwrap_or(f64::NAN);
            if quotient { of(last) / of(first) } else { of(last) - of(first) }
        })
    }
}

fn update_of(line: &Value) -> usize {
    line["update"].as_u64().unwrap_or(0) as usize
}

/// The median, the lowest and the highest of the numbers among `values`.
fn spread(values: impl Iterator<Item = f64>) -> String {
    let mut values: Vec<f64> = values.filter(|value| value.is_finite()).collect();
    values.sort_by(f64::total_cmp);
    let count = values.len();
    if count == 0 {
        return "none".to_string();
    }
    let median = (values[(count - 1) / 2] + values[count / 2]) / 2.0;
    format!("{median:.2} ({:.2} to {:.2}, {count})", values[0], values[count - 1])
}

/// `why table-ripening course`: of the runs in `pairs`, what `read` wrote and the log, how the readings move over the last stretch of `span` updates that
/// each run has with a table, [`BEFORE`] the switch or before the end of its readings, the runs that switch and the others apart; then the same
/// over every stretch; the rank correlation over the runs of each move with that of the clock's share; and the pace of that share.
pub(super) fn course(span: usize, pairs: &[String]) -> Result<()> {
    let mut runs = Vec::new();
    for pair in pairs.chunks(2) {
        let run = Course::new(&std::fs::read_to_string(Path::new(&pair[0]))?, &std::fs::read_to_string(&pair[1])?)?;
        if !run.stretches(span).is_empty() {
            runs.push(run);
        }
    }
    println!("over {span} updates: {}", FOLLOWED.map(|one| one.0).join(", "));
    let last = |run: &Course| *run.stretches(span).last().expect("a stretch");
    for switches in [true, false] {
        let of: Vec<&Course> = runs.iter().filter(|run| run.switch.is_some() == switches).collect();
        println!("{} runs that {}", of.len(), if switches { "switch" } else { "do not switch in their log" });
        for run in &of {
            let (first, end) = last(run);
            let numbers: String = run.moves((first, end)).iter().map(|one| format!(" {one:6.2}")).collect();
            println!(
                "  {:5} {:6} to {:6}, switch {:>6}, share {:.3} to {:.3}: {numbers}",
                run.name,
                update_of(&run.lines[first]),
                update_of(&run.lines[end]),
                run.switch.map_or("-".to_string(), |at| at.to_string()),
                run.lines[first]["share"].as_f64().unwrap_or(f64::NAN),
                run.lines[end]["share"].as_f64().unwrap_or(f64::NAN),
            );
        }
        for (at, (name, ..)) in FOLLOWED.iter().enumerate() {
            let lasts = of.iter().map(|run| run.moves(last(run))[at]);
            let every = of.iter().flat_map(|run| run.stretches(span).into_iter().map(move |one| run.moves(one)[at]));
            println!("  {name}: the last stretch {}; every stretch {}", spread(lasts), spread(every));
        }
    }
    let shares: Vec<f64> = runs.iter().map(|run| run.moves(last(run))[FOLLOWED.len() - 1]).collect();
    for (at, (name, ..)) in FOLLOWED.iter().enumerate().take(FOLLOWED.len() - 1) {
        let own: Vec<f64> = runs.iter().map(|run| run.moves(last(run))[at]).collect();
        let both: (Vec<f64>, Vec<f64>) = own.iter().zip(&shares).filter(|(own, _)| own.is_finite()).unzip();
        println!(
            "with the clock's share, over {} runs: {name} {:+.2}",
            both.0.len(),
            if both.0.len() > 2 { correlation(&both.0, &both.1) } else { f64::NAN }
        );
    }
    paces(&runs);
    Ok(())
}

/// The pace of each run whole and in either half, and from its third reading on what the pace until then foretells of the time to the switch.
fn paces(runs: &[Course]) {
    println!(
        "the pace of the clock's share, from {FROM} on: whole, first half, second half; the wait foretold by it at the third reading, by the pace {COMMON}, and the true one"
    );
    let (mut early, mut late) = (Vec::new(), Vec::new());
    let mut off = Vec::new();
    for run in runs {
        let points = run.shares();
        let (Some(&first), Some(&last)) = (points.first(), points.last()) else { continue };
        if points.len() < 2 {
            continue;
        }
        let middle = points[(points.len() - 1) / 2];
        let halves = if points.len() > 2 {
            early.push(pace(first, middle));
            late.push(pace(middle, last));
            format!("{:.2} {:.2}", pace(first, middle), pace(middle, last))
        } else {
            "-    -   ".to_string()
        };
        let mut line = format!("  {:5} {:6} to {:6}: {:.2}  {halves}", run.name, first.0, last.0, pace(first, last));
        if let Some(&third) = points.get(2) {
            let waits = [pace(first, third), COMMON].map(|pace| road(third.1) / pace);
            line += &format!("  at {:6} {:5.1} {:5.1}", third.0, waits[0], waits[1]);
            if let Some(at) = run.switch {
                let wait = (at - third.0) as f64 / 1000.0;
                line += &format!(" {wait:5.1}");
                off.push(waits.map(|one| (one / wait).ln().abs().exp()));
            }
        }
        println!("{line}");
    }
    println!(
        "second half over first {}, rank correlation of the two {:+.2}",
        spread(late.iter().zip(&early).map(|(late, early)| late / early)),
        correlation(&early, &late)
    );
    println!(
        "off by a factor of, own pace: {}; common pace: {}",
        spread(off.iter().map(|one| one[0])),
        spread(off.iter().map(|one| one[1]))
    );
}

/// The wait from a model with this share of the clock, in thousands of updates, by the law with the pace and the lateness of an untouched run.
fn foretold(share: f64, pace: f64, late: f64) -> f64 {
    road(share) / pace - late
}

/// `why table-ripening settled`: the untouched run, what `read` wrote of it and its log, gives its pace and by how much the law with it comes late from its reading at `early`. Then for each
/// changed model of the seed, its one reading some updates on, its log and the update of the change: the wait that its share there foretells by these two numbers, and the true one.
pub(super) fn settled(readings: &str, log: &str, early: usize, changed: &[String]) -> Result<()> {
    let run = Course::new(&std::fs::read_to_string(readings)?, &std::fs::read_to_string(log)?)?;
    let (points, at) = (run.shares(), run.switch.ok_or("table-ripening: the untouched run has no switch")?);
    let (Some(&first), Some(&last)) = (points.first(), points.last()) else {
        return Err("table-ripening: no shares".into());
    };
    let pace = pace(first, last);
    let of_early = run.lines.iter().find(|line| update_of(line) == early).and_then(|line| line["share"].as_f64());
    let late = road(of_early.ok_or("table-ripening: no reading there")?) / pace - (at - early) as f64 / 1000.0;
    println!("{}: pace {pace:.2}, the law late by {late:.1} thousand updates from {early}", run.name);
    let (mut shares, mut waits, mut off) = (Vec::new(), Vec::new(), Vec::new());
    for one in changed.chunks(3) {
        let line: Value = serde_json::from_str(std::fs::read_to_string(&one[0])?.trim())?;
        let (start, share) = (one[2].parse::<usize>()?, line["share"].as_f64().unwrap_or(f64::NAN));
        let Some(at) = switch(&std::fs::read_to_string(&one[1])?).0 else { continue };
        let told = foretold(share, pace, late) + (update_of(&line) - start) as f64 / 1000.0;
        let wait = (at - start) as f64 / 1000.0;
        println!("  share {share:.3}, foretold {told:5.1}, waits {wait:5.1}, ratio {:.2}  {}", told / wait, one[1]);
        shares.push(share);
        waits.push(wait);
        off.push(told / wait);
    }
    println!(
        "foretold over true {}; the share with the wait {:+.2}",
        spread(off.into_iter()),
        correlation(&shares, &waits)
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A share that follows the law has its pace on any stretch, and the road ends at a half.
    #[test]
    fn the_pace_of_the_law_is_found() {
        let pace_of_run = 0.4;
        let (mut balance, mut points) = ((0.04f64 / 0.96).ln(), Vec::new());
        for update in 0..=40_000 {
            let share = 1.0 / (1.0 + (-balance).exp());
            if update % 10_000 == 0 {
                points.push((update, share));
            }
            balance += pace_of_run * share / 1000.0;
        }
        assert!(points.windows(2).all(|two| (pace(two[0], two[1]) - pace_of_run).abs() < 1e-3), "{points:?}");
        assert!(road(0.5).abs() < 1e-12 && road(0.1) > road(0.2));
        // From the second reading the share needs what is left of the way to a half, which this run reaches later than it was followed.
        let left = foretold(points[1].1, pace_of_run, 0.0) - foretold(points[3].1, pace_of_run, 0.0);
        assert!((left - 20.0).abs() < 0.1, "{left}");
    }

    /// A run that gathers by a half in 20,000 updates and one that does not, each cut where its table begins and its switch comes.
    #[test]
    fn a_stretch_ends_before_the_switch() -> Result<()> {
        let line = |update: usize, right: f64, along: f64| {
            format!(
                "{{\"run\":\"s1\",\"update\":{update},\"rightSeen\":{right},\"keysOf\":{{\"q\":{along},\"c\":0.1,\"x\":0.1}},\"table\":3.0,\"share\":{along}}}\n"
            )
        };
        let readings: String =
            [(10_000, 0.5, 0.1), (20_000, 0.9, 0.2), (30_000, 0.9, 0.25), (40_000, 0.9, 0.3), (50_000, 0.9, 0.9)]
                .map(|(update, right, along)| line(update, right, along))
                .concat();
        let log = |right: f64| {
            format!(
                "{:6}  train 0.1  seen 0.1 acc 0.9  held-out 0.1 acc 0.9  pairs 4.0 acc {right:.4}     1.0 s\n",
                52_000
            )
        };
        let run = Course::new(&readings, &log(0.2))?;
        assert_eq!((run.switch, run.stretches(20_000)), (Some(52_000), vec![(0, 2)]));
        let moves = run.moves((0, 2));
        assert!((moves[0] - 1.5).abs() < 1e-9 && (moves[1] - 1.0).abs() < 1e-9 && moves[5].is_nan());
        assert_eq!(Course::new(&readings, &log(0.0))?.stretches(20_000), [(0, 2), (1, 3)]);
        assert_eq!(spread([3.0, f64::NAN, 1.0].into_iter()), "2.00 (1.00 to 3.00, 2)");
        Ok(())
    }
}
