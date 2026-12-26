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
/// over every stretch; and the rank correlation over the runs of each move with that of the clock's share.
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
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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
