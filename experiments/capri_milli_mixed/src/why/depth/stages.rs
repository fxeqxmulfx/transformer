//! `why depth stages LOG...`: the stages of recorded runs, read off their reports. A line for each log, and for all of them
//! together how many passed each stage and the median of when; `--by N` counts only what came by update `N`. A run that went on from another
//! is `LOG+LOG`, the reports of the first up to where the second starts.
//!
//! The stages are those of the task: the standstill is `left` at the first report with 4% of the held-out triples of the
//! pairs trained on right, the `table` is there at 90% of them, the `switch` begins at 10% of the hidden pairs and is `over` at 99%.

use crate::Result;

/// The loss and the share answered of each kind of triple at a report.
pub struct Report {
    pub update: usize,
    pub seen: (f64, f64),
    pub held: (f64, f64),
    pub pairs: (f64, f64),
}

impl Report {
    /// The report as `recipe` prints it.
    pub fn line(&self, train: f64, seconds: f64) -> String {
        let Report { update, seen, held, pairs } = self;
        format!(
            "{update:6}  train {train:.4}  seen {:.4} acc {:.4}  held-out {:.4} acc {:.4}  pairs {:.4} acc {:.4}  {seconds:6.1} s",
            seen.0, seen.1, held.0, held.1, pairs.0, pairs.1
        )
    }

    /// The report that a line of a log of `recipe` holds, if it is one.
    pub fn read(line: &str) -> Option<Self> {
        let words: Vec<&str> = line.split_whitespace().collect();
        let update = words.first()?.parse().ok()?;
        let scores = |name: &str| -> Option<(f64, f64)> {
            let at = words.iter().position(|word| *word == name)?;
            Some((words.get(at + 1)?.parse().ok()?, words.get(at + 3)?.parse().ok()?))
        };
        Some(Report { update, seen: scores("seen")?, held: scores("held-out")?, pairs: scores("pairs")? })
    }
}

/// The updates of the first reports past the bounds.
#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub struct Stages {
    pub left: Option<usize>,
    pub table: Option<usize>,
    pub switch: Option<usize>,
    pub over: Option<usize>,
}

impl Stages {
    pub fn add(&mut self, report: &Report) {
        let first = |stage: &mut Option<usize>, passed: bool| {
            if passed && stage.is_none() {
                *stage = Some(report.update);
            }
        };
        first(&mut self.left, report.held.1 >= 0.04);
        first(&mut self.table, report.held.1 >= 0.9);
        first(&mut self.switch, report.pairs.1 >= 0.1);
        first(&mut self.over, report.pairs.1 >= 0.99);
    }

    fn all(&self) -> [Option<usize>; 4] {
        [self.left, self.table, self.switch, self.over]
    }

    pub fn line(&self) -> String {
        let text = |stage: Option<usize>| stage.map_or("-".to_string(), |update| update.to_string());
        let [left, table, switch, over] = self.all().map(text);
        format!("left {left} table {table} switch {switch} over {over}")
    }
}

/// The stages of the reports in `text` up to update `by`, and the last of them.
fn read(text: &str, by: usize) -> (Stages, Option<Report>) {
    let (mut stages, mut last) = (Stages::default(), None);
    for report in text.lines().filter_map(Report::read).filter(|report| report.update <= by) {
        stages.add(&report);
        last = Some(report);
    }
    (stages, last)
}

/// The reports of a run in parts, each going on from an update of the one before.
fn joined(texts: &[String]) -> String {
    let mut lines: Vec<&str> = Vec::new();
    for text in texts {
        let first = text.lines().find_map(Report::read).map_or(usize::MAX, |report| report.update);
        lines.retain(|line| Report::read(line).is_some_and(|report| report.update <= first));
        lines.extend(text.lines());
    }
    lines.join("\n")
}

/// The median of the updates of a stage, those of runs that never passed it counted as later than all.
fn median(mut updates: Vec<Option<usize>>) -> String {
    updates.sort_by_key(|update| update.unwrap_or(usize::MAX));
    let at = |i: usize| updates[i].map(|update| update as f64);
    let count = updates.len();
    match (at((count - 1) / 2), at(count / 2)) {
        (Some(low), Some(high)) => format!("{:.0}", (low + high) / 2.0),
        _ => "-".to_string(),
    }
}

pub fn stages(args: &[String]) -> Result<()> {
    let (by, logs) = match args {
        [flag, by, logs @ ..] if flag == "--by" => (by.parse()?, logs),
        logs => (usize::MAX, logs),
    };
    let mut every = Vec::new();
    for log in logs {
        let parts = log.split('+').map(std::fs::read_to_string).collect::<std::io::Result<Vec<String>>>()?;
        let (stages, last) = read(&joined(&parts), by);
        let Some(last) = last else { continue };
        println!(
            "{log}: {} | at {}: seen {:.4} held {:.4} pairs {:.4}",
            stages.line(),
            last.update,
            last.seen.1,
            last.held.1,
            last.pairs.1
        );
        every.push(stages.all());
    }
    for (stage, name) in ["left", "table", "switch", "over"].iter().enumerate() {
        let updates: Vec<Option<usize>> = every.iter().map(|stages| stages[stage]).collect();
        println!("{name}: {} of {}, median {}", updates.iter().flatten().count(), updates.len(), median(updates));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reports read back as written, and the first past each bound are the stages.
    #[test]
    fn stages_are_the_first_reports_past_the_bounds() {
        let line = |update: usize, held: f64, pairs: f64| {
            Report { update, seen: (1.0, 0.5), held: (2.0, held), pairs: (3.0, pairs) }.line(0.1, 9.0)
        };
        let lines = [
            "# a header".to_string(),
            line(250, 0.02, 0.01),
            line(500, 0.05, 0.01),
            line(750, 0.95, 0.2),
            line(1000, 0.85, 0.05),
            line(1250, 1.0, 0.99),
            "final  seen 0.1 acc 1.0  held-out 0.1 acc 1.0  pairs 0.1 acc 1.0".to_string(),
        ];
        let (stages, last) = read(&lines.join("\n"), usize::MAX);
        assert_eq!(stages, Stages { left: Some(500), table: Some(750), switch: Some(750), over: Some(1250) });
        assert_eq!(last.map(|report| (report.update, report.held)), Some((1250, (2.0, 1.0))));
        assert_eq!(read(&lines.join("\n"), 1000).0.over, None);
        assert_eq!(median(vec![Some(4), None, Some(2)]), "4");
        assert_eq!(median(vec![Some(4), None]), "-");
    }

    /// A stage passed before a run was taken up again is not dated after it, and what the first part did past that point is no part of it.
    #[test]
    fn a_run_in_parts_has_the_stages_of_both() {
        let line = |update: usize, held: f64, pairs: f64| {
            Report { update, seen: (1.0, 0.5), held: (2.0, held), pairs: (3.0, pairs) }.line(0.1, 9.0)
        };
        let first = [line(250, 0.05, 0.12), line(500, 0.06, 0.05), line(750, 0.95, 1.0)].join("\n");
        let second = ["# a header".to_string(), line(500, 0.06, 0.05), line(1000, 0.95, 0.2)].join("\n");
        let (stages, last) = read(&joined(&[first, second]), usize::MAX);
        assert_eq!(stages, Stages { left: Some(250), table: Some(1000), switch: Some(250), over: None });
        assert_eq!(last.map(|report| report.update), Some(1000));
    }
}
