//! The reports of a run of `recipe --hide-pairs`, and the two rules that name its road.
//!
//! The **exit** of a run is its first report that answers at least [`LEAVES`] of the held-out triples of the pairs
//! `(x, c)` that training sees: there it has left the standstill. The *early rule* looks at the loss of the hidden
//! pairs in that report: below [`GENERAL`] the run left by something that holds for pairs it never saw, a **rule**,
//! and else **by rote**. The *late rule*, that of the track's brief, asks which comes first: 10% of the hidden pairs,
//! or 90% of the other held-out triples. If it is the hidden pairs, the run has no table stage.
//!
//! Both were fixed on the ten recorded seeds, before any run of the cohort was looked at. In those the hidden pairs'
//! loss at the exit is 3.83 to 4.36 in the four seeds without a table stage and 7.91 to 9.37 in the six with one.

use crate::Result;
use std::path::Path;

/// The share of the held-out triples that a run past the standstill answers, five times what it answers in it.
pub const LEAVES: f64 = 0.10;
/// The loss of the hidden pairs that parts the two exits: the middle of the recorded seeds' gap, 6.1, rounded.
pub const GENERAL: f64 = 6.0;

/// The held-out loss below which something of `x` is known: the standstill has 4.4 to 4.8, and to know whether `x` is a
/// square leaves `ln (97 / 2) = 3.88`.
const CHARACTER: f64 = 4.2;
/// The reports between the first character and the reading of the memory, 500 updates.
const BEFORE: usize = 2;
/// The memory above which an exit is mostly by a rule, chosen after 85 runs were seen. A tendency and no rule: of 222 exits those above it
/// were 52 by a rule and 1 by rote, those below 59 and 110.
pub const BY_ROTE: f64 = 0.35;

/// The share right of the first report where the loss of the hidden pairs names the road.
pub const EARLY: f64 = 0.04;
/// The loss there that parts the roads, chosen on 193 runs that have both readings: the 78 that then left by a rule had 6.26 at most,
/// the 115 by rote 6.52 at least. The 40 that came later keep to it too. The gap is a thin one.
pub const EARLY_CUT: f64 = 6.4;
/// The loss of the hidden pairs that tells a rote road before the exit, once a character is known: of the runs above none that left by a
/// rule had more than 6.22 from its first character on, and most by rote pass it within 250 updates of theirs.
pub const TOLD: f64 = 7.5;

/// One report: the shares answered and the mean losses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Report {
    pub update: usize,
    /// The mean loss of the batches since the report before.
    pub train_loss: f64,
    pub others_loss: f64,
    pub others: f64,
    pub hidden_loss: f64,
    pub hidden: f64,
}

/// How a run left the standstill.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exit {
    Rule,
    Rote,
}

impl Report {
    /// The report of a line of `recipe`'s log, if it is one.
    fn of(line: &str) -> Option<Self> {
        let words: Vec<&str> = line.split_whitespace().collect();
        if words.get(1) != Some(&"train") {
            return None;
        }
        let after = |name: &str| -> Option<(f64, f64)> {
            let at = words.iter().position(|word| *word == name)?;
            Some((words.get(at + 1)?.parse().ok()?, words.get(at + 3)?.parse().ok()?))
        };
        let ((others_loss, others), (hidden_loss, hidden)) = (after("held-out")?, after("pairs")?);
        Some(Report {
            update: words[0].parse().ok()?,
            train_loss: words.get(2)?.parse().ok()?,
            others_loss,
            others,
            hidden_loss,
            hidden,
        })
    }

    /// The early rule, of the report where the run leaves the standstill.
    pub fn exit(&self) -> Exit {
        if self.hidden_loss < GENERAL { Exit::Rule } else { Exit::Rote }
    }
}

/// The reports of a log, in their order.
pub fn parsed(log: &str) -> Vec<Report> {
    log.lines().filter_map(Report::of).collect()
}

pub fn read(path: &Path) -> Result<Vec<Report>> {
    let log = std::fs::read_to_string(path).map_err(|error| format!("{}: {error}", path.display()))?;
    Ok(parsed(&log))
}

/// The first report that `holds`.
pub fn first(reports: &[Report], holds: impl Fn(&Report) -> bool) -> Option<Report> {
    reports.iter().copied().find(holds)
}

/// The report where the run leaves the standstill.
pub fn leaving(reports: &[Report]) -> Option<Report> {
    first(reports, |report| report.others >= LEAVES)
}

/// The first report with [`EARLY`] of the held-out triples right.
pub fn early(reports: &[Report]) -> Option<Report> {
    first(reports, |report| report.others >= EARLY)
}

/// The first report that tells a rote road, at the exit or before it: a character is known and the hidden pairs have a loss of [`TOLD`].
pub fn told(reports: &[Report]) -> Option<Report> {
    first(reports, |report| report.others_loss < CHARACTER && report.hidden_loss >= TOLD)
}

/// How much of its training triples a run has by rote when a first character of `x` comes: the loss of the held-out
/// triples less that of the batches, `BEFORE` reports before the first one with a held-out loss below [`CHARACTER`] or
/// 4% of the held-out triples right.
pub fn memory(reports: &[Report]) -> Option<(usize, f64)> {
    let at = reports.iter().position(|report| report.others_loss < CHARACTER || report.others >= 0.04)?;
    let before = reports.get(at.checked_sub(BEFORE)?)?;
    Some((reports[at].update, before.others_loss - before.train_loss))
}

/// The late rule: whether 10% of the hidden pairs come before 90% of the others, so that the run has no table stage;
/// nothing if neither has come.
pub fn without_table(reports: &[Report]) -> Option<bool> {
    let hidden = first(reports, |report| report.hidden >= 0.10).map(|report| report.update);
    let others = first(reports, |report| report.others >= 0.90).map(|report| report.update);
    match (hidden, others) {
        (None, None) => None,
        (hidden, others) => Some(hidden.unwrap_or(usize::MAX) < others.unwrap_or(usize::MAX)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A log of made-up reports `(update, others, hidden loss, hidden)`, as `recipe` prints them.
    pub fn log(reports: &[(usize, f64, f64, f64)]) -> String {
        let mut lines = "# a header with held-out and pairs\n".to_string();
        for (update, others, hidden_loss, hidden) in reports {
            lines += &format!(
                "{update:6}  train 4.0  seen 3.0 acc 0.5  held-out 3.1 acc {others:.4}  pairs {hidden_loss:.4} acc {hidden:.4}     0.2 s\n"
            );
        }
        lines + "final  seen 0.1 acc 1.0  held-out 0.1 acc 1.0  pairs 0.1 acc 1.0\n"
    }

    /// The memory is read two reports before the first character: 4.8 less 4.3 here.
    #[test]
    fn the_memory_is_that_before_the_first_character() {
        let line = |update: usize, train: f64, others: f64| {
            format!(
                "{update:6}  train {train:.4}  seen 4.0 acc 0.02  held-out {others:.4} acc 0.0200  pairs 7.0 acc 0.0\n"
            )
        };
        let log = line(250, 4.5, 4.5) + &line(500, 4.3, 4.8) + &line(750, 4.2, 4.9) + &line(1000, 3.9, 4.1);
        let (update, memory) = memory(&parsed(&log)).unwrap();
        assert!(update == 1000 && (memory - 0.5).abs() < 1e-9, "{update} {memory}");
        assert_eq!(super::memory(&parsed(&line(250, 4.5, 4.5))), None);
        assert_eq!(super::memory(&parsed(&line(250, 4.5, 4.0))), None);
    }

    #[test]
    fn both_rules_name_the_roads_of_made_up_logs() {
        let rote = parsed(&log(&[
            (250, 0.02, 7.0, 0.0),
            (500, 0.12, 8.5, 0.01),
            (750, 0.95, 12.0, 0.01),
            (1000, 0.99, 1.0, 0.6),
        ]));
        assert_eq!(rote.len(), 4);
        assert_eq!(
            rote[1],
            Report { update: 500, train_loss: 4.0, others_loss: 3.1, others: 0.12, hidden_loss: 8.5, hidden: 0.01 }
        );
        assert_eq!(leaving(&rote).map(|report| (report.update, report.exit())), Some((500, Exit::Rote)));
        assert_eq!(without_table(&rote), Some(false));
        let rule =
            parsed(&log(&[(250, 0.02, 7.0, 0.0), (500, 0.3, 4.0, 0.01), (750, 0.7, 2.0, 0.2), (1000, 0.95, 1.0, 0.6)]));
        assert_eq!(leaving(&rule).map(|report| (report.update, report.exit())), Some((500, Exit::Rule)));
        assert_eq!(without_table(&rule), Some(true));
        let still = parsed(&log(&[(250, 0.02, 7.0, 0.0)]));
        assert_eq!((leaving(&still), without_table(&still)), (None, None));
        // Both at one report: the hidden pairs do not come before.
        assert_eq!(without_table(&parsed(&log(&[(250, 0.95, 1.0, 0.5)]))), Some(false));
    }
}
