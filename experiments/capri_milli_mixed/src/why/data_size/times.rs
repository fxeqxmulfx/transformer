//! The times of the stages, from the logs of `recipe` and of `why data-size train`.

use crate::Result;
use crate::model::P;

/// The loss on the hidden pairs, by which the track `roads` tells how a run adds: above 6 by rote, below by a rule.
const HIDDEN_LOSS: &str = "hidden loss at the exit";

/// A report: the update, and the shares answered or of the clock that it names.
struct Report {
    update: usize,
    values: Vec<(String, f64)>,
}

impl Report {
    fn parse(line: &str) -> Option<Self> {
        let words: Vec<&str> = line.split_whitespace().collect();
        let update = words.first()?.parse().ok()?;
        let mut values = Vec::new();
        for (at, &name) in words.iter().enumerate() {
            let value = match name {
                "seen" | "held-out" | "pairs" | "absent" | "divisions" => words.get(at + 3),
                "clock" => words.get(at + 1),
                _ => continue,
            };
            values.push((name.to_string(), value?.parse().ok()?));
            if name == "pairs" {
                values.push((HIDDEN_LOSS.to_string(), words.get(at + 1)?.parse().ok()?));
            }
        }
        (words.get(1) == Some(&"train")).then_some(Self { update, values })
    }

    fn of(&self, name: &str) -> Option<f64> {
        self.values.iter().find(|value| value.0 == name).map(|value| value.1)
    }
}

/// The number before the words `after` in the lines that start a log.
fn count(log: &str, after: &str) -> Option<usize> {
    log.lines()
        .take(4)
        .find_map(|line| line.split(after).next().filter(|start| start.len() < line.len()))?
        .split_whitespace()
        .last()?
        .parse()
        .ok()
}

/// The share of the triples that ends the standstill: four times what a guess by `c` alone gets, one of the values of
/// `x` that are seen with it, and the answers of `a = 0`.
fn left(log: &str) -> f64 {
    let hidden = count(log, " pairs (x, c) held out whole").unwrap_or(0);
    let pairs = count(log, " pairs trained on").unwrap_or(P * P - hidden);
    let option = |name: &str| log.split(name).nth(1).and_then(|rest| rest.split([',', ' ']).next()?.parse().ok());
    // With a tilt the few values are not of `c`, which takes all of them.
    let shifts = if option(", tilt: ").unwrap_or(0) == 0 { option("shifts: ").unwrap_or(P) } else { P };
    4.0 * shifts as f64 / pairs as f64 + 1.0 / P as f64
}

/// What the table of times shows: the first report with at least this share.
const EVENTS: [(&str, f64); 10] = [
    ("seen", 0.10),
    ("seen", 0.50),
    ("seen", 0.90),
    ("held-out", 0.10),
    ("held-out", 0.90),
    ("pairs", 0.10),
    ("pairs", 0.50),
    ("pairs", 0.99),
    ("clock", 0.10),
    ("clock", 0.50),
];
const LAST: [&str; 6] = ["seen", "held-out", "pairs", "absent", "divisions", "clock"];

fn first(reports: &[Report], name: &str, share: f64) -> Option<usize> {
    reports.iter().find(|report| report.of(name).is_some_and(|value| value >= share)).map(|report| report.update)
}

/// One row a log: the end of the standstill on the held-out triples, or on the seen ones where none are held out,
/// the update of each event, `-` for none, then the last update and its shares.
pub fn times(logs: &[String]) -> Result<()> {
    let names = EVENTS.map(|(name, share)| format!("{name} {:.0}%", 100.0 * share));
    println!("| log | left at | {} | {HIDDEN_LOSS} | last | {} |", names.join(" | "), LAST.join(" | "));
    println!("|{}", " --- |".repeat(EVENTS.len() + LAST.len() + 4));
    let text = |at: Option<usize>| at.map_or("-".into(), |at: usize| at.to_string());
    for name in logs {
        let log = std::fs::read_to_string(name)?;
        let reports: Vec<Report> = log.lines().filter_map(Report::parse).collect();
        let Some(last) = reports.last() else { continue };
        let left = text(first(&reports, if last.of("held-out").is_some() { "held-out" } else { "seen" }, left(&log)));
        let events = EVENTS.map(|(name, share)| text(first(&reports, name, share)));
        // The exit of `roads`: a tenth of the held-out triples of the pairs trained on.
        let exit = reports.iter().find(|report| report.of("held-out").is_some_and(|value| value >= 0.1));
        let loss = exit.and_then(|report| report.of(HIDDEN_LOSS)).map_or("-".into(), |loss| format!("{loss:.2}"));
        let end = LAST.map(|name| last.of(name).map_or("-".into(), |value| format!("{value:.4}")));
        println!("| {name} | {left} | {} | {loss} | {} | {} |", events.join(" | "), last.update, end.join(" | "));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOG: &str = "# Kernite BF16 fused trainer: seed 100\n\
        500 pairs (x, c) held out whole: their 48000 triples, reported as pairs\n\
        \x20 250  train 4.9  seen 5.09 acc 0.0128  held-out 5.12 acc 0.0399  pairs 6.56 acc 0.0025     0.2 s\n\
        \x20 500  train 4.8  seen 4.77 acc 0.2000  held-out 4.80 acc 0.0400  pairs 6.30 acc 0.9900  absent 6.30 acc 0.0100  clock 0.6000 spike 0.2000     0.4 s\n\
        final  seen 4.77 acc 0.9000  held-out 4.80 acc 0.9000  pairs 6.30 acc 0.0058\n";

    #[test]
    fn the_reports_of_both_trainers_are_read() {
        let reports: Vec<Report> = LOG.lines().filter_map(Report::parse).collect();
        assert_eq!(reports.iter().map(|report| report.update).collect::<Vec<_>>(), [250, 500]);
        assert_eq!(first(&reports, "held-out", 0.04), Some(500));
        assert_eq!(first(&reports, "seen", 0.1), Some(500));
        assert_eq!(first(&reports, "seen", 0.9), None);
        assert_eq!((reports[1].of("clock"), reports[1].of("absent")), (Some(0.6), Some(0.01)));
        assert_eq!(reports[0].of("clock"), None);
        assert_eq!(reports[1].of(HIDDEN_LOSS), Some(6.3));
    }

    #[test]
    fn the_guess_is_that_of_the_data() {
        let near = |log: &str, share: f64| assert!((left(log) - share).abs() < 5e-4, "{} {share}", left(log));
        near(LOG, 0.0539);
        near(
            "# data-size: Choice { hide: 7057, shifts: 97, quotients: 97 }\n# 9 triples of 2352 pairs trained on, 48",
            0.1753,
        );
        near(
            "# data-size: Choice { hide: 121, shifts: 24, quotients: 97 }\n# 9 triples of 2207 pairs trained on, 48",
            0.0538,
        );
        near(
            "# data-size: Choice { hide: 121, shifts: 24, quotients: 97, tilt: 96, step: 0 }\n# 9 triples of 2207 pairs trained on, 45",
            0.1861,
        );
        near(
            "# data-size: Choice { hide: 0, shifts: 97, quotients: 97 }\n# 9 triples of 9409 pairs trained on, 48",
            0.0515,
        );
    }
}
