//! The times of the stages, from the logs of `recipe` and of `why data-size train`.

use crate::Result;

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
                "seen" | "held-out" | "pairs" | "absent" => words.get(at + 3),
                "clock" => words.get(at + 1),
                _ => continue,
            };
            values.push((name.to_string(), value?.parse().ok()?));
        }
        (words.get(1) == Some(&"train")).then_some(Self { update, values })
    }

    fn of(&self, name: &str) -> Option<f64> {
        self.values.iter().find(|value| value.0 == name).map(|value| value.1)
    }
}

/// What the table of times shows: the first report with at least this share.
const EVENTS: [(&str, f64); 10] = [
    ("seen", 0.10),
    ("seen", 0.90),
    ("held-out", 0.04),
    ("held-out", 0.10),
    ("held-out", 0.90),
    ("pairs", 0.10),
    ("pairs", 0.50),
    ("pairs", 0.99),
    ("clock", 0.10),
    ("clock", 0.50),
];
const LAST: [&str; 5] = ["seen", "held-out", "pairs", "absent", "clock"];

fn first(reports: &[Report], name: &str, share: f64) -> Option<usize> {
    reports.iter().find(|report| report.of(name).is_some_and(|value| value >= share)).map(|report| report.update)
}

/// One row a log: the update of each event, `-` for none, then the last update and its shares.
pub fn times(logs: &[String]) -> Result<()> {
    let names = EVENTS.map(|(name, share)| format!("{name}>{:.0}%", 100.0 * share));
    println!("| log | {} | last | {} |", names.join(" | "), LAST.join(" | "));
    println!("|{}", " --- |".repeat(EVENTS.len() + LAST.len() + 2));
    for log in logs {
        let reports: Vec<Report> = std::fs::read_to_string(log)?.lines().filter_map(Report::parse).collect();
        let Some(last) = reports.last() else { continue };
        let events = EVENTS.map(|(name, share)| first(&reports, name, share).map_or("-".into(), |at| at.to_string()));
        let end = LAST.map(|name| last.of(name).map_or("-".into(), |value| format!("{value:.4}")));
        println!("| {log} | {} | {} | {} |", events.join(" | "), last.update, end.join(" | "));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_reports_of_both_trainers_are_read() {
        let log = "# Kernite BF16 fused trainer: seed 100\n\
            500 pairs (x, c) held out whole: their 48000 triples, reported as pairs\n\
            \x20 250  train 4.9  seen 5.09 acc 0.0128  held-out 5.12 acc 0.0399  pairs 6.56 acc 0.0025     0.2 s\n\
            \x20 500  train 4.8  seen 4.77 acc 0.2000  held-out 4.80 acc 0.0400  pairs 6.30 acc 0.9900  absent 6.30 acc 0.0100  clock 0.6000 spike 0.2000     0.4 s\n\
            final  seen 4.77 acc 0.9000  held-out 4.80 acc 0.9000  pairs 6.30 acc 0.0058\n";
        let reports: Vec<Report> = log.lines().filter_map(Report::parse).collect();
        assert_eq!(reports.iter().map(|report| report.update).collect::<Vec<_>>(), [250, 500]);
        assert_eq!(first(&reports, "held-out", 0.04), Some(500));
        assert_eq!(first(&reports, "seen", 0.1), Some(500));
        assert_eq!(first(&reports, "seen", 0.9), None);
        assert_eq!((reports[1].of("clock"), reports[1].of("absent")), (Some(0.6), Some(0.01)));
        assert_eq!(reports[0].of("clock"), None);
    }
}
