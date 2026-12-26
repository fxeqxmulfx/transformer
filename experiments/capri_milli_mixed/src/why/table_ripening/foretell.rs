//! Which readings foretell the wait: the rank correlation, over the runs at one update, of every number that `read` wrote with the time
//! from there to the switch.

use crate::Result;
use serde_json::Value;
use std::path::Path;

/// The update of the first report with a tenth of the hidden pairs right, and the last one, of a log of `recipe`.
fn switch(log: &str) -> (Option<usize>, usize) {
    let mut last = 0;
    for line in log.lines().filter(|line| line.contains(" train ")) {
        let words: Vec<&str> = line.split_whitespace().collect();
        last = words[0].parse().unwrap_or(last);
        let right =
            words.iter().position(|&word| word == "pairs").and_then(|at| words.get(at + 3)?.parse::<f64>().ok());
        if right.is_some_and(|right| right >= 0.1) {
            return (Some(last), last);
        }
    }
    (None, last)
}

/// Every number of `value`, by its path.
fn numbers(value: &Value, path: &str, out: &mut Vec<(String, f64)>) {
    match value {
        Value::Number(number) => out.push((path.to_string(), number.as_f64().unwrap_or(f64::NAN))),
        Value::Array(all) => all.iter().enumerate().for_each(|(at, one)| numbers(one, &format!("{path}.{at}"), out)),
        Value::Object(all) => all.iter().for_each(|(name, one)| numbers(one, &format!("{path}.{name}"), out)),
        _ => {}
    }
}

/// The ranks, the mean one for those alike.
fn ranks(values: &[f64]) -> Vec<f64> {
    let below = |value: f64| values.iter().filter(|&&other| other < value).count() as f64;
    let alike = |value: f64| values.iter().filter(|&&other| other == value).count() as f64;
    values.iter().map(|&value| below(value) + (alike(value) - 1.0) / 2.0).collect()
}

/// Spearman's rank correlation.
pub(super) fn correlation(one: &[f64], other: &[f64]) -> f64 {
    let (one, other) = (ranks(one), ranks(other));
    let mean = (one.len() as f64 - 1.0) / 2.0;
    let inner = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| (a - mean) * (b - mean)).sum::<f64>();
    inner(&one, &other) / (inner(&one, &one) * inner(&other, &other)).sqrt().max(f64::MIN_POSITIVE)
}

/// `why table-ripening foretell`: of the runs in `pairs`, what `read` wrote and the log, those that at `update` have a table and no switch yet: at least
/// `known` of the pairs trained on right and less than a tenth of the hidden ones. A run that never switches counts as the last.
pub(super) fn foretell(update: usize, known: f64, pairs: &[String]) -> Result<()> {
    let mut runs: Vec<(String, f64, Vec<(String, f64)>)> = Vec::new();
    for pair in pairs.chunks(2) {
        let (at, last) = switch(&std::fs::read_to_string(Path::new(&pair[1]))?);
        for line in std::fs::read_to_string(Path::new(&pair[0]))?.lines() {
            let line: Value = serde_json::from_str(line)?;
            let of = |name: &str| line[name].as_f64().unwrap_or(0.0);
            if line["update"] != update
                || of("rightSeen") < known
                || at.is_some_and(|at| at <= update)
                || last <= update
            {
                continue;
            }
            let mut all = Vec::new();
            numbers(&line, "", &mut all);
            runs.push((line["run"].to_string(), at.map_or(f64::INFINITY, |at| (at - update) as f64), all));
        }
    }
    println!(
        "{update}: {} runs, waits {}",
        runs.len(),
        runs.iter().map(|run| format!("{} {}  ", run.0, run.1)).collect::<String>()
    );
    if runs.len() < 4 {
        return Ok(());
    }
    let waits: Vec<f64> = runs.iter().map(|run| run.1).collect();
    let mut found: Vec<(f64, &str)> = Vec::new();
    for (at, (name, _)) in runs[0].2.iter().enumerate() {
        if runs.iter().all(|run| run.2.get(at).is_some_and(|one| one.0 == *name)) {
            let values: Vec<f64> = runs.iter().map(|run| run.2[at].1).collect();
            found.push((correlation(&values, &waits), name));
        }
    }
    found.sort_by(|one, other| other.0.abs().total_cmp(&one.0.abs()));
    println!(
        "{} readings; the clock's share {:+.2}",
        found.len(),
        found.iter().find(|one| one.1 == ".share").map_or(0.0, |one| one.0)
    );
    found.iter().take(25).for_each(|(value, name)| println!("  {value:+.2} {name}"));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_log_and_a_rank() {
        let line = |update: usize, right: f64| {
            format!(
                "{update:6}  train 0.1  seen 0.1 acc 0.9  held-out 0.1 acc 0.9  pairs 4.0 acc {right:.4}     1.0 s\n"
            )
        };
        let log = format!("# header\n{}{}{}", line(250, 0.01), line(500, 0.12), line(750, 0.2));
        assert_eq!(switch(&log), (Some(500), 500));
        assert_eq!(switch(&line(250, 0.01)), (None, 250));
        // A map that keeps the order has 1, one that turns it about −1.
        assert!((correlation(&[1.0, 2.0, 5.0], &[1.0, 8.0, f64::INFINITY]) - 1.0).abs() < 1e-12);
        assert!((correlation(&[1.0, 2.0, 5.0], &[3.0, 2.0, 1.0]) + 1.0).abs() < 1e-12);
    }
}
