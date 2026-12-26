//! The quantities a time is told from: of the reports of a run up to an update, and of what `reading.rs` read of its weights there.

use super::record::{OUT, Report, first};
use serde_json::Value;

/// Of the log. The last is used for the switch alone.
pub const OF_LOG: [&str; 5] = ["lossSeen", "lossHeld", "lossHidden", "lossGap", "logExit"];
/// Of the weights.
pub const OF_WEIGHTS: [&str; 12] = [
    "sizeRows",
    "sizeUp",
    "sizeAll",
    "gain",
    "rowsCharacter",
    "rowsWave",
    "quotientAtB",
    "characterAtB",
    "sizeScores",
    "sharePairs",
    "shareAnswer",
    "balance",
];
/// How many reports a loss is averaged over.
const REPORTS: usize = 4;

/// The largest value of a list and its place, from 1.
pub fn largest(values: &Value) -> (f64, usize) {
    let values: Vec<f64> = values.as_array().map_or(Vec::new(), |all| all.iter().filter_map(Value::as_f64).collect());
    let best = (0..values.len()).max_by(|&one, &other| values[one].total_cmp(&values[other])).unwrap_or(0);
    (values.get(best).copied().unwrap_or(0.0), best + 1)
}

/// [`OF_LOG`] at `update`, or `None` before the first report. A seed that is still in the standstill has `ln` of `update` for that of its exit.
pub fn of_log(reports: &[Report], update: usize) -> Option<Vec<f64>> {
    let until: Vec<&Report> = reports.iter().filter(|report| report.update <= update).collect();
    let last = &until[until.len().saturating_sub(REPORTS)..];
    if last.is_empty() {
        return None;
    }
    let loss = |set: usize| last.iter().map(|report| report.losses[set]).sum::<f64>() / last.len() as f64;
    let out = first(reports, 1, OUT).map_or(update, |exit| exit.min(update));
    Some(vec![loss(0), loss(1), loss(2), loss(1) - loss(0), (out as f64).ln()])
}

/// [`OF_WEIGHTS`] of a line of `read`. A mean square that its noise has put near or below 0 counts as a millionth of the scores'.
pub fn of_weights(reading: &Value) -> Vec<f64> {
    let number = |value: &Value| value.as_f64().unwrap_or(f64::NAN);
    let scores = &reading["scores"];
    let total = number(&scores["meanSquare"]);
    let part = |name: &str| number(&scores["parts"][name]);
    let floor = |square: f64| square.max(1e-6 * total);
    // The functions of `(x, c)` beyond the candidate's own bias are every part but that; those of `x + c` the clock and `answer`.
    let of_pair = ["clock", "quotient", "shift", "answer", "quotientDifference", "shiftDifference", "pairs"];
    vec![
        number(&reading["sizes"]["rows"]).ln(),
        number(&reading["up"]).ln(),
        number(&reading["matrices"]).ln(),
        number(&reading["gain"]),
        largest(&reading["tableCharacters"]).0,
        largest(&reading["tableWaves"]).0,
        number(&reading["quotientAtDenominator"]),
        largest(&reading["charactersAtDenominator"]).0 / number(&reading["quotientAtDenominator"]),
        total.sqrt().ln(),
        of_pair.iter().map(|name| part(name)).sum::<f64>() / total,
        (part("clock") + part("answer")) / total,
        (floor(number(&scores["shape"])) / floor(part("pairs"))).ln(),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_loss_is_the_mean_of_the_last_reports_and_no_later_one() {
        let report = |update: usize, loss: f64, held: f64| Report {
            update,
            losses: [loss, loss + 1.0, 5.0],
            right: [0.0, held, 0.0],
        };
        let reports: Vec<Report> =
            (1..=8).map(|at| report(250 * at, at as f64, if at < 6 { 0.02 } else { 0.05 })).collect();
        let at = of_log(&reports, 1250).unwrap();
        assert_eq!(at[..4], [3.5, 4.5, 5.0, 1.0]);
        assert_eq!(at[4], 1250f64.ln());
        assert_eq!(of_log(&reports, 2000).unwrap()[4], 1500f64.ln());
        assert!(of_log(&reports, 0).is_none());
    }

    #[test]
    fn the_largest_and_its_place() {
        assert_eq!(largest(&json!([0.1, 0.5, 0.2])), (0.5, 2));
    }
}
