//! Runs that go on from one model with its rows changed: when each switches, with which waves, and how many of them are the
//! control's.

use super::census::{Readings, multiple, readings, relations, reports, switched, winners};
use super::company::even_rank;
use super::plant::planned;
use super::read::FREQUENCIES;
use crate::Result;
use crate::data::Random;
use crate::model::P;
use std::collections::BTreeMap;
use std::path::Path;

/// How many of `first` are in `second`, and how many are when `second` is multiplied by all 48 multiples, on the mean.
fn shared(first: &[usize], second: &[usize]) -> (usize, f64) {
    let common = |factor: usize| second.iter().filter(|&&at| first.contains(&multiple(at, factor))).count();
    (common(1), (1..=(P - 1) / 2).map(common).sum::<usize>() as f64 / ((P - 1) / 2) as f64)
}

/// `forks STARTS CONTROL READINGS.jsonl...`: of each run `ARM-sSEED` that began from `STARTS/ARM-sSEED`, its switch, its winners at its last update, how many
/// of them the run `CONTROL-sSEED`, or of the control `cohort` the run `sSEED`, has at its next reading from there on, and the amplitudes there of the waves that the start had raised.
pub fn forks(args: &[String]) -> Result<()> {
    let [starts, control, files @ ..] = args else {
        return Err("usage: forks STARTS CONTROL READINGS.jsonl...".into());
    };
    let runs: BTreeMap<String, (String, Readings)> = readings(&files.iter().collect::<Vec<_>>())?
        .into_iter()
        .map(|(run, readings)| {
            (
                Path::new(&run).file_name().map_or(run.clone(), |name| name.to_string_lossy().into_owned()),
                (run, readings),
            )
        })
        .collect();
    let mut random = Random(0x666f726b73);
    println!(
        "run, 10%, 50%, 90% of the hidden pairs at; last update, share of them right, winners, how many of the control's (by chance), sums of three and doublings among them, loss rank; raised waves with their amplitudes there"
    );
    for (name, (run, readings)) in &runs {
        let reports = reports(Path::new(run))?;
        let show =
            |share: f64| switched(&reports, share).map_or("-".into(), |time| format!("{:.2}", time as f64 / 1000.0));
        let (&last, end) = readings.last_key_value().ok_or("a run without readings")?;
        let right = reports.iter().rfind(|report| report.0 <= last).map_or(0.0, |report| report.2);
        let won = winners(&end.clock);
        let seed = name.rsplit_once('-').map_or(name.as_str(), |(_, seed)| seed);
        let own = if control == "cohort" { seed.to_string() } else { format!("{control}-{seed}") };
        let both =
            match runs.get(&own).and_then(|(_, readings)| readings.range(last..).next().map(|(_, reading)| reading)) {
                Some(reading) => {
                    let (common, chance) = shared(&won, &winners(&reading.clock));
                    format!("{common} ({chance:.1})")
                }
                None => "-".into(),
            };
        let gains = planned(&Path::new(starts).join(name)).unwrap_or(vec![1.0; FREQUENCIES]);
        let raised: Vec<String> = (0..FREQUENCIES)
            .filter(|&at| gains[at] > 1.0)
            .map(|at| format!("{}{}:{:.2}", at + 1, if won.contains(&at) { "*" } else { "" }, end.cosines[at]))
            .collect();
        println!(
            "{name:>14} {:>7} {:>7} {:>7}  {last} {:>5.1}%  {:>2} winners, {both} of the control's, {} sums, {} doublings, loss rank {:.3}  raised {}  won {}",
            show(0.1),
            show(0.5),
            show(0.9),
            100.0 * right,
            won.len(),
            relations(&won, 2).0,
            relations(&won, 2).1,
            even_rank(&won, &mut random),
            raised.join(" "),
            won.iter().map(|at| (at + 1).to_string()).collect::<Vec<_>>().join(" ")
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_waves_are_counted_against_chance() {
        let (common, chance) = shared(&[1, 5, 9], &[5, 9, 30, 31]);
        assert_eq!(common, 2);
        // Each of the 48 multiples puts a wave on each frequency once.
        assert!((chance - 12.0 / 48.0).abs() < 1e-12);
    }
}
