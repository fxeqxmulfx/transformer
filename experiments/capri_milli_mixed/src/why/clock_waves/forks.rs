//! Runs that go on from one model with its rows changed: when each switches, with which waves, and how many of them are the
//! control's.

use super::census::{Reading, Readings, readings, relations, reports, switched, winners};
use super::company::even_rank;
use super::plant::planned;
use super::read::FREQUENCIES;
use crate::Result;
use crate::data::Random;
use std::collections::BTreeMap;
use std::path::Path;

/// How many of `first` are in `second`, and how many are in each of `others`, on the mean, if there are any.
fn shared(first: &[usize], second: &[usize], others: &[Vec<usize>]) -> (usize, Option<f64>) {
    let common = |set: &[usize]| set.iter().filter(|at| first.contains(at)).count();
    let all: usize = others.iter().map(|set| common(set)).sum();
    (common(second), (!others.is_empty()).then(|| all as f64 / others.len() as f64))
}

/// The power in the rows, or the amplitude in the clock, of `waves` together in `one` against `other`.
fn against(one: &Reading, other: &Reading, waves: &[usize]) -> (f64, f64) {
    let sum = |values: &[f64]| waves.iter().map(|&at| values[at]).sum::<f64>();
    (sum(&one.rows) / sum(&other.rows), sum(&one.cosines) / sum(&other.cosines))
}

/// `forks STARTS CONTROL READINGS.jsonl...`: of each run `ARM-sSEED` that began from `STARTS/ARM-sSEED`, its switch, its winners at its last update, how many
/// of them the run `CONTROL-sSEED`, or of the control `cohort` the run `sSEED`, has at its next reading from there on, or its last one, and the amplitudes there of the waves that the start had raised. By chance:
/// how many winners it shares with the switched cohort runs `sSEED` of the readings that are of other seeds. Then of each update that both runs have the raised and the lowered waves against the control's, in the rows and the clock.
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
    let mut switched_runs = Vec::new();
    for (name, (run, readings)) in &runs {
        let right = reports(Path::new(run))?.last().map_or(0.0, |report| report.2);
        if right >= 0.9 && !name.contains('-') {
            switched_runs
                .push((name.as_str(), winners(&readings.last_key_value().ok_or("a run without readings")?.1.clock)));
        }
    }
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
        let both = match runs.get(&own).and_then(|(_, readings)| {
            readings.range(last..).next().or(readings.last_key_value()).map(|(_, reading)| reading)
        }) {
            Some(reading) => {
                let others: Vec<Vec<usize>> =
                    switched_runs.iter().filter(|(other, _)| *other != seed).map(|(_, won)| won.clone()).collect();
                let (common, chance) = shared(&won, &winners(&reading.clock), &others);
                format!("{common} ({})", chance.map_or("-".into(), |chance| format!("{chance:.1}")))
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
        let Some((_, beside)) = runs.get(&own) else { continue };
        let of =
            |test: &dyn Fn(f64) -> bool| -> Vec<usize> { (0..FREQUENCIES).filter(|&at| test(gains[at])).collect() };
        let (up, down) = (of(&|gain| gain > 1.0), of(&|gain| gain < 1.0));
        for (update, reading) in readings {
            let Some(other) = beside.get(update).filter(|_| !up.is_empty()) else { continue };
            let (rows, clock) = against(reading, other, &up);
            let (low_rows, low_clock) = against(reading, other, &down);
            println!(
                "{update:>24}: raised waves {rows:.2} times the control's in the rows, {clock:.2} in the clock; lowered ones {low_rows:.2} and {low_clock:.2}"
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_waves_are_counted_against_other_runs() {
        let (common, chance) = shared(&[1, 5, 9], &[5, 9, 30, 31], &[vec![1, 2], vec![3, 4], vec![5, 9, 1]]);
        assert_eq!(common, 2);
        assert!((chance.unwrap() - 4.0 / 3.0).abs() < 1e-12);
    }
}
