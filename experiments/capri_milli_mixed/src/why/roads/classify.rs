//! `why roads classify LOG...`: the road of each run by both rules of [`super::reports`], and whether the runs fall in
//! two groups or lie along one scale. Three scales are asked: the loss of the hidden pairs at the exit, the time of
//! the exit, and the log of the time to 10% of the hidden pairs over that to 90% of the others. Of each it prints the
//! share of the variance between the two groups of the best cut and how often as many draws from a uniform
//! distribution, the flattest with one mode, reach it. The third has no value in a run that ends before 10% of its hidden
//! pairs: it is given without those runs, and once more with them, as if the 10% came at their last report.

use super::reports::{self, BY_ROTE, EARLY, EARLY_CUT, Exit, Report};
use super::statistics::{below, chance_of_two_groups, deviation, mean, rank_correlation, two_groups};
use crate::Result;
use std::path::Path;

const DRAWS: usize = 100_000;

/// What is read of one run.
pub struct Reading {
    pub label: String,
    pub exit: Report,
    /// The update of the first character and the memory before it.
    memory: Option<(usize, f64)>,
    /// The first reports of 10% of the hidden pairs and of 90% of the others.
    hidden: Option<usize>,
    others: Option<usize>,
    /// The last report, and the loss of the hidden pairs at the first with [`EARLY`] of the others.
    last: usize,
    early_loss: f64,
    without_table: Option<bool>,
}

impl Reading {
    fn new(label: String, reports: &[Report]) -> Option<Self> {
        let update = |report: Option<Report>| report.map(|report| report.update);
        Some(Reading {
            label,
            exit: reports::leaving(reports)?,
            memory: reports::memory(reports),
            hidden: update(reports::first(reports, |report| report.hidden >= 0.10)),
            others: update(reports::first(reports, |report| report.others >= 0.90)),
            last: reports.last()?.update,
            early_loss: reports::early(reports)?.hidden_loss,
            without_table: reports::without_table(reports),
        })
    }

    /// The log of the time to 10% of the hidden pairs over the time to 90% of the others.
    fn delay(&self) -> Option<f64> {
        Some((self.hidden? as f64 / self.others? as f64).ln())
    }

    /// The same, a hidden 10% that has not come put at the last report: the least that it can be.
    fn delay_at_least(&self) -> Option<f64> {
        Some((self.hidden.unwrap_or(self.last) as f64 / self.others? as f64).ln())
    }
}

/// `min to max` of `values`.
fn range(values: &[f64]) -> String {
    let least = values.iter().copied().fold(f64::INFINITY, f64::min);
    let most = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    format!("{least:.2} to {most:.2}")
}

fn groups_of(name: &str, values: &[f64]) {
    if values.len() < 4 {
        return println!("{name}: {} runs, too few", values.len());
    }
    let (share, [low, high]) = two_groups(values);
    let chance = chance_of_two_groups(share, values.len(), DRAWS);
    println!(
        "{name}: {} runs, {}; best cut between {low:.2} and {high:.2} holds {:.1}% of the variance; a uniform distribution gives as much with chance {chance:.5}",
        values.len(),
        range(values),
        100.0 * share
    );
}

/// Whether the memory before the first character says the road, by the cut [`BY_ROTE`].
fn by_memory(readings: &[Reading]) {
    let known: Vec<(f64, Exit)> =
        readings.iter().filter_map(|reading| Some((reading.memory?.1, reading.exit.exit()))).collect();
    let count =
        |above: bool, exit: Exit| known.iter().filter(|one| (one.0 >= BY_ROTE) == above && one.1 == exit).count();
    println!(
        "memory of {BY_ROTE} or more: {} by a rule, {} by rote; less: {} by a rule, {} by rote",
        count(true, Exit::Rule),
        count(true, Exit::Rote),
        count(false, Exit::Rule),
        count(false, Exit::Rote)
    );
    let of = |exit: Exit| known.iter().filter(|one| one.1 == exit).map(|one| one.0).collect::<Vec<_>>();
    let (rule, rote) = (of(Exit::Rule), of(Exit::Rote));
    if !rule.is_empty() && !rote.is_empty() {
        println!(
            "memory: rote {}, rule {}; a rote exit has the smaller one with chance {:.3}",
            range(&rote),
            range(&rule),
            below(&rote, &rule)
        );
    }
}

/// The label of a log: its directory of `recipe`'s runs, else its own name.
fn label(path: &Path) -> String {
    let named = if path.file_name().is_some_and(|name| name == "train.log") { path.parent() } else { Some(path) };
    named.and_then(Path::file_stem).map_or_else(String::new, |name| name.to_string_lossy().into_owned())
}

pub fn run(logs: &[String]) -> Result<()> {
    if logs.is_empty() {
        return Err("usage: why roads classify LOG...".into());
    }
    let (mut readings, mut still) = (Vec::new(), Vec::new());
    for log in logs {
        let path = Path::new(log);
        let found = reports::read(path)?;
        match Reading::new(label(path), &found) {
            Some(reading) => readings.push(reading),
            None => still.push(match reports::told(&found) {
                Some(report) => format!("{} (by rote, told at {})", label(path), report.update),
                None => format!("{} ({} updates)", label(path), found.last().map_or(0, |report| report.update)),
            }),
        }
    }
    println!(
        "| run | first character | memory | exit | others there | hidden loss there | early rule | hidden 10% | others 90% | late rule |"
    );
    println!("| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |");
    let time = |update: Option<usize>| update.map_or("-".to_string(), |update| format!("{update}"));
    for reading in &readings {
        let late = match reading.without_table {
            None => "open",
            Some(true) => "no table",
            Some(false) => "table",
        };
        let exit = reading.exit;
        println!(
            "| {} | {} | {} | {} | {:.1}% | {:.2} | {} | {} | {} | {late} |",
            reading.label,
            time(reading.memory.map(|memory| memory.0)),
            reading.memory.map_or("-".to_string(), |memory| format!("{:.2}", memory.1)),
            exit.update,
            100.0 * exit.others,
            exit.hidden_loss,
            if exit.exit() == Exit::Rule { "rule" } else { "rote" },
            time(reading.hidden),
            time(reading.others),
        );
    }
    if !still.is_empty() {
        println!("no exit: {}", still.join(", "));
    }
    let of = |exit: Exit| readings.iter().filter(move |reading| reading.exit.exit() == exit);
    let (rule, rote) = (of(Exit::Rule).count(), of(Exit::Rote).count());
    println!("early rule: {rule} by a rule, {rote} by rote");
    let judged: Vec<_> = readings.iter().filter(|reading| reading.without_table.is_some()).collect();
    let agree =
        judged.iter().filter(|reading| reading.without_table == Some(reading.exit.exit() == Exit::Rule)).count();
    println!(
        "late rule: {} without a table stage of {}; the early rule says the same of {agree}",
        judged.iter().filter(|reading| reading.without_table == Some(true)).count(),
        judged.len()
    );
    by_memory(&readings);
    let losses: Vec<f64> = readings.iter().map(|reading| reading.exit.hidden_loss).collect();
    let times: Vec<f64> = readings.iter().map(|reading| reading.exit.update as f64 / 1000.0).collect();
    let delays: Vec<f64> = readings.iter().filter_map(Reading::delay).collect();
    groups_of("hidden loss at the exit", &losses);
    groups_of("time of the exit, thousands", &times);
    groups_of("log of the hidden pairs' delay", &delays);
    let delays: Vec<f64> = readings.iter().filter_map(Reading::delay_at_least).collect();
    groups_of("the same, at least, with the runs that end before 10% of the hidden pairs", &delays);
    let early = |exit: Exit| of(exit).map(|reading| reading.early_loss).collect::<Vec<_>>();
    println!(
        "hidden loss at the first report with {:.0}% of the others: by a rule {}, by rote {}; the cut {EARLY_CUT} names {} of {} as the exit does",
        100.0 * EARLY,
        range(&early(Exit::Rule)),
        range(&early(Exit::Rote)),
        readings
            .iter()
            .filter(|reading| (reading.early_loss < EARLY_CUT) == (reading.exit.exit() == Exit::Rule))
            .count(),
        readings.len()
    );
    let exits = |exit: Exit| of(exit).map(|reading| reading.exit.update as f64 / 1000.0).collect::<Vec<_>>();
    if rule > 1 && rote > 1 {
        let (rule, rote) = (exits(Exit::Rule), exits(Exit::Rote));
        println!(
            "time of the exit: rote {:.1} ± {:.1} ({}), rule {:.1} ± {:.1} ({}); a rote one is earlier than a rule one with chance {:.3}",
            mean(&rote),
            deviation(&rote),
            range(&rote),
            mean(&rule),
            deviation(&rule),
            range(&rule),
            below(&rote, &rule)
        );
        for exit in [Exit::Rule, Exit::Rote] {
            let both: Vec<_> =
                of(exit).filter_map(|reading| Some((reading.exit.hidden_loss, reading.delay()?))).collect();
            let (losses, delays): (Vec<f64>, Vec<f64>) = both.into_iter().unzip();
            if losses.len() > 3 {
                println!(
                    "within {exit:?}: rank correlation of the hidden loss at the exit with the delay {:.2} over {}",
                    rank_correlation(&losses, &delays),
                    losses.len()
                );
            }
        }
    }
    Ok(())
}
