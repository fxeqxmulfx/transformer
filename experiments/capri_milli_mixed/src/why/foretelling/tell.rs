//! `why foretelling fit`: the fitted foretellers of the design, fitted to one list of seeds and scored on another.

use super::features::{OF_LOG, OF_WEIGHTS, of_excess, of_log, of_weights};
use super::fits::{Ridge, Worth, best_single, chosen, correlation, left_out, mean, rank_correlation, ridge, worth};
use super::record::{OUT, Report, SWITCHED, reports};
use super::{lines, name_of};
use crate::Result;
use serde_json::Value;
use std::path::{Path, PathBuf};

/// The last update of the cohort: a switch that has not come by then is given this time.
pub const LAST: usize = 160_000;
/// The held-out loss, half way from the standstill's to `ln (97 / 2)`, that a first character of `x` brings a run under.
const FIRST_CHARACTER: f64 = 4.2;
/// Fewer seeds than this at risk, fitting or testing, are not scored.
const LEAST: usize = 5;

/// The events that are foretold.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Awaited {
    /// The first report with 4% of the held-out triples right.
    Exit,
    /// The first report with a held-out loss below [`FIRST_CHARACTER`], or the exit if that comes first.
    Character,
    /// The first report with half of the hidden pairs right.
    Switch,
}

impl Awaited {
    pub fn named(name: &str) -> Result<Self> {
        match name {
            "exit" => Ok(Awaited::Exit),
            "character" => Ok(Awaited::Character),
            "switch" => Ok(Awaited::Switch),
            other => Err(format!("why foretelling: no event {other}").into()),
        }
    }

    /// Whether it has come by the report `report`, given that it had not before.
    pub fn came(self, report: &Report) -> bool {
        match self {
            Awaited::Exit => report.right[1] >= OUT,
            Awaited::Character => report.losses[1] < FIRST_CHARACTER || report.right[1] >= OUT,
            Awaited::Switch => report.right[2] >= SWITCHED,
        }
    }

    /// The first report that it has come by.
    pub fn when(self, reports: &[Report]) -> Option<usize> {
        reports.iter().find(|report| self.came(report)).map(|report| report.update)
    }

    /// When it came, [`LAST`] if it did not. A run whose event comes at the report of `LAST` itself has that time too, and `when` tells the two apart.
    pub fn time(self, reports: &[Report]) -> usize {
        self.when(reports).unwrap_or(LAST)
    }
}

/// A seed of the cohort: its reports and what was read of its weights.
pub struct Seed {
    pub name: String,
    pub reports: Vec<Report>,
    readings: Vec<Value>,
}

impl Seed {
    pub fn new(readings: &Path, dir: &Path) -> Result<Self> {
        let name = name_of(dir);
        let mut readings = lines(&readings.join(format!("{name}.jsonl")))?;
        readings.sort_by_key(|line| line["update"].as_u64());
        Ok(Seed { name, reports: reports(dir)?, readings })
    }

    pub fn reading(&self, update: usize) -> Option<&Value> {
        self.readings.iter().find(|line| line["update"].as_u64() == Some(update as u64))
    }

    /// The first saved update that is 2,500 or more after the exit.
    pub fn just_out(&self) -> Option<usize> {
        self.first_after(Awaited::Exit.time(&self.reports) + 2500)
    }

    /// The first saved update from `from` on.
    pub fn first_after(&self, from: usize) -> Option<usize> {
        self.readings
            .iter()
            .filter_map(|line| line["update"].as_u64())
            .map(|update| update as usize)
            .find(|&update| update >= from)
    }
}

/// `100-115` as the runs `s100` to `s115` in `runs`.
pub fn seeds(readings: &Path, runs: &Path, list: &str) -> Result<Vec<Seed>> {
    let (from, to) = list.split_once('-').ok_or("why foretelling: seeds are FROM-TO")?;
    let (from, to) = (from.parse::<usize>()?, to.parse::<usize>()?);
    let dirs = (from..=to).map(|seed| runs.join(format!("s{seed}")));
    dirs.filter(|dir| dir.join("train.log").exists()).map(|dir: PathBuf| Seed::new(readings, &dir)).collect()
}

/// What one seed gives a fit: its features and `ln` of its time.
pub struct Example {
    pub log: Vec<f64>,
    pub weights: Vec<f64>,
    pub target: f64,
}

/// The seeds still at risk at `update`, or just out if that is `None`.
pub fn examples(seeds: &[Seed], event: Awaited, update: Option<usize>) -> Vec<Example> {
    let of = |seed: &Seed| {
        let at = update.or_else(|| seed.just_out())?;
        let time = event.time(&seed.reports);
        let reading = seed.reading(at)?;
        // Before the first report the log says nothing: the same for every seed.
        let log = of_log(&seed.reports, at).unwrap_or(vec![0.0; OF_LOG.len()]);
        (time > at).then(|| Example { log, weights: of_weights(reading), target: (time as f64).ln() })
    };
    seeds.iter().filter_map(of).collect()
}

fn line(name: &str, worth: &Worth, more: &str) {
    let Worth { explained, ranks, interval: [low, high], chance } = worth;
    println!(
        "    {name:24} R² {explained:6.2}  [{low:6.2}, {high:5.2}]  chance {chance:5.2}  ranks {ranks:5.2}  {more}"
    );
}

pub fn fit(readings: &Path, runs: &Path, event: Awaited, fitting: &str, testing: &str) -> Result<()> {
    let (fitting, testing) = (seeds(readings, runs, fitting)?, seeds(readings, runs, testing)?);
    let updates: &[usize] = match event {
        Awaited::Switch => &[0, 10_000, 20_000, 30_000, 40_000, 50_000, 70_000, 100_000],
        _ => &[0, 1000, 5000, 7500, 10_000, 12_500, 15_000, 17_500, 20_000],
    };
    let just_out = if event == Awaited::Switch { vec![None] } else { vec![] };
    for update in updates.iter().map(|&update| Some(update)).chain(just_out) {
        let (known, asked) = (examples(&fitting, event, update), examples(&testing, event, update));
        let when = update.map_or("just out".to_string(), |update| update.to_string());
        println!("{event:?} told at {when}: {} fitting and {} testing seeds at risk", known.len(), asked.len());
        if known.len() < LEAST || asked.len() < LEAST {
            continue;
        }
        let targets: Vec<f64> = known.iter().map(|one| one.target).collect();
        let truth: Vec<f64> = asked.iter().map(|one| one.target).collect();
        let level = mean(&targets);
        // The exit's own logarithm says nothing of the exit.
        let of_log = if event == Awaited::Switch { OF_LOG.len() } else { OF_LOG.len() - 1 };
        let log = |all: &[Example]| all.iter().map(|one| one.log[..of_log].to_vec()).collect::<Vec<_>>();
        let weights = |all: &[Example]| all.iter().map(|one| one.weights.clone()).collect::<Vec<_>>();
        let both =
            |all: &[Example]| all.iter().map(|one| [&one.log[..of_log], &one.weights[..]].concat()).collect::<Vec<_>>();
        // The name of a foreteller, its model, the rows it was fitted to and those that it is asked, and what to say of it.
        let show = |name: &str, model: &Ridge, own: &[Vec<f64>], rows: &[Vec<f64>], more: String| {
            let foretold: Vec<f64> = rows.iter().map(|row| model.foretold(row)).collect();
            // On the fitting seeds, each foretold by the others, against the mean of the others.
            let nothing: Vec<Vec<f64>> = own.iter().map(|_| vec![0.0]).collect();
            let inside = 1.0 - left_out(own, &targets, model.penalty) / left_out(&nothing, &targets, 1.0);
            line(
                name,
                &worth(&foretold, &truth, level),
                &format!("(fitting seeds, one left out {inside:5.2})  {more}"),
            );
        };
        if update != Some(0) {
            let best = best_single(&log(&known), &targets);
            let model = Ridge::new(&chosen(&log(&known), &[best]), &targets, 1e-9);
            let of = |all: &[Example]| chosen(&log(all), &[best]);
            show("best of the log", &model, &of(&known), &of(&asked), OF_LOG[best].to_string());
            let model = ridge(&log(&known), &targets);
            show("ridge, log", &model, &log(&known), &log(&asked), format!("penalty {}", model.penalty));
        }
        let best = best_single(&weights(&known), &targets);
        let model = Ridge::new(&chosen(&weights(&known), &[best]), &targets, 1e-9);
        let of = |all: &[Example]| chosen(&weights(all), &[best]);
        show("best of the weights", &model, &of(&known), &of(&asked), OF_WEIGHTS[best].to_string());
        let model = ridge(&both(&known), &targets);
        let names: Vec<&str> = OF_LOG[..of_log].iter().chain(&OF_WEIGHTS).copied().collect();
        let mut order: Vec<usize> = (0..names.len()).collect();
        order.sort_by(|&one, &other| model.slopes[other].abs().total_cmp(&model.slopes[one].abs()));
        let largest: String = order[..4].iter().map(|&at| format!(" {} {:+.2}", names[at], model.slopes[at])).collect();
        show(
            "ridge, log and weights",
            &model,
            &both(&known),
            &both(&asked),
            format!("penalty {};{largest}", model.penalty),
        );
    }
    Ok(())
}

/// One reading named beforehand, the gain of block 0 of `flows` or `rowsExcess` of `features.rs`: the line fitted to it on the fitting seeds, what it tells of the testing seeds, and the
/// correlations in both. A reading of the log needs no weights read.
pub fn single(readings: &Path, runs: &Path, event: Awaited, update: usize, name: &str, lists: [&str; 2]) -> Result<()> {
    let value = |seed: &Seed| -> Option<f64> {
        if let Some(at) = OF_LOG.iter().position(|one| *one == name) {
            return of_log(&seed.reports, update).map(|all| all[at]);
        }
        let reading = seed.reading(update)?;
        if name == "rowsExcess" {
            return Some(of_excess(&serde_json::from_value::<Vec<f64>>(reading["tableCharacters"].clone()).ok()?));
        }
        match OF_WEIGHTS.iter().position(|one| *one == name) {
            Some(at) => Some(of_weights(reading)[at]),
            // The gains of `flows`, those of the first block first; a head has 32 channels.
            None => reading["gains"]
                .as_array()
                .map(|all| mean(&all[..4].iter().filter_map(Value::as_f64).collect::<Vec<_>>()).ln()),
        }
    };
    let columns = |list: &str| -> Result<(Vec<Vec<f64>>, Vec<f64>)> {
        let of = |seed: &Seed| {
            let time = event.time(&seed.reports);
            (time > update).then(|| Some((vec![value(seed)?], (time as f64).ln()))).flatten()
        };
        Ok(seeds(readings, runs, list)?.iter().filter_map(of).unzip())
    };
    let ((known, targets), (asked, truth)) = (columns(lists[0])?, columns(lists[1])?);
    let model = Ridge::new(&known, &targets, 1e-9);
    let foretold: Vec<f64> = asked.iter().map(|row| model.foretold(row)).collect();
    println!("{event:?} told at {update} by {name}: {} fitting and {} testing seeds at risk", known.len(), asked.len());
    for (list, rows, times) in [("fitting", &known, &targets), ("testing", &asked, &truth)] {
        let values = rows.concat();
        println!(
            "    {list}: correlation {:5.2}, ranks {:5.2}",
            correlation(&values, times),
            rank_correlation(&values, times)
        );
    }
    line(name, &worth(&foretold, &truth, mean(&targets)), "");
    Ok(())
}
