//! What the review asked for: whether a fitted foreteller hangs on the split of the seeds, whether it would find a time that the readings do tell, and whether
//! the size of the leading character tells the first character of runs that it was not tried on.

use super::decided::reports_of;
use super::features::{OF_LOG, OF_WEIGHTS, excess, of_excess};
use super::fits::{Ridge, Worth, dealt, explained, mean, rank_correlation, ridge, worth};
use super::growth::rows_of;
use super::lines;
use super::tell::{Awaited, Example, Seed, examples, seeds};
use crate::Result;
use crate::data::Random;
use std::path::Path;

/// The random halves of the seeds.
const HALVES: usize = 300;
/// The share of the variance of the made-up time that the readings tell.
const TOLD: f64 = 0.9;

/// The value that a share `share` of the sorted values lie below.
fn percentile(sorted: &[f64], share: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * share) as usize]
}

/// The `R²` of the ridge fitted to one half of the seeds, drawn at random, on the other, `HALVES` times, in order.
fn halves(rows: &[Vec<f64>], targets: impl Fn(&mut Random) -> Vec<f64>) -> Vec<f64> {
    let mut random = Random(0x68616c766573);
    let mut scores: Vec<f64> = (0..HALVES)
        .map(|_| {
            let targets = targets(&mut random);
            let mut order: Vec<usize> = (0..rows.len()).collect();
            random.shuffle(&mut order);
            let (fitting, testing) = order.split_at(rows.len() / 2);
            let of = |at: &[usize]| -> (Vec<Vec<f64>>, Vec<f64>) {
                at.iter().map(|&at| (rows[at].clone(), targets[at])).unzip()
            };
            let ((known, aims), (asked, truth)) = (of(fitting), of(testing));
            let model = ridge(&known, &aims);
            explained(&asked.iter().map(|row| model.foretold(row)).collect::<Vec<_>>(), &truth, mean(&aims))
        })
        .collect();
    scores.sort_by(f64::total_cmp);
    scores
}

/// Targets of variance 1 of which [`TOLD`] is a direction of the readings drawn at random and the rest is noise.
fn made_up(rows: &[Vec<f64>], random: &mut Random) -> Vec<f64> {
    let unit = |values: Vec<f64>| -> Vec<f64> {
        let level = mean(&values);
        let spread = mean(&values.iter().map(|value| (value - level).powi(2)).collect::<Vec<_>>()).sqrt();
        values.iter().map(|value| (value - level) / spread.max(1e-12)).collect()
    };
    let columns: Vec<Vec<f64>> = (0..rows[0].len()).map(|at| unit(rows.iter().map(|row| row[at]).collect())).collect();
    let slopes = random.normals(columns.len(), 1.0);
    let along = |seed: usize| columns.iter().zip(&slopes).map(|(column, &slope)| column[seed] * f64::from(slope)).sum();
    let told = unit((0..rows.len()).map(along).collect());
    let noise = random.normals(rows.len(), 1.0);
    told.iter().zip(noise).map(|(told, noise)| TOLD.sqrt() * told + (1.0 - TOLD).sqrt() * f64::from(noise)).collect()
}

/// `halves`: the ridge of `fit` on all readings, or on those that `chosen` leaves, on the split of the design, on the same with the halves exchanged, and
/// over random halves of all 32 seeds; and the same over random halves with a made-up time that the readings tell.
pub fn random_halves(readings: &Path, runs: &Path, event: Awaited, update: usize, chosen: &[String]) -> Result<()> {
    let of_log = if event == Awaited::Switch { OF_LOG.len() } else { OF_LOG.len() - 1 };
    let names: Vec<&str> = OF_LOG[..of_log].iter().chain(&OF_WEIGHTS).copied().collect();
    let kept: Vec<usize> = match chosen {
        [] => (0..names.len()).collect(),
        [word, rest @ ..] if word == "only" || word == "without" => {
            let named = |at: &usize| rest.iter().any(|name| name == names[*at]);
            (0..names.len()).filter(|at| named(at) == (word == "only")).collect()
        }
        _ => return Err("why foretelling halves: only NAME... or without NAME...".into()),
    };
    let columns = |list: &str| -> Result<(Vec<Vec<f64>>, Vec<f64>)> {
        let row = |one: Example| {
            let all = [&one.log[..of_log], &one.weights[..]].concat();
            (kept.iter().map(|&at| all[at]).collect(), one.target)
        };
        Ok(examples(&seeds(readings, runs, list)?, event, Some(update)).into_iter().map(row).unzip())
    };
    let (first, second) = (columns("100-115")?, columns("116-131")?);
    println!("{event:?} at {update} by the ridge on {} readings, {chosen:?}:", kept.len());
    let mut of_the_design = None;
    for (name, (known, targets), (asked, truth)) in
        [("the design's split", &first, &second), ("exchanged", &second, &first)]
    {
        let model: Ridge = ridge(known, targets);
        let told: Vec<f64> = asked.iter().map(|row| model.foretold(row)).collect();
        let Worth { explained, ranks, interval: [low, high], chance } = worth(&told, truth, mean(targets));
        println!(
            "  {name:20} R² {explained:5.2} [{low:5.2}, {high:5.2}], chance {chance:5.2}, ranks {ranks:5.2}, {} seeds asked",
            told.len()
        );
        of_the_design.get_or_insert(explained);
    }
    let rows = [first.0, second.0].concat();
    let targets = [first.1, second.1].concat();
    let show = |name: &str, scores: Vec<f64>| {
        let below = scores.iter().filter(|&&score| Some(score) <= of_the_design).count() as f64 / HALVES as f64;
        println!(
            "  {name:20} R² {:5.2} in the middle, [{:5.2}, {:5.2}]; {below:.2} at or below the design's",
            percentile(&scores, 0.5),
            percentile(&scores, 0.025),
            percentile(&scores, 0.975)
        );
    };
    show("random halves", halves(&rows, |_| targets.clone()));
    show("a made-up time", halves(&rows, |random| made_up(&rows, random)));
    Ok(())
}

/// `carried`: the line from `ln` of the largest excess at `update` in the runs `list` to `ln` of the time of their first character, asked of the repeats in
/// `files`, of their own rows at that update and their own first character. A run at `update` or past its first character by then is left out.
pub fn carried(readings: &Path, runs: &Path, update: usize, list: &str, files: &[String]) -> Result<()> {
    let of_run = |seed: &Seed| {
        let time = Awaited::Character.time(&seed.reports);
        let shares: Vec<f64> =
            serde_json::from_value(seed.reading(update)?["tableCharacters"].clone()).unwrap_or_default();
        (time > update).then(|| (vec![of_excess(&shares)], (time as f64).ln()))
    };
    let (known, targets): (Vec<Vec<f64>>, Vec<f64>) = seeds(readings, runs, list)?.iter().filter_map(of_run).unzip();
    let line = Ridge::new(&known, &targets, 1e-9);
    println!("the first character by the largest excess at {update}, a line fitted to {} runs of {list}", known.len());
    for file in files {
        for own in [false, true] {
            let (mut told, mut truth) = (Vec::new(), Vec::new());
            for one in lines(Path::new(file))? {
                let (reports, rows) = (reports_of(&one), rows_of(&one));
                let name = one["run"].as_str().unwrap_or("");
                let on_its_own = name.trim_start_matches('s').parse::<u64>().ok() == one["order"].as_u64();
                let Some(at) = reports.iter().position(|report| report.update == update) else { continue };
                let time = Awaited::Character.time(&reports);
                if on_its_own == own && time > update {
                    told.push(line.foretold(&[of_excess(&rows[at])]));
                    truth.push((time as f64).ln());
                }
            }
            if told.len() < 5 {
                continue;
            }
            let Worth { explained, ranks, interval: [low, high], chance } = worth(&told, &truth, mean(&targets));
            println!(
                "  {file}, {} batches: R² {explained:.2} [{low:.2}, {high:.2}], chance {chance:.2}, ranks {ranks:.2} (dealt {:.2}), {} runs",
                if own { "the run's own" } else { "other" },
                dealt(&told, |told| rank_correlation(told, &truth)),
                told.len()
            );
        }
    }
    Ok(())
}

/// The leading character of the rows, by its excess, at the last report of a line of `repeat` that is at or before `time`.
pub fn leading_at(rows: &[Vec<f64>], updates: &[usize], time: usize) -> Option<usize> {
    let at = updates.iter().rposition(|&update| update <= time)?;
    Some(excess(&rows[at]).1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A made-up time is found again from half of 32 seeds by its readings, and a time that is noise is not.
    #[test]
    fn random_halves_find_what_is_told() {
        let mut random = Random(5);
        let rows: Vec<Vec<f64>> =
            (0..32).map(|_| random.normals(4, 1.0).into_iter().map(f64::from).collect()).collect();
        assert!(percentile(&halves(&rows, |random| made_up(&rows, random)), 0.5) > 0.6);
        let noise = halves(&rows, |random| random.normals(32, 1.0).into_iter().map(f64::from).collect());
        assert!(percentile(&noise, 0.5) < 0.1);
    }

    #[test]
    fn the_leading_character_is_that_of_the_last_report_before() {
        let row =
            |frequency: usize| -> Vec<f64> { (1..=48).map(|at| if at == frequency { 0.1 } else { 0.0 }).collect() };
        assert_eq!(leading_at(&[row(3), row(9)], &[250, 500], 400), Some(3));
        assert_eq!(leading_at(&[row(3)], &[250], 100), None);
    }
}
