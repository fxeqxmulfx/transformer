//! Which character comes first in the repeats from one checkpoint and in the run itself, and how much more often it is the same one than in runs of different seeds.

use super::checks::leading_at;
use super::decided::reports_of;
use super::features::excess;
use super::growth::rows_of;
use super::lines;
use super::tell::{Awaited, Seed};
use crate::Result;
use crate::data::Random;
use std::path::Path;

/// The draws of the bootstrap over the seeds.
const DRAWS: usize = 2000;

/// How often two runs from one checkpoint have the same leading character, and how often a run and a repeat of another seed have.
fn agreement(pairs: &[[usize; 2]]) -> [f64; 2] {
    let same = pairs.iter().filter(|[one, other]| one == other).count() as f64 / pairs.len() as f64;
    let across = |(at, one): (usize, &[usize; 2])| {
        pairs.iter().enumerate().filter(|(other, pair)| *other != at && pair[1] == one[0]).count()
    };
    let chance = pairs.iter().enumerate().map(across).sum::<usize>() as f64 / (pairs.len() * (pairs.len() - 1)) as f64;
    [same, chance]
}

/// What the agreement has beyond chance, 1 for always the same: `(same − chance) / (1 − chance)`, `chance` that of all seeds.
fn beyond(pairs: &[[usize; 2]]) -> (f64, [f64; 2]) {
    let [same, chance] = agreement(pairs);
    let mut random = Random(0x77696e6e657273);
    let mut drawn: Vec<f64> = (0..DRAWS)
        .map(|_| {
            let same = (0..pairs.len()).filter(|_| {
                let [one, other] = pairs[random.below(pairs.len())];
                one == other
            });
            (same.count() as f64 / pairs.len() as f64 - chance) / (1.0 - chance)
        })
        .collect();
    drawn.sort_by(f64::total_cmp);
    ((same - chance) / (1.0 - chance), [drawn[DRAWS / 40], drawn[DRAWS - 1 - DRAWS / 40]])
}

/// The leading character of a run at its first reading from its first character on, and the updates from the one to the other.
fn of_run(seed: &Seed) -> Option<(usize, usize)> {
    let came = Awaited::Character.time(&seed.reports);
    let update = seed.first_after(came)?;
    let shares: Vec<f64> = serde_json::from_value(seed.reading(update)?["tableCharacters"].clone()).ok()?;
    Some((excess(&shares).1, update - came))
}

/// `winners`: of the first repeat of each run on other batches in `file`, and of the second if there is one. A repeat is read as many updates after its first character
/// as its run is, or at its last report if that is sooner.
pub fn winners(readings: &Path, runs: &Path, file: &Path) -> Result<()> {
    let mut all: Vec<(String, usize, Vec<usize>)> = Vec::new();
    for line in lines(file)? {
        let run = line["run"].as_str().unwrap_or("").to_string();
        if run.trim_start_matches('s').parse::<u64>().ok() == line["order"].as_u64() {
            continue;
        }
        let at = match all.iter().position(|one| one.0 == run) {
            Some(at) => at,
            None => {
                let Some((own, _)) = of_run(&Seed::new(readings, &runs.join(&run))?) else { continue };
                all.push((run.clone(), own, Vec::new()));
                all.len() - 1
            }
        };
        let later = of_run(&Seed::new(readings, &runs.join(&run))?).map_or(0, |one| one.1);
        let reports = reports_of(&line);
        let updates: Vec<usize> = reports.iter().map(|report| report.update).collect();
        all[at].2.extend(leading_at(&rows_of(&line), &updates, Awaited::Character.time(&reports) + later));
    }
    println!("the leading character: the run; its repeats on other batches");
    all.iter().for_each(|(run, own, others)| println!("  {run}  {own:2}; {others:?}"));
    let show = |name: &str, pairs: Vec<[usize; 2]>| {
        if pairs.len() > 4 {
            let ([same, chance], (beyond, [low, high])) = (agreement(&pairs), beyond(&pairs));
            println!(
                "  {name}: the same in {:.0} of {}, in runs of different seeds {chance:.2}; beyond chance {beyond:.2} [{low:.2}, {high:.2}]",
                same * pairs.len() as f64,
                pairs.len()
            );
        }
    };
    show("the run and a repeat", all.iter().filter_map(|one| Some([one.1, *one.2.first()?])).collect());
    show("two repeats", all.iter().filter_map(|one| Some([*one.2.first()?, *one.2.get(1)?])).collect());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agreement_and_its_chance() {
        // Three of four agree; of the twelve pairs of different seeds the runs 48 and 48 meet the other's repeat, two in all.
        let pairs = [[48, 48], [48, 48], [7, 7], [3, 5]];
        let [same, chance] = agreement(&pairs);
        assert_eq!((same, chance), (0.75, 2.0 / 12.0));
        assert!((beyond(&pairs).0 - 0.7).abs() < 1e-12);
    }
}
