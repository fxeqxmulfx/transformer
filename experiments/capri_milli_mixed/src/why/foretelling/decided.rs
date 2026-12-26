//! How much of a time a checkpoint has decided: the repeats from it, set against one another and against the run itself.

use super::fits::{Worth, mean, worth};
use super::lines;
use super::record::Report;
use super::tell::Awaited;
use crate::Result;
use crate::data::Random;
use serde_json::Value;
use std::path::Path;

/// The draws of the bootstrap over the seeds.
const DRAWS: usize = 2000;

/// The repeats of one run from one update: when the event came in the run itself, and in each repeat, by its order.
struct Repeated {
    run: String,
    own: Option<f64>,
    others: Vec<f64>,
    original: f64,
}

/// The reports that a line of `repeat` holds.
pub fn reports_of(line: &Value) -> Vec<Report> {
    let three = |value: &Value| [0, 1, 2].map(|at| value[at].as_f64().unwrap_or(f64::NAN));
    let one = |value: &Value| Report {
        update: value[0].as_u64().unwrap_or(0) as usize,
        losses: three(&value[1]),
        right: three(&value[2]),
    };
    line["reports"].as_array().map_or(Vec::new(), |all| all.iter().map(one).collect())
}

/// The mean squares within the groups and between them, as variances of one value and of a group's own mean.
fn components(groups: &[Vec<f64>]) -> [f64; 2] {
    let count: usize = groups.iter().map(Vec::len).sum();
    let all = groups.concat();
    let middle = mean(&all);
    let within: f64 =
        groups.iter().map(|group| group.iter().map(|value| (value - mean(group)).powi(2)).sum::<f64>()).sum();
    let between: f64 = groups.iter().map(|group| group.len() as f64 * (mean(group) - middle).powi(2)).sum();
    let within = within / (count - groups.len()) as f64;
    let squares: f64 = groups.iter().map(|group| (group.len() as f64).powi(2)).sum();
    // The size of a group, for groups that need not be of one size.
    let size = (count as f64 - squares / count as f64) / (groups.len() - 1) as f64;
    [within, (between / (groups.len() - 1) as f64 - within) / size]
}

/// The share of the variance between the groups.
fn share_of(groups: &[Vec<f64>]) -> f64 {
    let [within, between] = components(groups);
    between / (within + between)
}

/// The same, and the middle 95% of it over draws of the groups.
fn share(groups: &[Vec<f64>]) -> (f64, [f64; 2]) {
    let mut random = Random(0x64656369646564);
    let mut drawn: Vec<f64> = (0..DRAWS)
        .map(|_| share_of(&groups.iter().map(|_| groups[random.below(groups.len())].clone()).collect::<Vec<_>>()))
        .filter(|share| share.is_finite())
        .collect();
    drawn.sort_by(f64::total_cmp);
    (share_of(groups), [drawn[drawn.len() / 40], drawn[drawn.len() - 1 - drawn.len() / 40]])
}

/// The 95th percentile of the share when the second and later values of the groups are dealt to the groups at random, each column by itself.
fn by_chance(groups: &[Vec<f64>]) -> f64 {
    let mut random = Random(0x6465616c74);
    let longest = groups.iter().map(Vec::len).max().unwrap_or(0);
    let mut shares: Vec<f64> = (0..DRAWS)
        .map(|_| {
            let mut dealt = groups.to_vec();
            for column in 1..longest {
                let there: Vec<usize> = (0..groups.len()).filter(|&at| groups[at].len() > column).collect();
                let mut values: Vec<f64> = there.iter().map(|&at| groups[at][column]).collect();
                random.shuffle(&mut values);
                there.iter().zip(values).for_each(|(&at, value)| dealt[at][column] = value);
            }
            share_of(&dealt)
        })
        .filter(|share| share.is_finite())
        .collect();
    shares.sort_by(f64::total_cmp);
    shares[(shares.len() - 1) * 95 / 100]
}

/// The share of `one` less that of `other`, the same seeds in the same places, and the middle 95% of it over draws of the seeds.
fn difference(one: &[Vec<f64>], other: &[Vec<f64>]) -> (f64, [f64; 2]) {
    let mut random = Random(0x6469666665);
    let mut drawn: Vec<f64> = (0..DRAWS)
        .map(|_| {
            let at: Vec<usize> = one.iter().map(|_| random.below(one.len())).collect();
            let of = |groups: &[Vec<f64>]| share_of(&at.iter().map(|&at| groups[at].clone()).collect::<Vec<_>>());
            of(one) - of(other)
        })
        .filter(|difference| difference.is_finite())
        .collect();
    drawn.sort_by(f64::total_cmp);
    (share_of(one) - share_of(other), [drawn[drawn.len() / 40], drawn[drawn.len() - 1 - drawn.len() / 40]])
}

/// The repeats from update `from` among the lines of `all`, by their runs.
fn repeats_from(runs: &Path, event: Awaited, all: &[Value], from: u64) -> Result<Vec<Repeated>> {
    let mut repeated: Vec<Repeated> = Vec::new();
    for line in all.iter().filter(|line| line["from"].as_u64() == Some(from)) {
        let run = line["run"].as_str().unwrap_or("").to_string();
        let time = (event.time(&reports_of(line)) as f64).ln();
        let own = run.trim_start_matches('s').parse::<u64>().ok() == line["order"].as_u64();
        let at = match repeated.iter().position(|one| one.run == run) {
            Some(at) => at,
            None => {
                let original = (event.time(&super::record::reports(&runs.join(&run))?) as f64).ln();
                repeated.push(Repeated { run, own: None, others: Vec::new(), original });
                repeated.len() - 1
            }
        };
        if own { repeated[at].own = Some(time) } else { repeated[at].others.push(time) }
    }
    Ok(repeated)
}

fn show(name: &str, groups: &[Vec<f64>]) {
    if groups.len() < 3 {
        return;
    }
    let ((share, [low, high]), [within, _]) = (share(groups), components(groups));
    println!(
        "  {name:34} decided {share:5.2} [{low:5.2}, {high:5.2}], names dealt at random {:4.2}, spread of one {:4.1}%, {} seeds",
        by_chance(groups),
        100.0 * within.sqrt(),
        groups.len()
    );
}

/// `decided`: of the repeats in all of `files` together, from each update, the share of the variance that the update has decided: with the run's own batches, the moments of
/// AdamW lost, and with others; and the differences between the two and between one update and the next, over the seeds that have both.
pub fn decided(runs: &Path, event: Awaited, files: &[String]) -> Result<()> {
    let all = files.iter().map(|file| lines(Path::new(file))).collect::<Result<Vec<_>>>()?.concat();
    let mut starts: Vec<u64> = all.iter().filter_map(|line| line["from"].as_u64()).collect();
    starts.sort_unstable();
    starts.dedup();
    let another = |one: &Repeated| Some(vec![one.original, *one.others.first()?]);
    let own = |one: &Repeated| Some(vec![one.original, one.own?]);
    let mut before: Option<(u64, Vec<Repeated>)> = None;
    for from in starts {
        let repeated = repeats_from(runs, event, &all, from)?;
        println!("{event:?} from {from}: thousands of updates, the run; its own order again; other orders");
        let thousands = |time: f64| format!("{:7.2}", time.exp() / 1000.0);
        for one in &repeated {
            let others: String = one.others.iter().map(|&time| thousands(time)).collect();
            println!(
                "  {}  {}; {}; {others}",
                one.run,
                thousands(one.original),
                one.own.map_or("      -".to_string(), thousands)
            );
        }
        show("the run and its own order again", &repeated.iter().filter_map(own).collect::<Vec<_>>());
        show("the run and another order", &repeated.iter().filter_map(another).collect::<Vec<_>>());
        if repeated.iter().any(|one| one.others.len() > 1) {
            let more = |one: &&Repeated| one.others.len() > 1;
            let with_run = |one: &Repeated| [&[one.original][..], &one.others].concat();
            show("the run and all other orders", &repeated.iter().filter(more).map(with_run).collect::<Vec<_>>());
            show("other orders alone", &repeated.iter().filter(more).map(|one| one.others.clone()).collect::<Vec<_>>());
        }
        let (told, truth): (Vec<f64>, Vec<f64>) =
            repeated.iter().filter(|one| !one.others.is_empty()).map(|one| (mean(&one.others), one.original)).unzip();
        if truth.len() > 4 {
            let Worth { explained, ranks, interval: [low, high], chance } = worth(&told, &truth, mean(&truth));
            println!(
                "  the run told by its repeats on other batches: R² {explained:.2} [{low:.2}, {high:.2}], chance {chance:.2}, ranks {ranks:.2}"
            );
        }
        let paired = |name: String, pairs: Vec<(Vec<f64>, Vec<f64>)>| {
            if pairs.len() > 4 {
                let (one, other): (Vec<Vec<f64>>, Vec<Vec<f64>>) = pairs.into_iter().unzip();
                let (middle, [low, high]) = difference(&one, &other);
                println!("  {name}: {middle:.2} [{low:.2}, {high:.2}], {} seeds", one.len());
            }
        };
        paired(
            "decided, own order less another".to_string(),
            repeated.iter().filter_map(|one| Some((own(one)?, another(one)?))).collect(),
        );
        if let Some((earlier, those)) = &before {
            let same = |one: &Repeated| those.iter().find(|other| other.run == one.run);
            paired(
                format!("decided on another order, less that from {earlier}"),
                repeated.iter().filter_map(|one| Some((another(one)?, another(same(one)?)?))).collect(),
            );
        }
        before = Some((from, repeated));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Groups of two with a spread of 1 within and of `spread` between.
    fn made(count: usize, spread: f64, random: &mut Random) -> Vec<Vec<f64>> {
        (0..count)
            .map(|_| {
                let drawn: Vec<f64> = random.normals(3, 1.0).into_iter().map(f64::from).collect();
                vec![spread * drawn[0] + drawn[1], spread * drawn[0] + drawn[2]]
            })
            .collect()
    }

    /// With a spread of 1 within and 2 between the share decided is 4 of 5.
    #[test]
    fn the_share_between_groups_comes_back() {
        let groups = made(4000, 2.0, &mut Random(9));
        let [within, between] = components(&groups);
        assert!((within - 1.0).abs() < 0.1 && (between - 4.0).abs() < 0.3, "{within} {between}");
        let (share, [low, high]) = share(&groups);
        assert!((share - 0.8).abs() < 0.02 && low < share && share < high);
        assert!(by_chance(&groups) < 0.05);
    }

    /// Shares of 4 of 5 and of 0 differ by 0.8. With ten groups the names dealt at random reach half in one case of twenty: a correlation of ten pairs does so at 0.55.
    #[test]
    fn a_difference_and_the_chance_of_few_groups() {
        let mut random = Random(10);
        let (one, other) = (made(2000, 2.0, &mut random), made(2000, 0.0, &mut random));
        let (difference, [low, high]) = difference(&one, &other);
        assert!((difference - 0.8).abs() < 0.05 && low < difference && difference < high);
        let chance = by_chance(&made(10, 2.0, &mut random));
        assert!(chance > 0.4 && chance < 0.75, "{chance}");
    }
}
