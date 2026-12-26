//! How much of a time a checkpoint has decided: the repeats from it, set against one another and against the run itself.

use super::fits::{Worth, correlation, mean, rank_correlation, worth};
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

/// The share of the variance between the groups, and the middle 95% of it over draws of the groups.
fn share(groups: &[Vec<f64>]) -> (f64, [f64; 2]) {
    let of = |groups: &[Vec<f64>]| {
        let [within, between] = components(groups);
        between / (within + between)
    };
    let mut random = Random(0x64656369646564);
    let mut drawn: Vec<f64> = (0..DRAWS)
        .map(|_| of(&groups.iter().map(|_| groups[random.below(groups.len())].clone()).collect::<Vec<_>>()))
        .filter(|share| share.is_finite())
        .collect();
    drawn.sort_by(f64::total_cmp);
    (of(groups), [drawn[drawn.len() / 40], drawn[drawn.len() - 1 - drawn.len() / 40]])
}

pub fn decided(runs: &Path, event: Awaited, file: &Path) -> Result<()> {
    let all = lines(file)?;
    let mut starts: Vec<u64> = all.iter().filter_map(|line| line["from"].as_u64()).collect();
    starts.sort_unstable();
    starts.dedup();
    for from in starts {
        let mut repeated: Vec<Repeated> = Vec::new();
        for line in all.iter().filter(|line| line["from"].as_u64() == Some(from)) {
            let run = line["run"].as_str().unwrap_or("").to_string();
            let reports = super::record::reports(&runs.join(&run))?;
            let time = (event.time(&reports_of(line)) as f64).ln();
            let own = run.trim_start_matches('s').parse::<u64>().ok() == line["order"].as_u64();
            let at = repeated.iter().position(|one| one.run == run).unwrap_or_else(|| {
                let original = (event.time(&reports) as f64).ln();
                repeated.push(Repeated { run, own: None, others: Vec::new(), original });
                repeated.len() - 1
            });
            if own { repeated[at].own = Some(time) } else { repeated[at].others.push(time) }
        }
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
        let with = |other: &dyn Fn(&Repeated) -> Option<f64>| -> Vec<Vec<f64>> {
            repeated.iter().filter_map(|one| Some(vec![one.original, other(one)?])).collect()
        };
        let show = |name: &str, groups: Vec<Vec<f64>>| {
            if groups.len() < 3 {
                return;
            }
            let ((share, [low, high]), [within, _]) = (share(&groups), components(&groups));
            let pairs = |at: usize| groups.iter().map(|group| group[at]).collect::<Vec<_>>();
            println!(
                "  {name:34} decided {share:5.2} [{low:5.2}, {high:5.2}], spread of one {:4.1}%, correlation {:5.2}, ranks {:5.2}, {} seeds",
                100.0 * within.sqrt(),
                correlation(&pairs(0), &pairs(1)),
                rank_correlation(&pairs(0), &pairs(1)),
                groups.len()
            );
        };
        show("the run and its own order again", with(&|one| one.own));
        show("the run and another order", with(&|one| one.others.first().copied()));
        show(
            "two other orders",
            repeated.iter().filter(|one| one.others.len() > 1).map(|one| one.others.clone()).collect(),
        );
        // The run foretold by its repeats on other batches, against the mean of the runs.
        let (told, truth): (Vec<f64>, Vec<f64>) =
            repeated.iter().filter(|one| !one.others.is_empty()).map(|one| (mean(&one.others), one.original)).unzip();
        if truth.len() > 4 {
            let Worth { explained, interval: [low, high], chance, .. } = worth(&told, &truth, mean(&truth));
            println!(
                "  the run told by its repeats on other batches: R² {explained:.2} [{low:.2}, {high:.2}], chance {chance:.2}"
            );
        }
        let every = |one: &Repeated| [&[one.original][..], &one.others, one.own.as_slice()].concat();
        show("all", repeated.iter().map(every).filter(|group| group.len() > 1).collect());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Groups of two with a spread of 1 within and 2 between: the share decided is 4 of 5.
    #[test]
    fn the_share_between_groups_comes_back() {
        let mut random = Random(9);
        let groups: Vec<Vec<f64>> = (0..4000)
            .map(|_| {
                let drawn: Vec<f64> = random.normals(3, 1.0).into_iter().map(f64::from).collect();
                vec![2.0 * drawn[0] + drawn[1], 2.0 * drawn[0] + drawn[2]]
            })
            .collect();
        let [within, between] = components(&groups);
        assert!((within - 1.0).abs() < 0.1 && (between - 4.0).abs() < 0.3, "{within} {between}");
        let (share, [low, high]) = share(&groups);
        assert!((share - 0.8).abs() < 0.02 && low < share && share < high);
    }
}
