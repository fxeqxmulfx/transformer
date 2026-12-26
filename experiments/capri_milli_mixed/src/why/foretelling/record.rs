//! The reports of a run, `train.log` of `recipe`, and the times read off them.

use crate::Result;
use std::path::Path;

/// The held-out accuracy that ends the standstill, and the accuracy on the hidden pairs that dates the switch.
pub const OUT: f64 = 0.04;
pub const SWITCHED: f64 = 0.5;

/// One report. The losses and the shares answered are of the triples trained on, of the other held-out ones and of the hidden
/// pairs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Report {
    pub update: usize,
    pub losses: [f64; 3],
    pub right: [f64; 3],
}

/// `  1500  train 4.5  seen 4.5 acc 0.02  held-out 4.5 acc 0.02  pairs 4.9 acc 0.01  1.1 s`, or `None` of any other line.
fn report(line: &str) -> Option<Report> {
    let words: Vec<&str> = line.split_whitespace().collect();
    let update = words.first()?.parse().ok()?;
    let of = |name: &str| -> Option<[f64; 2]> {
        let at = words.iter().position(|word| *word == name)?;
        Some([words.get(at + 1)?.parse().ok()?, words.get(at + 3)?.parse().ok()?])
    };
    let sets = [of("seen")?, of("held-out")?, of("pairs")?];
    Some(Report { update, losses: sets.map(|set| set[0]), right: sets.map(|set| set[1]) })
}

pub fn reports(dir: &Path) -> Result<Vec<Report>> {
    let log = std::fs::read_to_string(dir.join("train.log"))?;
    Ok(log.lines().filter_map(report).collect())
}

/// The first report with `share` or more of the set `set` right.
pub fn first(reports: &[Report], set: usize, share: f64) -> Option<usize> {
    reports.iter().find(|report| report.right[set] >= share).map(|report| report.update)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_report_is_read_and_a_header_is_not() {
        let line = "  1500  train 4.5624  seen 4.5626 acc 0.0220  held-out 4.5796 acc 0.0518  pairs 4.9986 acc 0.0030     1.1 s";
        let expected = Report { update: 1500, losses: [4.5626, 4.5796, 4.9986], right: [0.022, 0.0518, 0.003] };
        assert_eq!(report(line), Some(expected));
        assert_eq!(report("500 pairs (x, c) held out whole: their 48000 triples, reported as pairs"), None);
        assert_eq!(report("final  seen 0.1 acc 0.9  held-out 0.1 acc 0.9  pairs 0.1 acc 0.9"), None);
        assert_eq!(first(&[expected], 1, OUT), Some(1500));
        assert_eq!(first(&[expected], 2, SWITCHED), None);
    }
}
