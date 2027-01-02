//! Find a strict error throughout an absolute coordinate box. Candidate
//! selection can use floating point. Only integer endpoints decide success.
use super::interval::PRECISION;
use super::{Interval, Network, Row, SCALE};
use crate::Outcome;
use crate::comparison::witness;
use crate::model::{EPS, scalar::reference};
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

pub(in crate::smoothness) struct FailureBoxes {
    rows: BTreeSet<Row>,
    power: u32,
}

fn separation(reference: &[Interval], diagnostic: &[f64]) -> i128 {
    assert_eq!(reference.len(), diagnostic.len());
    reference
        .iter()
        .zip(diagnostic)
        .map(|(&value, &other)| {
            let difference = value - Interval::binary(other);
            difference.upper().max(-difference.lower())
        })
        .max()
        .unwrap()
}

fn candidates(weights: &[f64], rows: &BTreeSet<Row>) -> Vec<(f64, Row, usize)> {
    let mut ranked = Vec::new();
    for &row in rows {
        let scores = reference::<32>(weights, 4, row, EPS);
        let winner = (0..scores.len()).max_by(|&left, &right| scores[left].total_cmp(&scores[right])).unwrap();
        let gap = scores[winner] - scores[row[2] as usize];
        if gap > 0.0 {
            ranked.push((gap, row, winner));
        }
    }
    ranked.sort_by(|first, second| second.0.total_cmp(&first.0));
    ranked
}

impl FailureBoxes {
    pub(in crate::smoothness) const FIELDS: &'static str = concat!(
        ",box_power,left,right,answer,rival,advantage_lower_units,separation_upper_units,",
        "within_current_box"
    );

    pub(in crate::smoothness) fn load(directory: &Path, seed: u32, through: usize) -> Outcome<Self> {
        let failures = fs::read_to_string(directory.join(format!("v2-{seed}-failures.csv")))?;
        let mut rows = BTreeSet::new();
        let mut lines = failures.lines().skip(1);
        for epoch in 0..=through {
            let (row, _, _, _) = witness(lines.next().ok_or("missing failure before the horizon")?, epoch)?;
            rows.insert(row);
        }
        Ok(Self { rows, power: 18 })
    }

    pub(in crate::smoothness) fn check(&mut self, weights: &[f64], diagnostic: &[f64]) -> Outcome<String> {
        let choices = candidates(weights, &self.rows);
        if choices.is_empty() {
            return Err("no candidate supplied a strict scalar error".into());
        }
        let center: Vec<_> = weights.iter().copied().map(Interval::binary).collect();
        let distance = separation(&center, diagnostic);
        // Every previously certified box contains the box with this smaller
        // radius about the same center. No earlier check needs to be repeated.
        while self.power <= PRECISION {
            let radius = SCALE >> self.power;
            let enclosed: Vec<_> = center.iter().map(|&value| value.expand(radius)).collect();
            let model = Network::new(&enclosed);
            for &(_, row, rival) in &choices {
                let lower = model.rival_gap(row, rival).lower();
                if lower > 0 {
                    let [left, right, answer] = row;
                    return Ok(format!(
                        "{},{left},{right},{answer},{rival},{lower},{distance},{}",
                        self.power,
                        distance <= radius
                    ));
                }
            }
            self.power += 1;
        }
        Err("could not certify any strictly losing box".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{Task, initial_with_variance};
    use crate::smoothness::PARAMETERS;

    #[test]
    fn separation_is_an_outward_bound_even_below_the_grid() {
        let values = [Interval::point(1), Interval::binary(0.5)];
        assert_eq!(separation(&values, &[-f64::from_bits(1), 0.5]), 2);
        assert_eq!(separation(&values, &[0.0, 0.25]), SCALE / 4);
    }

    #[test]
    fn a_larger_power_keeps_a_certified_error_and_a_tie_is_inconclusive() {
        let weights = initial_with_variance(421, PARAMETERS, 1.0 / 32.0);
        let rows = Task::Addition.split(421).0[..8].iter().copied().collect();
        let mut boxes = FailureBoxes { rows, power: 18 };
        let result = boxes.check(&weights, &weights).unwrap();
        assert!(result.ends_with(",0,true"));
        let earlier = boxes.power;
        boxes.power += 1;
        let result = boxes.check(&weights, &vec![0.0; PARAMETERS]).unwrap();
        assert!(result.ends_with(",false"));
        assert_eq!(boxes.power, earlier + 1);
        assert!(boxes.check(&vec![0.0; PARAMETERS], &weights).is_err());
    }
}
