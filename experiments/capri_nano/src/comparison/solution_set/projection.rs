//! Euclidean distance to every correct score table, with an optional
//! common margin. Rows are independent. A tie lies on the zero-margin
//! boundary and still counts as a classification failure.
use crate::Outcome;
use crate::data::{P, Row};
use crate::model::Q;

fn squared_distance(ordered: &[f64], margin: f64) -> f64 {
    let mut raise = 0.0;
    let mut count = 0;
    // Raise the answer by the total amount by which rivals are clipped.
    // Adding the next active constraint raises the common cutoff.
    for &advantage in ordered {
        let violation = advantage + margin;
        if violation <= raise {
            break;
        }
        count += 1;
        raise += (violation - raise) / (count + 1) as f64;
    }
    raise * raise + ordered[..count].iter().map(|value| (value + margin - raise).powi(2)).sum::<f64>()
}

pub(super) struct Split {
    pub(super) failures: usize,
    pub(super) active: usize,
    pub(super) minimum: f64,
    pub(super) closure: f64,
    pub(super) robust: f64,
}

impl Split {
    pub(super) fn new() -> Self {
        Self { failures: 0, active: 0, minimum: f64::INFINITY, closure: 0.0, robust: 0.0 }
    }

    pub(super) fn observe(&mut self, rows: &[Row], scores: &[f64], margin: f64) -> Outcome {
        if scores.len() < Q * rows.len() {
            return Err("missing scores in distance calculation".into());
        }
        let mut offsets = [0.0; P - 1];
        for (row, logits) in rows.iter().zip(scores.as_chunks::<Q>().0) {
            let answer = row[2] as usize;
            let correct = logits[answer];
            let mut maximum = f64::NEG_INFINITY;
            let mut length = 0;
            for (class, &score) in logits[..P].iter().enumerate() {
                if !score.is_finite() {
                    return Err("nonfinite score in distance calculation".into());
                }
                if class == answer {
                    continue;
                }
                let advantage = score - correct;
                maximum = maximum.max(advantage);
                if advantage + margin > 0.0 {
                    offsets[length] = advantage;
                    length += 1;
                }
            }
            self.failures += usize::from(maximum >= 0.0);
            self.minimum = self.minimum.min(-maximum);
            if length == 0 {
                continue;
            }
            self.active += 1;
            let active = &mut offsets[..length];
            active.sort_unstable_by(|left, right| right.total_cmp(left));
            let distance = squared_distance(active, margin);
            let violation = maximum + margin;
            // The nearest single halfspace is a lower bound. Raising
            // only the answer by the worst violation gives an upper one.
            if !(distance >= (0.5 - 1e-11) * violation.powi(2) && distance <= (1.0 + 1e-11) * violation.powi(2)) {
                return Err("inconsistent projection distance".into());
            }
            self.closure += squared_distance(active, 0.0);
            self.robust += distance;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simultaneous_rivals_share_the_cost_of_raising_the_answer() {
        assert_eq!(squared_distance(&[4.0, 1.0], 0.0), 8.0);
        assert_eq!(squared_distance(&[3.0, 3.0], 0.0), 6.0);
        assert_eq!(squared_distance(&[-0.25], 0.5), 0.03125);
        assert_eq!(squared_distance(&[-0.5], 0.5), 0.0);
        assert_eq!(squared_distance(&[], 1.0), 0.0);
    }

    #[test]
    fn a_tie_has_zero_distance_to_the_closure_but_costs_half_the_squared_margin() -> Outcome {
        let mut split = Split::new();
        let mut scores = [-10.0; Q];
        scores[0] = 5.0;
        scores[56] = 5.0;
        scores[P] = 99.0;
        split.observe(&[[21, 35, 56]], &scores, 1.0)?;
        assert_eq!(split.failures, 1);
        assert_eq!(split.closure, 0.0);
        assert_eq!(split.robust, 0.5);
        assert_eq!(split.minimum, 0.0);
        Ok(())
    }

    #[test]
    fn compare_with_a_dense_search_over_the_answer_height() {
        for margin in [0.0, 0.3, 1.0] {
            let offsets = [2.7, 2.6, 2.05, 2.01, 0.3, -0.25];
            let objective = |height: f64| {
                height.powi(2) + offsets.iter().map(|value| (value + margin - height).max(0.0).powi(2)).sum::<f64>()
            };
            let grid = (0..=40000).map(|index| objective(index as f64 / 10000.0)).fold(f64::INFINITY, f64::min);
            let distance = squared_distance(&offsets, margin);
            assert!(distance <= grid + 1e-13 && grid < distance + 2e-8);
        }
    }
}
