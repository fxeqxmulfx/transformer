//! Translate the fourth moment alone into an interval for the error count.
//! Only the number of observed mistakes and the mask are needed in addition.
use super::{P, Row};
use crate::Outcome;
use crate::coverage::correlation::off_diagonal;
use std::fmt::{Display, Formatter};

/// Suppose the graph stays connected after any known number of erasures.
/// The best additive anchor disagrees with at most the average incident
/// count. Each of its wrong entries lies in (P - 1)² rectangles, at least
/// (P - 1)(P - count) of which have no other wrong entry.
fn from_violations(violations: usize, training_errors: usize, erasures: usize) -> Outcome<Option<(usize, usize)>> {
    let average = 4 * violations / (P * P);
    if average >= P || training_errors > erasures {
        return Ok(None);
    }
    let lower = violations.div_ceil((P - 1).pow(2));
    let upper = (lower..=average)
        .rev()
        .find(|&count| count * (P - 1) * (P - count) <= violations)
        .ok_or("impossible rectangle count for every anchor distance")?;
    if training_errors + upper > erasures {
        return Ok(None);
    }
    if training_errors > upper {
        return Err("more training errors than possible total errors".into());
    }
    Ok(Some((lower.max(training_errors), upper)))
}

pub(super) struct Evidence {
    minimum_degree: usize,
    squared: u64,
    bounds: Option<(usize, usize)>,
}

impl Evidence {
    pub(super) fn new(training: &[Row], training_errors: usize, violations: usize) -> Outcome<Self> {
        let mut rows = [0_u128; P];
        let mut degrees = [0_usize; P];
        for &[left, right, _] in training {
            rows[left as usize] |= 1 << right;
            degrees[right as usize] += 1;
        }
        let minimum_degree = rows.iter().map(|bits| bits.count_ones() as usize).chain(degrees).min().unwrap();
        let squared = off_diagonal(&rows);
        let bounds = if minimum_degree >= 16 && squared <= 1100_u64.pow(2) {
            from_violations(violations, training_errors, 15)?
        } else {
            None
        };
        Ok(Self { minimum_degree, squared, bounds })
    }

    /// After inference, check the independently computed minimum and all labels.
    pub(super) fn verify(&self, minimum: usize, actual: usize) -> Outcome {
        if let Some((lower, upper)) = self.bounds
            && (minimum != actual || !(lower..=upper).contains(&actual))
        {
            return Err("count inferred from violations disagrees with the error table".into());
        }
        Ok(())
    }
}

impl Display for Evidence {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{},{},", self.minimum_degree, self.squared)?;
        match self.bounds {
            Some((lower, upper)) => write!(formatter, "{lower},{upper}"),
            None => write!(formatter, ","),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::additive_spectrum::rectangles::estimate;
    use crate::data::Task;

    #[test]
    fn the_fourth_moment_alone_counts_the_three_terminal_errors() -> Outcome {
        let (training, _) = Task::Addition.split(839_559_434);
        let evidence = Evidence::new(&training, 0, 27_550)?;
        assert_eq!(evidence.bounds, Some((3, 3)));
        evidence.verify(3, 3)?;
        assert!(evidence.verify(4, 3).is_err());
        assert!(evidence.verify(4, 4).is_err());
        assert_eq!(from_violations(27_550, 13, 15)?, None);
        assert!(from_violations(27_550, 4, 15).is_err());
        assert_eq!(from_violations(119_139, 0, 15)?, Some((13, 15)));
        assert_eq!(from_violations(90_816, 0, 15)?, Some((10, 11)));
        assert!(from_violations(1, 0, 15).is_err());
        Ok(())
    }

    #[test]
    fn same_training_predictions_and_same_moment_can_hide_sixteen_or_eighty_one_errors() -> Outcome {
        let (training, held) = Task::Addition.split(1_094_238_549);
        let hidden: Vec<_> = held.iter().filter(|row| row[0] == 74).collect();
        assert_eq!(hidden.len(), 81);
        for count in [1, 3, 9, 10, 11, 15, 16, 81] {
            let mut winners: Vec<_> = (0..P * P).map(|index| (index / P + index % P) % P).collect();
            for &&[left, right, answer] in &hidden[..count] {
                winners[left as usize * P + right as usize] = (answer as usize + 1) % P;
            }
            let result = estimate::<P>(&winners, &training)?;
            assert_eq!(result.training_errors, 0);
            assert_eq!(result.violations, count * (P - 1) * (P - count));
            assert_eq!(result.accepted.unwrap().1, count);
            let evidence = Evidence::new(&training, 0, result.violations)?;
            assert_eq!(evidence.minimum_degree, 16);
            assert!(evidence.squared <= 1100_u64.pow(2));
            if count <= 15 {
                let (lower, upper) = evidence.bounds.unwrap();
                assert_eq!(upper, count);
                if count <= 10 {
                    assert_eq!(lower, count);
                }
            } else {
                assert_eq!(result.violations, 124_416);
                assert_eq!(result.minimum, 16);
                assert_eq!(evidence.bounds, None);
            }
            evidence.verify(result.minimum, count)?;
        }
        Ok(())
    }
}
