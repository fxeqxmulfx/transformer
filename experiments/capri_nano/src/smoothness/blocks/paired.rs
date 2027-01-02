//! Exact arithmetic on the recorded binary64 losses and gradient norms.
//! The energy uses three states. A history ending at epoch n therefore
//! has only n - 2 available energy differences.
use super::{Amount, Point, field, history, paths};
use crate::Outcome;
use std::path::Path;

#[derive(Debug, Default)]
struct Checks {
    increases: usize,
    paid_increases: usize,
    paid_failures: usize,
    direct_start: usize,
    surplus_start: usize,
    plain_start: usize,
    suffix_increases: usize,
    paired_limit: Option<usize>,
    plain_limit: Option<usize>,
}

fn shift(points: &[Point]) -> Outcome<Amount> {
    let mut largest = Amount::default();
    for point in points {
        largest = largest.max(point.cost(1)?.times(3)?);
    }
    Ok(largest)
}

/// Add the same constant to each energy to keep all values nonnegative.
fn energy(window: &[Point], offset: Amount) -> Outcome<Amount> {
    let correction = offset.minus(window[1].cost(1)?.times(3)?)?;
    window[0].loss.plus(window[1].loss.plus(window[2].loss)?.times(4)?)?.plus(correction)
}

fn block_limit(values: &[Amount]) -> Outcome<Option<usize>> {
    let Some(path) = paths::shortest_limit(values) else {
        return Ok(None);
    };
    if path.first() != Some(&0) || path.last().copied() != values.len().checked_sub(1) {
        return Err("incomplete paired energy path".into());
    }
    let mut limit = 0;
    for pair in path.windows(2) {
        if pair[0] >= pair[1] || values[pair[0]] < values[pair[1]] {
            return Err("invalid paired energy path".into());
        }
        limit = limit.max(pair[1] - pair[0]);
    }
    Ok(Some(limit))
}

fn check(points: &[Point]) -> Outcome<Checks> {
    if points.len() < 4 {
        return Err("need at least three updates for paired chords".into());
    }
    let mut result = Checks::default();
    let offset = shift(points)?;
    let mut paired = Vec::with_capacity(points.len() - 2);
    let mut plain = Vec::with_capacity(points.len() - 2);
    let mut cumulative = Amount::default();
    for (epoch, window) in points.windows(3).enumerate() {
        paired.push(energy(window, offset)?.plus(cumulative)?);
        // On a constant trajectory each loss enters the energy nine
        // times in total. Use the same scale and horizon on raw loss.
        plain.push(window[0].loss.times(9)?.plus(cumulative)?);
        if epoch + 3 < points.len() {
            cumulative = cumulative.plus(window[0].cost(2)?)?;
        }
    }
    for (epoch, window) in points.windows(4).enumerate() {
        let before = paired[epoch];
        let after = paired[epoch + 1];
        let paid = before >= after;
        let increase = window[1].loss > window[0].loss;
        result.increases += usize::from(increase);
        result.paid_increases += usize::from(paid && increase);
        if !paid {
            result.paid_failures += 1;
            result.direct_start = epoch + 1;
        }
        // The exact slack is one eighth the squared norm of the first
        // gradient minus the sum of the next two. Bound it for every
        // choice of directions by three eighths of the sum of squares.
        let allowance = window[0].cost(3)?.plus(window[1].cost(3)?)?.plus(window[2].cost(3)?)?.times(3)?;
        if before < after.plus(allowance)? {
            result.surplus_start = epoch + 1;
        }
        if plain[epoch] < plain[epoch + 1] {
            result.plain_start = epoch + 1;
        }
    }
    result.suffix_increases =
        points.windows(4).skip(result.direct_start).filter(|window| window[0].loss < window[1].loss).count();
    result.paired_limit = block_limit(&paired)?;
    result.plain_limit = block_limit(&plain)?;
    Ok(result)
}

pub(super) fn report(directory: &Path, seeds: &[u32]) -> Outcome {
    println!(concat!(
        "seed,terminal_epoch,first_solution,comparisons,loss_increases,paid_increases,",
        "payment_failures,direct_start,remaining_comparisons,suffix_increases,surplus_start,",
        "plain_start,paired_block_limit,plain_block_limit"
    ));
    for &seed in seeds {
        let data = history::read(&directory.join(format!("seed-{seed}")), seed)?;
        let terminal = data.points.len() - 1;
        let first = (data.failed_epochs <= terminal).then_some(data.failed_epochs);
        let result = check(&data.points)?;
        let comparisons = terminal - 2;
        println!(
            "{seed},{terminal},{},{comparisons},{},{},{},{},{},{},{},{},{},{}",
            field(first),
            result.increases,
            result.paid_increases,
            result.paid_failures,
            result.direct_start,
            comparisons - result.direct_start,
            result.suffix_increases,
            result.surplus_start,
            result.plain_start,
            field(result.paired_limit),
            field(result.plain_limit)
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn history(entries: &[(f64, f64)]) -> Vec<Point> {
        entries.iter().map(|&(loss, norm)| Point::new(loss, norm).unwrap()).collect()
    }

    #[test]
    fn the_rising_loss_example_in_lean_meets_both_criteria() {
        let points = history(&[(1.0, 1.0), (4.0, 0.5), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)]);
        let result = check(&points).unwrap();
        assert_eq!((result.increases, result.paid_increases, result.suffix_increases), (1, 1, 1));
        assert_eq!((result.direct_start, result.surplus_start, result.plain_start), (0, 0, 1));
        assert_eq!((result.paired_limit, result.plain_limit), (Some(1), Some(2)));
    }

    #[test]
    fn a_two_cycle_pays_nothing_and_the_last_two_updates_are_excluded() {
        let points = history(&[(1.0, 2.0); 11]);
        let result = check(&points).unwrap();
        assert_eq!(result.paid_failures, 8);
        assert_eq!((result.direct_start, result.surplus_start), (8, 8));
        assert_eq!((result.paired_limit, result.plain_limit), (None, None));
        assert!(check(&points[..3]).is_err());
    }

    #[test]
    fn exact_equality_pays_and_one_binary_unit_can_change_the_answer() {
        let points = history(&[(1.0, 2.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)]);
        let equal = check(&points).unwrap();
        assert_eq!((equal.direct_start, equal.surplus_start), (0, 1));
        let mut smaller = points;
        smaller[0] = Point::new(1.0_f64.next_down(), 2.0).unwrap();
        assert_eq!(check(&smaller).unwrap().direct_start, 1);
    }
}
