//! Check the strict version of the compact descent criterion on a finite
//! prefix. The final state's loss is recomputed from the original checkpoint.
use super::{Amount, DEADLINE, field, history};
use crate::{Outcome, list};
use std::collections::VecDeque;
use std::path::Path;

/// A start with no observed decrease needs a horizon strictly larger
/// than its remaining observations. Its status then remains unknown.
fn delays(losses: &[Amount]) -> Vec<Option<usize>> {
    let mut result = vec![None; losses.len().saturating_sub(1)];
    let mut pending = Vec::new();
    for (finish, &loss) in losses.iter().enumerate() {
        while let Some(&start) = pending.last() {
            if losses[start] <= loss {
                break;
            }
            result[start] = Some(finish - start);
            pending.pop();
        }
        pending.push(finish);
    }
    result
}

fn required(waiting: &[Option<usize>]) -> usize {
    waiting.iter().enumerate().map(|(start, delay)| delay.unwrap_or(waiting.len() + 1 - start)).max().unwrap_or(1)
}

fn minima(losses: &[Amount], length: usize) -> Vec<Amount> {
    let mut candidates = VecDeque::new();
    let mut result = Vec::new();
    for (index, &loss) in losses.iter().enumerate() {
        while candidates.front().is_some_and(|&prior| index - prior >= length) {
            candidates.pop_front();
        }
        while candidates.back().is_some_and(|&prior| losses[prior] >= loss) {
            candidates.pop_back();
        }
        candidates.push_back(index);
        if index + 1 >= length {
            result.push(losses[candidates[0]]);
        }
    }
    result
}

#[derive(Debug)]
struct Windows {
    starts: usize,
    violations: usize,
    pairs: usize,
    failed: usize,
    minimum_gain: Option<(Amount, usize)>,
    affordable: Option<bool>,
}

fn measure(losses: &[Amount], offset: usize, length: usize, failures: usize) -> Outcome<Windows> {
    if length == 0 || length > losses.len() || offset > DEADLINE || losses.len() > DEADLINE + 1 - offset {
        return Err("expected a positive window within the recorded suffix".into());
    }
    let windows = minima(losses, length);
    let starts = losses.len() - length;
    let violations = (0..starts).filter(|&index| windows[index + 1] >= losses[index]).count();
    let pairs = windows.len().saturating_sub(length);
    let mut failed = 0;
    let mut minimum_gain: Option<(Amount, usize)> = None;
    for start in 0..pairs {
        let current = windows[start];
        let next = windows[start + length];
        if violations == 0 && current <= next {
            return Err("strict progress did not decrease adjacent window minima".into());
        }
        // Only pre-hit states have an individually logged failure witness.
        if offset + start + length - 1 < failures {
            failed += 1;
            if violations == 0 {
                let gain = current.minus(next)?;
                if minimum_gain.is_none_or(|(best, _)| gain < best) {
                    minimum_gain = Some((gain, offset + start));
                }
            }
        }
    }
    let count = (DEADLINE + 1 - offset) / length;
    let affordable = match minimum_gain {
        Some((gain, _)) => Some(gain.times(count)? > windows[0]),
        None => None,
    };
    Ok(Windows { starts, violations, pairs, failed, minimum_gain, affordable })
}

pub(in crate::smoothness) fn report(directory: &Path, arguments: &[String]) -> Outcome {
    let offset = list::<usize>(arguments, "start_epoch", "0")[0];
    let requested = list::<usize>(arguments, "window", "0")[0];
    let seeds = crate::comparison::selected_seeds(arguments, directory)?;
    println!(concat!(
        "seed,terminal_epoch,first_solution,start_epoch,longest_resolved_wait,unresolved_starts,first_unresolved,",
        "minimum_window,window,complete_starts,violations,consecutive_window_pairs,failed_pairs,",
        "minimum_gain,minimum_gain_start,compatible_budget"
    ));
    for seed in seeds {
        let data = history::read(&directory.join(format!("seed-{seed}")), seed)?;
        let terminal = data.points.len() - 1;
        if offset >= terminal || data.points[offset..terminal].iter().any(|point| point.gradient_norm == 0.0) {
            return Err(format!("seed {seed} needs a nonempty suffix of nonstationary updates").into());
        }
        let first = (data.failed_epochs <= terminal).then_some(data.failed_epochs);
        let losses: Vec<_> = data.points[offset..].iter().map(|point| point.loss).collect();
        let waiting = delays(&losses);
        let unresolved = waiting.iter().filter(|delay| delay.is_none()).count();
        let missing = waiting.iter().position(Option::is_none).map(|index| index + offset);
        let longest = waiting.iter().flatten().copied().max().unwrap_or_default();
        let minimum = required(&waiting);
        let length = if requested == 0 { minimum } else { requested };
        let results = measure(&losses, offset, length, data.failed_epochs)?;
        if (length < minimum) != (results.violations > 0) {
            return Err("the stack and sliding minima disagree on strict progress".into());
        }
        println!(
            "{seed},{terminal},{},{offset},{longest},{unresolved},{},{minimum},{length},{},{},{},{},{},{},{}",
            field(first),
            field(missing),
            results.starts,
            results.violations,
            results.pairs,
            results.failed,
            results.minimum_gain.map(|(gain, _)| gain.approximate().to_string()).unwrap_or_default(),
            field(results.minimum_gain.map(|(_, start)| start)),
            results.affordable.map(|value| value.to_string()).unwrap_or_default()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn observations(sequence: &[usize]) -> Vec<Amount> {
        sequence.iter().map(|&loss| Amount::loss(loss as f64).unwrap()).collect()
    }

    #[test]
    fn first_improvement_and_all_sliding_minima_match_direct_search() {
        for size in 2..=8 {
            for mut encoding in 0..3_usize.pow(size) {
                let sequence: Vec<_> = (0..size)
                    .map(|_| {
                        let loss = encoding % 3;
                        encoding /= 3;
                        loss
                    })
                    .collect();
                let losses = observations(&sequence);
                let count = losses.len();
                let waiting = delays(&losses);
                let expected: Vec<_> = (0..count - 1)
                    .map(|start| {
                        (start + 1..count).find(|&finish| losses[finish] < losses[start]).map(|finish| finish - start)
                    })
                    .collect();
                assert_eq!(waiting, expected);
                for length in 1..=count {
                    let direct: Vec<_> = losses.windows(length).map(|window| *window.iter().min().unwrap()).collect();
                    assert_eq!(minima(&losses, length), direct);
                    let bad = (0..count - length).filter(|&start| direct[start + 1] >= losses[start]).count();
                    let results = measure(&losses, 0, length, count).unwrap();
                    assert_eq!(results.violations, bad);
                    assert_eq!(length < required(&waiting), bad > 0);
                    assert_eq!(results.pairs, count.saturating_sub(2 * length - 1));
                }
            }
        }
    }

    #[test]
    fn equality_does_not_improve_and_post_hit_margins_are_unknown() {
        let losses = observations(&[8, 8, 6, 5, 4, 3, 2]);
        assert_eq!(required(&delays(&losses)), 2);
        assert_eq!(measure(&losses, 20, 1, 23).unwrap().violations, 1);
        let windows = measure(&losses, 20, 2, 23).unwrap();
        assert_eq!((windows.pairs, windows.failed), (4, 2));
        assert_eq!(windows.minimum_gain, Some((Amount::loss(2.0).unwrap(), 21)));
        assert_eq!(windows.affordable, Some(true));
        assert_eq!(measure(&losses, 20, 2, 21).unwrap().minimum_gain, None);
        let unresolved = observations(&[1, 2, 1]);
        let length = required(&delays(&unresolved));
        assert_eq!(length, 3);
        assert_eq!(measure(&unresolved, 0, length, 3).unwrap().starts, 0);
    }
}
