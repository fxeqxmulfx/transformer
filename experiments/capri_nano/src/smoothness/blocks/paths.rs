//! A block from start to finish is admissible exactly when the loss plus
//! accumulated gradient cost at finish is no larger than at start.
use super::amount::Amount;
use std::collections::VecDeque;

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Delays {
    pub(super) longest: usize,
    pub(super) missing: usize,
    pub(super) first_missing: Option<usize>,
}

/// Keep starts that have seen no admissible finish. Their values are strictly
/// increasing. Each newly resolved start sees its earliest possible finish.
pub(super) fn delays(values: &[Amount]) -> Delays {
    let mut waiting = Vec::new();
    let mut longest = 0;
    for (finish, &value) in values.iter().enumerate() {
        while let Some(&start) = waiting.last() {
            if values[start] < value {
                break;
            }
            longest = longest.max(finish - start);
            waiting.pop();
        }
        waiting.push(finish);
    }
    waiting.pop(); // The terminal state has no outgoing update.
    Delays { longest, missing: waiting.len(), first_missing: waiting.first().copied() }
}

/// The queue represents reachable predecessors within the allowed delay.
/// A later, higher value can replace an earlier, lower value for every future
/// jump. Its expiration is later and its admissible successors include all
/// of the earlier value's successors.
fn boundaries(values: &[Amount], limit: usize) -> Option<Vec<usize>> {
    let terminal = values.len().checked_sub(1)?;
    let mut previous = vec![None; values.len()];
    let mut candidates = VecDeque::from([0]);
    for finish in 1..=terminal {
        while candidates.front().is_some_and(|&start| finish - start > limit) {
            candidates.pop_front();
        }
        let &start = candidates.front()?;
        if values[start] < values[finish] {
            continue;
        }
        previous[finish] = Some(start);
        while candidates.back().is_some_and(|&earlier| values[earlier] <= values[finish]) {
            candidates.pop_back();
        }
        candidates.push_back(finish);
    }
    let mut path = vec![terminal];
    let mut current = terminal;
    while current != 0 {
        current = previous[current]?;
        path.push(current);
    }
    path.reverse();
    Some(path)
}

pub(super) fn shortest_limit(values: &[Amount]) -> Option<Vec<usize>> {
    let mut lower = 0;
    let mut upper = values.len().checked_sub(1)?;
    if values[upper] > values[0] {
        return None;
    }
    while lower < upper {
        let middle = lower + (upper - lower) / 2;
        if boundaries(values, middle).is_some() {
            upper = middle;
        } else {
            lower = middle + 1;
        }
    }
    boundaries(values, upper)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compare_all_ternary_paths_through_eight_states_with_direct_search() {
        for length in 1..=8 {
            for mut encoding in 0..3_usize.pow(length as u32) {
                let values: Vec<_> = (0..length)
                    .map(|_| {
                        let value = Amount::loss((encoding % 3) as f64).unwrap();
                        encoding /= 3;
                        value
                    })
                    .collect();
                let mut best = vec![usize::MAX; length];
                best[0] = 0;
                let mut expected = Delays { longest: 0, missing: 0, first_missing: None };
                for start in 0..length - 1 {
                    let mut first = None;
                    for finish in start + 1..length {
                        if values[finish] <= values[start] {
                            best[finish] = best[finish].min(best[start].max(finish - start));
                            first.get_or_insert(finish);
                        }
                    }
                    if let Some(finish) = first {
                        expected.longest = expected.longest.max(finish - start);
                    } else {
                        expected.missing += 1;
                        expected.first_missing.get_or_insert(start);
                    }
                }
                assert_eq!(delays(&values), expected);
                let path = shortest_limit(&values);
                let expected_limit = best[length - 1];
                assert_eq!(path.is_none(), expected_limit == usize::MAX);
                if let Some(path) = path {
                    assert_eq!(path.first(), Some(&0));
                    assert_eq!(path.last(), Some(&(length - 1)));
                    assert!(path.windows(2).all(|pair| pair[0] < pair[1] && values[pair[1]] <= values[pair[0]]));
                    assert_eq!(path.windows(2).map(|pair| pair[1] - pair[0]).max().unwrap_or(0), expected_limit);
                }
            }
        }
    }
}
