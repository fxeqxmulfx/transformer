//! Euclidean Lipschitz constant on the finite set of recorded iterates.
use super::*;

fn squared_distance(first: &[f64], second: &[f64]) -> f64 {
    first.iter().zip(second).map(|(left, right)| (left - right).powi(2)).sum()
}

fn slope(first: &State, second: &State) -> f64 {
    let movement = squared_distance(&first.weights, &second.weights);
    let change = squared_distance(&first.gradient, &second.gradient);
    if movement == 0.0 {
        assert_eq!(change, 0.0);
        return 0.0;
    }
    (change / movement).sqrt()
}

/// The gradient distance is at most the sum of norms. Any prefix of the
/// weight vector gives a lower bound on movement. Leave slack for rounding.
fn can_exceed(first: &State, second: &State, best: f64) -> bool {
    let bound = (first.norm + second.norm).powi(2) * (1.0 + 1e-10);
    let mut start = 0;
    let mut movement = 0.0;
    for end in [16, 128, 1024, first.weights.len()] {
        let end = end.min(first.weights.len());
        movement += squared_distance(&first.weights[start..end], &second.weights[start..end]);
        if best * best * movement > bound {
            return false;
        }
        start = end;
    }
    true
}

fn widest_slope(states: &[State], minimum_gap: usize) -> (usize, usize, f64) {
    let mut best = (0, minimum_gap, 0.0);
    for (left, first) in states.iter().enumerate() {
        for (right, second) in states.iter().enumerate().skip(left + minimum_gap) {
            if can_exceed(first, second, best.2) {
                let ratio = slope(first, second);
                if ratio > best.2 {
                    best = (left, right, ratio);
                }
            }
        }
    }
    best
}

pub(super) fn report(directory: &Path) -> Outcome {
    let mut trace = File::open(directory.join("trajectory.bin"))?;
    let states = (0..=EPOCHS).map(|epoch| read_state(&mut trace, epoch)).collect::<std::io::Result<Vec<_>>>()?;
    let mut adjacent = (0, 1, 0.0);
    let mut increases = 0;
    let mut above = 0;
    let mut maximum_increase = (0, 0.0);
    for (epoch, pair) in states.windows(2).enumerate() {
        let ratio = slope(&pair[0], &pair[1]);
        if ratio > adjacent.2 {
            adjacent = (epoch, epoch + 1, ratio);
        }
        above += usize::from(ratio > 2.0 / RATE);
        let increase = pair[1].loss - pair[0].loss;
        increases += usize::from(increase > 0.0);
        if increase > maximum_increase.1 {
            maximum_increase = (epoch, increase);
        }
    }
    let separated = widest_slope(&states, 2);
    let maximum = if adjacent.2 > separated.2 { adjacent } else { separated };
    println!("pairs={} maximum={maximum:?}", EPOCHS * (EPOCHS + 1) / 2);
    println!("adjacent={adjacent:?} nonadjacent={separated:?}");
    println!("above_threshold={above} loss_increases={increases} maximum_increase={maximum_increase:?}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nonadjacent_iterates_can_give_the_largest_ratio() {
        let states = [(0.0, 1.0), (10.0, 2.0), (0.5, -3.0), (18.0, 1.0)].map(|(weight, change): (f64, f64)| State {
            loss: 0.0,
            weights: vec![weight],
            gradient: vec![change],
            norm: change.abs(),
        });
        assert_eq!(widest_slope(&states, 1), (0, 2, 8.0));
    }
}
