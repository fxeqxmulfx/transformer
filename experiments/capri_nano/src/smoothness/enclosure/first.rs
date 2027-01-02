//! Measure the error made at initialization and after the first update.
//! The interval step starts at the real seeded weights.
use super::{Interval, Network, SCALE, Task, initial};

#[derive(Debug, Default, PartialEq)]
struct Distance {
    lower: i128,
    upper: i128,
    nearest: usize,
}

fn measure(real: &[Interval], machine: &[f64]) -> Distance {
    assert_eq!(real.len(), machine.len());
    let mut distance = Distance::default();
    for (&enclosed, &value) in real.iter().zip(machine) {
        let current = Interval::binary(value);
        let difference = enclosed - current;
        distance.lower = distance.lower.max(difference.lower()).max(-difference.upper());
        distance.upper = distance.upper.max(difference.upper()).max(-difference.lower());
        let below = Interval::binary(value.next_down());
        let above = Interval::binary(value.next_up());
        // Strict containment in the rounding cell avoids all halfway cases.
        if below.upper() + current.upper() < 2 * enclosed.lower()
            && 2 * enclosed.upper() < current.lower() + above.lower()
        {
            distance.nearest += 1;
        }
    }
    distance
}

fn midpoint(enclosed: Interval) -> f64 {
    (enclosed.lower() + enclosed.upper()) as f64 / (2 * SCALE) as f64
}

pub(in crate::smoothness) fn first_step(seed: u32, initial: &[f64], first: &[f64]) -> Vec<f64> {
    let real = initial::weights(seed);
    let evaluation = Network::new(&real).training(&Task::Addition.split(seed).0);
    let next: Vec<_> = real.iter().zip(evaluation.gradient).map(|(&value, gradient)| value - gradient).collect();
    let rounded: Vec<_> = next.iter().copied().map(midpoint).collect();
    for (state, distance) in
        [("initial", measure(&real, initial)), ("first", measure(&next, first)), ("midpoint", measure(&next, &rounded))]
    {
        eprintln!(
            "seed={seed} state={state} scale={SCALE} lower={} upper={} certified_nearest={}",
            distance.lower, distance.upper, distance.nearest
        );
    }
    rounded
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maximum_absolute_error_uses_both_sides_and_all_coordinates() {
        let enclosed = [Interval::new(2, 7), Interval::new(-10, -1), Interval::new(-11, -8), Interval::new(-30, 30)];
        assert_eq!(measure(&enclosed, &[0.0; 4]), Distance { lower: 8, upper: 30, nearest: 0 });
    }

    #[test]
    fn asymmetric_rounding_cells_and_ambiguous_midpoints() {
        for value in [1.0, -1.0, 0.125, -0.125, 1.75, -1.75] {
            let center = Interval::binary(value);
            let lower = Interval::binary(value.next_down());
            let upper = Interval::binary(value.next_up());
            let left = (center + lower).divide(2);
            let right = (center + upper).divide(2);
            assert_eq!(measure(&[center], &[value]).nearest, 1);
            let interior = Interval::new(left.upper() + 1, right.lower() - 1);
            assert_eq!(measure(&[interior], &[value]).nearest, 1);
            assert_eq!(measure(&[left, right], &[value, value]).nearest, 0);
            assert_eq!(midpoint(center), value);
        }
    }
}
