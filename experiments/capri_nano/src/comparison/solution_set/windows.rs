//! Overlapping windows. The slope difference on a chord is the
//! second derivative of uniform line smoothing at its midpoint.
use std::collections::VecDeque;

pub(super) struct Point {
    pub(super) weights: Vec<f64>,
    pub(super) gradient: Vec<f64>,
    pub(super) loss: f64,
    pub(super) anchor: f64,
    pub(super) training: f64,
    pub(super) held: f64,
    pub(super) closure: f64,
    pub(super) basis: f64,
}

#[derive(Default)]
struct Comparison {
    windows: usize,
    negative: usize,
    minimum_curvature: Option<(f64, usize)>,
    forward_violations: usize,
    backward_violations: usize,
    loss_rises: usize,
    anchor_rises: usize,
    distance_rises: usize,
    held_rises: usize,
    closure_rises: usize,
    basis_declines: usize,
    active: usize,
    last_rise: Option<usize>,
}

impl Comparison {
    fn record(&mut self, start: usize, before: &Point, after: &Point) {
        let mut length = 0.0;
        let mut first = 0.0;
        let mut last = 0.0;
        let mut difference = 0.0;
        for index in 0..before.weights.len() {
            let motion = after.weights[index] - before.weights[index];
            length += motion * motion;
            first += before.gradient[index] * motion;
            last += after.gradient[index] * motion;
            difference += (after.gradient[index] - before.gradient[index]) * motion;
        }
        self.windows += 1;
        if length > 0.0 {
            let curvature = difference / length;
            self.negative += usize::from(curvature < 0.0);
            if self.minimum_curvature.is_none_or(|(previous, _)| curvature < previous) {
                self.minimum_curvature = Some((curvature, start));
            }
        }
        self.forward_violations += usize::from(after.loss - before.loss < first);
        self.backward_violations += usize::from(after.loss - before.loss > last);
        self.loss_rises += usize::from(after.loss > before.loss);
        self.anchor_rises += usize::from(after.anchor > before.anchor);
        self.held_rises += usize::from(after.held > before.held);
        self.closure_rises += usize::from(after.closure > before.closure);
        self.basis_declines += usize::from(after.basis < before.basis);
        if before.training + before.held > 0.0 {
            self.active += 1;
        }
        if after.training + after.held > before.training + before.held {
            self.distance_rises += 1;
            self.last_rise = Some(start);
        }
    }

    fn show(&self, seed: u32, phase: &str, width: usize) {
        if self.windows == 0 {
            return;
        }
        let minimum =
            self.minimum_curvature.map_or_else(|| ",".to_owned(), |(value, index)| format!("{value},{index}"));
        let last = self.last_rise.map(|index| index.to_string()).unwrap_or_default();
        eprintln!(
            "{seed},{phase},{width},{},{},{minimum},{},{},{},{},{},{},{},{},{},{last}",
            self.windows,
            self.negative,
            self.forward_violations,
            self.backward_violations,
            self.loss_rises,
            self.anchor_rises,
            self.active,
            self.distance_rises,
            self.held_rises,
            self.closure_rises,
            self.basis_declines
        );
    }
}

pub(super) const HEADER: &str = concat!(
    "seed,phase,width,windows,negative_curvature,minimum_curvature,minimum_start,",
    "forward_violations,backward_violations,loss_rises,anchor_rises,active_starts,",
    "distance_rises,held_rises,closure_rises,basis_declines,last_distance_rise"
);

pub(super) struct Windows {
    comparisons: Vec<(usize, [Comparison; 3])>,
    maximum: usize,
    history: VecDeque<Point>,
    first: Option<usize>,
}

impl Windows {
    pub(super) fn new(widths: &[usize], first: Option<usize>) -> Self {
        let maximum = widths.iter().copied().max().unwrap_or_default();
        let comparisons = widths.iter().map(|&width| (width, Default::default())).collect();
        Self { comparisons, maximum, history: VecDeque::new(), first }
    }

    pub(super) fn record(&mut self, epoch: usize, point: Point) {
        let count = self.history.len();
        for (width, phases) in &mut self.comparisons {
            if *width <= count {
                let start = epoch - *width;
                let phase = match self.first {
                    Some(first) if start >= first => 2,
                    Some(first) if epoch > first => 1,
                    _ => 0,
                };
                phases[phase].record(start, &self.history[count - *width], &point);
            }
        }
        self.history.push_back(point);
        if self.history.len() > self.maximum {
            self.history.pop_front();
        }
    }

    pub(super) fn report(&self, seed: u32) {
        for (width, comparisons) in &self.comparisons {
            for (statistics, name) in comparisons.iter().zip(["approach", "crossing", "continuation"]) {
                statistics.show(seed, name, *width);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quadratic(value: f64) -> Point {
        Point {
            weights: vec![value],
            gradient: vec![2.0 * value],
            loss: value.powi(2),
            anchor: value.powi(2),
            training: 0.0,
            held: (value.abs() - 0.5).max(0.0).powi(2),
            closure: 0.0,
            basis: 1.0,
        }
    }

    #[test]
    fn every_overlapping_chord_is_assigned_to_one_phase() {
        let mut windows = Windows::new(&[1, 3], Some(3));
        for epoch in 0..=8 {
            windows.record(epoch, quadratic(4.0 - epoch as f64));
        }
        for ((_, comparisons), expected) in windows.comparisons.iter().zip([[3, 0, 5], [1, 2, 3]]) {
            for (comparison, count) in comparisons.iter().zip(expected) {
                assert_eq!(comparison.windows, count);
                assert_eq!(comparison.negative, 0);
                assert_eq!(comparison.forward_violations + comparison.backward_violations, 0);
                if count > 0 {
                    assert_eq!(comparison.minimum_curvature.unwrap().0, 2.0);
                }
            }
        }
        assert_eq!(windows.comparisons[0].1[2].distance_rises, 4);
    }

    #[test]
    fn the_secant_detects_a_negative_second_derivative_of_the_average() {
        let mut first = quadratic(1.0);
        let mut last = quadratic(2.0);
        first.gradient[0] *= -1.0;
        last.gradient[0] *= -1.0;
        first.loss *= -1.0;
        last.loss *= -1.0;
        let mut comparison = Comparison::default();
        comparison.record(7, &first, &last);
        assert_eq!(comparison.minimum_curvature, Some((-2.0, 7)));
        assert_eq!(comparison.negative, 1);
        assert_eq!(comparison.forward_violations + comparison.backward_violations, 2);
    }
}
