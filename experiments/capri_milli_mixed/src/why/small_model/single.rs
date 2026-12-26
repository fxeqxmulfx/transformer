//! One unit alone under the slope of the loss as it stands, with no wave put in.
//!
//! A product `Σ first(i) second(j) third(k)` that is added to the scores is pushed, while it is small, by a table `pushes(i, j, k)` that does not
//! hang on it: minus the slope of the loss in what the unit is added to. So `first' = pushes · (second ⊗ third)`, and so on for the others, of degree 2 in the
//! unit whatever the table is, and [`super::reduced::time_of`] turns the time without decay into the time with it.

use super::network::add_product;

pub struct Single {
    /// `pushes(i, j, k)` at `(i · side + j) · side + k`.
    pub pushes: Vec<f64>,
    pub side: usize,
}

fn length(state: &[f64]) -> f64 {
    state.iter().map(|value| value * value).sum::<f64>().sqrt()
}

impl Single {
    fn velocity(&self, state: &[f64], decay: f64) -> Vec<f64> {
        let (side, cells) = (self.side, self.side * self.side);
        let (first, rest) = state.split_at(state.len() - 2 * side);
        let (second, third) = rest.split_at(side);
        let mut along = vec![0.0; state.len()];
        let mut mixed = vec![0.0; cells];
        add_product(&mut mixed, first, &self.pushes, first.len());
        let (of_first, of_rest) = along.split_at_mut(first.len());
        let (of_second, of_third) = of_rest.split_at_mut(side);
        for (j, row) in mixed.chunks_exact(side).enumerate() {
            of_second[j] = row.iter().zip(third).map(|(push, third)| push * third).sum();
            of_third.iter_mut().zip(row).for_each(|(sum, push)| *sum += push * second[j]);
        }
        let outer: Vec<f64> = second.iter().flat_map(|second| third.iter().map(move |third| second * third)).collect();
        for (along, row) in of_first.iter_mut().zip(self.pushes.chunks_exact(cells)) {
            *along = row.iter().zip(&outer).map(|(push, outer)| push * outer).sum();
        }
        along.iter_mut().zip(state).for_each(|(along, value)| *along -= decay * value);
        along
    }

    /// One Runge–Kutta step that changes the unit by about `part` of its length: the new unit and the time it took.
    fn step(&self, now: &[f64], decay: f64, part: f64) -> (Vec<f64>, f64) {
        let one = self.velocity(now, decay);
        let step = part * length(now) / length(&one).max(1e-300);
        let add = |by: f64, along: &[f64]| -> Vec<f64> {
            now.iter().zip(along).map(|(value, along)| value + by * along).collect()
        };
        let two = self.velocity(&add(step / 2.0, &one), decay);
        let three = self.velocity(&add(step / 2.0, &two), decay);
        let four = self.velocity(&add(step, &three), decay);
        let next = |i: usize| now[i] + step / 6.0 * (one[i] + 2.0 * two[i] + 2.0 * three[i] + four[i]);
        ((0..now.len()).map(next).collect(), step)
    }

    /// The time without decay at which the unit is infinite.
    pub fn wait(&self, unit: [&[f64]; 3]) -> f64 {
        let mut now = unit.concat();
        let (first, mut time) = (length(&now), 0.0);
        for _ in 0..100_000 {
            if length(&now) > 300.0 * first {
                // From here on the length grows by its square, and is infinite after one over its speed.
                return time + length(&now) / length(&self.velocity(&now, 0.0));
            }
            let (next, step) = self.step(&now, 0.0, 0.03);
            now = next;
            time += step;
        }
        f64::INFINITY
    }

    /// The time at which the unit is `factor` times as long as now, under the decay; infinite if it shrinks to a fifth first.
    pub fn growth(&self, unit: [&[f64]; 3], decay: f64, factor: f64) -> f64 {
        let mut now = unit.concat();
        let (first, mut time) = (length(&now), 0.0);
        for _ in 0..100_000 {
            let (next, step) = self.step(&now, decay, 0.01);
            let (before, after) = (length(&now), length(&next));
            if after >= factor * first {
                return time + step * (factor * first - before) / (after - before);
            }
            if after < 0.2 * first {
                return f64::INFINITY;
            }
            now = next;
            time += step;
        }
        f64::INFINITY
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::why::small_model::reduced::time_of;

    /// On the table with a 1 at `(0, 0, 0)` a unit of three equal numbers `r` there follows `r' = r² − decay · r`: infinite at `1 / r`, and with a decay `d`
    /// twice as large at `ln ((1 − d / (2 r)) / (1 − d / r)) / d`.
    #[test]
    fn a_unit_on_one_cell() {
        let single = Single { pushes: (0..12).map(|cell| if cell == 0 { 1.0 } else { 0.0 }).collect(), side: 2 };
        let unit: [&[f64]; 3] = [&[0.1, 0.0, 0.0], &[0.1, 0.0], &[0.1, 0.0]];
        assert!((single.wait(unit) - 10.0).abs() < 1e-3);
        let decay = 0.05;
        let known = ((1.0 - decay / 0.2) / (1.0 - decay / 0.1f64)).ln() / decay;
        assert!((single.growth(unit, decay, 2.0) - known).abs() < 1e-2, "{} {known}", single.growth(unit, decay, 2.0));
        assert_eq!(single.growth(unit, 0.11, 2.0), f64::INFINITY);
        // The whole wait under decay, by the closed form and by the growth to a thousand times.
        assert!((single.growth(unit, decay, 1000.0) / time_of(10.0, 1.0, decay) - 1.0).abs() < 2e-3);
    }
}
