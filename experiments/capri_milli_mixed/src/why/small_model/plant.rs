//! A product of the division planted by hand in a model that stands still: is there a size from which it grows and below which it does not?
//!
//! The product `u_i(a) v_i(b) T_i(c, q)` of one unit `i` can carry one character `χ` of `a / b`: `u` a wave in the logarithm of `a`, `v` one in that of `b`, and
//! `T` the same wave in the logarithm of `q − c`. The coordinate of each vector along its wave, over the root mean square of the vector's other
//! part, is what `trap.rs` calls `u`, `v` and `w`: of the size 1 by chance, and past `1 / G` for all three the equation runs away.

use super::network::Shape;
use crate::data::Random;
use std::f64::consts::TAU;

/// The three directions of one wave in one unit: the places of the weights and the direction, of length 1.
pub struct Wave {
    directions: [Vec<(usize, f64)>; 3],
}

/// The logarithm of every number of a prime to a base that reaches all of them; of 0 it is not used.
fn logarithms(prime: usize) -> Vec<usize> {
    let powers = |base: usize| -> Vec<usize> {
        std::iter::successors(Some(1), |power| Some(power * base % prime)).take(prime - 1).collect()
    };
    let reaches = |base: &usize| {
        let mut seen = vec![false; prime];
        powers(*base).into_iter().for_each(|power| seen[power] = true);
        seen[1..].iter().all(|&there| there)
    };
    let base = (2..prime).find(reaches).unwrap_or(1);
    let mut logarithms = vec![0; prime];
    powers(base).into_iter().enumerate().for_each(|(exponent, power)| logarithms[power] = exponent);
    logarithms
}

impl Wave {
    /// `count` waves in units one after another from one that the seed draws, each with a character and phases of its own.
    pub fn several(shape: &Shape, seed: u64, sham: bool, count: usize) -> Vec<Self> {
        (0..count).map(|place| Self::new(shape, seed, sham, place)).collect()
    }

    /// The wave `place` of [`Wave::several`], its unit, character and phases drawn by the seed. With `sham` the table's part is another character, just as large and as smooth, which the
    /// loss does not push.
    fn new(shape: &Shape, seed: u64, sham: bool, place: usize) -> Self {
        let Shape { prime, division, .. } = *shape;
        let first = Random(seed ^ 0x736d616c6c000005).below(division);
        let mut random = Random(seed ^ 0x736d616c6c000005 ^ (place as u64) << 48);
        random.below(division);
        let (unit, waves) = ((first + place) % division, (prime - 1) / 2 - 1);
        let wave = 1 + random.below(waves);
        let (above, below) = (TAU * random.unit(), TAU * random.unit());
        let of_table = if sham { 1 + wave % waves } else { wave };
        let logarithms = logarithms(prime);
        let value = |wave: usize, number: usize, phase: f64| {
            (TAU * (wave * logarithms[number] % (prime - 1)) as f64 / (prime - 1) as f64 + phase).cos()
        };
        let ranges = shape.ranges();
        let vector = |group: usize, phase: f64| -> Vec<(usize, f64)> {
            (1..prime)
                .map(|number| (ranges[group].start + number * division + unit, value(wave, number, phase)))
                .collect()
        };
        let cells = (0..prime).flat_map(|c| (1..prime).map(move |x| (c, x)));
        let start = ranges[2].start + unit * prime * prime;
        let table = cells.map(|(c, x)| (start + c * prime + (c + x) % prime, value(of_table, x, above - below)));
        let mut directions = [vector(0, above), vector(1, below), table.collect()];
        for direction in &mut directions {
            let length = direction.iter().map(|(_, value)| value * value).sum::<f64>().sqrt();
            direction.iter_mut().for_each(|(_, value)| *value /= length);
        }
        Self { directions }
    }

    /// The coordinate of each vector along the wave, and the root mean square of the rest of it.
    fn parts(&self, weights: &[f64]) -> [[f64; 2]; 3] {
        [0, 1, 2].map(|vector| {
            let direction = &self.directions[vector];
            let along: f64 = direction.iter().map(|&(place, value)| weights[place] * value).sum();
            let whole: f64 = direction.iter().map(|&(place, _)| weights[place] * weights[place]).sum();
            [along, ((whole - along * along).max(0.0) / (direction.len() - 1) as f64).sqrt()]
        })
    }

    /// `u`, `v` and `w`.
    pub fn sizes(&self, weights: &[f64]) -> [f64; 3] {
        self.parts(weights).map(|[along, rest]| along / rest)
    }

    /// Makes all three `size`.
    pub fn put(&self, weights: &mut [f64], size: f64) {
        for (direction, [along, rest]) in self.directions.iter().zip(self.parts(weights)) {
            direction.iter().for_each(|&(place, value)| weights[place] += (size * rest - along) * value);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::network::{Loss, Start, backward, forward, slope};
    use super::super::task::Task;
    use super::*;

    /// What is put in is read, nothing else moves, and in a model that is 0 but for the wave the loss pushes the wave and not the sham.
    #[test]
    fn a_planted_wave_is_read_and_pushed() {
        let shape = Shape { prime: 13, division: 4, clock: 0, table: true };
        let task = Task::new(13, false, 0, 1.0, 1);
        let first = shape.initial(Start { division: 0.7, table: 0.7, clock: 0.7 }, 1);
        for (sham, pushed) in [(false, true), (true, false)] {
            let wave = Wave::new(&shape, 5, sham, 0);
            let mut weights = first.clone();
            wave.put(&mut weights, 3.0);
            assert!(wave.sizes(&weights).iter().all(|size| (size - 3.0).abs() < 1e-9));
            let moved = weights.iter().zip(&first).filter(|(after, before)| after != before).count();
            assert!(moved <= 12 + 12 + 13 * 12);
            let mut alone = vec![0.0; weights.len()];
            wave.directions.iter().flatten().for_each(|&(place, value)| alone[place] = 0.01 * value);
            let mut pass = forward(&shape, &task, &alone);
            let mut scores = std::mem::take(&mut pass.scores);
            let counts = vec![1.0 / task.trained.len() as f64; task.part.len()];
            slope(Loss::Cross, &task, &mut scores, &counts);
            let gradient = backward(&shape, &task, &alone, &pass, &scores);
            let push: f64 = -wave.directions[2].iter().map(|&(place, value)| gradient[place] * value).sum::<f64>();
            let length = gradient[shape.ranges()[2].clone()].iter().map(|push| push * push).sum::<f64>().sqrt();
            assert_eq!(push > 0.5 * length, pushed, "{push} of {length}");
            assert!(pushed || push.abs() < 1e-9 * length.max(1e-12) + 1e-12, "{push} of {length}");
        }
    }
}
