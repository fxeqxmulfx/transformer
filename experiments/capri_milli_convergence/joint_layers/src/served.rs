//! What the theorems on the excess of a first layer say of a network of this kind that was trained from a random start.
//!
//!     joint-layers served|served-real PRIME FIRST_WIDTH SECOND_WIDTH DECAY SIZE STEPS SEED...
//!
//! With `served-real` the start has real weights, and so has all that follows. The waves are those of which the scores have at least
//! half of what the labels have. The names are those of `src/Transformer/TwoBases/SelfFound/EndsServed*.lean`: the path size
//! of a unit of the first layer, its mean service of the waves, the excess of the layer, the blur of the waves, and the class
//! of characters that agree at all ratios of the waves.

use crate::frequency_shares;
use crate::matrix::Matrix;
use crate::network::{Residues, Weights, made};
use std::f64::consts::PI;

pub struct Reading {
    pub waves: usize,
    /// How many characters agree with one at all ratios of the waves, itself included.
    pub class: usize,
    pub blur: f64,
    pub excess: f64,
    pub real_excess: f64,
    pub units: Vec<Unit>,
}

/// A unit of the first layer.
pub struct Unit {
    pub path: f64,
    /// Its mean service of the waves.
    pub service: f64,
    /// What it holds of characters that agree with their conjugates.
    pub own: f64,
    /// The share of its denominators outside of the best class of characters.
    pub rest: f64,
    /// The same with the class of the conjugates.
    pub rest_of_pair: f64,
}

fn greatest_common_divisor(left: usize, right: usize) -> usize {
    if right == 0 { left } else { greatest_common_divisor(right, left % right) }
}

fn length(value: (f64, f64)) -> f64 {
    value.0.hypot(value.1)
}

fn times(first: (f64, f64), second: (f64, f64)) -> (f64, f64) {
    (first.0 * second.0 - first.1 * second.1, first.0 * second.1 + first.1 * second.0)
}

/// `∑ value * exp(-angle)`
fn turned(values: impl Iterator<Item = ((f64, f64), f64)>) -> (f64, f64) {
    values.fold((0.0, 0.0), |sum, ((real, imaginary), angle)| {
        let (sine, cosine) = angle.sin_cos();
        (sum.0 + real * cosine + imaginary * sine, sum.1 + imaginary * cosine - real * sine)
    })
}

pub fn read(residues: &Residues, weights: &Weights) -> Option<Reading> {
    let [numerators, denominators, writes, reads, summands, outs] = weights;
    let (prime, order) = (residues.prime, residues.prime - 1);
    let full = |turns: usize, period: usize| 2.0 * PI * (turns % period) as f64 / period as f64;
    // One row for each wave, by the logarithm of its frequency.
    let pulls = Matrix::from(order, reads.rows, |wave, unit| {
        let angle = |value: usize| full(residues.power[wave] * value, prime);
        let summand = turned((0..prime).map(|value| (summands.at(unit, value), angle(value))));
        let out = turned((0..prime).map(|value| (outs.at(unit, value), angle(prime - value))));
        let (real, imaginary) = times(summand, out);
        (real / prime as f64, imaginary / prime as f64)
    });
    let takes = pulls.times(&reads.times(&writes.turned(false)));
    let tables = made(numerators, denominators);
    let pairings = Matrix::from(order, numerators.rows, |wave, unit| {
        let angle = |quotient: usize| full(residues.power[wave] * residues.residue(quotient), prime);
        turned((0..prime).map(|quotient| (tables.at(unit, quotient), angle(quotient))))
    });
    let shares: Vec<f64> = (0..order)
        .map(|wave| {
            let sum = (0..numerators.rows).fold((0.0, 0.0), |sum: (f64, f64), unit| {
                let part = times(takes.at(wave, unit), pairings.at(wave, unit));
                (sum.0 + part.0, sum.1 + part.1)
            });
            length(sum)
        })
        .collect();
    let labels = (prime * order) as f64;
    let waves: Vec<usize> = (0..order).filter(|wave| shares[*wave] >= 0.5 * labels).collect();
    let (count, first) = (waves.len(), *waves.first()?);
    let class = waves.iter().fold(order, |divisor, wave| greatest_common_divisor(divisor, wave - first));
    let mean = |character: usize| {
        length(turned(waves.iter().map(|wave| ((1.0, 0.0), full(character * wave, order))))) / count as f64
    };
    let blur = (0..order).filter(|character| character * class % order != 0).map(mean).fold(0.0, f64::max);
    let period = order / class;
    let read_unit = |unit: usize| {
        let size = (numerators.row_square(unit) * denominators.row_square(unit)).sqrt();
        if size == 0.0 {
            return Unit { path: 0.0, service: 0.0, own: 0.0, rest: 1.0, rest_of_pair: 1.0 };
        }
        let square = |matrix: &Matrix| -> f64 { waves.iter().map(|wave| length(matrix.at(*wave, unit)).powi(2)).sum() };
        // `service_eq` turned around: what the unit holds of a character, from its pairings with all waves.
        let holding = |character: usize| {
            length(turned((0..order).map(|wave| (pairings.at(wave, unit), full(character * wave, order)))))
                / (order as f64 * (prime as f64).sqrt() * size)
        };
        let shares = frequency_shares(denominators.row(unit));
        // The largest share of the characters whose frequencies are `start`, or `start` and `-start`, up to the period.
        let best = |pair: bool| {
            let inside = |start: usize, character: usize| {
                character % period == start || pair && (character + start).is_multiple_of(period)
            };
            let share = |start: usize| -> f64 {
                shares
                    .iter()
                    .enumerate()
                    .filter(|(character, _)| inside(start, *character))
                    .map(|(_, share)| share)
                    .sum()
            };
            (0..period).map(share).fold(0.0, f64::max)
        };
        Unit {
            path: size * square(&takes).sqrt(),
            service: square(&pairings) / (prime * count) as f64 / (size * size),
            own: (0..order).filter(|character| (2 * character).is_multiple_of(period)).map(holding).sum(),
            rest: 1.0 - best(false),
            rest_of_pair: 1.0 - best(true),
        }
    };
    let units: Vec<Unit> = (0..numerators.rows).map(read_unit).collect();
    let delivered = waves.iter().map(|wave| shares[*wave]).sum::<f64>() / ((prime * count) as f64).sqrt();
    let paths = |factor: &dyn Fn(&Unit) -> f64| units.iter().map(|unit| unit.path * factor(unit)).sum::<f64>();
    let excess = paths(&|_| 1.0) - delivered;
    let real_excess = paths(&|unit| (blur + (1.0 - blur) * unit.own.max(0.5)).sqrt()) - delivered;
    Some(Reading { waves: count, class, blur, excess, real_excess, units })
}

impl Reading {
    /// The mean over some units, each with its path size.
    fn mean(&self, chosen: impl Fn(&Unit) -> bool, value: impl Fn(&Unit) -> f64) -> f64 {
        let units = || self.units.iter().filter(|unit| chosen(unit));
        units().map(|unit| unit.path * value(unit)).sum::<f64>() / units().map(|unit| unit.path).sum::<f64>()
    }

    pub fn describe(&self, real: bool) -> String {
        let paths: f64 = self.units.iter().map(|unit| unit.path).sum();
        let most = self.units.iter().map(|unit| unit.path).fold(0.0, f64::max);
        let large = || self.units.iter().filter(|unit| unit.path > 0.1 * most);
        let least = large().map(|unit| unit.service).fold(1.0, f64::min);
        let known = format!("{} waves, classes of {}, blur {:.3}", self.waves, self.class, self.blur);
        if real {
            // `real_pairs_of_layer`
            let few = |unit: &Unit| unit.own <= 0.25;
            let used: f64 = self.units.iter().filter(|unit| few(unit)).map(|unit| unit.path).sum();
            let promised = 8.0 * self.real_excess / (1.0 - self.blur) / used;
            return format!(
                "{known}; real excess over paths {:.5}; rest outside of a class and its conjugates at most {promised:.4}, found \
                 {:.5}, in the {:.3} of the paths with few characters of their own conjugates; mean service {:.3} of at most \
                 {:.3}; {} large units, least service {least:.4}",
                self.real_excess / paths,
                self.mean(few, |unit| unit.rest_of_pair),
                used / paths,
                self.mean(few, |unit| unit.service),
                (1.0 + self.blur) / 2.0,
                large().count()
            );
        }
        // `characters_of_layer`, and `characters_of_near_service` for each unit, which never says less than nothing.
        let promised = 4.0 * self.excess / paths / (1.0 - self.blur);
        let by_service = self.mean(|_| true, |unit| (2.0 * (1.0 - unit.service) / (1.0 - self.blur)).min(1.0));
        let rest = large().map(|unit| unit.rest).fold(0.0, f64::max);
        format!(
            "{known}; excess over paths {:.5}; rest outside of the classes at most {promised:.4} by the excess, {by_service:.4} \
             by the service of each unit, found {:.5}; {} large units, least service {least:.4}, largest rest {rest:.4}",
            self.excess / paths,
            self.mean(|_| true, |unit| unit.rest),
            large().count()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{half, start};

    /// `excess_shared`: the waves of the squares, with one character in each unit.
    #[test]
    fn the_network_of_the_squares_has_no_excess() {
        for prime in [7, 13] {
            let residues = Residues::new(prime);
            let reading = read(&residues, &half::network(&residues, false)).unwrap();
            assert_eq!((reading.waves, reading.class), ((prime - 1) / 2, 2));
            assert!(reading.blur < 1e-9 && reading.excess.abs() < 1e-9);
            assert!(reading.units.iter().all(|unit| (unit.service - 1.0).abs() < 1e-9 && unit.rest.abs() < 1e-9));
        }
    }

    fn sum(reading: &Reading, value: impl Fn(&Unit) -> f64) -> f64 {
        reading.units.iter().map(|unit| unit.path * value(unit)).sum()
    }

    /// `sum_lack_le_excess` and `characters_of_layer`, for weights moved at random in both layers.
    #[test]
    fn random_weights_keep_the_bounds() {
        for seed in 0..20 {
            let residues = Residues::new(13);
            let mut weights = half::network(&residues, false);
            let drawn = start(13, 12, 6, 1.0, seed);
            weights.iter_mut().zip(&drawn).for_each(|(part, drawn)| part.add(0.03 * seed as f64, drawn));
            let reading = read(&residues, &weights).unwrap();
            assert!(sum(&reading, |unit| 1.0 - unit.service.sqrt()) <= reading.excess + 1e-9);
            assert!(sum(&reading, |unit| unit.rest) <= 4.0 * reading.excess / (1.0 - reading.blur) + 1e-9);
        }
    }

    /// Reals in, reals out: the service of no unit is above the most of a real one, and `real_pairs_of_layer` holds.
    #[test]
    fn real_weights_keep_the_bounds_of_real_units() {
        let mut said = 0;
        for seed in 0..8 {
            let residues = Residues::new(5);
            let weights = crate::real_start(5, 12, 6, 1.0, seed);
            let (weights, _) = half::descend(&residues, weights, 0.001);
            assert!(weights.iter().all(|part| part.imaginary.iter().all(|value| *value == 0.0)));
            let Some(reading) = read(&residues, &weights) else { continue };
            let blur = reading.blur;
            let most = |unit: &Unit| blur + (1.0 - blur) * unit.own.max(0.5);
            assert!(reading.units.iter().all(|unit| unit.service <= most(unit) + 1e-9));
            let rest = sum(&reading, |unit| if unit.own <= 0.25 { unit.rest_of_pair } else { 0.0 });
            assert!(rest <= 8.0 * reading.real_excess / (1.0 - blur) + 1e-9);
            said += 1;
        }
        assert!(said > 4);
    }

    /// Nothing changes if a unit of the second layer reads more by a factor and has its summands divided by it.
    #[test]
    fn a_larger_reader_with_smaller_summands_does_not_change_the_excess() {
        let residues = Residues::new(7);
        let mut weights = half::network(&residues, false);
        weights[0].add(0.5, &start(7, 6, 3, 1.0, 1)[0]);
        let before = read(&residues, &weights).unwrap().excess;
        for (part, factor) in [(3, -3.0), (4, -1.0 / 3.0)] {
            let columns = weights[part].columns;
            weights[part].real[..columns].iter_mut().for_each(|value| *value *= factor);
            weights[part].imaginary[..columns].iter_mut().for_each(|value| *value *= factor);
        }
        assert!(before > 0.01 && (read(&residues, &weights).unwrap().excess - before).abs() < 1e-9);
    }
}
