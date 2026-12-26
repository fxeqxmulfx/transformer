//! What the theorems on the excess of a first layer say of a network of this kind that was trained from a random start.
//!
//!     joint-layers served PRIME FIRST_WIDTH SECOND_WIDTH DECAY SIZE STEPS SEED...
//!
//! The waves are those that hold over 90% of the function of `c` of a living unit of the second layer; the reader of a wave
//! is the largest such unit. The names are those of `src/Transformer/TwoBases/SelfFound/EndsServed*.lean`: the path size of
//! a unit of the first layer, its mean service of the waves, the excess of the layer, the blur of the waves, and the class
//! of characters that agree at all ratios of the waves.

use crate::matrix::Matrix;
use crate::network::{Residues, Weights, made};
use crate::{frequency_shares, largest_share, living};
use std::f64::consts::PI;

pub struct Reading {
    pub waves: usize,
    /// How many characters agree with one at all ratios of the waves, itself included.
    pub class: usize,
    pub blur: f64,
    pub excess: f64,
    /// Of each unit the path size, the mean service, and the share of its denominators outside of its best class.
    pub units: Vec<[f64; 3]>,
}

fn greatest_common_divisor(left: usize, right: usize) -> usize {
    if right == 0 { left } else { greatest_common_divisor(right, left % right) }
}

fn length(value: (f64, f64)) -> f64 {
    value.0.hypot(value.1)
}

/// `∑ value * exp(-angle)`
fn turned(values: impl Iterator<Item = ((f64, f64), f64)>) -> (f64, f64) {
    values.fold((0.0, 0.0), |sum, ((real, imaginary), angle)| {
        let (sine, cosine) = angle.sin_cos();
        (sum.0 + real * cosine + imaginary * sine, sum.1 + imaginary * cosine - real * sine)
    })
}

/// For each wave, by the logarithm of its frequency, the largest living unit of the second layer that has it.
fn readers(residues: &Residues, weights: &Weights) -> Vec<(usize, usize)> {
    let [_, _, _, reads, summands, outs] = weights;
    let size = |unit: usize| reads.row_square(unit) * summands.row_square(unit) * outs.row_square(unit);
    let mut found: Vec<(usize, usize)> = living(summands, [reads, outs])
        .into_iter()
        .filter_map(|unit| {
            let (share, frequency) = largest_share(summands.row(unit));
            let logarithm = residues.power.iter().position(|power| *power == frequency)?;
            (share > 0.9).then_some((logarithm, unit))
        })
        .collect();
    found.sort_by(|first, second| first.0.cmp(&second.0).then(size(second.1).total_cmp(&size(first.1))));
    found.dedup_by_key(|pair| pair.0);
    found
}

pub fn read(residues: &Residues, weights: &Weights) -> Option<Reading> {
    let [numerators, denominators, writes, reads, ..] = weights;
    let (prime, order) = (residues.prime, residues.prime - 1);
    let readers = readers(residues, weights);
    let count = readers.len();
    let first = readers.first()?.0;
    let class = readers.iter().fold(order, |divisor, (wave, _)| greatest_common_divisor(divisor, wave - first));
    let mean = |character: usize| {
        let angle = |wave: usize| 2.0 * PI * (character * wave % order) as f64 / order as f64;
        length(turned(readers.iter().map(|(wave, _)| ((1.0, 0.0), angle(*wave))))) / count as f64
    };
    let blur = (0..order).filter(|character| character * class % order != 0).map(mean).fold(0.0, f64::max);
    let bond = reads.times(&writes.turned(false));
    let tables = made(numerators, denominators);
    let mut got = Matrix::zero(count, 1);
    let mut units = Vec::new();
    for unit in 0..numerators.rows {
        let square = numerators.row_square(unit) * denominators.row_square(unit);
        let (mut taken, mut served) = (0.0, 0.0);
        for (place, (wave, reader)) in readers.iter().enumerate() {
            let angle = |quotient: usize| {
                2.0 * PI * (residues.power[*wave] * residues.residue(quotient) % prime) as f64 / prime as f64
            };
            let pairing = turned((0..prime).map(|quotient| (tables.at(unit, quotient), angle(quotient))));
            let takes = bond.at(*reader, unit);
            got.real[place] += takes.0 * pairing.0 - takes.1 * pairing.1;
            got.imaginary[place] += takes.0 * pairing.1 + takes.1 * pairing.0;
            taken += takes.0 * takes.0 + takes.1 * takes.1;
            if square > 0.0 {
                served += length(pairing).powi(2) / (prime as f64 * square) / count as f64;
            }
        }
        let best = if square > 0.0 {
            let shares = frequency_shares(denominators.row(unit));
            let period = order / class;
            (0..period).map(|start| shares.iter().skip(start).step_by(period).sum()).fold(0.0, f64::max)
        } else {
            0.0
        };
        units.push([(square * taken).sqrt(), served, 1.0 - best]);
    }
    let delivered: f64 = (0..count).map(|place| length(got.at(place, 0))).sum();
    let paths: f64 = units.iter().map(|unit| unit[0]).sum();
    let excess = paths - delivered / ((prime * count) as f64).sqrt();
    Some(Reading { waves: count, class, blur, excess, units })
}

impl Reading {
    /// The mean over the units, each with its path size.
    fn mean(&self, value: impl Fn(&[f64; 3]) -> f64) -> f64 {
        let paths: f64 = self.units.iter().map(|unit| unit[0]).sum();
        self.units.iter().map(|unit| unit[0] * value(unit)).sum::<f64>() / paths
    }

    pub fn describe(&self) -> String {
        let paths: f64 = self.units.iter().map(|unit| unit[0]).sum();
        let lack = self.excess / paths;
        // `characters_of_layer`, and `characters_of_near_service` for each unit; none says more than nothing.
        let promised = 4.0 * lack / (1.0 - self.blur);
        let by_service = self.mean(|unit| (2.0 * (1.0 - unit[1]) / (1.0 - self.blur)).min(1.0));
        let most = self.units.iter().map(|unit| unit[0]).fold(0.0, f64::max);
        let large: Vec<&[f64; 3]> = self.units.iter().filter(|unit| unit[0] > 0.1 * most).collect();
        let least = large.iter().map(|unit| unit[1]).fold(1.0, f64::min);
        let rest = large.iter().map(|unit| unit[2]).fold(0.0, f64::max);
        format!(
            "{} waves, classes of {}, blur {:.3}; excess over paths {lack:.5}; rest outside of the classes at most \
             {promised:.4} by the excess, {by_service:.4} by the service of each unit, found {:.5}; {} units over a tenth of \
             the largest path, least service {least:.4}, largest rest {rest:.4}",
            self.waves,
            self.class,
            self.blur,
            self.mean(|unit| unit[2]),
            large.len()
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
            assert!(reading.units.iter().all(|unit| (unit[1] - 1.0).abs() < 1e-9 && unit[2].abs() < 1e-9));
        }
    }

    /// `sum_lack_le_excess` and `characters_of_layer`, for a first layer that is drawn at random.
    #[test]
    fn a_random_first_layer_keeps_the_bounds() {
        for seed in 0..20 {
            let residues = Residues::new(13);
            let mut weights = half::network(&residues, false);
            let drawn = start(13, 12, 6, 1.0, seed);
            for part in 0..3 {
                weights[part].add(0.3 * seed as f64, &drawn[part]);
            }
            let reading = read(&residues, &weights).unwrap();
            let lack: f64 = reading.units.iter().map(|unit| unit[0] * (1.0 - unit[1].sqrt())).sum();
            let rest: f64 = reading.units.iter().map(|unit| unit[0] * unit[2]).sum();
            assert!(lack <= reading.excess + 1e-9 && rest <= 4.0 * reading.excess / (1.0 - reading.blur) + 1e-9);
        }
    }

    /// `excess_of_turned_reads`: a sign at one unit of the second layer.
    #[test]
    fn a_sign_does_not_change_the_excess() {
        let residues = Residues::new(7);
        let mut weights = half::network(&residues, false);
        weights[0].add(0.5, &start(7, 6, 3, 1.0, 1)[0]);
        let before = read(&residues, &weights).unwrap().excess;
        for part in [3, 4] {
            let columns = weights[part].columns;
            weights[part].real[..columns].iter_mut().for_each(|value| *value = -*value);
            weights[part].imaginary[..columns].iter_mut().for_each(|value| *value = -*value);
        }
        assert!(before > 0.01 && (read(&residues, &weights).unwrap().excess - before).abs() < 1e-9);
    }
}
