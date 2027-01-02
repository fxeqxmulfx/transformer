//! Measure cyclic shift symmetry of the centered tied table itself.
//! These calculations use no operand pairs, labels or predicted scores.
pub(super) mod windows;

use super::characters::Wave;
use super::{P, PAIRS, WIDTH, scores};
use crate::Outcome;
use crate::model::EPS;
use std::path::Path;

pub(crate) type Vector = [f64; WIDTH];
pub(crate) type Table = [Vector; P];

pub(crate) fn dot(first: &Vector, second: &Vector) -> f64 {
    first.iter().zip(second).map(|(left, right)| left * right).sum()
}

pub(crate) struct Directions {
    pub(crate) values: Table,
    pub(crate) radii: [f64; P],
}

impl Directions {
    pub(crate) fn new(weights: &[f64]) -> Self {
        let raw = weights[..P * WIDTH].as_chunks::<WIDTH>().0;
        let radii = std::array::from_fn(|token| (dot(&raw[token], &raw[token]) + WIDTH as f64 * EPS).sqrt());
        let values = std::array::from_fn(|token| raw[token].map(|weight| weight / radii[token]));
        Self { values, radii }
    }
}

#[derive(Clone)]
pub(crate) struct Coordinates {
    real: Vector,
    imaginary: Vector,
}

impl Coordinates {
    pub(crate) fn product(&self, other: &Self) -> f64 {
        2.0 * (dot(&self.real, &other.real) + dot(&self.imaginary, &other.imaginary))
    }

    pub(crate) fn energy(&self) -> f64 {
        self.product(self)
    }

    fn anisotropy(&self) -> f64 {
        let difference = dot(&self.real, &self.real) - dot(&self.imaginary, &self.imaginary);
        2.0 * difference.powi(2) + 8.0 * dot(&self.real, &self.imaginary).powi(2)
    }
}

pub(crate) struct Fourier(Vec<Wave>);

impl Fourier {
    pub(crate) fn new() -> Self {
        Self((1..=PAIRS).map(Wave::new).collect())
    }

    pub(crate) fn transform(&self, table: &Table) -> Vec<Coordinates> {
        self.0
            .iter()
            .map(|wave| {
                let mut real = [0.0; WIDTH];
                let mut imaginary = [0.0; WIDTH];
                for (index, row) in table.iter().enumerate() {
                    for channel in 0..WIDTH {
                        real[channel] += wave.cosine[index] * row[channel];
                        imaginary[channel] -= wave.sine[index] * row[channel];
                    }
                }
                Coordinates {
                    real: real.map(|value| value / P as f64),
                    imaginary: imaginary.map(|value| value / P as f64),
                }
            })
            .collect()
    }
}

pub(crate) struct Symmetry {
    pub(crate) energy: f64,
    pub(crate) invariant: f64,
    pub(crate) anisotropy: f64,
    pub(crate) mixing: f64,
    pub(crate) order: [usize; PAIRS],
    pub(crate) top_four: f64,
    pub(crate) top_sixteen: f64,
    pub(crate) effective_pairs: f64,
}

impl Symmetry {
    pub(crate) fn measure(table: &Table, coordinates: &[Coordinates]) -> Outcome<Self> {
        let mean: Vector = std::array::from_fn(|channel| table.iter().map(|row| row[channel]).sum::<f64>() / P as f64);
        let centered: Vec<Vector> =
            table.iter().map(|row| std::array::from_fn(|index| row[index] - mean[index])).collect();
        let energy = centered.iter().map(|row| dot(row, row)).sum::<f64>() / P as f64;
        let mut gram = 0.0;
        let mut invariant = 0.0;
        for shift in 0..P {
            let mut diagonal = 0.0;
            for (index, row) in centered.iter().enumerate() {
                let entry = dot(row, &centered[(index + shift) % P]);
                gram += entry * entry;
                diagonal += entry;
            }
            invariant += diagonal.powi(2) / P as f64;
        }
        gram /= (P * P) as f64;
        invariant /= (P * P) as f64;
        let powers = coordinates.iter().map(Coordinates::energy).collect::<Vec<_>>();
        let squares = powers.iter().map(|value| value.powi(2)).sum::<f64>();
        let anisotropy = coordinates.iter().map(Coordinates::anisotropy).sum::<f64>() / gram;
        let mut order = std::array::from_fn(|index| index);
        order.sort_by(|&left, &right| powers[right].total_cmp(&powers[left]));
        let share = |count: usize| order[..count].iter().map(|&index| powers[index]).sum::<f64>() / energy;
        let top_four = share(4);
        let top_sixteen = share(WIDTH / 2);
        let largest_squares = order[..WIDTH / 2].iter().map(|&index| powers[index].powi(2)).sum::<f64>() / squares;
        if !(energy > 0.0 && gram > 0.0 && squares > 0.0)
            || (powers.iter().sum::<f64>() - energy).abs() > 1e-10 * energy
            || (invariant - 0.5 * squares).abs() > 1e-10 * gram
            || invariant / gram > largest_squares + 1e-10
            || invariant / gram + anisotropy > 1.0 + 1e-10
        {
            return Err("inconsistent centered Gram matrix or Fourier basis".into());
        }
        let invariant = invariant / gram;
        Ok(Self {
            energy,
            invariant,
            anisotropy,
            mixing: 1.0 - invariant - anisotropy,
            order,
            top_four,
            top_sixteen,
            effective_pairs: energy.powi(2) / squares,
        })
    }
}

pub(crate) const HEADER: &str = concat!(
    "seed,epoch,centered_energy,invariant,anisotropy,mixing,leader,second,third,fourth,",
    "top_four,top_sixteen,effective_pairs"
);

pub(super) fn report(directory: &Path, seed: u32, epoch: usize) -> Outcome {
    let weights = scores::load_run(directory, seed, epoch)?.w;
    let table = Directions::new(&weights).values;
    let result = Symmetry::measure(&table, &Fourier::new().transform(&table))?;
    let [first, second, third, fourth, ..] = result.order.map(|index| index + 1);
    println!(
        "{seed},{epoch},{},{},{},{},{first},{second},{third},{fourth},{},{},{}",
        result.energy,
        result.invariant,
        result.anisotropy,
        result.mixing,
        result.top_four,
        result.top_sixteen,
        result.effective_pairs
    );
    Ok(())
}
