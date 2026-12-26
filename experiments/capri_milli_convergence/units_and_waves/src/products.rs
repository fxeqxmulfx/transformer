//! How near the units at `b` are to the products `f(a) g(b)` of which the theorems speak.

use crate::{
    network::{of_units, quotients},
    split::{DENOMINATORS, MODULUS},
};
use std::path::Path;

const TURNS: usize = 1000;

/// Shares of the square of a unit's values at all pairs `(a, b)`, less their mean.
#[derive(Clone, Copy, Debug)]
pub struct Shares {
    /// The part of the variance of the stream that the unit writes as a function of `a / b`.
    pub written: f64,
    /// What is a function of `a / b`.
    pub quotient: f64,
    /// What the best product of a function of `a` and one of `b` has.
    pub product: f64,
    /// The same for what is left without the best sum of a function of `a` and one of `b`.
    pub beside_sums: f64,
}

fn square(values: &[f64]) -> f64 {
    values.iter().map(|value| value * value).sum()
}

/// The best product for a table with a row for each numerator: its square, and its function of the denominator with the
/// square 1. The square is the largest one of a singular value.
pub fn best_product(table: &[f64]) -> (f64, Vec<f64>) {
    // A start that no table of these is likely to be orthogonal to.
    let mut denominators: Vec<f64> = (0..DENOMINATORS).map(|place| ((place * place + 1) as f64).sin()).collect();
    let mut largest = 0.0;
    for _ in 0..TURNS {
        let length = square(&denominators).sqrt();
        if length == 0.0 {
            return (0.0, denominators);
        }
        denominators.iter_mut().for_each(|value| *value /= length);
        let mut next = vec![0.0; DENOMINATORS];
        let mut found = 0.0;
        for row in table.chunks_exact(DENOMINATORS) {
            let part: f64 = row.iter().zip(&denominators).map(|(first, second)| first * second).sum();
            found += part * part;
            next.iter_mut().zip(row).for_each(|(sum, value)| *sum += part * value);
        }
        if (found - largest).abs() <= 1e-12 * found {
            return (found, denominators);
        }
        denominators = next;
        largest = found;
    }
    let length = square(&denominators).sqrt();
    denominators.iter_mut().for_each(|value| *value /= length);
    (largest, denominators)
}

/// The mean over all pairs of the square of what a table has as a function of `a / b`, less its mean.
pub fn by_quotient(table: &[f64], quotients: &[usize]) -> f64 {
    let mut means = vec![0.0; MODULUS];
    table.iter().zip(quotients).for_each(|(value, quotient)| means[*quotient] += value / DENOMINATORS as f64);
    let mean = means.iter().sum::<f64>() / MODULUS as f64;
    means.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / MODULUS as f64
}

/// The shares of a unit by its values at all pairs, by numerator and denominator from 1 on.
pub fn of_table(table: &[f64], length: f64) -> Shares {
    let mean = table.iter().sum::<f64>() / table.len() as f64;
    let level: Vec<f64> = table.iter().map(|value| value - mean).collect();
    let whole = square(&level);
    if whole == 0.0 {
        return Shares { written: 0.0, quotient: 0.0, product: 0.0, beside_sums: 0.0 };
    }
    let by_quotient = by_quotient(table, &quotients());
    let rows: Vec<f64> =
        level.chunks_exact(DENOMINATORS).map(|row| row.iter().sum::<f64>() / DENOMINATORS as f64).collect();
    let mut columns = vec![0.0; DENOMINATORS];
    for row in level.chunks_exact(DENOMINATORS) {
        columns.iter_mut().zip(row).for_each(|(sum, value)| *sum += value / MODULUS as f64);
    }
    let beside: Vec<f64> = level
        .iter()
        .enumerate()
        .map(|(place, value)| value - rows[place / DENOMINATORS] - columns[place % DENOMINATORS])
        .collect();
    let left = square(&beside);
    Shares {
        written: length * by_quotient,
        quotient: by_quotient * table.len() as f64 / whole,
        product: best_product(&level).0 / whole,
        beside_sums: if left > 1e-12 * whole { best_product(&beside).0 / left } else { 0.0 },
    }
}

/// The means over the units of a network, first by what they write of the quotient and then all alike, and the parts of
/// these two weights that lie on units of which one product has 90%.
pub fn report(file: &str) -> std::io::Result<()> {
    let units = of_units(Path::new(file), of_table)?;
    let described = |weight: &dyn Fn(&Shares) -> f64| {
        let total: f64 = units.iter().map(weight).sum();
        let mean =
            |value: &dyn Fn(&Shares) -> f64| units.iter().map(|unit| weight(unit) * value(unit)).sum::<f64>() / total;
        format!(
            "{:.3}, {:.3}, {:.3}, {:.3}",
            mean(&|unit| unit.quotient),
            mean(&|unit| unit.product),
            mean(&|unit| unit.beside_sums),
            mean(&|unit| f64::from(unit.product >= 0.9)),
        )
    };
    let run = Path::new(file).parent().and_then(Path::file_name).unwrap_or_default().display();
    println!("{run} | {} | {}", described(&|unit| unit.written), described(&|unit| f64::from(unit.written > 0.0)));
    Ok(())
}
