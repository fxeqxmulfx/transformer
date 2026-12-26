//! What `real_unit_of_service` says of the best product `f(a) g(b)` of each unit at `b`.

use crate::{
    network::{Reading, of_units, power, quotients},
    products::{best_product, by_quotient},
    spectrum::{FREQUENCIES, ORDER, logarithms},
    split::{DENOMINATORS, MODULUS},
    statistics::Waves,
};
use std::path::Path;

/// The theorem for one product and one set of waves, each with its mirror.
#[derive(Clone, Copy, Debug)]
pub struct Said {
    /// The mean service of the waves.
    pub service: f64,
    /// Whether it is above the blur, so that the theorem says something.
    pub above: f64,
    /// The least share of the denominators in one class of characters and that of the conjugates, by the theorem.
    pub promised: f64,
    /// The largest share of such a class.
    pub found: f64,
}

/// The shares in the square of a function of the denominator of the characters `0` to `48`, each with its conjugate.
fn character_shares(denominators: &[f64]) -> Vec<f64> {
    let logarithms = logarithms();
    let whole: f64 = denominators.iter().map(|value| value * value).sum();
    let share = |character: usize| {
        let mirrors = if character.is_multiple_of(FREQUENCIES) { 1.0 } else { 2.0 };
        mirrors * power(denominators, |place| character * logarithms[place + 1], ORDER) / (ORDER as f64 * whole)
    };
    (0..=FREQUENCIES).map(share).collect()
}

/// How well a product serves each of the 48 waves.
fn services(numerators: &[f64], denominators: &[f64]) -> Vec<f64> {
    let square = |values: &[f64]| values.iter().map(|value| value * value).sum::<f64>();
    let whole = MODULUS as f64 * square(numerators) * square(denominators);
    let sums: Vec<f64> = (0..MODULUS)
        .map(|quotient| (1..MODULUS).map(|b| numerators[quotient * b % MODULUS] * denominators[b - 1]).sum())
        .collect();
    (1..=FREQUENCIES).map(|wave| power(&sums, |place| wave * place, MODULUS) / whole).collect()
}

pub fn said(numerators: &[f64], denominators: &[f64], waves: &Waves) -> Said {
    let services = services(numerators, denominators);
    let service = waves.frequencies.iter().map(|wave| services[wave - 1]).sum::<f64>() / waves.frequencies.len() as f64;
    let shares = character_shares(denominators);
    // Two characters agree at all ratios if they differ by a multiple of this.
    let period = ORDER / waves.index();
    let class = |first: usize| -> f64 {
        let inside =
            |character: usize| character % period == first % period || (character + first).is_multiple_of(period);
        shares.iter().enumerate().filter(|(character, _)| inside(*character)).map(|(_, share)| share).sum()
    };
    let own =
        (0..=FREQUENCIES).filter(|character| (2 * character).is_multiple_of(period)).map(|character| shares[character]);
    let own: f64 = own.sum();
    let share = (service - waves.blur()) / (1.0 - waves.blur());
    let promised = if share <= 0.0 {
        0.0
    } else if own < share * share {
        // The class is not its own conjugate.
        4.0 * share * share
    } else {
        share * share
    };
    Said { service, above: f64::from(share > 0.0), promised, found: (0..=FREQUENCIES).map(class).fold(0.0, f64::max) }
}

/// The best product of a table less its mean.
fn factors(table: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mean = table.iter().sum::<f64>() / table.len() as f64;
    let level: Vec<f64> = table.iter().map(|value| value - mean).collect();
    let (_, denominators) = best_product(&level);
    let numerators = level
        .chunks_exact(DENOMINATORS)
        .map(|row| row.iter().zip(&denominators).map(|(first, second)| first * second).sum())
        .collect();
    (numerators, denominators)
}

/// The means over the units of a network, each with what it writes as a function of `a / b`: for all 48 waves and for those
/// of the clock.
pub fn report(folder: &str, file: &str) -> std::io::Result<()> {
    let run = Path::new(file).parent().and_then(Path::file_name).unwrap_or_default();
    let clock = Waves::of(&Reading::load(&Path::new(folder).join(run))?);
    let all = Waves::new((1..=FREQUENCIES).collect());
    let quotients = quotients();
    let units = of_units(Path::new(file), |table, length| {
        let written = length * by_quotient(table, &quotients);
        (written > 0.0).then(|| {
            let (numerators, denominators) = factors(table);
            (written, [&all, &clock].map(|waves| said(&numerators, &denominators, waves)))
        })
    })?;
    let units: Vec<(f64, [Said; 2])> = units.into_iter().flatten().collect();
    let total: f64 = units.iter().map(|unit| unit.0).sum();
    let described = |place: usize| {
        let mean =
            |value: &dyn Fn(&Said) -> f64| units.iter().map(|unit| unit.0 * value(&unit.1[place])).sum::<f64>() / total;
        format!(
            "{:.3}, {:.3}, {:.3}, {:.3}",
            mean(&|said| said.service),
            mean(&|said| said.above),
            mean(&|said| said.promised),
            mean(&|said| said.found)
        )
    };
    let broken = units.iter().flat_map(|unit| unit.1).filter(|said| said.promised > said.found + 1e-6).count();
    println!("{} | {} | {:.2} | {} | {broken}", run.display(), described(0), clock.blur(), described(1));
    Ok(())
}
