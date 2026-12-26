//! Units that are products of known characters, whose readings can be told by hand.

use crate::{
    network::{Unit, quotients, unit_of_table},
    spectrum::{ORDER, logarithms},
    split::{DENOMINATORS, MODULUS},
    statistics::*,
};
use std::f64::consts::TAU;

/// The product of `Σ amount · cos(2π k log v / 96 + phase)` at `v = a`, `0` for `a = 0`, and at `v = b`.
fn product_unit(characters: &[(usize, f64)], phase: f64) -> Unit {
    let logarithms = logarithms();
    let wave = |number: usize| -> f64 {
        let angle = |character: usize| TAU * (character * logarithms[number] % ORDER) as f64 / ORDER as f64;
        characters.iter().map(|&(character, amount)| amount * (angle(character) + phase).cos()).sum()
    };
    let table = |numerator: usize, denominator: usize| {
        if numerator == 0 { 0.0 } else { wave(numerator) * wave(denominator) }
    };
    let values: Vec<f64> =
        (0..MODULUS).flat_map(|numerator| (1..MODULUS).map(move |denominator| table(numerator, denominator))).collect();
    unit_of_table(&values, 1.0)
}

#[test]
fn quotients_divide() {
    for (place, quotient) in quotients().into_iter().enumerate() {
        assert_eq!(quotient * (place % DENOMINATORS + 1) % MODULUS, place / DENOMINATORS);
    }
}

/// A product of one character has it alone in its function of the quotient. Its service is `cos²` of a phase that turns
/// with the wave, so `1/2` in the mean over all waves, up to the `96/97` that the best numerators have at `a ≠ 0`.
#[test]
fn a_unit_with_one_character() {
    let unit = product_unit(&[(7, 1.0)], 0.3);
    assert!((unit.shares[6] - 1.0).abs() < 1e-9);
    let mean = unit.service.iter().sum::<f64>() / unit.service.len() as f64;
    assert!((mean - 0.5).abs() < 1e-3, "{mean}");
    // All of the way that the formula names is there: from nearly 0 to nearly 1.
    let most = unit.service.iter().copied().fold(0.0, f64::max);
    let least = unit.service.iter().copied().fold(1.0, f64::min);
    assert!(most > 0.95 && most <= 1.0 + 1e-9 && least < 0.05, "{most} {least}");
}

/// The Legendre symbol is real: a real unit with it alone serves every wave as well as is possible.
#[test]
fn the_legendre_symbol_serves_all() {
    let unit = product_unit(&[(48, 1.0)], 0.0);
    assert!((unit.shares[47] - 1.0).abs() < 1e-9);
    assert!(unit.service.iter().all(|service| (service - 1.0).abs() < 1e-9), "{:?}", unit.service);
}

/// An even mixture of `7` and `48 - 7`. The means of its service over the waves of the squares and over the others are
/// `cos² / 2` and `sin² / 2` of one phase, here a small one: it serves the squares as well as one character does, and
/// the others hardly at all.
#[test]
fn a_mixture_of_two_characters() {
    let unit = product_unit(&[(7, 1.0), (41, 1.0)], 0.0);
    assert!((unit.shares[6] - 0.5).abs() < 1e-9 && (unit.shares[40] - 0.5).abs() < 1e-9);
    assert_eq!(legendre_partners()[6], 41);
    let units = [unit];
    assert!((paired(&units, &legendre_partners()) - 1.0).abs() < 1e-9 && (single(&units) - 0.5).abs() < 1e-9);
    let logarithms = logarithms();
    let mean = |parity: usize| {
        let chosen = (1..=48).filter(|&wave| logarithms[wave] % 2 == parity);
        let services: Vec<f64> = chosen.map(|wave| units[0].service[wave - 1]).collect();
        services.iter().sum::<f64>() / services.len() as f64
    };
    assert!((mean(0) + mean(1) - 0.5).abs() < 1e-9 && mean(1) < 0.01, "{} {}", mean(0), mean(1));
}

#[test]
fn the_group_of_the_ratios() {
    let logarithms = logarithms();
    let squares: Vec<usize> = (1..=48).filter(|&wave| logarithms[wave] % 2 == 0).collect();
    let waves = Waves::new(squares);
    assert_eq!(waves.index(), 2);
    assert!((waves.balance() - 1.0).abs() < 1e-9 && waves.blur() < 1e-9);
    assert_eq!(Waves::new((1..=48).collect()).index(), 1);
    // 1 and 8 = 2³ are both cubes and squares or not: the ratio 8 has the logarithm 3 · log 2.
    assert_eq!(Waves::new(vec![1, 8]).index(), greatest_common_divisor(48, logarithms[8]));
}
