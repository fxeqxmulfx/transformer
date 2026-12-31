//! Units that are products of known characters, whose readings can be told by hand.

use crate::{
    network::{Unit, quotients, unit_of_table},
    products::of_table,
    spectrum::{ORDER, Random, logarithms},
    split::{DENOMINATORS, MODULUS},
    statistics::*,
    theorems::said,
};
use std::f64::consts::TAU;

/// The product of `Σ amount · cos(2π k log v / 96 + phase)` at `v = a`, `0` for `a = 0`, and at `v = b`.
fn product_unit(characters: &[(usize, f64)], phase: f64) -> Unit {
    let logarithms = logarithms();
    let wave = |number: usize| -> f64 {
        let angle = |character: usize| TAU * (character * logarithms[number] % ORDER) as f64 / ORDER as f64;
        characters.iter().map(|&(character, amount)| amount * (angle(character) + phase).cos()).sum()
    };
    let table =
        |numerator: usize, denominator: usize| if numerator == 0 { 0.0 } else { wave(numerator) * wave(denominator) };
    let table = &table;
    let values: Vec<f64> =
        (0..MODULUS).flat_map(|numerator| (1..MODULUS).map(move |denominator| table(numerator, denominator))).collect();
    unit_of_table(&values, 1.0)
}

#[test]
fn separate_characters_with_the_same_four_quotients_per_phase() {
    let first = product_unit(&[(4, 1.0)], 0.0);
    let second = product_unit(&[(44, 1.0)], 0.0);
    let mut third = product_unit(&[(11, 1.0)], 0.0);
    third.written *= 2.0;
    let powers = character_powers(&[first, second, third]);
    let total = powers.iter().sum::<f64>();
    for character in [4, 44] {
        assert_eq!(greatest_common_divisor(character, ORDER), 4);
        assert!((powers[character - 1] / total - 0.25).abs() < 1e-9);
    }
    assert_eq!(greatest_common_divisor(11, ORDER), 1);
    assert!((powers[10] / total - 0.5).abs() < 1e-9);
}

#[test]
fn quotients_divide() {
    for (place, quotient) in quotients().into_iter().enumerate() {
        assert_eq!(quotient * (place % DENOMINATORS + 1) % MODULUS, place / DENOMINATORS);
    }
}

/// A product of one character has it alone in its function of the quotient. Its service is `cos²` of a phase that turns
/// with the wave, so `1/2` in the mean over all waves.
#[test]
fn a_unit_with_one_character() {
    let unit = product_unit(&[(7, 1.0)], 0.3);
    let service = unit.service(true);
    assert!((unit.shares()[6] - 1.0).abs() < 1e-9);
    let mean = service.iter().sum::<f64>() / service.len() as f64;
    assert!((mean - 0.5).abs() < 1e-3, "{mean}");
    // All of the way that the formula names is there: from nearly 0 to nearly 1.
    let most = service.iter().copied().fold(0.0, f64::max);
    let least = service.iter().copied().fold(1.0, f64::min);
    assert!(most > 0.95 && most <= 1.0 + 1e-9 && least < 0.05, "{most} {least}");
}

/// The Legendre symbol is real: a real unit with it alone serves every wave as well as is possible.
#[test]
fn the_legendre_symbol_serves_all() {
    let unit = product_unit(&[(48, 1.0)], 0.0);
    assert!((unit.shares()[47] - 1.0).abs() < 1e-9);
    for zero in [true, false] {
        assert!(unit.service(zero).iter().all(|service| (service - 1.0).abs() < 1e-9));
    }
}

/// An even mixture of `7` and `48 - 7`. The means of its service over the waves of the squares and over the others are
/// `cos² / 2` and `sin² / 2` of one phase, here a small one: it serves the squares as well as one character does, and
/// the others hardly at all.
#[test]
fn a_mixture_of_two_characters() {
    let unit = product_unit(&[(7, 1.0), (41, 1.0)], 0.0);
    let shares = unit.shares();
    assert!((shares[6] - 0.5).abs() < 1e-9 && (shares[40] - 0.5).abs() < 1e-9);
    assert_eq!(legendre_partners()[6], 41);
    let units = Units { sizes: vec![1.0], shares: vec![shares] };
    assert!((units.paired(&legendre_partners()) - 1.0).abs() < 1e-9 && (units.single() - 0.5).abs() < 1e-9);
    let (logarithms, service) = (logarithms(), unit.service(true));
    let mean = |parity: usize| {
        let chosen = (1..=48).filter(|&wave| logarithms[wave] % 2 == parity);
        let services: Vec<f64> = chosen.map(|wave| service[wave - 1]).collect();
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
    // The ratio 8 = 2³ has the logarithm 3 · log 2.
    assert_eq!(Waves::new(vec![1, 8]).index(), greatest_common_divisor(48, logarithms[8]));
}

/// A unit that sees only whether `a = 0` holds the trivial character: it serves every wave as well as is possible, and
/// has nothing without its value at 0.
#[test]
fn the_trivial_character() {
    let values: Vec<f64> = (0..MODULUS * DENOMINATORS).map(|place| f64::from(place < DENOMINATORS)).collect();
    let unit = unit_of_table(&values, 1.0);
    assert!(unit.service(true).iter().all(|service| (service - 1.0).abs() < 1e-9));
    assert!(unit.service(false).iter().all(|service| *service == 0.0) && unit.size() == 0.0);
}

/// Of two networks whose units suit their own clocks each has the higher rank with its own.
#[test]
fn the_rank_of_the_own_clock() {
    assert_eq!(mean_rank(&[vec![2.0, 1.0], vec![1.0, 2.0]], &mut Random(1))[0], 1.0);
    let [mean, chance] = mean_rank(&[vec![1.0, 2.0], vec![1.0, 2.0]], &mut Random(1));
    assert_eq!((mean, chance), (0.5, 1.0));
}

/// One product has all of a product and half of `cos(x - y) = cos x cos y + sin x sin y`. A sum of a function of `a` and
/// one of `b` is taken away first in the last reading.
#[test]
fn the_share_of_the_best_product() {
    let logarithms = logarithms();
    let angle = |number: usize| TAU * (5 * logarithms[number] % ORDER) as f64 / ORDER as f64;
    let shares = |value: &dyn Fn(usize, usize) -> f64| {
        let table: Vec<f64> = (0..MODULUS)
            .flat_map(|numerator| (1..MODULUS).map(move |denominator| value(numerator, denominator)))
            .collect();
        of_table(&table, 1.0)
    };
    let product = shares(&|a, b| if a == 0 { 0.0 } else { angle(a).cos() * angle(b).cos() });
    assert!((product.product - 1.0).abs() < 1e-9 && (product.quotient - 0.5).abs() < 1e-9);
    let quotient = |a: usize, b: usize| if a == 0 { 0.0 } else { (angle(a) - angle(b)).cos() };
    let found = shares(&quotient);
    assert!((found.product - 0.5).abs() < 1e-6 && (found.quotient - 1.0).abs() < 1e-9);
    let more = shares(&|a, b| quotient(a, b) + 3.0 * angle(b).sin());
    assert!(more.product > 0.8 && (more.beside_sums - 0.5).abs() < 1e-6);
}

/// The best product of a character serves all waves as well as a real unit can, and the theorem gives it all of its
/// denominators. For products that are drawn at random it never promises more than there is.
#[test]
fn what_the_theorem_says_of_products() {
    let logarithms = logarithms();
    let angle = |number: usize| TAU * (7 * logarithms[number] % ORDER) as f64 / ORDER as f64;
    let denominators: Vec<f64> = (1..MODULUS).map(|b| angle(b).cos()).collect();
    let numerators: Vec<f64> = (0..MODULUS).map(|a| if a == 0 { 0.0 } else { angle(a).cos() }).collect();
    let all = Waves::new((1..=48).collect());
    let found = said(&numerators, &denominators, &all);
    assert!((found.service - 0.5).abs() < 1e-9 && (found.promised - 1.0).abs() < 1e-9);
    assert!((found.found - 1.0).abs() < 1e-9);
    let mut random = Random(3);
    let mut places: Vec<usize> = (0..1000).collect();
    let mut said_something = 0;
    for turn in 0..200 {
        random.shuffle(&mut places);
        let noise = turn as f64 / 100.0;
        let drawn = |place: usize| noise * (places[place] as f64 / 500.0 - 1.0);
        let first: Vec<f64> = numerators.iter().enumerate().map(|(place, value)| value + drawn(place)).collect();
        let second: Vec<f64> =
            denominators.iter().enumerate().map(|(place, value)| value + drawn(100 + place)).collect();
        let few = Waves::new((0..6).map(|place| 1 + (places[200 + place] % 8) + 8 * place).collect());
        for waves in [&all, &few] {
            let found = said(&first, &second, waves);
            assert!(found.promised <= found.found + 1e-9, "{found:?}");
            said_something += usize::from(found.promised > 0.0);
        }
    }
    assert!(said_something > 200);
}
