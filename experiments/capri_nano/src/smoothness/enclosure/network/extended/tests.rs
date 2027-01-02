use super::super::Interval;
use super::fixed::Fixed;
use super::*;
use crate::model::VersionTwo;
use crate::train::{Architecture, Cfg, Run};

fn contains(interval: Wide, value: Fixed) -> bool {
    interval.lower <= value && value <= interval.upper
}

fn verify_nesting(outer: Interval, inner: Wide) {
    assert!(outer.lower() <= inner.short().lower());
    assert!(outer.upper() >= inner.short().upper());
}

#[test]
fn binary_conversion_and_final_rounding_work_for_both_signs() {
    assert_eq!(Wide::binary(-0.0), Wide::ZERO);
    assert_eq!(Wide::binary(-f64::MIN_POSITIVE), Wide::new(-Fixed::UNIT, Fixed::ZERO));
    assert_eq!(Wide::binary(f64::from_bits(1)), Wide::new(Fixed::ZERO, Fixed::UNIT));
    assert_eq!(Wide::binary(-2_f64.powi(-192)), Wide::exact(-Fixed::UNIT));
    assert_eq!(Wide::binary(3.0 * 2_f64.powi(-193)), Wide::new(Fixed::UNIT, Fixed::UNIT.times(2)));
    assert_eq!(Wide::binary(0.75), Wide::from(Interval::point(3 * SCALE / 4)));
    for exponent in -210..=23 {
        for factor in [-1.75, 1.0, 1.25] {
            let value = factor * 2_f64.powi(exponent);
            assert_eq!(Wide::binary(value).short(), Interval::binary(value));
        }
    }
    let negative = Wide::exact(-Fixed::UNIT);
    assert_eq!(negative.short(), Interval::new(-1, 0));
    assert_eq!((-negative).short(), Interval::new(0, 1));
}

#[test]
fn interval_products_include_all_four_corner_products() {
    let values = [-Fixed::integer(3), -Fixed::UNIT, Fixed::ZERO, Fixed::UNIT, Fixed::integer(5)];
    let mut intervals = Vec::new();
    for &left in &values {
        for &right in &values {
            intervals.push(Wide::new(left.min(right), left.max(right)));
        }
    }
    for &left in &intervals {
        for &right in &intervals {
            let product = left * right;
            for first in [left.lower, left.upper] {
                for second in [right.lower, right.upper] {
                    assert!(contains(product, first.product(second, false)));
                    assert!(contains(product, first.product(second, true)));
                }
            }
        }
        assert!(left.square().lower >= Fixed::ZERO);
    }
}

#[test]
fn elementary_functions_contain_required_identities_at_the_finer_scale() {
    for exponent in -32_i32..=20 {
        let value = Wide::binary(2_f64.powi(exponent));
        assert!(contains(value.inverse_root().unwrap().square() * value, Fixed::ONE));
        assert!(contains(value.reciprocal() * value, Fixed::ONE));
        let logarithm = value.logarithm();
        let expected = Wide::ONE.times(2).logarithm().times(i128::from(exponent.abs()));
        let difference = if exponent < 0 { logarithm + expected } else { logarithm - expected };
        assert!(contains(difference, Fixed::ZERO));
        assert!(logarithm.upper - logarithm.lower < Fixed::UNIT.times(100_000));
    }
    assert!(Wide::ZERO.inverse_root().is_err());
    for count in 0..=192 {
        let value = Wide::ONE.times(count).divide(8);
        let recovered = value.decay().logarithm() + value;
        assert!(contains(recovered, Fixed::ZERO));
        assert!(recovered.upper - recovered.lower < Fixed::from_short(1));
        assert!(contains(value.sigmoid() + (-value).sigmoid(), Fixed::ONE));
    }
    assert_eq!(Wide::ONE.times(192).decay(), Wide::new(Fixed::ZERO, Fixed::UNIT));
    assert_eq!(Wide::ZERO.activation(), (Wide::ZERO, Wide::ONE.divide(2)));
}

#[test]
fn initialization_loss_and_every_partial_fit_the_shorter_enclosures() {
    for seed in [0, 421, 839559434, u32::MAX] {
        let high = initial::draw_weights::<Wide>(seed);
        let low = initial::weights(seed);
        assert_eq!(high.len(), PARAMETERS);
        for (&narrow, &wide) in high.iter().zip(&low) {
            verify_nesting(wide, narrow);
            assert!(narrow.upper - narrow.lower < Fixed::from_short(1));
        }
        if seed != 421 {
            continue;
        }
        let rows = [[0, 0, 0], [18, 79, 0], [12, 5, 17], [96, 96, 95]];
        let precise = State::evaluate(&high, &rows).unwrap();
        let ordinary = Network::new(&low).training(&rows);
        verify_nesting(ordinary.loss, precise.loss);
        let run = Run::for_task(&Cfg::fast(4, seed), Task::Addition, Architecture::Tied);
        let mut model = VersionTwo::new(&run.model, PARAMETERS);
        let mut scratch = run.model.scratch();
        let mut gradient = vec![0.0; PARAMETERS];
        let loss = model.gradient(&run.model, &run.w, &rows, &mut scratch, &mut gradient);
        assert!((precise.loss.lower.approximate() - loss / 4.0).abs() < 1e-11);
        for ((narrow, wide), measured) in precise.gradient.iter().zip(ordinary.gradient).zip(gradient) {
            verify_nesting(wide, *narrow);
            assert!((narrow.lower.approximate() - measured / 4.0).abs() < 1e-10);
        }
    }
}

#[test]
fn the_energy_drop_cancels_a_common_loss_and_accounts_for_the_square() {
    let state = |loss, change| State {
        loss: Wide::binary(loss),
        gradient: vec![Wide::binary(change)],
        square: Wide::binary(change).square(),
    };
    let result = payment(&state(1.0, 1.0), &state(4.0, -0.5), &state(0.0, 0.0), &state(0.0, 0.0));
    assert_eq!(result.drop, Wide::binary(12.625));
    assert_eq!(result.remainder, Wide::binary(12.375));
    assert_eq!(result.slack, Wide::binary(0.28125));
    assert_eq!(result.surplus, Wide::binary(12.09375));
}
