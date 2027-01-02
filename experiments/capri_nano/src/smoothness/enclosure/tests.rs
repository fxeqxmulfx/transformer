use super::interval::{Interval, SCALE};
use super::network::{Network, line_gradient, taylor_gradient};
use super::{PARAMETERS, initial};
use crate::data::{Random, Task, initial_with_variance};
use crate::model::VersionTwo;
use crate::train::{Architecture, Cfg, Run};

fn middle(value: Interval) -> f64 {
    (value.lower() + value.upper()) as f64 / (2.0 * SCALE as f64)
}

fn contains(value: Interval, units: i128) -> bool {
    value.lower() <= units && units <= value.upper()
}

#[test]
fn a_tie_cannot_certify_a_strictly_better_rival_in_a_box() {
    let mut weights = vec![0.0; PARAMETERS];
    assert!(super::witness_lower(&weights, [2, 5, 7], 8).unwrap() <= 0);
    weights[0] = f64::NAN;
    assert!(super::witness_lower(&weights, [2, 5, 7], 8).is_err());
    assert!(super::witness_lower(&weights[1..], [2, 5, 7], 8).is_err());
}

#[test]
fn signed_endpoint_products_match_independent_integer_arithmetic() {
    // The low parts here fit in one signed 128-bit product. The integer
    // parts place the full product well beyond 128 bits.
    let mut random = Random(1205);
    for _ in 0..20_000 {
        let integer_left = i128::from(random.next() % 10_000) - 5000;
        let integer_right = i128::from(random.next() % 10_000) - 5000;
        let fraction_left = i128::from(random.next() as i64);
        let fraction_right = i128::from(random.next() as i64);
        let left = Interval::point(integer_left * SCALE + fraction_left);
        let right = Interval::point(integer_right * SCALE + fraction_right);
        let exact =
            integer_left * integer_right * SCALE + integer_left * fraction_right + integer_right * fraction_left;
        let rest = fraction_left * fraction_right;
        assert_eq!(left * right, Interval::new(exact + rest.div_euclid(SCALE), exact - (-rest).div_euclid(SCALE)));
    }
    let endpoints = [-2 * SCALE, -SCALE / 2, 0, SCALE / 4, SCALE];
    let intervals: Vec<_> = endpoints
        .iter()
        .flat_map(|&lower| {
            endpoints.iter().filter(move |&&upper| upper >= lower).map(move |&upper| Interval::new(lower, upper))
        })
        .collect();
    for &left in &intervals {
        for &right in &intervals {
            let mut extremes = Vec::new();
            for first in [left.lower(), left.upper()] {
                for second in [right.lower(), right.upper()] {
                    extremes.push((first / 4) * (second / (SCALE / 4)));
                }
            }
            assert_eq!(left * right, Interval::new(*extremes.iter().min().unwrap(), *extremes.iter().max().unwrap()));
        }
    }
}

#[test]
fn exact_zeros_subnormals_and_rounding_outward() {
    assert_eq!(Interval::binary(-0.0), Interval::ZERO);
    assert_eq!(Interval::binary(f64::from_bits(1)), Interval::new(0, 1));
    assert_eq!(Interval::binary(-f64::MIN_POSITIVE), Interval::new(-1, 0));
    assert_eq!(Interval::binary(-1.25), Interval::point(-5 * SCALE / 4));
    assert_eq!(Interval::binary(2.0_f64.powi(-97)), Interval::new(0, 1));
    assert_eq!(Interval::binary(-3.0 * 2.0_f64.powi(-97)), Interval::new(-2, -1));
    assert_eq!(Interval::new(-3, 7).divide(2), Interval::new(-2, 4));
    assert_eq!(Interval::new(-SCALE, 2 * SCALE).square(), Interval::new(0, 4 * SCALE));
}

#[test]
fn arithmetic_and_series_identities_overlap() {
    for exponent in -24_i32..=12 {
        let value = Interval::point(1 << (96 + exponent));
        assert!(contains(value.reciprocal() * value, SCALE));
        assert!(contains(value.inverse_root().square() * value, SCALE));
        let logarithm = value.logarithm();
        let comparison = Interval::point(2 * SCALE).logarithm().times(i128::from(exponent.abs()));
        let difference = if exponent >= 0 { logarithm - comparison } else { logarithm + comparison };
        assert!(contains(difference, 0));
        assert!(logarithm.upper() - logarithm.lower() < 20_000);
    }
    for numerator in 1..=160 {
        let argument = Interval::point(SCALE * numerator / 8);
        let recovered = argument.decay().logarithm() + argument;
        assert!(contains(recovered, 0));
        assert!(recovered.upper() - recovered.lower() < SCALE / 1_000_000_000_000);
        assert!(contains(argument.sigmoid() + (-argument).sigmoid(), SCALE));
    }
    assert_eq!(Interval::point(96 * SCALE).decay(), Interval::new(0, 1));
    assert!(contains(Interval::ZERO.activation().0, 0));
    assert!(contains(Interval::ZERO.activation().1, SCALE / 2));
}

#[test]
fn real_initial_stream_matches_binary_model_on_every_group() {
    for seed in [0, 421, 839559434, u32::MAX] {
        let binary = initial_with_variance(seed, PARAMETERS, 1.0 / 32.0);
        let real = initial::weights(seed);
        assert_eq!(real.len(), PARAMETERS);
        for (value, bound) in binary.iter().zip(real) {
            assert!((value - middle(bound)).abs() < 2e-15);
            assert!(bound.upper() - bound.lower() < SCALE / 1_000_000_000_000_000_000);
        }
    }
}

#[test]
fn real_forward_and_reverse_agree_with_kernite_on_small_batch() {
    let run = Run::for_task(&Cfg::fast(4, 421), Task::Addition, Architecture::Tied);
    let weights: Vec<_> = run.w.iter().map(|&value| Interval::binary(value)).collect();
    let mut model = VersionTwo::new(&run.model, PARAMETERS);
    let mut scratch = run.model.scratch();
    let mut gradient = vec![0.0; PARAMETERS];
    let rows = [[0, 0, 0], [18, 79, 0], [12, 5, 17], [96, 96, 95]];
    let loss = model.gradient(&run.model, &run.w, &rows, &mut scratch, &mut gradient);
    let verified = Network::new(&weights).training(&rows);
    assert!((middle(verified.loss) - loss / 4.0).abs() < 1e-11);
    assert_eq!(verified.gradient.len(), PARAMETERS);
    for (bound, measured) in verified.gradient.iter().zip(gradient) {
        assert!((middle(*bound) - measured / 4.0).abs() < 1e-10);
        assert!(bound.upper() - bound.lower() < SCALE / 1_000_000_000_000_000);
    }
}

#[test]
fn identically_zero_network_ties_every_class_with_zero_gradient() {
    let model = Network::new(&[Interval::ZERO; PARAMETERS]);
    let rows = Task::Addition.split(421).0;
    let evaluation = model.training(&rows[..4]);
    assert_eq!(evaluation.predictions.failed, 4);
    assert_eq!(evaluation.predictions.minimum, Some(Interval::ZERO));
    assert_eq!(evaluation.loss, Interval::point(97 * SCALE).logarithm());
    assert!(evaluation.gradient.iter().all(|&value| value == Interval::ZERO));
}

#[test]
fn segment_derivatives_cover_all_gradient_secants_and_agree_at_the_center() {
    let rows = [[0, 0, 0], [18, 79, 0], [12, 5, 17], [96, 96, 95]];
    let center = initial::weights(421);
    let direction: Vec<_> =
        (0..PARAMETERS).map(|index| Interval::point(((index % 11) as i128 - 5) * (SCALE >> 33))).collect();
    let (recorded, slopes) = line_gradient(&center, &direction, &rows).unwrap();
    let (taylor_center, derivatives) = taylor_gradient(&center, &direction, &rows).unwrap();
    let evaluate = |numerator: i128| {
        let weights: Vec<_> = center
            .iter()
            .zip(&direction)
            .map(|(&weight, &change)| weight + change * Interval::point(numerator * (SCALE / 2)))
            .collect();
        Network::new(&weights).training(&rows).gradient
    };
    for (index, expected) in evaluate(0).iter().enumerate() {
        for computed in [recorded[index], taylor_center[index]] {
            assert!(computed.lower() <= expected.upper() && expected.lower() <= computed.upper());
        }
    }
    let mut previous = evaluate(-2);
    for position in -1..=2 {
        let current = evaluate(position);
        for (index, (&left, &right)) in previous.iter().zip(&current).enumerate() {
            let secant = (right - left).times(2);
            for slope in [slopes[index], derivatives[index]] {
                assert!(slope.lower() <= secant.upper() && secant.lower() <= slope.upper());
            }
        }
        previous = current;
    }
    assert!(slopes.iter().any(|slope| slope.lower() > SCALE >> 30 || slope.upper() < -(SCALE >> 30)));
    let total_width = |values: &[Interval]| values.iter().map(|value| value.upper() - value.lower()).sum::<i128>();
    assert!(total_width(&derivatives) * 100 < total_width(&slopes));
}

#[test]
fn a_zero_direction_leaves_every_segment_derivative_zero() {
    let center = initial::weights(421);
    let (_, slopes) = line_gradient(&center, &[Interval::ZERO; PARAMETERS], &[[23, 32, 55]]).unwrap();
    assert!(slopes.iter().all(|&slope| slope == Interval::ZERO));
    let (_, derivatives) = taylor_gradient(&center, &[Interval::ZERO; PARAMETERS], &[[23, 32, 55]]).unwrap();
    assert!(derivatives.iter().all(|&slope| slope == Interval::ZERO));
}
