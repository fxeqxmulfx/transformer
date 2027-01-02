use super::*;
use std::f64::consts::TAU;

#[test]
fn exact_moments_include_the_rank_one_extreme() {
    assert_eq!(moment(&[[1; P]; P]), (P as u128).pow(16));
    assert_eq!(moment(&[[0; P]; P]), 0);
    let mut permutation = [[0; P]; P];
    for (index, row) in permutation.iter_mut().enumerate() {
        row[(index + 1) % P] = 1;
    }
    assert_eq!(moment(&permutation), P as u128);
    for integer in 1_u128..=P as u128 {
        let power = integer.pow(16);
        assert_eq!(twice_norm_upper(power), 2 * integer);
        if integer < P as u128 {
            assert_eq!(twice_norm_upper(power + 1), 2 * integer + 1);
        }
    }
}

#[test]
fn every_choice_of_two_pairs_has_two_distinct_conjugate_rivals() {
    let mut checked = 0;
    for first in 1..=PAIRS {
        let inverse = (1..P).find(|number| number * first % P == 1).unwrap();
        for second in first + 1..=PAIRS {
            let product = inverse * second % P;
            let ratio = product.min(P - product);
            let (left, right, weight) = rivals(ratio).unwrap();
            assert!((5..=20).contains(&weight));
            let offsets = [left, right].map(|residue| residue * inverse % P);
            assert!(!offsets.contains(&0));
            assert_ne!(offsets[0], offsets[1]);
            assert_ne!(offsets[0], P - offsets[1]);
            for frequency in [first, second] {
                let [left, right] = offsets.map(|offset| square_distance(offset * frequency));
                assert!(weight * left + (25 - weight) * right <= 25 * 53);
                let [left, right] =
                    offsets.map(|offset| 1.0 - (TAU * (offset * frequency % P) as f64 / P as f64).cos());
                assert!(weight as f64 * left + (25 - weight) as f64 * right < 25.0 * 0.1113);
            }
            checked += 1;
        }
    }
    assert_eq!(checked, 1128);
}

#[test]
fn integer_loss_estimates_are_conservative_over_the_whole_mass_range() {
    for mass in 640..=1820 {
        for pairs in [1, 2] {
            let (factor, scale) = if pairs == 1 { (2.0, 0.0021) } else { (2.5, 0.1113) };
            let exact = (factor * (-scale * mass as f64 / 10.0).exp()).ln_1p();
            let estimate = loss_lower(mass, pairs) as f64 / SCALE as f64;
            assert!(0.0 < estimate && estimate < exact);
            assert!(estimate > 0.9 * exact);
        }
    }
}

#[test]
fn seed_421_mask_certifies_the_two_pair_floor_without_reading_weights() {
    let (training, _) = Task::Addition.split(421);
    let result = bound(&training);
    assert_eq!(result.sum_squares, 230872);
    assert_eq!(result.left_moment, 1_110_442_296_782_729_064_641);
    assert_eq!(result.right_moment, 900_219_306_762_532_412_161);
    assert_eq!(result.mass_tenths, 741);
    assert_eq!(loss_lower(result.mass_tenths, 2), 654_593_349_232_524);
}
