use super::characters::{Coefficient, Wave};
use super::*;

#[test]
fn a_single_positive_character_selects_the_sum_on_every_input() {
    for frequency in 1..=PAIRS {
        let wave = Wave::new(frequency);
        let mut profile = [0.0; P];
        wave.add(Coefficient { real: 0.5, imaginary: 0.0 }, &mut profile);
        assert!(margin(&profile) > 0.0);
        for left in 0..P {
            for right in 0..P {
                let sum = (left + right) % P;
                let value = profile[sum];
                let predicted = profile[left] * profile[right]
                    - (std::f64::consts::TAU * ((frequency * left) % P) as f64 / P as f64).sin()
                        * (std::f64::consts::TAU * ((frequency * right) % P) as f64 / P as f64).sin();
                assert!((value - predicted).abs() < 1e-12);
            }
        }
    }
}

#[test]
fn projection_is_unchanged_if_the_answer_is_hidden_until_scoring() {
    let row: Profile = std::array::from_fn(|class| ((class * 13 + 7) % 41) as f64);
    let waves = [1, 2, 23, 47].map(Wave::new);
    let project_row = |values: &Profile| {
        let mut projection = [0.0; P];
        for wave in &waves {
            wave.add(wave.transform(values), &mut projection);
        }
        projection
    };
    let original = project_row(&row);
    for answer in 0..P {
        let aligned = std::array::from_fn(|offset| row[(answer + offset) % P]);
        let recovered = project_row(&aligned);
        for offset in 0..P {
            assert!((recovered[offset] - original[(answer + offset) % P]).abs() < 1e-12);
        }
    }
}

#[test]
fn centered_one_hot_has_equal_fourier_pairs_and_unit_margin() {
    let profile: Profile = std::array::from_fn(|offset| f64::from(offset == 0) - 1.0 / P as f64);
    let modes = ranked_modes(&profile, &profile, &[[0.0; P]; WIDTH]);
    for mode in &modes {
        assert!((mode.average.real - 1.0 / P as f64).abs() < 1e-14);
        assert!(mode.average.imaginary.abs() < 1e-14);
    }
    let results = project(&[profile], &modes).unwrap();
    assert_eq!(results.last().unwrap().retained, 1);
    assert!((results.last().unwrap().margin - 1.0).abs() < 1e-13);
}

#[test]
fn the_even_and_odd_bound_allows_different_rows_to_set_the_two_extremes() {
    let mut rows = [[0.0; P]; 2];
    rows[0][0] = 2.0;
    rows[1][0] = 4.0;
    rows[1][1] = 1.5;
    rows[1][P - 1] = -1.5;
    assert_eq!(parity_bound(&rows), 0.5);
    assert_eq!(margin(&rows[0]), 2.0);
    assert_eq!(margin(&rows[1]), 2.5);
    let profile = mean(&rows);
    let worst = rows.iter().map(|row| oscillation(row, &profile)).fold(0.0, f64::max);
    assert_eq!(margin(&profile) - worst, 0.5);
}
