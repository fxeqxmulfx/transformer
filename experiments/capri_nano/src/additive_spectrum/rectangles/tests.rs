use super::*;

fn addition<const SIZE: usize>() -> Vec<usize> {
    (0..SIZE * SIZE).map(|index| (index / SIZE + index % SIZE) % SIZE).collect()
}

#[test]
fn strict_winning_class_excludes_ties_and_ignores_padding() {
    let mut scores = [0.0; Q];
    assert!(winner(&scores).is_err());
    scores[5] = 2.0;
    scores[P..].fill(f64::NAN);
    assert_eq!(winner(&scores).unwrap(), 5);
    scores[6] = 2.0;
    assert!(winner(&scores).is_err());
    scores[6] = f64::NAN;
    assert!(winner(&scores).is_err());
}

#[test]
fn every_ternary_table_matches_direct_rectangle_enumeration() {
    let training = [[0, 0, 0], [0, 1, 1], [1, 1, 2], [2, 1, 0], [2, 2, 1]];
    let answers = addition::<3>();
    for mut encoded in 0..3_usize.pow(9) {
        let mut winners = [0; 9];
        for value in &mut winners {
            *value = encoded % 3;
            encoded /= 3;
        }
        let mut direct = [0; 9];
        for first in 0..3 {
            for second in 0..first {
                for left in 0..3 {
                    for right in 0..left {
                        let corners = [first * 3 + left, second * 3 + right, second * 3 + left, first * 3 + right];
                        let [top, bottom, other_top, other_bottom] = corners.map(|index| winners[index]);
                        if (top + bottom) % 3 != (other_top + other_bottom) % 3 {
                            for index in corners {
                                direct[index] += 1;
                            }
                        }
                    }
                }
            }
        }
        let counts = incident::<3>(&winners);
        assert_eq!(counts, direct);
        for (anchor, count) in counts.into_iter().enumerate() {
            let errors = (0..9).filter(|&index| reconstruct::<3>(&winners, anchor, index) != winners[index]).count();
            assert_eq!(count, errors);
        }
        let result = estimate::<3>(&winners, &training).unwrap();
        let wrong = (0..9).filter(|&index| winners[index] != answers[index]).count();
        assert_eq!(result.training_errors == 0 && result.violations == 0, wrong == 0);
        if let Some((anchor, count)) = result.accepted {
            assert_eq!(count, wrong);
            for (index, &answer) in answers.iter().enumerate() {
                assert_eq!(reconstruct::<3>(&winners, anchor, index), answer);
            }
        } else {
            assert!(wrong >= 3);
        }
    }
}

#[test]
fn one_mistake_hits_the_exact_gap_and_a_disconnected_mask_is_rejected() {
    let mut winners = addition::<P>();
    let training = crate::data::Task::Addition.split(421).0;
    let result = estimate::<P>(&winners, &training).unwrap();
    assert_eq!(result.violations, 0);
    winners[17 * P + 29] = 47;
    let result = estimate::<P>(&winners, &training).unwrap();
    assert_eq!(result.violations, (P - 1).pow(2));
    assert_eq!(result.accepted.unwrap().1, 1);
    assert!(estimate::<P>(&winners, &training[..1]).is_err());
    assert!(estimate::<P>(&winners, &[training[0], training[0]]).is_err());
}

#[test]
fn a_mistake_in_every_row_can_prevent_all_anchors() {
    let mut winners = addition::<P>();
    for index in 0..P {
        winners[index * P + index] = (2 * index + 1) % P;
    }
    let training = crate::data::Task::Addition.split(42).0;
    let result = estimate::<P>(&winners, &training).unwrap();
    assert_eq!(result.accepted, None);
}
