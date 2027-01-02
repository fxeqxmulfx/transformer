use super::*;
use crate::data::Task;

fn mixture(wrong: f64) -> Vec<Mass> {
    (0..P * P)
        .map(|index| {
            let answer = (index / P + index % P) % P;
            let mut row = [wrong / (P - 1) as f64; P];
            row[answer] = 1.0 - wrong;
            quantize(&row, &row).unwrap()
        })
        .collect()
}

#[test]
fn equal_wrong_mass_on_every_pair_permits_a_uniform_certificate() -> Outcome {
    let (training, _) = Task::Addition.split(421);
    let probabilities = mixture(0.1);
    let result = estimate(&training, &probabilities)?;
    let expected = P as u128 * probabilities[0][0];
    assert!(result.nuclear >= expected);
    assert!(decimal(result.nuclear - expected) < 1e-4);
    assert!(decimal(result.interaction) < 0.005);
    assert!((0.1999..0.205).contains(&decimal(result.upper)));
    assert!((0.0..0.35).contains(&decimal(result.pattern.mixing)));
    assert!(decimal(result.pattern.balance) > 0.999);
    assert_eq!(result.upper, result.pattern.bound(result.interaction));
    Ok(())
}

#[test]
fn one_unobserved_tie_disables_the_certificate_even_with_perfect_training() -> Outcome {
    let (training, held) = Task::Addition.split(421);
    let mut probabilities = mixture(0.0);
    let [left, right, answer] = held[0].map(|value| value as usize);
    let changed = &mut probabilities[left * P + right];
    changed[answer] = SCALE / 2;
    changed[(answer + 1) % P] = SCALE / 2;
    let result = estimate(&training, &probabilities)?;
    assert_eq!(result.pattern.training_maximum, 0);
    assert_eq!(result.pattern.weighted_error, 0);
    assert!(result.upper >= SCALE / 2);
    Ok(())
}

#[test]
fn incomplete_or_repeated_training_patterns_are_rejected() {
    let (mut training, _) = Task::Addition.split(421);
    let probabilities = mixture(0.0);
    training.push(training[0]);
    assert!(Pattern::measure(&training, &probabilities).is_err());
    training.pop();
    training[0][2] = (training[0][2] + 1) % P as u32;
    assert!(Pattern::measure(&training, &probabilities).is_err());
    training[0][2] = (training[0][2] + P as u32 - 1) % P as u32;
    training.retain(|row| row[0] != 0);
    assert!(Pattern::measure(&training, &probabilities).is_err());
}

#[test]
fn certificate_rejects_an_incorrect_majority_or_a_broken_transform() -> Outcome {
    let mut row = [0.0; P];
    row[0] = 1.0;
    assert!(quantize(&row, &[0.0; P]).is_err());
    let mut scores = [0.0; P];
    scores[1] = 1.0;
    assert!(quantize(&row, &scores).is_err());
    let mut characters = fixed::Characters::propose()?;
    assert!(characters.error < 32);
    characters.phases[1] = fixed::Coordinate::default();
    assert!(fixed::Characters::check(characters.phases).is_err());
    let mut identity = vec![[fixed::Coordinate::default(); P]; P];
    for (index, row) in identity.iter_mut().enumerate() {
        row[index].real = SCALE as i128;
    }
    assert_eq!(fixed::orthogonality(&identity)?, 0);
    identity[1] = identity[0];
    assert!(fixed::orthogonality(&identity).is_err());
    Ok(())
}

#[test]
fn row_decomposition_bounds_known_nuclear_norms_exactly() -> Outcome {
    let mut identity = vec![[fixed::Coordinate::default(); P]; P];
    for (index, row) in identity.iter_mut().enumerate() {
        row[index].real = SCALE as i128;
    }
    let mut matrix = vec![[fixed::Coordinate::default(); P]; P];
    for (index, row) in matrix.iter_mut().enumerate() {
        row[index].imaginary = (SCALE * SCALE) as i128;
    }
    assert_eq!(fixed::nuclear_upper(&matrix, &identity)?, P as u128 * SCALE);
    matrix.fill([fixed::Coordinate::default(); P]);
    matrix[0][0].real = (3 * SCALE * SCALE) as i128 / 8;
    matrix[0][2].imaginary = (4 * SCALE * SCALE) as i128 / 8;
    assert_eq!(fixed::nuclear_upper(&matrix, &identity)?, 5 * SCALE / 8);
    Ok(())
}
