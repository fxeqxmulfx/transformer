//! Test whether the downstream waves carry a change made in the earlier characters.
//! The estimator and the interventions use disjoint denominators for every quotient.

use super::function::{Basis, Spectrum, functions_of, projected};
use super::network::{Change, Network, Pairs};
use crate::Result;
use crate::analysis::{shape_of, weights_of};
use crate::data::Random;
use crate::model::P as MODULUS;
use std::path::Path;

const FIT: usize = 24;
const TEST: usize = 8;

struct Measurement {
    joint: Vec<f32>,
    downstream: Vec<f32>,
    original: usize,
    shifted: usize,
}

/// Each joint row concatenates the state at the denominator and the 97 states at the shift.
/// Downstream, average over shifts so a change can be predicted from the quotient alone.
fn measure(network: &Network, pairs: &Pairs, change: &Change, factor: usize, fit: bool) -> Measurement {
    let width = network.shape.width;
    let rows = network.fold(
        4,
        pairs,
        change,
        |_| Measurement {
            joint: vec![0.0; if fit { width * (MODULUS + 1) } else { 0 }],
            downstream: vec![0.0; width],
            original: 0,
            shifted: 0,
        },
        |means, pass| {
            let count = pairs.0[pass.x].len() as f32;
            if fit {
                for (sum, value) in means.joint.iter_mut().zip(pass.states_b[6].iter().chain(&pass.states[6])) {
                    *sum += value / count;
                }
            }
            for state in pass.states[7].chunks_exact(width) {
                for (sum, value) in means.downstream.iter_mut().zip(state) {
                    *sum += value / (count * MODULUS as f32);
                }
            }
            if pass.x == 0 {
                return;
            }
            for (shift, scores) in pass.scores.chunks_exact(MODULUS).enumerate() {
                let winner = (0..MODULUS).max_by(|&left, &right| scores[left].total_cmp(&scores[right])).unwrap();
                if scores.iter().filter(|&&score| score == scores[winner]).count() == 1 {
                    means.original += usize::from(winner == (pass.x + shift) % MODULUS);
                    means.shifted += usize::from(winner == (pass.x * factor + shift) % MODULUS);
                }
            }
        },
    );
    Measurement {
        joint: rows.iter().flat_map(|row| row.joint.iter().copied()).collect(),
        downstream: rows.iter().flat_map(|row| row.downstream.iter().copied()).collect(),
        original: rows.iter().map(|row| row.original).sum(),
        shifted: rows.iter().map(|row| row.shifted).sum(),
    }
}

fn difference(values: &[f32], factor: usize) -> Vec<f32> {
    let width = values.len() / MODULUS;
    values
        .iter()
        .enumerate()
        .map(|(index, old)| {
            let quotient = index / width;
            values[quotient * factor % MODULUS * width + index % width] - old
        })
        .collect()
}

fn turn(joint: &[f32], width: usize, factor: usize) -> Change {
    let difference = difference(joint, factor);
    let mut denominator = Vec::new();
    let mut shift = Vec::new();
    for row in difference.chunks_exact((MODULUS + 1) * width) {
        denominator.extend_from_slice(&row[..width]);
        shift.extend_from_slice(&row[width..]);
    }
    Change { shift_b: vec![(6, denominator)], shift_c: vec![(6, shift)], ..Change::default() }
}

/// The same correction for every shift at a fixed quotient. Permuting rows preserves its norm.
fn correction(prediction: &[f32], permute: bool) -> Vec<f32> {
    let width = prediction.len() / MODULUS;
    let mut order: Vec<_> = (0..MODULUS).collect();
    if permute {
        Random(2026).shuffle(&mut order[1..]);
    }
    let mut changes = Vec::with_capacity(MODULUS * prediction.len());
    for quotient in order {
        let row = &prediction[quotient * width..(quotient + 1) * width];
        for _ in 0..MODULUS {
            changes.extend(row.iter().map(|value| -value));
        }
    }
    changes
}

fn agreement(clean: &[f32], changed: &[f32], prediction: &[f32]) -> (f64, f64) {
    let mut actual_power = 0.0;
    let mut predicted_power = 0.0;
    let mut inner = 0.0;
    let mut residual = 0.0;
    for ((&before, &after), &expected) in clean.iter().zip(changed).zip(prediction) {
        let actual = f64::from(after) - f64::from(before);
        let predicted = f64::from(expected);
        actual_power += actual * actual;
        predicted_power += predicted * predicted;
        inner += actual * predicted;
        residual += (actual - predicted).powi(2);
    }
    (inner / (actual_power * predicted_power).sqrt(), residual / actual_power)
}

pub(super) fn run(arguments: &[String]) -> Result<()> {
    let [directory, update, options @ ..] = arguments else { return Err("expected DIRECTORY UPDATE".into()) };
    let sparse = options == ["--sparse"];
    if !sparse && !options.is_empty() {
        return Err("expected DIRECTORY UPDATE [--sparse]".into());
    }
    let directory = Path::new(directory);
    let (shape, seed) = shape_of(directory)?;
    if shape.layers != 4 {
        return Err("expected four blocks".into());
    }
    let network = Network::new(&weights_of(directory, update.parse()?, shape)?, shape);
    let mut fit = Pairs::drawn(FIT + TEST, 2026);
    let test = Pairs(fit.0.iter_mut().map(|row| row.split_off(FIT)).collect());
    let fit = measure(&network, &fit, &Change::default(), 1, true);
    let characters = Spectrum::of(&fit.joint, Basis::Characters).holding(0.99);
    let spectrum = Spectrum::of(&fit.downstream, Basis::Waves);
    let waves = if sparse { spectrum.order()[..8].to_vec() } else { spectrum.holding(0.90) };
    let joint = projected(&fit.joint, &functions_of(Basis::Characters, &characters));
    let downstream = projected(&fit.downstream, &functions_of(Basis::Waves, &waves));
    let clean = measure(&network, &test, &Change::default(), 1, false);
    let total = (MODULUS - 1) * TEST * MODULUS;
    println!(
        "seed {seed} update {update} total {total} correct {} characters {characters:?} waves {waves:?}",
        clean.original
    );
    if sparse {
        println!("factor\twaves\tcharacters\tpermuted\twave_energy\tcharacter_energy\trescaled_characters");
    } else {
        println!("factor\tshifted\toriginal_after_turn\tcosine\trelative_error\trestored\tpermuted\tcorrection_alone");
    }
    for factor in [2, 5] {
        let mut change = turn(&joint, shape.width, factor);
        let prediction = difference(&downstream, factor);
        let mut corrected = |values: &[f32], permute| {
            change.shift_c.truncate(1);
            change.shift_c.push((7, correction(values, permute)));
            measure(&network, &test, &change, factor, false).original
        };
        let restored = corrected(&prediction, false);
        let permuted = corrected(&prediction, true);
        if sparse {
            let order = Spectrum::of(&fit.downstream, Basis::Characters).order();
            let projection = projected(&fit.downstream, &functions_of(Basis::Characters, &order[..8]));
            let mut alternative = difference(&projection, factor);
            let other = corrected(&alternative, false);
            let wave_energy = super::function::power(&prediction);
            let character_energy = super::function::power(&alternative);
            let scale = (wave_energy / character_energy).sqrt() as f32;
            alternative.iter_mut().for_each(|value| *value *= scale);
            let rescaled = corrected(&alternative, false);
            println!("{factor}\t{restored}\t{other}\t{permuted}\t{wave_energy:.6}\t{character_energy:.6}\t{rescaled}");
            continue;
        }
        change.shift_c.truncate(1);
        let moved = measure(&network, &test, &change, factor, false);
        let (cosine, error) = agreement(&clean.downstream, &moved.downstream, &prediction);
        let alone = Change { shift_c: vec![(7, correction(&prediction, false))], ..Change::default() };
        let alone = measure(&network, &test, &alone, factor, false).original;
        println!(
            "{factor}\t{}\t{}\t{cosine:.6}\t{error:.6}\t{restored}\t{permuted}\t{alone}",
            moved.shifted, moved.original
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn additive_correction_cancels_the_turn_and_permutation_keeps_energy() {
        let wave = functions_of(Basis::Waves, &[7])[0].iter().map(|&value| value as f32).collect::<Vec<_>>();
        let predicted = difference(&wave, 5);
        let own = correction(&predicted, false);
        let other = correction(&predicted, true);
        assert_ne!(own, other);
        for quotient in 0..MODULUS {
            for &change in &own[quotient * MODULUS..(quotient + 1) * MODULUS] {
                assert!((wave[quotient * 5 % MODULUS] + change - wave[quotient]).abs() < 1e-6);
            }
        }
        let energy = |changes: &[f32]| changes.iter().map(|&value| f64::from(value).powi(2)).sum::<f64>();
        assert!((energy(&own) - energy(&other)).abs() < 1e-8);
    }
}
