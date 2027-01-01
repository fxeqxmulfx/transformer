use super::*;
use crate::data::{Random, Task};
use crate::model::{EPS, Q};
use crate::train::{Cfg, Run};

const ROWS: [Row; 4] = [[0, 1, 0], [3, 20, 5], [9, 9, 1], [12, 3, 4]];

fn normalize(vector: &mut [f64]) {
    let square: f64 = vector.iter().map(|value| value * value).sum();
    let divisor = (EPS + square / vector.len() as f64).sqrt();
    for value in vector {
        *value /= divisor;
    }
}

// Scalar calculation, explicitly summing contributions from each input channel.
fn reference(weights: &[f64], [numerator, denominator, _]: Row) -> Vec<f64> {
    let mut table = weights[..97 * 32].to_vec();
    for row in table.as_chunks_mut::<32>().0 {
        normalize(row);
    }
    let left = &table[numerator as usize * 32..];
    let right = &table[denominator as usize * 32..];
    let mut state = [0.0; 32];
    for channel in (0..32).step_by(2) {
        state[channel] = (left[channel] - right[channel + 1]) / 2.0_f64.sqrt();
        state[channel + 1] = (left[channel + 1] + right[channel]) / 2.0_f64.sqrt();
    }
    for layer in weights[97 * 32..].as_chunks::<{ 32 * 32 }>().0 {
        let mut branch = [0.0; 32];
        for (input, column) in state.iter().zip(layer.as_chunks::<32>().0) {
            let length = column.iter().map(|value| value.powi(2)).sum::<f64>().sqrt();
            if length > 0.0 {
                for output in 0..32 {
                    branch[output] += input * column[output] / length;
                }
            }
        }
        for value in &mut branch {
            *value = 6.0 * (*value / 6.0).tanh() / (1.0 + (-*value).exp());
        }
        normalize(&mut branch);
        for channel in 0..32 {
            state[channel] += branch[channel] / 2.0;
        }
    }
    table
        .as_chunks::<32>()
        .0
        .iter()
        .map(|row| row.iter().zip(state).map(|(value, hidden)| value * hidden).sum())
        .collect()
}

#[test]
fn normalized_columns_and_tied_logits_match_scalar_reference() {
    let configuration = Cfg::fast(4, 421);
    let mut run = Run::for_task(&configuration, Task::Division, true);
    let original = Run::new(&configuration);
    assert_eq!(run.w.len(), 7200);
    for (weight, previous) in run.w.iter().zip(original.w) {
        assert!((weight * 2.0_f64.sqrt() - previous).abs() < 1e-15);
    }
    let mut version = VersionTwo::new(&run.model);
    let mut scratch = run.model.scratch();
    let mut gradient = vec![0.0; run.w.len()];
    let start = P * 32;
    run.w[start..start + 32].fill(0.0);
    version.gradient(&run.model, &run.w, &ROWS, &mut scratch, &mut gradient);
    assert_eq!(&gradient[start..start + 32], &[0.0; 32]);
    for (row, scores) in ROWS.into_iter().zip(scratch.z.as_chunks::<Q>().0) {
        for (expected, actual) in reference(&run.w, row).iter().zip(scores) {
            assert!((expected - actual).abs() < 1e-11);
        }
    }
}

#[test]
fn cross_entropy_gradient_matches_differences_in_each_parameter_group() {
    let run = Run::for_task(&Cfg::fast(4, 421), Task::Division, true);
    let mut version = VersionTwo::new(&run.model);
    let mut scratch = run.model.scratch();
    let mut gradient = vec![0.0; run.w.len()];
    version.gradient(&run.model, &run.w, &ROWS, &mut scratch, &mut gradient);
    let mut random = Random(721);
    let boundaries = [0, 3104, 4128, 5152, 6176, 7200];
    for pair in boundaries.windows(2) {
        let range = pair[0]..pair[1];
        for _ in 0..3 {
            let direction = random.normals(range.len(), 0.03);
            let predicted: f64 =
                gradient[range.clone()].iter().zip(&direction).map(|(change, value)| change * value).sum();
            let mut loss = |distance: f64| {
                let mut trial = run.w.clone();
                for (weight, value) in trial[range.clone()].iter_mut().zip(&direction) {
                    *weight += distance * value;
                }
                version.prepare(&trial, run.model.d);
                version.forward(&run.model, &ROWS, &mut scratch);
                run.model.cross_entropy_cotangent(&ROWS, &mut scratch)
            };
            let measured = (loss(1e-5) - loss(-1e-5)) / 2e-5;
            assert!((measured - predicted).abs() < 1e-7 * (1.0 + predicted.abs()), "{measured} vs {predicted}");
        }
    }
}

#[test]
#[ignore = "requires the seed-421 addition checkpoint"]
fn addition_checkpoint_solves_every_pair_with_scalar_readout() {
    let bytes = std::fs::read("runs/addition-seed-421/addition-v2-421-747.bin").unwrap();
    assert_eq!(bytes.len(), 7200 * 8);
    let weights: Vec<_> = bytes.as_chunks::<8>().0.iter().copied().map(f64::from_le_bytes).collect();
    for left in 0..97 {
        for right in 0..97 {
            let answer = (left + right) % 97;
            let logits = reference(&weights, [left, right, answer]);
            for (candidate, score) in logits.iter().enumerate() {
                if candidate != answer as usize {
                    assert!(logits[answer as usize] > *score, "wrong sum for {left} + {right}");
                }
            }
        }
    }
}
