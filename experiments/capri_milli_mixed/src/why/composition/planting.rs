//! Matched perturbations of the initial token table for the frequency selection study.

use crate::analysis::logs;
use crate::data::Random;
use crate::model::P as MODULUS;
use std::f64::consts::TAU;

fn frequencies(seed: u64, task: &str) -> Vec<usize> {
    let logarithms = logs();
    let mut random = Random(seed ^ 0x7371756172657301);
    let (mut squares, mut others): (Vec<_>, Vec<_>) =
        (1..=MODULUS / 2).partition(|&frequency| logarithms[frequency] % 2 == 0);
    random.shuffle(&mut squares);
    random.shuffle(&mut others);
    match task {
        "squares" => squares[..4].to_vec(),
        "mixed" => [squares[..2].to_vec(), others[..2].to_vec()].concat(),
        "character" | "permuted" => vec![24],
        _ => Vec::new(),
    }
}

fn norm(values: &[f32]) -> f64 {
    values.iter().map(|&value| f64::from(value).powi(2)).sum::<f64>().sqrt()
}

fn signal(seed: u64, task: &str, frequencies: &[usize]) -> Vec<Vec<f64>> {
    let mut numbers: Vec<_> = (0..MODULUS).collect();
    if task == "permuted" {
        Random(seed ^ 0x7065726d75746501).shuffle(&mut numbers[1..]);
    }
    let logarithms = logs();
    numbers
        .into_iter()
        .map(|number| {
            let mut row = Vec::new();
            for &frequency in frequencies {
                let phase = match task {
                    "character" | "permuted" => {
                        if number == 0 {
                            row.extend([0.0, 0.0]);
                            continue;
                        }
                        (frequency * logarithms[number] % (MODULUS - 1)) as f64 / (MODULUS - 1) as f64
                    }
                    _ => (frequency * number % MODULUS) as f64 / MODULUS as f64,
                };
                let (sine, cosine) = (TAU * phase).sin_cos();
                row.extend([cosine, sine]);
            }
            row
        })
        .collect()
}

pub(super) fn apply(weights: &mut [f32], width: usize, seed: u64, task: &str) -> Vec<String> {
    let frequencies = frequencies(seed, task);
    if frequencies.is_empty() {
        return Vec::new();
    }
    let table = &mut weights[..MODULUS * width];
    let original = norm(table);
    let signal = signal(seed, task, &frequencies);
    let length = signal.iter().flatten().map(|value| value * value).sum::<f64>().sqrt();
    let scale = match task {
        "character" | "permuted" => original / (3.0 * length),
        _ => original / length,
    };
    for (row, perturbation) in table.chunks_exact_mut(width).zip(signal) {
        for (value, delta) in row.iter_mut().zip(perturbation) {
            *value += (scale * delta) as f32;
        }
    }
    let normalize = original / norm(table);
    for weight in table {
        *weight = (f64::from(*weight) * normalize) as f32;
    }
    frequencies.iter().map(usize::to_string).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn treatment_and_control_have_matched_energy_and_shared_frequencies() {
        let logarithms = logs();
        for seed in 200..=203 {
            let squares = frequencies(seed, "squares");
            let mixed = frequencies(seed, "mixed");
            assert_eq!(squares[..2], mixed[..2]);
            assert!(squares.iter().all(|&number| logarithms[number] % 2 == 0));
            assert!(mixed[2..].iter().all(|&number| logarithms[number] % 2 == 1));
            let mut character = signal(seed, "character", &[24]);
            let mut permuted = signal(seed, "permuted", &[24]);
            assert_ne!(character, permuted);
            for rows in [&mut character, &mut permuted] {
                rows.sort_by(|left, right| left.partial_cmp(right).unwrap());
            }
            assert_eq!(character, permuted);
            let original = Random(seed).normals(MODULUS * 128 + 64, 0.01);
            for task in ["squares", "mixed", "character", "permuted", "original"] {
                let mut weights = original.clone();
                apply(&mut weights, 128, seed, task);
                assert!((norm(&weights) - norm(&original)).abs() < 1e-7);
                assert_eq!(weights[MODULUS * 128..], original[MODULUS * 128..]);
                assert_eq!(weights == original, task == "original");
            }
        }
    }
}
