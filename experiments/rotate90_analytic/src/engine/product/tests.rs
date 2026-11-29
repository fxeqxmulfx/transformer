use super::{Engine, HIDDEN, P, PARAMETERS_PER_BLOCK, PARAMETERS_PER_PROJECTION, Result, WIDTH};
use crate::Arm;
use crate::activations::Activation;
use crate::data::{Row, Split};

fn norm(row: &[f64]) -> Vec<f64> {
    let ms = row.iter().map(|x| x * x).sum::<f64>() / row.len() as f64;
    row.iter().map(|x| x / (ms + 1e-5).sqrt()).collect()
}

fn project(input: &[f64], weights: &[f64], outputs: usize) -> Vec<f64> {
    let mut out = vec![0.0; outputs];
    for (row, pair) in input.chunks_exact(2).enumerate() {
        let [re, im] = [pair[0], pair[1]];
        for (column, value) in out.chunks_exact_mut(2).enumerate() {
            let weight = row * outputs + 2 * column;
            let [a, b] = [weights[weight], weights[weight + 1]];
            value[0] += re * a - im * b;
            value[1] += re * b + im * a;
        }
    }
    out
}

fn rotated_input(words: &[f64], [a, b, _]: Row) -> Vec<f64> {
    let a = &words[a as usize * WIDTH..][..WIDTH];
    let b = &words[b as usize * WIDTH..][..WIDTH];
    (0..WIDTH)
        .map(|i| a[i] + if i % 2 == 0 { -b[i + 1] } else { b[i - 1] })
        .collect()
}

/// Independent scalar complex arithmetic with all operands and logits in FP64.
fn logits(weights: &[f64], depth: usize, normalize_hidden: bool, row: Row) -> Vec<f64> {
    let words = &weights[..P * WIDTH];
    let mut x = rotated_input(words, row);
    let scale = (2.0 * depth as f64).sqrt().recip();
    for block in weights[P * WIDTH..].chunks_exact(PARAMETERS_PER_BLOCK) {
        let p = PARAMETERS_PER_PROJECTION;
        let n = norm(&x);
        let g = norm(&project(&n, &block[..p], HIDDEN));
        let u = norm(&project(&n, &block[p..2 * p], HIDDEN));
        let product: Vec<_> = g
            .chunks_exact(2)
            .zip(u.chunks_exact(2))
            .flat_map(|(a, b)| [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]])
            .collect();
        let write = project(&product, &block[2 * p..], WIDTH);
        x = n.iter().zip(&write).map(|(v, f)| v + scale * f).collect();
    }
    if normalize_hidden {
        x = norm(&x);
    }
    words
        .chunks_exact(WIDTH)
        .map(|word| {
            let real: f64 = (0..WIDTH).step_by(2).map(|i| x[i] * word[i]).sum();
            let imag: f64 = (1..WIDTH).step_by(2).map(|i| x[i] * word[i]).sum();
            (real + imag) / 2.0
        })
        .collect()
}

fn gate_logits(weights: &[f64], depth: usize, kind: Activation, row: Row) -> Vec<f64> {
    let words = &weights[..P * WIDTH];
    let mut x = rotated_input(words, row);
    let scale = (2.0 * depth as f64).sqrt().recip();
    let project = |v: &[f64], w: &[f64], outputs| {
        (0..outputs)
            .map(|j| {
                v.iter()
                    .enumerate()
                    .map(|(i, x)| x * w[i * outputs + j])
                    .sum()
            })
            .collect::<Vec<_>>()
    };
    for block in weights[P * WIDTH..].chunks_exact(PARAMETERS_PER_BLOCK) {
        let p = PARAMETERS_PER_PROJECTION;
        let n = norm(&x);
        let g = norm(&project(&n, &block[..p], super::GATED_HIDDEN));
        let u = norm(&project(&n, &block[p..2 * p], super::GATED_HIDDEN));
        let product: Vec<_> = g
            .into_iter()
            .zip(u)
            .map(|(g, u)| {
                let sigmoid = 1.0 / (1.0 + (-g).exp());
                if kind == Activation::SITU {
                    4.0 * (g / 4.0).tanh() * sigmoid * 25.0 * (u / 25.0).tanh()
                } else {
                    g * sigmoid * u
                }
            })
            .collect();
        let write = project(&product, &block[2 * p..], WIDTH);
        x = n.iter().zip(write).map(|(v, f)| v + scale * f).collect();
    }
    let h = norm(&x);
    words
        .chunks_exact(WIDTH)
        .map(|word| h.iter().zip(word).map(|(x, e)| x * e).sum())
        .collect()
}

fn loss(weights: &[f64], rows: &[Row], reference: &impl Fn(&[f64], Row) -> Vec<f64>) -> f64 {
    rows.iter()
        .map(|row| {
            let z = reference(weights, *row);
            let max = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let sum: f64 = z.iter().map(|x| (x - max).exp()).sum();
            max - z[row[2] as usize] + sum.ln()
        })
        .sum::<f64>()
        / rows.len() as f64
}

#[test]
fn argand_ffn_keeps_the_rotate90_embedding_and_packed_parameter_budget() {
    let weights = super::initial(11, 2);
    let original = crate::data::initial(11, WIDTH, 0);
    assert_eq!(weights.len(), P * WIDTH + 2 * 1056);
    assert_eq!(&weights[..P * WIDTH], original.as_slice());
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_argand_stack_matches_fp64_and_tied_gradients() -> Result<()> {
    for normalize_hidden in [false, true] {
        let arm = Arm::ArgandStack {
            depth: 2u16.try_into()?,
            normalize_hidden,
        };
        check_stack(arm, |weights, row| {
            logits(weights, arm.depth(), normalize_hidden, row)
        })?;
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_gated_stack_matches_fp64_and_tied_gradients() -> Result<()> {
    for kind in [Activation::SILU, Activation::SITU] {
        let arm = Arm::GatedStack(2u16.try_into()?, kind);
        check_stack(arm, |weights, row| {
            gate_logits(weights, arm.depth(), kind, row)
        })?;
    }
    Ok(())
}

fn check_stack(arm: Arm, reference: impl Fn(&[f64], Row) -> Vec<f64>) -> Result<()> {
    let depth = arm.depth();
    let mut engine = Engine::new(arm, 11)?;
    let mut rows = vec![[7, 7, 1], [0, 9, 0]];
    rows.extend_from_slice(&Split::new(11).train[..5]);
    let weights: Vec<f64> = engine.params.read()?.into_iter().map(f64::from).collect();
    engine.forward(&rows)?;
    let expected = rows.iter().flat_map(|&row| reference(&weights, row));
    for (actual, target) in engine.read_logits(rows.len())?.into_iter().zip(expected) {
        assert!(
            (f64::from(actual) - target).abs() < 2e-5,
            "{arm:?}: {actual} versus {target}"
        );
    }
    engine.backward(rows.len())?;
    let gpu_gradient = engine.gradients.read()?;
    let projection_endpoints = (1..=depth * 3).map(|i| P * WIDTH + i * PARAMETERS_PER_PROJECTION);
    let bounds: Vec<_> = [0, P * WIDTH]
        .into_iter()
        .chain(projection_endpoints)
        .collect();
    // Compare one direction for each array, including the coupled real and imaginary
    // entries of every projection and the three uses of the same embedding.
    let epsilon = 1e-6;
    for group in bounds.windows(2) {
        let mut plus = weights.clone();
        let mut minus = weights.clone();
        let mut analytic = 0.0;
        for parameter in group[0]..group[1] {
            let direction = (((parameter * 17 + 5) % 23) as f64 - 11.0) / 11.0;
            plus[parameter] += epsilon * direction;
            minus[parameter] -= epsilon * direction;
            analytic += f64::from(gpu_gradient[parameter]) * direction;
        }
        let numerical =
            (loss(&plus, &rows, &reference) - loss(&minus, &rows, &reference)) / (2.0 * epsilon);
        assert!(
            (analytic - numerical).abs() < 8e-5 * numerical.abs().max(1.0),
            "{arm:?} parameters {}..{}: GPU {analytic}, finite difference {numerical}",
            group[0],
            group[1],
        );
    }
    Ok(())
}
