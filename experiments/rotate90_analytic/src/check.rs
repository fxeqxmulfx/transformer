//! Numerical checks and forward-only measurements of the tied classifier.
use crate::{
    Arm, Result,
    data::{BATCH, E, P, Row, Split, W, initial},
    engine::Engine,
};

fn norm(v: &[f64]) -> Vec<f64> {
    let den = (1e-5 + v.iter().map(|x| x * x).sum::<f64>() / W as f64).sqrt();
    v.iter().map(|x| x / den).collect()
}

fn loss(arm: Arm, p: &[f64], rows: &[Row]) -> f64 {
    let embedding: Vec<Vec<f64>> = p[..E]
        .as_chunks::<W>()
        .0
        .iter()
        .map(|row| {
            if arm == Arm::Peri {
                norm(row)
            } else {
                row.to_vec()
            }
        })
        .collect();
    let mut total = 0.0;
    for &[a, b, target] in rows {
        let raw: Vec<_> = (0..W)
            .map(|j| {
                let mate = embedding[b as usize][j ^ 1];
                embedding[a as usize][j] + if j % 2 == 0 { -mate } else { mate }
            })
            .collect();
        let input = norm(&raw);
        let act: Vec<_> = (0..W)
            .map(|j| {
                let pre = (0..W).map(|i| input[i] * p[E + i * W + j]).sum::<f64>();
                pre / (1.0 + (-pre).exp())
            })
            .collect();
        let (skip, write) = if arm == Arm::Peri {
            (&input, norm(&act))
        } else {
            (&raw, act)
        };
        let h = norm(
            &skip
                .iter()
                .zip(write)
                .map(|(a, b)| a + b)
                .collect::<Vec<_>>(),
        );
        let logits: Vec<_> = embedding
            .iter()
            .map(|v| h.iter().zip(v).map(|(a, b)| a * b).sum::<f64>())
            .collect();
        let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        total += max - logits[target as usize]
            + logits.iter().map(|x| (x - max).exp()).sum::<f64>().ln();
    }
    total / rows.len() as f64
}

pub fn check() -> Result<()> {
    // a=b exercises both lookups into one E row. Rows 0 and 7 also occur as targets.
    let rows = [[0, 1, 0], [7, 7, 1], [14, 2, 7], [3, 5, 20], [96, 1, 96]];
    for arm in [Arm::Original, Arm::Peri] {
        let mut gpu = Engine::new(arm, 11)?;
        let mut p: Vec<_> = initial(11).into_iter().map(f64::from).collect();
        let (_, actual) = gpu.score(&rows)?;
        let expected = loss(arm, &p, &rows);
        if (expected - actual).abs() > 2e-5 * (1.0 + expected.abs()) {
            return Err(format!("{arm:?} forward: {actual} vs {expected}").into());
        }
        gpu.backward(rows.len())?;
        let grad = gpu.gradients.read()?;
        let mut max_error = 0.0f64;
        for j in [
            0,
            W + 1,
            2 * W,
            7 * W + 3,
            20 * W + 4,
            35 * W + 10,
            (P - 1) * W + 41,
            E,
            E + 718,
            E + W * W - 1,
        ] {
            let original = p[j];
            p[j] = original + 1e-5;
            let plus = loss(arm, &p, &rows);
            p[j] = original - 1e-5;
            let minus = loss(arm, &p, &rows);
            p[j] = original;
            let reference = (plus - minus) / 2e-5;
            let error = (reference - f64::from(grad[j])).abs();
            max_error = max_error.max(error);
            if !error.is_finite() || error > 3e-5 * (1.0 + reference.abs()) {
                return Err(format!("{arm:?} gradient {j}: {} vs {reference}", grad[j]).into());
            }
        }
        println!(
            "{arm:?} GPU forward and tied gradients pass; mean loss {actual:.6}, max coordinate error {max_error:.3e}"
        );
    }
    Ok(())
}

pub fn initial_readout(seed: u32) -> Result<()> {
    let split = Split::new(seed);
    let scale = 1.0 / (W as f64).sqrt();
    for arm in [Arm::Original, Arm::Peri] {
        let mut gpu = Engine::new(arm, seed)?;
        let (mut correct, mut numerator) = (0_usize, 0_usize);
        let (mut loss, mut scaled_loss) = (0.0, 0.0);
        for rows in split.heldout.chunks(BATCH) {
            gpu.forward(rows)?;
            let logits = gpu.read_logits(rows.len())?;
            for (row, scores) in rows.iter().zip(logits.as_chunks::<P>().0) {
                let mut top = 0;
                for class in 1..P {
                    if scores[class] > scores[top] {
                        top = class;
                    }
                }
                correct += usize::from(top == row[2] as usize);
                numerator += usize::from(top == row[0] as usize);
                let max = f64::from(scores[top]);
                let target = f64::from(scores[row[2] as usize]);
                let cross_entropy = |gain: f64| {
                    gain * (max - target)
                        + scores
                            .iter()
                            .map(|&v| (gain * (f64::from(v) - max)).exp())
                            .sum::<f64>()
                            .ln()
                };
                loss += cross_entropy(1.0);
                scaled_loss += cross_entropy(scale);
            }
        }
        if !loss.is_finite() || !scaled_loss.is_finite() {
            return Err("nonfinite initial readout loss".into());
        }
        let n = split.heldout.len();
        println!(
            "{arm:?} seed {seed}, {n} held out: correct {correct}, predicted numerator {numerator}, raw CE {:.6}, CE after dividing logits by sqrt({W}) {:.6}",
            loss / n as f64,
            scaled_loss / n as f64
        );
    }
    Ok(())
}
