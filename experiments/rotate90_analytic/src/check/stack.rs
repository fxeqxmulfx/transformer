use super::{Engine, P, Result, Row, norm};
use crate::Arm;

const WIDTH: usize = 32;

/// Independent FP64 pass through all layers, with the embedding tied to the readout.
pub(crate) fn scores(depth: usize, weights: &[f64], [a, b, _]: Row) -> Vec<f64> {
    let (table, matrices) = weights.split_at(P * WIDTH);
    let row = |q: u32| &table[q as usize * WIDTH..(q as usize + 1) * WIDTH];
    let (a, b) = (row(a), row(b));
    let mut x: Vec<_> = (0..WIDTH)
        .map(|i| a[i] + if i % 2 == 0 { -b[i ^ 1] } else { b[i ^ 1] })
        .collect();
    let scale = (2.0 * depth as f64).sqrt().recip();
    for matrix in matrices.chunks_exact(WIDTH * WIDTH) {
        let r = norm(&x);
        for (c, value) in x.iter_mut().enumerate() {
            let z: f64 = r
                .iter()
                .enumerate()
                .map(|(i, v)| v * matrix[i * WIDTH + c])
                .sum();
            *value += scale * z.max(0.0);
        }
    }
    let h = norm(&x);
    table
        .chunks_exact(WIDTH)
        .map(|e| h.iter().zip(e).map(|(x, w)| x * w).sum())
        .collect()
}

fn loss(depth: usize, weights: &[f64], rows: &[Row]) -> f64 {
    rows.iter()
        .map(|&row| {
            let z = scores(depth, weights, row);
            let max = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            max - z[row[2] as usize] + z.iter().map(|v| (v - max).exp()).sum::<f64>().ln()
        })
        .sum::<f64>()
        / rows.len() as f64
}

pub(super) fn check() -> Result<()> {
    let rows = [[0, 1, 0], [7, 7, 1], [14, 2, 7], [3, 5, 20], [96, 1, 96]];
    for depth in [1u16, 16] {
        let arm = Arm::Abmod32Stack(depth.try_into()?);
        let depth = usize::from(depth);
        let mut gpu = Engine::new(arm, 11)?;
        let mut p: Vec<_> = gpu.params.read()?.into_iter().map(f64::from).collect();
        if p.len() != (P + depth * WIDTH) * WIDTH {
            return Err(format!("{arm:?}: incorrect parameter count").into());
        }
        gpu.forward(&rows)?;
        let logits = gpu.read_logits(rows.len())?;
        for (&row, actual) in rows.iter().zip(logits.chunks_exact(P)) {
            for (&got, want) in actual.iter().zip(scores(depth, &p, row)) {
                let error = (f64::from(got) - want).abs();
                if !error.is_finite() || error > 2e-5 * (1.0 + want.abs()) {
                    return Err(format!("{arm:?} logit {got} vs {want}").into());
                }
            }
        }
        gpu.backward(rows.len())?;
        let grad = gpu.gradients.read()?;
        let mut coordinates = vec![0, 33, 2 * WIDTH + 4, 7 * WIDTH + 3, 96 * WIDTH + 31];
        // Probe the most active coordinate of every independent layer matrix.
        for base in (P * WIDTH..p.len()).step_by(WIDTH * WIDTH) {
            let i = (base..base + WIDTH * WIDTH)
                .max_by(|&a, &b| grad[a].abs().total_cmp(&grad[b].abs()))
                .unwrap();
            if !grad[i].is_finite() || grad[i].abs() < 1e-7 {
                return Err(format!("missing gradient at {i}").into());
            }
            coordinates.push(i);
        }
        let mut max_error = 0.0_f64;
        for &i in &coordinates {
            let v = p[i];
            p[i] = v + 1e-5;
            let plus = loss(depth, &p, &rows);
            p[i] = v - 1e-5;
            let minus = loss(depth, &p, &rows);
            p[i] = v;
            let want = (plus - minus) / 2e-5;
            let error = (f64::from(grad[i]) - want).abs();
            if !error.is_finite() || error > 3e-5 * (1.0 + want.abs()) {
                return Err(format!("{arm:?} gradient {i}: {} vs {want}", grad[i]).into());
            }
            max_error = max_error.max(error);
        }
        println!(
            "{arm:?}: FP64 logits and {} gradient coordinates pass, max error {max_error:.3e}",
            coordinates.len()
        );
    }
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn residual_stack_matches_scalar_oracle() -> Result<()> {
    check()
}

#[cfg(test)]
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn stack_mask_sites_match_scalar_oracle() -> Result<()> {
    use super::{central_difference, grid_scores_scaled};
    use crate::Placement;

    let rows = [[0, 1, 0], [7, 7, 1], [14, 2, 7], [3, 5, 20], [96, 1, 96]];
    let depth = 3u16.try_into()?;
    let scale = 6.0_f64.sqrt().recip();
    for id in [0, 1, 2, 4, 8, 16, 32, 64, 68, 128, 256, 12, 3, 508, 511] {
        let mask = Placement(id);
        let arm = Arm::GridStack(depth, mask);
        let mut gpu = Engine::new(arm, 11)?;
        let mut weights: Vec<_> = gpu.params.read()?.into_iter().map(f64::from).collect();
        gpu.forward(&rows)?;
        let logits = gpu.read_logits(rows.len())?;
        for (row, actual) in rows.iter().zip(logits.chunks_exact(P)) {
            for (&got, want) in actual
                .iter()
                .zip(grid_scores_scaled(mask, scale, &weights, row))
            {
                let error = (f64::from(got) - want).abs();
                assert!(
                    error < 2e-5 * (1.0 + want.abs()),
                    "mask {id} logit {got} vs {want}"
                );
            }
        }
        gpu.backward(rows.len())?;
        let gradient = gpu.gradients.read()?;
        let embedding_coordinates = [0, 33, 2 * WIDTH + 4, 7 * WIDTH + 3, 96 * WIDTH + 31];
        let layer_coordinates = (P * WIDTH..weights.len())
            .step_by(WIDTH * WIDTH)
            .map(|base| {
                (base..base + WIDTH * WIDTH)
                    .max_by(|&a, &b| gradient[a].abs().total_cmp(&gradient[b].abs()))
                    .unwrap()
            });
        for coordinate in embedding_coordinates.into_iter().chain(layer_coordinates) {
            let want = central_difference(arm, &mut weights, &rows, coordinate);
            let got = gradient[coordinate];
            let error = (f64::from(got) - want).abs();
            assert!(
                error < 3e-5 * (1.0 + want.abs()),
                "mask {id} gradient {coordinate}: {got} vs {want}"
            );
        }
        if id == 68 {
            let mut baseline = Engine::new(Arm::Abmod32Stack(depth), 11)?;
            baseline.forward(&rows)?;
            baseline.backward(rows.len())?;
            assert_eq!(logits, baseline.read_logits(rows.len())?);
            assert_eq!(gradient, baseline.gradients.read()?);
            assert_eq!(gpu.score(&rows)?, baseline.score(&rows)?);
        }
    }
    Ok(())
}
