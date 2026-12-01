//! Numerical checks and forward-only measurements of the tied classifier.
use crate::{
    AdamW, Arm, Placement, ResidualNorm, Result,
    data::{BATCH, E, P, PARAMETERS, Row, Sampler, Split, W, initial},
    engine::Engine,
};

pub(crate) mod stack;

fn norm(v: &[f64]) -> Vec<f64> {
    let den = (1e-5 + v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt();
    v.iter().map(|x| x / den).collect()
}

fn loss(arm: Arm, p: &[f64], rows: &[Row]) -> f64 {
    let mask = match arm {
        Arm::ArgandStack { .. } | Arm::GatedStack(..) | Arm::CapriProjectedStack { .. } => {
            unreachable!("checked by a separate scalar reference")
        }
        _ => arm.grid_mask(),
    };
    if let Some(mask) = mask {
        let scale = if arm.is_stack() {
            (2.0 * arm.depth() as f64).sqrt().recip()
        } else {
            1.0
        };
        return rows
            .iter()
            .map(|row| {
                let z = grid_scores_scaled(mask, scale, p, row);
                let max = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                max - z[row[2] as usize] + z.iter().map(|v| (v - max).exp()).sum::<f64>().ln()
            })
            .sum::<f64>()
            / rows.len() as f64;
    }
    let width = arm.width();
    let e = P * width;
    let normalized: Vec<_> = p[..e].chunks_exact(width).map(norm).collect();
    let table_row = |id: usize, unit_rms: bool| -> &[f64] {
        if unit_rms {
            &normalized[id]
        } else {
            &p[id * width..(id + 1) * width]
        }
    };
    let norm_operands = matches!(
        arm,
        Arm::Peri
            | Arm::PeriGain
            | Arm::Input { rows: true, .. }
            | Arm::Abmod32SumNorm {
                norm_operands: true,
                ..
            }
    );
    let norm_classes = matches!(
        arm,
        Arm::Peri
            | Arm::PeriGain
            | Arm::Input { .. }
            | Arm::Abmod32SumNorm {
                norm_readout: true,
                ..
            }
    );
    let mut total = 0.0;
    for &[a, b, target] in rows {
        let (a, b) = (
            table_row(a as usize, norm_operands),
            table_row(b as usize, norm_operands),
        );
        let raw: Vec<_> = (0..width)
            .map(|j| {
                let mate = b[j ^ 1];
                a[j] + if j % 2 == 0 { -mate } else { mate }
            })
            .collect();
        let skip = match arm {
            Arm::Original
            | Arm::Plain32
            | Arm::FfnNorm32
            | Arm::Abmod32
            | Arm::Abmod32FfnNorm
            | Arm::Abmod32RawInput(_)
            | Arm::Input { sum: false, .. } => raw,
            _ => norm(&raw),
        };
        let input = match arm {
            Arm::Plain32
            | Arm::Peri
            | Arm::PeriGain
            | Arm::Abmod32SumNorm { .. }
            | Arm::Abmod32RawInput(_) => skip.clone(),
            _ => norm(&skip),
        };
        let act: Vec<_> = (0..width)
            .map(|j| {
                let pre = (0..width)
                    .map(|i| input[i] * p[e + i * width + j])
                    .sum::<f64>();
                if matches!(
                    arm,
                    Arm::Abmod32
                        | Arm::Abmod32FfnNorm
                        | Arm::Abmod32SumNorm { .. }
                        | Arm::Abmod32RawInput(_)
                ) {
                    pre.max(0.0)
                } else {
                    pre / (1.0 + (-pre).exp())
                }
            })
            .collect();
        let (write, gain) = match arm {
            Arm::Grid(_)
            | Arm::GridStack(..)
            | Arm::Capri64Stack(..)
            | Arm::CapriProjectedStack { .. }
            | Arm::Abmod32Stack(..)
            | Arm::ArgandStack { .. }
            | Arm::GatedStack(..) => {
                unreachable!("checked by a separate scalar reference")
            }
            Arm::Peri
            | Arm::FfnNorm32
            | Arm::Abmod32FfnNorm
            | Arm::Abmod32SumNorm { .. }
            | Arm::Abmod32RawInput(ResidualNorm::BranchAndSum | ResidualNorm::Branch)
            | Arm::Input { .. } => (norm(&act), 1.0),
            Arm::PeriGain => (norm(&act), p[PARAMETERS]),
            Arm::Original
            | Arm::Plain32
            | Arm::Abmod32
            | Arm::Abmod32RawInput(ResidualNorm::Sum) => (act, 1.0),
        };
        let residual: Vec<_> = skip
            .into_iter()
            .zip(write)
            .map(|(a, b)| a + gain * b)
            .collect();
        let h = if matches!(
            arm,
            Arm::Plain32 | Arm::FfnNorm32 | Arm::Abmod32RawInput(ResidualNorm::Branch)
        ) {
            residual
        } else {
            norm(&residual)
        };
        let logits: Vec<_> = (0..P)
            .map(|q| {
                h.iter()
                    .zip(table_row(q, norm_classes))
                    .map(|(a, b)| a * b)
                    .sum::<f64>()
            })
            .collect();
        let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        total += max - logits[target as usize]
            + logits.iter().map(|x| (x - max).exp()).sum::<f64>().ln();
    }
    total / rows.len() as f64
}

/// Direct scalar FP64 implementation of the nine switches, independent of GPU buffer routing.
pub(crate) fn grid_scores(mask: Placement, p: &[f64], row: &Row) -> Vec<f64> {
    grid_scores_scaled(mask, 1.0, p, row)
}

fn grid_scores_scaled(mask: Placement, scale: f64, p: &[f64], row: &Row) -> Vec<f64> {
    const WIDTH: usize = 32;
    let apply = |site, v: &[f64]| if mask.has(site) { norm(v) } else { v.to_vec() };
    let table = |q: usize| &p[q * WIDTH..(q + 1) * WIDTH];
    let a = apply(Placement::NUMERATOR, table(row[0] as usize));
    let b = apply(Placement::DENOMINATOR, table(row[1] as usize));
    let mut residual: Vec<_> = (0..WIDTH)
        .map(|i| a[i] + if i % 2 == 0 { -b[i ^ 1] } else { b[i ^ 1] })
        .collect();
    for matrix in p[P * WIDTH..].chunks_exact(WIDTH * WIDTH) {
        let input = apply(Placement::FFN_INPUT, &residual);
        let pre: Vec<_> = (0..WIDTH)
            .map(|j| (0..WIDTH).map(|i| input[i] * matrix[i * WIDTH + j]).sum())
            .collect();
        let f: Vec<_> = apply(Placement::PRE_RELU, &pre)
            .into_iter()
            .map(|v| v.max(0.0))
            .collect();
        residual = apply(Placement::SKIP, &residual)
            .into_iter()
            .zip(apply(Placement::BRANCH, &f))
            .map(|(a, b)| a + scale * b)
            .collect();
    }
    let h = apply(Placement::HIDDEN, &residual);
    let z: Vec<_> = (0..P)
        .map(|q| {
            h.iter()
                .zip(apply(Placement::CLASS, table(q)))
                .map(|(a, b)| a * b)
                .sum()
        })
        .collect();
    apply(Placement::LOGITS, &z)
}

fn central_difference(arm: Arm, p: &mut [f64], rows: &[Row], index: usize) -> f64 {
    let original = p[index];
    p[index] = original + 1e-5;
    let plus = loss(arm, p, rows);
    p[index] = original - 1e-5;
    let minus = loss(arm, p, rows);
    p[index] = original;
    (plus - minus) / 2e-5
}

fn check_gain_batches() -> Result<()> {
    let arm = Arm::PeriGain;
    let split = Split::new(11);
    let mut sampler = Sampler::new(11);
    let mut p: Vec<_> = initial(11, W, 1).into_iter().map(f64::from).collect();
    p.push(0.625);
    let mut gpu = Engine::new(arm, 11)?;
    gpu.params.part_mut(PARAMETERS..).unwrap().write(&[0.625])?;
    for step in 1..=split.train.len().div_ceil(BATCH) {
        let indices = sampler.next();
        if step != 1 && indices.len() == BATCH {
            continue;
        }
        let rows: Vec<_> = indices.iter().map(|&index| split.train[index]).collect();
        gpu.forward(&rows)?;
        gpu.backward(rows.len())?;
        let grad = gpu.gradients.part(PARAMETERS..).unwrap().read()?[0];
        let reference = central_difference(arm, &mut p, &rows, PARAMETERS);
        let error = (f64::from(grad) - reference).abs();
        if !error.is_finite() || error > 3e-5 * (1.0 + reference.abs()) {
            return Err(format!("{}-row gain gradient: {grad} vs {reference}", rows.len()).into());
        }
        println!(
            "{}-row gain gradient {grad:.6}, FP64 difference {error:.3e}",
            rows.len()
        );
    }
    Ok(())
}

pub fn check() -> Result<()> {
    stack::check()?;
    // a=b exercises both lookups into one E row. Rows 0 and 7 also occur as targets.
    let rows = [[0, 1, 0], [7, 7, 1], [14, 2, 7], [3, 5, 20], [96, 1, 96]];
    let arms = [
        Arm::Original,
        Arm::Peri,
        Arm::PeriGain,
        Arm::Plain32,
        Arm::FfnNorm32,
        Arm::Abmod32,
        Arm::Abmod32FfnNorm,
        Arm::Abmod32SumNorm {
            norm_operands: true,
            norm_readout: false,
        },
        Arm::Abmod32SumNorm {
            norm_operands: true,
            norm_readout: true,
        },
        Arm::Abmod32SumNorm {
            norm_operands: false,
            norm_readout: false,
        },
        Arm::Abmod32RawInput(ResidualNorm::Sum),
        Arm::Abmod32RawInput(ResidualNorm::BranchAndSum),
        Arm::Abmod32RawInput(ResidualNorm::Branch),
    ]
    .into_iter()
    .chain(
        [true, false]
            .into_iter()
            .flat_map(|rows| [true, false].map(|sum| Arm::Input { rows, sum })),
    )
    .chain((0..Placement::COUNT).map(|id| Arm::Grid(Placement(id))));
    for arm in arms {
        let mut gpu = Engine::new(arm, 11)?;
        let mut p: Vec<_> = initial(11, arm.width(), 1)
            .into_iter()
            .map(f64::from)
            .collect();
        let narrow = arm.is_abmod32() || matches!(arm, Arm::Plain32 | Arm::FfnNorm32);
        if narrow && (gpu.params.len() != 4128 || p.len() != 4128) {
            return Err("expected exactly 4128 width-32 weights".into());
        }
        if matches!(arm, Arm::Input { .. }) && gpu.params.len() != PARAMETERS {
            return Err("input normalization changed the parameter count".into());
        }
        if arm == Arm::PeriGain {
            // Non-unit gain exercises the scaled branch gradient as well as dgamma.
            p.push(0.625);
            gpu.params.part_mut(PARAMETERS..).unwrap().write(&[0.625])?;
        }
        if matches!(
            arm,
            Arm::Abmod32SumNorm {
                norm_operands: true,
                norm_readout: false
            }
        ) {
            // The next batch must discard this lookup gradient while retaining its own raw readout gradient.
            gpu.forward(&rows[..2])?;
            gpu.backward(2)?;
        }
        let (_, actual) = gpu.score(&rows)?;
        if let Arm::Grid(mask) = arm {
            let z = gpu.read_logits(rows.len())?;
            for (row, scores) in rows.iter().zip(z.as_chunks::<P>().0) {
                for (got, reference) in scores.iter().zip(grid_scores(mask, &p, row)) {
                    if (f64::from(*got) - reference).abs() > 2e-5 * (1.0 + reference.abs()) {
                        return Err(format!("mask {} logit {got} vs {reference}", mask.0).into());
                    }
                }
            }
        }
        let expected = loss(arm, &p, &rows);
        if (expected - actual).abs() > 2e-5 * (1.0 + expected.abs()) {
            return Err(format!("{arm:?} forward: {actual} vs {expected}").into());
        }
        gpu.backward(rows.len())?;
        let grad = gpu.gradients.read()?;
        let mut max_error = 0.0f64;
        let mut coordinates: Vec<usize> = if matches!(arm, Arm::Grid(Placement(id)) if !matches!(id, 281 | 454 | 511))
        {
            vec![
                0,
                33,
                2 * 32 + 4,
                7 * 32 + 3,
                20 * 32 + 4,
                96 * 32 + 31,
                P * 32,
                P * 32 + 369,
                p.len() - 1,
            ]
        } else if narrow {
            (0..p.len()).collect()
        } else {
            vec![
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
            ]
        };
        if arm == Arm::PeriGain {
            coordinates.push(PARAMETERS);
        }
        for &j in &coordinates {
            let reference = central_difference(arm, &mut p, &rows, j);
            let error = (reference - f64::from(grad[j])).abs();
            max_error = max_error.max(error);
            if !error.is_finite() || error > 3e-5 * (1.0 + reference.abs()) {
                return Err(format!("{arm:?} gradient {j}: {} vs {reference}", grad[j]).into());
            }
        }
        println!(
            "{arm:?} GPU forward and {} tied gradient coordinates pass; mean loss {actual:.6}, max coordinate error {max_error:.3e}",
            coordinates.len()
        );
        if arm == Arm::PeriGain {
            let g = f64::from(grad[PARAMETERS]);
            let expected = p[PARAMETERS] * (1.0 - 0.001) - 0.001 * g / (g.abs() + 1e-8);
            gpu.update(1, AdamW::ORIGINAL)?;
            let actual = f64::from(gpu.branch_gain()?);
            if (expected - actual).abs() > 1e-7 {
                return Err(format!("step-1 AdamW gain: {actual} vs {expected}").into());
            }
        } else if narrow {
            let optimizer = if matches!(
                arm,
                Arm::Abmod32SumNorm {
                    norm_operands: false,
                    ..
                } | Arm::Abmod32RawInput(_)
            ) {
                AdamW {
                    embedding_decay: 0.0,
                    ..AdamW::ABMOD32_FAST
                }
            } else {
                AdamW::ABMOD32_FAST
            };
            gpu.update(1, optimizer)?;
            let updated = gpu.params.read()?;
            let mut max_error = 0.0_f64;
            for (i, ((before, &g), &after)) in p.iter().zip(&grad).zip(&updated).enumerate() {
                let g = f64::from(g);
                // Step 1 has rate 0.01 after warmup; bias correction cancels both moment factors.
                let decay = if i < P * arm.width() {
                    optimizer.embedding_decay
                } else {
                    optimizer.weight_decay
                };
                let expected =
                    before * (1.0 - 0.01 * f64::from(decay)) - 0.01 * g / (g.abs() + 1e-8);
                let error = (expected - f64::from(after)).abs();
                if !error.is_finite() || error > 2e-7 {
                    return Err(
                        format!("width-32 AdamW first update: {after} vs {expected}").into(),
                    );
                }
                max_error = max_error.max(error);
            }
            println!(
                "{arm:?} AdamW first update matches FP64 for every weight, max error {max_error:.3e}"
            );
        }
    }
    for seed in [11, 17, 23] {
        let rows = Split::new(seed).heldout;
        let mut logits = Vec::with_capacity(rows.len() * P);
        {
            let mut fixed = Engine::new(Arm::Peri, seed)?;
            for batch in rows.chunks(BATCH) {
                fixed.forward(batch)?;
                logits.extend(fixed.read_logits(batch.len())?);
            }
        }
        let mut learned = Engine::new(Arm::PeriGain, seed)?;
        for (batch, expected) in rows.chunks(BATCH).zip(logits.chunks(BATCH * P)) {
            learned.forward(batch)?;
            let actual = learned.read_logits(batch.len())?;
            if !actual
                .iter()
                .zip(expected)
                .all(|(x, y)| x.to_bits() == y.to_bits())
            {
                return Err(format!("seed {seed}: initial gain changed held-out logits").into());
            }
        }
        println!(
            "Seed {seed}: all {} held-out logits match at unit gain",
            logits.len()
        );
    }
    check_gain_batches()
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
