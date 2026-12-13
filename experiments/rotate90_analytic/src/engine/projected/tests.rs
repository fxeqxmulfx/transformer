use super::{Engine, P, Placement, Result, initial, initial_in, parameters, parameters_in};
use crate::micro::{CAPRI_MICRO_V2, CAPRI_NORM};
use crate::{Arm, data::Row, initialization::Initialization};
use kernite_cuda::bf16;

#[test]
fn projected_weights_keep_the_original_embedding_table() -> Result<()> {
    for (width, hiddens) in [(32, [64, 128, 256]), (128, [128, 256, 512])] {
        let base = Initialization::EMBEDDING_HE.weights(11, width, 0)?;
        for hidden in hiddens {
            let weights = initial(11, width, 2, hidden, 1);
            assert_eq!(weights.len(), parameters(width, 2, hidden));
            assert_eq!(&weights[..base.len()], base.as_slice());
        }
    }
    assert_eq!(parameters(128, 16, 512), 2_109_568);
    // Another vocabulary draws its own embedding rows first and then the same kind of blocks.
    for vocabulary in [2, 17, 193] {
        let weights = initial_in(vocabulary, 11, 32, 2, 64, 1);
        assert_eq!(weights.len(), parameters_in(vocabulary, 32, 2, 64));
    }
    assert_eq!(initial_in(P, 11, 32, 2, 64, 1), initial(11, 32, 2, 64, 1));
    let (short, long) = (
        initial_in(17, 11, 32, 2, 64, 1),
        initial_in(193, 11, 32, 2, 64, 1),
    );
    assert_eq!(short[..17 * 32], long[..17 * 32]);
    Ok(())
}

fn norm(row: &[f64]) -> Vec<f64> {
    let mean_square = row.iter().map(|x| x * x).sum::<f64>() / row.len() as f64;
    row.iter()
        .map(|x| x / (mean_square + 1e-5).sqrt())
        .collect()
}

fn norm_if(site: bool, row: &[f64]) -> Vec<f64> {
    if site { norm(row) } else { row.to_vec() }
}

fn logits(
    weights: &[f64],
    (width, hidden, vocabulary): (usize, usize, usize),
    mask: Placement,
    [a, b, _]: Row,
    factor: impl Fn(f64) -> f64,
    silu: bool,
) -> Vec<f64> {
    let (embeddings, blocks) = weights.split_at(vocabulary * width);
    let word =
        |id: u32, site: u16| norm_if(mask.has(site), &embeddings[id as usize * width..][..width]);
    let a = word(a, Placement::NUMERATOR);
    let b = word(b, Placement::DENOMINATOR);
    let mut state: Vec<_> = (0..width)
        .map(|i| a[i] + if i % 2 == 0 { -b[i + 1] } else { b[i - 1] })
        .collect();
    let product = |row: &[f64], matrix: &[f64], columns: usize| {
        (0..columns)
            .map(|j| {
                row.iter()
                    .enumerate()
                    .map(|(i, &x)| factor(x) * factor(matrix[i * columns + j]))
                    .sum::<f64>()
            })
            .collect::<Vec<_>>()
    };
    let projection = width * hidden;
    let depth = blocks.len() / (2 * projection);
    let scale = (2.0 * depth as f64).sqrt().recip();
    for block in blocks.chunks_exact(2 * projection) {
        let input = norm_if(mask.has(Placement::FFN_INPUT), &state);
        let skip = norm_if(mask.has(Placement::SKIP), &state);
        let mut activated = product(&input, &block[..projection], hidden);
        activated = norm_if(mask.has(Placement::PRE_RELU), &activated);
        activated.iter_mut().for_each(|x| {
            *x = if silu {
                *x / (1.0 + (-*x).exp())
            } else {
                x.max(0.0)
            };
        });
        activated = norm_if(mask.has(Placement::BRANCH), &activated);
        let write = product(&activated, &block[projection..], width);
        let write = norm_if(mask.has(Placement::DOWN_OUTPUT), &write);
        state = skip.iter().zip(write).map(|(x, f)| x + scale * f).collect();
    }
    let out = norm_if(mask.has(Placement::HIDDEN), &state);
    (0..vocabulary as u32)
        .map(|class| {
            out.iter()
                .zip(word(class, Placement::CLASS))
                .map(|(&x, e)| factor(x) * factor(e))
                .sum()
        })
        .collect()
}

fn loss(
    weights: &[f64],
    shape: (usize, usize, usize),
    mask: Placement,
    rows: &[Row],
    silu: bool,
) -> f64 {
    let total: f64 = rows
        .iter()
        .map(|&row| {
            let z = logits(weights, shape, mask, row, std::convert::identity, silu);
            let max = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            max - z[row[2] as usize] + z.iter().map(|x| (x - max).exp()).sum::<f64>().ln()
        })
        .sum();
    total / rows.len() as f64
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_projected_ffn_matches_scalar_forward_and_gradients() -> Result<()> {
    let baseline = Placement::ROTATE90_W32_HIDDEN_NORM;
    let cases = Placement::PROJECTED_BRANCH_MASKS
        .map(|id| (32, 64, Placement(id)))
        .into_iter()
        .chain([
            (32, 128, baseline),
            (32, 256, baseline),
            (8, 8, CAPRI_NORM),
            (8, 16, CAPRI_NORM),
            (16, 16, CAPRI_NORM),
            (24, 24, CAPRI_NORM),
            (32, 16, CAPRI_NORM),
            (32, 32, CAPRI_NORM),
            (64, 256, CAPRI_NORM),
            (128, 32, CAPRI_NORM),
            (128, 128, baseline),
            (128, 512, baseline),
            (128, 512, CAPRI_NORM),
        ])
        .map(|(width, hidden, mask)| (width, hidden, mask, P));
    let vocabularies = [2, 4, 17, 193].into_iter().flat_map(|vocabulary| {
        [
            (32, 32, CAPRI_NORM, vocabulary),
            (128, 512, CAPRI_NORM, vocabulary),
        ]
    });
    let cases = cases
        .chain(vocabularies)
        .map(|case| (case, false))
        .chain([((16, 24, CAPRI_NORM, P), true)]);
    for ((width, hidden, mask, vocabulary), silu) in cases {
        let id = |x: u32| x % vocabulary as u32;
        let rows = [[id(7), id(7), id(1)], [0, id(9), 0], [id(6), id(3), id(2)]];
        let arm = Arm::CapriProjectedStack {
            depth: 2u16.try_into()?,
            width,
            hidden,
            mask,
        };
        // With seed 11 and W32, the normalized row of word 80 has an entry one unit in the last place
        // from a BF16 tie, which FP32 and FP64 round to different sides.
        let seed = if mask == CAPRI_NORM { 17 } else { 11 };
        let mut gpu = Engine::with_vocabulary(arm, seed, vocabulary)?;
        gpu.micro_silu = silu;
        gpu.narrow_products = silu;
        let shape = (width, hidden, vocabulary);
        let weights: Vec<_> = gpu.params.read()?.into_iter().map(f64::from).collect();
        gpu.forward(&rows)?;
        let bf16_factor = |x: f64| f64::from(f32::from(bf16::from_f32(x as f32)));
        let expected = rows
            .iter()
            .flat_map(|&row| logits(&weights, shape, mask, row, bf16_factor, silu));
        for (actual, expected) in gpu.read_logits(rows.len())?.into_iter().zip(expected) {
            assert!(
                (f64::from(actual) - expected).abs() < 2e-3,
                "W{width} H{hidden} V{vocabulary}, mask {}: {actual} versus {expected}",
                mask.0,
            );
        }
        // Check the FP32 adjoint with an unrounded forward so finite differences
        // measure its derivative even when BF16 rounding changes the ReLU mask.
        gpu.rounded_operands = None;
        gpu.forward(&rows)?;
        gpu.backward(rows.len())?;
        let grad = gpu.gradients.read()?;
        let ranges: Vec<_> = std::iter::once(0)
            .chain((0..=4).map(|i| width * (vocabulary + i * hidden)))
            .collect();
        // Check the tied table and both rectangular matrices in each layer.
        for group in ranges.windows(2) {
            let mut plus = weights.clone();
            let mut minus = weights.clone();
            let mut analytic = 0.0;
            let eps = 1e-6;
            for i in group[0]..group[1] {
                let direction = (((i * 17 + 5) % 23) as f64 - 11.0) / 11.0;
                plus[i] += eps * direction;
                minus[i] -= eps * direction;
                analytic += f64::from(grad[i]) * direction;
            }
            let numerical = (loss(&plus, shape, mask, &rows, silu)
                - loss(&minus, shape, mask, &rows, silu))
                / (2.0 * eps);
            assert!(
                (analytic - numerical).abs() < 1e-3 * numerical.abs().max(1.0),
                "W{width} H{hidden} V{vocabulary}, mask {}, weights {}..{}: GPU {analytic}, scalar {numerical}",
                mask.0,
                group[0],
                group[1],
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA GPU with TF32 Tensor Cores"]
fn gpu_tf32_forward_matches_scalar_silu_logits() -> Result<()> {
    let arm = Arm::CapriProjectedStack {
        depth: 8u16.try_into()?,
        width: 16,
        hidden: 16,
        mask: CAPRI_NORM,
    };
    let mut gpu = Engine::new(arm, 17)?;
    gpu.micro_silu = true;
    use super::super::{MmaFactors, Tf32Gradients};
    let rows = [[7, 7, 1], [0, 9, 0], [6, 3, 2]];
    let weights: Vec<_> = gpu.params.read()?.into_iter().map(f64::from).collect();
    // cvt.rna.tf32.f32 rounds halfway values away from zero.
    let tf32: fn(f64) -> f64 =
        |x| f64::from(f32::from_bits(((x as f32).to_bits() + 0x1000) & !0x1fff));
    let bf16: fn(f64) -> f64 = |x| f64::from(f32::from(bf16::from_f32(x as f32)));
    for (factors, round) in [(MmaFactors::Tf32, tf32), (MmaFactors::Bf16, bf16)] {
        gpu.enable_tf32(Some(factors), Tf32Gradients::All)?;
        let expected = rows
            .iter()
            .flat_map(|&row| logits(&weights, (16, 16, P), CAPRI_NORM, row, round, true));
        gpu.forward(&rows)?;
        for (actual, reference) in gpu.read_logits(rows.len())?.into_iter().zip(expected) {
            assert!(
                (f64::from(actual) - reference).abs() < 0.01,
                "{actual} versus {reference}"
            );
        }
    }
    Ok(())
}

/// Capri-Micro v2 multiplies in FP32: its logits match the binary64 reference to FP32 accuracy, and
/// its gradient matches central differences of the binary64 loss, in every weight group.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_capri_micro_v2_matches_scalar_fp32_forward_and_gradients() -> Result<()> {
    let (width, hidden, depth) = (16, 16, 4);
    let arm = Arm::CapriProjectedStack {
        depth: depth.try_into()?,
        width,
        hidden,
        mask: CAPRI_MICRO_V2,
    };
    let mut gpu = Engine::new(arm, 11)?;
    gpu.micro_silu = true;
    gpu.fp32_products();
    let rows = [[7, 7, 1], [0, 9, 0], [6, 3, 2], [96, 95, 50]];
    let shape = (width, hidden, P);
    let weights: Vec<_> = gpu.params.read()?.into_iter().map(f64::from).collect();
    gpu.forward(&rows)?;
    let expected = rows
        .iter()
        .flat_map(|&row| logits(&weights, shape, CAPRI_MICRO_V2, row, std::convert::identity, true));
    for (actual, expected) in gpu.read_logits(rows.len())?.into_iter().zip(expected) {
        assert!(
            (f64::from(actual) - expected).abs() < 1e-4 * expected.abs().max(1.0),
            "{actual} versus {expected}"
        );
    }
    gpu.backward(rows.len())?;
    let grad = gpu.gradients.read()?;
    let ranges: Vec<_> = std::iter::once(0)
        .chain((0..=2 * depth as usize).map(|i| width * (P + i * hidden)))
        .collect();
    for group in ranges.windows(2) {
        let (mut plus, mut minus, mut analytic) = (weights.clone(), weights.clone(), 0.0);
        let eps = 1e-6;
        for i in group[0]..group[1] {
            let direction = (((i * 17 + 5) % 23) as f64 - 11.0) / 11.0;
            plus[i] += eps * direction;
            minus[i] -= eps * direction;
            analytic += f64::from(grad[i]) * direction;
        }
        let numerical = (loss(&plus, shape, CAPRI_MICRO_V2, &rows, true)
            - loss(&minus, shape, CAPRI_MICRO_V2, &rows, true))
            / (2.0 * eps);
        assert!(
            (analytic - numerical).abs() < 1e-3 * numerical.abs().max(1.0),
            "weights {}..{}: GPU {analytic}, scalar {numerical}",
            group[0],
            group[1],
        );
    }
    Ok(())
}
