use super::*;

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

fn rms(x: &mut [f64], epsilon: f64) {
    let denominator = (dot(x, x) / x.len() as f64 + epsilon).sqrt();
    for v in x {
        *v /= denominator;
    }
}

fn linear(x: &[f64], weights: &[impl Copy + Into<f64>], out: usize) -> Vec<f64> {
    (0..out)
        .map(|j| {
            x.iter()
                .zip(weights.chunks_exact(out))
                .map(|(v, w)| v * Into::<f64>::into(w[j]))
                .sum()
        })
        .collect()
}

fn mean_ce(logits: &[f64], labels: &[u32], vocab: usize) -> f64 {
    let mut total = 0.0;
    let mut count = 0;
    for (row, &label) in logits.chunks_exact(vocab).zip(labels) {
        if let Some(target) = row.get(label as usize) {
            let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mass: f64 = row.iter().map(|x| (x - max).exp()).sum();
            total += mass.ln() + (max - target);
            count += 1;
        }
    }
    total / count as f64
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn yarn_matches_materialized_frequencies_and_attention_gain() -> Result<()> {
    let shape = Shape {
        vocab: 7,
        width: 32,
        heads: 1,
        layers: 1,
        max_batch: 1,
        max_length: 16,
        ffn_width: None,
        middle_passes: 1,
    };
    let mut engine = Engine::with_position(shape, 41, Position::LeRope)?;
    let mut weights = engine.weights()?;
    let bands = engine.frequency_offsets();
    // Leave every band below one training rotation, including the fastest.
    weights[bands.clone()].fill(-1.0);
    engine.restore(&weights)?;
    let yarn = Yarn {
        training_length: NonZeroUsize::new(4).unwrap(),
        temperature_coefficient: 0.1,
    };
    let tokens: Vec<_> = (0..16).map(|i| (3 * i + 1) % 7).collect();
    let labels = [u32::MAX; 16];
    engine.forward(&tokens[..4], &labels[..4], 1, 4)?;
    let short = engine.logits.part(..4 * shape.vocab).unwrap().read()?;
    engine.forward_yarn(&tokens[..4], &labels[..4], 1, 4, yarn)?;
    assert_eq!(
        short,
        engine.logits.part(..4 * shape.vocab).unwrap().read()?
    );
    engine.forward(&tokens, &labels, 1, 16)?;
    let naive = engine.logits.read()?;
    engine.forward_yarn(&tokens, &labels, 1, 16, yarn)?;
    let extended = engine.logits.read()?;
    assert_eq!(weights, engine.weights()?);
    engine.forward(&tokens, &labels, 1, 16)?;
    assert_eq!(naive, engine.logits.read()?);
    assert!(
        naive
            .iter()
            .zip(&extended)
            .any(|(a, b)| (a - b).abs() > 1e-3)
    );
    for offset in &mut weights[bands] {
        *offset -= 4.0_f32.ln();
    }
    weights[engine.blocks[0].score_scales] *= (1.0 + 0.1 * 4.0_f32.ln()).powi(2);
    let expected = reference(&engine, &weights, &tokens, 16);
    for (actual, expected) in extended.into_iter().zip(expected) {
        assert!((f64::from(actual) - expected).abs() < 2e-5);
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA"]
fn axial_yarn_matches_unequal_axis_interpolation_and_volume_gain() -> Result<()> {
    check_axial_yarn([2, 4], [[-1, 2], [1, -3], [2, 1], [0, 0]])?;
    check_axial_yarn([2, 4, 8], [[-1, 2, 3], [1, -3, 2], [2, 1, -2], [0, 0, 0]])?;
    check_axial_yarn(
        [2, 4, 8, 3],
        [[-1, 2, 3, -1], [1, -3, 2, 3], [2, 1, -2, 2], [0, 0, 0, 0]],
    )?;
    check_axial_yarn(
        [2, 4, 8, 3, 2],
        [
            [-1, 2, 3, -1, 4],
            [1, -3, 2, 3, -2],
            [2, 1, -2, 2, 1],
            [0, 0, 0, 0, 0],
        ],
    )
}

fn check_axial_yarn<const D: usize>(scale: [usize; D], points: [Point<D>; 4]) -> Result<()> {
    let shape = Shape {
        vocab: 7,
        width: 32,
        heads: 1,
        layers: 1,
        max_batch: 1,
        max_length: 4,
        ffn_width: None,
        middle_passes: 1,
    };
    let mut engine = Engine::with_position(shape, 41, Position::LeRope)?;
    let mut weights = engine.weights()?;
    let bands = engine.frequency_offsets();
    // Each learned band turns less than once on its training axis.
    weights[bands.clone()].fill(-1.0);
    engine.restore(&weights)?;
    let extent = |lengths: [usize; D]| lengths.map(|n| NonZeroUsize::new(n).unwrap());
    let yarn = AxialYarn {
        training_extent: extent([4; D]),
        document_extent: extent(scale.map(|ext| 4 * ext)),
        temperature_coefficient: 0.1,
    };
    let tokens = [0, 2, 3, 4];
    let labels = [u32::MAX; 4];
    let extended = points.map(|point| std::array::from_fn(|axis| point[axis] * scale[axis] as i32));
    engine.forward_axial(&tokens, &labels, 1, &points)?;
    let baseline = engine.logits.read()?;
    engine.forward_axial_yarn(
        &tokens,
        &labels,
        1,
        &points,
        AxialYarn {
            document_extent: yarn.training_extent,
            ..yarn
        },
    )?;
    assert_eq!(baseline, engine.logits.read()?);
    engine.forward_axial_yarn(&tokens, &labels, 1, &extended, yarn)?;
    let actual = engine.logits.read()?;
    assert_eq!(weights, engine.weights()?);
    for (band, idx) in bands.enumerate() {
        weights[idx] -= (scale[band % D] as f32).ln();
    }
    let volume = scale.iter().product::<usize>() as f32;
    weights[engine.blocks[0].score_scales] *= (1.0 + 0.1 * volume.ln()).powi(2);
    let expected = reference_with_geometry(
        &engine,
        &weights,
        &tokens,
        points.len(),
        None,
        Some(&extended),
    );
    for (got, expected) in actual.into_iter().zip(expected) {
        assert!((f64::from(got) - expected).abs() < 2e-5);
    }
    engine.forward_axial(&tokens, &labels, 1, &points)?;
    assert_eq!(baseline, engine.logits.read()?);
    Ok(())
}

fn reference(
    engine: &Engine,
    weights: &[impl Copy + Into<f64>],
    tokens: &[u32],
    length: usize,
) -> Vec<f64> {
    reference_with_geometry::<2>(engine, weights, tokens, length, None, None)
}

fn reference_with_geometry<const D: usize>(
    engine: &Engine,
    weights: &[impl Copy + Into<f64>],
    tokens: &[u32],
    length: usize,
    visibility: Option<&[Vec<usize>]>,
    points: Option<&[Point<D>]>,
) -> Vec<f64> {
    let c = engine.config;
    let width = c.width;
    let d = c.head_width();
    let bands = d / 2;
    let alpha = engine.parameters.alpha;
    let scale = (2.0 * c.layers as f64).sqrt().recip();
    let milli = engine.milli.is_some();
    let table: Vec<_> = weights[..c.vocab * width]
        .chunks_exact(width)
        .map(|word| {
            let mut row: Vec<f64> = word.iter().copied().map(Into::into).collect();
            if milli {
                rms(&mut row, 1e-5);
            }
            row
        })
        .collect();
    let mut logits = Vec::new();
    for tokens in tokens.chunks_exact(length) {
        let embedding: Vec<_> = tokens
            .iter()
            .enumerate()
            .map(|(position, &id)| {
                let mut row = table[id as usize].clone();
                if let Some(offset) = engine.parameters.absolute {
                    for (column, entry) in row.iter_mut().enumerate() {
                        *entry += weights[offset + position * width + column].into();
                    }
                }
                row
            })
            .collect();
        let mut saved: Vec<Vec<Vec<f64>>> = Vec::new();
        for step in &engine.execution.steps {
            let p = engine.blocks[step.layer];
            let mut x = step.input.map_or(&embedding, |i| &saved[i]).clone();
            if let Some(previous) = step.message {
                for (x, m) in x.iter_mut().zip(&saved[previous]) {
                    let mut m = m.clone();
                    if !milli {
                        rms(&mut m, 1e-5);
                    }
                    for (value, message) in x.iter_mut().zip(m) {
                        *value += scale * message;
                    }
                }
            }
            let extent = relative::extent(c);
            let biases = p.relative.map(|r| {
                x.iter()
                    .map(|row| {
                        let columns = c.heads * relative::CHANNELS;
                        let mut projected = linear(row, &weights[r.projection..], columns);
                        for (value, &scale) in projected.iter_mut().zip(&weights[r.scales..]) {
                            *value *= Into::<f64>::into(scale);
                        }
                        projected
                            .as_chunks::<{ relative::CHANNELS }>()
                            .0
                            .iter()
                            .flat_map(|head| {
                                let clip = (8.0 / (dot(head, head).sqrt() + 1e-6)).min(1.0);
                                let mut scores = linear(head, &weights[r.bank..], extent);
                                scores.iter_mut().for_each(|x| *x *= clip);
                                scores
                            })
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>()
            });
            let mut qkv: Vec<_> = x
                .iter()
                .map(|row| {
                    let mut packed = linear(row, &weights[p.qkv..], 3 * width);
                    let parts = engine.attention_norms.input_parts;
                    if parts != 0 {
                        let mut normalized = row.clone();
                        rms(&mut normalized, 1e-5);
                        let alternate = linear(&normalized, &weights[p.qkv..], 3 * width);
                        for (part, (block, alternative)) in packed
                            .chunks_exact_mut(width)
                            .zip(alternate.chunks_exact(width))
                            .enumerate()
                        {
                            if parts & (1 << part) != 0 {
                                block.copy_from_slice(alternative);
                            }
                        }
                    }
                    packed
                })
                .collect();
            for (t, row) in qkv.iter_mut().enumerate() {
                if engine.attention.has_joint_qk() {
                    let (queries, remaining) = row.split_at_mut(width);
                    let (keys, _) = remaining.split_at_mut(width);
                    for (query, key) in queries.chunks_exact_mut(d).zip(keys.chunks_exact_mut(d)) {
                        let energy = dot(query, query) + dot(key, key);
                        let divisor = (energy / (2 * d) as f64 + f64::from(f32::EPSILON)).sqrt();
                        for coordinate in query.iter_mut().chain(key.iter_mut()) {
                            *coordinate /= divisor;
                        }
                    }
                }
                for (part, head) in row.chunks_exact_mut(d).enumerate() {
                    let projection = part / c.heads;
                    if engine.attention.projected_norm[projection] {
                        rms(head, f64::from(f32::EPSILON));
                    }
                    if projection == 2 {
                        continue;
                    }
                    for b in 0..bands {
                        let frequency = if biases.is_some()
                            || matches!(engine.position, Position::NoPe | Position::Absolute)
                            || (engine.position == Position::PartialRope && b >= 3 * bands / 4)
                        {
                            0.0
                        } else {
                            10_000_f64.powf(-2.0 * b as f64 / d as f64)
                                * Into::<f64>::into(weights[alpha + b]).exp()
                        };
                        let coordinate =
                            points.map_or(t as f64, |points| f64::from(points[t][b % D]));
                        let (sin, cos) = (coordinate * frequency).sin_cos();
                        let (a, z) = (head[b], head[b + bands]);
                        head[b] = a * cos - z * sin;
                        head[b + bands] = a * sin + z * cos;
                    }
                }
            }
            for (t, row) in x.iter_mut().enumerate() {
                let keys = visibility.map_or_else(|| (0..=t).collect(), |rows| rows[t].clone());
                let mut attended = vec![0.0; width];
                for h in 0..c.heads {
                    let at = h * d;
                    let q = &qkv[t][at..at + d];
                    let s: f64 = weights[p.score_scales + h].into();
                    let length_gain = if engine.attention.ssmax {
                        (keys.len() as f64).ln()
                    } else {
                        1.0
                    };
                    let before_scale = engine.attention.score_norm_before_scale();
                    let scale = s * length_gain;
                    let gain = if before_scale { 1.0 } else { scale } / (d as f64).sqrt();
                    let mut scores: Vec<_> = keys
                        .iter()
                        .map(|&key| {
                            let row = &qkv[key];
                            let mut score = gain * dot(q, &row[width + at..width + at + d]);
                            if let Some(biases) = &biases
                                && t - key < extent
                            {
                                score += biases[t][h * extent + t - key];
                            }
                            score
                        })
                        .collect();
                    if engine.attention.has_score_norm() {
                        rms(&mut scores, 1e-5);
                    }
                    if before_scale {
                        scores.iter_mut().for_each(|score| *score *= scale);
                    }
                    if engine.attention.score_norm_on_both_sides() {
                        rms(&mut scores, 1e-5);
                    }
                    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let masses: Vec<_> = scores.iter().map(|value| (value - max).exp()).collect();
                    let total = masses.iter().sum::<f64>();
                    for (&key, mass) in keys.iter().zip(masses) {
                        for j in 0..d {
                            attended[at + j] += mass / total * qkv[key][2 * width + at + j];
                        }
                    }
                }
                if engine.attention_norms.context.is_some() {
                    rms(&mut attended, 1e-5);
                }
                let mut att = linear(&attended, &weights[p.output..], width);
                if engine.attention_norms.write.is_some() {
                    rms(&mut att, 1e-5);
                }
                if engine.attention_norms.skip {
                    rms(row, 1e-5);
                }
                att.iter_mut()
                    .for_each(|value| *value *= f64::from(engine.gains.attention));
                if engine.attention_norms.scaled_write.is_some() {
                    rms(&mut att, 1e-5);
                }
                for (value, branch) in row.iter_mut().zip(att) {
                    *value += branch;
                }
                if !milli || engine.attention_norms.sum.is_some() {
                    rms(row, 1e-5);
                }
                let mut pre = linear(row, &weights[p.up..], c.inner_width());
                if !milli {
                    rms(&mut pre, 1e-5);
                }
                pre.iter_mut().for_each(|value| {
                    *value = if engine.silu {
                        *value / (1.0 + (-*value).exp())
                    } else {
                        value.max(0.0)
                    };
                });
                if milli {
                    rms(&mut pre, 1e-5);
                }
                let mut write = linear(&pre, &weights[p.down..], width);
                if milli {
                    rms(&mut write, 1e-5);
                }
                for (value, branch) in row.iter_mut().zip(write) {
                    *value += scale * branch;
                }
            }
            saved.push(x);
        }
        for mut row in saved.pop().unwrap() {
            if !milli {
                rms(&mut row, 1e-5);
            }
            logits.extend(table.iter().map(|word| dot(&row, word)));
        }
    }
    logits
}

#[test]
#[ignore = "requires CUDA"]
fn milli_forward_and_adjoint_match_scalar_ablation_references() -> Result<()> {
    let shape = Shape {
        vocab: 7,
        width: 32,
        heads: 1,
        layers: 3,
        max_batch: 2,
        max_length: 4,
        ffn_width: NonZeroUsize::new(48),
        middle_passes: 3,
    };
    let tokens = [0, 2, 1, 3, 1, 4, 0, 3];
    let labels = [
        u32::MAX,
        u32::MAX,
        u32::MAX,
        2,
        u32::MAX,
        u32::MAX,
        u32::MAX,
        4,
    ];
    let mask = [vec![0], vec![0, 1], vec![1, 2], vec![0, 2, 3]];
    let cases = [
        (Position::LeRope, true, true, Some(mask.as_slice()), None),
        (Position::LeRope, true, true, None, None),
        (Position::LeRope, false, true, None, None),
        (Position::LeRope, true, false, None, None),
        (Position::LeRope, true, false, Some(mask.as_slice()), None),
        (Position::Absolute, true, true, None, None),
    ]
    .into_iter()
    .chain(
        (0..32)
            .chain([32, 64, 128, 256, 2048, 2048 | 8, 2048 | 16, 2048 | 24])
            .chain([512, 1024, 1536, 513, 1025, 1537])
            .chain([4095, 4094, 4095 ^ 24, 4095 ^ 2, 4095 ^ 4])
            .chain([
                4096,
                4096 | 64,
                4096 | 2048,
                8192,
                8192 | 24,
                32768,
                32768 | 16384 | 4096 | 2,
                8192 | 4096 | 64,
                (4095 ^ 24 ^ 2048) | 4096 | 8192,
            ])
            .map(|bits| (Position::LeRope, true, true, None, Some(bits))),
    )
    .map(|case| (case, false))
    .chain([((Position::LeRope, true, true, None, Some(12290)), true)]);
    let mut shared_initialization = None;
    for ((position, qk_norm, ssmax, visibility, norms), silu) in cases {
        let mut engine = if let Some(bits) = norms {
            let shape = Shape {
                middle_passes: 1,
                ..shape
            };
            Engine::milli_attention_norms(shape, 43, bits)?
        } else {
            Engine::milli(shape, 43, position, visibility, qk_norm, ssmax)?
        };
        engine.silu = silu;
        assert_eq!(
            engine.attention.projected_norm,
            norms.map_or([qk_norm, qk_norm, false], |bits| [
                bits & 8 != 0,
                bits & 16 != 0,
                bits & 64 != 0,
            ]),
        );
        if let Some(bits) = norms {
            let default = bits & 1 != 0;
            let input = [
                default != (bits & 512 != 0),
                default != (bits & 1024 != 0),
                default,
            ];
            assert_eq!(
                engine.attention_norms.input_parts,
                input
                    .into_iter()
                    .enumerate()
                    .map(|(i, active)| u32::from(active) << i)
                    .sum::<u32>()
            );
            assert_eq!(engine.attention_norms.skip, bits & 32 != 0);
            assert_eq!(engine.attention_norms.context.is_some(), bits & 128 != 0);
            assert_eq!(
                engine.attention_norms.scaled_write.is_some(),
                bits & 256 != 0
            );
            assert_eq!(engine.attention.has_joint_qk(), bits & 4096 != 0);
            assert_eq!(
                engine.attention.has_score_norm(),
                bits & (2048 | 8192 | 32768) != 0
            );
            assert_eq!(
                engine.attention.score_norm_before_scale(),
                bits & (8192 | 32768) != 0
            );
            assert_eq!(
                engine.attention.score_norm_on_both_sides(),
                bits & 32768 != 0
            );
            assert_eq!(
                engine.gains.attention,
                if bits & 16384 != 0 {
                    1.0
                } else {
                    (2.0 * shape.layers as f32).sqrt().recip()
                }
            );
        }
        let mut weights = engine.weights()?;
        if norms.is_some() {
            assert_eq!(
                &weights,
                shared_initialization.get_or_insert_with(|| weights.clone())
            );
        }
        if matches!(norms, Some(32768)) {
            for block in &engine.blocks {
                weights[block.score_scales] = -0.005;
            }
            engine.parameters.values.write(&weights)?;
        }
        if norms == Some(8192 | 4096 | 64) {
            for block in &engine.blocks {
                weights[block.score_scales] *= -1.0;
            }
            engine.parameters.values.write(&weights)?;
        }
        let batch = engine.forward_batch(&tokens, &labels, 2, 4, RotaryContext::<2>::Linear)?;
        let reference =
            |w: &[f64]| reference_with_geometry::<2>(&engine, w, &tokens, 4, visibility, None);
        let weights: Vec<_> = weights.into_iter().map(f64::from).collect();
        for (actual, expected) in engine.logits.read()?.into_iter().zip(reference(&weights)) {
            assert!(
                (f64::from(actual) - expected).abs() < 3e-5,
                "{actual} versus {expected}"
            );
        }
        engine.backward(batch)?;
        let gradients = engine.parameters.gradient.read()?;
        let mut rng = Random::new(71);
        let direction: Vec<_> = weights.iter().map(|_| rng.gauss(0.0, 1.0)).collect();
        let loss = |delta: f64| {
            let shifted: Vec<_> = weights
                .iter()
                .zip(&direction)
                .map(|(w, d)| w + delta * d)
                .collect();
            mean_ce(&reference(&shifted), &labels, shape.vocab)
        };
        let delta = 1e-6;
        let expected = (loss(delta) - loss(-delta)) / (2.0 * delta);
        let actual: f64 = gradients
            .iter()
            .zip(&direction)
            .map(|(&g, &v)| f64::from(g) * v)
            .sum();
        assert!(
            (actual - expected).abs() < 5e-4 * (1.0 + expected.abs()),
            "qk_norm={qk_norm}, ssmax={ssmax}, norms={norms:?}: {actual} versus {expected}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA"]
fn axial_logits_and_shared_frequency_gradients_match_the_scalar_reference() -> Result<()> {
    check_axial_gradients([[-2, 4], [3, -3], [-1, -5], [2, 1]])?;
    check_axial_gradients([[-2, 4, 7], [3, -3, -5], [-1, -5, 2], [2, 1, 4]])?;
    check_axial_gradients([
        [-2, 4, 7, -8],
        [3, -3, -5, 6],
        [-1, -5, 2, -4],
        [2, 1, 4, 3],
    ])?;
    check_axial_gradients([
        [-2, 4, 7, -8, -11],
        [3, -3, -5, 6, 8],
        [-1, -5, 2, -4, 4],
        [2, 1, 4, 3, -2],
    ])
}

fn check_axial_gradients<const D: usize>(points: [Point<D>; 4]) -> Result<()> {
    let shape = Shape {
        vocab: 7,
        width: 32,
        heads: 1,
        layers: 3,
        max_batch: 2,
        max_length: 4,
        ffn_width: None,
        middle_passes: 2,
    };
    let mut engine = Engine::with_position(shape, 57, Position::LeRope)?;
    let tokens = [0, 2, 3, 4, 2, 0, 5, 4];
    let labels = [
        u32::MAX,
        u32::MAX,
        u32::MAX,
        2,
        u32::MAX,
        u32::MAX,
        u32::MAX,
        5,
    ];
    let mut weights = engine.weights()?;
    for (band, index) in engine.frequency_offsets().enumerate() {
        weights[index] = (band as f32 - 7.0) / 16.0;
    }
    engine.restore(&weights)?;
    engine.forward(&tokens, &labels, 2, points.len())?;
    let linear = engine.logits.read()?;
    let batch = engine.forward_batch(
        &tokens,
        &labels,
        2,
        points.len(),
        RotaryContext::Axial(&points),
    )?;
    let reference = |weights: &[f32]| {
        reference_with_geometry(&engine, weights, &tokens, points.len(), None, Some(&points))
    };
    let axial = engine.logits.read()?;
    assert_ne!(linear, axial);
    for (got, expected) in axial.into_iter().zip(reference(&weights)) {
        assert!((f64::from(got) - expected).abs() < 2e-5);
    }
    engine.backward(batch)?;
    let gradients = engine.parameters.gradient.read()?;
    let mut observed_axes = [false; D];
    for (band, index) in engine.frequency_offsets().enumerate() {
        let loss = |delta: f32| {
            let mut w = weights.clone();
            w[index] += delta;
            mean_ce(&reference(&w), &labels, shape.vocab)
        };
        let delta = 1e-3_f32;
        let difference = (loss(delta) - loss(-delta)) / (2.0 * f64::from(delta));
        let backward = f64::from(gradients[index]);
        assert!(
            (difference - backward).abs() < 2e-5,
            "band {band}: {difference} versus {backward}"
        );
        observed_axes[band % D] |= difference.abs() > 1e-4;
    }
    assert_eq!(observed_axes, [true; D]);
    engine.forward(&tokens, &labels, 2, points.len())?;
    assert_eq!(linear, engine.logits.read()?);
    Ok(())
}

#[test]
#[ignore = "requires CUDA"]
fn masked_replay_matches_scalar_logits_and_gradients() -> Result<()> {
    let shape = Shape {
        vocab: 7,
        width: 32,
        heads: 1,
        layers: 3,
        max_batch: 2,
        max_length: 9,
        ffn_width: None,
        middle_passes: 2,
    };
    let mask = [
        vec![0],
        vec![1],
        vec![0, 2],
        vec![1, 3],
        vec![2, 4],
        vec![3, 5],
        vec![4, 6],
        vec![5, 7],
        vec![6, 7, 8],
    ];
    let mut engine = Engine::with_visibility(shape, 43, Position::LeRope, Some(&mask))?;
    let weights = engine.weights()?;
    let tokens = [0, 1, 2, 2, 2, 2, 2, 2, 3, 1, 0, 2, 2, 2, 2, 2, 2, 3];
    let mut labels = [u32::MAX; 18];
    labels[8] = 1;
    labels[17] = 0;
    engine.set_middle_passes(1)?;
    engine.forward(&tokens, &labels, 2, shape.max_length)?;
    let shallow = engine.logits.read()?;
    let first = &shallow[8 * shape.vocab..9 * shape.vocab];
    let swapped = &shallow[17 * shape.vocab..];
    assert!(
        first
            .iter()
            .zip(swapped)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    engine.set_middle_passes(2)?;
    let batch = engine.forward_batch(
        &tokens,
        &labels,
        2,
        shape.max_length,
        RotaryContext::<2>::Linear,
    )?;
    let reference = |weights: &[f32]| {
        reference_with_geometry::<2>(
            &engine,
            weights,
            &tokens,
            shape.max_length,
            Some(&mask),
            None,
        )
    };
    let logits = engine.logits.read()?;
    for (got, expected) in logits.into_iter().zip(reference(&weights)) {
        assert!((f64::from(got) - expected).abs() < 6e-6);
    }
    engine.backward(batch)?;
    let gradients = engine.parameters.gradient.read()?;
    let mut rng = Random::new(71);
    let direction: Vec<_> = weights.iter().map(|_| rng.gauss(0.0, 1.0) as f32).collect();
    let loss = |epsilon| {
        let perturbed: Vec<_> = weights
            .iter()
            .zip(&direction)
            .map(|(&w, &d)| w + epsilon * d)
            .collect();
        mean_ce(&reference(&perturbed), &labels, shape.vocab)
    };
    let delta = 1e-4_f32;
    let difference = (loss(delta) - loss(-delta)) / (2.0 * f64::from(delta));
    let backward: f64 = gradients
        .iter()
        .zip(&direction)
        .map(|(&g, &v)| f64::from(g) * f64::from(v))
        .sum();
    assert!(
        (difference - backward).abs() < 2e-3 * (1.0 + difference.abs()),
        "{difference} versus {backward}"
    );
    Ok(())
}

#[test]
#[ignore = "requires CUDA"]
fn logits_causality_and_training_gradients_match_references() -> Result<()> {
    let config = Shape {
        width: 32,
        heads: 2,
        layers: 2,
        vocab: 7,
        max_batch: 2,
        max_length: 4,
        ffn_width: None,
        middle_passes: DEFAULT_MIDDLE_PASSES,
    };
    let mut engine = Engine::new(config, 71)?;
    let mut weights = engine.weights()?;
    let alpha = engine.parameters.alpha;
    for (i, freq) in weights[alpha..alpha + config.head_width() / 2]
        .iter_mut()
        .enumerate()
    {
        *freq = (i as f32 - 2.0) * 0.05;
    }
    let score_scales = engine.blocks[0].score_scales;
    assert_eq!(&weights[score_scales..], &[1.0; 4]);
    weights[score_scales..].copy_from_slice(&[0.0, -0.4, 0.65, 1.3]);
    engine.restore(&weights)?;
    let tokens = [0, 1, 2, 5, 2, 4, 3, 6];
    let labels = [1, 2, u32::MAX, 3, 4, u32::MAX, 5, 0];
    let rows = tokens.len() * config.vocab;
    let batch = engine.forward_batch(&tokens, &labels, 2, 4, RotaryContext::<2>::Linear)?;
    let logits = engine.logits.part(..rows).unwrap().read()?;
    let want = reference(&engine, &weights, &tokens, 4);
    for (&got, expected) in logits.iter().zip(want) {
        assert!(
            (f64::from(got) - expected).abs() < 4e-6,
            "{got} != {expected}"
        );
    }
    let mut changed = tokens;
    changed[3] = 4;
    changed[7] = 5;
    engine.forward(&changed, &labels, 2, 4)?;
    let new = engine.logits.part(..rows).unwrap().read()?;
    for t in [0, 1, 2, 4, 5, 6] {
        let range = t * config.vocab..(t + 1) * config.vocab;
        assert_eq!(logits[range.clone()], new[range]);
    }

    engine.forward(&tokens, &labels, 2, 4)?;
    engine.backward(batch)?;
    let gradient = engine.parameters.gradient.read()?;
    let mut rng = Random::new(11);
    let probes = [
        ("all", 0..weights.len(), 0.0001),
        ("LeRoPE", alpha..alpha + config.head_width() / 2, 0.003),
        ("score scales", score_scales..weights.len(), 0.003),
    ];
    for (name, range, delta) in probes {
        let mut direction: Vec<f32> = (0..weights.len())
            .map(|_| rng.gauss(0.0, 1.0) as f32)
            .collect();
        direction[..range.start].fill(0.0);
        direction[range.end..].fill(0.0);
        let exact: f64 = gradient
            .iter()
            .zip(&direction)
            .map(|(&g, &d)| f64::from(g) * f64::from(d))
            .sum();
        let mut losses = [0.0; 2];
        for (sign, loss) in [-1.0, 1.0].into_iter().zip(&mut losses) {
            let perturb: Vec<_> = weights
                .iter()
                .zip(&direction)
                .map(|(&x, &d)| x + sign * delta * d)
                .collect();
            *loss = mean_ce(
                &reference(&engine, &perturb, &tokens, 4),
                &labels,
                config.vocab,
            );
        }
        let finite = (losses[1] - losses[0]) / f64::from(2.0 * delta);
        println!("{name}: analytic={exact:.8}, finite difference={finite:.8}");
        assert!(exact.abs() > 1e-5);
        let tolerance = if name == "all" {
            0.002 * (1.0 + finite.abs())
        } else {
            5e-7
        };
        assert!((finite - exact).abs() < tolerance);
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA"]
fn remaining_head_widths_match_the_scalar_forward() -> Result<()> {
    for width in [32, 128] {
        let config = Shape {
            width,
            heads: 1,
            layers: 1,
            vocab: 7,
            max_batch: 1,
            max_length: 3,
            ffn_width: None,
            middle_passes: DEFAULT_MIDDLE_PASSES,
        };
        let mut engine = Engine::new(config, 23)?;
        let tokens = [0, 2, 1];
        engine.forward(&tokens, &[4, 3, 2], 1, tokens.len())?;
        let expected = reference(&engine, &engine.weights()?, &tokens, tokens.len());
        for (&got, want) in engine.logits.read()?.iter().zip(expected) {
            assert!(
                (f64::from(got) - want).abs() < 4e-6,
                "head width {width}: {got} != {want}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA"]
fn replays_start_at_the_prelude_and_train_shared_weights() -> Result<()> {
    check_replay(None, DEFAULT_MIDDLE_PASSES)?;
    check_replay(NonZeroUsize::new(113), 4)
}

fn check_replay(ffn_width: Option<NonZeroUsize>, middle_passes: usize) -> Result<()> {
    let shape = Shape {
        width: 32,
        heads: 2,
        layers: 4,
        vocab: 7,
        max_batch: 2,
        max_length: 4,
        ffn_width,
        middle_passes,
    };
    let mut engine = Engine::new(shape, 71)?;
    let tokens = [0, 1, 2, 5, 2, 4, 3, 6];
    let labels = [1, 2, u32::MAX, 3, 4, u32::MAX, 5, 0];
    let count = tokens.len() * shape.width;
    let weights = engine.weights()?;
    let mut rng = Random::new(55);
    let batch = engine.forward_batch(&tokens, &labels, 2, 4, RotaryContext::<2>::Linear)?;
    let full = engine.logits.read()?;
    assert_ne!(
        engine.execution.read_output(2, count)?,
        engine.execution.read_output(4, count)?
    );
    assert_ne!(
        engine.execution.read_output(4, count)?,
        engine.execution.read_output(6, count)?
    );
    for (&got, want) in full.iter().zip(reference(&engine, &weights, &tokens, 4)) {
        assert!(
            (f64::from(got) - want).abs() < 5e-6,
            "replay logit {got} != {want}"
        );
    }
    engine.forward(&[0, 1, 2, 4, 2, 4, 3, 5], &labels, 2, 4)?;
    let changed = engine.logits.read()?;
    for t in [0, 1, 2, 4, 5, 6] {
        let range = t * shape.vocab..(t + 1) * shape.vocab;
        assert_eq!(full[range.clone()], changed[range]);
    }

    engine.forward(&tokens, &labels, 2, 4)?;
    engine.backward(batch)?;
    let gradient = engine.parameters.gradient.read()?;
    let projection = shape.width * shape.inner_width();
    let block = engine.blocks[1];
    let ranges = [
        ("prelude", engine.blocks[0].qkv..engine.blocks[1].qkv),
        ("shared core", engine.blocks[1].qkv..engine.blocks[3].qkv),
        (
            "shared score scales",
            engine.blocks[1].score_scales..engine.blocks[3].score_scales,
        ),
        ("shared FFN up", block.up..block.down),
        ("shared FFN down", block.down..block.down + projection),
    ];
    let delta = 1e-6;
    for (name, range) in ranges {
        let mut direction = vec![0.0; weights.len()];
        direction[range]
            .iter_mut()
            .for_each(|x| *x = rng.gauss(0.0, 1.0) as f32);
        let exact: f64 = gradient
            .iter()
            .zip(&direction)
            .map(|(&g, &d)| f64::from(g) * f64::from(d))
            .sum();
        let loss = |sign: f64| {
            let perturbed: Vec<_> = weights
                .iter()
                .zip(&direction)
                .map(|(&x, &d)| f64::from(x) + sign * delta * f64::from(d))
                .collect();
            mean_ce(
                &reference(&engine, &perturbed, &tokens, 4),
                &labels,
                shape.vocab,
            )
        };
        let finite = (loss(1.0) - loss(-1.0)) / (2.0 * delta);
        println!("{name}: analytic={exact:.8}, finite difference={finite:.8}");
        assert!(exact.abs() > 1e-5);
        assert!((exact - finite).abs() < 4e-5 + 0.015 * finite.abs());
    }

    for passes in 1..=middle_passes {
        engine.set_middle_passes(passes)?;
        engine.forward(&tokens, &labels, 2, 4)?;
        let logits = engine.logits.read()?;
        if passes == middle_passes {
            assert_eq!(logits, full);
        }
        for (&got, want) in logits.iter().zip(reference(&engine, &weights, &tokens, 4)) {
            assert!((f64::from(got) - want).abs() < 5e-6);
        }
    }
    assert!(engine.set_middle_passes(middle_passes + 1).is_err());
    assert_eq!(engine.weights()?, weights);
    Ok(())
}

#[test]
#[ignore = "requires CUDA"]
fn retrieval_variants_change_only_the_selected_frequencies() -> Result<()> {
    let shape = Shape {
        vocab: 7,
        width: 32,
        heads: 1,
        layers: 2,
        max_batch: 1,
        max_length: 32,
        ffn_width: None,
        middle_passes: DEFAULT_MIDDLE_PASSES,
    };
    let tokens: Vec<_> = (0..shape.max_length as u32).map(|i| i % 7).collect();
    let labels = &tokens;
    let rows = tokens.len() * shape.vocab;
    let mut before = Vec::new();
    let mut after = Vec::new();
    for position in [
        Position::Rope,
        Position::PartialRope,
        Position::LeRope,
        Position::NoPe,
    ] {
        let mut engine = Engine::with_position(shape, 23, position)?;
        let initial = engine.weights()?;
        engine.forward(&tokens, labels, 1, tokens.len())?;
        let logits = engine.logits.part(..rows).unwrap().read()?;
        for (&got, expected) in
            logits
                .iter()
                .zip(reference(&engine, &initial, &tokens, tokens.len()))
        {
            assert!((f64::from(got) - expected).abs() < 4e-6);
        }
        before.push(logits);
        engine.update(&tokens, labels, 1, tokens.len(), 1, 1)?;
        let changed = engine.log_frequencies()?.iter().any(|&value| value != 0.0);
        assert_eq!(changed, position == Position::LeRope);
        let mut weights = engine.weights()?;
        weights[engine.frequency_offsets()].fill(0.0);
        after.push(weights);
    }
    assert_eq!(before[0], before[2]);
    assert_ne!(before[0], before[1]);
    assert_eq!(after[0], after[2]);
    assert_ne!(before[0], before[3]);
    Ok(())
}

#[test]
#[ignore = "requires CUDA"]
fn he_initialization_and_wsd_adamw_match_scalar_references() -> Result<()> {
    let shape = Shape {
        width: 32,
        heads: 1,
        layers: 1,
        vocab: 7,
        max_batch: 1,
        max_length: 2,
        ffn_width: NonZeroUsize::new(23),
        middle_passes: DEFAULT_MIDDLE_PASSES,
    };
    let mut engine = Engine::new(shape, 43)?;
    let initial = engine.weights()?;
    let block = engine.blocks[0];
    let mut rng = Random::new(43);
    let he = (2.0 / shape.width as f64).sqrt();
    let down_he = (2.0 / shape.inner_width() as f64).sqrt();
    for (offset, &value) in initial.iter().enumerate() {
        let expected =
            if offset < engine.parameters.alpha || (block.up..block.down).contains(&offset) {
                rng.gauss(0.0, he) as f32
            } else if offset >= block.score_scales {
                1.0
            } else if offset >= block.down {
                rng.gauss(0.0, down_he) as f32
            } else if offset < block.qkv {
                0.0
            } else {
                rng.gauss(0.0, 0.02) as f32
            };
        assert_eq!(value, expected);
    }
    assert_eq!(
        initial.len(),
        shape.vocab * shape.width
            + shape.head_width() / 2
            + 4 * shape.width.pow(2)
            + 2 * shape.width * shape.inner_width()
            + shape.heads
    );

    let gradient: Vec<_> = (0..initial.len())
        .map(|i| ((i % 11) as f32 - 5.0) * 0.02)
        .collect();
    let mut params: Vec<_> = initial.iter().map(|&x| f64::from(x)).collect();
    let mut first = vec![0.0; params.len()];
    let mut second = vec![0.0; params.len()];
    for step in 1..=2_i32 {
        let current: Vec<_> = gradient
            .iter()
            .map(|&x| if step == 1 { x } else { -2.0 * x })
            .collect();
        let rate = training::rate(step as u32, 100);
        engine.parameters.gradient.write(&current)?;
        engine.adamw(step as u32, rate as f32)?;
        for (i, &g) in current.iter().enumerate() {
            let g = f64::from(g);
            first[i] = 0.9 * first[i] + 0.1 * g;
            second[i] = 0.95 * second[i] + 0.05 * g * g;
            let m_hat = first[i] / (1.0 - 0.9_f64.powi(step));
            let v_hat = second[i] / (1.0 - 0.95_f64.powi(step));
            params[i] = params[i] * (1.0 - rate * 1e-4) - rate * m_hat / (v_hat.sqrt() + 1e-8);
        }
    }
    for (actual, expected, tolerance) in [
        (engine.weights()?, params, 2e-7),
        (engine.parameters.first.read()?, first, 1e-8),
        (engine.parameters.second.read()?, second, 1e-8),
    ] {
        for (actual, expected) in actual.into_iter().zip(expected) {
            assert!((f64::from(actual) - expected).abs() < tolerance);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA"]
fn inkling_position_bias_and_shared_gradients_match_the_scalar_reference() -> Result<()> {
    let shape = Shape {
        vocab: 13,
        width: 32,
        heads: 2,
        layers: 3,
        max_batch: 2,
        max_length: 12,
        ffn_width: None,
        middle_passes: DEFAULT_MIDDLE_PASSES,
    };
    let baseline = Engine::with_position(shape, 29, Position::LeRope)?.weights()?;
    let mut engine = Engine::with_position(shape, 29, Position::InklingBias)?;
    let mut weights = engine.weights()?;
    assert_eq!(&weights[..baseline.len()], baseline);
    let c = engine.blocks[1].relative.unwrap();
    let columns = shape.heads * relative::CHANNELS;
    for w in &mut weights[c.projection..c.scales] {
        *w *= 100.0;
    }
    engine.restore(&weights)?;
    let tokens: Vec<_> = (0..24).map(|i| (i * 3 / 2) % 13).collect();
    let labels: Vec<_> = (0..24).map(|i| (i * 5 + 2) % 13).collect();
    let batch = engine.forward_batch(&tokens, &labels, 2, 12, RotaryContext::<2>::Linear)?;
    let actual = engine.logits.read()?;
    let reference_logits = reference(&engine, &weights, &tokens, 12);
    for (&a, b) in actual.iter().zip(reference_logits) {
        assert!((f64::from(a) - b).abs() < 2e-5, "{a} != {b}");
    }
    engine.backward(batch)?;
    let gradient = engine.parameters.gradient.read()?;
    let mut rng = Random::new(17);
    for (name, range, delta) in [
        ("input embedding", 0..engine.parameters.alpha, 2e-5),
        ("relative projection", c.projection..c.scales, 2e-4),
        ("relative scales", c.scales..c.scales + columns, 2e-4),
        (
            "distance bank",
            c.bank..c.bank + relative::CHANNELS * relative::extent(shape),
            2e-4,
        ),
    ] {
        let mut direction = vec![0.0; weights.len()];
        for d in &mut direction[range] {
            *d = rng.gauss(0.0, 1.0) as f32;
        }
        let observed: f64 = gradient
            .iter()
            .zip(&direction)
            .map(|(&g, &d)| f64::from(g) * f64::from(d))
            .sum();
        let loss = |sign: f64| {
            let weights: Vec<_> = weights
                .iter()
                .zip(&direction)
                .map(|(&w, &d)| f64::from(w) + sign * delta * f64::from(d))
                .collect();
            mean_ce(
                &reference(&engine, &weights, &tokens, 12),
                &labels,
                shape.vocab,
            )
        };
        let expected = (loss(1.0) - loss(-1.0)) / (2.0 * delta);
        assert!(expected.abs() > 1e-5, "{name}: {expected}");
        assert!(
            (observed - expected).abs() < 1e-7 + 0.001 * expected.abs(),
            "{name}: {observed} != {expected}"
        );
    }
    let mut modified = tokens.clone();
    modified[11] = (modified[11] + 1) % shape.vocab as u32;
    engine.forward(&modified, &labels, 2, 12)?;
    let new = engine.logits.read()?;
    assert_eq!(actual[..11 * shape.vocab], new[..11 * shape.vocab]);
    assert_eq!(actual[12 * shape.vocab..], new[12 * shape.vocab..]);
    Ok(())
}
