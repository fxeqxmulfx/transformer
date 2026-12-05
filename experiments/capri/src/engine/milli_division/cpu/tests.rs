//! The CPU engine's kernels against plain loops, its gradients against finite differences of a plain FP64 model, and
//! its updates. Each kernel and each mask is a test of its own, so that a sanitizer can run them one at a time.
use super::kernels::{Product, product, transpose};
use super::ops::{LANES, Plane, ZERO, exp, rms, rms_back};
use super::{BANDS, BLOCK, Model, SQUARE, TILE, reference};
use crate::random::Random;

fn gauss(random: &mut Random, n: usize) -> Vec<f32> {
    (0..n).map(|_| random.gauss(0.0, 1.0) as f32).collect()
}

/// Each product of `n` outputs from 1 through 13, which takes each block width and each remainder, against its sum
/// in FP64, written into an output with its other elements kept.
fn check_products(accumulate: bool, sj: usize) {
    let mut random = Random::new(7);
    for n in 1..=13 {
        let (count, si, xs, os) = (5, if sj == 1 { 16 } else { 1 }, 20, 24);
        let w = gauss(&mut random, (count - 1) * si + (n - 1) * sj + 1);
        let x = gauss(&mut random, (count - 1) * xs + 16);
        let before = gauss(&mut random, (n - 1) * os + 16 + 3);
        let mut out = before.clone();
        product(
            &mut out,
            &w,
            &x,
            Product {
                count,
                si,
                sj,
                xs,
                os,
                n,
            },
            accumulate,
        );
        for (at, (&got, &old)) in out.iter().zip(&before).enumerate() {
            let (j, l) = (at / os, at % os);
            let expected = if j < n && l < 16 {
                let sum: f64 = (0..count)
                    .map(|i| f64::from(w[i * si + j * sj]) * f64::from(x[i * xs + l]))
                    .sum();
                sum + if accumulate { f64::from(old) } else { 0.0 }
            } else {
                f64::from(old)
            };
            assert!(
                (f64::from(got) - expected).abs() < 1e-5,
                "n {n}, element {at}: {got} for {expected}"
            );
        }
    }
}

#[test]
fn product_writes_rows_of_unit_stride_weights() {
    check_products(false, 1);
}

#[test]
fn product_adds_rows_of_unit_stride_weights() {
    check_products(true, 1);
}

#[test]
fn product_writes_rows_of_strided_weights() {
    check_products(false, 32);
}

#[test]
fn product_adds_rows_of_strided_weights() {
    check_products(true, 32);
}

#[test]
fn product_adds_rows_of_half_strided_weights() {
    check_products(true, 16);
}

fn check_transpose(rows: usize) {
    let mut random = Random::new(3);
    let x = gauss(&mut random, 32 * 32);
    let mut out = vec![f32::NAN; rows * 32 + 5];
    transpose(&mut out, &x, rows);
    for r in 0..rows {
        for f in 0..32 {
            assert_eq!(
                out[r * 32 + f].to_bits(),
                x[f * 32 + r].to_bits(),
                "row {r}, feature {f}"
            );
        }
    }
    assert!(out[rows * 32..].iter().all(|v| v.is_nan()));
}

#[test]
fn transpose_takes_the_first_16_lanes() {
    check_transpose(16);
}

#[test]
fn transpose_takes_all_32_lanes() {
    check_transpose(32);
}

#[test]
fn exponential_is_within_two_ulps() {
    let mut worst = 0u32;
    let mut x = -87.0f32;
    while x < 88.0 {
        let mut lanes = [x; 16];
        exp(&mut lanes);
        let expected = (f64::from(x)).exp() as f32;
        let ulps = lanes[0].to_bits().abs_diff(expected.to_bits());
        worst = worst.max(ulps);
        x += 0.013_7;
    }
    let mut one = [0.0f32; 16];
    exp(&mut one);
    assert_eq!(one, [1.0; 16]);
    let mut low = [-1e4f32; 16];
    exp(&mut low);
    assert!(low.iter().all(|&v| v > 0.0 && v < 1e-37));
    assert!(worst <= 2, "{worst} ulps");
}

/// The RMS norm's adjoint against finite differences of the norm in FP64.
#[test]
fn rms_back_is_the_adjoint_of_rms() {
    let mut random = Random::new(5);
    let mut x: Plane = ZERO;
    let mut dy: Plane = ZERO;
    for (row, drow) in x.iter_mut().zip(dy.iter_mut()) {
        for l in 0..LANES {
            row[l] = random.gauss(0.0, 1.0) as f32 * if l == 3 { 1e-3 } else { 1.0 };
            drow[l] = random.gauss(0.0, 1.0) as f32;
        }
    }
    let mut y = ZERO;
    let n = rms(&mut y, &x, 1e-5);
    let mut dx = ZERO;
    rms_back(&mut dx, &x, &n, &dy, false);
    let value = |x: &Plane, l: usize| {
        let mean = x.iter().map(|r| f64::from(r[l]).powi(2)).sum::<f64>() / 32.0;
        let inv = 1.0 / (mean + 1e-5).sqrt();
        x.iter()
            .zip(&dy)
            .map(|(r, d)| f64::from(r[l]) * inv * f64::from(d[l]))
            .sum::<f64>()
    };
    for l in 0..LANES {
        for f in [0, 7, 31] {
            let h = 1e-3;
            let (mut up, mut down) = (x, x);
            up[f][l] += h;
            down[f][l] -= h;
            let difference = (value(&up, l) - value(&down, l)) / (2.0 * f64::from(h));
            let scale = 1.0 + difference.abs();
            assert!(
                (f64::from(dx[f][l]) - difference).abs() < 2e-2 * scale,
                "lane {l}, feature {f}"
            );
        }
    }
}

/// A batch of `n` examples of the division task.
fn batch(n: usize, seed: u32) -> Vec<[u32; 3]> {
    let mut random = Random::new(seed);
    (0..n)
        .map(|_| {
            let (b, q) = (1 + random.below(96), random.below(97));
            [(b * q) % 97, b, q]
        })
        .collect()
}

/// The engine's loss and gradient at a depth-2 model of `mask` against the FP64 model's loss and its central
/// differences: at every frequency and SSMax scale, and at parameters drawn from each matrix and the table.
fn check_gradient(mask: u16) {
    let mut model = Model::new(mask, 2, 11).unwrap();
    assert_eq!(model.gains.depth, 0.5);
    assert_eq!(
        model.gains.attention,
        if mask & 16384 != 0 { 1.0 } else { 0.5 }
    );
    // Away from the initialization, so that each gradient has a size of its own.
    let mut random = Random::new(u32::from(mask) + 1);
    for (i, v) in model.values.iter_mut().enumerate() {
        if (model.alpha..model.alpha + BANDS).contains(&i) {
            *v = random.gauss(0.0, 0.3) as f32;
        } else if i >= model.scales {
            *v = 1.0 + random.gauss(0.0, 0.3) as f32;
        } else if i >= model.blocks {
            *v += random.gauss(0.0, 0.05) as f32;
        }
    }
    if mask & 32768 != 0 {
        // Probe both sides of zero where the second norm is sensitive to the SSMax scale.
        model.values[model.scales..].copy_from_slice(&[0.0, -0.005]);
    }
    model.refresh();
    let examples = batch(2 * TILE, 9);
    let loss = model.backprop(&examples);
    let values: Vec<f64> = model.values.iter().copied().map(f64::from).collect();
    let expected = reference::loss(&model, &values, &examples);
    assert!(
        (loss - expected).abs() < 1e-4 * (1.0 + expected.abs()),
        "loss {loss} for {expected}"
    );
    let mut at: Vec<usize> = (model.alpha..model.alpha + BANDS)
        .chain(model.scales..model.values.len())
        .collect();
    for l in 0..model.depth {
        for matrix in 0..6 {
            let start = model.blocks + l * BLOCK + matrix * SQUARE;
            at.extend((0..6).map(|_| start + random.below(SQUARE as u32) as usize));
        }
    }
    at.extend((0..12).map(|_| random.below(model.alpha as u32) as usize));
    let mut differences = vec![];
    for &i in &at {
        let h = 1e-6 * (1.0 + values[i].abs());
        let (mut up, mut down) = (values.clone(), values.clone());
        up[i] += h;
        down[i] -= h;
        let (u, d) = (
            reference::loss(&model, &up, &examples),
            reference::loss(&model, &down, &examples),
        );
        differences.push((u - d) / (2.0 * h));
    }
    let largest = differences.iter().fold(0.0f64, |m, d| m.max(d.abs()));
    assert!(largest > 1e-6, "no gradient to compare");
    for (&i, &difference) in at.iter().zip(&differences) {
        let got = f64::from(model.gradient[i]);
        let error = (got - difference).abs();
        assert!(
            error < 2e-3 * largest + 1e-2 * difference.abs(),
            "mask {mask}, parameter {i}: {got} for {difference} (largest {largest})"
        );
    }
}

macro_rules! gradients {
    ($($name:ident: $mask:expr,)*) => {
        $(
            #[test]
            fn $name() {
                check_gradient($mask);
            }
        )*
    };
}

gradients! {
    gradient_of_no_norm: 0,
    gradient_of_the_input_norm: 1,
    gradient_of_the_write_norm: 2,
    gradient_of_the_sum_norm: 4,
    gradient_of_the_query_norm: 8,
    gradient_of_the_key_norm: 16,
    gradient_of_the_query_and_key_norms: 24,
    gradient_of_the_normalized_skip: 32,
    gradient_of_the_value_norm: 64,
    gradient_of_the_context_norm: 128,
    gradient_of_the_scaled_write_norm: 256,
    gradient_of_a_normalized_query_input: 512,
    gradient_of_a_normalized_key_input: 1024,
    gradient_of_normalized_query_and_key_inputs: 1536,
    gradient_of_normalized_value_input: 1537,
    gradient_of_the_score_norm_after_scaling: 2048,
    gradient_of_the_joint_query_key_norm: 4096,
    gradient_of_the_score_norm_before_scaling: 8192,
    gradient_without_attention_depth_gain: 12290 | 16384,
    gradient_of_both_score_norms_without_attention_depth_gain: 32768 | 16384 | 4096 | 2,
    gradient_of_the_last_grid_mask: 14311,
    gradient_of_separate_norms_and_scores_after: 2137,
    gradient_of_joint_norms_and_scores_after: 6145,
    gradient_of_separate_norms_and_scores_before: 8216,
}

/// An update changes every kind of parameter, and the score of a held-out set that is not a whole batch counts
/// what the model answers.
#[test]
fn update_moves_every_parameter_kind_and_score_counts_answers() {
    let mut model = Model::new(14311, 2, 17).unwrap();
    let before = model.values.clone();
    let (loss, finite) = model.update(1, &batch(super::super::BATCH, 4), 0.001);
    assert!(loss.is_finite() && finite);
    let moved = |range: std::ops::Range<usize>| {
        range
            .clone()
            .filter(|&i| model.values[i] != before[i])
            .count()
    };
    assert!(moved(0..model.alpha) > 0);
    assert_eq!(moved(model.alpha..model.alpha + BANDS), BANDS);
    assert!(moved(model.blocks..model.scales) > 0);
    assert_eq!(moved(model.scales..model.values.len()), model.depth);
    let held_out = batch(super::super::BATCH + 48, 6);
    let (correct, held_out_loss) = model.score(&held_out);
    assert!(correct <= held_out.len() && held_out_loss.is_finite() && held_out_loss > 0.0);
}

/// The time of an update of a full batch and of a held-out score at depth 128, on one core.
#[test]
#[ignore = "timing"]
fn time_a_deep_update_and_score() {
    let mut model = Model::new(14311, 128, 11).unwrap();
    let (train, held_out) = super::super::split(11);
    let full = &train[..super::super::BATCH];
    model.update(1, full, 0.001);
    let started = std::time::Instant::now();
    for step in 2..5 {
        model.update(step, full, 0.001);
    }
    let update = started.elapsed().as_secs_f64() / 3.0;
    let started = std::time::Instant::now();
    model.score(&held_out);
    let score = started.elapsed().as_secs_f64();
    println!(
        "update {update:.4} s, score {score:.4} s, ten updates and a score {:.3} s",
        10.0 * update + score
    );
}

/// Two updates and a score of a depth-8 model, for a profiler.
#[test]
#[ignore = "profile"]
fn profile_a_shallow_update_and_score() {
    let mut model = Model::new(14311, 8, 11).unwrap();
    let (train, held_out) = super::super::split(11);
    for step in 1..3 {
        model.update(step, &train[..super::super::BATCH], 0.001);
    }
    model.score(&held_out[..super::super::BATCH]);
}

/// The rate of the forward product of a 32 by 32 matrix on both groups of a plane, in FMA instructions per cycle
/// at the nominal clock.
#[test]
#[ignore = "timing"]
fn time_the_forward_product() {
    let mut random = Random::new(1);
    let w = gauss(&mut random, 32 * 32);
    let x = gauss(&mut random, 32 * 32);
    let mut out = vec![0.0f32; 32 * 32];
    let p = Product {
        count: 32,
        si: 1,
        sj: 32,
        xs: 32,
        os: 32,
        n: 32,
    };
    let rounds = 200_000;
    let started = std::time::Instant::now();
    for _ in 0..rounds {
        for g in 0..2 {
            product(
                &mut out[16 * g..],
                &w,
                std::hint::black_box(&x[16 * g..]),
                p,
                false,
            );
        }
    }
    let seconds = started.elapsed().as_secs_f64();
    let flops = 2.0 * 32.0 * 32.0 * 32.0 * f64::from(rounds);
    println!(
        "{:.1} GFLOP/s, {:.2} FMA per cycle at 2.4 GHz",
        flops / seconds / 1e9,
        flops / 16.0 / seconds / 2.4e9
    );
}

/// Twenty updates of a depth-4 case of `mask` on the GPU and on the CPU from the same initial weights: the held-out
/// scores before and after them, and the loss of each update, agree to within the rounding that they do not share,
/// which an unstable case such as 6145, at a loss of 30, multiplies about threefold an update.
fn check_against_the_gpu(mask: u16) {
    use super::super::{Case, Device, replay::Gpu, split};
    let case = Case {
        mask,
        depth: 4,
        seed: 17,
    };
    let stream = kernite_cuda::Cuda::new()
        .unwrap()
        .stream_apart(false)
        .unwrap();
    let mut gpu = Gpu::with_activation(case, &stream, false).unwrap();
    let mut cpu = super::Core::new(case).unwrap();
    let (train, held_out) = split(case.seed);
    let work: Vec<_> = (0..20)
        .map(|u| {
            (
                train[(u * 512) % 4096..(u * 512) % 4096 + 512].to_vec(),
                0.01 * (u + 1).min(10) as f32 / 10.0,
            )
        })
        .collect();
    let close = |a: f64, b: f64, tolerance: f64| (a - b).abs() <= tolerance * a.abs().max(b.abs());
    let (gpu_score, cpu_score) = (gpu.score(&held_out).unwrap(), cpu.score(&held_out).unwrap());
    assert!(
        close(gpu_score.1, cpu_score.1, 1e-5),
        "initial loss {gpu_score:?} on the GPU, {cpu_score:?} here"
    );
    assert!(gpu_score.0.abs_diff(cpu_score.0) <= 2);
    let mut steps = 0;
    for chunk in work.chunks(10) {
        let first = steps + 1;
        let (on_gpu, here) = (
            gpu.updates(first, chunk).unwrap(),
            cpu.updates(first, chunk).unwrap(),
        );
        for (step, ((g, gf), (c, cf))) in (first..).zip(on_gpu.iter().zip(&here)) {
            let tolerance = if step <= 10 { 1e-4 } else { 1e-2 };
            assert!(
                gf == cf && close(*g, *c, tolerance),
                "mask {mask}, update {step}: {g} on the GPU, {c} here"
            );
        }
        steps += chunk.len() as u32;
    }
    let (gpu_score, cpu_score) = (gpu.score(&held_out).unwrap(), cpu.score(&held_out).unwrap());
    assert!(
        close(gpu_score.1, cpu_score.1, 5e-2),
        "mask {mask}: {gpu_score:?} on the GPU, {cpu_score:?} here"
    );
}

macro_rules! against_the_gpu {
    ($($name:ident: $mask:expr,)*) => {
        $(
            #[test]
            #[ignore = "requires CUDA"]
            fn $name() {
                check_against_the_gpu($mask);
            }
        )*
    };
}

against_the_gpu! {
    gpu_agrees_without_norms: 0,
    gpu_agrees_on_the_last_grid_mask: 14311,
    gpu_agrees_on_separate_norms_and_scores_after: 2137,
    gpu_agrees_on_joint_norms_and_scores_after: 6145,
    gpu_agrees_on_the_input_write_and_sum_norms: 7,
}
