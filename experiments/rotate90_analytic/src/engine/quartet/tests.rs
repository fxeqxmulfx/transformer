use super::*;
use crate::Arm;

#[test]
fn capri_defaults_to_4x8_rounding_across_device_backends() {
    for mode in [Rounding::CapriNvfp4, Rounding::CapriNvfp4Identity] {
        assert_eq!(mode.default_nvfp4(120), (true, Coins::Word4x8));
        for sm in [86, 100, 121] {
            assert_eq!(mode.default_nvfp4(sm), (false, Coins::Word4x8));
        }
    }
    for mode in [Rounding::Mosaic, Rounding::EdenMixed, Rounding::Nvidia] {
        assert_eq!(mode.default_nvfp4(120), (false, Coins::Word24));
    }
}

pub(super) fn random_word(counter: u32, key: u32) -> u32 {
    let mut x = counter.wrapping_add(key);
    x = (x ^ (x >> 16)).wrapping_mul(0x7feb352d);
    x = (x ^ (x >> 15)).wrapping_mul(0x846ca68b);
    x ^ (x >> 16)
}

fn uniform(counter: u32, key: u32) -> f32 {
    (random_word(counter, key) >> 8) as f32 / 16_777_216.0
}

pub(super) fn grid8() -> Vec<f32> {
    (0..=126)
        .map(|code| {
            if code < 8 {
                code as f32 / 512.0
            } else {
                (8 + code % 8) as f32 * 2.0f32.powi(code / 8 - 10)
            }
        })
        .collect()
}

fn bracket(grid: &[f32], x: f32) -> (f32, f32) {
    let upper = grid.partition_point(|&v| v < x).min(grid.len() - 1);
    if x == grid[upper] {
        (x, x)
    } else {
        (grid[upper.saturating_sub(1)], grid[upper])
    }
}

fn nearest(grid: &[f32], x: f32, negative: bool) -> f32 {
    let (a, b) = bracket(grid, x);
    if x - a < b - x || (x - a == b - x && !negative) {
        a
    } else {
        b
    }
}

// Scalar reference over the actual representable FP8 scales. The cost of
// rounding x into [a,b] with its prescribed mean is (x-a)(b-x).
fn variance_scale(group: &[f32], tensor: f32, fp4: &[f32], fp8: &[f32]) -> f32 {
    let peak = group.iter().map(|x| x.abs()).fold(0.0, f32::max);
    let expected_error = |scale: f32| {
        group
            .iter()
            .map(|x| {
                let magnitude = x.abs();
                let (a, b) = bracket(fp4, magnitude / scale);
                f64::from(magnitude - a * scale) * f64::from(b * scale - magnitude)
            })
            .sum::<f64>()
    };
    fp8.iter()
        .map(|s| *s * tensor)
        .filter(|s| *s > 0.0 && 6.0 * s >= peak)
        .take(8)
        .min_by(|a, b| expected_error(*a).total_cmp(&expected_error(*b)))
        .unwrap()
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn quartet_rotation_brackets_and_decoded_products() -> Result<()> {
    let gpu = Engine::new(Arm::Abmod32, 11)?;
    // The second panel has only one nonzero input coordinate. All groups in
    // the last row are exactly zero, testing both padding and the zero scale.
    let (m, n, k) = (4, 3, 129);
    let a: Vec<f32> = (0..m * k)
        .map(|i| {
            if i / k == m - 1 {
                0.0
            } else {
                ((i * 23 % 71) as f32 - 33.0) / 27.0
            }
        })
        .collect();
    let b: Vec<f32> = (0..k * n)
        .map(|i| ((i * 17 % 53) as f32 - 29.0) / 24.0)
        .collect();
    let left = gpu.cuda.upload(&a)?;
    let right = gpu.cuda.upload(&b)?;
    let output = gpu.cuda.alloc::<f32>(m * n)?;
    let exact: Vec<_> = (0..m * n)
        .map(|i| {
            (0..k)
                .map(|j| f64::from(a[i / n * k + j]) * f64::from(b[j * n + i % n]))
                .sum::<f64>()
        })
        .collect();
    let fp4 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let fp8 = grid8();
    for mode in [
        Rounding::Pivot,
        Rounding::Lane,
        Rounding::Eden,
        Rounding::Variance,
        Rounding::Stratified,
    ] {
        let q = Quartet::new(&gpu.cuda, mode, k)?;
        q.multiply(
            &gpu,
            0,
            false,
            output.ptr(),
            left.ptr(),
            right.ptr(),
            m,
            n,
            k,
        )?;
        let key = q.sequence.get();
        let rotated = q.left.rotated.part(..m * 256).unwrap().read()?;
        for (index, &actual) in rotated.iter().enumerate() {
            let (row, segment, lane) = (index / 256, index % 256 / 128, index % 128);
            let expected: f64 = (0..128)
                .filter(|j| segment * 128 + j < k)
                .map(|j| {
                    let coord = segment * 128 + j;
                    let minus = ((j & lane).count_ones() % 2 != 0) ^ (uniform(j as u32, key) < 0.5);
                    f64::from(a[row * k + coord]) * if minus { -1.0 } else { 1.0 }
                })
                .sum::<f64>()
                / 128.0_f64.sqrt();
            assert!((f64::from(actual) - expected).abs() < 2e-6);
        }
        let decoded = q.left.decoded.part(..m * 256).unwrap().read()?;
        let peak = rotated.iter().map(|v| v.abs()).fold(0.0, f32::max);
        for (g, group) in rotated.chunks_exact(16).enumerate() {
            let top = group.iter().map(|v| v.abs()).fold(0.0, f32::max);
            let codes = &decoded[g * 16..][..16];
            if top == 0.0 {
                assert!(codes.iter().all(|v| *v == 0.0));
                continue;
            }
            if mode == Rounding::Eden {
                let t = peak / (256.0 * (6.0 * 16.0 / 17.0) / 0.93);
                let provisional = nearest(&fp8, top / peak * 256.0, false);
                let code: Vec<_> = group
                    .iter()
                    .map(|&x| nearest(&fp4, x.abs() / (provisional * t), x < 0.0).copysign(x))
                    .collect();
                let sum: f64 = group.iter().map(|&x| f64::from(x).powi(2)).sum();
                let dot: f64 = group
                    .iter()
                    .zip(&code)
                    .map(|(&x, &y)| f64::from(x) * f64::from(y))
                    .sum();
                let z = (sum / (dot * f64::from(t))) as f32;
                let (lo, hi) = bracket(&fp8, z);
                let scale = if uniform(g as u32, key ^ 0x243f6a88) * (hi - lo) < z - lo {
                    hi
                } else {
                    lo
                };
                for (&v, &c) in codes.iter().zip(&code) {
                    assert!((v - c * t * scale).abs() < 3e-5, "MS-EDEN group {g}");
                }
            } else {
                let t = peak / 768.0;
                let fitted = matches!(mode, Rounding::Variance | Rounding::Stratified);
                let factor = if fitted {
                    variance_scale(group, t, &fp4, &fp8)
                } else {
                    bracket(&fp8, top / (6.0 * t)).1 * t
                };
                for (lane, (&x, &v)) in group.iter().zip(codes).enumerate() {
                    let (lo, hi) = bracket(&fp4, x.abs() / factor);
                    let (low, high) = (lo * factor, hi * factor);
                    assert!(low <= x.abs() && x.abs() <= high);
                    assert!(
                        v == low.copysign(x) || v == high.copysign(x),
                        "{mode:?} group {g}"
                    );
                    if fitted {
                        let index = g * 16 + lane;
                        // k=129 has a full first panel and a period-one last panel.
                        let offset = if mode == Rounding::Stratified && index / 128 % 2 == 1 {
                            index % 128
                        } else {
                            0
                        };
                        let base = uniform((index - offset) as u32, key ^ 0x243f6a88);
                        let u = (f64::from(base) + offset as f64 / 128.0).fract() as f32;
                        let (low, high) = if x < 0.0 { (-high, -low) } else { (low, high) };
                        let expected = if u * (high - low) < x - low {
                            high
                        } else {
                            low
                        };
                        assert_eq!(v, expected, "{mode:?} group {g}, lane {lane}");
                    }
                }
            }
        }
        let right_rows = q.right.decoded.part(..n * 256).unwrap().read()?;
        let product = output.read()?;
        for i in 0..m * n {
            let expected = (0..256).fold(0.0f32, |s, j| {
                decoded[i / n * 256 + j].mul_add(right_rows[i % n * 256 + j], s)
            });
            assert_eq!(expected, product[i]);
        }
        if mode != Rounding::Eden {
            let mut mean = vec![0.0; m * n];
            let mut m2 = vec![0.0; m * n];
            for trial in 1..=512 {
                q.multiply(
                    &gpu,
                    0,
                    false,
                    output.ptr(),
                    left.ptr(),
                    right.ptr(),
                    m,
                    n,
                    k,
                )?;
                for (i, v) in output.read()?.into_iter().enumerate() {
                    let delta = f64::from(v) - mean[i];
                    mean[i] += delta / f64::from(trial);
                    m2[i] += delta * (f64::from(v) - mean[i]);
                }
            }
            for i in 0..m * n {
                let se = (m2[i] / (511.0 * 512.0)).sqrt();
                assert!(
                    (mean[i] - exact[i]).abs() < 6.0 * se + 1e-5,
                    "{mode:?} {i}: {} versus {} +/- {se}",
                    mean[i],
                    exact[i]
                );
            }
        }
    }
    Ok(())
}

fn check_two_coordinate_product(gpu: &Engine, t: f64, axis: usize) -> Result<()> {
    let mut x = [0.0_f32; 128];
    let mut y = [0.0_f32; 128];
    x[0] = 1.0;
    x[1] = t as f32;
    y[axis] = 1.0;
    let left = gpu.cuda.upload(&x)?;
    let right = gpu.cuda.upload(&y)?;
    let output = gpu.cuda.alloc::<f32>(1)?;
    let draws = 4096;
    let moments = |values: &[f64]| {
        let n = values.len() as f64;
        let mean = values.iter().sum::<f64>() / n;
        let ss = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>();
        (mean, (ss / (n * (n - 1.0))).sqrt())
    };
    for mode in [Rounding::Eden, Rounding::Lane] {
        let q = Quartet::new(&gpu.cuda, mode, x.len())?;
        let mut products = Vec::with_capacity(draws);
        for _ in 0..draws {
            q.multiply(
                gpu,
                0,
                false,
                output.ptr(),
                left.ptr(),
                right.ptr(),
                1,
                1,
                x.len(),
            )?;
            products.push(f64::from(output.read()?[0]));
        }
        let (mean, mean_se) = moments(&products);
        let exact = if axis == 1 { t } else { 0.0 };
        let squared: Vec<_> = products.iter().map(|p| (p - exact).powi(2)).collect();
        let (mse, mse_se) = moments(&squared);
        let expected = if mode == Rounding::Lane || axis == 2 {
            exact
        } else {
            (1.0 + t * t) / (5.0 + t)
        };
        println!(
            "axis={axis} t={t} {mode:?} mean {mean:.8} (SE {mean_se:.8}), MSE {mse:.8} (SE {mse_se:.8})"
        );
        assert!((mean - expected).abs() < 6.0 * mean_se + 1e-6);
        if mode == Rounding::Eden && axis == 2 {
            assert!(mse < 1e-12);
        } else if mode == Rounding::Lane && t == 0.1 {
            let predicted_mse = t * (1.0 - 5.0 * t) / (3.0 * x.len() as f64);
            assert!((mse - predicted_mse).abs() < 6.0 * mse_se + 1e-7);
        }
    }
    Ok(())
}

/// At t=1/10 this is the product in Section3_EdenGemm. The two endpoints
/// check the predicted means. The t=1/10 runs also check product risk.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn quartet_two_coordinate_witness() -> Result<()> {
    let gpu = Engine::new(Arm::Abmod32, 11)?;
    for t in [0.1, 0.15] {
        check_two_coordinate_product(&gpu, t, 1)?;
    }
    check_two_coordinate_product(&gpu, 0.1, 2)?;
    Ok(())
}

fn nearest_even(grid: &[f32], x: f32) -> f32 {
    let (lo, hi) = bracket(grid, x);
    let odd = grid.iter().position(|&v| v == lo).unwrap() % 2 != 0;
    if hi - x < x - lo || (hi - x == x - lo && odd) {
        hi
    } else {
        lo
    }
}

fn forward_reference(rows: &[f32], k: usize) -> Vec<f32> {
    let largest = rows.iter().map(|x| x.abs()).fold(0.0, f32::max);
    let tensor = if largest == 0.0 {
        1.0
    } else {
        largest / 2688.0
    };
    let fp4 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let fp8 = grid8();
    let mut out = Vec::new();
    for row in rows.chunks_exact(k) {
        for group in row.chunks(16) {
            let peak = group.iter().map(|x| x.abs()).fold(0.0, f32::max);
            let candidate = |cap| {
                let scale = nearest_even(&fp8, peak / (tensor * cap)) * tensor;
                group
                    .iter()
                    .map(|&x| {
                        if scale == 0.0 {
                            0.0
                        } else {
                            nearest_even(&fp4, x.abs() / scale).copysign(x) * scale
                        }
                    })
                    .collect::<Vec<_>>()
            };
            let error = |v: &[f32]| {
                v.iter()
                    .zip(group)
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f32>()
            };
            let four = candidate(4.0);
            let six = candidate(6.0);
            out.extend(if error(&four) <= error(&six) {
                four
            } else {
                six
            });
        }
    }
    out
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn quartet_forward46_saves_both_factors() -> Result<()> {
    let gpu = Engine::new(Arm::Abmod32, 11)?;
    let (m, n, k) = (7, 5, 19);
    let a: Vec<_> = (0..m * k)
        .map(|i| ((i * 31 % 131) as f32 - 52.0) / 17.0)
        .collect();
    let b: Vec<_> = (0..k * n)
        .map(|i| ((i * 23 % 43) as f32 - 28.0) / 17.0)
        .collect();
    let bt: Vec<_> = (0..n * k).map(|i| b[i % k * n + i / k]).collect();
    let (a_device, b_device) = (gpu.cuda.upload(&a)?, gpu.cuda.upload(&b)?);
    let out = gpu.cuda.alloc(m * n)?;
    let mut q = Quartet::new(&gpu.cuda, Rounding::Eden, k)?;
    q.save_forward(&gpu.cuda, k, 1, n, 97)?;
    let saved = q.saved(0).unwrap();
    q.forward(
        &gpu,
        saved,
        out.ptr(),
        a_device.ptr(),
        b_device.ptr(),
        m,
        n,
        k,
    )?;
    let l = forward_reference(&a, k);
    let r = forward_reference(&bt, k);
    assert_eq!(saved.0.part(..m * k).unwrap().read()?, l);
    assert_eq!(saved.1.part(..n * k).unwrap().read()?, r);
    let product = out.read()?;
    for i in 0..m * n {
        let expected = (0..k).fold(0.0f32, |s, j| l[i / n * k + j].mul_add(r[i % n * k + j], s));
        assert_eq!(product[i], expected);
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn nvidia_tiles_and_gradient_clipping() -> Result<()> {
    let gpu = Engine::new(Arm::Abmod32, 11)?;
    let q = Quartet::new(&gpu.cuda, Rounding::Nvidia, 35)?;
    let (rows, cols) = (19, 35);
    let w: Vec<_> = (0..rows * cols)
        .map(|i| ((i * 37 % 103) as f32 - 50.0) * (1 + i / (cols * 16)) as f32)
        .collect();
    let wt: Vec<_> = (0..rows * cols)
        .map(|i| w[(i % rows) * cols + i / rows])
        .collect();
    let src = gpu.cuda.upload(&wt)?;
    let raw = gpu.cuda.upload(&w)?;
    let out = gpu.cuda.alloc(w.len())?;
    q.nv_quantize::<true, false, true, false>(&q.left, src.ptr(), out.ptr(), rows, cols, cols, 0)?;
    let actual = out.read()?;
    q.nv_quantize::<true, false, true, false>(&q.left, raw.ptr(), out.ptr(), cols, rows, rows, 0)?;
    let transposed = out.read()?;
    let tensor = w.iter().map(|v| v.abs()).fold(0.0, f32::max) / 2688.0;
    for i in 0..w.len() {
        let (r, c) = (i / cols, i % cols);
        let r0 = r / 16 * 16;
        let c0 = c / 16 * 16;
        let mut peak = 0.0_f32;
        for j in r0..rows.min(r0 + 16) {
            for x in &w[j * cols + c0..j * cols + cols.min(c0 + 16)] {
                peak = peak.max(x.abs());
            }
        }
        let scale = tensor * nearest_even(&grid8(), peak / (6.0 * tensor));
        let code = nearest_even(&[0., 0.5, 1., 1.5, 2., 3., 4., 6.], w[i].abs() / scale);
        assert_eq!(actual[i], code.copysign(w[i]) * scale);
        assert_eq!(actual[i], transposed[c * rows + r]);
    }
    let mut g = [0.0_f32; 32];
    g[0] = 2688.0;
    g[1] = -2240.0;
    g[16] = 1542.0;
    let g = gpu.cuda.upload(&g)?;
    for key in 0..16 {
        q.nv_quantize::<false, false, false, true>(&q.left, g.ptr(), out.ptr(), 1, 32, 32, key)?;
        let v = out.part(..32).unwrap().read()?;
        assert_eq!((v[0], v[16]), (2688.0, 1536.0));
        let expected = if uniform(1, key) < 0.5 {
            -2688.0
        } else {
            -1792.0
        };
        assert_eq!(v[1], expected);
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn nvidia_wgrad_rotation_and_dgrad_reuse() -> Result<()> {
    let gpu = Engine::new(Arm::Abmod32, 11)?;
    let q = Quartet::new(&gpu.cuda, Rounding::Nvidia, 17)?;
    q.reset(19);
    // An impulse rotates to sixteen signed quarters. The tail impulse checks
    // zero padding and the orientation of the right contraction operand.
    let (m, n, k) = (3, 2, 17);
    let mut a = vec![0.; m * k];
    let mut b = vec![0.; k * n];
    for (i, j) in [0, 11, 16].into_iter().enumerate() {
        a[i * k + j] = 1.0;
    }
    b[11 * n] = 1.;
    b[16 * n + 1] = -1.;
    let a = gpu.cuda.upload(&a)?;
    let b = gpu.cuda.upload(&b)?;
    let out = gpu.cuda.alloc(m * n)?;
    q.nv_backward(&gpu, true, out.ptr(), a.ptr(), b.ptr(), m, n, k)?;
    assert_eq!(out.read()?, [0., 0., 1., 0., 0., -1.]);
    // An arbitrary second operand exposes any Dgrad weight requantization.
    let dy = gpu.cuda.upload(&[6., 0., 0., 6.])?;
    let weight = gpu.cuda.upload(&[0.271f32, 1.234, -0.152, 0.725])?;
    let out = gpu.cuda.alloc(4)?;
    q.nv_backward(&gpu, false, out.ptr(), dy.ptr(), weight.ptr(), 2, 2, 2)?;
    let expected: Vec<_> = weight.read()?.into_iter().map(|x| 6. * x).collect();
    assert_eq!(out.read()?, expected);
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn capri_coverage_uses_the_requested_weight_in_lookup_readout_and_backward() -> Result<()> {
    let width = 24;
    let vocab = 97;
    let mut gpu =
        crate::micro::Lab::new(width, std::num::NonZeroU16::new(4).unwrap(), 32, vocab)?.gpu;
    let rows = [[3, 5, 20], [7, 11, 80], [96, 96, 1]];
    for coverage in [
        Coverage::Recipe,
        Coverage::AllProjections,
        Coverage::AllWeights,
    ] {
        gpu.set_rounding(Rounding::CapriNvfp4, false, coverage)?;
        gpu.forward(&rows)?;
        let q = gpu.quartet.as_ref().unwrap();
        let slots: usize = if coverage == Coverage::Recipe { 7 } else { 9 };
        assert_eq!(
            (0..9).filter(|&s| q.saved(s).is_some()).collect::<Vec<_>>(),
            (0..slots).collect::<Vec<_>>()
        );
        let normalized = gpu.embedding.read()?;
        let quantized = forward_reference(&normalized, width);
        assert_ne!(normalized, quantized);
        let lookup = if coverage == Coverage::AllWeights {
            &quantized
        } else {
            &normalized
        };
        let raw = gpu.raw.part(..rows.len() * width).unwrap().read()?;
        for (r, &[a, b, _]) in rows.iter().enumerate() {
            for j in 0..width {
                let v = lookup[b as usize * width + (j ^ 1)];
                assert_eq!(
                    raw[r * width + j],
                    lookup[a as usize * width + j] + if j % 2 == 0 { -v } else { v }
                );
            }
        }
        if let Some((head_input, head_weight)) = q.saved(8) {
            assert_eq!(head_weight.read()?, quantized);
            let x = head_input.part(..rows.len() * width).unwrap().read()?;
            let logits = gpu.read_logits(rows.len())?;
            for (r, features) in x.chunks_exact(width).enumerate() {
                for (j, weight) in quantized.chunks_exact(width).enumerate() {
                    let expected: f32 = features.iter().zip(weight).map(|(a, b)| a * b).sum();
                    assert!((logits[r * vocab + j] - expected).abs() < 2e-4);
                }
            }
        }
        let before = q.sequence.get();
        gpu.backward(rows.len())?;
        let delta = gpu
            .quartet
            .as_ref()
            .unwrap()
            .sequence
            .get()
            .wrapping_sub(before);
        assert_eq!(delta, (2 * slots as u32).wrapping_mul(0x9e3779b9));
        assert!(gpu.gradients.read()?.iter().all(|v| v.is_finite()));
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn four_over_six_nvidia_matches_the_two_parent_paths() -> Result<()> {
    let mut gpu = crate::micro::Lab::new(16, std::num::NonZeroU16::new(4).unwrap(), 16, 97)?.gpu;
    gpu.set_rounding(Rounding::FourOverSixNvidia, false, Coverage::Recipe)?;
    let (m, n, k) = (17, 16, 16);
    let values = |len, step| {
        (0..len)
            .map(|i| ((i * step % 113) as f32 - 56.0) / 19.0)
            .collect::<Vec<_>>()
    };
    let x = values(m * k, 31);
    let w = values(k * n, 23);
    let wt: Vec<_> = (0..n * k).map(|i| w[(i % k) * n + i / k]).collect();
    let x_gpu = gpu.cuda.upload(&x)?;
    let w_gpu = gpu.cuda.upload(&w)?;
    let dy = gpu.cuda.upload(&values(m * n, 7))?;
    let y = gpu.cuda.alloc(m * n)?;
    gpu.linear(0, y.ptr(), x_gpu.ptr(), w_gpu.ptr(), m, n, k)?;

    let hybrid = gpu.quartet.as_ref().unwrap();
    let (saved_x, saved_w) = hybrid.saved(0).unwrap();
    let rounded_x = forward_reference(&x, k);
    let rounded_w = forward_reference(&wt, k);
    assert_ne!(rounded_x, x);
    assert_ne!(rounded_w, wt);
    assert_eq!(saved_x.part(..m * k).unwrap().read()?, rounded_x);
    assert_eq!(saved_w.read()?, rounded_w);
    assert!(hybrid.active(6) && !hybrid.active(7) && !hybrid.active(8));

    let reference = Quartet::new(&gpu.cuda, Rounding::Nvidia, k)?;
    let expected_w = gpu.cuda.upload(&rounded_w)?;
    let dx = gpu.cuda.alloc(m * k)?;
    let dx_ref = gpu.cuda.alloc(m * k)?;
    let dw = gpu.cuda.alloc(k * n)?;
    let dw_ref = gpu.cuda.alloc(k * n)?;
    gpu.reset_rounding(41);
    reference.reset(41);
    gpu.backward_mm(
        0,
        false,
        dx.ptr(),
        dy.ptr(),
        gpu.saved_right(0, gpu.transpose(w_gpu.ptr(), k, n)?),
        m,
        k,
        n,
    )?;
    reference.nv_backward(
        &gpu,
        false,
        dx_ref.ptr(),
        dy.ptr(),
        expected_w.ptr(),
        m,
        k,
        n,
    )?;
    assert_eq!(dx.read()?, dx_ref.read()?);

    gpu.backward_mm(
        0,
        true,
        dw.ptr(),
        gpu.transpose(gpu.saved_left(0, x_gpu.ptr()), m, k)?,
        dy.ptr(),
        k,
        n,
        m,
    )?;
    reference.nv_backward(
        &gpu,
        true,
        dw_ref.ptr(),
        gpu.transpose(x_gpu.ptr(), m, k)?,
        dy.ptr(),
        k,
        n,
        m,
    )?;
    assert_eq!(dw.read()?, dw_ref.read()?);

    // On the Lean Wgrad witness, every rotation returns 3/16 for a dot of 1/8.
    let mut x = [0_f32; 16];
    x[0] = 1.0;
    x[1] = 0.125;
    let mut g = [0_f32; 16];
    g[1] = 1.0;
    let x = gpu.cuda.upload(&x)?;
    let g = gpu.cuda.upload(&g)?;
    let dot = gpu.cuda.alloc::<f32>(1)?;
    for seed in 1..=32 {
        gpu.reset_rounding(seed);
        gpu.backward_mm(0, true, dot.ptr(), x.ptr(), g.ptr(), 1, 1, 16)?;
        assert!((dot.read()?[0] - 3.0 / 16.0).abs() < 1e-6);
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn mosaic_and_repair_match_the_lean_dot_witness() -> Result<()> {
    let gpu = Engine::new(Arm::Abmod32, 11)?;
    let mut g = [0_f32; 128];
    g[0] = 1.0;
    g[1] = 0.1;
    let mut w = [0_f32; 128];
    w[1] = 1.0;
    let g = gpu.cuda.upload(&g)?;
    let w = gpu.cuda.upload(&w)?;
    let out = gpu.cuda.alloc::<f32>(1)?;
    for mode in [
        Rounding::Mosaic,
        Rounding::CapriNvfp4,
        Rounding::CapriNvfp4Identity,
        Rounding::CapriBlock {
            grid: BlockGrid::Mxfp4,
            identity: false,
        },
        Rounding::CapriBlock {
            grid: BlockGrid::Int4,
            identity: false,
        },
        Rounding::CapriBlock {
            grid: BlockGrid::Mxfp4,
            identity: true,
        },
        Rounding::CapriBlock {
            grid: BlockGrid::Int4,
            identity: true,
        },
    ] {
        let q = Quartet::new(&gpu.cuda, mode, 128)?;
        for wgrad in [false, true] {
            let (a, b) = if wgrad {
                (w.ptr(), g.ptr())
            } else {
                (g.ptr(), w.ptr())
            };
            let (mut mean, mut m2) = (0.0, 0.0);
            for seed in 1..=2048 {
                // A fresh run seed samples a new fixed Mosaic scale-coin pattern.
                q.reset(seed);
                q.multiply(&gpu, 0, wgrad, out.ptr(), a, b, 1, 1, 128)?;
                let value = f64::from(out.read()?[0]);
                let d = value - mean;
                mean += d / f64::from(seed);
                m2 += d * (value - mean);
            }
            let se = (m2 / (2047.0 * 2048.0)).sqrt();
            let expected = if mode == Rounding::Mosaic {
                101.0 / 510.0
            } else {
                0.1
            };
            println!(
                "{mode:?} wgrad={wgrad} witness mean {mean:.7}, SE {se:.7}, target {expected:.7}"
            );
            assert!((mean - expected).abs() < 6.0 * se + 1e-6);
            let (left, right) = if wgrad { (&w, &g) } else { (&g, &w) };
            for (operand, raw) in [(&q.left, left), (&q.right, right)] {
                let staged = operand.rotated.part(..128).unwrap().read()?;
                let identity = matches!(
                    mode,
                    Rounding::CapriNvfp4Identity | Rounding::CapriBlock { identity: true, .. }
                );
                assert_eq!(staged == raw.read()?, identity);
            }
            if mode == Rounding::Mosaic {
                let other = if wgrad { &q.left } else { &q.right };
                let rotated = other.rotated.part(..128).unwrap().read()?;
                assert_eq!(
                    other.decoded.part(..128).unwrap().read()?,
                    forward_reference(&rotated, 128)
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn capri_block_grids_match_codebook_and_tail_reference() -> Result<()> {
    let gpu = Engine::new(Arm::Abmod32, 11)?;
    let kernels = kernels::Kernels::load(&gpu.cuda)?;
    // The two halves of a warp have different peaks but must share one scale.
    // Also exercise short final blocks, midpoint ties and both FP32 extremes.
    let k = 67usize;
    let mut input: Vec<f32> = (0..3 * k)
        .map(|i| ((i * 19 % 67) as f32 - 31.0) * if i % k < 16 { 0.125 } else { 0.25 })
        .collect();
    input[k..k + 32].fill(0.0);
    input[k + 32..k + 64].fill(f32::from_bits(1));
    input[2 * k..2 * k + 32].fill(-f32::MAX);
    input[2 * k + 32..2 * k + 64].fill(5.25);
    let scales: Vec<_> = (-127..=127).map(|e| 2f64.powi(e)).collect();
    let source = gpu.cuda.upload(&input)?;
    let transposed: Vec<_> = (0..3 * k).map(|i| input[(i % 3) * k + i / 3]).collect();
    let right_source = gpu.cuda.upload(&transposed)?;
    let out = gpu.cuda.alloc::<f32>(input.len())?;
    let key = 871;
    for integer in [false, true] {
        let magnitudes = if integer {
            [0., 1., 2., 3., 4., 5., 6., 7.]
        } else {
            [0., 0.5, 1., 1.5, 2., 3., 4., 6.]
        };
        let cap = magnitudes[7];
        for sr in [false, true] {
            let method = if sr {
                kernels::Kernels::capri_block::<false, true>
            } else {
                kernels::Kernels::capri_block::<false, false>
            };
            unsafe {
                method(
                    &kernels,
                    grid(3 * 96),
                    out.ptr(),
                    source.ptr(),
                    3,
                    k as u32,
                    96,
                    integer.into(),
                    key,
                )?
            };
            let actual = out.read()?;
            if !sr {
                unsafe {
                    kernels.capri_block::<true, false>(
                        grid(3 * 96),
                        out.ptr(),
                        right_source.ptr(),
                        3,
                        k as u32,
                        96,
                        integer.into(),
                        key,
                    )?;
                }
                assert_eq!(actual, out.read()?);
            }
            for (row, values) in input.chunks(k).enumerate() {
                for (block, group) in values.chunks(32).enumerate() {
                    let peak = group.iter().map(|v| f64::from(v.abs())).fold(0., f64::max);
                    let nearest_scale = |nominal: f64| {
                        *scales
                            .iter()
                            .rev()
                            .min_by(|a, b| {
                                (peak / nominal - **a)
                                    .abs()
                                    .total_cmp(&(peak / nominal - **b).abs())
                            })
                            .unwrap()
                    };
                    let decoded = |s: f64, j: usize| {
                        let v = f64::from(group[j].abs());
                        let levels = magnitudes.map(|code| (s * code).min(f64::from(f32::MAX)));
                        let y = if sr {
                            let lo = levels.into_iter().filter(|&z| z <= v).next_back().unwrap();
                            let hi = levels.into_iter().find(|&z| z >= v).unwrap();
                            let u = uniform((row * 96 + block * 32 + j) as u32, key) as f64;
                            if u * (hi - lo) < v - lo { hi } else { lo }
                        } else {
                            let n = nearest_even(&magnitudes.map(|v| v as f32), (v / s) as f32);
                            (f64::from(n) * s).min(f64::from(f32::MAX))
                        };
                        (y as f32).copysign(group[j])
                    };
                    let s = if sr {
                        *scales.iter().find(|&&s| cap * s >= peak).unwrap()
                    } else {
                        let cost = |s| {
                            (0..group.len())
                                .map(|j| (f64::from(decoded(s, j)) - f64::from(group[j])).powi(2))
                                .sum::<f64>()
                        };
                        let (four, full) = (nearest_scale(4.), nearest_scale(cap));
                        if cost(four) <= cost(full) { four } else { full }
                    };
                    for j in 0..group.len() {
                        assert_eq!(
                            actual[row * k + block * 32 + j],
                            decoded(s, j),
                            "integer={integer} sr={sr} row={row} block={block} lane={j}"
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires native SM120a NVFP4"]
fn native_nvfp4_matches_decoded_operands_and_products() -> Result<()> {
    let gpu = Engine::new(Arm::Abmod32, 11)?;
    let (m, n, k) = (19, 13, 137);
    let a: Vec<_> = (0..m * k)
        .map(|i| {
            if i / k == 0 || i % k / 16 == 3 {
                0.0
            } else {
                ((i * 29 % 67) as f32 - 31.0) * (1 + i / k % 7) as f32 / 53.0
            }
        })
        .collect();
    let b: Vec<_> = (0..k * n)
        .map(|i| {
            if i % n == 11 {
                0.0
            } else {
                ((i * 37 % 83) as f32 - 47.0) * (1 + i / n / 11) as f32 / 61.0
            }
        })
        .collect();
    let a = gpu.cuda.upload(&a)?;
    let b = gpu.cuda.upload(&b)?;
    let out = gpu.cuda.alloc::<f32>(m * n)?;
    let expected = gpu.cuda.alloc::<f32>(m * n)?;
    let unpack =
        |p: &Packed, rows: usize, width: usize, padded: usize, decoded: &F| -> Result<()> {
            let codes = p.codes.part(..rows * padded / 2).unwrap().read()?;
            let scales = p.scales.part(..rows * padded / 16).unwrap().read()?;
            let tensor = p.tensor.read()?[0];
            let values = decoded.part(..rows * width).unwrap().read()?;
            let fp8 = grid8();
            let fp4 = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];
            for i in 0..rows * padded {
                let code = (codes[i / 2] >> (4 * (i % 2))) & 15;
                let v = fp4[(code & 7) as usize] * if code & 8 == 0 { 1. } else { -1. };
                let actual = v * fp8[scales[i / 16] as usize] * tensor;
                let target = if i % padded < width {
                    values[i / padded * width + i % padded]
                } else {
                    0.
                };
                assert!(
                    (actual - target).abs() <= 4e-7 * target.abs(),
                    "operand {i}: {actual} != {target}"
                );
            }
            Ok(())
        };
    for (mode, coins) in [
        (Rounding::Mosaic, Coins::Word24),
        (Rounding::CapriNvfp4, Coins::Word24),
        (Rounding::CapriNvfp4Identity, Coins::Word24),
        (Rounding::CapriNvfp4, Coins::Stratified24),
        (Rounding::CapriNvfp4, Coins::Fitted24),
        (Rounding::CapriNvfp4Identity, Coins::Fitted24),
        (Rounding::CapriNvfp4, Coins::Fitted4x8),
        (Rounding::CapriNvfp4Identity, Coins::Fitted4x8),
    ] {
        let mut reference = Quartet::new(&gpu.cuda, mode, k)?;
        let mut packed = Quartet::with_backend(&gpu.cuda, mode, k, true)?;
        for q in [&mut reference, &mut packed] {
            q.coins = coins;
            q.save_forward(&gpu.cuda, k, 1, n, 97)?;
            q.reset(65000);
        }
        let native = packed.native.as_ref().unwrap();
        for pass in 0..3 {
            for (q, dest) in [(&reference, &expected), (&packed, &out)] {
                if pass == 0 {
                    q.forward(
                        &gpu,
                        q.saved(0).unwrap(),
                        dest.ptr(),
                        a.ptr(),
                        b.ptr(),
                        m,
                        n,
                        k,
                    )?;
                } else {
                    q.multiply(&gpu, 0, pass == 2, dest.ptr(), a.ptr(), b.ptr(), m, n, k)?;
                }
            }
            let saved = reference.saved(0).unwrap();
            let (width, padded, left, right) = if pass == 0 {
                (k, k.next_multiple_of(64), &saved.0, &saved.1)
            } else {
                let padded = k.next_multiple_of(128);
                (
                    padded,
                    padded,
                    &reference.left.decoded,
                    &reference.right.decoded,
                )
            };
            unpack(&native.left, m, width, padded, left)?;
            unpack(&native.right, n, width, padded, right)?;
            let lhs = left.part(..m * width).unwrap().read()?;
            let rhs = right.part(..n * width).unwrap().read()?;
            for (i, (actual, target)) in out.read()?.into_iter().zip(expected.read()?).enumerate() {
                let sum_abs: f32 = (0..width)
                    .map(|j| (lhs[i / n * width + j] * rhs[i % n * width + j]).abs())
                    .sum();
                assert!(
                    (actual - target).abs() <= 1e-5 * sum_abs,
                    "{mode:?} pass {pass} at {i}: {actual} != {target}"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn compressed_rounding_matches_the_cpu_rank_decisions() -> Result<()> {
    let gpu = Engine::new(Arm::Abmod32, 11)?;
    let kernels = kernels::Kernels::load(&gpu.cuda)?;
    let src: Vec<f32> = (0..128)
        .map(|i| {
            if i < 16 {
                0.0
            } else if i >= 112 {
                2688.0
            } else if i % 16 == 15 {
                6.0
            } else {
                let mag = 0.5 + (i % 33) as f32 / 64.0;
                if i % 2 == 0 { mag } else { -mag }
            }
        })
        .collect();
    let data = gpu.cuda.upload(&src)?;
    let peak = gpu.cuda.upload(&[2688.0_f32])?;
    let out = gpu.cuda.alloc::<f32>(128)?;
    for key in 0..64 {
        // Every policy here compares a four-bit rank r with the strict test r/16 < p.
        let expected = |rank: &dyn Fn(u32) -> u32| {
            src.iter()
                .enumerate()
                .map(|(i, &x)| {
                    if !(0.5..=1.0).contains(&x.abs()) {
                        return x;
                    }
                    let u = rank(i as u32) as f32 / 16.0;
                    let mag: f32 = if 0.5 * u < x.abs() - 0.5 { 1.0 } else { 0.5 };
                    mag.copysign(x)
                })
                .collect::<Vec<f32>>()
        };
        let grouped = |fixed_three: bool| {
            move |i: u32| {
                let top = (random_word(2 * (i / 8), key) >> (8 + 3 * (i % 8))) & 7;
                let last = (random_word(2 * (i / 32) + 1, key) >> (i % 32)) & 1;
                2 * top + if fixed_three { 0 } else { last }
            }
        };
        // 4x8: one word per eight coordinates, highest nibble first.
        let nibble = |i: u32| (random_word(i / 8, key) >> (28 - 4 * (i % 8))) & 15;
        unsafe {
            kernels::Kernels::covering_sr::<false, false, false, true>(
                &kernels,
                Grid::new(1, 128),
                out.ptr(),
                0,
                0,
                0,
                data.ptr(),
                peak.ptr(),
                key,
            )?;
        }
        assert_eq!(out.read()?, expected(&nibble), "4x8, key {key}");
        for (lazy, shorter) in [(false, false), (true, false), (true, true), (false, true)] {
            let round = match (lazy, shorter) {
                (false, false) => kernels::Kernels::covering_sr::<true, false, false, false>,
                (true, false) => kernels::Kernels::covering_sr::<true, true, false, false>,
                (true, true) => kernels::Kernels::covering_sr::<true, true, true, false>,
                (false, true) => kernels::Kernels::covering_sr::<true, false, true, false>,
            };
            unsafe {
                round(
                    &kernels,
                    Grid::new(1, 128),
                    out.ptr(),
                    0,
                    0,
                    0,
                    data.ptr(),
                    peak.ptr(),
                    key,
                )?;
            }
            assert_eq!(out.read()?, expected(&grouped(shorter && !lazy)), "key {key}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires native SM120a NVFP4"]
fn native_peak_slots_clear_before_first_use_and_reuse() -> Result<()> {
    let gpu = Engine::new(Arm::Abmod32, 11)?;
    let q = Quartet::with_backend(&gpu.cuda, Rounding::CapriNvfp4, 32, true)?;
    let value = gpu.cuda.upload(&[-3.75_f32])?;
    let count = q.peaks.len();
    for i in 0..count {
        let peak = q.fresh_peak()?;
        assert_eq!(peak.addr(), q.peaks.at(i).unwrap().addr());
        unsafe {
            q.kernel.abspeak(Grid::new(1, 32), peak, value.ptr(), 1)?;
        }
    }
    assert_eq!(q.peaks.read()?, vec![3.75; count]);
    assert_eq!(q.fresh_peak()?.addr(), q.peaks.ptr().addr());
    assert_eq!(q.peaks.read()?, vec![0.0; count]);
    Ok(())
}

#[test]
#[ignore = "requires native SM120a NVFP4"]
fn native_pair_conversion_matches_kernite_packed_bytes() -> Result<()> {
    let gpu = Engine::new(Arm::Abmod32, 11)?;
    // 27 rows of 193 give 54 chunks; 27 rows of 100 give 27, an odd tail for cover_pack8.
    for (rows, k) in [(27, 193), (27, 100)] {
        let values: Vec<_> = (0..rows * k)
            .map(|i| {
                if i / k == 0 || (i % k) / 16 == 2 {
                    0.0
                } else {
                    ((i * 97 % 127) as f32 - 68.0) * 2.0_f32.powi((i / k % 17) as i32 - 12)
                }
            })
            .collect();
        let src = gpu.cuda.upload(&values)?;
        let mut plain = Quartet::with_backend(&gpu.cuda, Rounding::CapriNvfp4, k, true)?;
        // The reference clears its scalar for every reduction, as in the original trainer.
        plain.peaks = gpu.cuda.alloc(1)?;
        plain.next_peak.set(1);
        let mut cvt = Quartet::with_backend(&gpu.cuda, Rounding::CapriNvfp4, k, true)?;
        cvt.enable_conversion(&gpu.cuda)?;
        let panels = k.div_ceil(128);
        for coins in [
            Coins::Word24,
            Coins::Word4x8,
            Coins::Stratified24,
            Coins::Fitted24,
            Coins::Fitted4x8,
            Coins::Eager4,
            Coins::ThreePlusOne,
            Coins::TwoPlusTwo,
            Coins::Fixed3,
        ] {
            plain.coins = coins;
            cvt.coins = coins;
            for key in [0, 1, 17, 65000, u32::MAX] {
                for mode in [Rounding::CapriNvfp4Identity, Rounding::CapriNvfp4] {
                    for q in [&plain, &cvt] {
                        q.prepare::<false>(
                            mode,
                            coins,
                            &q.left,
                            src.ptr(),
                            rows,
                            k,
                            panels,
                            key,
                            key,
                        )?;
                    }
                    let a = &plain.native.as_ref().unwrap().left;
                    let b = &cvt.native.as_ref().unwrap().left;
                    let entries = rows * panels * 128;
                    assert_eq!(
                        a.codes.part(..entries / 2).unwrap().read()?,
                        b.codes.part(..entries / 2).unwrap().read()?,
                        "{mode:?}, {coins:?}, {key}: packed E2M1"
                    );
                    assert_eq!(
                        a.scales.part(..entries / 16).unwrap().read()?,
                        b.scales.part(..entries / 16).unwrap().read()?
                    );
                    assert_eq!(a.tensor.read()?, b.tensor.read()?);
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn stratified_cover_matches_count_variance_reference() -> Result<()> {
    let engine = Engine::new(Arm::Abmod32, 11)?;
    let kernels = kernels::Kernels::load(&engine.cuda)?;
    let levels = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];
    let scales = grid8();
    // Exact unit tensor scale. Include a zero group, the saturated scale
    // and a full panel followed by an exactly repeated tail.
    let maximum = engine.cuda.upload(&[2688.0_f32])?;
    let output = engine.cuda.alloc::<f32>(256)?;
    for period in [8_usize, 32, 64, 128] {
        let values: Vec<f32> = (0..256)
            .map(|position| match position {
                0..16 => 0.0,
                16..32 => 2688.0,
                _ => {
                    let coordinate = if position < 128 {
                        position
                    } else {
                        (position - 128) % period
                    };
                    ((67 * coordinate % 173) as f32 - 93.0) / 32.0
                }
            })
            .collect();
        let source = engine.cuda.upload(&values)?;
        for fit in [false, true] {
            let encode = if fit {
                kernels::Kernels::stratified_cover::<true>
            } else {
                kernels::Kernels::stratified_cover::<false>
            };
            let factors: Vec<_> = values
                .chunks_exact(16)
                .enumerate()
                .map(|(group, block)| {
                    let copies = if group < 8 { 1 } else { 128 / period };
                    let peak = block.iter().map(|value| value.abs()).fold(0.0, f32::max);
                    let cost = |scale: f32| {
                        block
                            .iter()
                            .map(|value| {
                                let (lower, upper) = bracket(&levels, value.abs() / scale);
                                if lower == upper {
                                    return 0.0;
                                }
                                let width = f64::from((upper - lower) * scale);
                                let distance =
                                    f64::from(value.abs() - lower * scale) * copies as f64;
                                let remainder = distance % width;
                                remainder * (width - remainder)
                            })
                            .sum::<f64>()
                    };
                    scales
                        .iter()
                        .copied()
                        .filter(|&scale| scale > 0.0 && scale * 6.0 >= peak)
                        .take(if fit { 8 } else { 1 })
                        .min_by(|&first, &second| cost(first).total_cmp(&cost(second)))
                        .unwrap()
                })
                .collect();
            for key in [0, 1, 17, 65000, u32::MAX] {
                unsafe {
                    encode(
                        &kernels,
                        Grid::new(2, 128),
                        output.ptr(),
                        0,
                        0,
                        0,
                        source.ptr(),
                        maximum.ptr(),
                        key,
                        2,
                        period as u32,
                        0,
                    )?;
                }
                for (position, &observed) in output.read()?.iter().enumerate() {
                    let offset = if position < 128 {
                        0
                    } else {
                        (position % 128) / period * period
                    };
                    let rank = random_word((position - offset) as u32, key) >> 8;
                    let shifted = (rank + ((offset as u32) << 17)) % (1 << 24);
                    let value = values[position];
                    let scale = factors[position / 16];
                    let (lower, upper) = bracket(&levels, value.abs() / scale);
                    let threshold = (upper - lower) * scale * (shifted as f32 / 16_777_216.0);
                    let level = if threshold < value.abs() - lower * scale {
                        upper
                    } else {
                        lower
                    };
                    assert_eq!(
                        observed,
                        (level * scale).copysign(value),
                        "period={period} fit={fit} key={key} position={position}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn fitted_4x8_matches_exhaustive_midpoint_reference() -> Result<()> {
    let gpu = Engine::new(Arm::Abmod32, 11)?;
    let kernels = kernels::Kernels::load(&gpu.cuda)?;
    let fp4 = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];
    let fp8 = grid8();
    let input: Vec<f32> = (0..512)
        .map(|i| {
            if i / 16 == 0 {
                return 0.0;
            }
            if i / 16 == 1 {
                return 1536.0;
            }
            let j = if i % 256 < 128 {
                i
            } else {
                i / 256 * 256 + 128 + i % 32
            };
            ((j * 67 % 173) as f32 - 93.0) / 32.0
        })
        .collect();
    let src = gpu.cuda.upload(&input)?;
    let max = gpu.cuda.upload(&[1536.0_f32])?; // Tensor multiplier exactly 1.
    let out = gpu.cuda.alloc::<f32>(input.len())?;
    let rounded = |value: f32, scale: f32, rank: u32| {
        let (lo, hi) = bracket(&fp4, value.abs() / scale);
        let (lo, hi) = (lo * scale, hi * scale);
        let high = (hi - lo) * ((rank as f32 + 0.5) / 16.0) < value.abs() - lo;
        (if high { hi } else { lo }).copysign(value)
    };
    let factors: Vec<_> = input
        .chunks_exact(16)
        .map(|group| {
            let peak = group.iter().map(|v| v.abs()).fold(0.0, f32::max);
            let start = fp8.partition_point(|&s| s * 6.0 < peak).max(1);
            fp8.iter()
                .skip(start)
                .take(8)
                .copied()
                .min_by_key(|&s| {
                    let mut loss = 0.0_f64;
                    for &v in group {
                        for rank in 0..16 {
                            loss += f64::from(rounded(v, s, rank) - v).powi(2);
                        }
                    }
                    loss.to_bits()
                })
                .unwrap()
        })
        .collect();
    for key in [0, 1, 17, 65000, u32::MAX] {
        unsafe {
            kernels.fitted_4x8(
                Grid::new(4, 128),
                out.ptr(),
                0,
                0,
                0,
                src.ptr(),
                max.ptr(),
                key,
                2,
                32,
                0,
            )?;
        }
        let expected: Vec<_> = input
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let replica = if i % 256 < 128 { 0 } else { (i % 128) / 32 };
                let hash = random_word(((i - replica * 32) / 8) as u32, key);
                let rank = (((hash >> (28 - 4 * (i % 8))) & 15) + 4 * replica as u32) & 15;
                rounded(v, factors[i / 16], rank)
            })
            .collect();
        assert_eq!(out.read()?, expected, "key {key}");
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn decoded_peak_slots_preserve_training() -> Result<()> {
    use crate::data::P;
    use crate::micro::{Lab, Trial};
    use std::num::NonZeroU16;

    let mut experiment = Lab::new(32, NonZeroU16::new(4).unwrap(), 64, P)?;
    experiment.configure_v1(true);
    experiment.full_table = true;
    experiment.gpu.narrow_products = true;
    let trial = Trial::parse("wsd:20:500,200,0.035,0.03,0.03,0.9,0.98,1e-8")?;
    let mut totals = [0.0; 4];
    // Rotate all four configurations through each position. Within a draw
    // policy the number of scratch slots must leave every weight unchanged.
    for seed in 65024..65028 {
        let mut references = [None, None];
        for offset in 0..4 {
            let variant = (seed as usize + offset) % 4;
            let coins = [Coins::Word24, Coins::Head24][variant / 2];
            experiment.gpu.set_rounding_backend(
                Rounding::CapriNvfp4,
                false,
                Coverage::BackwardOnly,
                false,
                coins,
            )?;
            let encoder = experiment.gpu.quartet.as_mut().unwrap();
            assert_eq!(encoder.peaks.len(), 256);
            if variant % 2 == 0 {
                encoder.peaks = experiment.gpu.cuda.alloc(1)?;
                encoder.next_peak.set(1);
            }
            let slots = encoder.peaks.len();
            let outcome = experiment.train(&trial, seed, true, None)?;
            let parameters = experiment.gpu.params.read()?;
            let result = (outcome.curve, parameters);
            let reference = &mut references[variant / 2];
            if let Some(previous) = reference {
                assert!(
                    previous == &result,
                    "training changed for {coins:?} seed={seed}"
                );
            } else {
                *reference = Some(result);
            }
            totals[variant] += outcome.seconds;
            println!(
                "seed={seed} {coins:?} slots={slots} seconds={:.4}",
                outcome.seconds
            );
        }
    }
    println!("Total seconds [24 single, 24 batched, head single, head batched] {totals:.4?}");
    Ok(())
}
