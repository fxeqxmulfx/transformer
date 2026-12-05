use super::*;
use crate::engine::quartet::tests::{grid8, random_word};

const LEVELS: [f32; 8] = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];

fn rank(draw: Draw, i: usize, key: u32, panels: u32, period: u32) -> u32 {
    let mut i = i as u32;
    let slot = i % 8;
    let strat = matches!(
        draw,
        Draw::Strata24
            | Draw::FitTwo24
            | Draw::Binary32
            | Draw::Diffuse24
            | Draw::PairStrata24
            | Draw::WideStrata24
    );
    let offset = if strat && (i / 128) % panels == panels - 1 {
        (i % 128) / period * period
    } else {
        0
    };
    i -= offset;
    let word = random_word(i / 8, key);
    let r = if draw == Draw::Anti24 {
        let paired = word.rotate_left(4 * (slot & !1));
        if slot % 2 == 1 { !paired } else { paired }
    } else if draw == Draw::Diffuse24 {
        word
    } else {
        word.rotate_left(4 * slot)
    };
    r.wrapping_add(offset << 25)
}

fn upward(value: f64) -> f32 {
    let rounded = value as f32;
    if f64::from(rounded) < value {
        rounded.next_up()
    } else {
        rounded
    }
}

fn next_power(x: f32) -> f32 {
    let bits = x.max(f32::MIN_POSITIVE).to_bits();
    f32::from_bits(((bits - 1) & 0x7f800000) + 0x00800000)
}

/// Recompute the admissible scale bytes directly from the decoded E4M3 grid.
fn check_scales(draw: Draw, values: &[f32], grid: &[f32], tensor: f64, codes: &[u8]) {
    let peak = values.iter().map(|x| x.abs()).fold(0.0, f32::max);
    let expected = if draw == Draw::Binary32 {
        next_power(upward(f64::from(peak) / 1536.0))
    } else {
        upward(f64::from(peak) / 2688.0)
    };
    assert_eq!(tensor, f64::from(expected));
    for (group, &byte) in values.chunks_exact(16).zip(codes) {
        let peak = group.iter().map(|x| x.abs()).fold(0.0, f32::max);
        if peak == 0.0 {
            assert_eq!(byte, 0);
            continue;
        }
        let per_tensor = upward(f64::from(peak) / tensor);
        let target = upward(f64::from(per_tensor) / 6.0).min(448.0);
        let first = grid.partition_point(|&v| v < target).max(1);
        let base = grid[first];
        let actual = grid[usize::from(byte)];
        if draw == Draw::Binary32 {
            assert_eq!(actual, next_power(base));
        } else if draw == Draw::FitTwo24 {
            let alt = (peak / expected * 0.25).clamp(grid[1], 448.0);
            let upper = grid.partition_point(|&v| v < alt).max(1);
            let lo = upper - 1;
            let nearest = match (alt - grid[lo]).total_cmp(&(grid[upper] - alt)) {
                std::cmp::Ordering::Less => lo,
                std::cmp::Ordering::Greater => upper,
                std::cmp::Ordering::Equal => {
                    if lo % 2 == 0 {
                        lo
                    } else {
                        upper
                    }
                }
            };
            assert!(actual == base || actual == grid[nearest].max(base));
        } else {
            assert_eq!(actual, base);
        }
    }
}

/// Integrate the device's strict comparison by finding its first losing rank.
/// Use the actual scale bytes for both the code oracle and physical dot means.
pub(super) fn means(encoder: &Encoder, input: &Input, key: u32) -> Result<(Vec<f64>, usize)> {
    encoder.run(input, key)?;
    let size = input.values.len();
    let packed = input.packed;
    let codes = packed.codes.part(..size / 2).unwrap().read()?;
    let scales = packed.scales.part(..size / 16).unwrap().read()?;
    let tensor = f64::from(packed.tensor.read()?[0]);
    let grid = grid8();
    check_scales(encoder.draw, &input.values, &grid, tensor, &scales);
    let mut output = Vec::with_capacity(size);
    let mut off_grid = 0;
    let mut prefix = 0_u32;
    for (i, &x) in input.values.iter().enumerate() {
        if i % 8 == 0 {
            prefix = 0;
        }
        let code = (codes[i / 2] >> (4 * (i % 2))) & 15;
        let unit = f64::from(grid[scales[i / 16] as usize]) * tensor;
        if unit == 0.0 {
            assert_eq!(x, 0.0);
            assert_eq!(code, 0);
            output.push(0.0);
            continue;
        }
        let mut s = unit as f32;
        if f64::from(s) < unit {
            s = s.next_up()
        }
        let ax = x.abs();
        assert!(f64::from(ax) <= 6.0 * unit * (1.0 + 3.0e-7));
        let z = ax / s;
        let hi = LEVELS.partition_point(|&v| v < z).clamp(1, 7);
        let lo = hi - 1;
        let a = LEVELS[lo] * s;
        let gap = LEVELS[hi] * s - a;
        let residual = ax - a;
        let mut word = rank(encoder.draw, i, key, input.panels, input.period);
        if encoder.draw == Draw::Diffuse24 {
            word = word.wrapping_add(prefix);
            if x >= 0.0 {
                word = !word;
            }
            let unit = if z > 4.0 {
                0.5
            } else if z > 2.0 {
                1.0
            } else {
                2.0
            };
            let count = (((z * unit).fract() * 16777216.0).round_ties_even() as u32) << 8;
            prefix = if x < 0.0 {
                prefix.wrapping_sub(count)
            } else {
                prefix.wrapping_add(count)
            };
        }
        let (high, probability) = if encoder.draw == Draw::Binary32 {
            assert_eq!(unit.log2().fract(), 0.0);
            let p = ((f64::from(ax) / unit - f64::from(LEVELS[lo]))
                / f64::from(LEVELS[hi] - LEVELS[lo]))
            .clamp(0., 1.);
            let count = p * 4294967296.0;
            off_grid += usize::from(count.fract() != 0.0);
            (f64::from(word) < count, count.ceil() / 4294967296.0)
        } else {
            let bits = if encoder.draw == Draw::Stock { 4 } else { 24 };
            let bins = 1_u32 << bits;
            let wins = |r: u32| gap * (r as f32 / (bins as f32)) < residual;
            let (mut start, mut end) = (0, bins);
            while start < end {
                let mid = start + (end - start) / 2;
                if wins(mid) {
                    start = mid + 1
                } else {
                    end = mid
                }
            }
            (
                wins(word >> (32 - bits)),
                f64::from(start) / f64::from(bins),
            )
        };
        let mag = if high { hi } else { lo };
        let expected = mag as u8 + if x < 0.0 && mag > 0 { 8 } else { 0 };
        assert_eq!(
            code, expected,
            "{:?} entry {i}, x={x}, scale={unit}, rank={word}",
            encoder.draw
        );
        let mean =
            unit * (f64::from(LEVELS[lo]) + probability * f64::from(LEVELS[hi] - LEVELS[lo]));
        output.push(mean.copysign(f64::from(x)));
    }
    Ok((output, off_grid))
}

#[test]
#[ignore = "check finite-word witnesses and padded-panel packing on SM120a"]
fn single_word_witnesses() -> Result<()> {
    let lab = dispersion::baseline_lab()?;
    let cuda = &lab.gpu.cuda;
    let q = Quartet::with_backend(cuda, Rounding::CapriNvfp4, 512, true)?;
    let packed = &q.native.as_ref().unwrap().left;
    let mut values = vec![0.0; 128];
    values[0] = 0.5;
    values[1] = 18.0;
    values[2] = 2.0f32.powi(-100);
    values[16] = 2688.0;
    let src = cuda.upload(&values)?;
    let input = Input {
        src: &src,
        packed,
        peak: cuda.upload(&[2688.0])?,
        values,
        panels: 1,
        period: 128,
    };
    for d in DRAWS {
        let e = Encoder::load(cuda, d)?;
        let (mu, off) = means(&e, &input, 0x243f6a88)?;
        match d {
            Draw::Binary32 => {
                assert_eq!(mu[0], 0.5);
                assert_eq!(mu[2], 2.0_f64.powi(-31));
                assert_eq!(off, 1);
            }
            Draw::FitTwo24 => assert!(mu[0] > 0.0 && mu[2] > 0.0),
            _ => {
                let expected = if d == Draw::Stock {
                    1.5 * 6.0 / 16.0
                } else {
                    1.5 * 5592406.0 / 16777216.0
                };
                assert_eq!(mu[0], expected);
            }
        }
    }
    // Cover a partial final panel after a complete one, an entirely zero row
    // and a zero 16-element group adjacent to a nonzero group in the same warp.
    let scalar = Encoder::load(cuda, Draw::Strata24)?;
    let pair = Encoder::load(cuda, Draw::PairStrata24)?;
    let wide = Encoder::load(cuda, Draw::WideStrata24)?;
    for k in [9, 128, 137, 257] {
        let raw: Vec<f32> = (0..3 * k)
            .map(|i| {
                if i < k {
                    0.0
                } else {
                    ((i * 23 % 157) as f32 - 79.0) / 79.0
                }
            })
            .collect();
        let staged = stage::<false>(&lab.gpu, &q, &raw, 3, k, 791)?;
        for key in [0, 0x12345678, u32::MAX] {
            let (a, _) = means(&scalar, &staged, key)?;
            let size = staged.values.len();
            let codes = packed.codes.part(..size / 2).unwrap().read()?;
            let scales = packed.scales.part(..size / 16).unwrap().read()?;
            for encoder in [&pair, &wide] {
                let (b, _) = means(encoder, &staged, key)?;
                assert_eq!(a, b);
                assert_eq!(codes, packed.codes.part(..size / 2).unwrap().read()?);
                assert_eq!(scales, packed.scales.part(..size / 16).unwrap().read()?);
            }
        }
    }
    Ok(())
}
