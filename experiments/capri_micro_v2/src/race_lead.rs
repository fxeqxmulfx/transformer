//! Where a lead of a wave stands and how fast the flow would let it grow (`waves/count.md`, "Correction"). The reading of the
//! factors, `scale_down` and `kernel` come from the review of the track (24 December); `kept` and `level` are new.
//!
//! The amplitude of a wave `k` in the logits is, up to factors common to all waves, `y_k = Re Σ_i û_i conj(v̂_i ŵ_i)`: the table stands in
//! it three times, `Up` twice, `Down` once. Along a gradient flow `d ln y_k/dt ∝ |∂y_k|²/y_k`, a sum over the table, `Up` and `Down`
//! of squared slopes. When one of the three is scaled by `e^τ` at the wave `k`, `y_k` and the slopes are scaled as powers, whatever the phases of the units.

use crate::data::P;
use crate::explain::{Spectrum, Wave};
use crate::model::{self, Shape};
use crate::neurons;
use crate::race_count;
use crate::spectrum::discrete_log;
use std::f64::consts::TAU;

const ORDER: usize = P - 1;
const WAVES: usize = ORDER / 2;

/// `[real part, imaginary part]`.
type Complex = [f64; 2];

fn times(left: Complex, right: Complex) -> Complex {
    [left[0] * right[0] - left[1] * right[1], left[0] * right[1] + left[1] * right[0]]
}

fn conjugate(value: Complex) -> Complex {
    [value[0], -value[1]]
}

fn wide(params: &[f32]) -> Vec<f64> {
    params.iter().copied().map(f64::from).collect()
}

fn normal_rows(weights: &[f64], width: usize) -> Vec<Vec<f64>> {
    (0..P).map(|number| model::rms_norm(&weights[number * width..][..width])).collect()
}

/// `Σ_t signal(t) exp(−2πi k t / 96) · weight`: the wave `k` of a function of the discrete log.
fn transform(signal: impl Iterator<Item = f64>, wave: usize) -> Complex {
    let weight = if wave == WAVES { 1.0 } else { 2.0 } / ORDER as f64;
    signal.enumerate().fold([0.0; 2], |sum, (place, value)| {
        let (sine, cosine) = (TAU * ((wave * place) % ORDER) as f64 / ORDER as f64).sin_cos();
        [sum[0] + weight * value * cosine, sum[1] - weight * value * sine]
    })
}

/// `vectors[k − 1]` for the normalized table over its columns and for `u`, `v`, `w` over the units.
fn vectors(params: &[f32], shape: Shape) -> [Vec<Vec<Complex>>; 4] {
    let weights = wide(params);
    let rows = normal_rows(&weights, shape.width);
    let (_, log) = discrete_log();
    let mut by_log = [0; ORDER];
    (1..P).for_each(|number| by_log[log[number]] = number);
    let signals = neurons::signals(&weights, shape);
    let of_units =
        |which: usize, wave: usize| signals.iter().map(|unit| transform(unit[which].iter().copied(), wave)).collect();
    let of_table = |wave: usize| {
        (0..shape.width).map(|column| transform(by_log.iter().map(|&number| rows[number][column]), wave)).collect()
    };
    [
        (1..=WAVES).map(of_table).collect(),
        (1..=WAVES).map(|wave| of_units(0, wave)).collect(),
        (1..=WAVES).map(|wave| of_units(1, wave)).collect(),
        (1..=WAVES).map(|wave| of_units(2, wave)).collect(),
    ]
}

fn power(vector: &[Complex]) -> f64 {
    vector.iter().flatten().map(|value| value * value).sum()
}

/// For each wave the root of the power of `u`, `v` and `w` over the units, then the share of the present power of the table's
/// wave, of `u` with `v` and of `w` that lies along the wave as it was at `first`: 1 if it was only scaled.
pub fn factors(first: &[f32], params: &[f32], shape: Shape) -> Vec<[f64; 6]> {
    let (before, now) = (vectors(first, shape), vectors(params, shape));
    let along = |which: usize, place: usize| -> f64 {
        let (old, new) = (&before[which][place], &now[which][place]);
        let product: f64 = old.iter().flatten().zip(new.iter().flatten()).map(|(x, y)| x * y).sum();
        product * product / power(old)
    };
    (0..WAVES)
        .map(|place| {
            let [table, first_read, second_read, write] = [0, 1, 2, 3].map(|which| power(&now[which][place]));
            [
                first_read.sqrt(),
                second_read.sqrt(),
                write.sqrt(),
                along(0, place) / table,
                (along(1, place) + along(2, place)) / (first_read + second_read),
                along(3, place) / write,
            ]
        })
        .collect()
}

/// `Down` changed by the least change that multiplies the wave `k` of every `w_i(q) = ⟨Down_i, r_q⟩` by `gains[k − 1]`.
///
/// Even the least change is large: 97 rows nearly fill the 128 channels, so that a change of single waves of `w` leans on directions
/// that the rows hardly have. At epoch 45 gains of `1.1^{±3}` triple the size of the write, and since the write is
/// normalized every amplitude falls to a third at once, whatever its own gain.
pub fn scale_down(params: &[f32], shape: Shape, gains: &[f64]) -> Vec<f32> {
    let width = shape.width;
    let weights = wide(params);
    let (_, log) = discrete_log();
    let rows = normal_rows(&weights, width);
    // Solves (R Rᵀ) X = R, X of 97 rows: the wanted change of Down_i is Σ_q δw_i(q) X_q.
    let mut system: Vec<Vec<f64>> = rows
        .iter()
        .map(|row| {
            let gram = rows.iter().map(|other| row.iter().zip(other).map(|(x, y)| x * y).sum::<f64>());
            gram.chain(row.iter().copied()).collect()
        })
        .collect();
    for pivot in 0..P {
        let size = |place: usize| system[place][pivot].abs();
        let best = (pivot..P).max_by(|&one, &two| size(one).total_cmp(&size(two))).unwrap_or(pivot);
        system.swap(pivot, best);
        let lead = system[pivot][pivot];
        system[pivot].iter_mut().for_each(|value| *value /= lead);
        let chosen = system[pivot].clone();
        for (_, row) in system.iter_mut().enumerate().filter(|(place, _)| *place != pivot) {
            let factor = row[pivot];
            row.iter_mut().zip(&chosen).for_each(|(value, other)| *value -= factor * other);
        }
    }
    let mut changed = params.to_vec();
    for (unit, [_, _, write]) in neurons::signals(&weights, shape).iter().enumerate() {
        let mut change = vec![0.0; ORDER];
        for (place, gain) in gains.iter().enumerate().filter(|(_, gain)| **gain != 1.0) {
            let part = Wave { constant: 0.0, ..Wave::of(write, place + 1) }.signal(place + 1);
            change.iter_mut().zip(part).for_each(|(sum, value)| *sum += (gain - 1.0) * value);
        }
        for column in 0..width {
            let sum: f64 = (1..P).map(|number| change[log[number]] * system[number][P + column]).sum();
            changed[shape.down(0) + unit * width + column] += sum as f32;
        }
    }
    changed
}

/// The weights with every wave of the table at the same power, and `Down` changed so that all waves that had a positive
/// amplitude stand level in the answers too. The write is normalized, so that gains common to all waves would change no
/// amplitude and only blow `Down` up: the gains have the geometric mean 1.
pub fn level(params: &[f32], shape: Shape) -> Vec<f32> {
    let mut changed = params.to_vec();
    // The rows are normalized after the change, so that the power is not level at the first go.
    for _ in 0..4 {
        let shares = Spectrum::of(&normal_rows(&wide(&changed), shape.width)).shares();
        let mean = shares[1..].iter().sum::<f64>() / WAVES as f64;
        let gains: Vec<f64> = shares[1..].iter().map(|share| (mean / share).sqrt()).collect();
        changed = crate::race_continue::scale_waves(&changed, shape.width, &gains);
    }
    for _ in 0..5 {
        let clock = race_count::read(&changed, shape).clock;
        let logs: Vec<f64> = clock.iter().filter(|&&scale| scale > 0.0).map(|scale| scale.ln()).collect();
        let mean = logs.iter().sum::<f64>() / logs.len() as f64;
        let gain = |&scale: &f64| if scale > 0.0 { (mean - scale.ln()).exp().clamp(0.2, 5.0) } else { 1.0 };
        changed = scale_down(&changed, shape, &clock.iter().map(gain).collect::<Vec<f64>>());
    }
    changed
}

/// For each wave the form `Re Σ_i û_i conj(v̂_i ŵ_i)` and the sums over the weights of the table, of `Up` and of `Down` of its squared
/// slope over the root of Adam's second moment. The activation is taken as linear in each product and the norm of the
/// write is left out: both are factors that all waves share.
pub fn kernel(params: &[f32], second: &[f32], shape: Shape) -> Vec<[f64; 4]> {
    let (width, hidden) = (shape.width, shape.hidden);
    let weights = wide(params);
    let speed: Vec<f64> = second.iter().map(|&value| 1.0 / (f64::from(value).sqrt() + 1e-8)).collect();
    let (_, log) = discrete_log();
    let rows = normal_rows(&weights, width);
    let scales: Vec<f64> = (0..P)
        .map(|number| {
            (weights[number * width..][..width].iter().map(|value| value * value).sum::<f64>() / width as f64).sqrt()
        })
        .collect();
    let up = |column: usize, unit: usize| weights[shape.up(0) + column * hidden + unit];
    let down = |unit: usize, column: usize| weights[shape.down(0) + unit * width + column];
    let scaled = |factor: f64, value: Complex| [factor * value[0], factor * value[1]];
    (1..=WAVES)
        .map(|wave| {
            let (weight, share) = if wave == WAVES { (1.0, 1.0) } else { (2.0, 0.25) };
            let weight = weight / ORDER as f64;
            let angle = |number: usize| TAU * ((wave * log[number]) % ORDER) as f64 / ORDER as f64;
            let mut table = vec![[0.0; 2]; width];
            for number in 1..P {
                let (sine, cosine) = angle(number).sin_cos();
                for (sum, value) in table.iter_mut().zip(&rows[number]) {
                    *sum = [sum[0] + weight * value * cosine, sum[1] - weight * value * sine];
                }
            }
            let turned: Vec<Complex> = (0..width)
                .map(|column| if column % 2 == 0 { scaled(-1.0, table[column + 1]) } else { table[column - 1] })
                .collect();
            let read = |factor: &dyn Fn(usize) -> f64, wave: &[Complex]| {
                wave.iter().enumerate().fold([0.0; 2], |sum: Complex, (column, value)| {
                    [sum[0] + factor(column) * value[0], sum[1] + factor(column) * value[1]]
                })
            };
            let mut slope = vec![[0.0; 2]; width];
            let [mut form, mut of_up, mut of_down, mut of_table] = [0.0; 4];
            for unit in 0..hidden {
                let numerator = read(&|column| up(column, unit), &table);
                let divisor = read(&|column| up(column, unit), &turned);
                let write = read(&|column| down(unit, column), &table);
                let to_numerator = conjugate(times(divisor, write));
                let to_divisor = times(conjugate(numerator), write);
                let to_write = times(conjugate(numerator), divisor);
                form += share * times(numerator, to_numerator)[0];
                for column in 0..width {
                    // `turned` takes column + 1 with a minus sign into an even column and column − 1 into an odd one.
                    let back = if column % 2 == 0 { up(column + 1, unit) } else { -up(column - 1, unit) };
                    for part in [
                        scaled(up(column, unit), to_numerator),
                        scaled(back, to_divisor),
                        scaled(down(unit, column), to_write),
                    ] {
                        slope[column] = [slope[column][0] + part[0], slope[column][1] + part[1]];
                    }
                    let up_slope =
                        share * (times(table[column], to_numerator)[0] + times(turned[column], to_divisor)[0]);
                    let down_slope = share * times(table[column], to_write)[0];
                    of_up += up_slope * up_slope * speed[shape.up(0) + column * hidden + unit];
                    of_down += down_slope * down_slope * speed[shape.down(0) + unit * width + column];
                }
            }
            for number in 1..P {
                let (sine, cosine) = angle(number).sin_cos();
                let along: Vec<f64> =
                    slope.iter().map(|value| share * weight * times(*value, [cosine, -sine])[0]).collect();
                // The row is normalized: a step along the row itself changes nothing.
                let radial = along.iter().zip(&rows[number]).map(|(x, y)| x * y).sum::<f64>() / width as f64;
                for (column, value) in along.iter().enumerate() {
                    let value = (value - radial * rows[number][column]) / scales[number];
                    of_table += value * value * speed[number * width + column];
                }
            }
            [form, of_table, of_up, of_down]
        })
        .collect()
}

/// The exponent `d ln(lead)/d ln y` of the flow at one moment. `leads` are those of the logarithm of the table, of `Up` and of `Down`
/// at the wave, `3τ + 2μ + ω` the lead of `y`; `kernel` its three sums. A part's squared slope over `y` has the lead `(3τ + 2μ + ω) − 2 · own lead`.
pub fn flow_exponent([table, up, down]: [f64; 3], kernel: [f64; 3]) -> f64 {
    let lead = 3.0 * table + 2.0 * up + down;
    let own = kernel[0] * table + kernel[1] * up + kernel[2] * down;
    1.0 - 2.0 * own / kernel.iter().sum::<f64>() / lead
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data;

    /// A gain moves its own wave of `w` alone, and `factors` sees no other change.
    #[test]
    fn down_is_scaled_wave_by_wave() {
        let shape = Shape { bound: Some(6.0), ..Shape::new(128, 1, 4) };
        let params = data::initial(5, 128, 1, 4);
        let mut gains = vec![1.0; WAVES];
        gains[10] = 1.5;
        let changed = scale_down(&params, shape, &gains);
        let (before, after) = (factors(&params, &params, shape), factors(&params, &changed, shape));
        for (place, (before, after)) in before.iter().zip(&after).enumerate() {
            let gain = if place == 10 { 1.5 } else { 1.0 };
            assert!((after[2] - gain * before[2]).abs() < 1e-4 * before[2], "{place}");
            assert!((after[0] - before[0]).abs() < 1e-9 && (after[1] - before[1]).abs() < 1e-9);
            assert!(after[3..].iter().all(|kept| (kept - 1.0).abs() < 1e-5), "{place} {after:?}");
        }
    }

    /// The levelled network has one power in all 48 waves of the table and one amplitude in all that were positive. `Down` holds
    /// what each unit says of the answers, as after the first updates, so that every wave has an amplitude to level.
    #[test]
    fn a_level_start_is_level_in_table_and_answers() {
        let shape = Shape { bound: Some(6.0), ..Shape::new(128, 1, 128) };
        let mut params = data::initial(5, 128, 1, 128);
        let weights = wide(&params);
        let rows = normal_rows(&weights, 128);
        let (_, log) = discrete_log();
        for (unit, [numerator, divisor, _]) in neurons::signals(&weights, shape).iter().enumerate() {
            let said = |answer: usize| -> f64 {
                (0..ORDER).map(|place| shape.activate(numerator[(answer + place) % ORDER] + divisor[place])).sum()
            };
            let said: Vec<f64> = (0..ORDER).map(said).collect();
            for column in 0..128 {
                params[shape.down(0) + unit * 128 + column] =
                    (1..P).map(|number| said[log[number]] * rows[number][column]).sum::<f64>() as f32 * 1e-4;
            }
        }
        let before = race_count::read(&params, shape);
        let changed = level(&params, shape);
        let after = race_count::read(&changed, shape);
        // `Down` is neither blown up nor shrunk, or AdamW's steps would weigh less or more in it than before.
        let write = |params: &[f32]| factors(params, params, shape).iter().map(|of| of[2] * of[2]).sum::<f64>().sqrt();
        assert!((write(&changed) / write(&params)).ln().abs() < 0.3, "{} {}", write(&params), write(&changed));
        let ratio = |scales: &[f64]| {
            scales.iter().copied().fold(0.0, f64::max) / scales.iter().copied().fold(f64::INFINITY, f64::min)
        };
        assert!(before.clock.iter().all(|&scale| scale > 0.0) && ratio(&before.clock) > 2.0, "{:?}", before.clock);
        assert!(ratio(&before.table) > 1.5 && ratio(&after.table) < 1.001, "{}", ratio(&after.table));
        assert!(ratio(&after.clock) < 1.02, "{:?}", after.clock);
    }

    /// The slopes are those of the form: a step along a weight moves it as foretold.
    #[test]
    fn slopes_are_slopes() {
        let shape = Shape { bound: Some(6.0), ..Shape::new(8, 1, 6) };
        let params = data::initial(3, 8, 1, 6);
        // The second moment is huge everywhere but at one weight: the kernel is that weight's squared slope.
        for (place, column) in [(8 * 5 + 3, 1), (shape.up(0) + 13, 2), (shape.down(0) + 21, 3)] {
            let mut second = vec![1e30f32; params.len()];
            second[place] = 1.0;
            for wave in [4usize, 47] {
                let foretold = kernel(&params, &second, shape)[wave][column];
                let moved = |step: f32| {
                    let mut changed = params.clone();
                    changed[place] += step;
                    kernel(&changed, &second, shape)[wave][0]
                };
                let slope = (moved(1e-2) - moved(-1e-2)) / f64::from((params[place] + 1e-2) - (params[place] - 1e-2));
                assert!(
                    (slope * slope - foretold).abs() < 2e-3 * foretold + 1e-12,
                    "{place} {wave}: {slope} {foretold}"
                );
            }
        }
    }

    /// In balance a small lead in any factor has the exponent 2/3; pure table and pure `Down` have `1 − 2s/3` and `1 − 2s`.
    #[test]
    fn the_flow_gives_two_thirds_in_balance() {
        for leads in [[0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]] {
            assert!((flow_exponent(leads, [3.0, 2.0, 1.0]) - 2.0 / 3.0).abs() < 1e-12);
        }
        assert!((flow_exponent([0.1, 0.0, 0.0], [1.0, 0.0, 0.0]) - 1.0 / 3.0).abs() < 1e-12);
        assert!((flow_exponent([0.0, 0.0, 0.1], [0.5, 0.25, 0.25]) - 0.5).abs() < 1e-12);
    }
}
