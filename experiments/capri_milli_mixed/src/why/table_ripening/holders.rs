//! Which writes hold the table and the clock, and which units of the last FFN: their direct part in the scores, in the mean over the denominators.

use super::forward::Means;
use super::readings::Parts;
use super::waves::{of_pairs, participation};
use crate::model::{P, ROW_EPS, Shape, rms_norm};
use crate::spectral::over_values;
use serde_json::{Value, json};

/// `matrix · vector` for a matrix stored output by input.
fn times(matrix: &[f32], vector: &[f64]) -> Vec<f64> {
    matrix.chunks(vector.len()).map(|row| row.iter().zip(vector).map(|(&a, b)| f64::from(a) * b).sum()).collect()
}

/// `why table-ripening read`: of the table and of the clock's shape, the share that each write into the stream makes of it by itself, `writers`;
/// the share that the last FFN makes, how many of its units do (`1 / Σ p²` over the units' shares, which may be negative, by their squares),
/// and the cosine of what the units do for the one and for the other, without their signs.
pub(super) fn held(weights: &[f32], shape: Shape, means: &Means, parts: &Parts) -> Value {
    let Shape { width, ffn, layers, .. } = shape;
    let rows: Vec<Vec<f64>> = weights[..P * width]
        .chunks(width)
        .map(|row| rms_norm(&row.iter().map(|&value| f64::from(value)).collect::<Vec<_>>(), ROW_EPS))
        .collect();
    let down = &weights[shape.down(layers - 1)..][..width * ffn];
    let clock = |x: usize, c: usize, q: usize| parts.shape[(q + 2 * P - x - c) % P];
    // By `x`: of either part, the inner products with each write and with each unit of the last FFN.
    let sums = over_values(|x| {
        let mut writers = [vec![0.0; 2 * layers + 1], vec![0.0; 2 * layers + 1]];
        let mut units = [vec![0.0; ffn], vec![0.0; ffn]];
        for c in 0..P {
            let pair = x * P + c;
            let fields: [Vec<f64>; 2] = [
                (0..P).map(|q| f64::from(parts.table[pair * P + q])).collect(),
                (0..P).map(|q| clock(x, c, q)).collect(),
            ];
            let state = |at: usize| &means.streams[at][pair * width..][..width];
            let active: Vec<f64> =
                means.units[layers - 1][pair * ffn..][..ffn].iter().map(|&unit| f64::from(unit)).collect();
            let write = times(down, &active);
            let norm = (write.iter().map(|value| value * value).sum::<f64>() / width as f64 + ROW_EPS).sqrt();
            for part in 0..2 {
                // The part's direction in the stream.
                let mut toward = vec![0.0; width];
                for (row, value) in rows.iter().zip(&fields[part]) {
                    toward.iter_mut().zip(row).for_each(|(sum, one)| *sum += value * one);
                }
                for at in 0..=2 * layers {
                    let written = |channel: usize| {
                        f64::from(state(at)[channel]) - if at > 0 { f64::from(state(at - 1)[channel]) } else { 0.0 }
                    };
                    writers[part][at] +=
                        toward.iter().enumerate().map(|(channel, one)| one * written(channel)).sum::<f64>();
                }
                for (unit, sum) in units[part].iter_mut().enumerate() {
                    let along: f64 =
                        (0..width).map(|channel| toward[channel] * f64::from(down[channel * ffn + unit])).sum();
                    *sum += shape.gamma() / norm * active[unit] * along;
                }
            }
        }
        (writers, units)
    });
    let squares = [
        parts.table.iter().map(|&value| f64::from(value).powi(2)).sum::<f64>(),
        parts.shape.iter().map(|value| value * value).sum::<f64>() * (P * P) as f64,
    ];
    let total = |part: usize, of: &dyn Fn(&([Vec<f64>; 2], [Vec<f64>; 2])) -> Vec<f64>| -> Vec<f64> {
        let mut out: Vec<f64> = Vec::new();
        for one in sums.iter().map(of) {
            out.resize(one.len(), 0.0);
            out.iter_mut().zip(one).for_each(|(sum, value)| *sum += value / squares[part].max(f64::MIN_POSITIVE));
        }
        out
    };
    let units = [0, 1].map(|part| total(part, &|one| one.1[part].clone()));
    let one = |part: usize| {
        let absolute: Vec<f64> = units[part].iter().map(|value| value.abs()).collect();
        json!({"writers": total(part, &|one| one.0[part].clone()), "lastFfn": units[part].iter().sum::<f64>(), "units": participation(&absolute)})
    };
    let inner = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| (a * b).abs()).sum::<f64>();
    let shared = inner(&units[0], &units[1])
        / (inner(&units[0], &units[0]) * inner(&units[1], &units[1])).sqrt().max(f64::MIN_POSITIVE);
    json!({"table": one(0), "clock": one(1), "shared": shared, "tunedUnits": tuned(&means.units[layers - 1], ffn)})
}

/// How many units have more than 10%, 25% and 50% of their variance over the pairs at one frequency, `x` and `c` each at it or at 0.
fn tuned(units: &[f32], ffn: usize) -> [usize; 3] {
    let powers = of_pairs(units, ffn);
    let folded = |frequency: usize| frequency.min(P - frequency);
    let mut counts = [0; 3];
    for unit in 0..ffn {
        let (mut by_frequency, mut total) = ([0.0f64; P / 2 + 1], 0.0f64);
        for at in 1..P * P {
            let (j, k, power) = (folded(at / P), folded(at % P), f64::from(powers[at * ffn + unit]));
            total += power;
            if j == 0 || k == 0 || j == k {
                by_frequency[j.max(k)] += power;
            }
        }
        let most = by_frequency.iter().copied().fold(0.0, f64::max) / total.max(f64::MIN_POSITIVE);
        for (count, least) in counts.iter_mut().zip([0.1, 0.25, 0.5]) {
            *count += usize::from(most > least);
        }
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::initial;
    use crate::why::table_ripening::forward::Network;

    /// The writes make all of either part, and the units make what the last FFN writes.
    #[test]
    fn the_writes_add_up_to_the_parts() {
        let shape = Shape::new(128, 4, 128, 2);
        let weights = initial(7, shape);
        // One denominator, so that the mean of the last write is the write of the mean units.
        let means = Network::new(&weights, shape).means(96);
        let parts = Parts::new(&means.scores);
        let held = held(&weights, shape, &means, &parts);
        for part in ["table", "clock"] {
            let writers: Vec<f64> =
                held[part]["writers"].as_array().unwrap().iter().map(|one| one.as_f64().unwrap()).collect();
            assert!((writers.iter().sum::<f64>() - 1.0).abs() < 0.02, "{part}: {writers:?}");
            assert!((writers[4] - held[part]["lastFfn"].as_f64().unwrap()).abs() < 0.02, "{part}: {held}");
        }
    }
}
