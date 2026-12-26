//! What the table of the pairs is made of, how it changes from one saved model to the next, and what the units and the stream
//! at `c` hold beside it.

use super::decode::Decoded;
use super::forward::{Means, Network};
use super::holders::held;
use super::waves::{
    CELLS, Waves, along, by_characters, cosine, folded, moved_alike, of_pairs, of_table, participation, rank,
    root_mean_square,
};
use crate::Result;
use crate::analysis::{hidden_of, logs, shape_of};
use crate::data::Divide;
use crate::drift::saved;
use crate::model::P;
use crate::spectral::ORDER;
use serde_json::{Value, json};
use std::f64::consts::TAU;
use std::io::Write;
use std::path::Path;

/// Frequencies of the clock that count as its own: the strongest of its shape.
pub(super) const KEYS: usize = 5;

/// The scores of a model as functions of `x`, `c` and the candidate alone.
pub(super) struct Parts {
    /// The table of the pairs, by `x`, `c` and `q`: the part `pairs` of `spectral.rs`.
    pub(super) table: Vec<f32>,
    /// The clock by `q − x − c`, without the spike at the answer that any right model has.
    pub(super) shape: Vec<f64>,
    pub(super) spike: f64,
    /// The mean square of the other functions of `x`, `c` and `q`.
    pub(super) simple: f64,
}

impl Parts {
    /// Of the mean scores by `x`, `c` and `q`, less their mean over `q`.
    pub(super) fn new(scores: &[f32]) -> Self {
        let mut clock = vec![0.0; P];
        for (at, &score) in scores.iter().enumerate() {
            clock[(at % P + 2 * P - at / (P * P) - at / P % P) % P] += f64::from(score) / (P * P) as f64;
        }
        let spike = clock[0];
        let square = scores.iter().map(|&score| f64::from(score).powi(2)).sum::<f64>() / CELLS as f64;
        let of_clock = clock.iter().map(|value| value * value).sum::<f64>() / P as f64;
        let table = Waves::of(scores).scaled(|j, k, l| f64::from(u8::from(of_table(j, k, l)))).field();
        let simple = square - of_clock - root_mean_square(&table).powi(2);
        let shape = clock
            .iter()
            .enumerate()
            .map(|(at, value)| if at == 0 { 0.0 } else { value + spike / ORDER as f64 })
            .collect();
        Parts { table, shape, spike, simple }
    }

    /// The share of each frequency 0 to 48 of the shape's power.
    pub(super) fn clock_powers(&self) -> Vec<f64> {
        let power = |frequency: usize| {
            let (mut real, mut imaginary) = (0.0, 0.0);
            for (distance, value) in self.shape.iter().enumerate() {
                let (sine, cosine) = (TAU * (frequency * distance % P) as f64 / P as f64).sin_cos();
                (real, imaginary) = (real + value * cosine, imaginary + value * sine);
            }
            real * real + imaginary * imaginary
        };
        let powers: Vec<f64> =
            (0..=P / 2).map(|frequency| if frequency == 0 { 0.0 } else { power(frequency) }).collect();
        let total: f64 = powers.iter().sum::<f64>().max(f64::MIN_POSITIVE);
        powers.iter().map(|power| power / total).collect()
    }

    /// The root mean square of the shape over the candidates.
    pub(super) fn shape_size(&self) -> f64 {
        (self.shape.iter().map(|value| value * value).sum::<f64>() / P as f64).sqrt()
    }
}

/// The strongest [`KEYS`] frequencies, the strongest first.
pub(super) fn strongest(powers: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..powers.len()).collect();
    order.sort_by(|&one, &other| powers[other].total_cmp(&powers[one]));
    order.truncate(KEYS);
    order
}

/// Which pairs `(x, c)` the run that wrote `dir` trains on.
pub(super) fn trained_pairs(dir: &Path) -> Result<Vec<bool>> {
    let mut seen = vec![false; P * P];
    let data = Divide::hiding(shape_of(dir)?.1, hidden_of(dir)?);
    data.seen.iter().for_each(|&[_, _, c, q]| seen[(q as usize + P - c as usize) % P * P + c as usize] = true);
    Ok(seen)
}

/// The shares of the power by how many of the frequencies along `x`, `c` and `q` are among `keys`, 0 to 3.
pub(super) fn by_keys(powers: &[f64], keys: &[usize]) -> [f64; 4] {
    let own: Vec<bool> = (0..P).map(|frequency| keys.contains(&folded(frequency))).collect();
    let mut shares = [0.0; 4];
    for (at, power) in powers.iter().enumerate() {
        shares[[at / (P * P), at / P % P, at % P].into_iter().filter(|&frequency| own[frequency]).count()] += power;
    }
    let total: f64 = shares.iter().sum::<f64>().max(f64::MIN_POSITIVE);
    shares.map(|share| share / total)
}

/// The mean and the deviation of the table at the answer over the pairs `chosen`.
fn lift(table: &[f32], chosen: impl Fn(usize) -> bool) -> (f64, f64) {
    let lifts: Vec<f64> = (0..P * P)
        .filter(|&pair| chosen(pair))
        .map(|pair| f64::from(table[pair * P + (pair / P + pair % P) % P]))
        .collect();
    let count = lifts.len().max(1) as f64;
    let mean = lifts.iter().sum::<f64>() / count;
    (mean, (lifts.iter().map(|lift| (lift - mean).powi(2)).sum::<f64>() / count).sqrt())
}

/// The root mean square of the table over the pairs `chosen`.
fn size_on(table: &[f32], chosen: impl Fn(usize) -> bool) -> f64 {
    let rows: Vec<f32> =
        (0..P * P).filter(|&pair| chosen(pair)).flat_map(|pair| table[pair * P..][..P].to_vec()).collect();
    root_mean_square(&rows)
}

/// What functions of `x` and `c`, `channels` side by side, are made of, as shares of their variance over the pairs: functions of `x` alone,
/// of `c` alone, of `x + c`, of `x − c`, and the rest, with both frequencies among `keys`, one or none. Of those of `x` alone and
/// of `c` alone also the share at `keys`; and `tuned`, the mean over the channels, each by its variance, of the largest share that one frequency
/// has of a channel, `x` and `c` each at it or at 0.
pub(super) fn made_of(values: &[f32], channels: usize, keys: &[usize]) -> Value {
    let powers = of_pairs(values, channels);
    let mut classes = [0.0f64; 7];
    let mut at_keys = [0.0f64; 2];
    let mut tuned = 0.0;
    let own = |frequency: usize| keys.contains(&folded(frequency));
    let mut by_frequency = vec![0.0f64; (P / 2 + 1) * channels];
    let mut of_channels = vec![0.0f64; channels];
    for (at, row) in powers.chunks(channels).enumerate().skip(1) {
        let (j, k) = (at / P, at % P);
        let sum: f64 = row.iter().map(|&power| f64::from(power)).sum();
        let class = match (j, k) {
            (_, 0) => 0,
            (0, _) => 1,
            _ if j == k => 2,
            _ if j + k == P => 3,
            _ => 6 - usize::from(own(j)) - usize::from(own(k)),
        };
        classes[class] += sum;
        if class < 2 && own(j + k) {
            at_keys[class] += sum;
        }
        of_channels.iter_mut().zip(row).for_each(|(sum, &power)| *sum += f64::from(power));
        if j == 0 || k == 0 || folded(j) == folded(k) {
            let frequency = folded(j).max(folded(k));
            by_frequency[frequency * channels..][..channels]
                .iter_mut()
                .zip(row)
                .for_each(|(sum, &power)| *sum += f64::from(power));
        }
    }
    let total: f64 = of_channels.iter().sum::<f64>().max(f64::MIN_POSITIVE);
    for channel in 0..channels {
        tuned += (1..=P / 2).map(|frequency| by_frequency[frequency * channels + channel]).fold(0.0, f64::max);
    }
    let share = |value: f64| value / total;
    json!({"variance": total / (P * P * channels) as f64, "x": share(classes[0]), "c": share(classes[1]), "sum": share(classes[2]),
        "difference": share(classes[3]), "both": share(classes[4]), "one": share(classes[5]), "none": share(classes[6]),
        "xAtKeys": at_keys[0] / classes[0].max(f64::MIN_POSITIVE), "cAtKeys": at_keys[1] / classes[1].max(f64::MIN_POSITIVE),
        "tuned": share(tuned)})
}

/// The means of the model saved in `dir` at `update`.
pub(super) fn means_of(dir: &Path, update: usize, step: usize) -> Result<(Means, usize)> {
    let shape = shape_of(dir)?.0;
    Ok((Network::new(&saved(dir, shape, update)?, shape).means(step), shape.layers))
}

/// `why table-ripening read`: one line for each update.
pub(super) fn read(dir: &Path, step: usize, updates: &[usize], out: &Path) -> Result<()> {
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(out)?;
    let (log, seen) = (logs(), trained_pairs(dir)?);
    let mut before: Option<Vec<f32>> = None;
    let shape = shape_of(dir)?.0;
    for &update in updates {
        let weights = saved(dir, shape, update)?;
        let means = Network::new(&weights, shape).means(step);
        let parts = Parts::new(&means.scores);
        let table = &parts.table;
        let powers = Waves::of(table).powers();
        let (axes, clock) = (along(&powers), parts.clock_powers());
        let keys = strongest(&clock);
        let characters = by_characters(table, &log);
        let own = |shares: &[f64]| keys.iter().map(|&key| shares[key]).sum::<f64>();
        // 1 if the power along the axis does not know the clock's frequencies.
        let overlap = |shares: &[f64]| shares.iter().zip(&clock).map(|(a, b)| a * b).sum::<f64>() * (P / 2) as f64;
        let of_axes = |of: &dyn Fn(&[f64]) -> Value| -> Value {
            ["x", "c", "q"].iter().zip(&axes).map(|(name, shares)| (name.to_string(), of(shares))).collect()
        };
        let ranks: Value = ["x", "c", "q"]
            .iter()
            .enumerate()
            .map(|(axis, name)| (name.to_string(), json!(rank(table, axis))))
            .collect();
        let of_characters: f64 = strongest(&characters).iter().map(|&one| characters[one]).sum();
        let units: Vec<Value> = means.units.iter().map(|units| made_of(units, shape.ffn, &keys)).collect();
        let streams: Vec<Value> = means.streams.iter().map(|stream| made_of(stream, shape.width, &keys)).collect();
        let decoded: Vec<Value> =
            means.streams.iter().map(|stream| Decoded::of(stream, shape.width, &log).line(&keys)).collect();
        let (table_size, shape_size) = (root_mean_square(table), parts.shape_size());
        let right = |trained: bool| {
            let of: Vec<f64> =
                (0..P * P).filter(|&pair| seen[pair] == trained).map(|pair| f64::from(means.right[pair])).collect();
            of.iter().sum::<f64>() / of.len().max(1) as f64
        };
        let line = json!({
            "run": dir.file_name().and_then(|name| name.to_str()),
            "update": update,
            "table": table_size,
            "shape": shape_size,
            "spike": parts.spike,
            "simple": parts.simple.max(0.0).sqrt(),
            "all": means.square.sqrt(),
            "share": shape_size.powi(2) / (shape_size.powi(2) + table_size.powi(2)),
            "rightSeen": right(true),
            "rightHidden": right(false),
            "keys": keys,
            "keysOfClock": own(&clock),
            "keysOf": of_axes(&|shares| json!(own(shares))),
            "overlap": of_axes(&|shares| json!(overlap(shares))),
            "frequencies": of_axes(&|shares| json!(participation(shares))),
            "strongest": of_axes(&|shares| json!(strongest(shares))),
            "characters": participation(&characters),
            "strongestCharacters": strongest(&characters),
            "ofStrongestCharacters": of_characters,
            "characterPowers": characters,
            "rank": ranks,
            "movedAlike": moved_alike(&powers),
            "byKeys": by_keys(&powers, &keys),
            "liftSeen": lift(table, |pair| seen[pair]),
            "liftHidden": lift(table, |pair| !seen[pair]),
            "sizeSeen": size_on(table, |pair| seen[pair]),
            "sizeHidden": size_on(table, |pair| !seen[pair]),
            "withBefore": before.as_ref().map(|before| cosine(before, table)),
            "units": units,
            "streams": streams,
            "decoded": decoded,
            "held": held(&weights, shape, &means, &parts),
        });
        println!(
            "{update:6}  table {table_size:.3}  shape {shape_size:.3}  keys {keys:?} {:.2}  of table {}",
            own(&clock),
            line["keysOf"]
        );
        writeln!(file, "{line}")?;
        before = Some(parts.table);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wave(step: usize) -> f64 {
        (TAU * (step % P) as f64 / P as f64).cos()
    }

    /// A clock of two waves over the wrong candidates and a spike come apart, and a product of three waves is a table.
    #[test]
    fn the_parts_of_a_known_function() {
        let score = |x: usize, c: usize, q: usize| {
            let distance = q + 2 * P - x - c;
            let clock = 2.0 * wave(5 * distance) + wave(11 * distance);
            let spike = if distance % P == 0 { 3.0 } else { -3.0 / ORDER as f64 };
            clock + spike + 4.0 * wave(5 * x + 11 * c + 20 * q) + 2.0 * wave(3 * x + 4 * q)
        };
        let scores: Vec<f32> = (0..CELLS).map(|at| score(at / (P * P), at / P % P, at % P) as f32).collect();
        let parts = Parts::new(&scores);
        assert!((root_mean_square(&parts.table) - 8f64.sqrt()).abs() < 1e-4);
        assert!((f64::from(parts.table[P * P + 2 * P + 3]) - 4.0 * wave(5 + 22 + 60)).abs() < 1e-4);
        // The spike takes the whole value at the answer, 6, so the shape is what is left with 0 there.
        assert!((parts.spike - 6.0).abs() < 1e-4 && parts.shape[0].abs() < 1e-9);
        assert!((parts.simple - 2.0).abs() < 1e-3);
        let clock = parts.clock_powers();
        assert_eq!(strongest(&clock)[..2], [5, 11]);
        let shares = by_keys(&Waves::of(&parts.table).powers(), &[5, 11, 1, 2, 3]);
        assert!((shares[2] - 1.0).abs() < 1e-6, "{shares:?}");
        let (mean, deviation) = lift(&parts.table, |_| true);
        assert!(mean.abs() < 1e-6 && (deviation - 8f64.sqrt()).abs() < 1e-4);
    }

    /// The parts are those of `spectral.rs`.
    #[test]
    fn the_parts_are_those_of_the_spectrum() {
        let inverse = crate::data::inverses();
        let scores: Vec<f32> = crate::data::Random(9)
            .normals(CELLS, 1.0)
            .chunks(P)
            .flat_map(|row| {
                let middle = row.iter().sum::<f32>() / P as f32;
                row.iter().map(move |value| value - middle).collect::<Vec<_>>()
            })
            .collect();
        let of_triples: Vec<f32> = (0..crate::spectral::TRIPLES * P)
            .map(|at| {
                let (a, b, c, q) = (at / (ORDER * P * P), at / (P * P) % ORDER + 1, at / P % P, at % P);
                scores[(a * inverse[b] as usize % P * P + c) * P + q]
            })
            .collect();
        let (parts, spectrum) = (Parts::new(&scores), crate::spectral::Spectrum::new(&of_triples, &inverse));
        for at in (0..CELLS).step_by(1013) {
            let (x, c, q) = (at / (P * P), at / P % P, at % P);
            let part = spectrum.parts([x, 1, c, x], q, 0.0)[crate::spectral::TABLE];
            assert!((part - f64::from(parts.table[at])).abs() < 1e-4, "{at}: {part} {}", parts.table[at]);
        }
        assert!((0..P).all(|distance| distance == 0 || {
            let lone = parts.shape[distance] - parts.spike / ORDER as f64;
            (lone - spectrum.clock[distance]).abs() < 1e-6
        }));
    }

    /// One channel of one frequency in `x` and in `x + c`, another of two in `x` and `c`.
    #[test]
    fn channels_are_made_of_what_they_were_made_of() {
        let values: Vec<f32> = (0..P * P)
            .flat_map(|pair| {
                let (x, c) = (pair / P, pair % P);
                [(wave(5 * x) + wave(5 * (x + c))) as f32, wave(7 * x + 5 * c) as f32]
            })
            .collect();
        let made = made_of(&values, 2, &[5, 1, 2, 3, 4]);
        let close =
            |name: &str, want: f64| assert!((made[name].as_f64().unwrap() - want).abs() < 1e-3, "{name}: {made}");
        for (name, want) in [
            ("variance", 0.75),
            ("x", 1.0 / 3.0),
            ("sum", 1.0 / 3.0),
            ("one", 1.0 / 3.0),
            ("both", 0.0),
            ("xAtKeys", 1.0),
        ] {
            close(name, want);
        }
        close("tuned", 2.0 / 3.0);
    }
}
