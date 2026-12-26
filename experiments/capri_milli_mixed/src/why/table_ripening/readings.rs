//! What the table of the pairs is made of, and how it changes from one saved model to the next.

use super::waves::{CELLS, Waves, along, by_characters, cosine, folded, participation, rank, root_mean_square};
use crate::Result;
use crate::analysis::logs;
use crate::drift::{Readings, Training, saved};
use crate::model::P;
use crate::spectral::{CLOCK, ORDER, Spectrum, TABLE, over_values};
use serde_json::{Value, json};
use std::f64::consts::TAU;
use std::io::Write;
use std::path::Path;

/// Frequencies of the clock that count as its own: the strongest of its shape.
pub(super) const KEYS: usize = 5;

/// The scores of a model as functions of `x`, `c` and the candidate alone.
pub(super) struct Parts {
    /// The table of the pairs, by `x`, `c` and `q`.
    pub(super) table: Vec<f32>,
    /// The clock by `q − x − c`, without the spike at the answer that any right model has.
    pub(super) shape: Vec<f64>,
    pub(super) spike: f64,
}

impl Parts {
    pub(super) fn new(spectrum: &Spectrum) -> Self {
        let by_quotient = over_values(|x| {
            (0..P * P).map(|at| spectrum.parts([x, 1, at / P, x], at % P, 0.0)[TABLE] as f32).collect::<Vec<_>>()
        });
        let spike = spectrum.parts([0, 1, 0, 0], 0, 0.0)[CLOCK];
        let of = |distance: usize| {
            let lone = if distance == 0 { spike } else { -spike / ORDER as f64 };
            spectrum.parts([0, 1, 0, 0], distance, 0.0)[CLOCK] - lone
        };
        Parts { table: by_quotient.concat(), shape: (0..P).map(of).collect(), spike }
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
        let powers: Vec<f64> = (0..=P / 2).map(|frequency| if frequency == 0 { 0.0 } else { power(frequency) }).collect();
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

/// Which pairs `(x, c)` are trained on.
pub(super) fn trained_pairs(with: &Training) -> Vec<bool> {
    let mut seen = vec![false; P * P];
    with.trained.iter().for_each(|&[_, _, c, q]| seen[(q as usize + P - c as usize) % P * P + c as usize] = true);
    seen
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
    let rows: Vec<f32> = (0..P * P).filter(|&pair| chosen(pair)).flat_map(|pair| table[pair * P..][..P].to_vec()).collect();
    root_mean_square(&rows)
}

/// `why table-ripening read`: one line for each update.
pub(super) fn read(on: &Readings, with: &Training, updates: &[usize], out: &Path) -> Result<()> {
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(out)?;
    let (log, seen) = (logs(), trained_pairs(with));
    let mut before: Option<Vec<f32>> = None;
    for &update in updates {
        let parts = Parts::new(&on.spectrum(&saved(on.dir, on.shape, update)?)?.1);
        let table = &parts.table;
        assert_eq!(table.len(), CELLS);
        let powers = Waves::of(table).powers();
        let (axes, clock) = (along(&powers), parts.clock_powers());
        let keys = strongest(&clock);
        let characters = by_characters(table, &log);
        let own = |shares: &[f64]| keys.iter().map(|&key| shares[key]).sum::<f64>();
        // 1 if the power along the axis does not know the clock's frequencies.
        let overlap = |shares: &[f64]| shares.iter().zip(&clock).map(|(a, b)| a * b).sum::<f64>() * (P / 2) as f64;
        let of_axes = |of: &dyn Fn(&[f64]) -> f64| -> Value {
            ["x", "c", "q"].iter().zip(&axes).map(|(name, shares)| (name.to_string(), json!(of(shares)))).collect()
        };
        let strongest_of: Value = ["x", "c", "q"].iter().zip(&axes).map(|(name, shares)| (name.to_string(), json!(strongest(shares)))).collect();
        let of_characters: f64 = strongest(&characters).iter().map(|&one| characters[one]).sum();
        let ranks: Value = ["x", "c", "q"].iter().enumerate().map(|(axis, name)| (name.to_string(), json!(rank(table, axis)))).collect();
        let (table_size, shape_size) = (root_mean_square(table), parts.shape_size());
        let line = json!({
            "run": on.dir.file_name().and_then(|name| name.to_str()),
            "update": update,
            "table": table_size,
            "shape": shape_size,
            "spike": parts.spike,
            "share": shape_size.powi(2) / (shape_size.powi(2) + table_size.powi(2)),
            "keys": keys,
            "keysOfClock": own(&clock),
            "keysOf": of_axes(&own),
            "overlap": of_axes(&overlap),
            "frequencies": of_axes(&participation),
            "strongest": strongest_of,
            "characters": participation(&characters),
            "strongestCharacters": strongest(&characters),
            "ofStrongestCharacters": of_characters,
            "rank": ranks,
            "byKeys": by_keys(&powers, &keys),
            "liftSeen": lift(table, |pair| seen[pair]),
            "liftHidden": lift(table, |pair| !seen[pair]),
            "sizeSeen": size_on(table, |pair| seen[pair]),
            "sizeHidden": size_on(table, |pair| !seen[pair]),
            "withBefore": before.as_ref().map(|before| cosine(before, table)),
        });
        println!("{update:6}  table {table_size:.3}  shape {shape_size:.3}  keys {keys:?} {:.2}  of table {}", own(&clock), line["keysOf"]);
        writeln!(file, "{line}")?;
        before = Some(parts.table);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A clock of two waves over the wrong candidates and a spike come apart, and a product of three waves is a table.
    #[test]
    fn the_parts_of_a_known_function() {
        let inverse = crate::data::inverses();
        let wave = |step: usize| (TAU * (step % P) as f64 / P as f64).cos();
        let score = |x: usize, c: usize, q: usize| {
            let distance = q + 2 * P - x - c;
            let clock = 2.0 * wave(5 * distance) + wave(11 * distance);
            let spike = if distance % P == 0 { 3.0 } else { -3.0 / ORDER as f64 };
            clock + spike + 4.0 * wave(5 * x + 11 * c + 20 * q)
        };
        let scores: Vec<f32> = (0..crate::spectral::TRIPLES * P)
            .map(|at| {
                let (a, b, c, q) = (at / (ORDER * P * P), at / (P * P) % ORDER + 1, at / P % P, at % P);
                score(a * inverse[b] as usize % P, c, q) as f32
            })
            .collect();
        let parts = Parts::new(&Spectrum::new(&scores, &inverse));
        assert!((root_mean_square(&parts.table) - 8f64.sqrt()).abs() < 1e-4);
        assert!((f64::from(parts.table[P * P + 2 * P + 3]) - 4.0 * wave(5 + 22 + 60)).abs() < 1e-4);
        // The spike takes the whole value at the answer, 6, so the shape is what is left with 0 there.
        assert!((parts.spike - 6.0).abs() < 1e-4 && parts.shape[0].abs() < 1e-9);
        let clock = parts.clock_powers();
        assert_eq!(strongest(&clock)[..2], [5, 11]);
        let shares = by_keys(&Waves::of(&parts.table).powers(), &[5, 11, 1, 2, 3]);
        assert!((shares[2] - 1.0).abs() < 1e-6, "{shares:?}");
        let (mean, deviation) = lift(&parts.table, |_| true);
        assert!(mean.abs() < 1e-6 && (deviation - 8f64.sqrt()).abs() < 1e-4);
    }
}
