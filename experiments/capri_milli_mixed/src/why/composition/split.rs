//! Independent holdouts, coupled across tasks in (name, denominator, shift) order.

use crate::Result;
use crate::data::{HALF, Random, Row};
use crate::model::P as MODULUS;
use std::f64::consts::TAU;

const ORDER: usize = MODULUS - 1;
const HIDDEN: usize = 5;
pub type Names = [usize; MODULUS];

fn logarithms() -> Names {
    let mut names = [0; MODULUS];
    let mut number = 1;
    for name in 1..=ORDER {
        names[number] = name;
        number = number * 5 % MODULUS;
    }
    names
}

/// Shuffle within a prefix of one random ordering of the nonzero labels.
pub fn naming(seed: u64, task: &str) -> Result<Names> {
    if matches!(task, "original" | "squares" | "mixed" | "character" | "permuted") {
        return Ok(std::array::from_fn(|number| number));
    }
    let size: usize = task.strip_prefix("shuffle-").ok_or("expected original or shuffle-COUNT")?.parse()?;
    if size > ORDER {
        return Err("at most 96 nonzero names".into());
    }
    let mut random = Random(seed ^ 0x6e616d6573000001);
    let mut order: Vec<_> = (1..MODULUS).collect();
    random.shuffle(&mut order);
    let mut targets = order[..size].to_vec();
    random.shuffle(&mut targets);
    let mut permutation: Names = std::array::from_fn(|number| number);
    for (&source, target) in order.iter().zip(targets) {
        permutation[source] = target;
    }
    Ok(logarithms().map(|name| permutation[name]))
}

/// Squared moduli of all 96 character coefficients for one complex additive wave.
fn powers(names: &Names, frequency: usize) -> [f64; ORDER] {
    let logarithms = logarithms();
    std::array::from_fn(|character| {
        let mut real = 0.0;
        let mut imaginary = 0.0;
        for number in 1..MODULUS {
            let wave = (frequency * names[number] % MODULUS) as f64 / MODULUS as f64;
            let character_phase = (character * (logarithms[number] - 1) % ORDER) as f64 / ORDER as f64;
            let (sine, cosine) = (TAU * (wave - character_phase)).sin_cos();
            real += cosine;
            imaginary += sine;
        }
        (real * real + imaginary * imaginary) / (ORDER * ORDER) as f64
    })
}

/// Average over conjugate pairs of waves. The trivial character is included in Parseval's sum.
pub fn geometry(names: &Names) -> [f64; 3] {
    let mut metrics = [0.0; 3];
    for frequency in 1..=ORDER / 2 {
        let power = powers(names, frequency);
        metrics[0] += power.iter().filter(|&&value| value > 0.0).map(|value| -value * value.ln()).sum::<f64>();
        metrics[1] += power.into_iter().fold(0.0, f64::max);
        metrics[2] += power.iter().map(|value| value * value).sum::<f64>();
    }
    metrics.map(|total| total / (ORDER / 2) as f64)
}

pub const LABELS: [&str; 6] = ["training", "ordinary", "division", "addition", "both", "zero"];

pub struct Split {
    pub groups: [Vec<Row>; 6],
}

impl Split {
    pub fn new(seed: u64, names: &Names) -> Result<Self> {
        let mut quotients = [0; MODULUS];
        for (number, &name) in names.iter().enumerate() {
            quotients[name] = number;
        }
        let mut division = Random(seed ^ 0x6469766973696f6e);
        let mut addition = Random(seed ^ 0x6164646974696f6e);
        let mut groups: [Vec<Row>; 6] = std::array::from_fn(|_| Vec::new());
        for (name, quotient) in quotients.into_iter().enumerate() {
            let mut denominators: Vec<_> = (1..MODULUS).collect();
            let mut shifts: Vec<_> = (0..MODULUS).collect();
            division.shuffle(&mut denominators);
            addition.shuffle(&mut shifts);
            for (position, &denominator) in denominators.iter().enumerate() {
                for (index, &shift) in shifts.iter().enumerate() {
                    let group = match (name != 0 && position < HIDDEN, name != 0 && index < HIDDEN) {
                        (false, false) => 0,
                        (true, false) => 2,
                        (false, true) => 3,
                        (true, true) => 4,
                    };
                    let numerator = quotient * denominator % MODULUS;
                    groups[group]
                        .push([numerator, denominator, shift, (name + shift) % MODULUS].map(|value| value as u32));
                }
            }
        }
        let mut random = Random(seed ^ 0x73687566666c6501);
        for group in &mut groups {
            random.shuffle(group);
        }
        for row in groups[0].split_off(HALF) {
            groups[if row[0] == 0 { 5 } else { 1 }].push(row);
        }
        let split = Self { groups };
        split.check_coverage()?;
        Ok(split)
    }

    fn check_coverage(&self) -> Result<()> {
        let mut divisions = [[false; MODULUS]; MODULUS];
        let mut additions = divisions;
        let keys = |[numerator, denominator, shift, answer]: Row| {
            (
                numerator as usize,
                denominator as usize,
                shift as usize,
                (answer as usize + MODULUS - shift as usize) % MODULUS,
            )
        };
        for &row in &self.groups[0] {
            let (numerator, denominator, shift, name) = keys(row);
            divisions[numerator][denominator] = true;
            additions[name][shift] = true;
        }
        for (group, rows) in self.groups.iter().enumerate().skip(1) {
            for &row in rows {
                let (numerator, denominator, shift, name) = keys(row);
                if divisions[numerator][denominator] != matches!(group, 1 | 3 | 5)
                    || additions[name][shift] != matches!(group, 1 | 2 | 5)
                {
                    return Err(format!("unexpected pair coverage in {}", LABELS[group]).into());
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_table_once_with_the_same_targets_in_the_same_order() {
        let original = Split::new(200, &naming(200, "original").unwrap()).unwrap();
        assert_eq!(original.groups[0].len(), HALF);
        assert_eq!(original.groups[2].len(), 44160);
        assert_eq!(original.groups[3].len(), 43680);
        assert_eq!(original.groups[4].len(), 2400);
        let inverse = crate::data::inverses();
        for task in ["original", "shuffle-0", "shuffle-48", "shuffle-96"] {
            let names = naming(200, task).unwrap();
            let split = Split::new(200, &names).unwrap();
            let mut seen = vec![false; 2 * HALF];
            for (rows, reference) in split.groups.iter().zip(&original.groups) {
                assert_eq!(rows.len(), reference.len());
                for (&row, paired) in rows.iter().zip(reference) {
                    assert_eq!(row[1..], paired[1..]);
                    let [numerator, denominator, shift, answer] = row.map(|value| value as usize);
                    let quotient = numerator * inverse[denominator] as usize % MODULUS;
                    assert_eq!(answer, (names[quotient] + shift) % MODULUS);
                    let key = (numerator * ORDER + denominator - 1) * MODULUS + shift;
                    assert!(!std::mem::replace(&mut seen[key], true));
                }
            }
            assert!(seen.into_iter().all(|present| present));
        }
    }

    #[test]
    fn gauss_sums_and_parseval_fix_the_normalization() {
        let original = naming(200, "original").unwrap();
        for frequency in 1..MODULUS {
            let spectrum = powers(&original, frequency);
            assert!((spectrum[0] * 9216.0 - 1.0).abs() < 1e-10);
            assert!(spectrum[1..].iter().all(|value| (value * 9216.0 - 97.0).abs() < 1e-10));
            for task in ["shuffle-0", "shuffle-24", "shuffle-96"] {
                let changed = powers(&naming(201, task).unwrap(), frequency);
                assert!((changed.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            }
        }
        assert!(naming(200, "shuffle-97").is_err());
        assert!(geometry(&logarithms())[0] < geometry(&original)[0]);
    }
}
