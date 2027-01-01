//! Shift-aligned logit energy on the complete nonzero division table.
//! Align every row by its quotient and average it over operand pairs.

mod affine;
mod checkpoint;
mod growth;
mod margin;
mod pressure;
mod tangent;

use crate::Outcome;
use crate::cert::{DEPTH, read_state, weights};
use crate::data::{P, Row, Task, table};
use crate::grid::D;
use crate::model::Model;
pub use affine::Options as AffineOptions;
pub use margin::transport::Options as TransportOptions;
use std::ops::RangeInclusive;

const UNITS: usize = P - 1;
type Aligned = [f64; UNITS];
type RelativeClasses = [[usize; UNITS]; P];

struct Energy {
    mean: Aligned,
    coherent: f64,
    residual: f64,
}

pub enum Growth {
    Radial,
    Initial(u32),
    Affine(AffineOptions),
    Grid { seed: u32, export: bool },
    Margin { seed: u32, witness: usize, validate: bool },
    Transport(TransportOptions),
}

fn aligned_row(row: Row, logits: &[f64], classes: &RelativeClasses, mut record: impl FnMut(usize, f64)) {
    let shift = logits[1..].iter().sum::<f64>() / UNITS as f64;
    for (offset, &c) in classes[row[2] as usize].iter().enumerate() {
        record(offset, logits[c] - shift);
    }
}

fn visit_aligned(
    model: &Model,
    w: &[f64],
    rows: &[Row],
    classes: &RelativeClasses,
    mut record: impl FnMut(usize, f64),
) {
    model.visit_logits(w, rows, &mut model.scratch(), |row, logits| {
        aligned_row(row, logits, classes, &mut record);
        false
    });
}

fn energy(mut mean: Aligned, total: f64, row_count: usize) -> Energy {
    for x in &mut mean {
        *x /= row_count as f64;
    }
    let coherent = mean.iter().map(|x| x * x).sum::<f64>();
    let residual = total / row_count as f64 - coherent;
    Energy { mean, coherent, residual }
}

/// Align class scores by the group operation. Addition includes class zero.
pub fn coherent_fraction(task: Task, rows: &[Row], scores: &[f64]) -> f64 {
    assert_eq!(scores.len(), rows.len() * P);
    let first = usize::from(task == Task::Division);
    let size = P - first;
    let mut sum = [0.0; P];
    let mut total = 0.0;
    let mut count = 0;
    for (row, logits) in rows.iter().zip(scores.as_chunks::<P>().0) {
        let answer = row[2] as usize;
        if answer < first {
            continue;
        }
        let mean = logits[first..].iter().sum::<f64>() / size as f64;
        for (relative, accumulated) in sum.iter_mut().enumerate().skip(first) {
            let class = match task {
                Task::Addition => (answer + relative) % P,
                Task::Division => answer * relative % P,
            };
            let value = logits[class] - mean;
            *accumulated += value;
            total += value * value;
        }
        count += 1;
    }
    assert_eq!(count, size * size);
    let coherent: f64 = sum.iter().map(|value| (value / count as f64).powi(2)).sum();
    coherent / (total / count as f64)
}

fn measure(model: &Model, w: &[f64], rows: &[Row], classes: &RelativeClasses) -> Energy {
    let mut mean = [0.0; UNITS];
    let mut total = 0.0;
    visit_aligned(model, w, rows, classes, |offset, x| {
        mean[offset] += x;
        total += x * x;
    });
    energy(mean, total, rows.len())
}

pub fn run(
    dir: &str,
    steps: RangeInclusive<usize>,
    pressure_seed: Option<u32>,
    damping: bool,
    tangent: bool,
    growth: Option<Growth>,
) -> Outcome {
    if steps.is_empty() {
        return Err("the starting step must precede or equal the ending step".into());
    }
    if damping && pressure_seed.is_none() {
        return Err("the residual damping probe requires pressure=true".into());
    }
    let rows: Vec<_> = table().into_iter().filter(|row| row[0] != 0).collect();
    let classes = std::array::from_fn(|q| std::array::from_fn(|i| q * (i + 1) % P));
    let model = Model::new(D, DEPTH);
    if let Some(growth) = growth {
        if pressure_seed.is_some() || tangent {
            return Err("select either coherent growth, the initialization tangent or AdamW pressure".into());
        }
        return match growth {
            Growth::Radial => growth::radial(dir, steps, &model, &rows, &classes),
            Growth::Initial(seed) => growth::initial(dir, seed, &model, &rows, &classes),
            Growth::Affine(options) => affine::run(dir, steps, &options, &rows, &classes),
            Growth::Grid { seed, export } => checkpoint::run(dir, *steps.end(), seed, &rows, &classes, export),
            Growth::Margin { seed, witness, validate } => {
                margin::run(dir, steps, seed, witness, validate, &rows, &classes)
            }
            Growth::Transport(options) => margin::transport::run(dir, steps, &options, &rows, &classes),
        };
    }
    if tangent {
        if pressure_seed.is_some() {
            return Err("select either the initialization tangent or AdamW pressure".into());
        }
        return tangent::run(dir, steps, &model, &rows, &classes);
    }
    if let Some(seed) = pressure_seed {
        return pressure::run(dir, steps, seed, &model, &rows, &classes, damping);
    }
    let mut previous: Option<Energy> = None;
    println!("step,coherent,residual,fraction,coherent_linear_gain,residual_gain");
    for t in steps {
        let w = weights(&read_state(&format!("{dir}/state_{t}.bin"), t)?);
        let current = measure(&model, &w, &rows, &classes);
        let Energy { coherent, residual, .. } = current;
        let fraction = coherent / (coherent + residual);
        print!("{t},{coherent:.12e},{residual:.12e},{fraction:.12e},");
        if let Some(old) = previous {
            let linear = old.mean.iter().zip(&current.mean).map(|(&a, &b)| 2.0 * a * (b - a)).sum::<f64>();
            println!("{linear:.12e},{:.12e}", residual - old.residual);
        } else {
            println!(",");
        }
        previous = Some(current);
    }
    Ok(())
}
