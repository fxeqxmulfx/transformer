//! Can training labels and the spectra of unlabeled predictions rule
//! out a held-out error? Compute the bound before looking at held labels.
mod fixed;
mod nuclear;
mod pattern;
#[cfg(test)]
mod tests;

use super::{P, PAIRS, Profile, WIDTH};
use crate::Outcome;
use crate::data::{BATCH, Row};
use crate::model::{Model, Q, VersionTwo};
use fixed::{Mass, SCALE, quantize};
use nuclear::character_bounds;
use pattern::Pattern;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

fn predictions(model: &Model, weights: &[f64]) -> Outcome<Vec<Mass>> {
    let mut version = VersionTwo::new(model, weights.len());
    version.prepare(weights, WIDTH);
    let mut scratch = model.scratch();
    let mut inputs: Vec<Row> = (0..P * P).map(|index| [(index / P) as u32, (index % P) as u32, 0]).collect();
    inputs.resize((P * P).next_multiple_of(4), [0; 3]);
    let mut probabilities = Vec::with_capacity(P * P);
    for rows in inputs.chunks(BATCH) {
        version.forward(model, rows, &mut scratch);
        for logits in scratch.z.as_chunks::<Q>().0.iter().take(rows.len()) {
            if probabilities.len() == P * P {
                break;
            }
            let mut output = [0.0; Q];
            Model::probabilities(logits, &mut output);
            let values = std::array::from_fn(|index| output[index]);
            probabilities.push(quantize(&values, &logits[..P])?);
        }
    }
    Ok(probabilities)
}

struct Estimate {
    pattern: Pattern,
    frequencies: [u128; PAIRS],
    character_error: u128,
    nuclear: u128,
    interaction: u128,
    upper: u128,
}

fn estimate(training: &[Row], probabilities: &[Mass]) -> Outcome<Estimate> {
    if probabilities.len() != P * P
        || probabilities.iter().any(|row| row.iter().any(|&amount| amount > SCALE) || row.iter().sum::<u128>() != SCALE)
    {
        return Err("expected one normalized probability vector per input".into());
    }
    let pattern = Pattern::measure(training, probabilities)?;
    let (frequencies, character_error) = character_bounds(probabilities)?;
    let nuclear = (P as u128 * SCALE + 2 * frequencies.iter().sum::<u128>()).div_ceil(P as u128)
        + (P * P) as u128 * character_error;
    let interaction = pattern.interaction(nuclear)?;
    let upper = pattern.bound(interaction);
    Ok(Estimate { pattern, frequencies, character_error, nuclear, interaction, upper })
}

/// Display only. The comparison with one half stays in integer units.
fn decimal(value: u128) -> f64 {
    value as f64 / SCALE as f64
}

pub(super) const HEADER: &str = concat!(
    "seed,epoch,left_minimum,right_minimum,training_mean,training_maximum,left_error,right_error,",
    "weighted_error,balance,mixing,nuclear_upper,interaction_upper,uniform_upper,strict,held_maximum,",
    "character_error_units,uniform_upper_units,denominator"
);

pub(super) fn report(directory: &Path, seed: u32, epoch: usize, details: bool) -> Outcome {
    let run = super::scores::load_run(directory, seed, epoch)?;
    let probabilities = predictions(&run.model, &run.w)?;
    let Estimate { pattern, frequencies, character_error, nuclear, interaction, upper } =
        estimate(&run.train, &probabilities)?;
    let strict = upper < SCALE / 2;
    // The held-out answers enter only this independent check of the estimate.
    let held_maximum = run
        .heldout
        .iter()
        .map(|&[left, right, answer]| SCALE - probabilities[left as usize * P + right as usize][answer as usize])
        .max()
        .unwrap();
    if held_maximum.max(pattern.training_maximum) > upper {
        return Err("wrong mass exceeds the uniform completion estimate".into());
    }
    if details {
        let mut output = BufWriter::new(File::create(directory.join(format!("character-norms-{epoch}.csv")))?);
        writeln!(output, "frequency,nuclear_upper_units,denominator")?;
        writeln!(output, "0,{},{SCALE}", P as u128 * SCALE)?;
        for (index, upper) in frequencies.iter().enumerate() {
            writeln!(output, "{},{upper},{SCALE}", index + 1)?;
        }
        output.flush()?;
    }
    let Pattern {
        left_minimum,
        right_minimum,
        training_mean,
        training_maximum,
        left_error,
        right_error,
        weighted_error,
        balance,
        mixing,
    } = pattern;
    println!(
        "{seed},{epoch},{left_minimum},{right_minimum},{},{},{},{},{},{},{},{},{},{},{strict},{},{character_error},{upper},{SCALE}",
        decimal(training_mean),
        decimal(training_maximum),
        decimal(left_error),
        decimal(right_error),
        decimal(weighted_error),
        decimal(balance),
        decimal(mixing),
        decimal(nuclear),
        decimal(interaction),
        decimal(upper),
        decimal(held_maximum),
    );
    Ok(())
}
