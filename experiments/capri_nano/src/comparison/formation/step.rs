//! Split the change of a normalized row exactly over a finite GD step.
//! Both contributions use the same two radii, including the new radius.
use super::{Directions, Table, Vector, WIDTH, dot};
use crate::Outcome;
use crate::data::P;
use crate::model::{Q, VersionTwo};
use crate::train::Run;

pub(super) struct Change {
    pub(super) input: Table,
    pub(super) classifier: Table,
    pub(super) effective: Table,
    pub(super) pressure: f64,
    pub(super) loss: f64,
}

pub(super) fn training_step(run: &mut Run, version: &mut VersionTwo, partial: &mut [f64]) -> Outcome<Change> {
    let mut change = Change {
        input: [[0.0; WIDTH]; P],
        classifier: [[0.0; WIDTH]; P],
        effective: [[0.0; WIDTH]; P],
        pressure: 0.0,
        loss: 0.0,
    };
    let mut input = [[0.0; WIDTH]; P];
    let mut classifier = [[0.0; WIDTH]; P];
    let scale = (run.train.len() as f64).recip();
    change.loss = run.step_full_batch(partial, |model, weights, rows, scratch, output| {
        let loss = version.gradient(model, weights, rows, scratch, output);
        let effective =
            version.table_gradients(model, rows, scratch, input.as_flattened_mut(), classifier.as_flattened_mut());
        for (index, &slope) in effective.iter().enumerate() {
            change.input.as_flattened_mut()[index] += input.as_flattened()[index];
            change.classifier.as_flattened_mut()[index] += classifier.as_flattened()[index];
            change.effective.as_flattened_mut()[index] += slope;
        }
        change.pressure -=
            scratch.z[..Q * rows.len()].iter().zip(&scratch.r).map(|(score, slope)| score * slope).sum::<f64>();
        Ok(loss)
    })?;
    for table in [&mut change.input, &mut change.classifier, &mut change.effective] {
        for value in table.as_flattened_mut() {
            *value *= scale;
        }
    }
    change.pressure *= scale;
    for ((first, second), gradient) in
        change.input.as_flattened().iter().zip(change.classifier.as_flattened()).zip(&run.g)
    {
        if (first + second - gradient).abs() > 1e-11 * (1.0 + gradient.abs()) {
            return Err("the two table gradients do not reconstruct the tied update".into());
        }
    }
    Ok(change)
}

pub(super) fn displacements(
    start: &Directions,
    finish: &Directions,
    rate: f64,
    change: &Change,
) -> Outcome<(Table, Table)> {
    let mut input = [[0.0; WIDTH]; P];
    let mut classifier = [[0.0; WIDTH]; P];
    for token in 0..P {
        let first = start.radii[token];
        let second = finish.radii[token];
        let average: Vector = std::array::from_fn(|channel| {
            (first * start.values[token][channel] + second * finish.values[token][channel]) / (first + second)
        });
        let scale = -0.5 * rate * (first.recip() + second.recip());
        let project = |gradient: &Vector| {
            let radial = dot(&average, gradient);
            std::array::from_fn(|channel| scale * (gradient[channel] - radial * average[channel]))
        };
        input[token] = project(&change.input[token]);
        classifier[token] = project(&change.classifier[token]);
        for channel in 0..WIDTH {
            let total = finish.values[token][channel] - start.values[token][channel];
            if (input[token][channel] + classifier[token][channel] - total).abs() > 1e-11 {
                return Err("the directional contributions do not reconstruct the normalized step".into());
            }
        }
    }
    Ok((input, classifier))
}
