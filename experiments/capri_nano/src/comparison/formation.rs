//! Replay the tied addition run and attribute changes in the energy of
//! each character plane. Training data alone determine the step.
mod step;
#[cfg(test)]
mod tests;

use super::solutions::{Replay, audit_seed, gradients_match, settings};
use super::{Architecture, P, Run, Task, VersionTwo, checkpoint_epoch, history, selected_seeds};
use crate::additive_spectrum::WIDTH;
use crate::additive_spectrum::basis::{Coordinates, Directions, Fourier, Symmetry, Table, Vector, dot};
use crate::{Outcome, list};
use std::fs;
use std::path::Path;
use step::{Change, displacements, training_step};

#[derive(Default, Clone, Copy)]
struct Growth {
    input: f64,
    classifier: f64,
    pressure: f64,
    falling: usize,
    negative_pressure: usize,
    opposed: usize,
    variation: f64,
}

impl Growth {
    fn record(&mut self, input: f64, classifier: f64, pressure: f64) {
        self.input += input;
        self.classifier += classifier;
        self.pressure += pressure;
        self.falling += usize::from(input + classifier < 0.0);
        self.negative_pressure += usize::from(pressure < 0.0);
        self.opposed += usize::from(input * classifier < 0.0);
        self.variation += (input + classifier).abs();
    }
}

struct State {
    directions: Directions,
    coordinates: Vec<Coordinates>,
}

impl State {
    fn new(weights: &[f64], fourier: &Fourier) -> Self {
        let directions = Directions::new(weights);
        let coordinates = fourier.transform(&directions.values);
        Self { directions, coordinates }
    }

    fn attribute(&self, after: &Self, rate: f64, step: &Change, fourier: &Fourier, totals: &mut [Growth]) -> Outcome {
        let (input, classifier) = displacements(&self.directions, &after.directions, rate, step)?;
        let from_input = fourier.transform(&input);
        let from_classifier = fourier.transform(&classifier);
        let effective = fourier.transform(&step.effective);
        let mut pressure = 0.0;
        for (index, total) in totals.iter_mut().enumerate() {
            let start = &self.coordinates[index];
            let finish = &after.coordinates[index];
            let payment = |part: &Coordinates| start.product(part) + finish.product(part);
            let first = payment(&from_input[index]);
            let second = payment(&from_classifier[index]);
            let contribution = -(P as f64) * (WIDTH as f64).sqrt() * start.product(&effective[index]);
            let change = finish.energy() - start.energy();
            if !(first + second + contribution).is_finite() || (first + second - change).abs() > 1e-11 {
                return Err(format!("power change disagrees for frequency {}", index + 1).into());
            }
            pressure += contribution;
            total.record(first, second, contribution);
        }
        if (pressure - step.pressure).abs() > 1e-10 * (1.0 + step.pressure.abs()) {
            return Err("the Fourier readout derivatives disagree with the score derivative".into());
        }
        Ok(())
    }

    fn summarize(&self, start: usize, end: usize, powers: &[f64], totals: &[Growth]) -> Outcome<Vec<String>> {
        let geometry = Symmetry::measure(&self.directions.values, &self.coordinates)?;
        let mut lines = Vec::new();
        for (rank, index) in geometry.order.into_iter().enumerate() {
            let growth = totals[index];
            let power = self.coordinates[index].energy();
            if (powers[index] + growth.input + growth.classifier - power).abs() > 1e-9 {
                return Err("integrated changes disagree with endpoint energy".into());
            }
            lines.push(format!(
                "{start},{end},{},{},{},{power},{},{},{},{},{},{},{},{},{},{},{}",
                index + 1,
                rank + 1,
                powers[index],
                growth.input,
                growth.classifier,
                growth.pressure,
                growth.falling,
                growth.negative_pressure,
                growth.opposed,
                growth.variation,
                geometry.invariant,
                geometry.anisotropy,
                geometry.mixing,
                geometry.top_four
            ));
        }
        Ok(lines)
    }
}

fn replay(folder: &Path, seed: u32, rate: f64, requested: &[String]) -> Outcome {
    let audit = audit_seed(folder, seed, rate, Replay::Disabled, &[], false)?;
    if !audit.checked_training {
        return Err("expected a completed KL0 check".into());
    }
    let endpoints: Vec<_> =
        requested.iter().map(|name| checkpoint_epoch(folder, seed, name)).collect::<Outcome<_>>()?;
    let last = *endpoints.last().ok_or("empty epoch list")?;
    if last > audit.epoch || endpoints[0] == 0 || endpoints.windows(2).any(|epochs| epochs[0] >= epochs[1]) {
        return Err("expected increasing positive endpoints through the final recorded epoch".into());
    }
    let history = fs::read_to_string(folder.join(format!("v2-{seed}-gradients.csv")))?;
    let mut gradients = history.lines();
    if gradients.next() != Some(history::GRADIENT_HEADER) {
        return Err("missing gradient header".into());
    }
    let mut run = Run::for_task(&settings(seed, rate), Task::Addition, Architecture::Tied);
    let mut version = VersionTwo::new(&run.model, run.w.len());
    let mut partial = vec![0.0; run.w.len()];
    let fourier = Fourier::new();
    let mut state = State::new(&run.w, &fourier);
    let mut totals = vec![Growth::default(); state.coordinates.len()];
    let mut start = 0;
    for end in endpoints {
        let powers: Vec<_> = state.coordinates.iter().map(Coordinates::energy).collect();
        for epoch in start..end {
            let sizes = history::group_sizes(&run.w, WIDTH);
            let change = training_step(&mut run, &mut version, &mut partial)?;
            gradients_match(gradients.next(), epoch, change.loss, &run.g, sizes)?;
            let after = State::new(&run.w, &fourier);
            state.attribute(&after, rate, &change, &fourier, &mut totals)?;
            state = after;
        }
        if end == audit.epoch || folder.join(format!("addition-v2-sgd-full-{seed}-{end}.bin")).try_exists()? {
            let stored = super::read_weights(folder, seed, end)?;
            if !stored.iter().copied().eq(run.w.iter().flat_map(|value| value.to_le_bytes())) {
                return Err(format!("recorded weights disagree at epoch {end}").into());
            }
        }
        for line in state.summarize(start, end, &powers, &totals)? {
            println!("{seed},{rate},{line}");
        }
        totals.fill(Growth::default());
        start = end;
    }
    Ok(())
}

pub fn basis_growth(arguments: &[String]) -> Outcome {
    let directories = list::<String>(arguments, "directory", "runs/addition-unit-rate-first-solution-100000");
    let directory = Path::new(&directories[0]);
    let rate = list::<f64>(arguments, "learning_rate", "1")[0];
    if !rate.is_finite() || rate <= 0.0 {
        return Err("expected a positive learning rate".into());
    }
    let endpoints = list::<String>(arguments, "epochs", "terminal");
    println!(concat!(
        "seed,learning_rate,start,finish,frequency,rank,initial_energy,final_energy,input_change,classifier_change,",
        "classifier_pressure,declines,negative_pressure,opposing_steps,variation,invariant,anisotropy,mixing,top_four"
    ));
    for seed in selected_seeds(arguments, directory)? {
        replay(&directory.join(format!("seed-{seed}")), seed, rate, &endpoints)
            .map_err(|error| format!("seed {seed}: {error}"))?;
    }
    Ok(())
}
