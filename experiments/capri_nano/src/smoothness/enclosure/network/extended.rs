//! Enclose consecutive real GD updates and the three-step energy without
//! resetting any intermediate coordinate. Reduce to 96 bits only for output.
use super::super::{SCALE, endpoints, initial};
use super::{Enclosed, Network, Scalar};
use crate::comparison::{checkpoint_epoch, read_weights, selected_seeds};
use crate::data::{Row, Task};
use crate::smoothness::PARAMETERS;
use crate::{Outcome, list};
use interval::Wide;
use std::collections::VecDeque;
use std::path::Path;

mod elementary;
mod fixed;
mod interval;
#[cfg(test)]
mod tests;

fn start(folder: &Path, seed: u32, epoch: usize) -> Outcome<Vec<Wide>> {
    if epoch == 0 {
        return Ok(initial::draw_weights(seed));
    }
    let bytes = read_weights(folder, seed, epoch)?;
    if bytes.len() != 8 * PARAMETERS {
        return Err("expected the tied width-32 four-block checkpoint".into());
    }
    let mut weights = Vec::with_capacity(PARAMETERS);
    for stored in bytes.as_chunks::<8>().0 {
        let value = f64::from_le_bytes(*stored);
        if !value.is_finite() || value.abs() > (1_u64 << 24) as f64 {
            return Err("invalid or out-of-range checkpoint weight".into());
        }
        weights.push(Wide::binary(value));
    }
    Ok(weights)
}

struct State {
    loss: Wide,
    gradient: Vec<Wide>,
    square: Wide,
}

impl State {
    fn evaluate(weights: &[Wide], rows: &[Row]) -> Outcome<Self> {
        let (loss, gradient) = Network::try_new(weights)?.evaluate(rows, |_, _| {})?;
        let square = gradient.iter().fold(Wide::ZERO, |sum, value| sum + value.square());
        Ok(Self { loss, gradient, square })
    }
}

struct Payment {
    drop: Wide,
    remainder: Wide,
    slack: Wide,
    surplus: Wide,
}

fn payment(first: &State, second: &State, third: &State, last: &State) -> Payment {
    // Expand the energy difference before interval evaluation to cancel
    // the common term 4 F(t+2) and one copy of F(t+1) exactly.
    let drop =
        first.loss + second.loss.times(3) - last.loss.times(4) - (second.square - third.square).times(3).divide(2);
    let remainder = drop - first.square.divide(4);
    let mut slack = Wide::ZERO;
    for ((&current, &next), &following) in first.gradient.iter().zip(&second.gradient).zip(&third.gradient) {
        slack += (current - next - following).square();
    }
    slack = slack.divide(8);
    Payment { drop, remainder, slack, surplus: remainder - slack }
}

fn bounds(value: Wide) -> String {
    endpoints(value.short())
}

fn certify(folder: &Path, seed: u32, epoch: usize, steps: usize) -> Outcome {
    let rows = Task::Addition.split(seed).0;
    let mut weights = start(folder, seed, epoch)?;
    let mut history = VecDeque::<State>::with_capacity(3);
    for step in 0..=steps {
        let current = State::evaluate(&weights, &rows)?;
        let increase = history.back().map_or_else(|| ",".to_string(), |last| bounds(current.loss - last.loss));
        let window = if history.len() == 3 {
            let result = payment(&history[0], &history[1], &history[2], &current);
            history.pop_front();
            format!(
                "{},{},{},{},{}",
                step - 3,
                bounds(result.drop),
                bounds(result.remainder),
                bounds(result.slack),
                bounds(result.surplus)
            )
        } else {
            ",".repeat(8)
        };
        println!(
            "{seed},{epoch},{step},{SCALE},{},{},{increase},{window}",
            bounds(current.loss),
            bounds(current.square)
        );
        if step < steps {
            for (weight, &change) in weights.iter_mut().zip(&current.gradient) {
                *weight = *weight - change;
            }
            history.push_back(current);
        }
    }
    Ok(())
}

pub(in crate::smoothness) fn report(directory: &Path, arguments: &[String]) -> Outcome {
    let epochs = list::<String>(arguments, "epochs", "0");
    let steps = list::<usize>(arguments, "steps", "3")[0];
    if epochs.is_empty() || steps == 0 {
        return Err("choose at least one starting epoch and a positive step count".into());
    }
    println!(concat!(
        "seed,start_epoch,step,scale,loss_lower,loss_upper,gradient_squared_lower,gradient_squared_upper,",
        "increase_lower,increase_upper,window_start_step,energy_drop_lower,energy_drop_upper,",
        "remainder_lower,remainder_upper,slack_lower,slack_upper,surplus_lower,surplus_upper"
    ));
    for seed in selected_seeds(arguments, directory)? {
        let folder = directory.join(format!("seed-{seed}"));
        for selected in &epochs {
            let epoch = checkpoint_epoch(&folder, seed, selected)?;
            certify(&folder, seed, epoch, steps)?;
        }
    }
    Ok(())
}
