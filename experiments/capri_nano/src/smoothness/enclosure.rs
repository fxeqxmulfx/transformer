//! Certify one or more exact-real GD steps by enclosing the complete objective
//! and all 7,200 partial derivatives. Later checkpoints start separate boxes.
pub(super) mod convexity;
pub(super) mod curvature;
mod elementary;
pub(super) mod endpoint_bounds;
mod failures;
pub(super) use failures::FailureBoxes;
mod first;
pub(super) use first::first_step;
pub(super) mod gaps;
#[cfg(test)]
mod global_smoothness;
mod initial;
mod interval;
pub(super) mod loss_levels;
pub(super) mod margin_step;
mod network;
pub(super) use network::extended_report;
pub(super) use network::mean_forward;
#[cfg(test)]
mod tests;
pub(super) mod window_reserve;

use super::PARAMETERS;
use crate::comparison::{read_weights, selected_seeds};
use crate::data::{Row, Task};
use crate::{Outcome, list};
use interval::{Interval, SCALE};
use network::{Network, Predictions};
use std::path::Path;

/// Lower bound in units of 2⁻⁹⁶ on a rival's advantage throughout
/// the box of radius 2⁻⁵² around one replayed binary64 state.
pub(crate) fn witness_lower(weights: &[f64], row: Row, rival: usize) -> Outcome<i128> {
    if weights.len() != PARAMETERS
        || weights.iter().any(|value| !value.is_finite() || value.abs() > (1_u64 << 24) as f64)
    {
        return Err("invalid weights in replay".into());
    }
    let enclosed: Vec<_> = weights.iter().map(|&value| Interval::binary(value).expand(SCALE >> 52)).collect();
    Ok(Network::new(&enclosed).rival_gap(row, rival).lower())
}

fn start(directory: &Path, seed: u32, epoch: usize, radius: i128) -> Outcome<Vec<Interval>> {
    let mut weights = if epoch == 0 {
        initial::weights(seed)
    } else {
        let bytes = read_weights(directory, seed, epoch)?;
        if bytes.len() != PARAMETERS * 8 {
            return Err("expected a tied width-32 four-block checkpoint".into());
        }
        let mut result = Vec::with_capacity(PARAMETERS);
        for stored in bytes.as_chunks::<8>().0 {
            let value = f64::from_le_bytes(*stored);
            if !value.is_finite() || value.abs() > (1_u64 << 24) as f64 {
                return Err("invalid or out-of-range weight".into());
            }
            result.push(Interval::binary(value));
        }
        result
    };
    for weight in &mut weights {
        *weight = weight.expand(radius);
    }
    Ok(weights)
}

fn endpoints(value: Interval) -> String {
    format!("{},{}", value.lower(), value.upper())
}

fn counts(predictions: &Predictions) -> String {
    format!(
        "{},{},{},{}",
        predictions.correct,
        predictions.failed,
        predictions.unresolved,
        endpoints(predictions.minimum.expect("empty split"))
    )
}

fn squared_norm(direction: &[Interval]) -> Interval {
    assert_eq!(direction.len(), PARAMETERS);
    direction.iter().fold(Interval::ZERO, |total, value| total + value.square())
}

fn rate(text: &str) -> Outcome<Interval> {
    match text {
        "0.1" => Ok(Interval::ONE.divide(10)),
        "0.5" => Ok(Interval::ONE.divide(2)),
        "1" | "1.0" => Ok(Interval::ONE),
        "2" | "2.0" => Ok(Interval::ONE.times(2)),
        _ => Err("select learning_rate=0.1, 0.5, 1 or 2".into()),
    }
}

fn certify(directory: &Path, seed: u32, epoch: usize, radius: i128, steps: usize) -> Outcome {
    let (training, held) = Task::Addition.split(seed);
    let mut weights = start(directory, seed, epoch, radius)?;
    let mut network = Network::new(&weights);
    let mut current = network.training(&training);
    let mut held_predictions = network.predictions(&held);
    let mut square = squared_norm(&current.gradient);
    let mut expense = square;
    for step in 0..steps {
        for (weight, change) in weights.iter_mut().zip(&current.gradient) {
            *weight = *weight - *change;
        }
        let width = weights.iter().map(|value| value.upper() - value.lower()).max().unwrap();
        network = Network::new(&weights);
        let next = network.training(&training);
        let next_square = squared_norm(&next.gradient);
        expense += next_square;
        let next_held = network.predictions(&held);
        let remainder = current.loss - next.loss - square.divide(2);
        let status = if remainder.lower() >= 0 {
            "proved"
        } else if remainder.upper() < 0 {
            "refuted"
        } else {
            "unresolved"
        };
        println!(
            "{seed},{epoch},{step},{radius},{SCALE},{},{},{},{},{status},{width},{},{},{},{},{},{}",
            endpoints(current.loss),
            endpoints(square),
            endpoints(next.loss),
            endpoints(remainder),
            counts(&current.predictions),
            counts(&held_predictions),
            counts(&next.predictions),
            counts(&next_held),
            endpoints(next_square),
            endpoints(expense),
        );
        current = next;
        square = next_square;
        held_predictions = next_held;
    }
    Ok(())
}

pub(super) fn report(directory: &Path, arguments: &[String]) -> Outcome {
    let epochs = list::<String>(arguments, "epochs", "0");
    let radius = list::<i128>(arguments, "radius_units", "0")[0];
    let steps = list::<usize>(arguments, "steps", "1")[0];
    if !(0..=SCALE).contains(&radius) || steps == 0 || epochs.is_empty() {
        return Err("expected a radius in [0,1], at least one step and a starting epoch".into());
    }
    let seeds = selected_seeds(arguments, directory)?;
    println!(concat!(
        "seed,start_epoch,step,radius_units,scale,loss_lower,loss_upper,gradient_squared_lower,gradient_squared_upper,",
        "next_loss_lower,next_loss_upper,remainder_lower,remainder_upper,half_descent,maximum_next_width,",
        "training_correct,training_failed,training_unresolved,training_margin_lower,training_margin_upper,",
        "held_correct,held_failed,held_unresolved,held_margin_lower,held_margin_upper,",
        "next_training_correct,next_training_failed,next_training_unresolved,next_training_margin_lower,next_training_margin_upper,",
        "next_held_correct,next_held_failed,next_held_unresolved,next_held_margin_lower,next_held_margin_upper,",
        "next_gradient_squared_lower,next_gradient_squared_upper,expense_through_next_lower,expense_through_next_upper"
    ));
    for seed in seeds {
        let folder = directory.join(format!("seed-{seed}"));
        for selected in &epochs {
            let epoch = crate::comparison::checkpoint_epoch(&folder, seed, selected)?;
            certify(&folder, seed, epoch, radius, steps)?;
        }
    }
    Ok(())
}
