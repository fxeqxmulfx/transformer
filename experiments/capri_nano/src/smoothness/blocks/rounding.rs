//! Compare the fixed binary64 path with a diagnostic using the rounded
//! midpoint of the real first iterate and the same later GD kernels.
use super::{Point, history};
use crate::comparison::{read_weights, selected_seeds};
use crate::smoothness::{Objective, enclosure, norm};
use crate::{Outcome, list};
use std::path::Path;

fn apply(weights: &mut [f64], gradient: &[f64]) {
    assert_eq!(weights.len(), gradient.len());
    for (weight, change) in weights.iter_mut().zip(gradient) {
        *weight -= *change;
    }
}

fn differences(left: &[f64], right: &[f64]) -> (f64, f64) {
    assert_eq!(left.len(), right.len());
    let mut maximum = 0.0_f64;
    let mut square = 0.0;
    for (first, second) in left.iter().zip(right) {
        let difference = first - second;
        maximum = maximum.max(difference.abs());
        square += difference * difference;
    }
    (maximum, square.sqrt())
}

fn analyze(directory: &Path, seed: u32, through: usize, boxes: bool) -> Outcome {
    let history = history::read(directory, seed)?;
    let terminal = history.points.len() - 1;
    if through == 0 || through > terminal {
        return Err("expected a positive horizon within the original run".into());
    }
    let mut objective = Objective::for_seed(seed);
    let mut reference = objective.run.w.clone();
    let (initial_loss, first_gradient) = objective.evaluate(&reference);
    let mut witnesses = if boxes {
        let mut failures = enclosure::FailureBoxes::load(directory, seed, through)?;
        let result = failures.check(&reference, &reference)?;
        println!("{seed},0,{initial_loss},,,,,{result}");
        Some(failures)
    } else {
        None
    };
    apply(&mut reference, &first_gradient);
    let mut diagnostic = enclosure::first_step(seed, &objective.run.w, &reference);
    for (epoch, &recorded) in history.points.iter().enumerate().take(through + 1).skip(1) {
        if epoch == 467 || epoch == terminal {
            let saved = read_weights(directory, seed, epoch)?;
            if !saved.iter().copied().eq(reference.iter().flat_map(|value| value.to_le_bytes())) {
                return Err(format!("replay checkpoint differs at {epoch}").into());
            }
        }
        let (loss, gradient) = objective.evaluate(&reference);
        let (other_loss, other_gradient) = objective.evaluate(&diagnostic);
        if recorded != Point::new(loss, norm(&gradient))? {
            return Err(format!("replay loss or gradient differs at {epoch}").into());
        }
        if !other_loss.is_finite() || !other_gradient.iter().all(|value| value.is_finite()) {
            return Err("nonfinite diagnostic trajectory".into());
        }
        let (maximum, distance) = differences(&reference, &diagnostic);
        let (_, change) = differences(&gradient, &other_gradient);
        let fields = match &mut witnesses {
            Some(failures) => format!(",{}", failures.check(&reference, &diagnostic)?),
            None => String::new(),
        };
        println!("{seed},{epoch},{loss},{other_loss},{maximum},{distance},{change}{fields}");
        if epoch < through {
            apply(&mut reference, &gradient);
            apply(&mut diagnostic, &other_gradient);
        }
    }
    Ok(())
}

pub(in crate::smoothness) fn report(directory: &Path, arguments: &[String]) -> Outcome {
    let through = list::<usize>(arguments, "through", "1000")[0];
    let boxes = list::<bool>(arguments, "failure_boxes", "false")[0];
    let seeds = selected_seeds(arguments, directory)?;
    let fields = if boxes { enclosure::FailureBoxes::FIELDS } else { "" };
    println!("seed,epoch,reference_loss,diagnostic_loss,maximum_difference,weight_distance,gradient_distance{fields}");
    for seed in seeds {
        analyze(&directory.join(format!("seed-{seed}")), seed, through, boxes)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_single_unit_gradient_step_uses_all_coordinates() {
        let mut weights = vec![4.0, -3.0, 0.0];
        let before = weights.clone();
        apply(&mut weights, &[3.0, -4.0, 0.0]);
        assert_eq!(weights, [1.0, 1.0, 0.0]);
        assert_eq!(differences(&before, &weights), (4.0, 5.0));
    }
}
