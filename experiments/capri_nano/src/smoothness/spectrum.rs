//! Pointwise Hessian estimates from full-gradient central differences and Lanczos.
use super::*;
use crate::data::Random;
use crate::edge::lanczos;

fn product(objective: &mut Objective, weights: &[f64], direction: &[f64], radius: f64) -> Vec<f64> {
    let mut displaced = |distance: f64| {
        let trial: Vec<_> = weights.iter().zip(direction).map(|(weight, change)| weight + distance * change).collect();
        objective.evaluate(&trial).1
    };
    displaced(radius)
        .iter()
        .zip(displaced(-radius))
        .map(|(positive, negative)| (positive - negative) / (2.0 * radius))
        .collect()
}

pub(super) fn report(directory: &Path, arguments: &[String]) -> Outcome {
    let radius = list::<f64>(arguments, "radius", "0.00001")[0];
    let iterations = list::<usize>(arguments, "iterations", "24")[0];
    let seed = list::<u64>(arguments, "start_seed", "2187")[0];
    let workers = list::<usize>(arguments, "workers", "5")[0];
    if !radius.is_finite() || radius <= 0.0 || iterations == 0 || iterations > PARAMETERS || workers == 0 {
        return Err("choose a positive radius, iteration count up to 7200 and positive worker count".into());
    }
    let mut epochs: Vec<usize> = if arguments.iter().any(|argument| argument.starts_with("at=")) {
        list(arguments, "at", "0")
    } else {
        (0..=EPOCHS).step_by(25).collect()
    };
    epochs.sort_unstable();
    epochs.dedup();
    if epochs.iter().any(|epoch| *epoch > EPOCHS) {
        return Err("epochs must be between 0 and 6200".into());
    }
    let path = directory.join("trajectory.bin");
    let workers = workers.min(epochs.len());
    println!("epoch,smallest,largest,spectral_norm");
    let mut results = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for worker in 0..workers {
            let assignments = epochs.iter().skip(worker).step_by(workers);
            let mut trace = File::open(&path)?;
            handles.push(scope.spawn(move || {
                let mut objective = Objective::new();
                let mut output = Vec::new();
                for &epoch in assignments {
                    let state = read_state(&mut trace, epoch)?;
                    let start = Random(seed.wrapping_add(epoch as u64)).normals(PARAMETERS, 1.0);
                    let (smallest, largest) = lanczos(iterations, &start, |direction| {
                        product(&mut objective, &state.weights, direction, radius)
                    });
                    if !smallest.is_finite() || !largest.is_finite() {
                        return Err(std::io::Error::other(format!("nonfinite spectrum at epoch {epoch}")));
                    }
                    output.push((epoch, smallest, largest));
                }
                Ok::<_, std::io::Error>(output)
            }));
        }
        let mut output = Vec::new();
        for handle in handles {
            output.extend(handle.join().expect("spectrum worker failed")?);
        }
        Ok::<_, std::io::Error>(output)
    })?;
    results.sort_by_key(|record| record.0);
    for (epoch, smallest, largest) in results {
        println!("{epoch},{smallest},{largest},{}", smallest.abs().max(largest.abs()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hessian_product_agrees_with_second_differences_of_the_loss() {
        let mut objective = Objective::new();
        let weights = objective.run.w.clone();
        let mut direction = Random(1024).normals(PARAMETERS, 1.0);
        let length = norm(&direction);
        for value in &mut direction {
            *value /= length;
        }
        let response = product(&mut objective, &weights, &direction, 1e-5);
        let curvature = response.iter().zip(&direction).map(|(change, value)| change * value).sum::<f64>();
        let mut loss = |step: f64| {
            let position: Vec<_> =
                weights.iter().zip(&direction).map(|(weight, value)| weight + step * value).collect();
            objective.evaluate(&position).0
        };
        let radius = 0.001;
        let measured = (loss(radius) - 2.0 * loss(0.0) + loss(-radius)) / radius.powi(2);
        assert!((measured - curvature).abs() < 1e-6, "{measured} vs {curvature}");
    }

    #[test]
    fn lanczos_recovers_both_ends_of_an_indefinite_spectrum() {
        let (smallest, largest) =
            lanczos(3, &[1.0, 2.0, 1.0], |direction| vec![-7.0 * direction[0], direction[1], 3.0 * direction[2]]);
        assert!((smallest + 7.0).abs() < 1e-12 && (largest - 3.0).abs() < 1e-12);
    }
}
