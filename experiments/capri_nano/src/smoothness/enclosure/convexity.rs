//! Compare the tangent inequalities in raw parameters and in scores.
//! The latter gap is the mean relative entropy of the two predictions.
use super::network::Evaluation;
use super::{Interval, Network, SCALE, endpoints, rate, selected_seeds, start};
use crate::data::{P, Row, Task};
use crate::{Outcome, list};
use std::path::Path;

type Scores = [Interval; P];

struct Point {
    weights: Vec<Interval>,
    evaluation: Evaluation,
    scores: Vec<Scores>,
}

impl Point {
    fn new(weights: Vec<Interval>, rows: &[Row]) -> Self {
        let mut scores = Vec::with_capacity(rows.len());
        let evaluation = Network::new(&weights).inspect_training(rows, |_, logits| scores.push(*logits));
        Self { weights, evaluation, scores }
    }

    fn step(&self, rate: Interval, rows: &[Row]) -> Self {
        let weights = self
            .weights
            .iter()
            .zip(&self.evaluation.gradient)
            .map(|(&value, &gradient)| value - rate * gradient)
            .collect();
        Self::new(weights, rows)
    }

    fn compare(&self, next: &Self, rows: &[Row]) -> Outcome<Difference> {
        let mut linear = Interval::ZERO;
        for ((&before, &after), &slope) in self.weights.iter().zip(&next.weights).zip(&self.evaluation.gradient) {
            linear += slope * (after - before);
        }
        let mut score_linear = Interval::ZERO;
        for ((before, after), row) in self.scores.iter().zip(&next.scores).zip(rows) {
            score_linear += tangent(before, after, row[2] as usize);
        }
        score_linear = score_linear.divide(rows.len() as i128);
        let delta = next.evaluation.loss - self.evaluation.loss;
        let scores = delta - score_linear;
        let network = score_linear - linear;
        let parameters = delta - linear;
        let difference = scores + network - parameters;
        if difference.lower() > 0 || difference.upper() < 0 || scores.upper() < 0 {
            return Err("inconsistent tangent inequalities".into());
        }
        Ok(Difference { linear, scores, network, parameters })
    }
}

fn tangent(before: &Scores, after: &Scores, answer: usize) -> Interval {
    let peak = Interval::point(before.iter().map(|value| value.upper()).max().unwrap());
    let correct = after[answer] - before[answer];
    let mut sum = Interval::ZERO;
    let mut total = Interval::ZERO;
    for (&initial, &final_score) in before.iter().zip(after) {
        let mass = (peak - initial).decay();
        total += mass;
        sum += mass * (final_score - initial - correct);
    }
    sum * total.reciprocal()
}

struct Difference {
    linear: Interval,
    scores: Interval,
    network: Interval,
    parameters: Interval,
}

fn analyze(folder: &Path, seed: u32, epoch: usize, rate: Interval) -> Outcome {
    let rows = Task::Addition.split(seed).0;
    let initial = Point::new(start(folder, seed, epoch, 0)?, &rows);
    let following = epoch.checked_add(1).ok_or("invalid final epoch")?;
    for kind in ["recorded", "real"] {
        let next = if kind == "recorded" {
            Point::new(start(folder, seed, following, 0)?, &rows)
        } else {
            initial.step(rate, &rows)
        };
        let result = initial.compare(&next, &rows)?;
        let violates = result.parameters.upper() < 0;
        println!(
            "{seed},{epoch},{kind},{SCALE},{},{},{},{},{},{},{},{violates}",
            endpoints(rate),
            endpoints(initial.evaluation.loss),
            endpoints(next.evaluation.loss),
            endpoints(result.linear),
            endpoints(result.scores),
            endpoints(result.network),
            endpoints(result.parameters)
        );
    }
    Ok(())
}

pub(in crate::smoothness) fn report(directory: &Path, arguments: &[String]) -> Outcome {
    let epochs = list::<usize>(arguments, "epochs", "0");
    let rates = list::<String>(arguments, "learning_rate", "1");
    if rates.len() != 1 {
        return Err("select a single real step length".into());
    }
    let rate = rate(&rates[0])?;
    println!(concat!(
        "seed,epoch,endpoint,scale,rate_lower,rate_upper,initial_lower,initial_upper,final_lower,final_upper,",
        "linear_lower,linear_upper,score_gap_lower,score_gap_upper,network_lower,network_upper,",
        "parameter_gap_lower,parameter_gap_upper,violates"
    ));
    for seed in selected_seeds(arguments, directory)? {
        let folder = directory.join(format!("seed-{seed}"));
        for &epoch in &epochs {
            analyze(&folder, seed, epoch, rate)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::smoothness::enclosure::initial;

    #[test]
    fn adding_a_constant_has_zero_score_derivative() {
        let before = std::array::from_fn(|class| Interval::ONE.times(class as i128));
        let after = before.map(|entry| entry + Interval::ONE);
        assert_eq!(tangent(&before, &after, 42), Interval::ZERO);
    }

    #[test]
    fn a_step_of_size_one_tenth_has_the_expected_tangent() -> Outcome {
        let rows = [[2, 3, 5], [45, 78, 26], [0, 0, 0]];
        let initial = Point::new(initial::weights(521), &rows);
        let next = initial.step(rate("0.1")?, &rows);
        let difference = initial.compare(&next, &rows)?;
        let error = difference.linear + super::super::squared_norm(&initial.evaluation.gradient).divide(10);
        assert!(error.lower() <= 0 && error.upper() >= 0);
        assert!(difference.scores.lower() > 0);
        Ok(())
    }
}
