//! Locate the dependence of a successful average on the tied classifier
//! and on the ordering of temporal averaging and nonlinear evaluation.
use super::super::{counts, selected_seeds, start};
use super::{Interval, Network, P, Predictions, Row, SCALE, Vector, WIDTH, inner};
use crate::data::Task;
use crate::{Outcome, list};
use std::path::Path;

type Logits = [Interval; P];
type Table = [Vector; P];

const METHODS: [&str; 5] = ["scores", "separate_means", "first_readout", "last_readout", "raw_weights"];

struct Window {
    original: Vec<Network>,
    classifier: Table,
    weights: Network,
}

fn mean(values: impl Iterator<Item = Interval>, count: usize) -> Interval {
    values.fold(Interval::ZERO, |sum, value| sum + value).divide(count as i128)
}

impl Window {
    fn new(points: &[Vec<Interval>]) -> Outcome<Self> {
        let count = points.len();
        let first = points.first().ok_or("missing checkpoints")?;
        if points.iter().any(|point| point.len() != (P + 4 * WIDTH) * WIDTH) {
            return Err("expected a tied width-32 model with four blocks".into());
        }
        let average: Vec<_> =
            (0..first.len()).map(|index| mean(points.iter().map(|point| point[index]), count)).collect();
        let original: Vec<_> = points.iter().map(|point| Network::new(point)).collect();
        let classifier = std::array::from_fn(|token| {
            std::array::from_fn(|channel| mean(original.iter().map(|model| model.groups[token].values[channel]), count))
        });
        Ok(Self { original, classifier, weights: Network::new(&average) })
    }

    fn scores(&self, row: Row) -> [Logits; METHODS.len()] {
        let count = self.original.len() as i128;
        let mut hidden = [Interval::ZERO; WIDTH];
        let mut scores = [Interval::ZERO; P];
        for model in &self.original {
            let trace = model.forward(row);
            for (sum, value) in hidden.iter_mut().zip(trace.state) {
                *sum += value;
            }
            for (sum, value) in scores.iter_mut().zip(trace.logits) {
                *sum += value;
            }
        }
        let features = hidden.map(|value| value.divide(count));
        let apply = |model: &Network| std::array::from_fn(|class| inner(&model.groups[class].values, &features));
        [
            scores.map(|value| value.divide(count)),
            std::array::from_fn(|class| inner(&self.classifier[class], &features)),
            apply(&self.original[0]),
            apply(self.original.last().unwrap()),
            self.weights.logits(row),
        ]
    }

    fn observe(&self, rows: &[Row]) -> [Predictions; METHODS.len()] {
        let mut results = std::array::from_fn(|_| Predictions::default());
        for &row in rows {
            for (result, scores) in results.iter_mut().zip(self.scores(row)) {
                result.record(&scores, row[2] as usize);
            }
        }
        results
    }
}

pub(in crate::smoothness) fn report(directory: &Path, arguments: &[String]) -> Outcome {
    let first = list::<usize>(arguments, "start", "0")[0];
    let last = list::<usize>(arguments, "through", "0")[0];
    let radius = list::<i128>(arguments, "radius_units", "0")[0];
    if first > last || last - first >= 4096 || last > 100_000 || !(0..=SCALE).contains(&radius) {
        return Err("expected up to 4096 consecutive states and radius between zero and one".into());
    }
    println!("seed,start,finish,scale,radius,split,method,correct,failed,unresolved,minimum_lower,minimum_upper");
    for seed in selected_seeds(arguments, directory)? {
        let folder = directory.join(format!("seed-{seed}"));
        let points = (first..=last).map(|epoch| start(&folder, seed, epoch, radius)).collect::<Outcome<Vec<_>>>()?;
        let window = Window::new(&points)?;
        let (training, held) = Task::Addition.split(seed);
        for (name, rows) in [("training", training), ("held", held)] {
            for (method, result) in METHODS.iter().zip(window.observe(&rows)) {
                if result.correct + result.failed + result.unresolved != rows.len() {
                    return Err("missing score row in temporal average".into());
                }
                println!("{seed},{first},{last},{SCALE},{radius},{name},{method},{}", counts(&result));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::super::initial;
    use super::*;

    #[test]
    fn repeated_model_has_the_same_scores_in_all_five_calculations() -> Outcome {
        let point = initial::weights(521);
        let network = Network::new(&point);
        let window = Window::new(&[point.clone(), point])?;
        for row in [[1, 17, 18], [95, 8, 6]] {
            let expected = network.logits(row);
            for values in window.scores(row) {
                for (baseline, current) in expected.into_iter().zip(values) {
                    assert!(baseline.lower() <= current.upper() && current.lower() <= baseline.upper());
                }
            }
        }
        Ok(())
    }

    #[test]
    fn swapping_states_exchanges_the_two_endpoint_readouts() -> Outcome {
        let first = initial::weights(1);
        let second = initial::weights(421);
        let forward = Window::new(&[first.clone(), second.clone()])?.scores([33, 28, 61]);
        let reverse = Window::new(&[second, first])?.scores([33, 28, 61]);
        for (index, swapped) in [0, 1, 3, 2, 4].into_iter().enumerate() {
            assert_eq!(forward[index], reverse[swapped]);
        }
        assert_ne!(forward[2], forward[3]);
        Ok(())
    }
}
