//! Direct real forward and reverse passes. A group is an embedding row or
//! one input channel's column of an outgoing linear map.
use super::interval::{Interval, SCALE};
use crate::Outcome;
use crate::data::{P, Row};
use crate::smoothness::PARAMETERS;
use std::sync::LazyLock;

pub(super) const WIDTH: usize = 32;
const DEPTH: usize = 4;
const GROUPS: usize = P + DEPTH * WIDTH;
type Vector = [Interval; WIDTH];
const ZERO: Vector = [Interval::ZERO; WIDTH];
static INPUT_SCALE: LazyLock<Interval> = LazyLock::new(|| Interval::point(2 * SCALE).inverse_root());

fn inner(left: &Vector, right: &Vector) -> Interval {
    let mut result = Interval::ZERO;
    for (first, second) in left.iter().zip(right) {
        result += *first * *second;
    }
    result
}

fn add_scaled(destination: &mut Vector, source: &Vector, coefficient: Interval) {
    for (total, value) in destination.iter_mut().zip(source) {
        *total += *value * coefficient;
    }
}

#[derive(Clone, Copy, Default)]
struct Normalization {
    values: Vector,
    inverse: Interval,
    divisor: i128,
}

impl Normalization {
    fn new(values: Vector, divisor: i128) -> Self {
        Self::with_offset(values, divisor, Interval::ONE.divide(100_000))
    }

    fn with_offset(values: Vector, divisor: i128, offset: Interval) -> Self {
        let mut square = Interval::ZERO;
        for value in values {
            square += value.square();
        }
        let inverse = (square.divide(divisor) + offset).inverse_root();
        Self { values: values.map(|value| value * inverse), inverse, divisor }
    }

    fn pullback(&self, direction: &Vector) -> Vector {
        let radial = inner(direction, &self.values).divide(self.divisor);
        std::array::from_fn(|index| self.inverse * (direction[index] - self.values[index] * radial))
    }
}

#[derive(Clone, Copy, Default)]
struct Layer {
    input: Vector,
    derivative: Vector,
    branch: Normalization,
}

struct Trace {
    layers: [Layer; DEPTH],
    state: Vector,
    logits: [Interval; P],
}

pub(super) struct Network {
    groups: Vec<Normalization>,
}

impl Network {
    pub(super) fn new(weights: &[Interval]) -> Self {
        Self::from_groups(weights, Interval::ONE.divide(100_000))
    }

    /// Limit as all nonzero raw groups are scaled together to infinity.
    /// Internal activations keep their original normalization.
    pub(super) fn boundary(weights: &[Interval]) -> Outcome<Self> {
        for group in weights.as_chunks::<WIDTH>().0 {
            let square = group.iter().fold(Interval::ZERO, |total, value| total + value.square());
            if square.divide(WIDTH as i128).lower() <= 0 {
                return Err("cannot certify a direction for every group".into());
            }
        }
        Ok(Self::from_groups(weights, Interval::ZERO))
    }

    fn from_groups(weights: &[Interval], offset: Interval) -> Self {
        assert_eq!(weights.len(), PARAMETERS);
        assert_eq!(PARAMETERS, WIDTH * GROUPS);
        let groups = weights
            .as_chunks::<WIDTH>()
            .0
            .iter()
            .enumerate()
            .map(|(index, group)| Normalization::with_offset(*group, if index < P { WIDTH as i128 } else { 1 }, offset))
            .collect();
        Self { groups }
    }

    pub(super) fn rival_gap(&self, row: Row, rival: usize) -> Interval {
        let logits = self.logits(row);
        logits[rival] - logits[row[2] as usize]
    }

    pub(super) fn logits(&self, row: Row) -> [Interval; P] {
        self.forward(row).logits
    }

    fn forward(&self, row: Row) -> Trace {
        let left = &self.groups[row[0] as usize].values;
        let right = &self.groups[row[1] as usize].values;
        let mut state = ZERO;
        for channel in (0..WIDTH).step_by(2) {
            state[channel] = (left[channel] - right[channel + 1]) * *INPUT_SCALE;
            state[channel + 1] = (left[channel + 1] + right[channel]) * *INPUT_SCALE;
        }
        let mut layers = [Layer::default(); DEPTH];
        for (number, layer) in layers.iter_mut().enumerate() {
            layer.input = state;
            let mut projection = ZERO;
            for (column, value) in self.groups[P + number * WIDTH..].iter().zip(state) {
                add_scaled(&mut projection, &column.values, value);
            }
            for (value, derivative) in projection.iter_mut().zip(&mut layer.derivative) {
                (*value, *derivative) = value.activation();
            }
            layer.branch = Normalization::new(projection, WIDTH as i128);
            add_scaled(&mut state, &layer.branch.values, Interval::point(SCALE / 2));
        }
        let logits = std::array::from_fn(|class| inner(&self.groups[class].values, &state));
        Trace { layers, state, logits }
    }

    fn backward(&self, row: Row, trace: &Trace, errors: [Interval; P], gradient: &mut [Vector]) {
        let mut direction = ZERO;
        for (class, error) in errors.into_iter().enumerate() {
            add_scaled(&mut direction, &self.groups[class].values, error);
            add_scaled(&mut gradient[class], &trace.state, error);
        }
        for (number, layer) in trace.layers.iter().enumerate().rev() {
            let mut branch = layer.branch.pullback(&direction);
            for (value, derivative) in branch.iter_mut().zip(layer.derivative) {
                *value = (*value * derivative).divide(2);
            }
            for (channel, input) in layer.input.iter().enumerate() {
                let column = P + number * WIDTH + channel;
                add_scaled(&mut gradient[column], &branch, *input);
                direction[channel] += inner(&self.groups[column].values, &branch);
            }
        }
        for channel in (0..WIDTH).step_by(2) {
            let first = direction[channel] * *INPUT_SCALE;
            let second = direction[channel + 1] * *INPUT_SCALE;
            gradient[row[0] as usize][channel] += first;
            gradient[row[0] as usize][channel + 1] += second;
            gradient[row[1] as usize][channel] += second;
            gradient[row[1] as usize][channel + 1] += -first;
        }
    }

    pub(super) fn training(&self, rows: &[Row]) -> Evaluation {
        self.inspect_training(rows, |_, _| {})
    }

    pub(super) fn inspect_training(&self, rows: &[Row], mut inspect: impl FnMut(Row, &[Interval; P])) -> Evaluation {
        assert!(!rows.is_empty());
        let count = rows.len() as i128;
        let mut gradient = vec![ZERO; GROUPS];
        let mut loss = Interval::ZERO;
        let mut predictions = Predictions::default();
        for &row in rows {
            let trace = self.forward(row);
            inspect(row, &trace.logits);
            let answer = row[2] as usize;
            predictions.record(&trace.logits, answer);
            // Cancel the correct score exactly when its dominance is known.
            // Carrying independent copies through the logarithm would waste
            // most of the available precision on confident rows.
            let correct = trace.logits[answer];
            let dominant = trace
                .logits
                .iter()
                .enumerate()
                .all(|(class, score)| class == answer || score.upper() <= correct.lower());
            let peak = if dominant {
                correct
            } else {
                Interval::point(trace.logits.iter().map(|value| value.upper()).max().unwrap())
            };
            let masses: [Interval; P] = std::array::from_fn(|class| {
                if dominant && class == answer { Interval::ONE } else { (peak - trace.logits[class]).decay() }
            });
            let total = masses.iter().fold(Interval::ZERO, |sum, value| sum + *value);
            loss += total.logarithm() + if dominant { Interval::ZERO } else { peak - correct };
            let inverse = total.reciprocal();
            let mut errors = masses.map(|mass| mass * inverse);
            errors[answer] = if dominant { -(total - Interval::ONE) * inverse } else { errors[answer] - Interval::ONE };
            self.backward(row, &trace, errors, &mut gradient);
        }
        let gradient = self
            .groups
            .iter()
            .zip(gradient)
            .flat_map(|(group, direction)| group.pullback(&direction).map(|value| value.divide(count)))
            .collect();
        Evaluation { loss: loss.divide(count), gradient, predictions }
    }

    pub(super) fn predictions(&self, rows: &[Row]) -> Predictions {
        let mut predictions = Predictions::default();
        for &row in rows {
            predictions.record(&self.forward(row).logits, row[2] as usize);
        }
        predictions
    }
}

#[derive(Debug, Default)]
pub(super) struct Predictions {
    pub(super) correct: usize,
    pub(super) failed: usize,
    pub(super) unresolved: usize,
    pub(super) minimum: Option<Interval>,
}

impl Predictions {
    fn record(&mut self, logits: &[Interval; P], answer: usize) {
        let candidates = logits.iter().enumerate().filter(|(class, _)| *class != answer);
        let rival = Interval::new(
            candidates.clone().map(|(_, value)| value.lower()).max().unwrap(),
            candidates.map(|(_, value)| value.upper()).max().unwrap(),
        );
        let margin = logits[answer] - rival;
        if margin.lower() > 0 {
            self.correct += 1;
        } else if margin.upper() <= 0 {
            self.failed += 1;
        } else {
            self.unresolved += 1;
        }
        self.minimum = Some(match self.minimum {
            Some(before) => Interval::new(before.lower().min(margin.lower()), before.upper().min(margin.upper())),
            None => margin,
        });
    }
}

pub(super) struct Evaluation {
    pub(super) loss: Interval,
    pub(super) gradient: Vec<Interval>,
    pub(super) predictions: Predictions,
}
