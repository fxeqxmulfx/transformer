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
type Vector<Value = Interval> = [Value; WIDTH];
static INPUT_SCALE: LazyLock<Interval> = LazyLock::new(|| Interval::point(2 * SCALE).inverse_root());

mod extended;
pub(in crate::smoothness) use extended::report as extended_report;
mod mean;
pub(in crate::smoothness) use mean::report as mean_forward;
mod segment;
pub(super) use segment::line_gradient;
mod tangent;
pub(super) use tangent::TangentModel;
mod taylor;
use std::ops::{Add, AddAssign, Mul, Neg, Sub};
pub(super) use taylor::taylor_gradient;

/// The same full forward and adjoint passes accept either a real
/// interval or an interval carrying a derivative along a segment.
pub(super) trait Enclosed:
    Copy
    + Default
    + From<Interval>
    + Add<Output = Self>
    + AddAssign
    + Mul<Output = Self>
    + Neg<Output = Self>
    + Sub<Output = Self>
{
    const ZERO: Self;
    fn input_scale() -> Self {
        Self::from(*INPUT_SCALE)
    }
    fn divide(self, divisor: i128) -> Self;
    fn square(self) -> Self;
    fn inverse_root(self) -> Outcome<Self>;
    fn activation(self) -> (Self, Self);
}

impl Enclosed for Interval {
    const ZERO: Self = Interval::ZERO;

    fn divide(self, divisor: i128) -> Self {
        self.divide(divisor)
    }
    fn square(self) -> Self {
        self.square()
    }
    fn inverse_root(self) -> Outcome<Self> {
        Ok(self.inverse_root())
    }
    fn activation(self) -> (Self, Self) {
        self.activation()
    }
}

fn inner<Value: Enclosed>(left: &Vector<Value>, right: &Vector<Value>) -> Value {
    let mut result = Value::ZERO;
    for (first, second) in left.iter().zip(right) {
        result += *first * *second;
    }
    result
}

fn add_scaled<Value: Enclosed>(destination: &mut Vector<Value>, source: &Vector<Value>, coefficient: Value) {
    for (total, value) in destination.iter_mut().zip(source) {
        *total += *value * coefficient;
    }
}

#[derive(Clone, Copy, Default)]
struct Normalization<Value> {
    values: Vector<Value>,
    inverse: Value,
    divisor: i128,
}

impl<Value: Enclosed> Normalization<Value> {
    fn new(values: Vector<Value>, divisor: i128) -> Outcome<Self> {
        Self::with_offset(values, divisor, Value::from(Interval::ONE).divide(100_000))
    }

    fn with_offset(values: Vector<Value>, divisor: i128, offset: Value) -> Outcome<Self> {
        let mut square = Value::ZERO;
        for value in values {
            square += value.square();
        }
        let inverse = (square.divide(divisor) + offset).inverse_root()?;
        Ok(Self { values: values.map(|value| value * inverse), inverse, divisor })
    }

    fn pullback(&self, direction: &Vector<Value>) -> Vector<Value> {
        let radial = inner(direction, &self.values).divide(self.divisor);
        std::array::from_fn(|index| self.inverse * (direction[index] - self.values[index] * radial))
    }
}

#[derive(Clone, Copy, Default)]
struct Layer<Value> {
    input: Vector<Value>,
    derivative: Vector<Value>,
    branch: Normalization<Value>,
}

struct Trace<Value> {
    layers: [Layer<Value>; DEPTH],
    state: Vector<Value>,
    logits: [Value; P],
}

pub(super) struct Network<Value = Interval> {
    groups: Vec<Normalization<Value>>,
}

impl<Value: Enclosed> Network<Value> {
    fn try_new(weights: &[Value]) -> Outcome<Self> {
        Self::from_groups(weights, Value::from(Interval::ONE).divide(100_000))
    }

    fn from_groups(weights: &[Value], offset: Value) -> Outcome<Self> {
        assert_eq!(weights.len(), PARAMETERS);
        assert_eq!(PARAMETERS, WIDTH * GROUPS);
        let groups = weights
            .as_chunks::<WIDTH>()
            .0
            .iter()
            .enumerate()
            .map(|(index, group)| Normalization::with_offset(*group, if index < P { WIDTH as i128 } else { 1 }, offset))
            .collect::<Outcome<Vec<_>>>()?;
        Ok(Self { groups })
    }

    fn try_forward(&self, row: Row) -> Outcome<Trace<Value>> {
        let left = &self.groups[row[0] as usize].values;
        let right = &self.groups[row[1] as usize].values;
        let mut state = [Value::ZERO; WIDTH];
        for channel in (0..WIDTH).step_by(2) {
            state[channel] = (left[channel] - right[channel + 1]) * Value::input_scale();
            state[channel + 1] = (left[channel + 1] + right[channel]) * Value::input_scale();
        }
        let mut layers = [Layer::default(); DEPTH];
        for (number, layer) in layers.iter_mut().enumerate() {
            layer.input = state;
            let mut projection = [Value::ZERO; WIDTH];
            for (column, value) in self.groups[P + number * WIDTH..].iter().zip(state) {
                add_scaled(&mut projection, &column.values, value);
            }
            for (value, derivative) in projection.iter_mut().zip(&mut layer.derivative) {
                (*value, *derivative) = value.activation();
            }
            layer.branch = Normalization::new(projection, WIDTH as i128)?;
            add_scaled(&mut state, &layer.branch.values, Value::from(Interval::point(SCALE / 2)));
        }
        let logits = std::array::from_fn(|class| inner(&self.groups[class].values, &state));
        Ok(Trace { layers, state, logits })
    }

    fn backward(&self, row: Row, trace: &Trace<Value>, errors: [Value; P], gradient: &mut [Vector<Value>]) {
        let mut direction = [Value::ZERO; WIDTH];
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
            let first = direction[channel] * Value::input_scale();
            let second = direction[channel + 1] * Value::input_scale();
            gradient[row[0] as usize][channel] += first;
            gradient[row[0] as usize][channel + 1] += second;
            gradient[row[1] as usize][channel] += second;
            gradient[row[1] as usize][channel + 1] += -first;
        }
    }

    fn finish_gradient(&self, gradient: Vec<Vector<Value>>, count: i128) -> Vec<Value> {
        self.groups
            .iter()
            .zip(gradient)
            .flat_map(|(group, direction)| group.pullback(&direction).map(|value| value.divide(count)))
            .collect()
    }
}

/// Scalar operators used by the real initialization and cross entropy.
/// Both precisions use exactly the same draw, loss and pullback formulas.
pub(super) trait Scalar: Enclosed {
    type Endpoint: Ord + Copy;
    const ONE: Self;
    const TANGENT_TERMS: i128;
    const DIRECTION_TERMS: i128;
    fn upper(self) -> Self::Endpoint;
    fn lower(self) -> Self::Endpoint;
    fn point(value: Self::Endpoint) -> Self;
    fn expand_unit(self) -> Self;
    fn times(self, count: i128) -> Self;
    fn logarithm(self) -> Self;
    fn decay(self) -> Self;
    fn reciprocal(self) -> Self;
}

impl Scalar for Interval {
    type Endpoint = i128;
    const ONE: Self = Self::ONE;
    const TANGENT_TERMS: i128 = 20;
    const DIRECTION_TERMS: i128 = 17;
    fn upper(self) -> i128 {
        self.upper()
    }
    fn lower(self) -> i128 {
        self.lower()
    }
    fn point(value: i128) -> Self {
        Self::point(value)
    }
    fn expand_unit(self) -> Self {
        self.expand(1)
    }
    fn times(self, count: i128) -> Self {
        self.times(count)
    }
    fn logarithm(self) -> Self {
        self.logarithm()
    }
    fn decay(self) -> Self {
        self.decay()
    }
    fn reciprocal(self) -> Self {
        self.reciprocal()
    }
}

impl<Value: Scalar> Network<Value> {
    fn evaluate(&self, rows: &[Row], mut inspect: impl FnMut(Row, &[Value; P])) -> Outcome<(Value, Vec<Value>)> {
        assert!(!rows.is_empty());
        let count = rows.len() as i128;
        let mut gradient = vec![[Value::ZERO; WIDTH]; GROUPS];
        let mut loss = Value::ZERO;
        for &row in rows {
            let trace = self.try_forward(row)?;
            inspect(row, &trace.logits);
            let answer = row[2] as usize;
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
                Value::point(trace.logits.iter().map(|value| value.upper()).max().unwrap())
            };
            let masses: [Value; P] = std::array::from_fn(|class| {
                if dominant && class == answer { Value::ONE } else { (peak - trace.logits[class]).decay() }
            });
            let total = masses.iter().fold(Value::ZERO, |sum, value| sum + *value);
            if total.lower() <= Value::ZERO.lower() {
                return Err("the softmax enclosure no longer proves positive mass".into());
            }
            loss += total.logarithm() + if dominant { Value::ZERO } else { peak - correct };
            let inverse = total.reciprocal();
            let mut errors = masses.map(|mass| mass * inverse);
            errors[answer] = if dominant { -(total - Value::ONE) * inverse } else { errors[answer] - Value::ONE };
            self.backward(row, &trace, errors, &mut gradient);
        }
        let gradient = self.finish_gradient(gradient, count);
        Ok((loss.divide(count), gradient))
    }
}

impl Network {
    pub(super) fn new(weights: &[Interval]) -> Self {
        Self::try_new(weights).expect("ordinary intervals have nonnegative squares and positive epsilon")
    }

    fn forward(&self, row: Row) -> Trace<Interval> {
        self.try_forward(row).expect("internal normalizations have positive epsilon")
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
        Self::from_groups(weights, Interval::ZERO)
    }

    pub(super) fn rival_gap(&self, row: Row, rival: usize) -> Interval {
        let logits = self.logits(row);
        logits[rival] - logits[row[2] as usize]
    }

    /// Pull back the difference of the true class and one rival through
    /// both uses of the same table. No training pass uses this direction.
    pub(super) fn margin_gradient(&self, row: Row, rival: usize) -> Vec<Interval> {
        assert!(rival < P && rival != row[2] as usize);
        let mut cotangent = [Interval::ZERO; P];
        cotangent[row[2] as usize] = Interval::ONE;
        cotangent[rival] = -Interval::ONE;
        let mut partials = vec![[Interval::ZERO; WIDTH]; GROUPS];
        self.backward(row, &self.forward(row), cotangent, &mut partials);
        self.finish_gradient(partials, 1)
    }

    pub(super) fn logits(&self, row: Row) -> [Interval; P] {
        self.forward(row).logits
    }

    pub(super) fn training(&self, rows: &[Row]) -> Evaluation {
        self.inspect_training(rows, |_, _| {})
    }

    pub(super) fn inspect_training(&self, rows: &[Row], mut inspect: impl FnMut(Row, &[Interval; P])) -> Evaluation {
        let mut predictions = Predictions::default();
        let (loss, gradient) = self
            .evaluate(rows, |row, logits| {
                inspect(row, logits);
                predictions.record(logits, row[2] as usize);
            })
            .expect("training interval must resolve a positive softmax mass");
        Evaluation { loss, gradient, predictions }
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
