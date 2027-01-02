//! Mean value enclosures on one line segment, parametrized by -1 ≤ position ≤ 1.
//! The center need not be exact. The slope encloses every derivative,
//! so center plus or minus the largest absolute slope covers the segment.
use super::{Enclosed, GROUPS, Interval, Network, P, Row, WIDTH};
use crate::Outcome;
use std::ops::{Add, AddAssign, Mul, Neg, Sub};

#[derive(Clone, Copy, Default)]
struct Line {
    center: Interval,
    slope: Interval,
}

impl Line {
    fn range(self) -> Interval {
        self.center.expand((-self.slope.lower()).max(self.slope.upper()))
    }

    fn product_slope(self, other: Self) -> Interval {
        self.slope * other.range() + self.range() * other.slope
    }
}

impl From<Interval> for Line {
    fn from(center: Interval) -> Self {
        Self { center, slope: Interval::ZERO }
    }
}

impl Add for Line {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self { center: self.center + other.center, slope: self.slope + other.slope }
    }
}

impl AddAssign for Line {
    fn add_assign(&mut self, other: Self) {
        *self = *self + other;
    }
}

impl Neg for Line {
    type Output = Self;

    fn neg(self) -> Self {
        Self { center: -self.center, slope: -self.slope }
    }
}

impl Sub for Line {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        self + -other
    }
}

impl Mul for Line {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        Self { center: self.center * other.center, slope: self.product_slope(other) }
    }
}

impl Enclosed for Line {
    const ZERO: Self = Self { center: Interval::ZERO, slope: Interval::ZERO };

    fn divide(self, divisor: i128) -> Self {
        Self { center: self.center.divide(divisor), slope: self.slope.divide(divisor) }
    }

    fn square(self) -> Self {
        Self { center: self.center.square(), slope: (self.range() * self.slope).times(2) }
    }

    fn inverse_root(self) -> Outcome<Self> {
        let range = self.range();
        if range.lower() <= 0 {
            return Err("unresolved normalization on a segment, increase subdivisions".into());
        }
        let inverse = range.inverse_root();
        let slope = -(self.slope * inverse * inverse.square()).divide(2);
        Ok(Self { center: self.center.inverse_root(), slope })
    }

    fn activation(self) -> (Self, Self) {
        let (center, derivative) = self.center.activation();
        let range = self.range();
        let sigmoid = range.sigmoid();
        let bounded = range.divide(3).sigmoid().times(2) - Interval::ONE;
        let first = Interval::ONE - bounded.square();
        let second = -(bounded * first).divide(3);
        let sigmoid_first = sigmoid * (Interval::ONE - sigmoid);
        let sigmoid_second = sigmoid_first * (Interval::ONE - sigmoid.times(2));
        let output_first = first * sigmoid + bounded.times(6) * sigmoid_first;
        let output_second = second * sigmoid + (first * sigmoid_first).times(2) + bounded.times(6) * sigmoid_second;
        (
            Self { center, slope: output_first * self.slope },
            Self { center: derivative, slope: output_second * self.slope },
        )
    }
}

pub(super) fn probabilities(scores: &[Interval; P]) -> Outcome<[Interval; P]> {
    let peak = Interval::point(scores.iter().map(|value| value.upper()).max().unwrap());
    let mass = scores.map(|score| (peak - score).decay());
    let total = mass.iter().fold(Interval::ZERO, |sum, &value| sum + value);
    if total.lower() <= 0 {
        return Err("unresolved softmax on a segment, increase subdivisions".into());
    }
    let inverse = total.reciprocal();
    Ok(mass.map(|value| value * inverse))
}

/// Differentiate the softmax after subtracting the correct logit.
/// Both the correct-class error and its slope are the negative sums
/// of their rivals. This avoids a subtraction near one.
fn errors(logits: &[Line; P], answer: usize) -> Outcome<[Line; P]> {
    let centers = probabilities(&logits.map(|value| value.center))?;
    let ranges = probabilities(&logits.map(|value| value.range()))?;
    let mut differences = logits.map(|value| value.slope - logits[answer].slope);
    differences[answer] = Interval::ZERO;
    let mut mean = Interval::ZERO;
    for (probability, difference) in ranges.iter().zip(differences) {
        mean += *probability * difference;
    }
    let mut result = [Line::ZERO; P];
    for class in 0..P {
        if class != answer {
            let error = Line { center: centers[class], slope: ranges[class] * (differences[class] - mean) };
            result[class] = error;
            result[answer] += -error;
        }
    }
    Ok(result)
}

/// Return the gradient at the center and its derivative over the entire line
/// center + position * direction, including both uses of the tied table.
pub(in crate::smoothness::enclosure) fn line_gradient(
    center: &[Interval],
    direction: &[Interval],
    rows: &[Row],
) -> Outcome<(Vec<Interval>, Vec<Interval>)> {
    assert_eq!(center.len(), direction.len());
    assert!(!rows.is_empty());
    let input: Vec<_> = center.iter().zip(direction).map(|(&center, &slope)| Line { center, slope }).collect();
    Ok(differentiate(&input, rows, errors)?.into_iter().map(|value| (value.center, value.slope)).unzip())
}

pub(super) fn differentiate<Value: Enclosed>(
    input: &[Value],
    rows: &[Row],
    softmax_errors: impl Fn(&[Value; P], usize) -> Outcome<[Value; P]>,
) -> Outcome<Vec<Value>> {
    let network = Network::try_new(input)?;
    let mut gradient = vec![[Value::ZERO; WIDTH]; GROUPS];
    for &row in rows {
        let trace = network.try_forward(row)?;
        let changes = softmax_errors(&trace.logits, row[2] as usize)?;
        network.backward(row, &trace, changes, &mut gradient);
    }
    Ok(network.finish_gradient(gradient, rows.len() as i128))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activation_and_normalization_have_the_expected_derivatives_at_zero_and_one() {
        let covers = |enclosure: Interval, value: Interval| {
            assert!(enclosure.lower() <= value.upper() && value.lower() <= enclosure.upper());
            assert!(enclosure.upper() - enclosure.lower() < 256);
        };
        let direction = Interval::ONE;
        let (output, derivative) = Line { center: Interval::ZERO, slope: direction }.activation();
        covers(output.center, Interval::ZERO);
        covers(derivative.center, Interval::ONE.divide(2));
        // For a nonzero interval use the secants inside the covered domain.
        assert!(output.slope.lower() <= Interval::ONE.divide(2).lower());
        assert!(output.slope.upper() >= Interval::ONE.divide(2).upper());
        assert!(derivative.slope.lower() <= Interval::ONE.divide(2).lower());
        assert!(derivative.slope.upper() >= Interval::ONE.divide(2).upper());
        assert!(Line { center: Interval::ONE, slope: Interval::ONE }.inverse_root().is_err());
        let tiny = Line { center: Interval::ONE, slope: Interval::point(2) }.inverse_root().unwrap();
        covers(tiny.center, Interval::ONE);
        covers(tiny.slope, Interval::point(-1));
    }

    #[test]
    fn errors_and_derivatives_conserve_probability_mass() {
        let logits = std::array::from_fn(|index| Line {
            center: Interval::point((index as i128 - 48) * (super::super::SCALE / 8)),
            slope: Interval::point((index as i128 - 48) * (super::super::SCALE >> 30)),
        });
        let errors = errors(&logits, 96).unwrap();
        let total = errors.iter().fold(Line::ZERO, |sum, &error| sum + error);
        for value in [total.center, total.slope] {
            assert!(value.lower() <= 0 && value.upper() >= 0);
        }
        assert!(errors[0].slope.upper() < 0);
        assert!(errors[96].slope.lower() > 0);
    }
}
