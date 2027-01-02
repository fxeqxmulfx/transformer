//! Taylor enclosures on a line with local coordinate in [-1,1].
//! The first three coefficients are evaluated at zero. The last encloses
//! the third derivative divided by six everywhere on the interval.
use super::segment::{differentiate, probabilities};
use super::{Enclosed, Interval, P, Row};
use crate::Outcome;
use std::ops::{Add, AddAssign, Mul, Neg, Sub};

#[derive(Clone, Copy, Default)]
struct Taylor {
    center: Interval,
    linear: Interval,
    quadratic: Interval,
    cubic: Interval,
}

/// Enclose a multiple by any number in [0,1].
fn one_sided(value: Interval) -> Interval {
    Interval::new(0.min(value.lower()), 0.max(value.upper()))
}

fn magnitude(value: Interval) -> i128 {
    (-value.lower()).max(value.upper())
}

impl Taylor {
    fn range(self) -> Interval {
        (self.center + one_sided(self.quadratic)).expand(magnitude(self.linear) + magnitude(self.cubic))
    }

    fn first(self) -> Interval {
        (self.linear + one_sided(self.cubic.times(3))).expand(2 * magnitude(self.quadratic))
    }

    fn half_second(self) -> Interval {
        self.quadratic.expand(3 * magnitude(self.cubic))
    }

    fn times(self, count: i128) -> Self {
        Self {
            center: self.center.times(count),
            linear: self.linear.times(count),
            quadratic: self.quadratic.times(count),
            cubic: self.cubic.times(count),
        }
    }

    fn product_cubic(self, other: Self) -> Interval {
        self.cubic * other.range()
            + self.half_second() * other.first()
            + self.first() * other.half_second()
            + self.range() * other.cubic
    }

    fn sigmoid(self) -> Self {
        let center = self.center.sigmoid();
        let first = center * (Interval::ONE - center);
        let second = first * (Interval::ONE - center.times(2));
        let sigmoid = self.range().sigmoid();
        let difference = Interval::ONE - sigmoid.times(2);
        let first_range = sigmoid * (Interval::ONE - sigmoid);
        let second_range = first_range * difference;
        let third_range = first_range * (difference.square() - first_range.times(2));
        let slope = self.first();
        Self {
            center,
            linear: first * self.linear,
            quadratic: first * self.quadratic + (second * self.linear.square()).divide(2),
            cubic: first_range * self.cubic
                + second_range * slope * self.half_second()
                + (third_range * slope.square() * slope).divide(6),
        }
    }
}

impl From<Interval> for Taylor {
    fn from(center: Interval) -> Self {
        Self { center, ..Self::ZERO }
    }
}

impl Add for Taylor {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self {
            center: self.center + other.center,
            linear: self.linear + other.linear,
            quadratic: self.quadratic + other.quadratic,
            cubic: self.cubic + other.cubic,
        }
    }
}

impl AddAssign for Taylor {
    fn add_assign(&mut self, other: Self) {
        *self = *self + other;
    }
}

impl Neg for Taylor {
    type Output = Self;

    fn neg(self) -> Self {
        Self { center: -self.center, linear: -self.linear, quadratic: -self.quadratic, cubic: -self.cubic }
    }
}

impl Sub for Taylor {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        self + -other
    }
}

impl Mul for Taylor {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        Self {
            center: self.center * other.center,
            linear: self.center * other.linear + self.linear * other.center,
            quadratic: self.center * other.quadratic + self.linear * other.linear + self.quadratic * other.center,
            cubic: self.product_cubic(other),
        }
    }
}

impl Enclosed for Taylor {
    const ZERO: Self =
        Self { center: Interval::ZERO, linear: Interval::ZERO, quadratic: Interval::ZERO, cubic: Interval::ZERO };

    fn divide(self, divisor: i128) -> Self {
        Self {
            center: self.center.divide(divisor),
            linear: self.linear.divide(divisor),
            quadratic: self.quadratic.divide(divisor),
            cubic: self.cubic.divide(divisor),
        }
    }

    fn square(self) -> Self {
        Self {
            center: self.center.square(),
            linear: (self.center * self.linear).times(2),
            quadratic: self.linear.square() + (self.center * self.quadratic).times(2),
            cubic: (self.range() * self.cubic + self.first() * self.half_second()).times(2),
        }
    }

    fn inverse_root(self) -> Outcome<Self> {
        let range = self.range();
        if range.lower() <= 0 {
            return Err("unresolved Taylor normalization, increase subdivisions".into());
        }
        let center = self.center.inverse_root();
        let inverse = center.square();
        let linear_ratio = self.linear * inverse;
        let quadratic_ratio = self.quadratic * inverse;
        // Expand (1 + change / value)^(-1/2) with coefficients
        // -1/2, 3/8, -5/16. Here the cubic is needed at every point.
        let root_range = range.inverse_root();
        let reciprocal = root_range.square();
        let first = self.first() * reciprocal;
        let second = self.half_second() * reciprocal;
        let third = self.cubic * reciprocal;
        Ok(Self {
            center,
            linear: -(center * linear_ratio).divide(2),
            quadratic: center * (linear_ratio.square().times(3).divide(8) - quadratic_ratio.divide(2)),
            cubic: root_range
                * ((first * second).times(3).divide(4)
                    - third.divide(2)
                    - (first.square() * first).times(5).divide(16)),
        })
    }

    fn activation(self) -> (Self, Self) {
        let one = Self::from(Interval::ONE);
        let sigmoid = self.sigmoid();
        let bounded = self.divide(3).sigmoid().times(2) - one;
        let output = bounded.times(6) * sigmoid;
        (output, (one - bounded.square()) * sigmoid + output * (one - sigmoid))
    }
}

/// The coefficients of p' follow from p' = p (d - mean(d)) where
/// d is the logit derivative relative to the answer. Compute orders
/// zero through two at the center, then the cubic on the entire line.
fn softmax(logits: &[Taylor; P], answer: usize, entire: bool) -> Outcome<[Taylor; P]> {
    let values = probabilities(&logits.map(|value| if entire { value.range() } else { value.center }))?;
    let mut slopes = logits.map(|value| if entire { value.first() } else { value.linear });
    let mut second = logits.map(|value| if entire { value.half_second() } else { value.quadratic });
    let mut third = logits.map(|value| value.cubic);
    for coefficients in [&mut slopes, &mut second, &mut third] {
        let correct = coefficients[answer];
        for element in coefficients.iter_mut() {
            *element = *element - correct;
        }
        coefficients[answer] = Interval::ZERO;
    }
    let mut result = values.map(Taylor::from);
    let mut mean = Interval::ZERO;
    for class in 0..P {
        mean += values[class] * slopes[class];
    }
    let mut first_mean = Interval::ZERO;
    for class in 0..P {
        let linear = values[class] * (slopes[class] - mean);
        result[class].linear = linear;
        first_mean += linear * slopes[class] + values[class] * second[class].times(2);
    }
    let mut quadratic_mean = Interval::ZERO;
    for class in 0..P {
        let linear = result[class].linear;
        let quadratic =
            (linear * (slopes[class] - mean) + values[class] * (second[class].times(2) - first_mean)).divide(2);
        result[class].quadratic = quadratic;
        if entire {
            quadratic_mean +=
                quadratic * slopes[class] + linear * second[class].times(2) + values[class] * third[class].times(3);
        }
    }
    if entire {
        for class in 0..P {
            result[class].cubic = (result[class].quadratic * (slopes[class] - mean)
                + result[class].linear * (second[class].times(2) - first_mean)
                + values[class] * (third[class].times(3) - quadratic_mean))
                .divide(3);
        }
    }
    Ok(result)
}

fn errors(logits: &[Taylor; P], answer: usize) -> Outcome<[Taylor; P]> {
    let mut result = softmax(logits, answer, false)?;
    let ranges = softmax(logits, answer, true)?;
    result[answer] = Taylor::ZERO;
    for class in 0..P {
        if class != answer {
            result[class].cubic = ranges[class].cubic;
            result[answer] += -result[class];
        }
    }
    Ok(result)
}

pub(in crate::smoothness::enclosure) fn taylor_gradient(
    center: &[Interval],
    direction: &[Interval],
    rows: &[Row],
) -> Outcome<(Vec<Interval>, Vec<Interval>)> {
    assert_eq!(center.len(), direction.len());
    assert!(!rows.is_empty());
    let input: Vec<_> =
        center.iter().zip(direction).map(|(&center, &linear)| Taylor { center, linear, ..Taylor::ZERO }).collect();
    Ok(differentiate(&input, rows, errors)?.into_iter().map(|value| (value.center, value.first())).unzip())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::smoothness::enclosure::SCALE;

    fn covers(actual: Interval, expected: Interval) {
        assert!(actual.lower() <= expected.upper() && actual.upper() >= expected.lower());
    }

    #[test]
    fn cubic_polynomial_and_its_derivatives_are_enclosed_at_both_ends() {
        let position = Taylor { linear: Interval::ONE, ..Taylor::ZERO };
        let polynomial = position * position.square() - position.square().times(2) + position;
        assert_eq!(polynomial.center, Interval::ZERO);
        assert_eq!(polynomial.linear, Interval::ONE);
        assert_eq!(polynomial.quadratic, -Interval::ONE.times(2));
        assert_eq!(polynomial.cubic, Interval::ONE);
        for sign in [-1, 1] {
            covers(polynomial.range(), Interval::point((2 * sign - 2) * SCALE));
            covers(polynomial.first(), Interval::point((4 - 4 * sign) * SCALE));
            covers(polynomial.half_second(), Interval::point((3 * sign - 2) * SCALE));
        }
    }

    #[test]
    fn nonlinearities_include_their_exact_central_coefficients() {
        let direction = Interval::ONE.divide(8);
        let position = Taylor { linear: direction, ..Taylor::ZERO };
        let sigmoid = position.sigmoid();
        covers(sigmoid.center, Interval::ONE.divide(2));
        covers(sigmoid.linear, direction.divide(4));
        covers(sigmoid.quadratic, Interval::ZERO);
        covers(sigmoid.cubic, -(direction.square() * direction).divide(48));
        assert!(position.inverse_root().is_err());
        let root = (Taylor::from(Interval::ONE) + position).inverse_root().unwrap();
        covers(root.center, Interval::ONE);
        covers(root.linear, -direction.divide(2));
        covers(root.quadratic, direction.square().times(3).divide(8));
        covers(root.cubic, -(direction.square() * direction).times(5).divide(16));
        let (output, derivative) = position.activation();
        covers(output.linear, direction.divide(2));
        covers(output.quadratic, direction.square().divide(4));
        covers(derivative.center, Interval::ONE.divide(2));
        covers(derivative.linear, direction.divide(2));
        covers(derivative.quadratic, -direction.square().divide(72));
    }

    #[test]
    fn common_logit_shifts_drop_out_of_all_softmax_derivatives() {
        let logits = [Taylor {
            center: Interval::ONE,
            linear: Interval::ONE.divide(4),
            quadratic: -Interval::ONE.divide(8),
            cubic: Interval::ONE.divide(32),
        }; P];
        let changes = errors(&logits, 27).unwrap();
        for (class, change) in changes.iter().enumerate() {
            let probability = Interval::ONE.divide(P as i128);
            let expected = if class == 27 { probability - Interval::ONE } else { probability };
            covers(change.center, expected);
            assert_eq!(change.linear, Interval::ZERO);
            assert_eq!(change.quadratic, Interval::ZERO);
            covers(change.cubic, Interval::ZERO);
        }
    }
}
