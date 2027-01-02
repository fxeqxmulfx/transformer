//! Forward directional derivatives at one enclosed state. The direction
//! can itself be an interval, for example a full training gradient.
use super::{Enclosed, Interval, Network, P, Row};
use crate::Outcome;
use std::ops::{Add, AddAssign, Mul, Neg, Sub};

#[derive(Default, Clone, Copy)]
struct Tangent {
    value: Interval,
    slope: Interval,
}

impl From<Interval> for Tangent {
    fn from(value: Interval) -> Self {
        Self { value, slope: Interval::ZERO }
    }
}

impl Add for Tangent {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self { value: self.value + other.value, slope: self.slope + other.slope }
    }
}

impl AddAssign for Tangent {
    fn add_assign(&mut self, other: Self) {
        *self = *self + other;
    }
}

impl Neg for Tangent {
    type Output = Self;

    fn neg(self) -> Self {
        Self { value: -self.value, slope: -self.slope }
    }
}

impl Sub for Tangent {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        self + -other
    }
}

impl Mul for Tangent {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        Self { value: self.value * other.value, slope: self.slope * other.value + self.value * other.slope }
    }
}

impl Enclosed for Tangent {
    const ZERO: Self = Self { value: Interval::ZERO, slope: Interval::ZERO };

    fn divide(self, divisor: i128) -> Self {
        Self { value: self.value.divide(divisor), slope: self.slope.divide(divisor) }
    }

    fn square(self) -> Self {
        Self { value: self.value.square(), slope: (self.value * self.slope).times(2) }
    }

    fn inverse_root(self) -> Outcome<Self> {
        let value = self.value.inverse_root();
        Ok(Self { value, slope: -(self.slope * value * value.square()).divide(2) })
    }

    fn activation(self) -> (Self, Self) {
        let (value, derivative) = self.value.activation();
        let sigmoid = self.value.sigmoid();
        let bounded = self.value.divide(3).sigmoid().times(2) - Interval::ONE;
        let first = Interval::ONE - bounded.square();
        let sigmoid_first = sigmoid * (Interval::ONE - sigmoid);
        let second = -(bounded * first).divide(3) * sigmoid
            + (first * sigmoid_first).times(2)
            + bounded.times(6) * sigmoid_first * (Interval::ONE - sigmoid.times(2));
        (Self { value, slope: self.slope * derivative }, Self { value: derivative, slope: self.slope * second })
    }
}

pub(in crate::smoothness::enclosure) struct TangentModel(Network<Tangent>);

impl TangentModel {
    pub(in crate::smoothness::enclosure) fn new(weights: &[Interval], direction: &[Interval]) -> Outcome<Self> {
        if weights.len() != direction.len() {
            return Err("the direction must cover every weight".into());
        }
        let input: Vec<_> = weights.iter().zip(direction).map(|(&value, &slope)| Tangent { value, slope }).collect();
        Ok(Self(Network::try_new(&input)?))
    }

    pub(in crate::smoothness::enclosure) fn logits(&self, row: Row) -> Outcome<([Interval; P], [Interval; P])> {
        let logits = self.0.try_forward(row)?.logits;
        Ok((logits.map(|entry| entry.value), logits.map(|entry| entry.slope)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::smoothness::PARAMETERS;
    use crate::smoothness::enclosure::{SCALE, initial};

    #[test]
    fn a_zero_direction_preserves_the_forward_enclosure() -> Outcome {
        let weights = initial::weights(421);
        let row = [19, 36, 55];
        let model = TangentModel::new(&weights, &vec![Interval::ZERO; PARAMETERS])?;
        let (values, slopes) = model.logits(row)?;
        assert_eq!(Network::new(&weights).logits(row), values);
        assert_eq!(slopes, [Interval::ZERO; P]);
        Ok(())
    }

    #[test]
    fn the_tied_readout_contributes_a_direct_derivative() -> Outcome {
        let mut weights = vec![Interval::ZERO; PARAMETERS];
        weights[0] = Interval::ONE;
        let mut direction = vec![Interval::ZERO; PARAMETERS];
        direction[2 * super::super::WIDTH] = Interval::ONE;
        let (_, slopes) = TangentModel::new(&weights, &direction)?.logits([0, 1, 1])?;
        assert!(slopes[2].lower() > 1200 * SCALE && slopes[2].upper() < 1300 * SCALE);
        assert_eq!(slopes[0], Interval::ZERO);
        Ok(())
    }
}
