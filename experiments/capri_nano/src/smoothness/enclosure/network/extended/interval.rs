//! Directed arithmetic on closed intervals in units of 2⁻¹⁹².
use super::super::{Enclosed, Interval, Scalar};
use super::fixed::Fixed;
use crate::Outcome;
use std::ops::{Add, AddAssign, Mul, Neg, Sub};
use std::sync::LazyLock;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct Wide {
    pub(super) lower: Fixed,
    pub(super) upper: Fixed,
}

impl Wide {
    pub(super) const fn exact(value: Fixed) -> Self {
        Self { lower: value, upper: value }
    }

    pub(super) fn new(lower: Fixed, upper: Fixed) -> Self {
        assert!(lower <= upper);
        Self { lower, upper }
    }

    pub(super) fn binary(value: f64) -> Self {
        let (lower, upper) = Fixed::positive_binary(value.abs());
        let interval = Self::new(lower, upper);
        if value.is_sign_negative() { -interval } else { interval }
    }

    pub(super) fn short(self) -> Interval {
        Interval::new(self.lower.short_floor(), -(-self.upper).short_floor())
    }
}

impl From<Interval> for Wide {
    fn from(interval: Interval) -> Self {
        Self::new(Fixed::from_short(interval.lower()), Fixed::from_short(interval.upper()))
    }
}

impl Scalar for Wide {
    type Endpoint = Fixed;
    const ONE: Self = Self::exact(Fixed::ONE);
    const TANGENT_TERMS: i128 = 42;
    const DIRECTION_TERMS: i128 = 31;

    fn upper(self) -> Fixed {
        self.upper
    }
    fn lower(self) -> Fixed {
        self.lower
    }
    fn point(value: Fixed) -> Self {
        Self::exact(value)
    }
    fn expand_unit(self) -> Self {
        Self::new(self.lower - Fixed::UNIT, self.upper + Fixed::UNIT)
    }
    fn times(self, count: i128) -> Self {
        let count = u64::try_from(count).expect("nonnegative small multiplier");
        Self::new(self.lower.times(count), self.upper.times(count))
    }
    fn logarithm(self) -> Self {
        self.logarithm_range()
    }
    fn decay(self) -> Self {
        self.decay_range()
    }
    fn reciprocal(self) -> Self {
        self.inverse_range(false)
    }
}

impl Enclosed for Wide {
    const ZERO: Self = Self::exact(Fixed::ZERO);
    fn input_scale() -> Self {
        static SCALE: LazyLock<Wide> = LazyLock::new(|| Wide::ONE.times(2).inverse_range(true));
        *SCALE
    }

    fn divide(self, divisor: i128) -> Self {
        let divisor = u64::try_from(divisor).expect("positive small divisor");
        Self::new(self.lower.divide(divisor, false), self.upper.divide(divisor, true))
    }

    fn square(self) -> Self {
        if self.lower < Fixed::ZERO && self.upper > Fixed::ZERO {
            let largest = (-self.lower).max(self.upper);
            Self::new(Fixed::ZERO, largest.product(largest, true))
        } else {
            self * self
        }
    }

    fn inverse_root(self) -> Outcome<Self> {
        if self.lower <= Fixed::ZERO {
            return Err("cannot enclose a positive inverse root".into());
        }
        Ok(self.inverse_range(true))
    }

    fn activation(self) -> (Self, Self) {
        let sigmoid = self.sigmoid();
        let bounded = self.divide(3).sigmoid().times(2) - Self::ONE;
        let output = bounded.times(6) * sigmoid;
        let derivative = (Self::ONE - bounded.square()) * sigmoid + output * (Self::ONE - sigmoid);
        (output, derivative)
    }
}

impl Neg for Wide {
    type Output = Self;

    fn neg(self) -> Self {
        Self::new(-self.upper, -self.lower)
    }
}

impl Add for Wide {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self::new(self.lower + other.lower, self.upper + other.upper)
    }
}

impl AddAssign for Wide {
    fn add_assign(&mut self, other: Self) {
        *self = *self + other;
    }
}

impl Sub for Wide {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        Self::new(self.lower - other.upper, self.upper - other.lower)
    }
}

impl Mul for Wide {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        let (left_low, left_high) = (self.lower, self.upper);
        let (right_low, right_high) = (other.lower, other.upper);
        let edges = |first: Fixed, second, third: Fixed, fourth| {
            Self::new(first.product(second, false), third.product(fourth, true))
        };
        if left_low >= Fixed::ZERO {
            if right_low >= Fixed::ZERO {
                edges(left_low, right_low, left_high, right_high)
            } else if right_high <= Fixed::ZERO {
                edges(left_high, right_low, left_low, right_high)
            } else {
                edges(left_high, right_low, left_high, right_high)
            }
        } else if left_high <= Fixed::ZERO {
            if right_low >= Fixed::ZERO {
                edges(left_low, right_high, left_high, right_low)
            } else if right_high <= Fixed::ZERO {
                edges(left_high, right_high, left_low, right_low)
            } else {
                edges(left_low, right_high, left_low, right_low)
            }
        } else if right_low >= Fixed::ZERO {
            edges(left_low, right_high, left_high, right_high)
        } else if right_high <= Fixed::ZERO {
            edges(left_high, right_low, left_low, right_low)
        } else {
            Self::new(
                left_low.product(right_high, false).min(left_high.product(right_low, false)),
                left_low.product(right_low, true).max(left_high.product(right_high, true)),
            )
        }
    }
}
