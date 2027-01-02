//! Closed intervals in units of 2⁻⁹⁶. No floating point operation is trusted
//! to round an endpoint. Out-of-range intermediates stop the check.
use std::ops::{Add, AddAssign, Mul, Neg, Sub};

pub(super) const PRECISION: u32 = 96;
pub(super) const SCALE: i128 = 1 << PRECISION;
const LIMIT: i128 = 1 << 122;
const LOW_MASK: i128 = (1 << 64) - 1;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct Interval {
    lower: i128,
    upper: i128,
}

// Write both inputs as signed high halves times 2⁶⁴ plus nonnegative low
// halves. The low product contributes its top half to the cross term.
// The signed right shift takes the floor even when the cross term is negative.
fn product_floor(left: i128, right: i128) -> i128 {
    let high_left = left >> 64;
    let low_left = left & LOW_MASK;
    let high_right = right >> 64;
    let low_right = right & LOW_MASK;
    let carry = ((low_left as u128 * low_right as u128) >> 64) as i128;
    let cross = high_left * low_right + high_right * low_left + carry;
    let leading = (high_left * high_right).checked_mul(1 << (128 - PRECISION)).expect("product outside working range");
    let rounded = leading.checked_add(cross >> (PRECISION - 64)).expect("product overflow");
    assert!((-LIMIT..=LIMIT).contains(&rounded));
    rounded
}

// Long division computes floor(2¹⁹² / denominator). The remainder is less
// than 2¹²², so four more bits always fit. Check the growing quotient.
fn inverse_floor(denominator: i128) -> i128 {
    assert!(denominator > 0);
    let numerator = 1_i128 << 120;
    let mut quotient = numerator / denominator;
    let mut remainder = numerator % denominator;
    for _ in 0..(2 * PRECISION - 120) / 4 {
        remainder *= 16;
        quotient = quotient.checked_mul(16).expect("reciprocal outside working range") + remainder / denominator;
        remainder %= denominator;
    }
    quotient
}

impl Interval {
    pub(super) const ZERO: Self = Self::point(0);
    pub(super) const ONE: Self = Self::point(SCALE);

    pub(super) const fn new(lower: i128, upper: i128) -> Self {
        assert!(lower >= -LIMIT && lower <= upper && upper <= LIMIT);
        Self { lower, upper }
    }

    pub(super) const fn point(units: i128) -> Self {
        Self::new(units, units)
    }

    pub(super) const fn lower(self) -> i128 {
        self.lower
    }

    pub(super) const fn upper(self) -> i128 {
        self.upper
    }

    pub(super) fn binary(value: f64) -> Self {
        assert!(value.is_finite() && value.abs() <= (1_u64 << 24) as f64);
        let bits = value.to_bits();
        let exponent = ((bits >> 52) & 2047) as i32;
        let mut significand = (bits & ((1 << 52) - 1)) as i128;
        if exponent > 0 {
            significand += 1 << 52;
        }
        let shift = exponent.max(1) - 1023 - 52 + PRECISION as i32;
        let positive = if shift >= 0 {
            Self::point(significand << shift)
        } else if shift <= -53 {
            Self::new(0, i128::from(significand != 0))
        } else {
            Self::new(significand >> -shift, -((-significand) >> -shift))
        };
        if value.is_sign_negative() { -positive } else { positive }
    }

    pub(super) fn expand(self, radius: i128) -> Self {
        assert!((0..=LIMIT).contains(&radius));
        Self::new(self.lower - radius, self.upper + radius)
    }

    pub(super) fn divide(self, denominator: i128) -> Self {
        assert!(denominator > 0);
        Self::new(self.lower.div_euclid(denominator), -(-self.upper).div_euclid(denominator))
    }

    pub(super) fn times(self, count: i128) -> Self {
        assert!(count >= 0);
        Self::new(self.lower.checked_mul(count).unwrap(), self.upper.checked_mul(count).unwrap())
    }

    pub(super) fn reciprocal(self) -> Self {
        assert!(self.lower > 0);
        Self::new(inverse_floor(self.upper), inverse_floor(self.lower).checked_add(1).unwrap())
    }

    pub(super) fn square(self) -> Self {
        if self.lower < 0 && self.upper > 0 {
            let largest = (-self.lower).max(self.upper);
            Self::new(0, -product_floor(-largest, largest))
        } else {
            self * self
        }
    }
}

impl Neg for Interval {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.upper, -self.lower)
    }
}

impl Add for Interval {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self::new(self.lower + other.lower, self.upper + other.upper)
    }
}

impl AddAssign for Interval {
    fn add_assign(&mut self, other: Self) {
        *self = *self + other;
    }
}

impl Sub for Interval {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        Self::new(self.lower - other.upper, self.upper - other.lower)
    }
}

impl Mul for Interval {
    type Output = Self;
    fn mul(self, other: Self) -> Self {
        let (left_low, left_high) = (self.lower, self.upper);
        let (right_low, right_high) = (other.lower, other.upper);
        let edges = |first, second, third: i128, fourth| {
            Self::new(product_floor(first, second), -product_floor(-third, fourth))
        };
        if left_low >= 0 {
            if right_low >= 0 {
                edges(left_low, right_low, left_high, right_high)
            } else if right_high <= 0 {
                edges(left_high, right_low, left_low, right_high)
            } else {
                edges(left_high, right_low, left_high, right_high)
            }
        } else if left_high <= 0 {
            if right_low >= 0 {
                edges(left_low, right_high, left_high, right_low)
            } else if right_high <= 0 {
                edges(left_high, right_high, left_low, right_low)
            } else {
                edges(left_low, right_high, left_low, right_low)
            }
        } else if right_low >= 0 {
            edges(left_low, right_high, left_high, right_high)
        } else if right_high <= 0 {
            edges(left_high, right_low, left_low, right_low)
        } else {
            Self::new(
                product_floor(left_low, right_high).min(product_floor(left_high, right_low)),
                -product_floor(-left_low, right_low).min(product_floor(-left_high, right_high)),
            )
        }
    }
}
