//! Signed integers in units of 2^-192. Each argument has magnitude at
//! most 2^56 in real units. The integer part of a product is checked
//! before narrowing and every discarded bit affects directed rounding.
use std::ops::{Add, Neg, Sub};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Ord, PartialOrd)]
pub(super) struct Fixed {
    upper: i128,
    lower: u128,
}

impl Fixed {
    pub(super) const ZERO: Self = Self::integer(0);
    pub(super) const UNIT: Self = Self { upper: 0, lower: 1 };
    pub(super) const ONE: Self = Self::integer(1);

    const fn new(upper: i128, lower: u128) -> Self {
        assert!(upper >= -(1 << 120) && upper < 1 << 120);
        Self { upper, lower }
    }

    pub(super) const fn integer(value: i64) -> Self {
        Self::new((value as i128) << 64, 0)
    }

    pub(super) fn from_short(units: i128) -> Self {
        Self::new(units >> 32, (units as u128) << 96)
    }

    pub(super) fn short_floor(self) -> i128 {
        self.upper.checked_mul(1 << 32).expect("outside short report range") + (self.lower >> 96) as i128
    }

    pub(super) fn approximate(self) -> f64 {
        if self < Self::ZERO {
            return -(-self).approximate();
        }
        self.upper as f64 * 2_f64.powi(-64) + self.lower as f64 * 2_f64.powi(-192)
    }

    pub(super) fn positive_binary(value: f64) -> (Self, Self) {
        assert!(value.is_finite() && (0.0..=2_f64.powi(54)).contains(&value));
        let bits = value.to_bits();
        let exponent = ((bits >> 52) & 2047) as i32;
        let significand = u128::from(bits & ((1 << 52) - 1)) + if exponent == 0 { 0 } else { 1 << 52 };
        let shift = exponent.max(1) - 1023 - 52 + 192;
        if shift < 0 {
            let lower = significand.checked_shr((-shift) as u32).unwrap_or(0);
            let remainder = lower.checked_shl((-shift) as u32).unwrap_or(0) != significand;
            return (Self::new(0, lower), Self::new(0, lower + u128::from(remainder)));
        }
        let exact = if shift >= 128 {
            Self::new((significand << (shift - 128)) as i128, 0)
        } else {
            Self::new(significand.checked_shr((128 - shift) as u32).unwrap_or(0) as i128, significand << shift)
        };
        (exact, exact)
    }

    fn magnitude(self) -> [u64; 4] {
        let positive = if self < Self::ZERO { -self } else { self };
        [positive.lower as u64, (positive.lower >> 64) as u64, positive.upper as u64, (positive.upper >> 64) as u64]
    }

    fn rounded(digits: [u64; 4], negative: bool, discarded: bool, upward: bool) -> Self {
        let upper = (i128::from(digits[3]) << 64) | i128::from(digits[2]);
        let lower = (u128::from(digits[1]) << 64) | u128::from(digits[0]);
        assert!(digits[3] < (1 << 56));
        let mut value = Self::new(upper, lower);
        if discarded && negative != upward {
            value = value + Self::UNIT;
        }
        if negative { -value } else { value }
    }

    pub(super) fn divide(self, denominator: u64, upward: bool) -> Self {
        assert_ne!(denominator, 0);
        let mut digits = self.magnitude();
        let mut remainder = 0_u128;
        for word in digits.iter_mut().rev() {
            let current = (remainder << 64) | u128::from(*word);
            *word = (current / u128::from(denominator)) as u64;
            remainder = current % u128::from(denominator);
        }
        Self::rounded(digits, self < Self::ZERO, remainder != 0, upward)
    }

    pub(super) fn product(self, other: Self, upward: bool) -> Self {
        let negative = (self < Self::ZERO) != (other < Self::ZERO);
        let left = self.magnitude();
        let right = other.magnitude();
        let mut product = [0_u64; 8];
        for (row, &first) in left.iter().enumerate() {
            let mut carry = 0_u128;
            for (column, &second) in right.iter().enumerate() {
                // At most (2^64-1)^2 + 2(2^64-1) = 2^128-1.
                let total = u128::from(first) * u128::from(second) + u128::from(product[row + column]) + carry;
                product[row + column] = total as u64;
                carry = total >> 64;
            }
            product[row + 4] = carry as u64;
        }
        assert_eq!(product[7], 0, "product exceeds the extended working range");
        let discarded = product[0] | product[1] | product[2] != 0;
        Self::rounded([product[3], product[4], product[5], product[6]], negative, discarded, upward)
    }

    pub(super) fn times(self, count: u64) -> Self {
        let mut digits = self.magnitude();
        let mut carry = 0_u128;
        for word in &mut digits {
            let total = u128::from(*word) * u128::from(count) + carry;
            *word = total as u64;
            carry = total >> 64;
        }
        assert_eq!(carry, 0);
        Self::rounded(digits, self < Self::ZERO, false, false)
    }
}

impl Add for Fixed {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        let (lower, carry) = self.lower.overflowing_add(other.lower);
        Self::new(self.upper + other.upper + i128::from(carry), lower)
    }
}

impl Neg for Fixed {
    type Output = Self;

    fn neg(self) -> Self {
        Self::new(-self.upper - i128::from(self.lower != 0), self.lower.wrapping_neg())
    }
}

impl Sub for Fixed {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        self + -other
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::Random;

    // Reference convolution in base 2^32, with all carries delayed
    // until every product is accumulated. The largest sum has 67 bits.
    fn reference(first: Fixed, second: Fixed) -> (Fixed, Fixed) {
        let parts = |value: Fixed| {
            let absolute = if value < Fixed::ZERO { -value } else { value };
            std::array::from_fn::<_, 8, _>(|index| {
                let half = if index < 4 { absolute.lower } else { absolute.upper as u128 };
                (half >> (32 * (index % 4))) & u128::from(u32::MAX)
            })
        };
        let mut digits = [0_u128; 16];
        for (row, left) in parts(first).into_iter().enumerate() {
            for (column, right) in parts(second).into_iter().enumerate() {
                digits[row + column] += left * right;
            }
        }
        for index in 0..15 {
            digits[index + 1] += digits[index] >> 32;
            digits[index] &= u128::from(u32::MAX);
        }
        assert_eq!(&digits[14..], &[0, 0]);
        let assemble = |offset| digits[offset..offset + 4].iter().rev().fold(0, |total, digit| (total << 32) + digit);
        let lower = Fixed::new(assemble(10) as i128, assemble(6));
        let upper = if digits[..6] == [0; 6] { lower } else { lower + Fixed::UNIT };
        if (first < Fixed::ZERO) == (second < Fixed::ZERO) { (lower, upper) } else { (-upper, -lower) }
    }

    #[test]
    fn signed_products_and_division_account_for_all_discarded_digits() {
        let mut random = Random(839559434);
        let mut draw = || {
            let upper = i128::from(random.next() as i64) * (1 << 19) + i128::from(random.next());
            Fixed::new(upper, (u128::from(random.next()) << 64) | u128::from(random.next()))
        };
        for _ in 0..12_000 {
            let first = draw();
            let second = draw();
            assert_eq!((first.product(second, false), first.product(second, true)), reference(first, second));
            let divisor = (second.lower as u64).max(1);
            let low = first.divide(divisor, false);
            let high = first.divide(divisor, true);
            assert!(low.times(divisor) <= first && high.times(divisor) >= first);
            assert!(low == high || high == low + Fixed::UNIT);
            assert_eq!((first + second) - second, first);
        }
        let near = Fixed::ONE - Fixed::UNIT;
        assert_eq!(near.product(near, true), near);
        assert_eq!(near.product(near, false), near - Fixed::UNIT);
        assert_eq!((-near).product(near, false), -near);
        assert_eq!((-near).product(near, true), -near + Fixed::UNIT);
    }

    #[test]
    #[should_panic(expected = "product exceeds the extended working range")]
    fn out_of_range_products_fail_before_narrowing() {
        let large = Fixed::integer(1 << 48);
        let _ = large.product(large, false);
    }
}
