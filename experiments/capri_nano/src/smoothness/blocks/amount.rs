//! Nonnegative multiples of 2^-192 below 2^64. Reject unrepresentable
//! inputs so a loss comparison never depends on rounding a prefix sum.
use crate::Outcome;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Amount {
    high: u128,
    low: u128,
}

impl Amount {
    fn parts(number: f64) -> Outcome<(u128, i32)> {
        if !number.is_finite() || number < 0.0 {
            return Err("expected a finite nonnegative loss or norm".into());
        }
        if number == 0.0 {
            return Ok((0, 0));
        }
        let bits = number.to_bits();
        let exponent = (bits >> 52) as i32;
        if exponent == 0 {
            return Err("subnormal history entry is below the fixed-point resolution".into());
        }
        let implicit = 1_u64 << 52;
        Ok((u128::from(implicit | (bits & (implicit - 1))), exponent - 1023 - 52))
    }

    fn shifted(numerator: u128, exponent: i32) -> Outcome<Self> {
        if numerator == 0 {
            return Ok(Self::default());
        }
        let shift = exponent + 192;
        if shift < 0 {
            if -shift > numerator.trailing_zeros() as i32 {
                return Err("history entry is below the fixed-point resolution".into());
            }
            return Ok(Self { high: 0, low: numerator >> -shift });
        }
        if shift > 128 + numerator.leading_zeros() as i32 {
            return Err("history entry exceeds the fixed-point range".into());
        }
        let high = if shift >= 128 {
            numerator << (shift - 128)
        } else {
            numerator.checked_shr((128 - shift) as u32).unwrap_or(0)
        };
        let low = numerator.checked_shl(shift as u32).unwrap_or(0);
        Ok(Self { high, low })
    }

    pub(super) fn loss(value: f64) -> Outcome<Self> {
        let (numerator, exponent) = Self::parts(value)?;
        Self::shifted(numerator, exponent)
    }

    /// Square the exact stored norm, then divide by the indicated power of two.
    pub(super) fn cost(norm: f64, power: u8) -> Outcome<Self> {
        let (numerator, exponent) = Self::parts(norm)?;
        Self::shifted(numerator * numerator, 2 * exponent - i32::from(power))
    }

    pub(super) fn plus(self, other: Self) -> Outcome<Self> {
        let (low, carry) = self.low.overflowing_add(other.low);
        let high = self
            .high
            .checked_add(other.high)
            .and_then(|sum| sum.checked_add(u128::from(carry)))
            .ok_or("fixed-point sum overflow")?;
        Ok(Self { high, low })
    }

    pub(super) fn minus(self, other: Self) -> Outcome<Self> {
        let (low, borrow) = self.low.overflowing_sub(other.low);
        let high = self
            .high
            .checked_sub(other.high)
            .and_then(|difference| difference.checked_sub(u128::from(borrow)))
            .ok_or("negative fixed-point difference")?;
        Ok(Self { high, low })
    }

    /// For display only. Every comparison uses the full fixed-point value.
    pub(super) fn approximate(self) -> f64 {
        self.high as f64 * 2_f64.powi(-64) + self.low as f64 * 2_f64.powi(-192)
    }

    pub(super) fn times(self, mut count: usize) -> Outcome<Self> {
        let mut result = Self::default();
        let mut multiple = self;
        while count > 0 {
            if count & 1 != 0 {
                result = result.plus(multiple)?;
            }
            count >>= 1;
            if count != 0 {
                multiple = multiple.plus(multiple)?;
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary64_costs_preserve_the_lowest_bit_of_a_square() {
        let smallest = Amount::loss(2_f64.powi(-192)).unwrap();
        let square = Amount::cost(2_f64.powi(-96), 0).unwrap();
        assert_eq!(smallest, square);
        assert_eq!(smallest, Amount { high: 0, low: 1 });
        let rounded = 1.0_f64.next_up();
        let exact = Amount::cost(rounded, 0).unwrap();
        let approximate = Amount::loss(rounded * rounded).unwrap();
        assert_eq!(exact, approximate.plus(Amount::loss(2_f64.powi(-104)).unwrap()).unwrap());
        assert_eq!(Amount::cost(4.0, 7).unwrap(), Amount::loss(0.125).unwrap());
        assert!(Amount::cost(2_f64.powi(-96), 1).is_err());
    }

    #[test]
    fn fixed_point_addition_carries_or_rejects_overflow() {
        let first = Amount::loss(2_f64.powi(-65)).unwrap();
        assert_eq!(first.times(2).unwrap(), Amount::loss(2_f64.powi(-64)).unwrap());
        assert_eq!(first.times(2).unwrap().minus(first).unwrap(), first);
        assert!(first.minus(first.times(2).unwrap()).is_err());
        assert_eq!(first.approximate(), 2_f64.powi(-65));
        let largest = Amount::loss(2_f64.powi(63)).unwrap();
        assert!(largest.plus(largest).is_err());
        assert!(Amount::loss(2_f64.powi(64)).is_err());
        assert_eq!(largest.times(0).unwrap(), Amount::default());
        assert_eq!(Amount::loss(1.0).unwrap().times(100_001).unwrap(), Amount::loss(100_001.0).unwrap());
        for invalid in [-1.0, f64::NAN, f64::INFINITY, f64::from_bits(1)] {
            assert!(Amount::loss(invalid).is_err());
        }
    }
}
