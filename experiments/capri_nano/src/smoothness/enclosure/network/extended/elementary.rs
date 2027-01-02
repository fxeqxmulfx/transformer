//! Rigorous elementary functions. Binary64 proposes a Newton starting
//! value only. The output brackets must pass exact integer inequalities.
use super::super::{Enclosed, Scalar};
use super::fixed::Fixed;
use super::interval::Wide;
use std::sync::LazyLock;

fn inverse_point(argument: Fixed, root: bool) -> Wide {
    assert!(argument > Fixed::ZERO);
    if argument == Fixed::ONE {
        return Wide::ONE;
    }
    let estimate = argument.approximate();
    let proposal = if root { estimate.sqrt().recip() } else { estimate.recip() };
    let mut center = Fixed::positive_binary(proposal).0;
    let check = |candidate: Fixed, upward| {
        let factor = if root { candidate.product(candidate, upward) } else { candidate };
        argument.product(factor, upward)
    };
    for _ in 0..3 {
        let error = Fixed::ONE - check(center, false);
        let change = center.product(error, false);
        center = center + if root { change.divide(2, false) } else { change };
    }
    let mut radius = Fixed::UNIT;
    loop {
        let lower = (center - radius).max(Fixed::ZERO);
        let upper = center + radius;
        if upper > Fixed::ZERO && check(lower, true) <= Fixed::ONE && check(upper, false) >= Fixed::ONE {
            return Wide::new(lower, upper);
        }
        radius = radius + radius;
    }
}

// For 0 ≤ t ≤ 1/8, the alternating remainder is bounded by
// 2^-99 / 33! < 2^-192. For t ≥ 192 use exp(-t) < 2^-192.
fn decay_point(value: Fixed) -> Wide {
    assert!(value >= Fixed::ZERO);
    if value >= Fixed::integer(192) {
        return Wide::new(Fixed::ZERO, Fixed::UNIT);
    }
    if value == Fixed::ZERO {
        return Wide::ONE;
    }
    let mut squares = 0;
    while value > Fixed::ONE.divide(8, false).times(1 << squares) {
        squares += 1;
    }
    let argument = Wide::exact(value).divide(1 << squares);
    let mut result = Wide::ONE;
    for order in (1..=32).rev() {
        result = Wide::ONE - (argument * result).divide(order);
    }
    result = result.expand_unit();
    for _ in 0..squares {
        result = result.square();
    }
    Wide::new(result.lower.max(Fixed::ZERO), result.upper.min(Fixed::ONE))
}

fn sigmoid_point(value: Fixed) -> Wide {
    if value == Fixed::ZERO {
        return Wide::ONE.divide(2);
    }
    let positive = value > Fixed::ZERO;
    let inverse = (Wide::ONE + decay_point(if positive { value } else { -value })).reciprocal();
    if positive { inverse } else { Wide::ONE - inverse }
}

// For 1 ≤ x ≤ 2, z = (x-1)/(x+1) lies in [0,1/3]. The tail after
// degree 127 is at most 2*(1/3)^129/(129*(1-1/9)) < 2^-192.
fn reduced_logarithm(argument: Wide) -> Wide {
    assert!(argument.lower >= Fixed::ONE && argument.upper <= Fixed::integer(2));
    let ratio = (argument - Wide::ONE) * (argument + Wide::ONE).reciprocal();
    let square = ratio.square();
    let mut series = Wide::ZERO;
    for index in (0..64).rev() {
        series = Wide::ONE.divide(2 * index + 1) + series * square;
    }
    (ratio * series).times(2).expand_unit()
}

static LOGARITHM_TWO: LazyLock<Wide> = LazyLock::new(|| reduced_logarithm(Wide::ONE.times(2)));

fn logarithm_point(value: Fixed) -> Wide {
    assert!(value > Fixed::ZERO);
    let mut argument = Wide::exact(value);
    let mut shift = Wide::ZERO;
    while argument.lower >= Fixed::integer(2) {
        argument = argument.divide(2);
        shift += *LOGARITHM_TWO;
    }
    while argument.lower < Fixed::ONE {
        argument = argument.times(2);
        shift += -*LOGARITHM_TWO;
    }
    reduced_logarithm(argument) + shift
}

impl Wide {
    pub(super) fn inverse_range(self, root: bool) -> Self {
        Self::new(inverse_point(self.upper, root).lower, inverse_point(self.lower, root).upper)
    }

    pub(super) fn logarithm_range(self) -> Self {
        Self::new(logarithm_point(self.lower).lower, logarithm_point(self.upper).upper)
    }

    pub(super) fn decay_range(self) -> Self {
        Self::new(decay_point(self.upper).lower, decay_point(self.lower).upper)
    }

    pub(super) fn sigmoid(self) -> Self {
        Self::new(sigmoid_point(self.lower).lower.max(Fixed::ZERO), sigmoid_point(self.upper).upper.min(Fixed::ONE))
    }
}
