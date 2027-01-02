//! Integer bounds for the elementary functions of the model.
//! Every series remainder below is less than one unit of 2⁻⁹⁶.
use super::interval::{Interval, PRECISION, SCALE};
use std::sync::LazyLock;

// For 0 ≤ t ≤ 1/8, the alternating degree-16 series has remainder
// at most (1/8)^17 / 17! < 2⁻⁹⁶. The exponential is decreasing in t.
fn decay_point(units: i128) -> Interval {
    assert!(units >= 0);
    if units >= SCALE * i128::from(PRECISION) {
        return Interval::new(0, 1);
    }
    if units == 0 {
        return Interval::ONE;
    }
    let mut squares = 0;
    while units > (SCALE / 8) << squares {
        squares += 1;
    }
    let argument = Interval::point(units).divide(1 << squares);
    let mut result = Interval::ONE;
    for order in (1..=16).rev() {
        result = Interval::ONE - (argument * result).divide(order);
    }
    result = result.expand(1);
    for _ in 0..squares {
        result = result.square();
    }
    Interval::new(result.lower().max(0), result.upper().min(SCALE))
}

// The proposal only selects a starting bracket. Integer multiplication
// must certify both sides of x y² = 1 before either endpoint is used.
fn inverse_root_point(units: i128) -> Interval {
    assert!(units > 0);
    let argument = Interval::point(units);
    let guess = (SCALE as f64 / (units as f64 / SCALE as f64).sqrt()) as i128;
    let proposed = Interval::point(guess);
    let correction = (proposed * (Interval::ONE - argument * proposed.square())).divide(2);
    let center = proposed + correction;
    let mut radius = 1;
    loop {
        let candidate = center.expand(radius);
        let low = Interval::point(candidate.lower().max(0));
        let high = Interval::point(candidate.upper());
        if high.lower() > 0 && (argument * low.square()).upper() <= SCALE && (argument * high.square()).lower() >= SCALE
        {
            return Interval::new(low.lower(), high.upper());
        }
        radius = radius.checked_mul(2).expect("cannot certify an inverse root");
    }
}

// For 1 ≤ x ≤ 2, z = (x-1)/(x+1) lies in [0,1/3]. After degree
// 63 the log series tail is at most 2*(1/3)^65/(65*(1-1/9)).
fn reduced_logarithm(argument: Interval) -> Interval {
    assert!(SCALE <= argument.lower() && argument.upper() <= 2 * SCALE);
    let ratio = (argument - Interval::ONE) * (argument + Interval::ONE).reciprocal();
    let square = ratio.square();
    let mut series = Interval::ZERO;
    for index in (0..32).rev() {
        series = Interval::ONE.divide(2 * index + 1) + series * square;
    }
    (ratio * series).times(2).expand(1)
}

static LOGARITHM_TWO: LazyLock<Interval> = LazyLock::new(|| reduced_logarithm(Interval::point(2 * SCALE)));

fn logarithm_point(units: i128) -> Interval {
    assert!(units > 0);
    let exponent = units.ilog2() as i32 - PRECISION as i32;
    let argument = Interval::point(units);
    if exponent >= 0 {
        reduced_logarithm(argument.divide(1 << exponent)) + LOGARITHM_TWO.times(i128::from(exponent))
    } else {
        reduced_logarithm(argument.times(1 << -exponent)) - LOGARITHM_TWO.times(i128::from(-exponent))
    }
}

fn sigmoid_point(units: i128) -> Interval {
    if units == 0 {
        return Interval::point(SCALE / 2);
    }
    let reciprocal = (Interval::ONE + decay_point(units.abs())).reciprocal();
    if units >= 0 { reciprocal } else { Interval::ONE - reciprocal }
}

impl Interval {
    pub(super) fn inverse_root(self) -> Self {
        Self::new(inverse_root_point(self.upper()).lower(), inverse_root_point(self.lower()).upper())
    }

    pub(super) fn logarithm(self) -> Self {
        Self::new(logarithm_point(self.lower()).lower(), logarithm_point(self.upper()).upper())
    }

    pub(super) fn decay(self) -> Self {
        Self::new(decay_point(self.upper()).lower(), decay_point(self.lower()).upper())
    }

    pub(super) fn sigmoid(self) -> Self {
        Self::new(sigmoid_point(self.lower()).lower().max(0), sigmoid_point(self.upper()).upper().min(SCALE))
    }

    pub(super) fn activation(self) -> (Self, Self) {
        let sigmoid = self.sigmoid();
        let bounded = self.divide(3).sigmoid().times(2) - Self::ONE;
        let output = bounded.times(6) * sigmoid;
        let derivative = (Self::ONE - bounded.square()) * sigmoid + output * (Self::ONE - sigmoid);
        (output, derivative)
    }
}
