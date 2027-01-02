//! Enclose the original real Box–Muller draw directly from its 24-bit inputs.
use super::interval::{Interval, SCALE};
use crate::data::initial_stream;
use crate::smoothness::PARAMETERS;

// The first omitted term is at most (1/5)^41/41 < 2⁻⁹⁶.
fn arc_tangent(denominator: i128) -> Interval {
    assert!(denominator >= 5);
    let argument = Interval::ONE.divide(denominator);
    let square = argument.square();
    let mut series = Interval::ZERO;
    for index in (0..20).rev() {
        series = Interval::ONE.divide(2 * index + 1) - square * series;
    }
    (argument * series).expand(1)
}

fn quarter_turn() -> Interval {
    // Machin's formula, divided by two.
    arc_tangent(5).times(8) - arc_tangent(239).times(2)
}

// The reduced angle lies in [0, π/2], hence below 2.
// The first omitted term is bounded by 2^36/36! < 2⁻⁹⁶.
fn direction(turn: u64, quarter: Interval) -> (Interval, Interval) {
    let angle = quarter.times(i128::from(turn % (1 << 22))).divide(1 << 22);
    let square = angle.square();
    let mut cosine = Interval::ONE;
    let mut sine = Interval::ONE;
    for index in (1..=17).rev() {
        let even = 2 * index;
        cosine = Interval::ONE - (square * cosine).divide(even * (even - 1));
        sine = Interval::ONE - (square * sine).divide(even * (even + 1));
    }
    let cosine = cosine.expand(1);
    let sine = (angle * sine).expand(1);
    match turn >> 22 {
        0 => (cosine, sine),
        1 => (-sine, cosine),
        2 => (-cosine, -sine),
        3 => (sine, -cosine),
        _ => unreachable!(),
    }
}

pub(super) fn weights(seed: u32) -> Vec<Interval> {
    let mut random = initial_stream(seed);
    let quarter = quarter_turn();
    let mut result = Vec::with_capacity(PARAMETERS);
    for _ in 0..PARAMETERS / 2 {
        let draw = i128::from(random.next() >> 40);
        let turn = random.next() >> 40;
        if draw == 0 {
            result.extend([Interval::ZERO; 2]);
            continue;
        }
        let complement = Interval::point(SCALE - draw * (SCALE >> 24));
        let square = -complement.logarithm().divide(16);
        let radius = square * square.inverse_root();
        let (cosine, sine) = direction(turn, quarter);
        result.extend([radius * cosine, radius * sine]);
    }
    result
}
