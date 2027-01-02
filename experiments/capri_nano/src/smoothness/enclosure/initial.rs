//! Enclose the original real Box–Muller draw directly from its 24-bit inputs.
use super::interval::{Interval, SCALE};
use super::network::Scalar;
use crate::data::initial_stream;
use crate::smoothness::PARAMETERS;

// The alternating remainder is bounded by (1/5)^41/41 < 2⁻⁹⁶
// or (1/5)^85/85 < 2⁻¹⁹² for the two respective truncations.
fn arc_tangent<Value: Scalar>(denominator: i128) -> Value {
    assert!(denominator >= 5);
    let argument = Value::ONE.divide(denominator);
    let square = argument.square();
    let mut series = Value::ZERO;
    for index in (0..Value::TANGENT_TERMS).rev() {
        series = Value::ONE.divide(2 * index + 1) - square * series;
    }
    (argument * series).expand_unit()
}

fn quarter_turn<Value: Scalar>() -> Value {
    // Machin's formula, divided by two.
    arc_tangent::<Value>(5).times(8) - arc_tangent::<Value>(239).times(2)
}

// The reduced angle lies in [0, π/2], hence below 2.
// The omitted terms are bounded by 2^36/36! < 2⁻⁹⁶
// or 2^64/64! < 2⁻¹⁹², respectively.
fn direction<Value: Scalar>(turn: u64, quarter: Value) -> (Value, Value) {
    rational_direction(turn, 1 << 22, quarter)
}

fn rational_direction<Value: Scalar>(turn: u64, quarter_units: u64, quarter: Value) -> (Value, Value) {
    let angle = quarter.times(i128::from(turn % quarter_units)).divide(i128::from(quarter_units));
    let square = angle.square();
    let mut cosine = Value::ONE;
    let mut sine = Value::ONE;
    for index in (1..=Value::DIRECTION_TERMS).rev() {
        let even = 2 * index;
        cosine = Value::ONE - (square * cosine).divide(even * (even - 1));
        sine = Value::ONE - (square * sine).divide(even * (even + 1));
    }
    let cosine = cosine.expand_unit();
    let sine = (angle * sine).expand_unit();
    match turn / quarter_units {
        0 => (cosine, sine),
        1 => (-sine, cosine),
        2 => (-cosine, -sine),
        3 => (sine, -cosine),
        _ => unreachable!(),
    }
}

/// Enclose cos(2π index / 97) using the same quarter-turn reduction as the draw.
pub(super) fn character_cosines() -> [Interval; crate::data::P] {
    let quarter = quarter_turn::<Interval>();
    std::array::from_fn(|index| rational_direction(4 * index as u64, crate::data::P as u64, quarter).0)
}

pub(super) fn weights(seed: u32) -> Vec<Interval> {
    draw_weights(seed)
}

pub(super) fn draw_weights<Value: Scalar>(seed: u32) -> Vec<Value> {
    let mut random = initial_stream(seed);
    let quarter = quarter_turn::<Value>();
    let mut result = Vec::with_capacity(PARAMETERS);
    for _ in 0..PARAMETERS / 2 {
        let draw = i128::from(random.next() >> 40);
        let turn = random.next() >> 40;
        if draw == 0 {
            result.extend([Value::ZERO; 2]);
            continue;
        }
        let complement = Value::from(Interval::point(SCALE - draw * (SCALE >> 24)));
        let square = -complement.logarithm().divide(16);
        let radius = square * square.inverse_root().expect("a positive draw gives positive squared radius");
        let (cosine, sine) = direction(turn, quarter);
        result.extend([radius * cosine, radius * sine]);
    }
    result
}
