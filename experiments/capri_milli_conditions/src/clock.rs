//! The condition CLOCK. The logits of a triple are split into a function of the distance from the right answer
//! alone, the same for all triples, and what is left:
//!
//! `logit(triple, answer + step) = clock(step) + rest(triple, step)`.
//!
//! `clock` is the mean over all 903,264 triples, and its gap is `clock(0) - max clock(step)` over `step ≠ 0`. A
//! triple is answered right when the gap is above its `rest(step) - rest(0)` at every wrong step, so also when it is
//! above a larger number. Three are measured, each at least the next:
//! 0. `2 max |rest(step)|`, that of `right_of_two_mul_lt` in `TwoBases/ConditionClock.lean`;
//! 1. `max rest(step) - min rest(step)`, which a constant added to all logits of a triple does not change, as it
//!    changes no answer: twice the largest `|rest|` for the best such constant;
//! 2. `max (rest(step) - rest(0))` over `step ≠ 0`.
//!
//! The uniform condition in one of these forms is that the gap is above the largest value over all triples.

use crate::{model::Real, split::MODULUS};

pub const FORMS: [&str; 3] = ["2 max |rest|", "max rest - min rest", "max rest(step) - rest(0)"];

#[derive(Default)]
pub struct Form {
    /// The largest value over all triples.
    pub largest: f64,
    /// The triples of each part whose own value is below the gap.
    pub below: [usize; 3],
}

#[derive(Default)]
pub struct Clock {
    pub gap: f64,
    pub forms: [Form; 3],
    /// The triples below the gap in the last form, and so in some form, that are answered wrong.
    pub below_and_wrong: usize,
}

impl Clock {
    /// `scores` has 97 logits a triple, from the right answer's on, and `parts` the number of its part.
    pub fn new(scores: &[Real], parts: &[usize]) -> Self {
        let mut means = [0f64; MODULUS];
        for scores in scores.chunks_exact(MODULUS) {
            means.iter_mut().zip(scores).for_each(|(sum, &score)| *sum += f64::from(score));
        }
        means.iter_mut().for_each(|sum| *sum /= parts.len() as f64);
        let largest = |values: &[f64]| values.iter().fold(f64::NEG_INFINITY, |largest, &value| largest.max(value));
        let mut clock = Self { gap: means[0] - largest(&means[1..]), ..Self::default() };
        for (scores, &part) in scores.chunks_exact(MODULUS).zip(parts) {
            let rest: [f64; MODULUS] = std::array::from_fn(|step| f64::from(scores[step]) - means[step]);
            let (high, low) = (largest(&rest), -largest(&rest.map(|value| -value)));
            let values = [2.0 * high.max(-low), high - low, largest(&rest[1..]) - rest[0]];
            for (form, value) in clock.forms.iter_mut().zip(values) {
                form.largest = form.largest.max(value);
                form.below[part] += usize::from(value < clock.gap);
            }
            let wrong = scores[1..].iter().any(|&score| score >= scores[0]);
            clock.below_and_wrong += usize::from(values[2] < clock.gap && wrong);
        }
        clock
    }
}
