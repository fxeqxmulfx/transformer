//! What the additive clock alone says about a change of the last row, before the network is run with it.
//!
//! The clock is the mean score at each distance `t = q - (x + c)` of a class from the right answer, `clock[t]`. If the
//! scores were the clock and nothing else, the score of the class `q` would be `clock[q - c - x]`, a function of `x`
//! at each `q - c`. An operator that changes the function of `x` of the last row changes this function alike, because
//! the scores are linear in that row.

use crate::{basis::Operator, run::PAIRS, split::MODULUS};

/// The lead of the class `target(x)`, given as `q - c`, over the best other one, for every `x` after the operator.
pub fn leads(clock: &[f64], operator: &Operator, target: impl Fn(usize) -> usize) -> Vec<f64> {
    // By x, the scores of the classes q - c.
    let scores = Vec::from_iter(
        (0..MODULUS).flat_map(|value| (0..MODULUS).map(move |class| clock[(class + MODULUS - value) % MODULUS])),
    );
    let change = operator.apply(&scores, MODULUS);
    let changed = Vec::from_iter(scores.iter().zip(&change).map(|(score, change)| score + change));
    let rows = changed.chunks_exact(MODULUS).enumerate();
    rows.map(|(value, scores)| {
        let target = target(value);
        let others = scores[..target].iter().chain(&scores[target + 1..]);
        scores[target] - others.copied().fold(f64::NEG_INFINITY, f64::max)
    })
    .collect()
}

/// What the clock foretells of a change.
pub struct Forecast {
    /// The share of the numbers `x` at which the target leads in the clock, and its mean lead.
    pub ahead: f64,
    pub lead: f64,
    /// The share of the triples that stay right if every triple's own lead changes by as much as the clock's. Of
    /// target other than the right answer this says nothing.
    pub right: f64,
}

/// `untouched_leads` has the lead of every triple in the untouched network, by summand and pair.
pub fn forecast(clock: &[f64], operator: &Operator, untouched_leads: &[f32]) -> Forecast {
    let before = leads(clock, &Operator::nothing(), |value| value);
    let after = leads(clock, operator, |value| value);
    let stays = |(place, &lead): (usize, &f32)| {
        let value = place % PAIRS / (PAIRS / MODULUS);
        f64::from(lead) + after[value] - before[value] > 0.0
    };
    let right = untouched_leads.iter().enumerate().filter(|&place| stays(place)).count();
    Forecast {
        ahead: after.iter().filter(|&&lead| lead > 0.0).count() as f64 / MODULUS as f64,
        lead: after.iter().sum::<f64>() / MODULUS as f64,
        right: right as f64 / untouched_leads.len() as f64,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::{Basis, Shift, every_frequency};
    use std::f64::consts::TAU;

    fn clock(waves: &[usize]) -> Vec<f64> {
        let wave = |frequency: usize, step: usize| (TAU * (frequency * step % MODULUS) as f64 / MODULUS as f64).cos();
        (0..MODULUS).map(|step| waves.iter().map(|&frequency| wave(frequency, step)).sum()).collect()
    }

    #[test]
    fn a_clock_loses_the_waves_that_are_removed() {
        let (both, one) = (clock(&[5, 7]), clock(&[7]));
        let after = leads(&both, &Operator::remove(&Basis::Waves.component(5)), |value| value);
        let expected = leads(&one, &Operator::nothing(), |value| value);
        assert!(after.iter().zip(&expected).all(|(after, expected)| (after - expected).abs() < 1e-9));
        assert!((expected[0] - (1.0 - (TAU / 97.0).cos())).abs() < 1e-9);
        // Without any wave no class leads, and all triples of a lead below the clock's are lost.
        let nothing_left = Operator::keep(&[]);
        let forecast = forecast(&both, &nothing_left, &vec![0.1; MODULUS * PAIRS]);
        assert!(forecast.lead.abs() < 1e-9 && forecast.right == 0.0);
    }

    #[test]
    fn a_turned_clock_leads_at_the_shifted_answer() {
        let clock = clock(&[5, 7, 30]);
        for shift in [Shift::Plus(13), Shift::Times(13)] {
            let basis = if shift == Shift::Plus(13) { Basis::Waves } else { Basis::Characters };
            let operator = Operator::turn(&basis.components(&every_frequency()), shift);
            assert!(leads(&clock, &operator, |value| shift.apply(value)).iter().all(|&lead| lead > 0.0));
        }
    }
}
