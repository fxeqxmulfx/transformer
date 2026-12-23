//! One weight file on all 903,264 triples: the answers, the losses and the condition SPREAD, quotient by quotient.

use crate::{
    model::{Earlier, Memory, Model, Real, WIDTH, product},
    split::{DENOMINATORS, MODULUS, Split, TRIPLES, TRIPLES_OF_QUOTIENT, Triple},
    spread::Spread,
};
use std::{sync::Mutex, thread};

pub struct Measured {
    /// 97 logits a triple, by [`Triple::index`]: those of `answer`, `answer + 1`, …, `answer + 96` modulo 97.
    pub scores: Vec<Real>,
    pub spread: Spread,
}

/// Loss per triple and the share answered right.
#[derive(Clone, Copy)]
pub struct Score {
    pub loss: f64,
    pub right: f64,
    pub wrong: usize,
}

impl Measured {
    pub fn new(model: &Model, split: &Split, threads: usize) -> Self {
        let mut numerators = model.look_up(0..MODULUS);
        let first = model.advance(&mut numerators, &[]);
        let separations: Vec<Real> = (0..MODULUS * MODULUS)
            .map(|place| {
                let (answer, wrong) = (place / MODULUS, (place / MODULUS + place % MODULUS) % MODULUS);
                let pairs = model.look_up([answer].into_iter()).into_iter().zip(model.look_up([wrong].into_iter()));
                pairs.map(|(left, right)| (left - right).powi(2)).sum::<Real>().sqrt()
            })
            .collect();
        let mut scores = vec![0 as Real; TRIPLES * MODULUS];
        let spread = Mutex::new(Spread::default());
        let quotients = Mutex::new(scores.chunks_exact_mut(TRIPLES_OF_QUOTIENT * MODULUS).enumerate());
        thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| {
                    let mut found = Spread::default();
                    loop {
                        let next = quotients.lock().unwrap().next();
                        let Some((quotient, scores)) = next else { break };
                        let rows = score_quotient(model, &first, quotient, scores);
                        for summand in 0..MODULUS {
                            let places: Vec<usize> = (0..DENOMINATORS).map(|row| row * MODULUS + summand).collect();
                            let answer = (quotient + summand) % MODULUS;
                            found.count_cell(
                                &Vec::from_iter(places.iter().map(|place| &rows[place * WIDTH..(place + 1) * WIDTH])),
                                &Vec::from_iter(
                                    places.iter().map(|place| &scores[place * MODULUS..(place + 1) * MODULUS]),
                                ),
                                &separations[answer * MODULUS..(answer + 1) * MODULUS],
                                &Vec::from_iter(
                                    places.iter().map(|place| split.parts[quotient * TRIPLES_OF_QUOTIENT + place]),
                                ),
                            );
                        }
                    }
                    spread.lock().unwrap().add(found);
                });
            }
        });
        Self { scores, spread: spread.into_inner().unwrap() }
    }

    fn scores_of(&self, triple: Triple) -> &[Real] {
        &self.scores[triple.index() * MODULUS..(triple.index() + 1) * MODULUS]
    }

    pub fn score(&self, triples: &[Triple]) -> Score {
        let (mut loss, mut wrong) = (0f64, 0);
        for &triple in triples {
            let scores = self.scores_of(triple);
            let above = scores[1..].iter().map(|&score| f64::from(score - scores[0]).exp()).sum::<f64>();
            loss += above.ln_1p();
            wrong += usize::from(scores[1..].iter().any(|&score| score >= scores[0]));
        }
        let count = triples.len() as f64;
        Score { loss: loss / count, right: 1.0 - wrong as f64 / count, wrong }
    }

    /// The least margin of the right answer over a wrong one.
    pub fn least_margin(&self, triples: &[Triple]) -> Real {
        let margin = |triple: &Triple| {
            let scores = self.scores_of(*triple);
            scores[0] - scores[1..].iter().fold(Real::NEG_INFINITY, |largest, &score| largest.max(score))
        };
        triples.iter().map(margin).fold(Real::INFINITY, Real::min)
    }
}

/// The final rows of the triples of a quotient, by denominator and summand, and their logits into `scores`.
fn score_quotient(model: &Model, first: &Memory, quotient: usize, scores: &mut [Real]) -> Vec<Real> {
    let mut finals = Vec::with_capacity(TRIPLES_OF_QUOTIENT * WIDTH);
    for (row, scores) in scores.chunks_exact_mut(MODULUS * MODULUS).enumerate() {
        let denominator = row + 1;
        let numerator = quotient * denominator % MODULUS;
        let mut denominators = model.look_up([denominator].into_iter());
        let second = model.advance(&mut denominators, &[Earlier { memory: first, row: numerator }]);
        let mut rows = model.look_up(0..MODULUS);
        model.advance(&mut rows, &[Earlier { memory: first, row: numerator }, Earlier { memory: &second, row: 0 }]);
        for (summand, scores) in scores.chunks_exact_mut(MODULUS).enumerate() {
            let last = &rows[summand * WIDTH..(summand + 1) * WIDTH];
            for (step, score) in scores.iter_mut().enumerate() {
                let class = (quotient + summand + step) % MODULUS;
                *score = product(last, &model.table[class * WIDTH..(class + 1) * WIDTH]);
            }
        }
        finals.extend(rows);
    }
    finals
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        model::{GAINS_AT, OFFSETS_AT, PARAMETERS},
        reference,
        split::Part,
    };

    /// Weights of the size the program draws, with offsets and gains away from their initial values.
    fn drawn_parameters() -> Vec<f32> {
        let mut state = 1u64;
        let mut parameters: Vec<f32> = (0..PARAMETERS)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.4
            })
            .collect();
        parameters[GAINS_AT..].iter_mut().for_each(|gain| *gain = 1.0 + 5.0 * *gain);
        assert!(parameters[OFFSETS_AT..GAINS_AT].iter().all(|offset| offset.abs() < 0.2));
        parameters
    }

    /// How far a logit may be from the reference's.
    const TOLERANCE: f64 = if cfg!(feature = "double") { 1e-11 } else { 2e-4 };

    #[test]
    fn logits_are_those_of_the_reference() {
        let parameters = drawn_parameters();
        let model = Model::new(&parameters, 6.07676355567);
        let measured = Measured::new(&model, &Split::new(0, 500), 6);
        assert!(measured.spread.certified_and_wrong == 0 && measured.spread.cells == MODULUS * MODULUS - 500);
        for triple in &Split::new(0, 500).order[..300] {
            let (quotient, denominator) = (usize::from(triple.quotient), usize::from(triple.denominator));
            let tokens = [quotient * denominator % MODULUS, denominator, usize::from(triple.summand)];
            let (_, logits) = reference::answer(&parameters, 6.07676355567, tokens);
            for (step, &score) in measured.scores_of(*triple).iter().enumerate() {
                let expected = logits[(quotient + tokens[2] + step) % MODULUS];
                assert!((f64::from(score) - expected).abs() < TOLERANCE, "{score} instead of {expected}");
            }
        }
        assert_eq!(Split::new(0, 500).triples(Part::Hidden).len(), 48000);
    }
}
