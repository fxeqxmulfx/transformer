//! What a network answers on some triples: how many are right, by how much, and where the others go.

use crate::{
    basis::Shift,
    split::{DENOMINATORS, MODULUS, Part, Split, TRIPLES, Triple},
};

pub const PARTS: [Part; 3] = [Part::Seen, Part::HeldOut, Part::Hidden];

/// The part of every triple, by [`Triple::index`].
pub fn parts_of_triples(split: &Split) -> Vec<u8> {
    let mut parts = vec![0; TRIPLES];
    for (number, part) in PARTS.into_iter().enumerate() {
        split.triples(part).iter().for_each(|triple| parts[triple.index()] = number as u8);
    }
    parts
}

/// The answer that a shift of the quotient, or of the summand, asks for.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Target {
    Quotient(Shift),
    Summand(Shift),
}

impl Target {
    pub fn answer(self, quotient: usize, summand: usize) -> usize {
        match self {
            Self::Quotient(shift) => (shift.apply(quotient) + summand) % MODULUS,
            Self::Summand(shift) => (quotient + shift.apply(summand)) % MODULUS,
        }
    }
}

#[derive(Clone, Copy, Default)]
pub struct Counts {
    pub triples: usize,
    pub right: usize,
    /// Sums over the triples of the loss, of the lead of the right answer over the best other one, and of the lead of
    /// the target's.
    pub loss: f64,
    pub lead: f64,
    pub target_lead: f64,
    /// The triples whose target is not the right answer, and those of them that get the target.
    pub movable: usize,
    pub moved: usize,
}

#[derive(Clone)]
pub struct Tally {
    pub parts: [Counts; 3],
    /// The answers by their distance from the right one.
    pub steps: Vec<usize>,
    /// The answers less `c`, divided by the quotient, where that is not 0.
    pub factors: Vec<usize>,
}

/// The inverse of every number from 1 on.
pub fn inverses() -> Vec<usize> {
    let inverse = |value: usize| (1..MODULUS).find(|other| value * other % MODULUS == 1).unwrap_or(0);
    (0..MODULUS).map(inverse).collect()
}

/// The largest score's class, and the lead of `class` over the best other one.
pub fn best(scores: &[f32]) -> usize {
    (1..scores.len()).fold(0, |best, class| if scores[class] > scores[best] { class } else { best })
}

pub fn lead(scores: &[f32], class: usize) -> f32 {
    let others = scores[..class].iter().chain(&scores[class + 1..]);
    scores[class] - others.fold(f32::NEG_INFINITY, |largest, &score| largest.max(score))
}

impl Tally {
    pub fn new() -> Self {
        Self { parts: [Counts::default(); 3], steps: vec![0; MODULUS], factors: vec![0; MODULUS] }
    }

    /// Adds the scores of all 9,312 pairs of a quotient and a denominator with one summand.
    pub fn add_slice(
        &mut self,
        scores: &[f32],
        summand: usize,
        parts: &[u8],
        inverses: &[usize],
        target: Option<Target>,
    ) {
        for (pair, scores) in scores.chunks_exact(MODULUS).enumerate() {
            let (quotient, denominator) = (pair / DENOMINATORS, pair % DENOMINATORS + 1);
            let triple = Triple { quotient: quotient as u8, denominator: denominator as u8, summand: summand as u8 };
            let counts = &mut self.parts[usize::from(parts[triple.index()])];
            let (answer, found) = ((quotient + summand) % MODULUS, best(scores));
            counts.triples += 1;
            counts.right += usize::from(found == answer);
            counts.lead += f64::from(lead(scores, answer));
            let largest = f64::from(scores[found]);
            let sum: f64 = scores.iter().map(|&score| (f64::from(score) - largest).exp()).sum();
            counts.loss += sum.ln() + largest - f64::from(scores[answer]);
            if let Some(target) = target {
                let target = target.answer(quotient, summand);
                if target != answer {
                    counts.movable += 1;
                    counts.moved += usize::from(found == target);
                    counts.target_lead += f64::from(lead(scores, target));
                }
            }
            self.steps[(found + MODULUS - answer) % MODULUS] += 1;
            if quotient > 0 {
                self.factors[(found + MODULUS - summand) * inverses[quotient] % MODULUS] += 1;
            }
        }
    }

    pub fn merge(&mut self, other: &Self) {
        for (sum, counts) in self.parts.iter_mut().zip(&other.parts) {
            sum.triples += counts.triples;
            sum.right += counts.right;
            sum.loss += counts.loss;
            sum.lead += counts.lead;
            sum.target_lead += counts.target_lead;
            sum.movable += counts.movable;
            sum.moved += counts.moved;
        }
        self.steps.iter_mut().zip(&other.steps).for_each(|(sum, count)| *sum += count);
        self.factors.iter_mut().zip(&other.factors).for_each(|(sum, count)| *sum += count);
    }

    fn all(&self) -> Counts {
        let mut all = Self::new();
        for counts in &self.parts {
            let part = Self { parts: [*counts, Counts::default(), Counts::default()], ..Self::new() };
            all.merge(&part);
        }
        all.parts[0]
    }

    pub fn summary(&self) -> Summary {
        let share = |count: usize, of: usize| if of == 0 { f64::NAN } else { count as f64 / of as f64 };
        let all = self.all();
        let count = all.triples as f64;
        // The commonest wrong answer of each kind: at one distance from the right one, or at one multiple of x.
        let commonest = |counts: &[usize], right: usize| {
            let others = (0..MODULUS).filter(|&place| place != right);
            let place = others.max_by_key(|&place| counts[place]).unwrap();
            (place, share(counts[place], counts.iter().sum()))
        };
        Summary {
            right: self.parts.map(|counts| share(counts.right, counts.triples)),
            moved: self.parts.map(|counts| share(counts.moved, counts.movable)),
            loss: all.loss / count,
            lead: all.lead / count,
            target_lead: if all.movable == 0 { f64::NAN } else { all.target_lead / all.movable as f64 },
            step: commonest(&self.steps, 0),
            factor: commonest(&self.factors, 1),
        }
    }
}

/// Shares and means of a tally. A share of nothing is not a number.
#[derive(Clone, Copy, Debug)]
pub struct Summary {
    /// Of the seen, the held-out and the hidden triples.
    pub right: [f64; 3],
    pub moved: [f64; 3],
    pub loss: f64,
    pub lead: f64,
    pub target_lead: f64,
    /// The commonest wrong distance from the right answer, and the share of all answers at it.
    pub step: (usize, f64),
    pub factor: (usize, f64),
}

impl Summary {
    pub const COLUMNS: [&str; 13] = [
        "seen",
        "heldout",
        "hidden",
        "loss",
        "lead",
        "moved-seen",
        "moved-heldout",
        "moved-hidden",
        "target-lead",
        "step",
        "at-step",
        "factor",
        "at-factor",
    ];

    pub fn values(&self) -> [f64; 13] {
        let percent = |share: f64| 100.0 * share;
        let ([seen, held_out, hidden], [first, second, third]) = (self.right.map(percent), self.moved.map(percent));
        let (step, factor) = (self.step, self.factor);
        [
            seen,
            held_out,
            hidden,
            self.loss,
            self.lead,
            first,
            second,
            third,
            self.target_lead,
            step.0 as f64,
            percent(step.1),
            factor.0 as f64,
            percent(factor.1),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Scores that answer `23 x + c`: right at `x = 0` alone, on target everywhere else.
    #[test]
    fn a_shifted_answer() {
        let split = Split::new(0, 500);
        let (parts, inverses) = (parts_of_triples(&split), inverses());
        let target = Target::Quotient(Shift::Times(23));
        let mut tally = Tally::new();
        for summand in 0..MODULUS {
            let mut scores = vec![0.0; DENOMINATORS * MODULUS * MODULUS];
            for (pair, scores) in scores.chunks_exact_mut(MODULUS).enumerate() {
                scores[target.answer(pair / DENOMINATORS, summand)] = 2.0;
            }
            tally.add_slice(&scores, summand, &parts, &inverses, Some(target));
        }
        assert_eq!(tally.parts.map(|counts| counts.triples).iter().sum::<usize>(), TRIPLES);
        assert_eq!(tally.parts[2].triples, 500 * DENOMINATORS);
        assert!(tally.parts.iter().all(|counts| counts.moved == counts.movable));
        assert_eq!(tally.parts.map(|counts| counts.right).iter().sum::<usize>(), DENOMINATORS * MODULUS);
        let summary = tally.summary();
        assert_eq!(summary.factor, (23, 1.0));
        let others = (MODULUS - 1) as f64;
        let wrong = (others + 2f64.exp()).ln();
        let expected = (others * wrong + wrong - 2.0) / MODULUS as f64;
        assert!((summary.loss - expected).abs() < 1e-6 && (summary.target_lead - 2.0).abs() < 1e-9);
        assert!((summary.lead - (2.0 - 2.0 * others) / MODULUS as f64).abs() < 1e-6);
    }
}
