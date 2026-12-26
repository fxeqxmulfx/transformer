//! The table of `q = (a / b + c) mod p` for a small prime `p`, with whole pairs `(x, c)`, `x = a / b`, hidden.

use crate::data::Random;

/// The triples of a prime, by pair `(a, b)` and then `c`, and what each is used for.
pub struct Task {
    pub prime: usize,
    /// The pairs `(a, b)` with their quotient `x`.
    pub pairs: Vec<[usize; 3]>,
    /// Of each triple `pair · prime + c`: trained on, held out, or of a hidden pair.
    pub part: Vec<Part>,
    /// The triples trained on.
    pub trained: Vec<usize>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Part {
    Trained,
    Held,
    Hidden,
}

pub const PARTS: [Part; 3] = [Part::Trained, Part::Held, Part::Hidden];

impl Task {
    /// The table of `prime`, over the numerators 1 to `prime − 1`, and over 0 too with `zero`. All triples of
    /// `hidden` pairs `(x, c)`, drawn by the seed, are hidden, and of the others a share `share` is trained on.
    pub fn new(prime: usize, zero: bool, hidden: usize, share: f64, seed: u64) -> Self {
        let inverse = |b: usize| (1..prime).find(|i| i * b % prime == 1).unwrap();
        let first = usize::from(!zero);
        let pairs: Vec<[usize; 3]> =
            (first..prime).flat_map(|a| (1..prime).map(move |b| [a, b, a * inverse(b) % prime])).collect();
        let mut random = Random(seed ^ 0x736d616c6c000001);
        let mut order: Vec<usize> = (first * prime..prime * prime).collect();
        random.shuffle(&mut order);
        let mut chosen = vec![false; prime * prime];
        order[..hidden].iter().for_each(|&cell| chosen[cell] = true);
        let mut part: Vec<Part> = pairs
            .iter()
            .flat_map(|&[_, _, x]| (0..prime).map(move |c| x * prime + c))
            .map(|cell| if chosen[cell] { Part::Hidden } else { Part::Trained })
            .collect();
        let mut others: Vec<usize> = (0..part.len()).filter(|&triple| part[triple] == Part::Trained).collect();
        random.shuffle(&mut others);
        let kept = (share * others.len() as f64).round() as usize;
        others[kept..].iter().for_each(|&triple| part[triple] = Part::Held);
        others.truncate(kept);
        others.sort_unstable();
        Self { prime, pairs, part, trained: others }
    }

    /// The answer of a triple.
    pub fn answer(&self, triple: usize) -> usize {
        let [_, _, x] = self.pairs[triple / self.prime];
        (x + triple % self.prime) % self.prime
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hides_whole_pairs_and_answers_right() {
        let task = Task::new(7, false, 5, 0.5, 3);
        assert_eq!(task.pairs.len(), 36);
        let count = |part: Part| task.part.iter().filter(|&&other| other == part).count();
        assert_eq!((count(Part::Hidden), count(Part::Trained), count(Part::Held)), (30, 111, 111));
        for (triple, part) in task.part.iter().enumerate() {
            let ([a, b, x], c) = (task.pairs[triple / 7], triple % 7);
            assert_eq!(x * b % 7, a);
            assert_eq!(b * (task.answer(triple) + 7 - c) % 7, a);
            let same = |other: &usize| task.pairs[other / 7][2] == x && other % 7 == c;
            if *part == Part::Hidden {
                assert!((0..task.part.len()).filter(same).all(|other| task.part[other] == Part::Hidden));
            }
        }
    }
}
