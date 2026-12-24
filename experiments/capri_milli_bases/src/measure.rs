//! One network on all 903,264 triples: the answers, and the sums of its stream and scores that `functions.rs` reads.

use crate::{
    model::{Earlier, Memory, Model, STATES, WIDTH, product},
    split::{DENOMINATORS, MODULUS, TRIPLES, TRIPLES_OF_QUOTIENT, Triple},
};
use std::{ops::Range, sync::Mutex, thread};

/// The numbers of one quotient in [`Tally::pairs`], [`Tally::cells`] and [`Tally::scores`].
pub const PAIRS_OF_QUOTIENT: usize = STATES * DENOMINATORS * WIDTH;
pub const CELLS_OF_QUOTIENT: usize = STATES * MODULUS * WIDTH;
pub const SCORES_OF_QUOTIENT: usize = MODULUS * MODULUS;

/// The pairs `(a, b)`, and the writes, after which the stream at `c` depends on them.
pub const PAIRS: usize = MODULUS * DENOMINATORS;
pub const WRITES: usize = STATES - 1;
/// The summands that run together. Their stream is in memory whole, 0.53 GB; that of all summands would take 3.7 GB.
const SUMMANDS: usize = 14;

/// What is kept of the stream and the scores. Write `x = a / b` for the quotient.
pub struct Tally {
    /// The rows at `b`, by quotient, state and denominator.
    pub pairs: Vec<f32>,
    /// The rows at `c`, summed over the 96 denominators, by quotient, state and summand.
    pub cells: Vec<f64>,
    /// The sum of the squares of all entries at `c`, by state.
    pub squares: [f64; STATES],
    /// The scores less each triple's mean over the 97 classes, summed over the 96 denominators, by quotient, summand
    /// and class.
    pub scores: Vec<f64>,
    /// The sum of the squares of all scores less each triple's mean.
    pub score_square: f64,
    /// The margin of the right answer over the best wrong one and the loss, by [`Triple::index`].
    pub margins: Vec<f32>,
    pub losses: Vec<f32>,
}

/// Does the work of every item on some threads.
pub fn for_each<Item: Send>(threads: usize, items: impl Iterator<Item = Item> + Send, work: impl Fn(Item) + Sync) {
    let items = Mutex::new(items);
    thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let next = items.lock().unwrap().next();
                    let Some(item) = next else { break };
                    work(item);
                }
            });
        }
    });
}

/// The parts of a tally that belong to one quotient.
struct Share<'tally> {
    quotient: usize,
    pairs: &'tally mut [f32],
    cells: &'tally mut [f64],
    scores: &'tally mut [f64],
    margins: &'tally mut [f32],
    losses: &'tally mut [f32],
}

/// Sums of squares by state, and that of the scores.
type Squares = ([f64; STATES], f64);

impl Tally {
    fn empty() -> Self {
        Self {
            pairs: vec![0.0; MODULUS * PAIRS_OF_QUOTIENT],
            cells: vec![0.0; MODULUS * CELLS_OF_QUOTIENT],
            squares: [0.0; STATES],
            scores: vec![0.0; MODULUS * SCORES_OF_QUOTIENT],
            score_square: 0.0,
            margins: vec![0.0; TRIPLES],
            losses: vec![0.0; TRIPLES],
        }
    }

    /// `run` gets the quotient's share of the tally and its item of `rest`, and returns the squares to add.
    fn fill<Rest: Send>(
        &mut self,
        threads: usize,
        rest: impl Iterator<Item = Rest> + Send,
        run: impl Fn(Share, Rest) -> Squares + Sync,
    ) {
        let pairs = self.pairs.chunks_exact_mut(PAIRS_OF_QUOTIENT);
        let cells = self.cells.chunks_exact_mut(CELLS_OF_QUOTIENT);
        let scores = self.scores.chunks_exact_mut(SCORES_OF_QUOTIENT);
        let margins = self.margins.chunks_exact_mut(TRIPLES_OF_QUOTIENT);
        let losses = self.losses.chunks_exact_mut(TRIPLES_OF_QUOTIENT);
        let shares = pairs.zip(cells).zip(scores).zip(margins).zip(losses).enumerate();
        let shares = shares.map(|(quotient, ((((pairs, cells), scores), margins), losses))| Share {
            quotient,
            pairs,
            cells,
            scores,
            margins,
            losses,
        });
        let sums = Mutex::new((&mut self.squares, &mut self.score_square));
        for_each(threads, shares.zip(rest), |(share, rest)| {
            let (squares, score_square) = run(share, rest);
            let mut sums = sums.lock().unwrap();
            sums.0.iter_mut().zip(squares).for_each(|(sum, square)| *sum += square);
            *sums.1 += score_square;
        });
    }

    /// Of a network. `visit` gets some summands at a time and the rows at `c` of their triples, by quotient,
    /// denominator, write, summand and channel.
    pub fn new(model: &Model, threads: usize, mut visit: impl FnMut(Range<usize>, &[f32])) -> Self {
        let mut numerators = model.look_up(0..MODULUS);
        let first = model.advance(&mut numerators, &[], |_, _| ());
        let mut tally = Self::empty();
        let mut stream = vec![0.0; PAIRS * WRITES * SUMMANDS * WIDTH];
        for start in (0..MODULUS).step_by(SUMMANDS) {
            let summands = start..MODULUS.min(start + SUMMANDS);
            let size = DENOMINATORS * WRITES * summands.len() * WIDTH;
            let stream = &mut stream[..MODULUS * size];
            tally.fill(threads, stream.chunks_exact_mut(size), |share, stream| {
                run_quotient(model, &first, summands.clone(), share, stream)
            });
            visit(summands, stream);
        }
        tally
    }

    /// Of any functions `at_denominator(x, b, state)` and `at_summand(x, b, c, state)` in the place of a stream, whose
    /// scores are 0.
    #[cfg(test)]
    pub fn of_functions(
        threads: usize,
        at_denominator: impl Fn(usize, usize, usize) -> Vec<f32> + Sync,
        at_summand: impl Fn(usize, usize, usize, usize) -> Vec<f32> + Sync,
    ) -> Self {
        let mut tally = Self::empty();
        tally.fill(threads, std::iter::repeat(()), |share, ()| {
            let mut squares = [0.0; STATES];
            for denominator in 1..MODULUS {
                for (state, square) in squares.iter_mut().enumerate() {
                    let rows = at_denominator(share.quotient, denominator, state);
                    keep_pair(share.pairs, state, denominator, &rows);
                    let rows = Vec::from_iter(
                        (0..MODULUS).flat_map(|summand| at_summand(share.quotient, denominator, summand, state)),
                    );
                    *square += add_rows(share.cells, state, 0, &rows);
                }
            }
            (squares, 0.0)
        });
        tally
    }

    /// Loss a triple and the share answered right.
    pub fn score(&self, triples: &[Triple]) -> (f64, f64) {
        let loss = triples.iter().map(|triple| f64::from(self.losses[triple.index()])).sum::<f64>();
        let count = triples.len() as f64;
        (loss / count, 1.0 - self.wrong(triples) as f64 / count)
    }

    pub fn wrong(&self, triples: &[Triple]) -> usize {
        triples.iter().filter(|triple| self.margins[triple.index()] <= 0.0).count()
    }
}

fn keep_pair(pairs: &mut [f32], state: usize, denominator: usize, row: &[f32]) {
    let at = (state * DENOMINATORS + denominator - 1) * WIDTH;
    pairs[at..at + WIDTH].copy_from_slice(row);
}

/// Adds the rows of a denominator to the cells of a state from a summand on and returns the sum of their squares.
fn add_rows(cells: &mut [f64], state: usize, summand: usize, rows: &[f32]) -> f64 {
    let cells = &mut cells[(state * MODULUS + summand) * WIDTH..][..rows.len()];
    cells.iter_mut().zip(rows).for_each(|(sum, &value)| *sum += f64::from(value));
    rows.chunks_exact(WIDTH).map(|row| f64::from(product(row, row))).sum()
}

fn run_quotient(model: &Model, first: &Memory, summands: Range<usize>, share: Share, stream: &mut [f32]) -> Squares {
    let size = summands.len() * WIDTH;
    let (mut squares, mut score_square) = ([0.0; STATES], 0.0);
    for denominator in 1..MODULUS {
        let numerator = share.quotient * denominator % MODULUS;
        let mut row = model.look_up([denominator].into_iter());
        let earlier = [Earlier { memory: first, row: numerator }];
        let second = model.advance(&mut row, &earlier, |state, row| keep_pair(share.pairs, state, denominator, row));
        let mut rows = model.look_up(summands.clone());
        let [numerator] = earlier;
        let stream = &mut stream[(denominator - 1) * WRITES * size..][..WRITES * size];
        model.advance(&mut rows, &[numerator, Earlier { memory: &second, row: 0 }], |state, rows| {
            squares[state] += add_rows(share.cells, state, summands.start, rows);
            if state > 0 {
                stream[(state - 1) * size..state * size].copy_from_slice(rows);
            }
        });
        for (summand, row) in summands.clone().zip(rows.chunks_exact(WIDTH)) {
            let scores: [f32; MODULUS] =
                std::array::from_fn(|class| product(row, &model.table[class * WIDTH..(class + 1) * WIDTH]));
            let mean = scores.iter().map(|&score| f64::from(score)).sum::<f64>() / MODULUS as f64;
            let sums = &mut share.scores[summand * MODULUS..(summand + 1) * MODULUS];
            for (sum, &score) in sums.iter_mut().zip(&scores) {
                let score = f64::from(score) - mean;
                *sum += score;
                score_square += score * score;
            }
            let answer = (share.quotient + summand) % MODULUS;
            let wrong = || (0..MODULUS).filter(|&class| class != answer).map(|class| scores[class]);
            let at = (denominator - 1) * MODULUS + summand;
            share.margins[at] = scores[answer] - wrong().fold(f32::NEG_INFINITY, f32::max);
            let above = wrong().map(|score| f64::from(score - scores[answer]).exp()).sum::<f64>();
            share.losses[at] = above.ln_1p() as f32;
        }
    }
    (squares, score_square)
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::{
        model::{PARAMETERS, Program, SCALARS_AT},
        reference,
        spectrum::Random,
    };

    /// Weights of the size the programs draw, with offsets and gains away from their initial values.
    pub fn drawn_parameters(program: Program) -> Vec<f32> {
        let mut random = Random(1);
        let mut parameters = Vec::from_iter((0..PARAMETERS).map(|_| (random.unit() as f32 - 0.5) * 0.4));
        for gain in &mut parameters[program.gains_at()..][..16] {
            *gain = 1.0 + 5.0 * *gain;
        }
        assert!(parameters[program.offsets_at()..][..16].iter().all(|offset| offset.abs() <= 0.2));
        assert_eq!(program.gains_at().min(program.offsets_at()), SCALARS_AT);
        parameters
    }

    /// Of both programs: every state at both positions of some triples, their scores, and all that is kept of the
    /// quotient 5 against the FP64 model that is written index by index.
    #[test]
    fn states_and_scores_are_those_of_the_reference() {
        for program in [Program::Mixed, Program::Third] {
            let parameters = drawn_parameters(program);
            let tally = Tally::new(&Model::new(&parameters, program), 6, |_, _| ());
            let quotient = 5;
            let (summand, mut sums, mut score_sums) = (40, vec![0.0; STATES * WIDTH], [0.0; MODULUS]);
            for denominator in 1..MODULUS {
                let tokens = [quotient * denominator % MODULUS, denominator, summand];
                let (states, scores) = reference::answer(&parameters, program, tokens);
                assert_eq!(states.len(), STATES);
                for (state, rows) in states.iter().enumerate() {
                    let at = quotient * PAIRS_OF_QUOTIENT + (state * DENOMINATORS + denominator - 1) * WIDTH;
                    for (&found, expected) in tally.pairs[at..at + WIDTH].iter().zip(&rows[1]) {
                        assert!((f64::from(found) - expected).abs() < 2e-5, "{found} instead of {expected}");
                    }
                    sums[state * WIDTH..(state + 1) * WIDTH]
                        .iter_mut()
                        .zip(&rows[2])
                        .for_each(|(sum, row)| *sum += row);
                }
                let mean = scores.iter().sum::<f64>() / MODULUS as f64;
                score_sums.iter_mut().zip(&scores).for_each(|(sum, score)| *sum += score - mean);
                let answer = (quotient + summand) % MODULUS;
                let wrong = (0..MODULUS).filter(|&class| class != answer).map(|class| scores[class]);
                let margin = scores[answer] - wrong.fold(f64::NEG_INFINITY, f64::max);
                let triple =
                    Triple { quotient: quotient as u8, denominator: denominator as u8, summand: summand as u8 };
                assert!((f64::from(tally.margins[triple.index()]) - margin).abs() < 4e-4);
            }
            for state in 0..STATES {
                let at = quotient * CELLS_OF_QUOTIENT + (state * MODULUS + summand) * WIDTH;
                for (found, expected) in tally.cells[at..at + WIDTH].iter().zip(&sums[state * WIDTH..]) {
                    assert!((found - expected).abs() < 96.0 * 2e-5, "{found} instead of {expected}");
                }
            }
            let at = quotient * SCORES_OF_QUOTIENT + summand * MODULUS;
            for (found, expected) in tally.scores[at..at + MODULUS].iter().zip(score_sums) {
                assert!((found - expected).abs() < 96.0 * 2e-4, "{found} instead of {expected}");
            }
        }
    }
}
