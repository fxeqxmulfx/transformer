//! A network on all triples, untouched or with a function of its stream changed on the way.
//!
//! The rows of a summand stand together, 9,312 of them, by quotient and denominator; the rows at `b` have the same
//! order. So the mean over the denominators at one `(x, c)` needs the rows of one summand only, and the summands run
//! one after another.

use crate::{
    basis::Operator,
    model::{Earlier, Memory, Model, Program, STATES, WIDTH, product},
    spectrum::Gram,
    split::{DENOMINATORS, MODULUS, TRIPLES},
    tally::{Tally, Target, inverses, lead},
};
use std::{sync::Mutex, thread};

/// The rows of a summand, and the rows at `b`.
pub const PAIRS: usize = MODULUS * DENOMINATORS;
/// The changes whose memories at `b` stand in memory at a time.
const TOGETHER: usize = 12;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Position {
    Denominator,
    Summand,
}

/// A position after a number of writes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Place {
    pub position: Position,
    pub state: usize,
}

#[derive(Clone)]
pub enum Action {
    /// Changes the function of the quotient: at `b` the mean over `b`, at `c` the mean over `b` at each `c`, both of
    /// the rows as the earlier changes left them.
    Quotient(Operator),
    /// Adds a row of its own to all rows of a summand: what an operator adds to the function of `c`.
    Summand(Vec<f32>),
}

#[derive(Clone)]
pub struct Change {
    pub places: Vec<Place>,
    pub action: Action,
    /// Gives every changed row the size it had before.
    pub restore_size: bool,
}

pub struct Job {
    pub change: Change,
    pub target: Option<Target>,
    /// On all summands, not on the sample alone.
    pub on_all: bool,
}

/// The tallies over all summands and over the sample.
pub type Tallies = [Tally; 2];

pub struct Network {
    pub model: Model,
    numerators: Memory,
    denominators: Memory,
    /// The numerator of every pair, and the pair itself.
    numerator: Vec<usize>,
    pair: Vec<usize>,
}

/// What the untouched network shows.
pub struct Reading {
    pub tallies: Tallies,
    /// The products of the function of `x` at `b`, and of that at `c` summed over `c`, by state.
    pub at_denominator: Vec<Gram>,
    pub at_summand: Vec<Gram>,
    /// The function of `c` at `c`: 97 rows a state.
    pub summands: Vec<Vec<f64>>,
    /// The sum of the squares of the rows' entries, by state.
    pub squares: [Vec<f64>; 2],
    /// The mean score at each distance from the right answer, each triple's mean taken off.
    pub clock: Vec<f64>,
    /// The sum over the classes of the squares of the scores less each triple's mean, on the mean over the triples.
    pub score_square: f64,
    /// The lead of the right answer of every triple, by summand and pair.
    pub leads: Vec<f32>,
}

/// The mean over the denominators at every quotient.
fn means(rows: &[f32]) -> Vec<f64> {
    let mut means = vec![0.0; MODULUS * WIDTH];
    for (rows, means) in rows.chunks_exact(DENOMINATORS * WIDTH).zip(means.chunks_exact_mut(WIDTH)) {
        for row in rows.chunks_exact(WIDTH) {
            means.iter_mut().zip(row).for_each(|(sum, &value)| *sum += f64::from(value));
        }
        means.iter_mut().for_each(|sum| *sum /= DENOMINATORS as f64);
    }
    means
}

impl Change {
    /// Changes the rows of a summand, or those at `b`, for which the summand means nothing.
    pub fn apply(&self, rows: &mut [f32], summand: usize) {
        let additions: Vec<f32> = match &self.action {
            Action::Quotient(operator) => {
                operator.apply(&means(rows), WIDTH).into_iter().map(|value| value as f32).collect()
            }
            Action::Summand(additions) => additions[summand * WIDTH..(summand + 1) * WIDTH].repeat(MODULUS),
        };
        for (rows, addition) in rows.chunks_exact_mut(DENOMINATORS * WIDTH).zip(additions.chunks_exact(WIDTH)) {
            for row in rows.chunks_exact_mut(WIDTH) {
                let before = product(row, row);
                row.iter_mut().zip(addition).for_each(|(value, addition)| *value += addition);
                if self.restore_size {
                    let scale = (before / product(row, row)).sqrt();
                    row.iter_mut().for_each(|value| *value *= scale);
                }
            }
        }
    }

    fn acts_at(&self, position: Position, state: usize) -> bool {
        self.places.contains(&Place { position, state })
    }

    /// The last state at `c` that the change does not touch or that it touches first. The rows at `b` after block `k`
    /// are read at `c` by the attention of the next block.
    fn begins(&self) -> usize {
        let begins = self.places.iter().map(|place| match place.position {
            Position::Denominator => place.state.next_multiple_of(2),
            Position::Summand => place.state,
        });
        begins.min().expect("a change has a place")
    }

    fn touches_denominators(&self) -> bool {
        self.places.iter().any(|place| place.position == Position::Denominator)
    }
}

impl Network {
    pub fn new(parameters: &[f32], program: Program) -> Self {
        let model = Model::new(parameters, program);
        let mut numerators = Memory::default();
        let mut rows = model.look_up(0..MODULUS);
        for (layer, kept) in numerators.blocks.iter_mut().enumerate() {
            model.attend(layer, &mut rows, &[], Some(kept));
            model.feed(layer, &mut rows);
        }
        let numerator = (0..PAIRS).map(|pair| pair / DENOMINATORS * (pair % DENOMINATORS + 1) % MODULUS).collect();
        let mut network = Self { model, numerators, denominators: Memory::default(), numerator, pair: vec![] };
        network.pair = (0..PAIRS).collect();
        network.denominators = network.run_denominators(None, |_, _| ());
        network
    }

    /// The keys and values of all pairs at `b`, those of the blocks that a change does not reach left out.
    pub fn run_denominators(&self, change: Option<&Change>, mut observe: impl FnMut(usize, &[f32])) -> Memory {
        let mut memory = Memory::default();
        let mut rows = self.model.look_up((0..PAIRS).map(|pair| pair % DENOMINATORS + 1));
        let mut finish = |state: usize, rows: &mut [f32]| {
            if let Some(change) = change.filter(|change| change.acts_at(Position::Denominator, state)) {
                change.apply(rows, 0);
            }
            observe(state, rows);
        };
        finish(0, &mut rows);
        let earlier = [Earlier { memory: &self.numerators, rows: &self.numerator }];
        for (layer, block) in memory.blocks.iter_mut().enumerate() {
            let kept = change.is_none_or(|change| 2 * layer >= change.begins()).then_some(block);
            self.model.attend(layer, &mut rows, &earlier, kept);
            finish(2 * layer + 1, &mut rows);
            self.model.feed(layer, &mut rows);
            finish(2 * layer + 2, &mut rows);
        }
        memory
    }

    /// Takes the rows of a summand from one state to the next.
    fn advance(&self, rows: &mut [f32], state: usize, denominators: &Memory) {
        let layer = state / 2;
        if state % 2 == 1 {
            return self.model.feed(layer, rows);
        }
        let earlier = [
            Earlier { memory: &self.numerators, rows: &self.numerator },
            Earlier { memory: denominators, rows: &self.pair },
        ];
        self.model.attend(layer, rows, &earlier, None);
    }

    /// The untouched rows of a summand after the last write; `observe` gets those of every state.
    pub fn run_summand(&self, summand: usize, mut observe: impl FnMut(&[f32])) -> Vec<f32> {
        let mut rows = self.model.look_up(std::iter::repeat_n(summand, PAIRS));
        observe(&rows);
        for state in 1..STATES {
            self.advance(&mut rows, state - 1, &self.denominators);
            observe(&rows);
        }
        rows
    }

    /// The untouched network on all triples of the summands.
    pub fn read(&self, summands: &[usize], sample: &[usize], parts: &[u8], threads: usize) -> Reading {
        let empty = || vec![Gram(vec![0.0; MODULUS * MODULUS]); STATES];
        let mut reading = Reading {
            tallies: [Tally::new(), Tally::new()],
            at_denominator: empty(),
            at_summand: empty(),
            summands: vec![vec![0.0; MODULUS * WIDTH]; STATES],
            squares: [vec![0.0; STATES], vec![0.0; STATES]],
            clock: vec![0.0; MODULUS],
            score_square: 0.0,
            leads: vec![0.0; MODULUS * PAIRS],
        };
        let square = |rows: &[f32]| rows.chunks_exact(WIDTH).map(|row| f64::from(product(row, row))).sum::<f64>();
        self.run_denominators(None, |state, rows| {
            reading.at_denominator[state].add(&means(rows), WIDTH);
            reading.squares[0][state] = square(rows);
        });
        let inverses = inverses();
        let shared = Mutex::new(reading);
        over(threads, summands.iter().copied(), |summand| {
            let mut found = Vec::new();
            let rows = self.run_summand(summand, |rows| found.push((means(rows), square(rows))));
            let scores = self.model.scores(&rows);
            let mut tally = Tally::new();
            tally.add_slice(&scores, summand, parts, &inverses, None);
            let (mut clock, mut score_square) = (vec![0.0; MODULUS], 0.0);
            let leads = scores.chunks_exact(MODULUS).enumerate().map(|(pair, scores)| {
                let answer = (pair / DENOMINATORS + summand) % MODULUS;
                let mean = scores.iter().map(|&score| f64::from(score)).sum::<f64>() / MODULUS as f64;
                for (class, &score) in scores.iter().enumerate() {
                    let score = f64::from(score) - mean;
                    clock[(class + MODULUS - answer) % MODULUS] += score / TRIPLES as f64;
                    score_square += score * score / TRIPLES as f64;
                }
                lead(scores, answer)
            });
            let leads = Vec::from_iter(leads);
            let mut reading = shared.lock().unwrap();
            reading.tallies[0].merge(&tally);
            if sample.contains(&summand) {
                reading.tallies[1].merge(&tally);
            }
            for (state, (means, square)) in found.iter().enumerate() {
                reading.at_summand[state].add(means, WIDTH);
                reading.squares[1][state] += square;
                let target = &mut reading.summands[state][summand * WIDTH..(summand + 1) * WIDTH];
                for means in means.chunks_exact(WIDTH) {
                    target.iter_mut().zip(means).for_each(|(sum, mean)| *sum += mean / MODULUS as f64);
                }
            }
            reading.clock.iter_mut().zip(&clock).for_each(|(sum, score)| *sum += score);
            reading.score_square += score_square;
            reading.leads[summand * PAIRS..(summand + 1) * PAIRS].copy_from_slice(&leads);
        });
        shared.into_inner().unwrap()
    }

    /// The network with each of the changes, on all summands or on the sample.
    pub fn run(&self, jobs: &[Job], sample: &[usize], parts: &[u8], threads: usize) -> Vec<Tallies> {
        let together = if jobs.iter().any(|job| job.change.touches_denominators()) { TOGETHER } else { jobs.len() };
        jobs.chunks(together).flat_map(|jobs| self.run_together(jobs, sample, parts, threads)).collect()
    }

    fn run_together(&self, jobs: &[Job], sample: &[usize], parts: &[u8], threads: usize) -> Vec<Tallies> {
        let memories = Mutex::new(vec![None; jobs.len()]);
        over(threads, 0..jobs.len(), |job| {
            if jobs[job].change.touches_denominators() {
                let memory = self.run_denominators(Some(&jobs[job].change), |_, _| ());
                memories.lock().unwrap()[job] = Some(memory);
            }
        });
        let memories = memories.into_inner().unwrap();
        let on_all = jobs.iter().any(|job| job.on_all);
        let summands = Vec::from_iter((0..MODULUS).filter(|summand| on_all || sample.contains(summand)));
        let inverses = inverses();
        let tallies = Mutex::new(vec![[Tally::new(), Tally::new()]; jobs.len()]);
        over(threads, summands.into_iter(), |summand| {
            let sampled = sample.contains(&summand);
            let jobs = jobs.iter().enumerate().filter(|(_, job)| job.on_all || sampled);
            let jobs = Vec::from_iter(jobs);
            let mut untouched = self.model.look_up(std::iter::repeat_n(summand, PAIRS));
            for begins in 0..STATES {
                if begins > 0 {
                    self.advance(&mut untouched, begins - 1, &self.denominators);
                }
                for &(number, job) in jobs.iter().filter(|(_, job)| job.change.begins() == begins) {
                    let memory = memories[number].as_ref().unwrap_or(&self.denominators);
                    let mut rows = untouched.clone();
                    for state in begins..STATES {
                        if state > begins {
                            self.advance(&mut rows, state - 1, memory);
                        }
                        if job.change.acts_at(Position::Summand, state) {
                            job.change.apply(&mut rows, summand);
                        }
                    }
                    let mut tally = Tally::new();
                    tally.add_slice(&self.model.scores(&rows), summand, parts, &inverses, job.target);
                    let mut tallies = tallies.lock().unwrap();
                    if job.on_all {
                        tallies[number][0].merge(&tally);
                    }
                    if sampled {
                        tallies[number][1].merge(&tally);
                    }
                }
                if jobs.iter().all(|(_, job)| job.change.begins() <= begins) {
                    break;
                }
            }
        });
        tallies.into_inner().unwrap()
    }
}

/// Runs the items on some threads.
fn over(threads: usize, items: impl Iterator<Item = usize> + Send, run: impl Fn(usize) + Sync) {
    let items = Mutex::new(items);
    thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let next = items.lock().unwrap().next();
                    let Some(item) = next else { break };
                    run(item);
                }
            });
        }
    });
}
