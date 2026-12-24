//! A network's rows at a place in the stream, the changes made to them there, and the answers after them.

use crate::bases::{Change, Function};
use crate::matrix::shared;
use crate::network::{BLOCKS, Earlier, HEADS, Memory, Network, POSITIONS, WIDTH, Workspace};
use crate::task::{MODULUS, PAIRS, PARTS, TRIPLES, Task, UNITS, operands};
use std::ops::Range;

/// The triples that go through the network together.
const BATCH: usize = 192;

/// Where the stream is changed: at a position, after `blocks` blocks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Place {
    /// At `b`.
    Divisor { blocks: usize },
    /// At `c`.
    Summand { blocks: usize },
}

/// Why a triple's answer is what it is, counted over triples of one part.
#[derive(Clone)]
pub struct Tally {
    pub count: u64,
    pub right: u64,
    /// The triples answered as by the untouched network.
    pub same: u64,
    pub loss: f64,
    /// The sum of the right answer's score less the best other one.
    pub lead: f64,
    /// The sum of the largest score less the next one.
    pub margin: f64,
    /// The triples by answer less right answer.
    pub sums: [u64; MODULUS],
    /// The triples with `x ≠ 0`, and of them those by the logarithm of `(answer − c) / x`.
    pub nonzero: u64,
    pub ratios: [u64; UNITS],
    /// The triples with `x ≠ 0` answered with `c` itself, as if `x` were 0.
    pub summands: u64,
}

impl Tally {
    fn new() -> Self {
        let (sums, ratios) = ([0; MODULUS], [0; UNITS]);
        Self { count: 0, right: 0, same: 0, loss: 0.0, lead: 0.0, margin: 0.0, sums, nonzero: 0, ratios, summands: 0 }
    }

    fn add(&mut self, other: &Self) {
        self.count += other.count;
        self.right += other.right;
        self.same += other.same;
        self.loss += other.loss;
        self.lead += other.lead;
        self.margin += other.margin;
        self.nonzero += other.nonzero;
        self.summands += other.summands;
        self.sums.iter_mut().zip(other.sums).for_each(|(sum, other)| *sum += other);
        self.ratios.iter_mut().zip(other.ratios).for_each(|(sum, other)| *sum += other);
    }

    pub fn right_share(&self) -> f64 {
        self.right as f64 / self.count as f64
    }
}

pub type Tallies = [Tally; PARTS.len()];

/// The clock and the rest of a network's scores, gathered over triples.
pub struct Clock {
    /// The mean score of the class `answer + distance`, each triple's mean taken off.
    pub face: Vec<f64>,
    /// The mean square of the scores, each triple's mean taken off.
    pub square: f64,
}

struct Counting {
    workspace: Workspace,
    rows: Vec<f32>,
    scores: Vec<f32>,
    dividends: Vec<u32>,
    divisors: Vec<u32>,
    tallies: Tallies,
    answers: Vec<(u32, u8)>,
    face: Vec<f64>,
    square: f64,
}

/// The untouched network, run up to a place.
pub struct Experiment<'a> {
    network: &'a Network,
    task: &'a Task,
    threads: usize,
    place: Place,
    /// What `a` and `b` offer to the attention of each block.
    dividend_memories: Vec<Memory>,
    divisor_memories: Vec<Memory>,
    /// The rows at `b` of every pair after as many blocks as the place says, or none after the last.
    divisor_rows: Vec<f32>,
    /// The rows at `c` of every triple after as many blocks as the place says.
    summand_rows: Vec<f32>,
    /// The function of `x` at the place: at `b` a row for every `x`, at `c` the 97 rows of all `c`.
    pub function: Function,
    /// The mean square of the rows at the place less their mean, times the number of channels.
    pub variance: f64,
    untouched: Vec<u8>,
}

/// Hands out disjoint pieces of a slice to threads by the range of rows they work on.
struct Pieces<'a>(std::sync::Mutex<Vec<Option<&'a mut [f32]>>>, usize);

impl<'a> Pieces<'a> {
    fn new(rows: &'a mut [f32], run: usize) -> Self {
        Self(std::sync::Mutex::new(rows.chunks_mut(run * WIDTH).map(Some).collect()), run)
    }

    fn take(&self, range: &Range<usize>) -> &'a mut [f32] {
        self.0.lock().expect("no thread failed")[range.start / self.1].take().expect("each piece is taken once")
    }
}

/// The row of the changed function that a pair or triple adds.
fn add_change(rows: &mut [f32], change: &[f32], entry: impl Fn(usize) -> usize, rescale: bool) {
    for (index, row) in rows.as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
        let square = |row: &[f32]| row.iter().map(|value| value * value).sum::<f32>();
        let before = square(row);
        row.iter_mut().zip(&change[entry(index) * WIDTH..][..WIDTH]).for_each(|(value, change)| *value += change);
        if rescale {
            let factor = (before / square(row)).sqrt();
            row.iter_mut().for_each(|value| *value *= factor);
        }
    }
}

/// The sums of the rows at `b` over the pairs of each quotient.
fn sum_by_quotient(rows: &[f32], task: &Task) -> Vec<f64> {
    let mut sums = vec![0.0; MODULUS * WIDTH];
    for (row, &quotient) in rows.as_chunks::<WIDTH>().0.iter().zip(&task.quotient) {
        sums[quotient * WIDTH..][..WIDTH].iter_mut().zip(row).for_each(|(sum, &value)| *sum += f64::from(value));
    }
    sums
}

/// The sum of squares of the rows less their mean row, per row.
fn variance(rows: &[f32]) -> f64 {
    let count = (rows.len() / WIDTH) as f64;
    let (mut sum, mut square) = (vec![0.0f64; WIDTH], 0.0f64);
    for row in rows.as_chunks::<WIDTH>().0 {
        sum.iter_mut().zip(row).for_each(|(sum, &value)| *sum += f64::from(value));
        square += f64::from(row.iter().map(|value| value * value).sum::<f32>());
    }
    square / count - sum.iter().map(|sum| (sum / count).powi(2)).sum::<f64>()
}

/// The tallies of all threads.
fn together(counts: &[Counting]) -> Tallies {
    let mut tallies = std::array::from_fn(|_| Tally::new());
    for counting in counts {
        tallies.iter_mut().zip(&counting.tallies).for_each(|(sum, part): (&mut Tally, _)| sum.add(part));
    }
    tallies
}

impl<'a> Experiment<'a> {
    pub fn new(network: &'a Network, task: &'a Task, threads: usize, place: Place) -> Self {
        let mut workspace = Workspace::default();
        let memory = |rows: &[f32]| Memory { keys: vec![0.0; rows.len()], values: vec![0.0; rows.len()] };
        let mut dividend_rows = network.table.clone();
        let mut dividend_memories = Vec::new();
        for block in 0..BLOCKS {
            let mut own = memory(&dividend_rows);
            network.attend(block, 0, &mut dividend_rows, &[], Some((&mut own.keys, &mut own.values)), &mut workspace);
            network.feed_forward(block, &mut dividend_rows, &mut workspace);
            dividend_memories.push(own);
        }
        let table_row = |token: usize| &network.table[token * WIDTH..][..WIDTH];
        let mut experiment = Self {
            network,
            task,
            threads,
            place,
            dividend_memories,
            divisor_memories: vec![Memory::default(); BLOCKS],
            divisor_rows: Vec::new(),
            summand_rows: Vec::new(),
            function: Function::new(vec![0.0; MODULUS], 1),
            variance: 0.0,
            untouched: Vec::new(),
        };
        let blocks = match place {
            Place::Divisor { blocks } | Place::Summand { blocks } => blocks,
        };
        let mut divisor_rows: Vec<f32> = (0..PAIRS).flat_map(|pair| table_row(operands(pair).1)).copied().collect();
        for block in 0..BLOCKS {
            if block == blocks {
                experiment.divisor_rows = divisor_rows.clone();
            }
            experiment.divisor_memories[block] = experiment.divisor_attention(block, &mut divisor_rows);
            experiment.divisor_feed_forward(block, &mut divisor_rows);
        }
        experiment.summand_rows = experiment.summands(blocks);
        match place {
            Place::Divisor { .. } => {
                experiment.function = Function::new(sum_by_quotient(&experiment.divisor_rows, task), UNITS);
                experiment.variance = variance(&experiment.divisor_rows);
            }
            Place::Summand { .. } => {
                experiment.function = Function::new(experiment.sum_by_quotient_and_summand(), UNITS);
                experiment.variance = variance(&experiment.summand_rows);
            }
        }
        let every: Vec<u32> = (0..TRIPLES as u32).collect();
        experiment.untouched = vec![0; TRIPLES];
        let counts = experiment.count(&every, None, &experiment.divisor_memories, true);
        for (triple, answer) in counts.into_iter().flat_map(|counting| counting.answers) {
            experiment.untouched[triple as usize] = answer;
        }
        experiment
    }

    /// The share of the variance of the stream at the place that is this function of `x`.
    pub fn share(&self) -> f64 {
        let rows = match self.place {
            Place::Divisor { .. } => MODULUS,
            Place::Summand { .. } => MODULUS * MODULUS,
        };
        self.function.size() / rows as f64 / self.variance
    }

    /// The attention of `block` at `b` for every pair; what the rows offered to later positions.
    fn divisor_attention(&self, block: usize, rows: &mut [f32]) -> Memory {
        let mut memory = Memory { keys: vec![0.0; rows.len()], values: vec![0.0; rows.len()] };
        let (keys, values) = (Pieces::new(&mut memory.keys, BATCH), Pieces::new(&mut memory.values, BATCH));
        let rows = Pieces::new(rows, BATCH);
        shared(self.threads, PAIRS, BATCH, Workspace::default, |workspace, range| {
            let dividends: Vec<u32> = range.clone().map(|pair| operands(pair).0 as u32).collect();
            let earlier: [Earlier; 1] = [(&self.dividend_memories[block], &dividends)];
            let own = Some((keys.take(&range), values.take(&range)));
            self.network.attend(block, 1, rows.take(&range), &earlier, own, workspace);
        });
        memory
    }

    fn divisor_feed_forward(&self, block: usize, rows: &mut [f32]) {
        let rows = Pieces::new(rows, BATCH);
        shared(self.threads, PAIRS, BATCH, Workspace::default, |workspace, range| {
            self.network.feed_forward(block, rows.take(&range), workspace);
        });
    }

    /// The rows at `c` of the given triples go through a block, reading the given memories of `b`.
    fn summand_block(
        &self,
        block: usize,
        rows: &mut [f32],
        entries: [&[u32]; 2],
        memories: &[Memory],
        workspace: &mut Workspace,
    ) {
        let earlier: [Earlier; 2] = [(&self.dividend_memories[block], entries[0]), (&memories[block], entries[1])];
        self.network.attend(block, 2, rows, &earlier, None, workspace);
        self.network.feed_forward(block, rows, workspace);
    }

    /// The rows at `c` of all triples after `blocks` blocks.
    fn summands(&self, blocks: usize) -> Vec<f32> {
        let mut rows = vec![0.0; TRIPLES * WIDTH];
        let pieces = Pieces::new(&mut rows, BATCH);
        shared(self.threads, TRIPLES, BATCH, Workspace::default, |workspace, range| {
            let rows = pieces.take(&range);
            let pairs: Vec<u32> = range.clone().map(|triple| (triple / MODULUS) as u32).collect();
            let dividends: Vec<u32> = pairs.iter().map(|&pair| operands(pair as usize).0 as u32).collect();
            for (row, triple) in rows.as_chunks_mut::<WIDTH>().0.iter_mut().zip(range) {
                row.copy_from_slice(&self.network.table[triple % MODULUS * WIDTH..][..WIDTH]);
            }
            (0..blocks).for_each(|block| {
                self.summand_block(block, rows, [&dividends, &pairs], &self.divisor_memories, workspace);
            });
        });
        rows
    }

    /// The sums of the rows at `c` over the 96 triples of each quotient and summand.
    fn sum_by_quotient_and_summand(&self) -> Vec<f64> {
        let mut sums = vec![0.0; MODULUS * MODULUS * WIDTH];
        for (triple, row) in self.summand_rows.as_chunks::<WIDTH>().0.iter().enumerate() {
            let (quotient, summand, _) = self.task.answer(triple);
            let sum = &mut sums[(quotient * MODULUS + summand) * WIDTH..][..WIDTH];
            sum.iter_mut().zip(row).for_each(|(sum, &value)| *sum += f64::from(value));
        }
        sums
    }

    /// What `b` offers to the blocks after the place when its rows are changed there and, if `again`, after every
    /// later write too, the function of `x` read afresh each time.
    fn changed_memories(&self, blocks: usize, change: &Change, rescale: bool, again: bool) -> Vec<Memory> {
        let mut rows = self.divisor_rows.clone();
        let function = Function::new(sum_by_quotient(&rows, self.task), UNITS);
        let apply = |rows: &mut [f32], function: &Function| {
            add_change(rows, &function.changed(change), |pair| self.task.quotient[pair], rescale);
        };
        apply(&mut rows, &function);
        let apply_again = |rows: &mut [f32]| {
            if again {
                apply(rows, &Function::new(sum_by_quotient(rows, self.task), UNITS));
            }
        };
        let mut memories = vec![Memory::default(); BLOCKS];
        for (block, memory) in memories.iter_mut().enumerate().skip(blocks) {
            *memory = self.divisor_attention(block, &mut rows);
            if block + 1 < BLOCKS {
                apply_again(&mut rows);
                self.divisor_feed_forward(block, &mut rows);
                apply_again(&mut rows);
            }
        }
        memories
    }

    /// The answers to the given triples after a change at the place, by part.
    pub fn answers(&self, triples: &[u32], change: &Change, rescale: bool, again: bool) -> Tallies {
        let counts = match self.place {
            Place::Divisor { blocks } => {
                self.count(triples, None, &self.changed_memories(blocks, change, rescale, again), false)
            }
            Place::Summand { .. } => {
                assert!(!again, "there is no later write to change");
                self.count(triples, Some((&self.function.changed(change), rescale)), &self.divisor_memories, false)
            }
        };
        together(&counts)
    }

    /// The function of `x` in the rows at `b` after the place's blocks.
    pub fn function_at_divisor(&self) -> Function {
        Function::new(sum_by_quotient(&self.divisor_rows, self.task), UNITS)
    }

    /// The answers when after the place's blocks the row at `c` and the row at `b` are both changed, each by the change
    /// that `make` gives for its own function of `x`.
    pub fn answers_to_both(&self, triples: &[u32], make: &dyn Fn(&Function) -> Change) -> Tallies {
        let Place::Summand { blocks } = self.place else { panic!("the place is one at c") };
        let at_divisor = make(&self.function_at_divisor());
        let memories = self.changed_memories(blocks, &at_divisor, false, false);
        let at_summand = self.function.changed(&make(&self.function));
        together(&self.count(triples, Some((&at_summand, false)), &memories, false))
    }

    /// The answers when `b` itself stays as it is, but every block after the place shows `c` a changed row of `b`: the
    /// change that `make` gives for the function of `x` that the row holds then.
    pub fn answers_to_changed_reads(&self, triples: &[u32], make: &dyn Fn(&Function) -> Change) -> Tallies {
        let Place::Divisor { blocks } = self.place else { panic!("the reads are of the rows at b") };
        let mut rows = self.divisor_rows.clone();
        let mut memories = vec![Memory::default(); BLOCKS];
        for (block, memory) in memories.iter_mut().enumerate().skip(blocks) {
            let function = Function::new(sum_by_quotient(&rows, self.task), UNITS);
            let mut shown = rows.clone();
            add_change(&mut shown, &function.changed(&make(&function)), |pair| self.task.quotient[pair], false);
            *memory = self.divisor_attention(block, &mut shown);
            self.divisor_attention(block, &mut rows);
            self.divisor_feed_forward(block, &mut rows);
        }
        together(&self.count(triples, None, &memories, false))
    }

    /// The clock of the untouched network's scores over all triples.
    pub fn clock(&self) -> Clock {
        let every: Vec<u32> = (0..TRIPLES as u32).collect();
        let counts = self.count(&every, None, &self.divisor_memories, false);
        let mut face = vec![0.0; MODULUS];
        counts.iter().for_each(|part| face.iter_mut().zip(&part.face).for_each(|(sum, value)| *sum += value));
        face.iter_mut().for_each(|value| *value /= TRIPLES as f64);
        let square = counts.iter().map(|part| part.square).sum::<f64>() / (TRIPLES * MODULUS) as f64;
        Clock { face, square }
    }

    /// The mean share of attention that `c` pays to `a`, `b` and itself, by block and head, over the given triples;
    /// only the blocks after the place are run.
    pub fn attention(&self, triples: &[u32]) -> Vec<[[f64; POSITIONS]; HEADS]> {
        let counts = self.count_with(triples, None, &self.divisor_memories, false, true);
        let mut sums = vec![[[0.0; POSITIONS]; HEADS]; BLOCKS];
        for attention in counts.iter().filter_map(|counting| counting.workspace.attention.as_deref()) {
            for (sum, value) in
                sums.as_flattened_mut().as_flattened_mut().iter_mut().zip(attention.as_flattened().as_flattened())
            {
                *sum += value / triples.len() as f64;
            }
        }
        sums
    }

    fn count(&self, triples: &[u32], change: Option<(&[f32], bool)>, memories: &[Memory], keep: bool) -> Vec<Counting> {
        self.count_with(triples, change, memories, keep, false)
    }

    /// Runs the triples from the place to the end: their rows at `c`, changed if a change is given, read `memories`
    /// at `b`. With `keep` the answers themselves are kept, with `attend` the shares of attention.
    fn count_with(
        &self,
        triples: &[u32],
        change: Option<(&[f32], bool)>,
        memories: &[Memory],
        keep: bool,
        attend: bool,
    ) -> Vec<Counting> {
        let blocks = match self.place {
            Place::Divisor { blocks } | Place::Summand { blocks } => blocks,
        };
        let state = || Counting {
            workspace: if attend { Workspace::attending() } else { Workspace::default() },
            rows: Vec::new(),
            scores: Vec::new(),
            dividends: Vec::new(),
            divisors: Vec::new(),
            tallies: std::array::from_fn(|_| Tally::new()),
            answers: Vec::new(),
            face: vec![0.0; MODULUS],
            square: 0.0,
        };
        shared(self.threads, triples.len(), BATCH, state, |own, range| {
            let triples = &triples[range];
            own.rows.clear();
            own.divisors.clear();
            own.dividends.clear();
            for &triple in triples {
                own.rows.extend_from_slice(&self.summand_rows[triple as usize * WIDTH..][..WIDTH]);
                own.divisors.push(triple / MODULUS as u32);
                own.dividends.push(operands(triple as usize / MODULUS).0 as u32);
            }
            if let Some((change, rescale)) = change {
                let entry = |index: usize| {
                    let (quotient, summand, _) = self.task.answer(triples[index] as usize);
                    quotient * MODULUS + summand
                };
                add_change(&mut own.rows, change, entry, rescale);
            }
            for block in blocks..BLOCKS {
                self.summand_block(block, &mut own.rows, [&own.dividends, &own.divisors], memories, &mut own.workspace);
            }
            own.scores.resize(triples.len() * MODULUS, 0.0);
            self.network.scores(&own.rows, &mut own.scores);
            for (&triple, scores) in triples.iter().zip(own.scores.as_chunks::<MODULUS>().0) {
                let (quotient, summand, right) = self.task.answer(triple as usize);
                let answer = self.tally(&mut own.tallies, triple as usize, scores);
                debug_assert!(quotient < MODULUS && summand < MODULUS);
                if keep {
                    own.answers.push((triple, answer as u8));
                }
                let mean = scores.iter().sum::<f32>() / MODULUS as f32;
                for (distance, sum) in own.face.iter_mut().enumerate() {
                    let score = f64::from(scores[(right + distance) % MODULUS] - mean);
                    *sum += score;
                    own.square += score * score;
                }
            }
        })
    }

    /// Adds a triple's scores to the tally of its part; returns the answer, the first of the largest scores.
    fn tally(&self, tallies: &mut Tallies, triple: usize, scores: &[f32]) -> usize {
        let (quotient, summand, right) = self.task.answer(triple);
        let answer = (0..MODULUS).fold(0, |best, class| if scores[class] > scores[best] { class } else { best });
        let others = || (0..MODULUS).filter(|&class| class != right).map(|class| scores[class]);
        let best_other = others().fold(f32::NEG_INFINITY, f32::max);
        let tally = &mut tallies[self.task.part[triple] as usize];
        tally.count += 1;
        tally.right += u64::from(answer == right);
        tally.same += u64::from(self.untouched.get(triple).is_some_and(|&untouched| usize::from(untouched) == answer));
        tally.lead += f64::from(scores[right] - best_other);
        let next =
            (0..MODULUS).filter(|&class| class != answer).map(|class| scores[class]).fold(f32::NEG_INFINITY, f32::max);
        tally.margin += f64::from(scores[answer] - next);
        // log(1 + Σ e^(other − right)), with the largest term taken out if it is large.
        let top = f64::from(best_other - scores[right]).max(0.0);
        let rest: f64 = others().map(|score| (f64::from(score - scores[right]) - top).exp()).sum();
        tally.loss += if top > 0.0 { top + ((-top).exp() + rest).ln() } else { rest.ln_1p() };
        tally.sums[(answer + MODULUS - right) % MODULUS] += 1;
        if quotient != 0 {
            tally.nonzero += 1;
            let read = (answer + MODULUS - summand) % MODULUS;
            if read == 0 {
                tally.summands += 1;
            } else {
                let ratio = self.task.logarithm[read] + UNITS - self.task.logarithm[quotient];
                tally.ratios[ratio % UNITS] += 1;
            }
        }
        answer
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bases::{Basis, Random};
    use crate::initial::initial;
    use crate::network::{
        Program,
        tests::{reference, reference_changed},
    };

    /// Random weights somewhat larger than the initial ones, as after training.
    fn weights(program: Program) -> Vec<f32> {
        let mut weights = initial(7);
        let layout = crate::network::Layout::new(program);
        weights[..layout.gains.min(layout.offsets)].iter_mut().for_each(|weight| *weight *= 2.5);
        let mut random = Random(11);
        for index in 0..BLOCKS * HEADS {
            weights[layout.gains + index] = (1.0 + 0.5 * random.normal()) as f32;
        }
        for index in 0..crate::network::BANDS {
            weights[layout.offsets + index] = (0.4 * random.normal()) as f32;
        }
        weights
    }

    fn sample() -> Vec<u32> {
        let mut random = Random(1);
        (0..400).map(|_| random.below(TRIPLES) as u32).collect()
    }

    /// The rows at every place and the scores are those of the FP64 model, for both programs.
    #[test]
    fn the_forward_pass_is_that_of_the_kernels() {
        let task = Task::new(0, 0);
        for program in [Program::Second, Program::Third] {
            let weights = weights(program);
            let network = Network::new(program, &weights);
            for blocks in [2] {
                let place = Experiment::new(&network, &task, 3, Place::Divisor { blocks });
                for &triple in &sample()[..12] {
                    let triple = triple as usize;
                    let (dividend, divisor) = operands(triple / MODULUS);
                    let (_, states) = reference(program, &weights, [dividend, divisor, triple % MODULUS]);
                    let pairs = [(&place.divisor_rows, triple / MODULUS, 1), (&place.summand_rows, triple, 2)];
                    for (rows, index, position) in pairs {
                        for (value, exact) in rows[index * WIDTH..][..WIDTH].iter().zip(&states[2 * blocks][position]) {
                            assert!((f64::from(*value) - exact).abs() < 2e-5, "{value} {exact}");
                        }
                    }
                }
            }
            let place = Experiment::new(&network, &task, 3, Place::Summand { blocks: BLOCKS });
            for &triple in &sample()[..40] {
                let triple = triple as usize;
                let (dividend, divisor) = operands(triple / MODULUS);
                let (exact, _) = reference(program, &weights, [dividend, divisor, triple % MODULUS]);
                let mut scores = vec![0.0; MODULUS];
                network.scores(&place.summand_rows[triple * WIDTH..][..WIDTH], &mut scores);
                scores.iter().zip(&exact).for_each(|(score, exact)| assert!((f64::from(*score) - exact).abs() < 3e-4));
                let best = (0..MODULUS).max_by(|&left, &right| exact[left].total_cmp(&exact[right])).unwrap();
                assert_eq!(usize::from(place.untouched[triple]), best);
                let (_, _, right) = task.answer(triple);
                let mut tallies: Tallies = std::array::from_fn(|_| Tally::new());
                place.tally(&mut tallies, triple, &scores);
                let loss = exact.iter().map(|score| score.exp()).sum::<f64>().ln() - exact[right];
                let found = &tallies[task.part[triple] as usize];
                assert!((found.loss - loss).abs() < 1e-3, "{} {loss}", found.loss);
            }
        }
    }

    /// The same with the rows at `b` and at `c` both changed after block 3.
    fn both_changes_go_through(experiment: &Experiment, weights: &[f32], change: &Change) {
        let task = experiment.task;
        let at_divisor = Function::new(sum_by_quotient(&experiment.divisor_rows, task), UNITS).changed(change);
        let at_summand = experiment.function.changed(change);
        for &triple in &sample()[..12] {
            let index = triple as usize;
            let (dividend, divisor) = operands(index / MODULUS);
            let (quotient, summand, right) = task.answer(index);
            let changed = |rows: &[f32], row: usize, function: &[f32], entry: usize| -> Vec<f64> {
                let row = rows[row * WIDTH..][..WIDTH].iter().zip(&function[entry * WIDTH..][..WIDTH]);
                row.map(|(value, change)| f64::from(*value) + f64::from(*change)).collect()
            };
            let replaced = [
                (6, 1, changed(&experiment.divisor_rows, index / MODULUS, &at_divisor, quotient)),
                (6, 2, changed(&experiment.summand_rows, index, &at_summand, quotient * MODULUS + summand)),
            ];
            let (exact, _) = reference_changed(Program::Third, weights, [dividend, divisor, summand], &replaced);
            let loss = exact.iter().map(|score| score.exp()).sum::<f64>().ln() - exact[right];
            let tallies = experiment.answers_to_both(&[triple], &|_| change.clone());
            let found = tallies.iter().map(|tally| tally.loss).sum::<f64>();
            assert!((found - loss).abs() < 1e-3, "{found} {loss}");
        }
    }

    /// A change at `b` or `c` goes through the rest of the network as in the FP64 model with the changed row put in.
    #[test]
    fn a_change_goes_through_the_later_blocks() {
        let task = Task::new(0, 0);
        let weights = weights(Program::Third);
        let network = Network::new(Program::Third, &weights);
        let change = Change::shift(&task, Basis::Characters, &[1, 2, 3, 5, 8, 48], 7);
        for place in [Place::Divisor { blocks: 2 }, Place::Summand { blocks: 3 }] {
            let experiment = Experiment::new(&network, &task, 3, place);
            let function = experiment.function.changed(&change);
            let mut moved = 0;
            for &triple in &sample()[..12] {
                let index = triple as usize;
                let (dividend, divisor) = operands(index / MODULUS);
                let (quotient, summand, right) = task.answer(index);
                let (rows, row, entry, position, writes) = match place {
                    Place::Divisor { blocks } => (&experiment.divisor_rows, index / MODULUS, quotient, 1, 2 * blocks),
                    Place::Summand { blocks } => {
                        (&experiment.summand_rows, index, quotient * MODULUS + summand, 2, 2 * blocks)
                    }
                };
                let row = rows[row * WIDTH..][..WIDTH].iter().zip(&function[entry * WIDTH..][..WIDTH]);
                let row = row.map(|(value, change)| f64::from(*value) + f64::from(*change)).collect();
                let window = [dividend, divisor, summand];
                let (plain, _) = reference(Program::Third, &weights, window);
                let (exact, _) = reference_changed(Program::Third, &weights, window, &[(writes, position, row)]);
                let loss = |scores: &[f64]| scores.iter().map(|score| score.exp()).sum::<f64>().ln() - scores[right];
                let tallies = experiment.answers(&[triple], &change, false, false);
                let found = tallies.iter().map(|tally| tally.loss).sum::<f64>();
                assert!((found - loss(&exact)).abs() < 1e-3, "{found} {}", loss(&exact));
                moved += usize::from((loss(&plain) - loss(&exact)).abs() > 1e-2);
            }
            assert!(moved > 6, "only {moved} of 12 losses moved");
            if place == (Place::Summand { blocks: 3 }) {
                both_changes_go_through(&experiment, &weights, &change);
            }
        }
    }

    fn agree(left: &Tallies, right: &Tallies) {
        for (left, right) in left.iter().zip(right) {
            assert_eq!((left.count, left.right, left.sums), (right.count, right.right, right.sums));
            assert!((left.loss - right.loss).abs() <= 1e-3 * (1.0 + left.count as f64));
        }
    }

    /// Changing nothing changes no answer at any place, whether once or after every write; removing everything
    /// makes the answers at `c` blind to `x`.
    #[test]
    fn changes_on_a_network_do_what_they_say() {
        let task = Task::new(0, 500);
        let network = Network::new(Program::Third, &weights(Program::Third));
        let triples = sample();
        let every: Vec<usize> = (1..=48).collect();
        for place in [Place::Divisor { blocks: 3 }, Place::Summand { blocks: 4 }] {
            let experiment = Experiment::new(&network, &task, 3, place);
            let plain = experiment.answers(&triples, &Change::nothing(), false, false);
            assert!(plain.iter().all(|tally| tally.same == tally.count));
            agree(&plain, &experiment.answers(&triples, &Change::nothing(), true, false));
            let waves = Basis::Waves.span(&task, &every);
            let kept = Change::keep(&waves, &vec![1.0; waves.len()]);
            agree(&plain, &experiment.answers(&triples, &kept, false, false));
            let removed = experiment.answers(&triples, &Change::remove_all(), false, false);
            let removed_waves = Change::remove(&waves, &vec![1.0; waves.len()]);
            agree(&removed, &experiment.answers(&triples, &removed_waves, false, false));
            if place != (Place::Summand { blocks: 4 }) {
                let nothing = |_: &Function| Change::nothing();
                agree(&plain, &experiment.answers_to_changed_reads(&triples, &nothing));
                // After block 3 `b` is read once more only, so changing the row or what is shown of it is the same.
                let removed_reads = experiment.answers_to_changed_reads(&triples, &|_| Change::remove_all());
                agree(&removed, &removed_reads);
                agree(&plain, &experiment.answers(&triples, &Change::nothing(), false, true));
            }
        }
    }
}
