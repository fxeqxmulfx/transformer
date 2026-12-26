//! AdamW on drawn batches, watched by the conditions of the theorems.
//!
//!     joint-layers adam|guarded PRIME FIRST_WIDTH SECOND_WIDTH DECAY SIZE STEPS RATE WEAR BATCH SEED...
//!
//! The network and the random start are those of `joint-layers`. An update draws `BATCH` questions with replacement from all of
//! them, takes the gradient of the error on them times the number of all questions over `BATCH`, which has the gradient of the
//! error on all questions as its mean, and moves every real number among the weights by AdamW with the moments `0.9` and
//! `0.98`, `1e-8` in the denominator and the weight decay `WEAR`. With `BATCH` equal to `0` it takes the gradient on all
//! questions. The rate rises over the first hundredth of the updates to `RATE` and falls as half a cosine over the last tenth,
//! as in the runs of `capri_milli_mixed`.
//!
//! `DECAY` is the weight decay of the loss `jointLoss` that watches the run. It is not the one of AdamW and may be any number
//! above `0`. At every update the program computes the loss and its gradient on all questions and asks
//!
//! * `down`: does the loss fall in the direction of the step, to first order? If not, the step is safe at no rate;
//! * `fresh`: are the moments fresh, as in `HasFreshMoments` of `AdamSafe.lean`? Then the step is down;
//! * `slow`: is the rate as small as `isSafeStep_adam` asks? The rate times the bend is then at most the mean of what AdamW
//!   divides by, `adamSpread`, where every number counts with the square of its direction;
//! * `each`: is the rate times the bend at most `adamSpread` for every single number that moves? Then the step is slow;
//! * `certified`: is the step both fresh and slow? Then it is safe, by `isSafeStep_adam`;
//! * `safe`: is the step an `IsSafeStep` of `JointWatchStep.lean`?
//! * `falls`: is the loss lower after the step?
//!
//! `paid` is the sum over the steps of what `stepCost` of `JointStepCost.lean` says a step costs at most, if this is above `0`,
//! and `risen` the sum of all rises that happened. The other numbers are medians. `stale` is what `HasFreshMoments` compares,
//! the squared distance of the moments from the gradient over that of `0`, so fresh moments have at most `1`. `too long` is the
//! rate taken over the largest rate at which a step in this direction is safe, `safe rate` this largest rate, both over the
//! steps that go down. `too fast` is the rate times the bend over the mean that `slow` allows, and `for each` the same over the
//! least `adamSpread`, so these are at most `1` for the steps that are `slow` and `each`.
//!
//! The last line of a run is about all its steps and names the first twenty safe ones, counted from 0.
//!
//! With `guarded` instead of `adam` every step takes the largest safe rate if `RATE` is above it, and none if the step is not
//! down. So `safe_run_stays_right` holds for the whole run, up to rounding.

use crate::matrix::Matrix;
use crate::network::{Residues, Weights, count_right, loss, square};
use crate::rates::{bend_of, right_level, seen_square};
use crate::{Draws, start};

/// The place of the numerator, the place of the denominator and the summand.
type Question = (usize, usize, usize);

pub struct Plan {
    pub widths: (usize, usize),
    pub decay: f64,
    pub size: f64,
    pub steps: usize,
    pub rate: f64,
    pub wear: f64,
    pub batch: usize,
    pub guarded: bool,
}

fn conjugate_product(first: (f64, f64), second: (f64, f64)) -> (f64, f64) {
    (first.0 * second.0 + first.1 * second.1, first.1 * second.0 - first.0 * second.1)
}

/// Adds to the entry `(row, column)`.
fn add_at(table: &mut Matrix, row: usize, column: usize, value: (f64, f64)) {
    let index = row * table.columns + column;
    table.real[index] += value.0;
    table.imaginary[index] += value.1;
}

/// The columns `chosen` of a table, one for each row of the result.
fn columns(table: &Matrix, chosen: impl Fn(usize) -> usize, count: usize) -> Matrix {
    Matrix::from(count, table.rows, |row, unit| table.at(unit, chosen(row)))
}

/// The gradient of the sum over `questions` of half the squared error, times `scale`, by four threads.
pub fn batch_slope(residues: &Residues, weights: &Weights, questions: &[Question], scale: f64) -> Weights {
    let mut whole = zero(weights);
    std::thread::scope(|scope| {
        let parts: Vec<_> = questions
            .chunks(questions.len().div_ceil(4))
            .map(|part| scope.spawn(move || slope_of(residues, weights, part)))
            .collect();
        for part in parts {
            whole.iter_mut().zip(&part.join().unwrap()).for_each(|(sum, slope)| sum.add(scale, slope));
        }
    });
    whole
}

/// The gradient of the sum over `questions` of half the squared error.
fn slope_of(residues: &Residues, weights: &Weights, questions: &[Question]) -> Weights {
    let [numerators, denominators, writes, reads, summands, outs] = weights;
    let (prime, count) = (residues.prime, questions.len());
    let bond = reads.times(&writes.turned(false));
    let first = columns(numerators, |row| questions[row].0, count);
    let second = columns(denominators, |row| questions[row].1, count);
    let products = first.entrywise(&second);
    let read = products.times(&bond.turned(false));
    let summand = columns(summands, |row| questions[row].2, count);
    let mut gap = read.entrywise(&summand).times(outs);
    for (row, (numerator, denominator, added)) in questions.iter().enumerate() {
        let quotient = residues.residue(residues.quotient(*numerator, *denominator));
        add_at(&mut gap, row, (quotient + added) % prime, (-1.0, 0.0));
    }
    let out_slope = read.entrywise(&summand).turned(true).times(&gap);
    let pull = gap.times(&outs.turned(true));
    let read_pull = pull.entrywise(&summand.conjugate());
    let bond_slope = read_pull.turned(false).times(&products.conjugate());
    let product_pull = read_pull.times(&bond.conjugate());
    let write_slope = bond_slope.turned(false).times(&reads.clone().conjugate());
    let read_slope = bond_slope.times(&writes.clone().conjugate());
    let mut numerator_slope = Matrix::zero(numerators.rows, numerators.columns);
    let mut denominator_slope = Matrix::zero(denominators.rows, denominators.columns);
    let mut summand_slope = Matrix::zero(summands.rows, summands.columns);
    for (row, (numerator, denominator, added)) in questions.iter().enumerate() {
        for unit in 0..numerators.rows {
            let value = product_pull.at(row, unit);
            add_at(&mut numerator_slope, unit, *numerator, conjugate_product(value, second.at(row, unit)));
            add_at(&mut denominator_slope, unit, *denominator, conjugate_product(value, first.at(row, unit)));
        }
        for unit in 0..summands.rows {
            add_at(&mut summand_slope, unit, *added, conjugate_product(pull.at(row, unit), read.at(row, unit)));
        }
    }
    [numerator_slope, denominator_slope, write_slope, read_slope, summand_slope, out_slope]
}

fn numbers(weights: &Weights) -> impl Iterator<Item = &f64> {
    weights.iter().flat_map(|table| table.real.iter().chain(&table.imaginary))
}

fn numbers_mut(weights: &mut Weights) -> impl Iterator<Item = &mut f64> {
    weights.iter_mut().flat_map(|table| table.real.iter_mut().chain(table.imaginary.iter_mut()))
}

fn inner(first: &Weights, second: &Weights) -> f64 {
    numbers(first).zip(numbers(second)).map(|(one, two)| one * two).sum()
}

fn zero(weights: &Weights) -> Weights {
    [0, 1, 2, 3, 4, 5].map(|part| Matrix::zero(weights[part].rows, weights[part].columns))
}

/// The moments of AdamW after `step` updates.
struct Moments {
    first: Weights,
    second: Weights,
    step: i32,
}

impl Moments {
    /// `adamDirection` and `adamSpread` of `AdamStep.lean` and `AdamSafe.lean`: the update is minus the rate times the first,
    /// and the second is what the first moment is divided by.
    fn update(&mut self, weights: &Weights, slope: &Weights, wear: f64) -> (Weights, Weights) {
        self.step += 1;
        let (first_left, second_left) = (1.0 - 0.9f64.powi(self.step), 1.0 - 0.98f64.powi(self.step));
        let (mut direction, mut spread) = (weights.clone(), weights.clone());
        let moments = numbers_mut(&mut self.first).zip(numbers_mut(&mut self.second));
        let values = numbers_mut(&mut direction).zip(numbers_mut(&mut spread));
        for (((value, spread), slope), (first, second)) in values.zip(numbers(slope)).zip(moments) {
            *first = 0.9 * *first + 0.1 * slope;
            *second = 0.98 * *second + 0.02 * slope * slope;
            *spread = (*second / second_left).sqrt() + 1e-8;
            *value = wear * *value + *first / first_left / *spread;
        }
        (direction, spread)
    }
}

/// `changeBend` of `JointWatchStep.lean`: how much the loss can bend on the way of a step that is safe.
fn change_bend(seen: f64, length: f64, value: f64, decay: f64) -> f64 {
    bend_of((seen + length).powi(2) / 6.0, value, decay)
}

/// `stepCost` of `JointStepCost.lean`.
fn step_cost(seen: f64, length: f64, error: f64, decay: f64, slope: f64) -> f64 {
    let mean = (seen + length).powi(2) / 6.0;
    let gap = (2.0 * error).sqrt() + (6.0 * mean.powi(5)).sqrt() * length;
    slope + bend_of(mean, gap * gap / 2.0, decay) / 2.0 * length * length
}

/// The rate taken over the largest one at which a step in the same direction is safe, by halving.
fn too_long(seen: f64, length: f64, value: f64, decay: f64, slope: f64) -> f64 {
    let safe = |share: f64| change_bend(seen, share * length, value, decay) * share * length * length <= -2.0 * slope;
    let (mut below, mut above) = (0.0, 1.0);
    while safe(above) && above < 1e12 {
        (below, above) = (above, 2.0 * above);
    }
    for _ in 0..60 {
        let middle = 0.5 * (below + above);
        if safe(middle) { below = middle } else { above = middle }
    }
    1.0 / below
}

/// What `HasFreshMoments` compares: at most `1` when the moments are fresh.
fn stale(direction: &Weights, spread: &Weights, gradient: &Weights) -> f64 {
    let (mut miss, mut whole) = (0.0, 0.0);
    for ((direction, spread), slope) in numbers(direction).zip(numbers(spread)).zip(numbers(gradient)) {
        miss += (spread * direction - slope).powi(2) / spread;
        whole += slope * slope / spread;
    }
    miss / whole
}

/// The mean of what AdamW divides by, where every number counts with the square of its direction, and the least of it over the
/// numbers that move.
fn spreads(direction: &Weights, spread: &Weights) -> (f64, f64) {
    let (mut sum, mut whole, mut least) = (0.0, 0.0, f64::INFINITY);
    for (direction, spread) in numbers(direction).zip(numbers(spread)).filter(|(direction, _)| **direction != 0.0) {
        sum += spread * direction * direction;
        whole += direction * direction;
        least = least.min(*spread);
    }
    (sum / whole, least)
}

fn median(values: &mut [f64]) -> String {
    values.sort_by(f64::total_cmp);
    values.get(values.len() / 2).map_or("none".to_string(), |value| format!("{value:.1e}"))
}

#[derive(Default)]
struct Tally {
    steps: usize,
    down: usize,
    fresh: usize,
    slow: usize,
    each: usize,
    certified: usize,
    safe: usize,
    falls: usize,
    paid: f64,
    risen: f64,
    stale: Vec<f64>,
    ratios: Vec<f64>,
    rates: Vec<f64>,
    fast: Vec<f64>,
    fast_for_each: Vec<f64>,
}

impl Tally {
    fn described(&mut self) -> String {
        format!(
            "of {} steps down {} fresh {} slow {} each {} certified {} safe {} falls {} paid {:.1e} risen {:.2e} stale {} too long {} safe rate {} too fast {} for each {}",
            self.steps,
            self.down,
            self.fresh,
            self.slow,
            self.each,
            self.certified,
            self.safe,
            self.falls,
            self.paid,
            self.risen,
            median(&mut self.stale),
            median(&mut self.ratios),
            median(&mut self.rates),
            median(&mut self.fast),
            median(&mut self.fast_for_each)
        )
    }
}

fn scheduled(step: usize, steps: usize) -> f64 {
    let (warmup, cooldown) = ((steps / 100).max(1), steps / 10);
    if step < warmup {
        (step + 1) as f64 / warmup as f64
    } else if step + cooldown >= steps {
        let share = (step + cooldown - steps) as f64 / cooldown as f64;
        0.5 * (1.0 + (std::f64::consts::PI * share).cos())
    } else {
        1.0
    }
}

pub fn run(residues: &Residues, plan: &Plan, seed: u64) {
    let prime = residues.prime;
    let questions = (prime * prime * (prime - 1)) as f64;
    let mut weights = start(prime, plan.widths.0, plan.widths.1, plan.size, seed);
    let mut draws = Draws(seed.wrapping_mul(0x9FB21C651E98DF25) ^ 0x5851F42D4C957F2D);
    let mut moments = Moments { first: zero(&weights), second: zero(&weights), step: 0 };
    let (mut value, mut error, mut gradient) = loss(residues, &weights, plan.decay);
    let level = right_level(prime, plan.decay);
    let (mut tally, mut whole, mut report) = (Tally::default(), Tally::default(), 0);
    let mut safe_steps = Vec::new();
    for step in 0..=plan.steps {
        if step == report || step == plan.steps {
            report = (2 * report).max(1);
            println!(
                "seed {seed} step {step} loss {value:.4} error {error:.4} right {} seen square {:.2} squares {:.1}{}; {}",
                count_right(residues, &weights),
                seen_square(&weights),
                square(&weights),
                if value < level { " below rightLevel" } else { "" },
                std::mem::take(&mut tally).described()
            );
        }
        if step == plan.steps {
            break;
        }
        let slope = if plan.batch == 0 {
            let mut slope = gradient.clone();
            slope.iter_mut().zip(&weights).for_each(|(slope, weight)| slope.add(-plan.decay, weight));
            slope
        } else {
            let mut below = |bound: usize| ((draws.uniform() * bound as f64) as usize).min(bound - 1);
            let batch: Vec<_> = (0..plan.batch).map(|_| (below(prime), below(prime - 1), below(prime))).collect();
            batch_slope(residues, &weights, &batch, questions / plan.batch as f64)
        };
        let mut rate = plan.rate * scheduled(step, plan.steps);
        let (direction, spread) = moments.update(&weights, &slope, plan.wear);
        let (seen, size) = (seen_square(&weights).sqrt(), square(&direction).sqrt());
        let speed = inner(&gradient, &direction);
        let ratio =
            if speed > 0.0 { too_long(seen, rate * size, value, plan.decay, -rate * speed) } else { f64::INFINITY };
        let (safe_rate, taken) = (rate / ratio, rate);
        if plan.guarded {
            rate = rate.min((1.0 - 1e-9) * safe_rate);
        }
        let (length, first_order) = (rate * size, -rate * speed);
        let stale = stale(&direction, &spread, &gradient);
        let bend = change_bend(seen, length, value, plan.decay);
        let safe = bend * length * length <= -2.0 * first_order;
        let (mean, least) = spreads(&direction, &spread);
        let (fast, fast_for_each) = (rate * bend / mean, rate * bend / least);
        assert!(safe || stale > 1.0 - 1e-9 || fast > 1.0 - 1e-9, "a fresh and slow step is not safe at step {step}");
        let cost = step_cost(seen, length, error, plan.decay, first_order);
        weights.iter_mut().zip(&direction).for_each(|(weight, direction)| weight.add(-rate, direction));
        let before = value;
        (value, error, gradient) = loss(residues, &weights, plan.decay);
        assert!(!safe || value <= before + 1e-9 * (1.0 + before), "a safe step raises the loss at step {step}");
        assert!(value - before <= cost + 1e-9 * (1.0 + before), "a step costs more than stepCost at step {step}");
        for tally in [&mut tally, &mut whole] {
            tally.steps += 1;
            tally.down += usize::from(speed > 0.0);
            tally.fresh += usize::from(stale <= 1.0);
            tally.stale.push(stale);
            tally.slow += usize::from(fast <= 1.0);
            tally.each += usize::from(fast_for_each <= 1.0);
            tally.certified += usize::from(stale <= 1.0 && fast <= 1.0);
            tally.fast.push(fast);
            tally.fast_for_each.push(fast_for_each);
            tally.safe += usize::from(safe);
            tally.falls += usize::from(value < before);
            tally.paid += cost.max(0.0);
            tally.risen += (value - before).max(0.0);
            if speed > 0.0 {
                tally.ratios.push(taken / safe_rate);
                tally.rates.push(safe_rate);
            }
        }
        if safe {
            safe_steps.push(step);
        }
    }
    let named: Vec<String> = safe_steps.iter().take(20).map(|step| step.to_string()).collect();
    println!("seed {seed} whole run {}; the first safe steps {}", whole.described(), named.join(" "));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A batch that has every question once, with the scale `1`, has the gradient of the error on all questions.
    #[test]
    fn a_batch_of_all_questions_has_the_whole_gradient() {
        let residues = Residues::new(7);
        let weights = start(7, 5, 4, 1.1, 3);
        let mut batch = Vec::new();
        for numerator in 0..7 {
            for denominator in 0..6 {
                batch.extend((0..7).map(|summand| (numerator, denominator, summand)));
            }
        }
        let slope = batch_slope(&residues, &weights, &batch, 1.0);
        let (_, _, whole) = loss(&residues, &weights, 0.0);
        for (one, two) in numbers(&slope).zip(numbers(&whole)) {
            assert!((one - two).abs() < 1e-9);
        }
    }

    #[test]
    fn the_first_step_of_adam_moves_every_number_by_the_rate() {
        let weights = start(7, 5, 4, 1.1, 3);
        let slope = start(7, 5, 4, 1.0, 4);
        let mut moments = Moments { first: zero(&weights), second: zero(&weights), step: 0 };
        let (direction, spread) = moments.update(&weights, &slope, 0.0);
        for (direction, slope) in numbers(&direction).zip(numbers(&slope)) {
            assert!((direction - slope / (slope.abs() + 1e-8)).abs() < 1e-9);
        }
        assert!(stale(&direction, &spread, &slope) < 1e-9);
    }

    /// With fresh moments the loss falls to first order, `hasFreshMoments_iff` in `AdamSafe.lean`.
    #[test]
    fn fresh_moments_go_down() {
        let mut fresh = 0;
        for seed in 0..40 {
            let [before, now, weights] = [0, 100, 200].map(|more| start(7, 5, 4, 1.0, seed + more));
            let mut moments = Moments { first: zero(&weights), second: zero(&weights), step: 0 };
            moments.update(&weights, &before, 0.01);
            let (direction, spread) = moments.update(&weights, &now, 0.01);
            if stale(&direction, &spread, &now) <= 1.0 {
                fresh += 1;
                assert!(inner(&direction, &now) > 0.0);
            }
        }
        assert!(fresh > 0);
    }

    /// The cost of a step is above what it costs, for steps in directions that have nothing to do with the gradient.
    #[test]
    fn no_step_costs_more_than_its_cost() {
        let residues = Residues::new(7);
        for seed in 0..6 {
            let weights = start(7, 9, 8, 1.3, seed);
            let (value, error, gradient) = loss(&residues, &weights, 0.1);
            for size in [0.01, 0.1, 0.6] {
                let change = start(7, 9, 8, size, seed + 50);
                let length = square(&change).sqrt();
                let cost = step_cost(seen_square(&weights).sqrt(), length, error, 0.1, inner(&gradient, &change));
                let mut next = weights.clone();
                next.iter_mut().zip(&change).for_each(|(weight, change)| weight.add(1.0, change));
                assert!(loss(&residues, &next, 0.1).0 <= value + cost);
            }
        }
    }
}
