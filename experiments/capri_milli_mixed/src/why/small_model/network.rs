//! The product model. A pair `(a, b)` gives the products `h_i = u_i(a) v_i(b)`, and they are read twice:
//!
//! `z(a, b, c, q) = Σ_i h_i [ T_i(c, q) + Σ_j f_j(i) g_j(c) w_j(q) ]`,
//!
//! by a table `T`, which has a number for each `(i, c, q)` and shares nothing between two `c`, and by the units
//! `f_j g_j w_j`, which can share a rule. Nothing tells the model a basis.

use super::task::Task;
use crate::data::Random;
use std::ops::Range;

/// `out += left · right`, `left` of `rows × inner` and `right` of `inner × columns`.
pub fn add_product(out: &mut [f64], left: &[f64], right: &[f64], inner: usize) {
    let columns = right.len() / inner;
    for (out, left) in out.chunks_exact_mut(columns).zip(left.chunks_exact(inner)) {
        for (four, rows) in left.chunks(4).zip(right.chunks(4 * columns)) {
            if let [first, second, third, fourth] = *four {
                let (one, rest) = rows.split_at(columns);
                let (two, rest) = rest.split_at(columns);
                let (three, last) = rest.split_at(columns);
                for ((((out, one), two), three), last) in out.iter_mut().zip(one).zip(two).zip(three).zip(last) {
                    *out += first * one + second * two + (third * three + fourth * last);
                }
            } else {
                for (value, row) in four.iter().zip(rows.chunks_exact(columns)) {
                    out.iter_mut().zip(row).for_each(|(out, entry)| *out += value * entry);
                }
            }
        }
    }
}

pub fn transposed(matrix: &[f64], columns: usize) -> Vec<f64> {
    let rows = matrix.len() / columns;
    let mut out = vec![0.0; matrix.len()];
    for (row, values) in matrix.chunks_exact(columns).enumerate() {
        values.iter().enumerate().for_each(|(column, value)| out[column * rows + row] = *value);
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Loss {
    /// The cross-entropy of the softmax.
    Cross,
    /// Half the square of the distance to the answer's indicator less `1 / p`.
    Square,
}

#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub prime: usize,
    /// The products `u_i(a) v_i(b)`.
    pub division: usize,
    /// The units `f_j g_j w_j`; 0 leaves the table alone.
    pub clock: usize,
    /// Whether there is a table.
    pub table: bool,
}

/// The deviations of the first weights.
#[derive(Clone, Copy, Debug)]
pub struct Start {
    pub division: f64,
    pub table: f64,
    pub clock: f64,
}

/// The groups of the weights, in their order.
pub const GROUPS: [&str; 6] = ["numerator", "denominator", "table", "reader", "shift", "writer"];

impl Shape {
    pub fn sizes(&self) -> [usize; 6] {
        let Shape { prime, division, clock, table } = *self;
        let cells = if table { division * prime * prime } else { 0 };
        [prime * division, prime * division, cells, clock * division, clock * prime, clock * prime]
    }

    pub fn ranges(&self) -> [Range<usize>; 6] {
        let mut start = 0;
        self.sizes().map(|size| {
            start += size;
            start - size..start
        })
    }

    pub fn initial(&self, start: Start, seed: u64) -> Vec<f64> {
        let mut random = Random(seed ^ 0x736d616c6c000002);
        let deviations = [start.division, start.division, start.table, start.clock, start.clock, start.clock];
        let mut draw = |(size, deviation): (usize, f64)| -> Vec<f64> {
            random.normals(size, deviation).into_iter().map(f64::from).collect()
        };
        self.sizes().into_iter().zip(deviations).flat_map(&mut draw).collect()
    }
}

/// The products of every pair, and the two tables that read them, `division × (c, q)`.
pub struct Forward {
    pub products: Vec<f64>,
    /// `Σ_j f_j(i) g_j(c) w_j(q)`.
    pub clock: Vec<f64>,
    /// `g_j(c) w_j(q)`.
    outer: Vec<f64>,
    /// The scores, `pair × (c, q)`.
    pub scores: Vec<f64>,
}

fn part<'a>(weights: &'a [f64], shape: &Shape, group: usize) -> &'a [f64] {
    &weights[shape.ranges()[group].clone()]
}

pub fn forward(shape: &Shape, task: &Task, weights: &[f64]) -> Forward {
    let Shape { prime, division, clock, .. } = *shape;
    let [numerator, denominator, table, reader, shift, writer] =
        [0, 1, 2, 3, 4, 5].map(|group| part(weights, shape, group));
    let mut products = Vec::with_capacity(task.pairs.len() * division);
    for &[a, b, _] in &task.pairs {
        let (above, below) = (&numerator[a * division..][..division], &denominator[b * division..][..division]);
        products.extend(above.iter().zip(below).map(|(above, below)| above * below));
    }
    let mut outer = Vec::with_capacity(clock * prime * prime);
    for (shift, writer) in shift.chunks_exact(prime).zip(writer.chunks_exact(prime)) {
        shift.iter().for_each(|shift| outer.extend(writer.iter().map(|writer| shift * writer)));
    }
    let mut rule = vec![0.0; division * prime * prime];
    if clock > 0 {
        add_product(&mut rule, &transposed(reader, division), &outer, clock);
    }
    let mut scores = vec![0.0; task.pairs.len() * prime * prime];
    let both: Vec<f64> =
        if shape.table { rule.iter().zip(table).map(|(rule, cell)| rule + cell).collect() } else { rule.clone() };
    add_product(&mut scores, &products, &both, division);
    Forward { products, clock: rule, outer, scores }
}

/// Turns the scores of one triple, counted `count` times, into the slope of its loss, and returns the loss.
fn slope_of_one(loss: Loss, answer: usize, row: &mut [f64], count: f64) -> f64 {
    match loss {
        Loss::Cross => {
            let largest = row.iter().copied().fold(f64::MIN, f64::max);
            row.iter_mut().for_each(|score| *score = (*score - largest).exp());
            let sum: f64 = row.iter().sum();
            let value = -count * (row[answer] / sum).ln();
            row.iter_mut().for_each(|share| *share *= count / sum);
            row[answer] -= count;
            value
        }
        Loss::Square => {
            let mean = 1.0 / row.len() as f64;
            row.iter_mut().for_each(|score| *score += mean);
            row[answer] -= 1.0;
            let value = 0.5 * count * row.iter().map(|rest| rest * rest).sum::<f64>();
            row.iter_mut().for_each(|rest| *rest *= count);
            value
        }
    }
}

/// Turns the scores into the slope of the loss, each triple `t` counted `counts[t]` times, and returns the loss.
pub fn slope(loss: Loss, task: &Task, scores: &mut [f64], counts: &[f64]) -> f64 {
    let rows = scores.chunks_exact_mut(task.prime).zip(counts).enumerate();
    rows.map(|(triple, (row, &count))| {
        if count == 0.0 {
            row.fill(0.0);
            return 0.0;
        }
        slope_of_one(loss, task.answer(triple), row, count)
    })
    .sum()
}

/// The gradient of the mean loss of the triples `batch`: [`forward`], [`slope`] and [`backward`] of those alone.
pub fn of_batch(loss: Loss, shape: &Shape, task: &Task, weights: &[f64], batch: &[usize]) -> Vec<f64> {
    let Shape { prime, division, clock, .. } = *shape;
    let ranges = shape.ranges();
    let [numerator, denominator, table, reader, shift, writer] =
        [0, 1, 2, 3, 4, 5].map(|group| part(weights, shape, group));
    let mut gradient = vec![0.0; weights.len()];
    let count = 1.0 / batch.len() as f64;
    let by_product = transposed(reader, division);
    let mut of_products = vec![0.0; division];
    let (mut units, mut turned, mut pulls) = (vec![0.0; clock], vec![0.0; clock], vec![0.0; clock]);
    let mut scores = vec![0.0; prime];
    for &triple in batch {
        let ([a, b, _], c) = (task.pairs[triple / prime], triple % prime);
        let (above, below) = (&numerator[a * division..][..division], &denominator[b * division..][..division]);
        let products: Vec<f64> = above.iter().zip(below).map(|(above, below)| above * below).collect();
        scores.fill(0.0);
        let cell = |unit: usize| (unit * prime + c) * prime;
        if shape.table {
            for (unit, product) in products.iter().enumerate() {
                scores.iter_mut().zip(&table[cell(unit)..]).for_each(|(score, cell)| *score += product * cell);
            }
        }
        if clock > 0 {
            units.fill(0.0);
            add_product(&mut units, &products, &by_product, division);
            turned
                .iter_mut()
                .zip(&units)
                .enumerate()
                .for_each(|(j, (turned, unit))| *turned = unit * shift[j * prime + c]);
            add_product(&mut scores, &turned, writer, clock);
        }
        slope_of_one(loss, task.answer(triple), &mut scores, count);
        of_products.fill(0.0);
        if shape.table {
            for (unit, product) in products.iter().enumerate() {
                let row = &table[cell(unit)..][..prime];
                of_products[unit] = row.iter().zip(&scores).map(|(cell, push)| cell * push).sum();
                let sums = &mut gradient[ranges[2].start + cell(unit)..][..prime];
                sums.iter_mut().zip(&scores).for_each(|(sum, push)| *sum += product * push);
            }
        }
        for j in 0..clock {
            let pull: f64 = writer[j * prime..][..prime].iter().zip(&scores).map(|(writer, push)| writer * push).sum();
            gradient[ranges[4].start + j * prime + c] += pull * units[j];
            pulls[j] = pull * shift[j * prime + c];
            let of_writer = &mut gradient[ranges[5].start + j * prime..][..prime];
            of_writer.iter_mut().zip(&scores).for_each(|(sum, push)| *sum += turned[j] * push);
            let of_reader = &mut gradient[ranges[3].start + j * division..][..division];
            of_reader.iter_mut().zip(&products).for_each(|(sum, product)| *sum += pulls[j] * product);
        }
        if clock > 0 {
            add_product(&mut of_products, &pulls, reader, clock);
        }
        for (unit, push) in of_products.iter().enumerate() {
            gradient[ranges[0].start + a * division + unit] += push * below[unit];
            gradient[ranges[1].start + b * division + unit] += push * above[unit];
        }
    }
    gradient
}
/// The gradient, from the slope of the loss in the scores.
pub fn backward(shape: &Shape, task: &Task, weights: &[f64], forward: &Forward, slope: &[f64]) -> Vec<f64> {
    let Shape { prime, division, clock, .. } = *shape;
    let cells = prime * prime;
    let [numerator, denominator, table, reader, shift, writer] =
        [0, 1, 2, 3, 4, 5].map(|group| part(weights, shape, group));
    let ranges = shape.ranges();
    let mut gradient = vec![0.0; weights.len()];
    let mut of_cells = vec![0.0; division * cells];
    add_product(&mut of_cells, &transposed(&forward.products, division), slope, task.pairs.len());
    let both: Vec<f64> = if shape.table {
        forward.clock.iter().zip(table).map(|(rule, cell)| rule + cell).collect()
    } else {
        forward.clock.clone()
    };
    let mut of_products = vec![0.0; forward.products.len()];
    add_product(&mut of_products, slope, &transposed(&both, cells), cells);
    for (&[a, b, _], of_products) in task.pairs.iter().zip(of_products.chunks_exact(division)) {
        for (unit, push) in of_products.iter().enumerate() {
            gradient[ranges[0].start + a * division + unit] += push * denominator[b * division + unit];
            gradient[ranges[1].start + b * division + unit] += push * numerator[a * division + unit];
        }
    }
    if clock > 0 {
        add_product(&mut gradient[ranges[3].clone()], &forward.outer, &transposed(&of_cells, cells), cells);
        let mut of_outer = vec![0.0; clock * cells];
        add_product(&mut of_outer, reader, &of_cells, division);
        for unit in 0..clock {
            let (shift, writer) = (&shift[unit * prime..][..prime], &writer[unit * prime..][..prime]);
            for (c, row) in of_outer[unit * cells..][..cells].chunks_exact(prime).enumerate() {
                gradient[ranges[4].start + unit * prime + c] =
                    row.iter().zip(writer).map(|(push, writer)| push * writer).sum();
                let of_writer = &mut gradient[ranges[5].start + unit * prime..][..prime];
                of_writer.iter_mut().zip(row).for_each(|(sum, push)| *sum += push * shift[c]);
            }
        }
    }
    if shape.table {
        gradient[ranges[2].clone()].copy_from_slice(&of_cells);
    }
    gradient
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The gradient of a batch by its triples alone is that of the whole table with the others counted 0 times.
    #[test]
    fn a_batch_has_the_gradient_of_its_triples() {
        let task = Task::new(7, false, 5, 0.7, 4);
        let shape = Shape { prime: 7, division: 5, clock: 9, table: true };
        let weights = shape.initial(Start { division: 0.7, table: 0.5, clock: 0.8 }, 3);
        let batch = [task.trained[3], task.trained[8], task.trained[3], task.trained[50]];
        let mut counts = vec![0.0; task.part.len()];
        batch.iter().for_each(|&triple| counts[triple] += 0.25);
        let mut pass = forward(&shape, &task, &weights);
        let mut scores = std::mem::take(&mut pass.scores);
        slope(Loss::Cross, &task, &mut scores, &counts);
        let whole = backward(&shape, &task, &weights, &pass, &scores);
        let part = of_batch(Loss::Cross, &shape, &task, &weights, &batch);
        assert!(whole.iter().zip(&part).all(|(whole, part)| (whole - part).abs() < 1e-14));
    }

    /// The gradient of both losses against central differences, in every group of weights.
    #[test]
    fn the_gradient_is_the_slope_of_the_loss() {
        let task = Task::new(5, true, 3, 0.6, 1);
        let mut counts = vec![0.0; task.part.len()];
        task.trained.iter().enumerate().for_each(|(i, &triple)| counts[triple] = 0.01 * (1 + i % 3) as f64);
        for table in [true, false] {
            let shape = Shape { prime: 5, division: 4, clock: 6, table };
            let weights = shape.initial(Start { division: 0.7, table: 0.5, clock: 0.8 }, 2);
            for loss in [Loss::Cross, Loss::Square] {
                let value = |weights: &[f64]| slope(loss, &task, &mut forward(&shape, &task, weights).scores, &counts);
                let mut pass = forward(&shape, &task, &weights);
                let mut scores = std::mem::take(&mut pass.scores);
                slope(loss, &task, &mut scores, &counts);
                let gradient = backward(&shape, &task, &weights, &pass, &scores);
                for index in (0..weights.len()).step_by(7) {
                    let moved = |by: f64| {
                        let mut weights = weights.clone();
                        weights[index] += by;
                        value(&weights)
                    };
                    let difference = (moved(1e-5) - moved(-1e-5)) / 2e-5;
                    assert!(
                        (difference - gradient[index]).abs() < 1e-8,
                        "{loss:?} {index}: {difference} {}",
                        gradient[index]
                    );
                }
            }
        }
    }
}
