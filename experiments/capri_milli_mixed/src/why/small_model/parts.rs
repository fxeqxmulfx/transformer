//! What the scores of the product model are made of: how much of the answer the table gives and how much the units.

use super::network::{Forward, Shape, add_product};
use super::task::{Part, Task};
use std::f64::consts::TAU;

/// The share of the triples of `part` whose highest score is the answer's; `None` where there are none.
pub fn right(task: &Task, scores: &[f64], part: Part) -> Option<f64> {
    let (mut count, mut hits) = (0, 0);
    for (triple, row) in scores.chunks_exact(task.prime).enumerate().filter(|(triple, _)| task.part[*triple] == part) {
        let answer = task.answer(triple);
        count += 1;
        hits += usize::from(row.iter().enumerate().all(|(q, score)| q == answer || *score < row[answer]));
    }
    (count > 0).then(|| hits as f64 / count as f64)
}

/// `clock(s)`, the mean score over all triples of the candidate `s` past the answer, less its mean over `s`.
pub fn mean_shape(task: &Task, scores: &[f64]) -> Vec<f64> {
    let prime = task.prime;
    let mut shape = vec![0.0; prime];
    for (triple, row) in scores.chunks_exact(prime).enumerate() {
        let answer = task.answer(triple);
        row.iter().enumerate().for_each(|(q, score)| shape[(q + prime - answer) % prime] += score);
    }
    let mean = shape.iter().sum::<f64>() / prime as f64;
    shape.iter().map(|sum| (sum - mean) * prime as f64 / scores.len() as f64).collect()
}

/// The amplitude of each wave `1..=(p − 1) / 2` of a shape: 1 for each where the answer leads every other candidate by 1.
pub fn waves(shape: &[f64]) -> Vec<f64> {
    let prime = shape.len();
    let wave = |k: usize| (0..prime).map(|s| shape[s] * (TAU * (k * s % prime) as f64 / prime as f64).cos()).sum();
    (1..=(prime - 1) / 2).map(wave).collect()
}

pub struct Parts {
    /// The lead of the answer over the mean of the others that the table and the units give, on the mean of all triples.
    pub table: f64,
    pub clock: f64,
    pub table_waves: Vec<f64>,
    pub clock_waves: Vec<f64>,
    /// The root mean square of the part of all scores that is a function of `q − x − c`, and of the rest of them.
    pub shape: f64,
    pub rest: f64,
    /// Of the scores' mean over the pairs of each quotient, the root mean square of what is a function of `q − x − c` over the wrong candidates, less
    /// its mean there, the clock's shape, and of what no function of it, of `q` with `x`, or of `q` with `c` gives, the table of the pairs.
    pub wrong: f64,
    pub pairs: f64,
    /// The share of the products' mean square that is a function of `a / b`.
    pub quotient: f64,
}

impl Parts {
    pub fn of(shape: &Shape, task: &Task, pass: &Forward) -> Self {
        let mut units = vec![0.0; pass.scores.len()];
        add_product(&mut units, &pass.products, &pass.clock, shape.division);
        let of_units = mean_shape(task, &units);
        let of_all = mean_shape(task, &pass.scores);
        let of_table: Vec<f64> = of_all.iter().zip(&of_units).map(|(all, units)| all - units).collect();
        let prime = task.prime;
        let lead = |shape: &[f64]| shape[0] * prime as f64 / (prime - 1) as f64;
        let square = of_all.iter().map(|value| value * value).sum::<f64>() / prime as f64;
        let mut whole = 0.0;
        for row in pass.scores.chunks_exact(prime) {
            let mean = row.iter().sum::<f64>() / prime as f64;
            whole += row.iter().map(|score| (score - mean).powi(2)).sum::<f64>();
        }
        let rest = (whole / pass.scores.len() as f64 - square).max(0.0);
        Self {
            table: lead(&of_table),
            clock: lead(&of_units),
            table_waves: waves(&of_table),
            clock_waves: waves(&of_units),
            shape: square.sqrt(),
            rest: rest.sqrt(),
            wrong: wrong(&of_all),
            pairs: table_of_pairs(task, &pass.scores, &of_all),
            quotient: quotient(shape, task, &pass.products),
        }
    }
}

fn wrong(shape: &[f64]) -> f64 {
    let mean = shape[1..].iter().sum::<f64>() / (shape.len() - 1) as f64;
    (shape[1..].iter().map(|value| (value - mean).powi(2)).sum::<f64>() / shape.len() as f64).sqrt()
}

fn table_of_pairs(task: &Task, scores: &[f64], clock: &[f64]) -> f64 {
    let prime = task.prime;
    let cells = prime * prime;
    let mut means = vec![0.0; prime * cells];
    let mut counts = vec![0.0f64; prime];
    for (&[_, _, x], rows) in task.pairs.iter().zip(scores.chunks_exact(cells)) {
        counts[x] += 1.0;
        means[x * cells..].iter_mut().zip(rows).for_each(|(mean, score)| *mean += score);
    }
    for (x, rows) in means.chunks_exact_mut(cells).enumerate() {
        for (c, row) in rows.chunks_exact_mut(prime).enumerate() {
            row.iter_mut().for_each(|value| *value /= counts[x].max(1.0));
            let mean = row.iter().sum::<f64>() / prime as f64;
            row.iter_mut().enumerate().for_each(|(q, value)| *value -= mean + clock[(q + 2 * prime - x - c) % prime]);
        }
    }
    // What is left, less its means over `c` and over `x` at each candidate.
    let there: Vec<usize> = (0..prime).filter(|&x| counts[x] > 0.0).collect();
    let at = |x: usize, c: usize, q: usize| means[(x * prime + c) * prime + q];
    let mut sum = 0.0;
    for q in 0..prime {
        let of_quotient: Vec<f64> =
            there.iter().map(|&x| (0..prime).map(|c| at(x, c, q)).sum::<f64>() / prime as f64).collect();
        let of_shift: Vec<f64> =
            (0..prime).map(|c| there.iter().map(|&x| at(x, c, q)).sum::<f64>() / there.len() as f64).collect();
        let whole = of_quotient.iter().sum::<f64>() / there.len() as f64;
        for (&x, of_quotient) in there.iter().zip(&of_quotient) {
            sum += (0..prime).map(|c| (at(x, c, q) - of_quotient - of_shift[c] + whole).powi(2)).sum::<f64>();
        }
    }
    (sum / (there.len() * cells) as f64).sqrt()
}

fn quotient(shape: &Shape, task: &Task, products: &[f64]) -> f64 {
    let mut sums = vec![0.0; task.prime * shape.division];
    let mut counts = vec![0.0; task.prime];
    let mut whole = 0.0;
    for (&[_, _, x], row) in task.pairs.iter().zip(products.chunks_exact(shape.division)) {
        counts[x] += 1.0;
        sums[x * shape.division..].iter_mut().zip(row).for_each(|(sum, value)| *sum += value);
        whole += row.iter().map(|value| value * value).sum::<f64>();
    }
    let rows = sums.chunks_exact(shape.division).zip(counts).filter(|(_, count)| *count > 0.0);
    rows.map(|(sums, count)| sums.iter().map(|sum| sum * sum).sum::<f64>() / count).sum::<f64>() / whole.max(1e-300)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Scores that are a clock of one wave, a table on trained pairs, and nothing else, are read as such.
    #[test]
    fn a_known_clock_is_read() {
        let task = Task::new(7, false, 4, 1.0, 5);
        let mut scores = vec![0.0; task.pairs.len() * 49];
        for (triple, row) in scores.chunks_exact_mut(7).enumerate() {
            let answer = task.answer(triple);
            for (q, score) in row.iter_mut().enumerate() {
                *score = 3.0 * (TAU * 2.0 * (q as f64 - answer as f64) / 7.0).cos() + 5.0;
            }
        }
        let found = waves(&mean_shape(&task, &scores));
        // Of the wave 2 the sum of squares of a cosine over 7 places is 3.5.
        assert!(found.iter().zip([0.0, 10.5, 0.0]).all(|(found, known)| (found - known).abs() < 1e-9), "{found:?}");
        assert_eq!(right(&task, &scores, Part::Hidden), Some(1.0));
        // One everywhere at the answer: every wave has the amplitude 1.
        for (triple, row) in scores.chunks_exact_mut(7).enumerate() {
            row.fill(0.0);
            row[task.answer(triple)] = 1.0;
        }
        assert!(waves(&mean_shape(&task, &scores)).iter().all(|wave| (wave - 1.0).abs() < 1e-9));
        // That is a spike at the answer: no shape and no table.
        let spike = mean_shape(&task, &scores);
        assert!(wrong(&spike) < 1e-9 && table_of_pairs(&task, &scores, &spike) < 1e-9);
        // A sign for each pair at one candidate, whose sums over `x` and over `c` are 0, is all table, of root mean square `1 / √7`.
        for (triple, row) in scores.chunks_exact_mut(7).enumerate() {
            let ([_, _, x], c) = (task.pairs[triple / 7], triple % 7);
            let sign = if x % 2 == 0 { 1.0 } else { -1.0 };
            row.fill(0.0);
            row[2] = sign * (TAU * c as f64 / 7.0).cos() * 2f64.sqrt();
        }
        let found = table_of_pairs(&task, &scores, &vec![0.0; 7]);
        assert!((found - (6.0f64 / 49.0).sqrt()).abs() < 1e-9, "{found}");
    }
}
