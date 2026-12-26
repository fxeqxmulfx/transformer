//! `why depth probe DIR UPDATE`: where a saved network has the quotient `x = a / b`, of the stream at `b` over all 9,312 pairs
//! `(a, b)`, and at `c` over the same pairs at each of eight values of `c`, in binary64.
//!
//! After the table and after each write it gives how often a reader finds `x` in the stream of the pairs of one half, taught
//! by those of the other, both drawn by one seed; by chance 1%. There are two readers. The *nearest* takes the nearest of the
//! 97 means, so an `x` that is a small part of the stream escapes it. The *whitened* one does the same after the covariance
//! inside the groups is taken out, so the size of a channel does not count, but it has 8,256 more numbers to learn. The
//! *decoy* is the whitened reader asked for `a · b`, of which a network has no need.
//!
//! What the network makes of `x` is asked triple by triple: of the triples where a reader finds `x` in the stream at `c`, how many are
//! answered right, and of the others. After the last write the stream holds the answer `x + c`, and at one value of `c` that is `x`,
//! so there the reading says little; the last one before it is that of the last attention. Triples of the hidden pairs are left out.
//! At `c` every number is a mean over the eight values.

use crate::Result;
use crate::data::{Divide, Random, inverses};
use crate::model::{self, P, Shape};
use std::path::PathBuf;

/// The values of `c` asked, 12 apart.
const SHIFTS: [u32; 8] = [0, 12, 24, 36, 48, 60, 72, 84];
/// What is added to each channel's variance inside the groups, in parts of their mean: about the square of the rounding of BF16,
/// so that the whitened reader finds nothing in channels too small for the network's own products.
const RIDGE: f64 = 1e-5;

/// Solves `matrix · y = row` for each of `rows`, `matrix` symmetric and positive, by its Cholesky factor.
fn solved(mut matrix: Vec<f64>, rows: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let size = rows[0].len();
    for column in 0..size {
        for row in column..size {
            let done: f64 = (0..column).map(|k| matrix[row * size + k] * matrix[column * size + k]).sum();
            let left = matrix[row * size + column] - done;
            matrix[row * size + column] =
                if row == column { left.sqrt() } else { left / matrix[column * size + column] };
        }
    }
    let solve = |row: &Vec<f64>| {
        let mut y = row.clone();
        for at in 0..size {
            let done: f64 = (0..at).map(|k| matrix[at * size + k] * y[k]).sum();
            y[at] = (y[at] - done) / matrix[at * size + at];
        }
        for at in (0..size).rev() {
            let done: f64 = (at + 1..size).map(|k| matrix[k * size + at] * y[k]).sum();
            y[at] = (y[at] - done) / matrix[at * size + at];
        }
        y
    };
    rows.iter().map(solve).collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// Which of the states outside `half` the nearest and the whitened reader find the group of, taught by those in `half`.
fn found(states: &[&[f64]], groups: &[usize], half: &[bool]) -> [Vec<bool>; 2] {
    let width = states[0].len();
    let taught = || (0..states.len()).filter(|&at| half[at]);
    let (mut means, mut counts) = (vec![vec![0.0; width]; P], vec![0.0; P]);
    for at in taught() {
        means[groups[at]].iter_mut().zip(states[at]).for_each(|(sum, value)| *sum += value);
        counts[groups[at]] += 1.0;
    }
    means
        .iter_mut()
        .zip(&counts)
        .for_each(|(mean, count)| mean.iter_mut().for_each(|sum| *sum /= f64::max(*count, 1.0)));
    let mut within = vec![0.0; width * width];
    for at in taught() {
        let apart: Vec<f64> = states[at].iter().zip(&means[groups[at]]).map(|(value, mean)| value - mean).collect();
        for (row, &one) in within.chunks_mut(width).zip(&apart) {
            row.iter_mut().zip(&apart).for_each(|(sum, other)| *sum += one * other);
        }
    }
    let ridge = RIDGE * (0..width).map(|at| within[at * width + at]).sum::<f64>() / width as f64 + 1e-9;
    (0..width).for_each(|at| within[at * width + at] += ridge);
    let count = taught().count() as f64;
    within.iter_mut().for_each(|sum| *sum /= count);
    let whitened = solved(within, &means);
    // The nearest mean is the one of the largest `reader · state − mean · reader / 2`.
    let asked = |readers: &[Vec<f64>]| -> Vec<bool> {
        let offsets: Vec<f64> = readers.iter().zip(&means).map(|(reader, mean)| dot(reader, mean) / 2.0).collect();
        let finds = |at: usize| {
            let scores = readers.iter().zip(&offsets).map(|(reader, offset)| dot(reader, states[at]) - offset);
            let best = scores.enumerate().max_by(|a, b| a.1.total_cmp(&b.1));
            !half[at] && best.is_some_and(|(group, _)| group == groups[at])
        };
        (0..states.len()).map(finds).collect()
    };
    [asked(&means), asked(&whitened)]
}

/// The readings of a place after one write: the shares that the nearest and the whitened reader find, and that of the decoy;
/// then for each of the two readers, of the triples where it finds `x` and of the others, how many are right and how many there are.
#[derive(Clone, Copy, Default)]
struct Reading {
    nearest: f64,
    whitened: f64,
    decoy: f64,
    right: [[[usize; 2]; 2]; 2],
}

/// The readings of the stream at the last of the tokens `(a, b)` and `shift`, if any, after the table and each write, and the
/// share of the triples asked that is answered right.
fn readings(weights: &[f64], shape: Shape, shift: Option<u32>, data: &Divide) -> (Vec<Reading>, f64) {
    let (inverse, rows) = (inverses(), model::rows(weights, shape));
    let mut states = vec![Vec::new(); 2 * shape.layers + 1];
    let (mut quotients, mut products, mut half, mut random) = (Vec::new(), Vec::new(), Vec::new(), Random(1));
    // Whether the pair `(x, c)` is hidden, and whether the triple is answered right.
    let (mut hidden, mut right) = (Vec::new(), Vec::new());
    let mut away = vec![false; P];
    data.hidden
        .iter()
        .filter(|row| Some(row[2]) == shift)
        .for_each(|row| away[(row[3] as usize + P - row[2] as usize) % P] = true);
    for a in 0..P as u32 {
        for b in 1..P as u32 {
            let window: Vec<u32> = [a, b].into_iter().chain(shift).collect();
            let mut trace = model::trace(weights, shape, &window).states;
            let quotient = (a * inverse[b as usize]) as usize % P;
            let scores = model::scores(&rows, &trace[2 * shape.layers][window.len() - 1]);
            let answer = scores.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|best| best.0);
            right.push(answer == Some((quotient + shift.unwrap_or(0) as usize) % P));
            hidden.push(away[quotient]);
            for (kept, state) in states.iter_mut().zip(&mut trace) {
                kept.push(state.pop().expect("a window has a position"));
            }
            quotients.push(quotient);
            products.push((a * b) as usize % P);
            half.push(random.next() % 2 == 0);
        }
    }
    let asked: Vec<usize> = (0..half.len()).filter(|&at| !half[at]).collect();
    let share = |of: &[bool]| asked.iter().filter(|&&at| of[at]).count() as f64 / asked.len() as f64;
    let reading = |states: &Vec<Vec<f64>>| {
        let states: Vec<&[f64]> = states.iter().map(Vec::as_slice).collect();
        let finds = found(&states, &quotients, &half);
        let right_where = |finds: &Vec<bool>, found: bool| {
            let triples: Vec<usize> = asked.iter().copied().filter(|&at| !hidden[at] && finds[at] == found).collect();
            [triples.iter().filter(|&&at| right[at]).count(), triples.len()]
        };
        Reading {
            nearest: share(&finds[0]),
            whitened: share(&finds[1]),
            decoy: share(&found(&states, &products, &half)[1]),
            right: [0, 1].map(|reader| [true, false].map(|found| right_where(&finds[reader], found))),
        }
    };
    let shown: Vec<usize> = asked.iter().copied().filter(|&at| !hidden[at]).collect();
    let answered = shown.iter().filter(|&&at| right[at]).count() as f64 / shown.len() as f64;
    (states.iter().map(reading).collect(), answered)
}

pub fn probe(args: &[String]) -> Result<()> {
    let [dir, update] = args else { return Err("usage: why depth probe DIR UPDATE".into()) };
    let dir = PathBuf::from(dir);
    let (shape, seed) = crate::analysis::shape_of(&dir)?;
    let data = Divide::hiding(seed, crate::analysis::hidden_of(&dir)?);
    let weights: Vec<f64> = crate::drift::saved(&dir, shape, update.parse()?)?.into_iter().map(f64::from).collect();
    // The threads that the job may use.
    let threads = std::env::var("RAYON_NUM_THREADS").ok().and_then(|threads| threads.parse().ok()).unwrap_or(4);
    let places: Vec<Option<u32>> = std::iter::once(None).chain(SHIFTS.map(Some)).collect();
    let mut every: Vec<(Vec<Reading>, f64)> = vec![(Vec::new(), 0.0); places.len()];
    std::thread::scope(|scope| {
        let (places, weights, data) = (&places, &weights, &data);
        let part = |first: usize| {
            scope.spawn(move || {
                let mine = (first..places.len()).step_by(threads);
                mine.map(|place| (place, readings(weights, shape, places[place], data))).collect::<Vec<_>>()
            })
        };
        let parts: Vec<_> = (0..threads.min(places.len())).map(part).collect();
        for part in parts {
            for (place, readings) in part.join().expect("a reading failed") {
                every[place] = readings;
            }
        }
    });
    let mean = |of: &dyn Fn(&(Vec<Reading>, f64)) -> f64| every[1..].iter().map(of).sum::<f64>() / SHIFTS.len() as f64;
    println!("{} {update}: {} blocks, {} units, right {:.3}", dir.display(), shape.layers, shape.ffn, mean(&|at| at.1));
    println!(
        "{:>6} x at b: nearest, whitened, decoy | at c | right where the nearest finds x, right elsewhere, found of the wrong | the same of the whitened",
        ""
    );
    for write in 0..=2 * shape.layers {
        let name = match write {
            0 => "table".to_string(),
            write if write % 2 == 1 => format!("A{}", write / 2 + 1),
            write => format!("F{}", write / 2),
        };
        let at_b = every[0].0[write];
        let at_c = |of: &dyn Fn(&Reading) -> f64| mean(&|at| of(&at.0[write]));
        // Of the triples where a reader finds `x` and of the others, the share answered right; and of those answered wrong the
        // share where it finds `x`.
        let answered = |reader: usize| {
            let sum = |found: usize, of: usize| -> usize {
                every[1..].iter().map(|at| at.0[write].right[reader][found][of]).sum()
            };
            let share = |part: usize, all: usize| part as f64 / f64::max(all as f64, 1.0);
            let wrong = [0, 1].map(|found| sum(found, 1) - sum(found, 0));
            let (found, not) = (share(sum(0, 0), sum(0, 1)), share(sum(1, 0), sum(1, 1)));
            format!("{found:.3} {not:.3} {:.3}", share(wrong[0], wrong[0] + wrong[1]))
        };
        println!(
            "{name:>6} {:.3} {:.3} {:.3} | {:.3} {:.3} {:.3} | {} | {}",
            at_b.nearest,
            at_b.whitened,
            at_b.decoy,
            at_c(&|at| at.nearest),
            at_c(&|at| at.whitened),
            at_c(&|at| at.decoy),
            answered(0),
            answered(1)
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// How often each reader finds the group, of streams of 16 channels: the first four `code` times a code of the group plus even
    /// noise of the size `noise`, the others even noise of the size `other` with a part in common.
    fn found_in(code: f64, noise: f64, other: f64) -> [f64; 2] {
        let mut random = Random(7);
        let count = 9_312;
        let groups: Vec<usize> = (0..count).map(|at| at % P).collect();
        let half: Vec<bool> = (0..count).map(|_| random.next() % 2 == 0).collect();
        let codes: Vec<Vec<f32>> = (0..P).map(|_| random.normals(4, 1.0)).collect();
        let state = |&group: &usize| -> Vec<f64> {
            let noises: Vec<f64> = random.normals(17, 1.0).into_iter().map(f64::from).collect();
            let channel = |at: usize| match codes[group].get(at) {
                Some(&value) => code * f64::from(value) + noise * noises[at],
                None => other * (noises[at] + noises[16]),
            };
            (0..16).map(channel).collect()
        };
        let states: Vec<Vec<f64>> = groups.iter().map(state).collect();
        let states: Vec<&[f64]> = states.iter().map(Vec::as_slice).collect();
        let asked = half.iter().filter(|&&half| !half).count() as f64;
        found(&states, &groups, &half).map(|finds| finds.iter().filter(|&&finds| finds).count() as f64 / asked)
    }

    /// A stream that is a function of the group is always read, and noise is read by chance. A group in a small part of the
    /// stream, a hundredth of it by its size, escapes the nearest mean and not the whitened reader.
    #[test]
    fn a_small_part_of_the_stream_is_found_by_the_whitened_reader_alone() {
        assert_eq!(found_in(1.0, 0.0, 0.0), [1.0, 1.0]);
        let [nearest, whitened] = found_in(0.0, 1.0, 1.0);
        assert!(nearest < 0.02 && whitened < 0.02, "{nearest} {whitened}");
        let [nearest, whitened] = found_in(0.05, 0.001, 1.0);
        assert!(nearest < 0.05 && whitened > 0.95, "{nearest} {whitened}");
    }

    /// `solved` against the product: of a positive matrix.
    #[test]
    fn the_solution_solves() {
        let size = 6;
        let mut random = Random(3);
        let root: Vec<f64> = random.normals(size * size, 1.0).into_iter().map(f64::from).collect();
        let entry = |i: usize, j: usize| dot(&root[i * size..(i + 1) * size], &root[j * size..(j + 1) * size]);
        let matrix: Vec<f64> = (0..size * size)
            .map(|at| entry(at / size, at % size) + f64::from(u8::from(at / size == at % size)))
            .collect();
        let row: Vec<f64> = random.normals(size, 1.0).into_iter().map(f64::from).collect();
        let solution = solved(matrix.clone(), std::slice::from_ref(&row)).remove(0);
        for (line, value) in matrix.chunks(size).zip(&row) {
            assert!((dot(line, &solution) - value).abs() < 1e-9);
        }
    }
}
