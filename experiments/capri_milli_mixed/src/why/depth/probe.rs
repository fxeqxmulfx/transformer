//! `why depth probe DIR UPDATE`: where a saved network has the quotient `x = a / b`, of the stream at `b` over all 9,312 pairs
//! `(a, b)`, and at `c` over the same pairs at each of eight values of `c`, in binary64.
//!
//! After the table and after each write it gives two readings. The *share* is the part of the stream's variance over the
//! pairs that is a function of `x`: 1% for a stream that knows nothing of it, 95 of 9,311. The *read* is how often `x` is
//! found from the stream by the nearest of 97 means: those of the pairs of one half, asked of the other, both drawn by one
//! seed; by chance 1%. At `c` both are means over the eight values, and every other thing that hangs on `c` is constant.

use crate::Result;
use crate::data::{Random, inverses};
use crate::model::{self, P, Shape};
use std::path::PathBuf;

/// The values of `c` asked, 12 apart.
const SHIFTS: [u32; 8] = [0, 12, 24, 36, 48, 60, 72, 84];

/// The share of the variance of `states` that is a function of `groups`, and how often the nearest mean of the group over
/// the states of `half` finds the group of the others.
fn quotient(states: &[Vec<f64>], groups: &[usize], half: &[bool]) -> (f64, f64) {
    let width = states[0].len();
    // The sums of the states of each group, and their number, over those that `kept` keeps.
    let sums = |kept: &dyn Fn(usize) -> bool| {
        let mut sums = vec![(vec![0.0; width], 0.0); P];
        for (at, state) in states.iter().enumerate().filter(|&(at, _)| kept(at)) {
            sums[groups[at]].0.iter_mut().zip(state).for_each(|(sum, value)| *sum += value);
            sums[groups[at]].1 += 1.0;
        }
        sums
    };
    let count = states.len() as f64;
    let all = sums(&|_| true);
    let mean: Vec<f64> = (0..width).map(|at| all.iter().map(|group| group.0[at]).sum::<f64>() / count).collect();
    let size = |of: &[f64], n: f64| of.iter().zip(&mean).map(|(sum, mean)| (sum / n - mean).powi(2)).sum::<f64>();
    let total: f64 = states.iter().map(|state| size(state, 1.0)).sum();
    let between: f64 = all.iter().filter(|group| group.1 > 0.0).map(|group| group.1 * size(&group.0, group.1)).sum();
    if total < 1e-9 * count {
        return (0.0, 0.0);
    }
    let known: Vec<Vec<f64>> = sums(&|at| half[at])
        .into_iter()
        .map(|(sum, n)| sum.iter().map(|value| value / f64::max(n, 1.0)).collect())
        .collect();
    let distance = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum::<f64>();
    let asked = || (0..states.len()).filter(|&at| !half[at]);
    let right = asked().filter(|&at| {
        let nearest = (0..P).map(|x| (distance(&states[at], &known[x]), x)).min_by(|a, b| a.0.total_cmp(&b.0));
        nearest.is_some_and(|nearest| nearest.1 == groups[at])
    });
    (between / total, right.count() as f64 / asked().count() as f64)
}

/// The readings of the stream at the last of the tokens `(a, b)` and `shift`, if any, after the table and each write.
fn readings(weights: &[f64], shape: Shape, shift: Option<u32>) -> Vec<(f64, f64)> {
    let inverse = inverses();
    let mut states = vec![Vec::new(); 2 * shape.layers + 1];
    let (mut groups, mut half, mut random) = (Vec::new(), Vec::new(), Random(1));
    for a in 0..P as u32 {
        for b in 1..P as u32 {
            let window: Vec<u32> = [a, b].into_iter().chain(shift).collect();
            for (kept, state) in states.iter_mut().zip(model::trace(weights, shape, &window).states) {
                kept.push(state[window.len() - 1].clone());
            }
            groups.push((a * inverse[b as usize]) as usize % P);
            half.push(random.next() % 2 == 0);
        }
    }
    states.iter().map(|states| quotient(states, &groups, &half)).collect()
}

pub fn probe(args: &[String]) -> Result<()> {
    let [dir, update] = args else { return Err("usage: why depth probe DIR UPDATE".into()) };
    let dir = PathBuf::from(dir);
    let (shape, _) = crate::analysis::shape_of(&dir)?;
    let weights: Vec<f64> = crate::drift::saved(&dir, shape, update.parse()?)?.into_iter().map(f64::from).collect();
    let (at_quotient, at_shifts) = std::thread::scope(|scope| {
        let shifts = SHIFTS.map(|shift| {
            scope.spawn({
                let weights = &weights;
                move || readings(weights, shape, Some(shift))
            })
        });
        (readings(&weights, shape, None), shifts.map(|shift| shift.join().expect("a reading failed")))
    });
    println!("{} at {update}, {shape:?}: share and read of x", dir.display());
    for write in 0..=2 * shape.layers {
        let name = match write {
            0 => "table".to_string(),
            write if write % 2 == 1 => format!("attention {}", write / 2 + 1),
            write => format!("feed-forward {}", write / 2),
        };
        let mean =
            |of: fn(&(f64, f64)) -> f64| at_shifts.iter().map(|at| of(&at[write])).sum::<f64>() / SHIFTS.len() as f64;
        let at_b = at_quotient[write];
        println!("{name:>15}  at b {:.3} {:.3}  at c {:.3} {:.3}", at_b.0, at_b.1, mean(|at| at.0), mean(|at| at.1));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stream that is a function of the group is all share and always read; noise has neither, and a sum of the two parts
    /// has the share that its sizes give.
    #[test]
    fn a_function_of_the_quotient_is_read_and_noise_is_not() {
        let mut random = Random(7);
        let count = 9_312;
        let groups: Vec<usize> = (0..count).map(|at| at % P).collect();
        let half: Vec<bool> = (0..count).map(|_| random.next() % 2 == 0).collect();
        let codes: Vec<Vec<f32>> = (0..P).map(|_| random.normals(16, 1.0)).collect();
        let states = |code: f64, noise: f64, random: &mut Random| -> Vec<Vec<f64>> {
            let one = |&group: &usize| {
                let noises = random.normals(16, 1.0);
                codes[group].iter().zip(noises).map(|(c, n)| code * f64::from(*c) + noise * f64::from(n)).collect()
            };
            groups.iter().map(one).collect()
        };
        let (share, read) = quotient(&states(1.0, 0.0, &mut random), &groups, &half);
        assert!((share - 1.0).abs() < 1e-9 && read == 1.0);
        let (share, read) = quotient(&states(0.0, 1.0, &mut random), &groups, &half);
        assert!((share - 96.0 / 9311.0).abs() < 2e-3 && read < 0.02, "{share} {read}");
        let (share, _) = quotient(&states(1.0, 1.0, &mut random), &groups, &half);
        assert!((share - 0.5).abs() < 0.05, "{share}");
        assert_eq!(quotient(&vec![vec![1.0; 4]; count], &groups, &half), (0.0, 0.0));
    }
}
