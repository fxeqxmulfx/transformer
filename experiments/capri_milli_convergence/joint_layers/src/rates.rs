//! The rates that the theorems allow beside those that a run takes.
//!
//!     joint-layers rates|allowed PRIME FIRST_WIDTH SECOND_WIDTH DECAY SIZE STEPS SEED...
//!
//! With `rates` the run is that of `joint-layers` from a random start. With `allowed` it takes `seenRate` at every step, from
//! the same start, and the program stops if the loss ever rises by more than `1e-9 (1 + loss)`, which is left to rounding.
//! At the steps that are powers of two, at the first step below `rightLevel` and at the last one it prints
//!
//! * `from loss`: `largestRate` of `JointRate.lean`, from the loss and the decay alone;
//! * `late`: `lateRate` of `JointWatch.lean`, from how far the loss is above `lossFloor`;
//! * `seen`: `seenRate` of `JointWatchSeen.lean`, from the loss, the size of the gradient and six numbers of the tables;
//! * `safe length`: no change of the weights that is longer, in any direction, is an `IsSafeStep` of `JointWatchStep.lean`;
//! * `stable`: `2` over the largest second derivative of the loss, up to which a constant rate is stable near an end;
//! * `taken`: the least and the largest rate taken since the last line, and `time`, the sum of all rates taken.
//!
//! The largest stretch of a table and the largest second derivative come from the power method, so they are found from
//! below, and `seen` and `stable` can be a little too large.

use crate::matrix::Matrix;
use crate::network::{Residues, Weights, count_right, loss, square};
use crate::start;

/// `cheapestSquare` for the prime 97.
fn cheapest_square(prime: usize) -> f64 {
    ((prime * (prime - 1)) as f64).powf(1.0 / 6.0)
}

/// No loss is below this. The theorem is about the prime 97.
fn loss_floor(prime: usize, decay: f64) -> f64 {
    decay * (3.0 * prime as f64 * cheapest_square(prime) - decay / 8.0)
}

/// Below this loss every answer is right. The theorem is about the prime 97.
pub fn right_level(prime: usize, decay: f64) -> f64 {
    0.25 + decay * (3.0 * prime as f64 * cheapest_square(prime) - 0.36)
}

pub fn bend_of(mean: f64, error: f64, decay: f64) -> f64 {
    6.0 * mean.powi(5) + 5.0 * (2.0 * error).sqrt() * mean * mean + decay
}

fn rate_from_loss(value: f64, decay: f64) -> f64 {
    2.0 / bend_of(value / (3.0 * decay), value, decay)
}

fn late_rate(prime: usize, value: f64, decay: f64) -> f64 {
    let excess = (value - loss_floor(prime, decay)).max(0.0);
    let mean = ((2.0 * excess / decay).sqrt() + (6.0 * cheapest_square(prime)).sqrt()).powi(2) / 6.0;
    2.0 / bend_of(mean, ((2.0 * excess).sqrt() + decay).powi(2) / 2.0, decay)
}

/// The square of the largest factor by which a table makes a vector longer.
fn stretch_square(table: &Matrix) -> f64 {
    let gram = table.turned(true).times(table);
    let mut vector = Matrix::from(gram.rows, 1, |row, _| ((row as f64 * 0.7).cos(), (row as f64 * 1.9).sin()));
    let mut value = 0.0;
    for _ in 0..400 {
        let size = vector.square().sqrt();
        let mut unit = Matrix::zero(gram.rows, 1);
        unit.add(1.0 / size, &vector);
        vector = gram.times(&unit);
        value = vector.square().sqrt();
    }
    value
}

fn largest_row(table: &Matrix) -> f64 {
    (0..table.rows).map(|row| table.row_square(row)).fold(0.0, f64::max)
}

/// `seenSize`, squared.
pub fn seen_square(weights: &Weights) -> f64 {
    let [numerators, denominators, writes, reads, summands, outs] = weights;
    let stretches = std::thread::scope(|scope| {
        let tables = [numerators, writes, reads, summands];
        tables.map(|table| scope.spawn(move || stretch_square(table))).map(|one| one.join().unwrap())
    });
    stretches.iter().sum::<f64>() + largest_row(denominators) + largest_row(outs)
}

fn seen_rate(weights: &Weights, value: f64, gradient: &Weights, decay: f64) -> f64 {
    let size = seen_square(weights).sqrt() + 0.05;
    (2.0 / bend_of(size * size / 6.0, value, decay)).min(1.0 / (1.0 + 20.0 * square(gradient).sqrt()))
}

/// No safe step is longer: `norm_le_of_isSafeStep`, with the bend at the weights in place of the one on the way.
fn safe_length(weights: &Weights, value: f64, gradient: &Weights, decay: f64) -> f64 {
    2.0 * square(gradient).sqrt() / bend_of(seen_square(weights) / 6.0, value, decay)
}

fn moved(weights: &Weights, factor: f64, direction: &Weights) -> Weights {
    let mut next = weights.clone();
    next.iter_mut().zip(direction).for_each(|(weight, change)| weight.add(factor, change));
    next
}

/// The largest second derivative of the loss along a line, by the power method from `direction`, which is moved on.
fn largest_bend(residues: &Residues, weights: &Weights, decay: f64, direction: &mut Weights, rounds: usize) -> f64 {
    let mut value = 0.0;
    for _ in 0..rounds {
        let step = 1e-5 / square(direction).sqrt();
        let ahead = loss(residues, &moved(weights, step, direction), decay).2;
        let behind = loss(residues, &moved(weights, -step, direction), decay).2;
        *direction = moved(&ahead, -1.0, &behind);
        value = square(direction).sqrt() / 2e-5;
    }
    value
}

pub fn run(residues: &Residues, widths: (usize, usize), decay: f64, size: f64, steps: usize, seed: u64, allowed: bool) {
    let prime = residues.prime;
    let mut weights = start(prime, widths.0, widths.1, size, seed);
    let mut direction = start(prime, widths.0, widths.1, 1.0, seed + 1000);
    let (mut value, mut error, mut gradient) = loss(residues, &weights, decay);
    let level = right_level(prime, decay);
    let (mut rate, mut time, mut report, mut crossed) = (1e-3, 0.0, 0, false);
    let (mut least, mut most) = (f64::INFINITY, 0.0f64);
    for step in 0..=steps {
        let crosses = value < level && !crossed;
        if step == report || crosses || step == steps {
            crossed |= crosses;
            if step == report {
                report = (2 * report).max(1);
            }
            let taken = if step == 0 { "none".to_string() } else { format!("{least:.1e} to {most:.1e}") };
            println!(
                "seed {seed} step {step} time {time:.3} loss {value:.4} error {error:.4} right {} seen square {:.2} \
                 from loss {:.1e} late {:.1e} seen {:.2e} safe length {:.1e} stable {:.2e} taken {taken}{}",
                count_right(residues, &weights),
                seen_square(&weights),
                rate_from_loss(value, decay),
                late_rate(prime, value, decay),
                seen_rate(&weights, value, &gradient, decay),
                safe_length(&weights, value, &gradient, decay),
                2.0 / largest_bend(residues, &weights, decay, &mut direction, 40),
                if value < level { ", below rightLevel" } else { "" }
            );
            (least, most) = (f64::INFINITY, 0.0);
        }
        if allowed {
            rate = seen_rate(&weights, value, &gradient, decay);
            let before = value;
            weights = moved(&weights, -rate, &gradient);
            (value, error, gradient) = loss(residues, &weights, decay);
            assert!(value <= before + 1e-9 * (1.0 + before), "the loss rises at step {step}");
            (least, most, time) = (least.min(rate), most.max(rate), time + rate);
            continue;
        }
        let slope = square(&gradient);
        loop {
            let next = moved(&weights, -rate, &gradient);
            let after = loss(residues, &next, decay);
            if after.0 <= value - 0.5 * rate * slope + 1e-13 * (prime * prime * (prime - 1)) as f64 {
                (weights, (value, error, gradient)) = (next, after);
                (least, most, time) = (least.min(rate), most.max(rate), time + rate);
                rate *= 1.1;
                break;
            }
            rate *= 0.5;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bound of `bend_le_seen` holds, and steps with half of `seenRate` and with all of it lower the loss
    /// by as much as `falls_at_seenRate` says, which is nothing for all of it if the bend is what limits the rate.
    #[test]
    fn the_seen_rate_is_below_the_stable_one_and_lowers_the_loss() {
        let residues = Residues::new(7);
        for seed in 0..5 {
            let decay = 0.1;
            let mut weights = start(7, 9, 8, 1.3, seed);
            let mut direction = start(7, 9, 8, 1.0, seed + 1000);
            for _ in 0..50 {
                let (value, error, gradient) = loss(&residues, &weights, decay);
                let bend = largest_bend(&residues, &weights, decay, &mut direction, 40);
                assert!(bend <= bend_of(seen_square(&weights) / 6.0, error, decay));
                let rate = seen_rate(&weights, value, &gradient, decay);
                assert!(rate_from_loss(value, decay) < rate);
                let size = seen_square(&weights).sqrt() + 0.05;
                let bend = bend_of(size * size / 6.0, value, decay);
                for taken in [0.5 * rate, rate] {
                    let fall = taken * (1.0 - taken * bend / 2.0) * square(&gradient);
                    let next = loss(&residues, &moved(&weights, -taken, &gradient), decay).0;
                    assert!(next < value && next <= value - fall + 1e-12 * (1.0 + value));
                }
                weights = moved(&weights, -rate, &gradient);
            }
        }
    }

    #[test]
    fn the_stretch_of_a_diagonal_table_is_its_largest_entry() {
        let table = Matrix::from(3, 3, |row, column| if row == column { (0.0, row as f64) } else { (0.0, 0.0) });
        assert!((stretch_square(&table) - 4.0).abs() < 1e-9);
    }
}
