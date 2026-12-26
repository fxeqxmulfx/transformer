//! Where gradient descent on both layers at once ends.
//!
//!     joint-layers PRIME FIRST_WIDTH SECOND_WIDTH DECAY SIZE STEPS random|real|table SEED...
//!
//! Every weight is drawn from a complex normal law, so that the square of each of the six functions of a unit is `SIZE²` on
//! average. With `random` that is the start, with `real` its weights are real. With `table` the draws are added to the
//! network of the theorems of `JointMain`: one wave in the first unit of the second layer, and a unit of the first layer for
//! each denominator. Each step goes against the gradient of the loss on all questions; its rate is halved until the loss falls by at least half of the rate times the
//! squared gradient, and grows by a tenth after each step.
//!
//! `joint-layers rates` and `joint-layers allowed` print the rates that the theorems allow beside those that a run takes, see
//! `rates.rs`.
//!
//! `joint-layers adam` trains with AdamW on drawn batches. See `adam.rs`.
//!
//! `joint-layers half` asks whether a network with half of the waves is a local minimum, see `half.rs`.
//!
//! `joint-layers served` prints for trained networks what the theorems on the excess of a first layer say, see `served.rs`.

mod adam;
mod half;
mod matrix;
mod network;
mod rates;
mod served;

use matrix::Matrix;
use network::{Residues, Weights, count_right, loss, square};

struct Draws(u64);

impl Draws {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94D049BB133111EB);
        ((value ^ (value >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    /// A complex normal number with the mean square `1`.
    fn normal(&mut self) -> (f64, f64) {
        let radius = (-(1.0 - self.uniform()).ln()).sqrt();
        let angle = 2.0 * std::f64::consts::PI * self.uniform();
        (radius * angle.cos(), radius * angle.sin())
    }
}

pub fn start(prime: usize, first_width: usize, second_width: usize, size: f64, seed: u64) -> Weights {
    let mut draws = Draws(seed.wrapping_mul(0xD1342543DE82EF95));
    let mut draw = |rows: usize, columns: usize| {
        let scale = size / (columns as f64).sqrt();
        Matrix::from(rows, columns, |_, _| {
            let (real, imaginary) = draws.normal();
            (scale * real, scale * imaginary)
        })
    };
    [
        draw(first_width, prime),
        draw(first_width, prime - 1),
        draw(first_width, prime),
        draw(second_width, prime),
        draw(second_width, prime),
        draw(second_width, prime),
    ]
}

/// The same with real weights of the same mean squares.
pub fn real_start(prime: usize, first_width: usize, second_width: usize, size: f64, seed: u64) -> Weights {
    let mut weights = start(prime, first_width, second_width, size, seed);
    for part in &mut weights {
        part.real.iter_mut().for_each(|value| *value *= 2f64.sqrt());
        part.imaginary.fill(0.0);
    }
    weights
}

/// Adds the first wave with a table of all denominators. The product of the six scales of a line is `√prime`.
fn add_table(residues: &Residues, weights: &mut Weights) {
    let prime = residues.prime;
    let lines = prime - 1;
    assert!(weights[0].rows >= lines, "the first layer has no room for the table");
    let root = (prime as f64).sqrt();
    let scale = root.powf(1.0 / 6.0) / (lines as f64).powf(0.25);
    let height = (lines as f64).sqrt() * scale;
    let wave = |value: usize| (2.0 * std::f64::consts::PI * (value % prime) as f64 / prime as f64).sin_cos();
    let mut add = |part: usize, row: usize, column: usize, (sine, cosine): (f64, f64), size: f64| {
        let index = row * weights[part].columns + column;
        weights[part].real[index] += size * cosine;
        weights[part].imaginary[index] += size * sine;
    };
    for line in 0..lines {
        for numerator in 0..prime {
            add(0, line, numerator, wave(residues.residue(residues.quotient(numerator, line))), scale / root);
        }
        add(1, line, line, (0.0, 1.0), scale);
        add(2, line, 0, (0.0, 1.0), scale);
    }
    add(3, 0, 0, (0.0, 1.0), height);
    for value in 0..prime {
        add(4, 0, value, wave(value), height / root);
        add(5, 0, value, wave(prime - value), height / root);
    }
}

/// The share of each frequency in the square of a function on a cycle.
fn frequency_shares(values: (&[f64], &[f64])) -> Vec<f64> {
    let length = values.0.len();
    let square: f64 = values.0.iter().chain(values.1).map(|value| value * value).sum();
    (0..length)
        .map(|frequency| {
            let (mut real, mut imaginary) = (0.0, 0.0);
            for index in 0..length {
                let (sine, cosine) =
                    (2.0 * std::f64::consts::PI * (frequency * index % length) as f64 / length as f64).sin_cos();
                real += values.0[index] * cosine + values.1[index] * sine;
                imaginary += values.1[index] * cosine - values.0[index] * sine;
            }
            (real * real + imaginary * imaginary) / (square * length as f64)
        })
        .collect()
}

/// The largest share of one frequency, and the frequency.
fn largest_share(values: (&[f64], &[f64])) -> (f64, usize) {
    let shares = frequency_shares(values);
    (0..shares.len())
        .map(|frequency| (shares[frequency], frequency))
        .fold((0.0, 0), |most, next| if next.0 > most.0 { next } else { most })
}

/// The frequencies with over 1% of each living unit that has no frequency with over 90%. A Dirichlet character of the
/// denominator is one frequency, and its product with the Legendre symbol lies half of the cycle further.
fn mixed(functions: &Matrix, others: [&Matrix; 2]) -> String {
    living(functions, others)
        .into_iter()
        .map(|row| frequency_shares(functions.row(row)))
        .filter(|shares| shares.iter().all(|share| *share <= 0.9))
        .map(|shares| {
            let parts: Vec<String> = (0..shares.len())
                .filter(|frequency| shares[*frequency] > 0.01)
                .map(|frequency| format!("{frequency}:{:.3}", shares[frequency]))
                .collect();
            format!(" [{}]", parts.join(" "))
        })
        .collect()
}

/// The units whose three functions have a share of the weights.
fn living(functions: &Matrix, others: [&Matrix; 2]) -> Vec<usize> {
    (0..functions.rows)
        .filter(|row| functions.row_square(*row) * others[0].row_square(*row) * others[1].row_square(*row) > 1e-6)
        .collect()
}

/// The living units with the share of their largest frequency.
fn shares(functions: &Matrix, others: [&Matrix; 2]) -> Vec<(f64, usize)> {
    living(functions, others).into_iter().map(|row| largest_share(functions.row(row))).collect()
}

fn described(mut shares: Vec<(f64, usize)>) -> String {
    let living = shares.len();
    let mut frequencies: Vec<usize> = shares.iter().filter(|share| share.0 > 0.9).map(|share| share.1).collect();
    let single = frequencies.len();
    frequencies.sort();
    frequencies.dedup();
    shares.sort_by(|first, second| first.0.total_cmp(&second.0));
    let median = shares.get(living / 2).map_or(0.0, |share| share.0);
    format!(
        "{living} living, {single} of them over 90% one frequency, {} different, median share {median:.3}",
        frequencies.len()
    )
}

fn run(
    residues: &Residues,
    widths: (usize, usize),
    decay: f64,
    size: f64,
    steps: usize,
    kind: &str,
    seed: u64,
) -> Weights {
    let prime = residues.prime;
    let draw = if kind == "real" { real_start } else { start };
    let mut weights = draw(prime, widths.0, widths.1, size, seed);
    if kind == "table" {
        add_table(residues, &mut weights);
    }
    let (mut value, mut error, mut gradient) = loss(residues, &weights, decay);
    let mut rate = 1e-3;
    let empty = 0.5 * (prime * prime * (prime - 1)) as f64;
    let mut taken = 0;
    let mut report = 0;
    let print = |step: usize, value: f64, error: f64, slope: f64, rate: f64, weights: &Weights, last: bool| {
        let right =
            if last || prime < 40 { format!(" right {}", count_right(residues, weights)) } else { String::new() };
        println!(
            "seed {seed} step {step} loss {:.6} error {:.6} of the empty network, slope {slope:.2e}, rate {rate:.2e}{right}; first {}; second {}",
            value / empty,
            error / empty,
            described(shares(&weights[1], [&weights[0], &weights[2]])),
            described(shares(&weights[4], [&weights[3], &weights[5]]))
        );
    };
    for step in 0..steps {
        taken = step;
        let slope = square(&gradient);
        if step == report {
            print(step, value, error, slope.sqrt(), rate, &weights, false);
            report = (2 * report).max(1);
        }
        if slope < 1e-14 * empty || square(&weights) < 1e-6 {
            break;
        }
        loop {
            let mut next = weights.clone();
            next.iter_mut().zip(&gradient).for_each(|(weight, slope)| weight.add(-rate, slope));
            let after = loss(residues, &next, decay);
            if after.0 <= value - 0.5 * rate * slope + 1e-13 * empty {
                weights = next;
                (value, error, gradient) = after;
                rate *= 1.1;
                break;
            }
            rate *= 0.5;
        }
    }
    print(taken + 1, value, error, square(&gradient).sqrt(), rate, &weights, true);
    let mixed = mixed(&weights[1], [&weights[0], &weights[2]]);
    if prime < 40 && !mixed.is_empty() {
        println!("seed {seed} mixed units of the first layer:{mixed}");
    }
    weights
}

fn adam(arguments: &[String], guarded: bool) {
    let whole = |index: usize| arguments[index].parse::<usize>().expect("a whole number");
    let number = |index: usize| arguments[index].parse::<f64>().expect("a number");
    let residues = Residues::new(whole(0));
    let plan = adam::Plan {
        widths: (whole(1), whole(2)),
        decay: number(3),
        size: number(4),
        steps: whole(5),
        rate: number(6),
        wear: number(7),
        batch: whole(8),
        guarded,
    };
    std::thread::scope(|scope| {
        for seed in &arguments[9..] {
            let seed = seed.parse().expect("a seed");
            let (residues, plan) = (&residues, &plan);
            scope.spawn(move || adam::run(residues, plan, seed));
        }
    });
}

fn main() {
    let mut arguments: Vec<String> = std::env::args().skip(1).collect();
    if arguments.first().is_some_and(|first| first == "adam" || first == "guarded") && arguments.len() >= 11 {
        return adam(&arguments[1..], arguments[0] == "guarded");
    }
    if let Some(["half", kind @ ("squares" | "constant"), prime, decay, turns, seeds]) =
        arguments.iter().map(String::as_str).collect::<Vec<_>>().get(..6)
    {
        let whole = |word: &str| word.parse::<usize>().expect("a whole number");
        let decay = decay.parse().expect("a number");
        return half::run(*kind == "constant", whole(prime), decay, whole(turns), whole(seeds) as u64);
    }
    if arguments.first().is_some_and(|first| ["rates", "allowed", "served", "served-real"].contains(&first.as_str())) {
        let first = arguments.remove(0);
        arguments.insert(arguments.len().min(6), first);
    }
    if arguments.len() < 8
        || !["random", "real", "table", "rates", "allowed", "served", "served-real"].contains(&arguments[6].as_str())
    {
        eprintln!("joint-layers PRIME FIRST_WIDTH SECOND_WIDTH DECAY SIZE STEPS random|real|table SEED...");
        eprintln!("joint-layers rates|allowed PRIME FIRST_WIDTH SECOND_WIDTH DECAY SIZE STEPS SEED...");
        eprintln!("joint-layers served|served-real PRIME FIRST_WIDTH SECOND_WIDTH DECAY SIZE STEPS SEED...");
        eprintln!("joint-layers half squares|constant PRIME DECAY TURNS SEEDS");
        eprintln!("joint-layers adam|guarded PRIME FIRST_WIDTH SECOND_WIDTH DECAY SIZE STEPS RATE WEAR BATCH SEED...");
        std::process::exit(2);
    }
    let whole = |index: usize| arguments[index].parse::<usize>().expect("a whole number");
    let number = |index: usize| arguments[index].parse::<f64>().expect("a number");
    let residues = Residues::new(whole(0));
    std::thread::scope(|scope| {
        let (whole, number) = (&whole, &number);
        for seed in &arguments[7..] {
            let seed = seed.parse().expect("a seed");
            let (residues, arguments) = (&residues, &arguments);
            let widths = (whole(1), whole(2));
            scope.spawn(move || match arguments[6].as_str() {
                word @ ("rates" | "allowed") => {
                    rates::run(residues, widths, number(3), number(4), whole(5), seed, word == "allowed")
                }
                word @ ("served" | "served-real") => {
                    let real = word == "served-real";
                    let kind = if real { "real" } else { "random" };
                    let weights = run(residues, widths, number(3), number(4), whole(5), kind, seed);
                    match served::read(residues, &weights) {
                        Some(reading) => println!("seed {seed} served: {}", reading.describe(real)),
                        None => println!("seed {seed} served: the scores have half of no wave"),
                    }
                }
                kind => {
                    run(residues, widths, number(3), number(4), whole(5), kind, seed);
                }
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The loss of `jointLoss_tableNetwork`: one wave takes the share `1 / prime` off the loss of the empty network.
    #[test]
    fn a_table_with_one_wave_answers_right_and_keeps_the_loss() {
        let residues = Residues::new(7);
        let mut weights = start(7, 6, 1, 0.0, 0);
        add_table(&residues, &mut weights);
        let (value, _, _) = loss(&residues, &weights, 0.0);
        assert!((value - 0.5 * (6 * 7 * 6) as f64).abs() < 1e-9);
        assert_eq!(count_right(&residues, &weights), 294);
    }

    #[test]
    fn a_character_and_a_wave_have_one_frequency() {
        let angles = |length: usize, frequency: usize| {
            (0..length)
                .map(|index| (2.0 * std::f64::consts::PI * (frequency * index) as f64 / length as f64).sin_cos())
                .unzip()
        };
        let (imaginary, real): (Vec<f64>, Vec<f64>) = angles(96, 5);
        let (share, frequency) = largest_share((&real, &imaginary));
        assert!((share - 1.0).abs() < 1e-9 && frequency == 5);
    }

    /// An even mixture of the frequency `1` and of the one half of the cycle further.
    #[test]
    fn a_mixture_shows_its_two_frequencies() {
        let mut functions = Matrix::zero(1, 6);
        for index in 0..6 {
            let (sine, cosine) = (2.0 * std::f64::consts::PI * index as f64 / 6.0).sin_cos();
            let size = if index % 2 == 0 { 2.0 } else { 0.0 };
            functions.real[index] = size * cosine;
            functions.imaginary[index] = size * sine;
        }
        assert_eq!(mixed(&functions, [&functions, &functions]), " [1:0.500 4:0.500]");
    }
}
