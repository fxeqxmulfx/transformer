//! The height of a trained network's clock beside the prices of `TablePrice`.
//!
//!     price-by-height THREADS WEIGHT_FILE...
//!
//! The run directory of a weight file has its seed and its hidden pairs. For each file the scores of a pair `(x, c)` are
//! averaged over the 96 numerators and denominators with `a / b = x`. The *lift* of an answer is its mean score less the
//! mean over the candidates, and the *height* is the mean lift of all 9,409 pairs. The *lead* of a pair is its answer's mean
//! score less that of the best wrong candidate.
//!
//! Two comparisons with `TablePrice`, which is about layers of product units with real weights, and a network is none:
//!
//! - `recorded_height_le` asks for a lead of `1` at every seen pair, so there the height is divided by the least lead at the
//!   seen pairs. From `96 / 97` on a clock with larger scores is among the cheapest layers of that height
//!   (`isLeast_real_price_of_height`), and with a least lead of zero or less the theorem says nothing.
//! - `recorded_real_seen_le` asks for no lead. It weighs the seen pairs with the weights of `Splits/Weights.lean`, which
//!   `scripts/real_price_weights.rs` prints and which are found here again. The last columns have the mean lift of the seen
//!   answers so weighed, the mean lift of the hidden ones as a part of it, and the least price that the theorem leaves to a
//!   layer with these lifts. Its unit is the price of the clock that lifts each answer by that weighed mean.
//!
//! In between is the height over the plain mean lift of the seen answers: `1` for the clock, and `8909 / 9409 = 0.947` for
//! scores that are the clock's at the seen pairs and zero at the hidden ones.

use stays_right::network::{LANES, Network, Weights};
use stays_right::task::{PRIME, hidden};
use std::path::Path;

const PAIRS: usize = PRIME * PRIME;

type Outcome<T> = Result<T, Box<dyn std::error::Error>>;

/// The value of a flag in a command line.
fn flag(command: &str, name: &str) -> Outcome<f64> {
    let mut words = command.split_whitespace().skip_while(|word| *word != name);
    let value = words.nth(1).ok_or_else(|| format!("no {name} in the command"))?;
    Ok(value.parse()?)
}

/// The scores of the pairs `(x, c)`, averaged over `a / b = x`, as `[x][c][candidate]` in one list.
fn mean_scores(network: &Network, threads: usize) -> Vec<f64> {
    let inverse: Vec<usize> =
        (0..PRIME).map(|value| (1..PRIME).find(|other| value * other % PRIME == 1).unwrap_or(0)).collect();
    let part = |numerators: &mut dyn Iterator<Item = usize>| {
        let mut sums = vec![0.0; PAIRS * PRIME];
        for numerator in numerators {
            let (_, first) = network.position(&[numerator; LANES], &[]);
            for (denominator, inverse) in inverse.iter().enumerate().skip(1) {
                let quotient = numerator * inverse % PRIME;
                let (_, second) = network.position(&[denominator; LANES], &[&first]);
                for start in (0..PRIME).step_by(LANES) {
                    let summands = std::array::from_fn(|lane| (start + lane).min(PRIME - 1));
                    let scores = network.scores(&summands, &[&first, &second]);
                    for summand in start..(start + LANES).min(PRIME) {
                        let row = &mut sums[(quotient * PRIME + summand) * PRIME..][..PRIME];
                        row.iter_mut().zip(&scores).for_each(|(sum, score)| *sum += score[summand - start]);
                    }
                }
            }
        }
        sums
    };
    let parts: Vec<Vec<f64>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|thread| scope.spawn(move || part(&mut (0..PRIME).skip(thread).step_by(threads))))
            .collect();
        handles.into_iter().map(|handle| handle.join().expect("a thread stopped")).collect()
    });
    let total = |index| parts.iter().map(|part| part[index]).sum::<f64>() / (PRIME - 1) as f64;
    (0..PAIRS * PRIME).map(total).collect()
}

/// The lift and the lead of the answer of each pair.
fn lifts_and_leads(scores: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let of_pair = |pair: usize| {
        let row = &scores[pair * PRIME..][..PRIME];
        let answer = (pair / PRIME + pair % PRIME) % PRIME;
        let best =
            (0..PRIME).filter(|&other| other != answer).map(|other| row[other]).fold(f64::NEG_INFINITY, f64::max);
        (row[answer] - row.iter().sum::<f64>() / PRIME as f64, row[answer] - best)
    };
    (0..PAIRS).map(of_pair).unzip()
}

/// The weights of `Splits/Weights.lean`, up to rounding: `-9 / 20` at a hidden pair, and at a seen one `1` and a number for
/// its `x`, one for its `c` and one for its answer, such that all lines sum to the same.
fn pair_weights(hidden: &[bool]) -> Vec<f64> {
    let lines = |pair: usize| [pair / PRIME, pair % PRIME, (pair / PRIME + pair % PRIME) % PRIME];
    let mut parts = [[0.0; PRIME]; 3];
    let weight = |parts: &[[f64; PRIME]; 3], pair: usize| match hidden[pair] {
        true => -0.45,
        false => 1.0 + (0..3).map(|side| parts[side][lines(pair)[side]]).sum::<f64>(),
    };
    let count = hidden.iter().filter(|hidden| **hidden).count() as f64;
    let goal = (PAIRS as f64 - 1.45 * count) / PRIME as f64;
    for step in 0..1500 {
        let side = step % 3;
        let (mut total, mut seen) = ([0.0; PRIME], [0.0; PRIME]);
        for pair in 0..PAIRS {
            total[lines(pair)[side]] += weight(&parts, pair);
            seen[lines(pair)[side]] += if hidden[pair] { 0.0 } else { 1.0 };
        }
        (0..PRIME).for_each(|line| parts[side][line] += (goal - total[line]) / seen[line]);
    }
    (0..PAIRS).map(|pair| weight(&parts, pair)).collect()
}

/// The least price that `recorded_real_seen_le` leaves to a layer whose hidden answers are lifted by `part` of the weighed
/// mean lift of the seen ones, in units of the clock that lifts every answer by this mean.
fn least_price(part: f64) -> f64 {
    (8909.0 - 0.45 * 500.0 * part) / 6.54 / (97.0 * 194f64.sqrt())
}

fn mean(values: &[f64], chosen: &[bool], wanted: bool) -> f64 {
    let kept: Vec<f64> = values.iter().zip(chosen).filter(|pair| *pair.1 == wanted).map(|pair| *pair.0).collect();
    kept.iter().sum::<f64>() / kept.len() as f64
}

fn read_file(file: &Path, threads: usize) -> Outcome<()> {
    let run = file.parent().ok_or("a file without a run")?;
    let command = std::fs::read_to_string(run.join("command.txt"))?;
    let seed = flag(&command, "--seed")? as u64;
    let hidden = hidden(seed, flag(&command, "--hide-pairs")? as usize);
    let (lifts, leads) = lifts_and_leads(&mean_scores(&Network::new(&Weights::read(file)?), threads));
    let height = lifts.iter().sum::<f64>() / PAIRS as f64;
    let mut seen_leads: Vec<f64> = leads.iter().zip(&hidden).filter(|pair| !pair.1).map(|pair| *pair.0).collect();
    seen_leads.sort_unstable_by(f64::total_cmp);
    let wrong = |wanted: bool| leads.iter().zip(&hidden).filter(|pair| *pair.1 == wanted && *pair.0 <= 0.0).count();
    let by_least = height / seen_leads[0];
    let seen_lift = mean(&lifts, &hidden, false);
    let hidden_lift = mean(&lifts, &hidden, true);
    let (mut weighed, mut total) = (0.0, 0.0);
    for (pair, weight) in pair_weights(&hidden).iter().enumerate().filter(|(pair, _)| !hidden[*pair]) {
        weighed += weight * lifts[pair];
        total += weight;
    }
    let weighed = weighed / total;
    let update = file.file_stem().and_then(|name| name.to_str()).and_then(|name| name.strip_prefix("weights-"));
    println!(
        "{seed:>4} {:>8} {height:>8.2} {seen_lift:>8.2} {:>8.2} {:>8.2} {:>8.2} {:>6} {:>6} {:>10} {:>8.3} {weighed:>8.2} {:>8.3} {:>8.4}",
        update.unwrap_or("?"),
        hidden_lift,
        seen_leads[0],
        seen_leads[seen_leads.len() / 100],
        wrong(false),
        wrong(true),
        if seen_leads[0] > 0.0 { format!("{by_least:.2}") } else { "none".into() },
        height / seen_lift,
        hidden_lift / weighed,
        least_price(hidden_lift / weighed),
    );
    Ok(())
}

fn main() -> Outcome<()> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [threads, files @ ..] = arguments.as_slice() else {
        return Err("usage: price-by-height THREADS WEIGHT_FILE...".into());
    };
    println!(
        "# of scores averaged over a / b = x: the height, the mean lift of the seen and of the hidden answers; the least"
    );
    println!(
        "# lead at a seen pair and the hundredth part of them below; the seen and the hidden pairs whose answer is not the"
    );
    println!(
        "# strict best; the height over the least lead, and over the mean lift of the seen answers, 1 for the clock; the mean"
    );
    println!(
        "# lift of the seen answers with the weights of the split, the part of it that the hidden ones have, and the least"
    );
    println!(
        "# price of a layer of product units with these lifts, in clocks that lift each answer by the weighed mean"
    );
    println!(
        "#sed   update   height     seen   hidden    least  1st pc  wrong hidden    h/least   h/seen  weighed     part   clocks"
    );
    files.iter().try_for_each(|file| read_file(Path::new(file), threads.parse()?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_weights_are_even() {
        let hidden = hidden(4, 500);
        let weights = pair_weights(&hidden);
        for line in 0..PRIME {
            let sum = |chosen: &dyn Fn(usize) -> bool| -> f64 {
                (0..PAIRS).filter(|pair| chosen(*pair)).map(|pair| weights[pair]).sum()
            };
            let even = |sum: f64| (sum - 8684.0 / 97.0).abs() < 1e-9;
            assert!(even(sum(&|pair| pair / PRIME == line)));
            assert!(even(sum(&|pair| pair % PRIME == line)));
            assert!(even(sum(&|pair| (pair / PRIME + pair % PRIME) % PRIME == line)));
        }
        let seen = || weights.iter().zip(&hidden).filter(|pair| !pair.1).map(|pair| *pair.0);
        assert!(seen().all(|weight| (0.8..1.4).contains(&weight)));
    }

    #[test]
    fn the_clock_has_its_height() {
        let mut scores = vec![0.0; PAIRS * PRIME];
        for pair in 0..PAIRS {
            scores[pair * PRIME + (pair / PRIME + pair % PRIME) % PRIME] = 1.0;
        }
        let (lifts, leads) = lifts_and_leads(&scores);
        assert!(lifts.iter().all(|lift| (lift - 96.0 / 97.0).abs() < 1e-12));
        assert!(leads.iter().all(|lead| *lead == 1.0));
    }
}
