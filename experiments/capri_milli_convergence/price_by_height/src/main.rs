//! The height of a trained network's clock beside the prices of `TablePrice`.
//!
//!     price-by-height THREADS WEIGHT_FILE...
//!
//! The run directory of a weight file has its seed and its hidden pairs. For each file the scores of a pair `(x, c)` are
//! averaged over the 96 numerators and denominators with `a / b = x`. The *lift* of an answer is its mean score less the
//! mean over the candidates, and the *height* is the mean lift of all 9,409 pairs. The *lead* of a pair is its answer's mean
//! score less that of the best wrong candidate.
//!
//! `TablePrice` asks for a lead of `1` at every seen pair, so there the height is divided by the least lead at the seen
//! pairs. From `96 / 97` on the cheapest layer of product units of that height is the clock alone
//! (`isLeast_real_price_of_height`), below it `recorded_height_le` has bounds, and with a least lead of zero or less
//! nothing is said. The last column divides by the mean lift of the seen answers over `96 / 97` instead: `96 / 97` for the
//! clock, and `0.937` for scores that are the clock's at the seen pairs and zero at the hidden ones.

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
    let by_mean = height / (seen_lift * 97.0 / 96.0);
    let update = file.file_stem().and_then(|name| name.to_str()).and_then(|name| name.strip_prefix("weights-"));
    println!(
        "{seed:>4} {:>8} {height:>8.2} {seen_lift:>8.2} {:>8.2} {:>8.2} {:>8.2} {:>6} {:>6} {:>10} {by_mean:>8.3}",
        update.unwrap_or("?"),
        mean(&lifts, &hidden, true),
        seen_leads[0],
        seen_leads[seen_leads.len() / 100],
        wrong(false),
        wrong(true),
        if seen_leads[0] > 0.0 { format!("{by_least:.2}") } else { "none".into() },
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
        "# strict best; the height over the least lead, and over the mean lift of the seen answers, 96 / 97 for the clock"
    );
    println!("#sed   update   height     seen   hidden    least  1st pc  wrong hidden    h/least   h/mean");
    files.iter().try_for_each(|file| read_file(Path::new(file), threads.parse()?))
}

#[cfg(test)]
mod tests {
    use super::*;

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
