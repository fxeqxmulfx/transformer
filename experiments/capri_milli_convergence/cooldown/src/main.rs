//! What the falling rate of the last updates does to the ten recorded networks, beside the model of
//! `src/Transformer/TwoBases/Cooldown.lean`.
//!
//!     cooldown read THREADS UPDATE RUN...
//!     cooldown compare THREADS RUN...
//!     cooldown foretell WRONG:PULL...
//!     cooldown drop THREADS RUN WARM UPDATES SHARE...
//!
//! `read` reads the weights of a run after an update: the margins of all seen triples, the sizes of the matrices, the pulls
//! and spreads of 64 margins by the linear theory (`linear`), and how many answers more noise in the weights makes wrong.
//! `compare` sets the weights after 400,000 updates beside the last ones, matrix by matrix and margin by margin.
//! `foretell` puts a number of wrong triples after 400,000 updates and a pull into the model with margins that are all alike.
//! `drop` trains on from the weights after 400,000 updates with empty moments: `WARM` updates at the rate that they had, and
//! then `UPDATES` updates at each of the shares of that rate, always with the same batches.

mod batch;
mod linear;
mod measure;
mod model;
mod network;
mod random;
#[path = "../../stays_right/src/task.rs"]
mod task;
mod training;

use measure::{Reading, quantiles, readings, squares};
use model::{UPDATES, height, rate, rest, tail};
use network::{DECAYED, Network};
use random::Random;
use std::path::Path;
use task::{HALF, Triple, seen};

type Outcome<Value> = Result<Value, Box<dyn std::error::Error>>;

/// The update after which the last but one weight file was written.
const FILE: usize = 400_000;
/// The seen triples that the logs score.
const REPORTED: usize = 16_384;

/// The seed of a run, by the name of its folder, and its seen triples.
fn seed_and_triples(run: &Path) -> Outcome<(u64, Vec<Triple>)> {
    let name = run.file_name().and_then(|name| name.to_str()).ok_or("no folder of a run")?;
    let seed = name.trim_start_matches('s').parse()?;
    Ok((seed, seen(seed, 500)))
}

fn weights_after(run: &Path, update: usize) -> std::io::Result<Network> {
    Network::read(&run.join(format!("weights-{update}.f32")))
}

fn wrong(readings: &[Reading]) -> usize {
    readings.iter().filter(|reading| reading.margin <= 0.0).count()
}

fn read(run: &Path, update: usize, threads: usize) -> Outcome<()> {
    let (seed, triples) = seed_and_triples(run)?;
    let network = weights_after(run, update)?;
    let all = readings(&network, &triples, threads);
    let loss = all.iter().map(|reading| reading.loss).sum::<f64>() / HALF as f64;
    println!("## seed {seed} after {update}: {} wrong, loss {loss:.6}", wrong(&all));
    let shares = [1e-5, 1e-4, 1e-3, 1e-2, 0.1, 0.25, 0.5, 0.75, 0.9];
    println!("margins at {shares:?}: {:.2?}", quantiles(all.iter().map(|reading| reading.margin), &shares));
    let mean = all.iter().map(|reading| reading.margin).sum::<f64>() / HALF as f64;
    let square = all.iter().map(|reading| (reading.margin - mean).powi(2)).sum::<f64>() / HALF as f64;
    println!("their mean {mean:.2}, their scatter {:.2}", square.sqrt());
    println!("mean squares of the table and the matrices {:.3?}", squares(&network));
    let (chosen, carried) = linear::heaviest(&all, 0.98, 40_000);
    let mut random = Random(seed + 1);
    let asked: Vec<usize> = (0..64).map(|_| random.below(HALF)).collect();
    let motions = linear::motions(&network, &triples, &all, &chosen, &asked, threads);
    let at = [0.1, 0.5, 0.9];
    println!(
        "linear theory, from {} triples with {carried:.3} of the residuals: pulls {:.2?}, spreads {:.2?}",
        chosen.len(),
        quantiles(motions.iter().map(|motion| motion.pull), &at),
        quantiles(motions.iter().map(|motion| motion.spread(rate(update.min(UPDATES - 1)))), &at)
    );
    let median = quantiles(motions.iter().map(|motion| motion.spread(rate(update.min(UPDATES - 1)))), &[0.5])[0];
    let foretold: f64 = all.iter().map(|reading| tail(reading.margin / median)).sum();
    println!(
        "if these margins were those at the minimum and all had the middle spread: {foretold:.0} wrong on the mean"
    );
    let some: Vec<Triple> = triples.iter().step_by(11).copied().collect();
    for added in [0.0, 0.001, 0.01, 0.1] {
        let deviation = (added * rest(model::PEAK, measure::DECAY)).sqrt();
        let mut random = Random(99 + seed);
        let mut moved = network.weights.clone();
        moved[..DECAYED].iter_mut().for_each(|number| *number += deviation * random.normal());
        let read = readings(&Network::new(moved), &some, threads);
        println!("with {added} of the noise of free weights: {} of {} wrong", wrong(&read), some.len());
    }
    Ok(())
}

/// The correlation of two lists of numbers, around 0 or around their means.
fn correlation(one: &[f64], other: &[f64], around_means: bool) -> f64 {
    let mean = |list: &[f64]| if around_means { list.iter().sum::<f64>() / list.len() as f64 } else { 0.0 };
    let (first, second) = (mean(one), mean(other));
    let product = |left: &[f64], low: f64, right: &[f64], high: f64| {
        left.iter().zip(right).map(|(left, right)| (left - low) * (right - high)).sum::<f64>()
    };
    product(one, first, other, second)
        / (product(one, first, one, first) * product(other, second, other, second)).sqrt()
}

fn compare(run: &Path, threads: usize) -> Outcome<()> {
    let (seed, triples) = seed_and_triples(run)?;
    let (before, last) = (weights_after(run, FILE)?, weights_after(run, UPDATES)?);
    let old = readings(&before, &triples, threads);
    let new = readings(&last, &triples, threads);
    let loss = new.iter().map(|reading| reading.loss).sum::<f64>();
    println!(
        "## seed {seed}: wrong {} then {}, last loss summed over the seen triples {loss:.4}",
        wrong(&old),
        wrong(&new)
    );
    let margins = |all: &[Reading]| all.iter().map(|reading| reading.margin).collect::<Vec<f64>>();
    let (old_margins, new_margins) = (margins(&old), margins(&new));
    let shares = [0.0, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 0.5, 0.9];
    println!("last margins at {shares:?}: {:.2?}", quantiles(new_margins.iter().copied(), &shares));
    let mean = |list: &[f64]| list.iter().sum::<f64>() / list.len() as f64;
    let scatter = |list: &[f64]| {
        let middle = mean(list);
        (list.iter().map(|value| (value - middle).powi(2)).sum::<f64>() / list.len() as f64).sqrt()
    };
    let changes: Vec<f64> = old_margins.iter().zip(&new_margins).map(|(old, new)| old - new).collect();
    println!(
        "margins, first and last: mean {:.2} {:.2}, scatter {:.2} {:.2}, correlation {:.3}; first less last: mean {:.2}, scatter {:.2}",
        mean(&old_margins),
        mean(&new_margins),
        scatter(&old_margins),
        scatter(&new_margins),
        correlation(&old_margins, &new_margins, true),
        mean(&changes),
        scatter(&changes)
    );
    let of_wrong = old_margins.iter().zip(&new_margins).filter(|(old, _)| **old <= 0.0).map(|(_, new)| *new);
    let of_wrong: Vec<f64> = of_wrong.collect();
    println!(
        "last margins of the triples that were wrong: mean {:.2}, least {:.2}",
        mean(&of_wrong),
        of_wrong.iter().copied().fold(f64::INFINITY, f64::min)
    );
    let (old_squares, new_squares) = (squares(&before), squares(&last));
    let ratios: Vec<f64> = old_squares.iter().zip(&new_squares).map(|(old, new)| new / old).collect();
    println!("mean squares of the table and the matrices, last over first {ratios:.2?}");
    let table = task::PRIME * network::WIDTH;
    let bounds =
        (0..=24).map(|part| if part == 0 { 0..table } else { table + (part - 1) * 16384..table + part * 16384 });
    let alike: Vec<f64> =
        bounds.map(|part| correlation(&before.weights[part.clone()], &last.weights[part], false)).collect();
    println!("correlations of the numbers of each {alike:.2?}");
    let whole = |network: &Network| network.weights[..DECAYED].iter().map(|number| number * number).sum::<f64>();
    println!(
        "all decayed weights: last over first {:.3}, correlation {:.3}",
        whole(&last) / whole(&before),
        correlation(&before.weights[..DECAYED], &last.weights[..DECAYED], false)
    );
    Ok(())
}

fn foretell(pairs: &[String]) -> Outcome<()> {
    let after = [FILE, 405_000, 410_000, 415_000, 420_000, 425_000, 430_000, 435_000, UPDATES];
    println!("mean number of wrong triples, all {HALF} and of {REPORTED}, for margins that are all alike");
    println!("updates {after:?}");
    for pair in pairs {
        let (count, pull) = pair.split_once(':').ok_or("WRONG:PULL")?;
        let (count, pull): (f64, f64) = (count.parse()?, pull.parse()?);
        let found = model::squares(pull, &after);
        let high = height(count / HALF as f64);
        let scale = |square: f64| (found[0] / square).sqrt();
        let foretold: Vec<f64> = found.iter().map(|&square| HALF as f64 * tail(high * scale(square))).collect();
        let least = |square: f64| HALF as f64 / 2.0 * (2.0 * count / HALF as f64).powf(scale(square).powi(2));
        println!("{count} wrong, pull {pull}: height {high:.2}");
        println!(
            "  mean square over the first {:.3?}",
            found.iter().map(|square| square / found[0]).collect::<Vec<_>>()
        );
        println!("  all alike {}", foretold.iter().map(|count| format!("{count:.1e}")).collect::<Vec<_>>().join(" "));
        println!(
            "  at least  {}",
            found.iter().map(|&one| format!("{:.1e}", least(one))).collect::<Vec<_>>().join(" ")
        );
        let every: Vec<usize> = (FILE..=UPDATES).step_by(250).collect();
        let reports = model::squares(pull, &every);
        let quiet = reports.iter().position(|&one| REPORTED as f64 * tail(high * scale(one)) < 1.0);
        println!("  fewer than one of {REPORTED} from update {:?} on", quiet.map(|index| every[index]));
        // After a sudden drop of the rate.
        for share in [0.1, 0.01] {
            let start = rest(rate(FILE), pull);
            let (mut square, mut updates) = (start, 0);
            while HALF as f64 / 11.0 * tail(high * (start / square).sqrt()) >= 1.0 && updates < 100_000 {
                square = model::next_square(square, share * rate(FILE), pull);
                updates += 1;
            }
            println!("  a drop to {share} of the rate: fewer than one of {} after {updates} updates", HALF / 11);
        }
    }
    Ok(())
}

fn drop(run: &Path, warm: usize, updates: usize, shares: &[f64], threads: usize) -> Outcome<()> {
    const EVERY: usize = 50;
    let (seed, triples) = seed_and_triples(run)?;
    let scored: Vec<Triple> = triples.iter().step_by(11).copied().collect();
    let mut trained = training::Training::new(weights_after(run, FILE)?.weights);
    let mut random = Random(seed ^ 0x636f_6f6c_646f_776e);
    let full = rate(FILE);
    println!("## seed {seed}: wrong of {}, and their mean loss, every {EVERY} updates", scored.len());
    let print = |label: &str, update: usize, training: &training::Training| {
        let (wrong, loss) = training.score(&scored, threads);
        println!("{label} {update} {wrong} {loss:.6}");
    };
    print("warm", 0, &trained);
    for update in 1..=warm {
        trained.update(&triples, full, &mut random, threads);
        if update % EVERY == 0 {
            print("warm", update, &trained);
        }
    }
    let batches = random.0;
    for &share in shares {
        let mut arm = trained.clone();
        let mut random = Random(batches);
        for update in 1..=updates {
            arm.update(&triples, share * full, &mut random, threads);
            if update % EVERY == 0 {
                print(&format!("rate*{share}"), update, &arm);
            }
        }
    }
    Ok(())
}

fn main() -> Outcome<()> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let words: Vec<&str> = arguments.iter().map(String::as_str).collect();
    match words.as_slice() {
        ["read", threads, update, runs @ ..] => {
            let (threads, update) = (threads.parse()?, update.parse()?);
            runs.iter().try_for_each(|run| read(Path::new(run), update, threads))
        }
        ["compare", threads, runs @ ..] => {
            let threads = threads.parse()?;
            runs.iter().try_for_each(|run| compare(Path::new(run), threads))
        }
        ["foretell", ..] => foretell(&arguments[1..]),
        ["drop", threads, run, warm, updates, shares @ ..] => {
            let shares = shares.iter().map(|share| share.parse()).collect::<Result<Vec<f64>, _>>()?;
            drop(Path::new(run), warm.parse()?, updates.parse()?, &shares, threads.parse()?)
        }
        _ => Err("usage: cooldown read|compare|foretell|drop ...; see src/main.rs".into()),
    }
}
