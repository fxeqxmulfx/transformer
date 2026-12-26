//! Over which stretches of the recorded runs the energy keeps the seen triples right.
//!
//!     stays-right THREADS EVERY RUN...
//!
//! `V3.seedRun_right_while` speaks of a run, two of its updates `first ≤ later` and the penalty `Σ h` of the decayed
//! numbers: if `N loss(first) + N ε (Σ h(first) - Σ h(later)) < log 2`, all `N` seen triples are right after `later`.
//! For each weight file of a run this prints, in units of `log 2`, that is of wrong triples, the loss of the seen half
//! `N loss / log 2` and the penalty `N ε Σ h / log 2`; the seen triples that are wrong; and the largest gain, offset and
//! decayed number. With `EVERY` above `1` only every `EVERY`-th numerator `a` is read, and the loss and the wrong triples are
//! lower bounds. Then come the pairs of files `first < later` for which the condition holds, and how often loss and penalty
//! together rose from one file to the next. For a file with a loss below one triple it also prints how far the penalty may
//! fall, how fast it can fall at most (`V3.seedPenaltySpeed`), and the quotient: the sum of the rates of later updates for
//! which `V3.activationRun_right_while_rates` has all seen triples right, at small rates.

use stays_right::network::{Network, Weights, by_quotient};
use stays_right::task::{HALF, seen};
use std::path::Path;

/// The `ε` of AdamW.
const EPSILON: f64 = 1e-8;

type Outcome<T> = Result<T, Box<dyn std::error::Error>>;

/// The value of a flag in a command line.
fn flag(command: &str, name: &str) -> Outcome<f64> {
    let mut words = command.split_whitespace().skip_while(|word| *word != name);
    let value = words.nth(1).ok_or_else(|| format!("no {name} in the command"))?;
    Ok(value.parse()?)
}

/// The updates after which a run left its weights.
fn updates(run: &Path) -> Outcome<Vec<usize>> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(run)? {
        let name = entry?.file_name().into_string().map_err(|name| format!("{name:?}"))?;
        if let Some(update) = name.strip_prefix("weights-").and_then(|rest| rest.strip_suffix(".f32")) {
            found.push(update.parse()?);
        }
    }
    found.sort_unstable();
    Ok(found)
}

fn read_run(run: &Path, threads: usize, every: usize) -> Outcome<()> {
    let command = std::fs::read_to_string(run.join("command.txt"))?;
    let (seed, decay) = (flag(&command, "--seed")?, flag(&command, "--decay")?);
    let triples = by_quotient(&seen(seed as u64, flag(&command, "--hide-pairs")? as usize));
    println!("# {} seed {seed} rate {} decay {decay}", run.display(), flag(&command, "--rate")?);
    println!("#   update            loss       penalty    wrong     gain   offset  decayed");
    let mut points: Vec<(usize, f64, f64)> = Vec::new();
    for update in updates(run)? {
        let weights = Weights::read(&run.join(format!("weights-{update}.f32")))?;
        let reading = Network::new(&weights).reading(&triples, threads, every);
        let penalty = HALF as f64 * EPSILON * weights.penalty(decay) / std::f64::consts::LN_2;
        println!(
            "{update:>10} {:>15.6} {penalty:>13.6} {:>8} {:>8.3} {:>8.3} {:>8.3}",
            reading.loss_in_triples,
            reading.wrong,
            reading.largest_gain,
            reading.largest_offset,
            reading.largest_decayed
        );
        points.push((update, reading.loss_in_triples, penalty));
        if reading.loss_in_triples < 1.0 && decay > 0.0 {
            let room = (1.0 - reading.loss_in_triples) * std::f64::consts::LN_2 / (HALF as f64 * EPSILON);
            let speed = weights.penalty_speed(decay);
            let (whole, longest) = (weights.penalty(decay), room / speed);
            println!(
                "#   Σ h = {whole:.1} may fall by {room:.1}, by at most {speed:.1} per unit of the summed rates: {longest:.4}"
            );
        }
    }
    let word = if every == 1 { "holds" } else { "is not excluded" };
    let below: Vec<usize> = points.iter().filter(|point| point.1 < 1.0).map(|point| point.0).collect();
    println!("loss below one triple after {below:?}");
    for (index, first) in points.iter().enumerate() {
        for later in points[index + 1..].iter().filter(|later| first.1 + first.2 - later.2 < 1.0) {
            println!("the condition {word} from {} to {}", first.0, later.0);
        }
    }
    if every == 1 {
        let rises = points.windows(2).filter(|pair| pair[1].1 + pair[1].2 > pair[0].1 + pair[0].2).count();
        println!("loss and penalty together rose {rises} times in {}", points.len() - 1);
    }
    Ok(())
}

fn main() -> Outcome<()> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [threads, every, runs @ ..] = arguments.as_slice() else {
        return Err("usage: stays-right THREADS EVERY RUN...".into());
    };
    let (threads, every) = (threads.parse()?, every.parse()?);
    runs.iter().try_for_each(|run| read_run(Path::new(run), threads, every))
}
