//! Does the largest margin over the seen pairs answer the hidden ones? Networks of square neurons on
//! `(x + c) mod p` with pairs `(x, c)` hidden; see `margin.rs`. Every margin is in units of the largest
//! one with every pair seen.

mod linear_program;
mod margin;
mod neuron;
mod task;

use margin::{Effort, Question};
use neuron::Random;
use std::time::Instant;
use task::{Cell, Pair, Task};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const USAGE: &str = "usage: hidden-pair-margin MODULUS HIDDEN LOSS...
HIDDEN is random:COUNT:SEED, row:COUNT (pairs of the row x = 0) or the pairs, as 0,0:1,3.
Prints the largest margin over the seen pairs, and for each share LOSS of it that a network may lose
the least mean margin over all hidden pairs and candidates, or for one:LOSS the least margin of the
first hidden pair over one candidate, each with its bound.";

fn hidden_pairs(modulus: usize, text: &str) -> Result<Vec<Pair>> {
    Ok(match text.split(':').collect::<Vec<_>>()[..] {
        ["random", count, seed] => {
            let chosen = Random(seed.parse()?).choose(count.parse()?, modulus * modulus);
            chosen.into_iter().map(|at| (at / modulus, at % modulus)).collect()
        }
        ["row", count] => (0..count.parse()?).map(|c| (0, c)).collect(),
        ref pairs => {
            let pair = |text: &&str| -> Result<Pair> {
                let (x, c) = text.split_once(',').ok_or(USAGE)?;
                Ok((x.parse()?, c.parse()?))
            };
            pairs.iter().map(pair).collect::<Result<_>>()?
        }
    })
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let [modulus, hidden, ref losses @ ..] = args[..] else { return Err(USAGE.into()) };
    let modulus = modulus.parse()?;
    let hidden = hidden_pairs(modulus, hidden)?;
    if hidden.iter().any(|&(x, c)| x >= modulus || c >= modulus) {
        return Err(USAGE.into());
    }
    let task = Task::new(modulus, hidden);
    let mut random = Random(1);
    let effort = Effort { starts: 150, gap: 1e-4, rounds: 200 };
    let began = Instant::now();
    let network = task.answer(&Question::Largest, effort, &mut random);
    println!(
        "p {modulus}  hidden {}  largest margin {:.5} ≤ {:.5}  purity {:.4}  its hidden margin {:.4}  ({} rounds, {:.0} s)",
        task.hidden.len(),
        network.reached,
        network.bound,
        network.purity(modulus),
        task.least_margin(&network, &task.hidden),
        network.rounds,
        began.elapsed().as_secs_f64()
    );
    if task.hidden.len() <= 16 {
        println!("  hidden {}", task.hidden.iter().map(|(x, c)| format!("{x},{c}")).collect::<Vec<_>>().join(":"));
    }
    let effort = Effort { gap: 1e-3, ..effort };
    for loss in losses {
        let (share, aim): (&str, Vec<Cell>) = match loss.strip_prefix("one:") {
            Some(share) => (share, vec![(task.hidden[0], 1)]),
            None => (loss, task.cells(&task.hidden)),
        };
        let floor = network.reached * (1.0 - share.parse::<f64>()?);
        let began = Instant::now();
        let worst = task.answer(&Question::Least { aim: &aim, floor, start: &network }, effort, &mut random);
        println!(
            "  loss {loss:10}  {:9.4} ≥ {:9.4}  ({} rounds, {:.0} s)",
            worst.reached,
            worst.bound,
            worst.rounds,
            began.elapsed().as_secs_f64()
        );
    }
    Ok(())
}
