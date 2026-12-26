//! Which characters the units at `b` mix, beside the waves of the clock.
//!
//!     units-and-waves THREADS WEIGHT_FILE...
//!
//! For each weight file of `capri_milli_mixed` with four blocks, width 128, 4 heads and 128 units it prints the waves of
//! the clock with the group that their ratios generate, and the readings 2 to 6 of
//! `../tracks/units-and-waves.md`. The ranks of the readings 4 and 5 are among the clocks of all files of the call.

#[allow(dead_code)]
#[path = "../../../capri_milli_bases/src/model.rs"]
mod model;
mod network;
#[allow(dead_code)]
#[path = "../../../capri_milli_bases/src/spectrum.rs"]
mod spectrum;
#[allow(dead_code)]
#[path = "../../../capri_milli_bases/src/split.rs"]
mod split;
mod statistics;
#[cfg(test)]
mod tests;

use network::Reading;
use spectrum::Random;
use statistics::*;
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [threads, files @ ..] = arguments.as_slice() else {
        return Err("usage: units-and-waves THREADS WEIGHT_FILE...".into());
    };
    let threads = threads.parse()?;
    let readings: Vec<Reading> =
        files.iter().map(|file| network::read(Path::new(file), threads)).collect::<Result<_, _>>()?;
    let clocks: Vec<Waves> = readings.iter().map(Waves::of).collect();
    println!(
        "file | right | waves | index | blur | squares | single | pair, random, rank | parity, random, rank | mixtures, others, rank | characters, others, rank | service, other waves"
    );
    let mut ranks = [0.0; 4];
    for ((file, reading), clock) in files.iter().zip(&readings).zip(&clocks) {
        let units = &reading.units;
        let mut random = Random(1);
        let pair = legendre_pairs(units, &mut random);
        let parity = parity(units, &mut random);
        let beside = |reward: fn(&[network::Unit], &Waves) -> f64| {
            let own = reward(units, clock);
            let others = clocks.iter().filter(|other| !std::ptr::eq(*other, clock));
            let others: Vec<f64> = others.map(|other| reward(units, other)).collect();
            [own, others.iter().sum::<f64>() / others.len() as f64, rank(own, &others)]
        };
        let (mixed, held) = (beside(mixtures), beside(characters));
        println!(
            "{file} | {:.4} | {:?} | {} | {:.2} | {:.2} | {:.3} | {} | {} | {} | {} | {:.4}, {:.4}",
            reading.right,
            clock.frequencies,
            clock.index(),
            clock.blur(),
            clock.balance(),
            single(units),
            three(pair),
            three(parity),
            three(mixed),
            three(held),
            service(units, clock, true),
            service(units, clock, false),
        );
        for (sum, rank) in ranks.iter_mut().zip([pair[2], parity[2], mixed[2], held[2]]) {
            *sum += rank / files.len() as f64;
        }
    }
    println!("mean ranks of pair, parity, mixtures, characters: {ranks:.3?}");
    Ok(())
}

fn three([own, others, rank]: [f64; 3]) -> String {
    format!("{own:.4}, {others:.4}, {rank:.3}")
}
