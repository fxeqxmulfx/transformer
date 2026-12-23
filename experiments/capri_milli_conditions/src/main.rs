//! Do the conditions SPREAD (`spread.rs`) and CLOCK (`clock.rs`) hold in trained networks of Capri-Milli v3 on
//! `(a / b + c) mod 97`? Reads saved weights and trains nothing.
//!
//! `capri-milli-conditions [--seed S] [--hide-pairs N] [--bound C] [--threads T] [--log LOG] WEIGHTS...`
//!
//! The seed and the number of hidden pairs are those of the run, `C` its constant of bounded-silu. With the run's
//! log, each file's shares and losses are printed beside the logged ones: of `NAME-UPDATE.f32` those of the first
//! 16,384 triples of each part at that update, of another name those of the whole parts at the end.

mod clock;
mod measure;
mod model;
#[cfg(test)]
mod reference;
mod split;
mod spread;

use clock::{Clock, FORMS};
use measure::Measured;
use model::Model;
use split::{Part, Split, Triple};
use std::{env, fs, path::Path, time::Instant};

/// `SILU_BOUND` of the program of commit `d7cb80923`, which trained every recorded run.
const RECORDED_BOUND: f64 = 6.07676355567;
/// `DIVIDE_SAMPLE`: the triples of each part that a report scores.
const SAMPLE: usize = 16384;
const NAMES: [(Part, &str); 3] = [(Part::Seen, "seen"), (Part::HeldOut, "held-out"), (Part::Hidden, "hidden pairs")];

/// The loss and the share that a log line gives after `name`.
fn logged(line: &str, name: &str) -> Option<(f64, f64)> {
    let (_, rest) = line.split_once(name)?;
    let rest = rest.split_once("triples:").map_or(rest, |(_, rest)| rest);
    let mut words = rest.split_whitespace();
    let loss = words.next()?.parse().ok()?;
    (words.next()? == "right").then_some(())?;
    Some((loss, words.next()?.parse().ok()?))
}

fn update_of(path: &str) -> Option<usize> {
    Path::new(path).file_stem()?.to_str()?.rsplit_once('-')?.1.parse().ok()
}

fn compare(measured: &Measured, split: &Split, log: &str, update: Option<usize>) {
    for (part, name) in NAMES {
        let line = log.lines().find(|line| match update {
            Some(update) => line.contains(" train ") && line.split_whitespace().next() == Some(&update.to_string()),
            None => (line.starts_with("whole halves") || line.starts_with("hidden pairs")) && line.contains(name),
        });
        let triples = split.triples(part);
        let triples: &[Triple] = if update.is_some() { &triples[..SAMPLE.min(triples.len())] } else { triples };
        let Some((loss, right)) = line.and_then(|line| logged(line, name)) else { continue };
        let found = measured.score(triples);
        println!(
            "  log, {} {name} triples: loss {loss:.6} right {right:.6}; here loss {:.6} right {:.6}",
            triples.len(),
            found.loss,
            found.right
        );
    }
}

/// The value below which a share of the values lies.
fn quantile(values: &mut [f32], share: f64) -> f32 {
    let place = ((values.len() - 1) as f64 * share).round() as usize;
    *values.select_nth_unstable_by(place, f32::total_cmp).1
}

fn percent(count: usize, all: usize) -> String {
    match all - count {
        0 => "100%".into(),
        missing if 1000 * missing < all => format!("all but {missing}"),
        _ => format!("{:.3}%", 100.0 * count as f64 / all as f64),
    }
}

fn report(measured: &mut Measured, split: &Split) {
    let counts = NAMES.map(|(part, _)| split.triples(part).len());
    for ((part, name), count) in NAMES.into_iter().zip(counts).filter(|&(_, count)| count > 0) {
        let (score, margin) = (measured.score(split.triples(part)), measured.least_margin(split.triples(part)));
        println!(
            "  {name}: {} of {count} right, {} wrong, loss {:.6}, least margin {margin:.3}",
            percent(count - score.wrong, count),
            score.wrong,
            score.loss
        );
    }
    let spread = &mut measured.spread;
    println!(
        "  SPREAD: held-out certified: exact {} norm {}; certified and wrong {}; cells certified whole {} of {}",
        percent(spread.exact, counts[1]),
        percent(spread.norm, counts[1]),
        spread.certified_and_wrong,
        percent(spread.cells_certified, spread.cells),
        spread.cells
    );
    let [low, middle, high] = [0.1, 0.5, 0.9].map(|share| quantile(&mut spread.nearest, share));
    println!("    distance to the nearest seen triple of the cell: 10% {low:.3} 50% {middle:.3} 90% {high:.3}");
    let [low, middle, high] = [0.1, 0.5, 0.9].map(|share| quantile(&mut spread.radius, share));
    println!("    largest radius of a seen triple of the cell: 10% {low:.3} 50% {middle:.3} 90% {high:.3}");
    let mut parts = vec![0usize; split.parts.len()];
    split.parts.iter().zip(&mut parts).for_each(|(&part, number)| *number = part as usize);
    let clock = Clock::new(&measured.scores, &parts);
    println!("  CLOCK: gap {:.3}; below the gap and wrong {}", clock.gap, clock.below_and_wrong);
    for (form, name) in clock.forms.iter().zip(FORMS) {
        let shares = form.below.iter().zip(counts).filter(|&(_, count)| count > 0);
        println!(
            "    {name}: at most {:.3}, so the uniform condition {}; below the gap {}",
            form.largest,
            if form.largest < clock.gap { "holds" } else { "fails" },
            Vec::from_iter(shares.map(|(&below, count)| percent(below, count))).join(", ")
        );
    }
}

fn main() {
    let (mut seed, mut pairs, mut bound, mut threads, mut log) = (0, 0, RECORDED_BOUND, 6, None);
    let mut files = Vec::new();
    let mut arguments = env::args().skip(1);
    while let Some(argument) = arguments.next() {
        let mut value = || arguments.next().unwrap_or_else(|| panic!("{argument} needs a value"));
        match argument.as_str() {
            "--seed" => seed = value().parse().expect("a seed"),
            "--hide-pairs" => pairs = value().parse().expect("a number of pairs"),
            "--bound" => bound = value().parse().expect("the constant of bounded-silu"),
            "--threads" => threads = value().parse().expect("a number of threads"),
            "--log" => log = Some(fs::read_to_string(value()).expect("the log")),
            _ => files.push(argument),
        }
    }
    let split = Split::new(seed, pairs);
    for file in files {
        let start = Instant::now();
        let bytes = fs::read(&file).unwrap_or_else(|error| panic!("{file}: {error}"));
        let parameters =
            Vec::from_iter(bytes.chunks_exact(4).map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap())));
        let mut measured = Measured::new(&Model::new(&parameters, bound), &split, threads);
        println!("{file}");
        if let Some(log) = &log {
            compare(&measured, &split, log, update_of(&file));
        }
        report(&mut measured, &split);
        println!("  {:.1} s", start.elapsed().as_secs_f64());
    }
}
