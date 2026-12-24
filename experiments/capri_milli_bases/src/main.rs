//! In which bases do trained networks of `(a / b + c) mod 97` hold the quotient and the sum? Reads saved weights and
//! trains nothing.
//!
//! `capri-milli-bases --program capri_milli_mixed|capri_milli_v3 [--seed S] [--hide-pairs N] [--threads T] [--log LOG]
//! WEIGHTS...`
//!
//! The seed and the number of hidden pairs are those of the run. With the run's log, the shares and losses of the first
//! 16,384 triples of each part are printed beside the logged ones. The name `initial-S` in the place of a file draws
//! the initial weights of `capri_milli_mixed` for the seed `S`. After the answers and the scores comes a line for each
//! function of `functions.rs` after each write, and last the file's row of the table in the README.

mod functions;
mod measure;
mod model;
#[cfg(test)]
mod reference;
mod renamed;
mod spectrum;
mod split;

use functions::{Clock, Found, Function, NAMES};
use measure::Tally;
use model::{BANDS, HEADS, LAYERS, Model, PARAMETERS, Program, SCALARS_AT, STATES, UNITS, WIDTH};
use renamed::{AtSummand, Renamed};
use spectrum::{Null, Random, Spectrum, largest, ninety};
use split::{MODULUS, Part, Split};
use std::{env, fs, path::Path, time::Instant};

/// The triples of each part that a report of either program scores.
const SAMPLE: usize = 16384;
/// The parts, and what the logs of either program call the hidden pairs.
const PARTS: [(Part, &str, [&str; 2]); 3] = [
    (Part::Seen, "seen", ["seen", "seen"]),
    (Part::HeldOut, "held-out", ["held-out", "held-out"]),
    (Part::Hidden, "hidden pairs", ["pairs", "hidden pairs"]),
];

/// `initial` of `capri_milli_mixed/src/data.rs`: the table, the attention's matrices and `Up` from a normal
/// distribution of variance 1 / width, `Down` of variance 1 / units, gains 1 and offsets 0. The recipe starts from
/// these numbers rounded to BF16; `capri_milli_v3` draws from the same distribution with another generator.
fn initial(seed: u64, program: Program) -> Vec<f32> {
    let mut random = Random(seed ^ 0x6d69_7865_6400_0003);
    let (wide, narrow) = (1.0 / (WIDTH as f64).sqrt(), 1.0 / (UNITS as f64).sqrt());
    let mut parameters = random.normals(MODULUS * WIDTH, wide);
    for _ in 0..LAYERS {
        parameters.extend(random.normals(4 * WIDTH * WIDTH + UNITS * WIDTH, wide));
        parameters.extend(random.normals(WIDTH * UNITS, narrow));
    }
    assert_eq!(parameters.len(), SCALARS_AT);
    parameters.resize(PARAMETERS, 0.0);
    parameters[program.gains_at()..][..LAYERS * HEADS].fill(1.0);
    assert!(parameters[program.offsets_at()..][..BANDS].iter().all(|&offset| offset == 0.0));
    parameters
}

fn read_parameters(file: &str, program: Program) -> Vec<f32> {
    if let Some(seed) = file.strip_prefix("initial-") {
        return initial(seed.parse().expect("a seed"), program);
    }
    let bytes = fs::read(file).unwrap_or_else(|error| panic!("{file}: {error}"));
    bytes.chunks_exact(4).map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap())).collect()
}

/// The loss and the share that a log line gives after `name`.
fn logged(line: &str, name: &str) -> Option<(f64, f64)> {
    let mut words = line.split_once(&format!(" {name} "))?.1.split_whitespace();
    let loss = words.next()?.parse().ok()?;
    ["right", "acc"].contains(&words.next()?).then_some(())?;
    Some((loss, words.next()?.parse().ok()?))
}

fn compare(tally: &Tally, split: &Split, program: Program, log: &str, update: &str) {
    let line = log.lines().find(|line| line.contains(" train ") && line.split_whitespace().next() == Some(update));
    for (part, name, logged_names) in PARTS {
        let Some((loss, right)) = line.and_then(|line| logged(line, logged_names[program as usize])) else { continue };
        let triples = split.triples(part);
        let (found_loss, found_right) = tally.score(&triples[..SAMPLE.min(triples.len())]);
        println!("  log, {name}: loss {loss:.4} right {right:.4}; here loss {found_loss:.4} right {found_right:.4}");
    }
}

/// The share of the stream, for a function of `x` how much of it is the value at 0, and in each basis the largest
/// share, bold if it is above that of every relabelling, and the number for 90%.
fn cell(found: &[Found], function: Function, state: usize) -> String {
    let found = found.iter().find(|found| (found.function, found.state) == (function, state)).unwrap();
    let Some(reading) = &found.reading else { return "–".into() };
    let [characters, waves] = [&reading.characters, &reading.waves].map(|spectrum| {
        let found = largest(&spectrum.shares);
        let mark = if spectrum.stands_out() { "**" } else { "" };
        format!("{mark}{:.1}{mark} / {}", 100.0 * found, ninety(&spectrum.shares))
    });
    let zero = match function {
        Function::Summand | Function::Answer => String::new(),
        _ => format!(" ({:.0})", 100.0 * reading.zero),
    };
    format!("{:.1}{zero}: {characters}, {waves}", 100.0 * found.share)
}

/// `largest share (mean, most under each null) by the smallest number for 90% (mean, least under each null): leaders`,
/// with a star if the largest share is above that of every relabelling. The scores have the first null alone.
fn describe(spectrum: &Spectrum) -> String {
    let leaders = spectrum.leaders(4);
    let leaders = leaders.iter().map(|&frequency| format!("{frequency}:{:.1}", 100.0 * spectrum.shares[frequency - 1]));
    let largest_of = |null: &Null| format!("{:4.1} {:4.1}", 100.0 * null.largest[0], 100.0 * null.largest[1]);
    let ninety_of = |null: &Null| format!("{:4.1} {:2.0}", null.ninety[0], null.ninety[1]);
    let all = |of: &dyn Fn(&Null) -> String| format!("({})", Vec::from_iter(spectrum.nulls.iter().map(of)).join(" | "));
    format!(
        "{:5.1}{} {} {:2} {} [{}]",
        100.0 * largest(&spectrum.shares),
        if spectrum.stands_out() { '*' } else { ' ' },
        all(&largest_of),
        ninety(&spectrum.shares),
        all(&ninety_of),
        Vec::from_iter(leaders).join(" ")
    )
}

fn state_name(state: usize) -> String {
    match state {
        0 => "table".into(),
        _ if state % 2 == 1 => format!("attention {}", state / 2 + 1),
        _ => format!("feed-forward {}", state / 2),
    }
}

fn report(tally: &Tally, renamed: &Renamed, split: &Split, threads: usize, update: &str) {
    let mut rights = Vec::new();
    for (part, name, _) in PARTS {
        let triples = split.triples(part);
        if !triples.is_empty() {
            let ((loss, right), wrong) = (tally.score(triples), tally.wrong(triples));
            println!("  {name}: {:.3}% of {} right, {wrong} wrong, loss {loss:.6}", 100.0 * right, triples.len());
            rights.push(match wrong {
                0 => "100".into(),
                1..=9 => format!("−{wrong}"),
                _ => format!("{:.2}", 100.0 * right),
            });
        }
    }
    let clock = Clock::new(&tally.scores, tally.score_square);
    println!(
        "  scores: clock {:.1}% = spike {:.1} + shape {:.1}; largest waves of the shape {:?}",
        100.0 * (clock.spike + clock.shape),
        100.0 * clock.spike,
        100.0 * clock.shape,
        clock.waves
    );
    let cells = functions::cell_shares(tally).map(|share| format!("{:.1}", 100.0 * share));
    println!("  share of the stream at c that is a function of (x, c), after each write: {}", cells.join(" "));
    println!(
        "  {:<23}{:<16}{:>6}  {:<22}{:<112}{:<112}at 0",
        "function",
        "after",
        "share",
        "(renamed)",
        "characters: largest (dealt | renamed) by 90% (dealt | renamed)",
        "waves: the same"
    );
    let all_found = functions::read_all(tally, Some(renamed), threads);
    for found in &all_found {
        let (_, name) = NAMES.into_iter().find(|&(function, _)| function == found.function).unwrap();
        let after = if found.function == Function::Scores { state_name(STATES - 1) } else { state_name(found.state) };
        let reading = found.reading.as_ref().map_or("too small to read".into(), |reading| {
            let [characters, waves] = [&reading.characters, &reading.waves].map(describe);
            let spreads = reading.spreads.iter().map(|[mean, most]| format!("{:.1} {:.1}", 100.0 * mean, 100.0 * most));
            let spreads = format!("({})", Vec::from_iter(spreads).join(" | "));
            format!("{spreads:<22}{characters:<112}{waves:<112}{:4.1}", 100.0 * reading.zero)
        });
        println!("  {name:<23}{after:<16}{:6.1}  {reading}", 100.0 * found.share);
    }
    let cells = [
        (Function::QuotientAtDenominator, STATES - 3),
        (Function::Within, STATES - 3),
        (Function::Within, STATES - 1),
        (Function::Summand, STATES - 3),
        (Function::Answer, STATES - 1),
    ];
    println!(
        "| {update} | {} | {:.1} | {} |",
        rights.join(" / "),
        100.0 * (clock.spike + clock.shape),
        cells.map(|(function, state)| cell(&all_found, function, state)).join(" | ")
    );
}

fn main() {
    let (mut seed, mut pairs, mut threads, mut log, mut program) = (0, 0, 6, None, None);
    let mut files = Vec::new();
    let mut arguments = env::args().skip(1);
    while let Some(argument) = arguments.next() {
        let mut value = || arguments.next().unwrap_or_else(|| panic!("{argument} needs a value"));
        match argument.as_str() {
            "--program" => {
                program = Some(match value().as_str() {
                    "capri_milli_mixed" => Program::Mixed,
                    "capri_milli_v3" => Program::Third,
                    other => panic!("no program {other}"),
                })
            }
            "--seed" => seed = value().parse().expect("a seed"),
            "--hide-pairs" => pairs = value().parse().expect("a number of pairs"),
            "--threads" => threads = value().parse().expect("a number of threads"),
            "--log" => log = Some(fs::read_to_string(value()).expect("the log")),
            _ => files.push(argument),
        }
    }
    let program = program.expect("--program capri_milli_mixed or capri_milli_v3");
    let (split, renamings) = (Split::new(seed, pairs), renamed::renamings());
    for file in files {
        let start = Instant::now();
        let name = Path::new(&file).file_stem().and_then(|name| name.to_str()).unwrap_or_default();
        let update = name.rsplit_once('-').map_or(name, |(_, update)| update);
        let model = Model::new(&read_parameters(&file, program), program);
        let mut at_summand = AtSummand::new(&renamings);
        let tally = Tally::new(&model, threads, |summands, stream| at_summand.add(summands, stream, threads));
        let renamed = Renamed::new(at_summand, &tally.pairs, threads);
        println!("{file}");
        if let Some(log) = &log {
            compare(&tally, &split, program, log, update);
        }
        report(&tally, &renamed, &split, threads, update);
        println!("  {:.1} s", start.elapsed().as_secs_f64());
    }
}
