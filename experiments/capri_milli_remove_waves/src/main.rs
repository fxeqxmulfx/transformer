//! Takes waves and characters out of the stream of trained networks of `(a / b + c) mod 97`, or turns them, and counts
//! what breaks. Reads saved weights and trains nothing.
//!
//! `capri-milli-remove-waves --program capri_milli_mixed|capri_milli_v3 [--seed S] [--hide-pairs N] [--threads T]
//! [--places b6c,c8,s6w,...] [--count K] [--draws 20] [--sample 8]
//! [--factors 5,23,60] [--steps 1,17,40] [--contrast-goes] [--sweeps-alone] [--sets 39+42,36+38 | --sets-of 4]
//! [--foretell] WEIGHTS`
//!
//! Without places it reads the untouched network and what its additive clock foretells. A place is a letter and the
//! number of writes before it, two a block: `b6` is the quotient `x = a / b` at the position of `b` after block 3, `c8`
//! the quotient at each `c` at the position of `c` after block 4, `s6` the summand `c` there after block 3, and `d6` is `b6`
//! and `c6` with the same change at once. A
//! `c` or a `w` behind it asks for the characters or the waves alone. The columns are separated by tabs. A change has a line
//! for all triples and one for those of the sample of values of `c`, or the latter alone; with several draws a cell is the
//! median and in brackets the least and the most.
//! `--contrast-goes` takes the contrast at 0 away too when only some characters are kept. `--sweeps-alone` runs the
//! sweeps over the number of components and nothing else, on all triples. `--sets` removes and keeps the components of
//! these frequencies and nothing else, on all triples; `--sets-of` does so with every set of so many of the chosen ones, on
//! the sample. `--foretell` runs no changed network: for changes of the last row it prints the clock's forecast alone.

mod basis;
mod clock;
mod model;
mod plan;
#[cfg(test)]
#[path = "../../capri_milli_bases/src/reference.rs"]
mod reference;
mod run;
#[allow(dead_code)]
#[path = "../../capri_milli_bases/src/spectrum.rs"]
mod spectrum;
#[path = "../../capri_milli_bases/src/split.rs"]
mod split;
mod tally;
#[cfg(test)]
mod tests;

use basis::{Basis, Operator};
use model::{Program, WIDTH};
use plan::{FACTORS, Function, Line, STEPS, Sets, Settings, Variable, choose, plan, shifts};
use run::{Job, Network, PAIRS, Position, Reading, Tallies};
use spectrum::{Gram, Random};
use split::{MODULUS, Split};
use std::{env, fs, path::Path, time::Instant};
use tally::{Summary, parts_of_triples};

/// A place of the command line: `b6` in both bases, `b6c` in characters and `b6w` in waves.
struct PlaceOption {
    name: String,
    function: Function,
    basis: Option<Basis>,
}

impl PlaceOption {
    fn parse(option: &str) -> Self {
        let (name, basis) = match option.split_at(2) {
            (name, "") => (name, None),
            (name, "c") => (name, Some(Basis::Characters)),
            (name, "w") => (name, Some(Basis::Waves)),
            _ => panic!("no place {option}"),
        };
        Self { name: name.into(), function: Function::parse(name), basis }
    }

    fn bases(&self) -> Vec<Basis> {
        self.basis.map_or(vec![Basis::Characters, Basis::Waves], |basis| vec![basis])
    }

    /// Of the random draws, from the names of the file and the place, so that a line can be drawn again.
    fn seed(&self, file: &str, basis: Basis) -> u64 {
        let run = Vec::from_iter(Path::new(file).iter().rev().take(2).map(|part| part.to_string_lossy()));
        let name = [&run[0], run.get(1).unwrap_or(&run[0]), self.name.as_str(), basis.name()].concat();
        name.bytes().fold(0, |sum, byte| sum.wrapping_mul(0x100_0000_01b3).wrapping_add(byte.into()))
    }
}

struct Options {
    program: Program,
    seed: u64,
    pairs: usize,
    threads: usize,
    places: Vec<PlaceOption>,
    sample: usize,
    settings: Settings,
    foretell: bool,
    file: String,
}

fn options() -> Options {
    let (mut program, mut file) = (None, None);
    let (mut seed, mut pairs, mut threads, mut places, mut count, mut draws) = (0, 0, 3, vec![], None, 20);
    let (mut sample, mut factors, mut steps) = (8, FACTORS, STEPS);
    let (mut contrast_stays, mut sweeps_alone, mut sets, mut foretell) = (true, false, None, false);
    let mut arguments = env::args().skip(1);
    while let Some(argument) = arguments.next() {
        let mut value = || arguments.next().unwrap_or_else(|| panic!("{argument} needs a value"));
        let three = |given: String| -> [usize; 3] {
            let given = given.split(',').map(|shift| shift.parse().expect("a number")).collect::<Vec<_>>();
            given.try_into().expect("three shifts")
        };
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
            "--places" => places = value().split(',').map(PlaceOption::parse).collect(),
            "--sample" => sample = value().parse().expect("a number of summands"),
            "--count" => count = Some(value().parse().expect("a number of components")),
            "--draws" => draws = value().parse().expect("a number of draws"),
            "--factors" => factors = three(value()),
            "--steps" => steps = three(value()),
            "--contrast-goes" => contrast_stays = false,
            "--sweeps-alone" => sweeps_alone = true,
            "--sets" => {
                let set = |set: &str| set.split('+').map(|frequency| frequency.parse().expect("a frequency")).collect();
                sets = Some(Sets::Named(value().split(',').map(set).collect()));
            }
            "--sets-of" => sets = Some(Sets::OfSize(value().parse().expect("a number of components"))),
            "--foretell" => foretell = true,
            _ => file = Some(argument),
        }
    }
    let program = program.expect("--program capri_milli_mixed or capri_milli_v3");
    let settings = Settings { count, draws, factors, steps, contrast_stays, sweeps_alone, sets };
    let file = file.expect("a file of weights");
    Options { program, seed, pairs, threads, places, sample, settings, foretell, file }
}

/// The summands on which the random controls are run, the same for every file.
fn sample(count: usize) -> Vec<usize> {
    let mut random = Random(97);
    let mut order = Vec::from_iter(0..MODULUS);
    for last in (1..MODULUS).rev() {
        order.swap(last, (random.next() % (last as u64 + 1)) as usize);
    }
    order.truncate(count);
    order
}

fn cell(mut values: Vec<f64>, digits: usize) -> String {
    values.sort_by(f64::total_cmp);
    let count = values.len();
    let median = 0.5 * (values[(count - 1) / 2] + values[count / 2]);
    if count == 1 {
        return format!("{median:.digits$}");
    }
    format!("{median:.digits$} [{:.digits$}, {:.digits$}]", values[0], values[count - 1])
}

fn cells(summaries: &[Summary]) -> String {
    let columns = Summary::COLUMNS.iter().enumerate().map(|(column, name)| {
        let digits = if ["step", "factor"].contains(name) { 0 } else { 2 };
        cell(summaries.iter().map(|summary| summary.values()[column]).collect(), digits)
    });
    Vec::from_iter(columns).join("\t")
}

fn print_untouched(reading: &Reading) {
    for (tally, triples) in reading.tallies.iter().zip(["all", "sample"]) {
        println!("untouched\t\t\t\t\t{triples}\t{}", cells(&[tally.summary()]));
    }
}

/// What the untouched network's clock foretells of removals from the last row, and how large each function is.
fn foretell(reading: &Reading) {
    let clock = &reading.clock;
    let square = clock.iter().map(|score| score * score).sum::<f64>();
    let still = clock::forecast(clock, &Operator::nothing(), &reading.leads);
    println!(
        "the clock has {:.1}% of the scores and leads by {:.2}",
        100.0 * square / reading.score_square,
        still.lead
    );
    let last = Function::parse("c8");
    for basis in [Basis::Waves, Basis::Characters] {
        let chosen = choose(&last.gram(reading), basis);
        println!("{}: {} hold 90% of x at each c at the end: {:?}", basis.name(), chosen.count, chosen.order);
        println!("  count | removed: numbers x ahead, lead, triples right | kept: the same");
        for count in (0..=16).chain([20, 24, 28, 32, 36, 40, 44, 48]) {
            let directions = basis.components(&chosen.order[..count]);
            let kept = [directions.clone(), basis.always_kept()].concat();
            let [removed, kept] = [Operator::remove(&directions), Operator::keep(&kept)].map(|operator| {
                let forecast = clock::forecast(clock, &operator, &reading.leads);
                format!("{:5.1} {:7.2} {:6.2}", 100.0 * forecast.ahead, forecast.lead, 100.0 * forecast.right)
            });
            println!("  {count:2} | {removed} | {kept}");
        }
        let turned = shifts(basis, FACTORS, STEPS).map(|shift| {
            let operator = Operator::turn(&basis.components(&chosen.order[..chosen.count]), shift);
            let leads = clock::leads(clock, &operator, |value| shift.apply(value));
            let ahead = leads.iter().filter(|&&lead| lead > 0.0).count() as f64 / MODULUS as f64;
            format!("{shift:?} {:.1} {:.2}", 100.0 * ahead, leads.iter().sum::<f64>() / MODULUS as f64)
        });
        println!("  turned, {}: numbers x at which the target is ahead, its lead: {}", chosen.count, turned.join("; "));
    }
    println!("function: share of the stream's variance; mean square of a row's entries, and that of the mean row's;");
    println!("  characters and waves for 90%; the largest of each");
    for name in ["b2", "b4", "b6", "c2", "c4", "c6", "c7", "c8", "s2", "s4", "s6", "s7", "s8"] {
        let function = Function::parse(name);
        let gram = function.gram(reading);
        let state = function.place.state;
        let at_summand = function.place.position == Position::Summand;
        // How many rows of the stream share a value of the function, and how many rows there are.
        let rows = if function.variable == Variable::Summand { PAIRS } else { PAIRS / MODULUS };
        let count = if at_summand { MODULUS * PAIRS } else { PAIRS };
        // The products of a function of 97 numbers sum up to 97² times the square of its mean.
        let means = if at_summand { Gram::new(&reading.summands[state], WIDTH) } else { gram.clone() };
        let mean = means.0.iter().sum::<f64>() / (MODULUS * MODULUS) as f64;
        let square = reading.squares[usize::from(at_summand)][state] / count as f64;
        let share = gram.spread() * rows as f64 / count as f64 / (square - mean);
        let [characters, waves] = [Basis::Characters, Basis::Waves].map(|basis| choose(&gram, basis));
        println!(
            "  {name} {:5.1} {:6.2} {:6.2} {:2} {:2} {:?} {:?}",
            100.0 * share,
            square / WIDTH as f64,
            mean / WIDTH as f64,
            characters.count,
            waves.count,
            &characters.order[..6],
            &waves.order[..6]
        );
    }
}

fn main() {
    let start = Instant::now();
    let options = options();
    let bytes = fs::read(&options.file).unwrap_or_else(|error| panic!("{}: {error}", options.file));
    let parameters = Vec::from_iter(bytes.chunks_exact(4).map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap())));
    let network = Network::new(&parameters, options.program);
    let parts = parts_of_triples(&Split::new(options.seed, options.pairs));
    let sample = sample(options.sample);
    let reading = network.read(&Vec::from_iter(0..MODULUS), &sample, &parts, options.threads);
    println!("# {}", options.file);
    println!("change\tplace\tbasis\tcount\theld / overlap\ttriples\t{}", Summary::COLUMNS.join("\t"));
    print_untouched(&reading);
    if options.places.is_empty() {
        foretell(&reading);
    }
    let mut plans = Vec::new();
    for place in &options.places {
        for basis in place.bases() {
            let mut lines = plan(place.function, basis, &reading, &options.settings, place.seed(&options.file, basis));
            let jobs = Vec::from_iter(lines.iter_mut().flat_map(|line| line.jobs.drain(..)));
            plans.push(Plan { place, basis, lines, jobs });
        }
    }
    if options.foretell {
        for plan in &plans {
            plan.lines.iter().for_each(|line| plan.print_forecast(line, &reading));
        }
        return;
    }
    // The places at `c` share one untouched run up to the first of them. Those at `b` need a memory for every change.
    let (at_summand, at_denominator): (Vec<Plan>, Vec<Plan>) =
        plans.into_iter().partition(|plan| plan.place.function.place.position == Position::Summand);
    let groups = at_denominator.into_iter().map(|plan| vec![plan]).chain([at_summand]);
    for mut group in groups.filter(|group| !group.is_empty()) {
        let jobs = Vec::from_iter(group.iter_mut().flat_map(|plan| plan.jobs.drain(..)));
        let mut tallies = network.run(&jobs, &sample, &parts, options.threads).into_iter();
        for plan in &group {
            plan.print(&mut tallies, &reading);
        }
    }
    println!("# {:.1} s", start.elapsed().as_secs_f64());
}

/// The changes at one place in one basis.
struct Plan<'options> {
    place: &'options PlaceOption,
    basis: Basis,
    lines: Vec<Line>,
    jobs: Vec<Job>,
}

impl Plan<'_> {
    fn print(&self, tallies: &mut impl Iterator<Item = Tallies>, reading: &Reading) {
        for line in &self.lines {
            let tallies = Vec::from_iter(tallies.by_ref().take(line.draws));
            let head = self.head(line);
            for (which, triples) in ["all", "sample"].into_iter().enumerate() {
                let summaries = tallies.iter().map(|tallies| &tallies[which]);
                let summaries = summaries.filter(|tally| tally.parts[0].triples > 0).map(|tally| tally.summary());
                let summaries = Vec::from_iter(summaries);
                if !summaries.is_empty() {
                    println!("{head}\t{triples}\t{}", cells(&summaries));
                }
            }
            self.print_forecast(line, reading);
        }
    }

    fn head(&self, line: &Line) -> String {
        let (place, basis) = (&self.place.name, self.basis.name());
        format!("{}\t{place}\t{basis}\t{}\t{:.1} / {:.2}", line.name, line.count, 100.0 * line.held, line.overlap)
    }

    /// What the clock foretells, where it can: of components taken from the last row.
    fn print_forecast(&self, line: &Line, reading: &Reading) {
        if self.place.name == "c8" && (line.name.starts_with("remove") || line.name.starts_with("keep")) {
            let forecast = clock::forecast(&reading.clock, &line.operator, &reading.leads);
            println!(
                "{}\tclock's forecast\tahead {:.1} lead {:.2} right {:.2}",
                self.head(line),
                100.0 * forecast.ahead,
                forecast.lead,
                100.0 * forecast.right
            );
        }
    }
}
