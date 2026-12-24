//! Takes characters and waves of `x = a / b` out of trained networks for `(a / b + c) mod 97`, keeps them alone, or
//! turns them, and reads what the network answers then. See the README.
//!
//! ```text
//! capri-milli-remove-waves-check accuracies OPTIONS WEIGHTS...
//! capri-milli-remove-waves-check drawn      OPTIONS WEIGHTS
//! capri-milli-remove-waves-check untouched  OPTIONS WEIGHTS
//! capri-milli-remove-waves-check change     OPTIONS --place b2|b3|c3|c4 [--only main|doses|random]
//!                                           [--count K --basis characters|waves] [--shift 37] WEIGHTS
//! capri-milli-remove-waves-check reads      OPTIONS [--shared] WEIGHTS
//! ```
//!
//! `--count` and `--basis` name the chosen components, otherwise the basis that holds 90 % in fewer of them and that
//! number. `--shared` changes the rows of `b` and `c` in the same characters, chosen by their shares in both together.
//!
//! `OPTIONS`: `--program v2|v3`, `--seed S`, `--hide-pairs K`, `--threads N` (3). `WEIGHTS` is a file, or
//! `initial-S` for the weights that seed `S` of the v3 program draws.

mod bases;
mod clock;
mod experiment;
mod initial;
mod matrix;
mod network;
mod task;

use bases::{Basis, Change, DIMENSIONS, FREQUENCIES, Function, Random, needed, ranked};
use experiment::{Experiment, Place, Tallies, Tally};
use network::{BLOCKS, HEADS, Network, Program};
use task::{HELD, HIDDEN, MODULUS, PARTS, SEEN, TRIPLES, Task, UNITS};

/// The triples of each part in the sample that the random controls are read on.
const SAMPLE: usize = 4096;
/// The draws of every random control.
const DRAWS: usize = 20;
/// The shift of the turns in the main rows: `x → 5^37 x` for characters, `x → x + 37` for waves.
const SHIFT: usize = 37;

struct Options {
    program: Program,
    seed: u64,
    hide_pairs: usize,
    threads: usize,
    place: Place,
    /// Which rows of `change` to print, or all of them.
    only: Option<String>,
    /// The number and the basis of the chosen components, if they are not to be found.
    count: Option<usize>,
    basis: Option<Basis>,
    /// The shift of the turns in the main rows and the doses.
    shift: usize,
    /// Whether `reads` changes both rows in the same components.
    shared: bool,
    weights: Vec<String>,
}

fn fail(message: &str) -> ! {
    eprintln!("{message}");
    std::process::exit(2)
}

fn options(arguments: impl Iterator<Item = String>) -> Options {
    let mut options = Options {
        program: Program::Second,
        seed: 0,
        hide_pairs: 0,
        threads: 3,
        place: Place::Summand { blocks: BLOCKS },
        only: None,
        count: None,
        basis: None,
        shift: SHIFT,
        shared: false,
        weights: Vec::new(),
    };
    let mut arguments = arguments;
    while let Some(argument) = arguments.next() {
        let mut value = || arguments.next().unwrap_or_else(|| fail(&format!("{argument} needs a value")));
        let number = |text: String| text.parse::<u64>().unwrap_or_else(|_| fail(&format!("{text} is not a number")));
        match argument.as_str() {
            "--program" => {
                options.program = match value().as_str() {
                    "v2" => Program::Second,
                    "v3" => Program::Third,
                    other => fail(&format!("no program {other}")),
                }
            }
            "--seed" => options.seed = number(value()),
            "--hide-pairs" => options.hide_pairs = number(value()) as usize,
            "--threads" => options.threads = number(value()) as usize,
            "--only" => options.only = Some(value()),
            "--count" => options.count = Some(number(value()) as usize),
            "--shift" => options.shift = number(value()) as usize,
            "--shared" => options.shared = true,
            "--basis" => {
                options.basis = Some(match value().as_str() {
                    "characters" => Basis::Characters,
                    "waves" => Basis::Waves,
                    other => fail(&format!("no basis {other}")),
                })
            }
            "--place" => {
                let place = value();
                let blocks = place.get(1..).and_then(|blocks| blocks.parse().ok()).unwrap_or(0);
                options.place = match place.get(..1) {
                    Some("b") if (1..BLOCKS).contains(&blocks) => Place::Divisor { blocks },
                    Some("c") if (1..=BLOCKS).contains(&blocks) => Place::Summand { blocks },
                    _ => fail("the places are b1, b2, b3 and c1, c2, c3, c4"),
                }
            }
            _ => options.weights.push(argument),
        }
    }
    options
}

/// The numbers of a file of weights.
fn weights(path: &str) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|error| fail(&format!("{path}: {error}")));
    bytes.as_chunks::<4>().0.iter().map(|bytes| f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])).collect()
}

fn network(program: Program, weights: &str) -> Network {
    if let Some(seed) = weights.strip_prefix("initial-").and_then(|seed| seed.parse().ok()) {
        return Network::new(Program::Third, &initial::initial(seed));
    }
    Network::new(program, &self::weights(weights))
}

fn percent(share: f64) -> String {
    if share.is_nan() { "-".into() } else { format!("{:.2}", 100.0 * share) }
}

/// The numbers read off the answers after a change, whole-table shares: each part counts as much as it has triples,
/// however many of them were run.
#[derive(Clone, Copy)]
struct Reading {
    right: [f64; 3],
    loss: f64,
    lead: f64,
    /// The mean gap between the largest score and the next one, whichever classes they are of.
    margin: f64,
    same: f64,
    /// The largest share of answers that are off by one and the same sum, and that sum.
    sum: (f64, usize),
    /// Of the triples with `x ≠ 0`, the largest share answered with one and the same multiple of `x`, but for `x`
    /// itself, and that multiple.
    ratio: (f64, usize),
    /// The share of them answered with `c` itself, as if `x` were 0.
    summand: f64,
    /// The share that lands on the answer the turn asks for; after random phases and rotations, which ask for none,
    /// on one that was named by lot before.
    landed: f64,
    /// The share of right answers.
    all: f64,
}

/// A shift that a turn stands for.
type Turn = Option<(Basis, usize)>;

fn read(task: &Task, tallies: &Tallies, sizes: &[f64; 3], turn: Turn) -> Reading {
    let total: f64 = sizes.iter().sum();
    let mean = |value: &dyn Fn(&Tally) -> f64| -> f64 {
        let parts = tallies.iter().zip(sizes).filter(|(tally, _)| tally.count > 0);
        parts.map(|(tally, size)| size / total * value(tally)).sum()
    };
    let per_count = |value: f64, tally: &Tally| value / tally.count as f64;
    let sums = |sum: usize| mean(&|tally| per_count(tally.sums[sum] as f64, tally));
    let ratios = |ratio: usize| mean(&|tally| tally.ratios[ratio] as f64 / tally.nonzero.max(1) as f64);
    let largest = |count: usize, share: &dyn Fn(usize) -> f64| {
        (1..count)
            .map(|shift| (share(shift), shift))
            .fold((0.0, 0), |best, now| if now.0 > best.0 { now } else { best })
    };
    Reading {
        right: std::array::from_fn(|part| tallies[part].right_share()),
        loss: mean(&|tally| per_count(tally.loss, tally)),
        lead: mean(&|tally| per_count(tally.lead, tally)),
        margin: mean(&|tally| per_count(tally.margin, tally)),
        same: mean(&|tally| per_count(tally.same as f64, tally)),
        sum: largest(MODULUS, &sums),
        ratio: {
            let (share, logarithm) = largest(UNITS, &ratios);
            (share, task.power[logarithm])
        },
        summand: mean(&|tally| tally.summands as f64 / tally.nonzero.max(1) as f64),
        landed: match turn {
            Some((Basis::Waves, shift)) => sums(shift),
            Some((Basis::Characters, shift)) => ratios(shift),
            None => f64::NAN,
        },
        all: mean(&|tally| tally.right_share()),
    }
}

const HEAD_LINE: &str = "change                                    size left   seen  held-out hidden     all      loss      \
                         lead    margin    same  landed  largest one sum  largest one multiple   c itself";

fn print_reading(label: &str, left: f64, reading: &Reading) {
    println!(
        "{label:<40} {:>9} {:>7} {:>8} {:>7} {:>7} {:>9.4} {:>9.3} {:>9.3} {:>7} {:>7}  {:>7} by {:>2}    {:>7} by {:>2}    {:>7}",
        percent(left),
        percent(reading.right[SEEN]),
        percent(reading.right[HELD]),
        percent(reading.right[HIDDEN]),
        percent(reading.all),
        reading.loss,
        reading.lead,
        reading.margin,
        percent(reading.same),
        percent(reading.landed),
        percent(reading.sum.0),
        reading.sum.1,
        percent(reading.ratio.0),
        reading.ratio.1,
        percent(reading.summand),
    );
}

/// The median and range of the draws of one control.
fn print_draws(label: &str, lefts: &[f64], readings: &[Reading]) {
    let spread = |value: &dyn Fn(&Reading) -> f64| {
        let mut values: Vec<f64> = readings.iter().map(value).collect();
        values.sort_by(f64::total_cmp);
        let middle = (values[(values.len() - 1) / 2] + values[values.len() / 2]) / 2.0;
        (middle, values[0], values[values.len() - 1])
    };
    let shares = |value: &dyn Fn(&Reading) -> f64| {
        let (middle, low, high) = spread(value);
        if middle.is_nan() {
            "-".into()
        } else {
            format!("{:.2} [{:.2}, {:.2}]", 100.0 * middle, 100.0 * low, 100.0 * high)
        }
    };
    let plain = |value: &dyn Fn(&Reading) -> f64| {
        let (middle, low, high) = spread(value);
        format!("{middle:.3} [{low:.3}, {high:.3}]")
    };
    println!(
        "{label}  ({} draws, size left {:.2} on the mean)",
        readings.len(),
        100.0 * lefts.iter().sum::<f64>() / lefts.len() as f64
    );
    println!(
        "    right: all {}  seen {}  held-out {}  hidden {}",
        shares(&|reading| reading.all),
        shares(&|reading| reading.right[SEEN]),
        shares(&|reading| reading.right[HELD]),
        shares(&|reading| reading.right[HIDDEN])
    );
    println!(
        "    loss {}  lead {}  margin {}  landed {}  largest one sum {}  largest one multiple {}  c itself {}",
        plain(&|reading| reading.loss),
        plain(&|reading| reading.lead),
        plain(&|reading| reading.margin),
        shares(&|reading| reading.landed),
        shares(&|reading| reading.sum.0),
        shares(&|reading| reading.ratio.0),
        shares(&|reading| reading.summand)
    );
}

fn part_sizes(task: &Task) -> [f64; 3] {
    std::array::from_fn(|part| task.part.iter().filter(|&&found| usize::from(found) == part).count() as f64)
}

/// The fixed sample: [`SAMPLE`] triples of each part.
fn sample(task: &Task) -> Vec<u32> {
    (0..PARTS.len())
        .flat_map(|part| {
            let mut members: Vec<u32> =
                (0..TRIPLES as u32).filter(|&triple| usize::from(task.part[triple as usize]) == part).collect();
            Random(1000 + part as u64).shuffle(&mut members);
            members.truncate(SAMPLE);
            members
        })
        .collect()
}

fn accuracies(options: &Options, task: &Task) {
    let (sizes, every) = (part_sizes(task), (0..TRIPLES as u32).collect::<Vec<_>>());
    println!("{HEAD_LINE}");
    for weights in &options.weights {
        let network = network(options.program, weights);
        let experiment = Experiment::new(&network, task, options.threads, Place::Summand { blocks: BLOCKS });
        let tallies = experiment.answers(&every, &Change::nothing(), false, false);
        let name = weights.rsplit('/').next().unwrap_or(weights);
        print_reading(name, 1.0, &read(task, &tallies, &sizes, None));
    }
}

/// How close the weights that a seed draws are to those of a run soon after its start: their correlation over the
/// matrices and the table, for the seed of the run and for the next one.
fn drawn(options: &Options) {
    let kept = weights(&options.weights[0]);
    for seed in [options.seed, options.seed + 1] {
        let drawn = initial::initial(seed);
        let count = network::Layout::new(Program::Third).offsets;
        let product = |left: &[f32], right: &[f32]| -> f64 {
            left[..count].iter().zip(right).map(|(&left, &right)| f64::from(left) * f64::from(right)).sum()
        };
        let correlation = product(&kept, &drawn) / (product(&kept, &kept) * product(&drawn, &drawn)).sqrt();
        println!("{}: correlation {correlation:.4} with the draw of seed {seed}", options.weights[0]);
    }
}

/// The function of `x` at a place in both bases; the frequencies of either basis by falling size.
fn describe(experiment: &Experiment, task: &Task, place: Place) -> [Vec<usize>; 2] {
    println!("{place:?}: the function of x is {} % of the stream's variance", percent(experiment.share()));
    [Basis::Characters, Basis::Waves].map(|basis| {
        let spectrum = experiment.function.spectrum(task, basis);
        let (total, order) = (spectrum.iter().sum::<f64>(), ranked(&spectrum));
        let largest: Vec<String> = order
            .iter()
            .take(12)
            .map(|&frequency| format!("{frequency}: {}", percent(spectrum[frequency - 1] / total)))
            .collect();
        println!(
            "  {:<10} {} % of it, {} hold 90 %, {} hold 99 %; largest {}",
            basis.name(),
            percent(total / experiment.function.size()),
            needed(&spectrum, 0.9),
            needed(&spectrum, 0.99),
            largest.join(", ")
        );
        order
    })
}

/// What can be read without changing anything: the predictions are made from this.
fn untouched(options: &Options, task: &Task) {
    let network = network(options.program, &options.weights[0]);
    for place in [Place::Divisor { blocks: 2 }, Place::Divisor { blocks: 3 }] {
        let experiment = Experiment::new(&network, task, options.threads, place);
        describe(&experiment, task, place);
        if place == (Place::Divisor { blocks: 2 }) {
            for (block, heads) in experiment.attention(&sample(task)).iter().enumerate().skip(2) {
                for (head, shares) in heads.iter().enumerate().take(HEADS) {
                    let shares = shares.map(percent);
                    println!(
                        "  block {} head {head}: c attends to a {}, b {}, c {} %",
                        block + 1,
                        shares[0],
                        shares[1],
                        shares[2]
                    );
                }
            }
        }
    }
    let place = Place::Summand { blocks: BLOCKS };
    let experiment = Experiment::new(&network, task, options.threads, place);
    let orders = describe(&experiment, task, place);
    let clock = experiment.clock();
    let sizes = clock::amplitudes(&clock);
    let (own, rest) = clock::squares(&clock);
    println!(
        "the clock: {} % of the scores' mean square; root mean square {:.3}, of the rest {:.3}",
        percent(own / clock.square),
        own.sqrt(),
        rest.sqrt()
    );
    let largest: Vec<String> =
        ranked(&sizes).iter().take(16).map(|&frequency| format!("{frequency}: {:.3}", sizes[frequency - 1])).collect();
    println!("  amplitudes, together {:.3}: {}", sizes.iter().sum::<f64>(), largest.join(", "));
    println!(
        "what a clock alone would answer after a change at c, with the rest as even noise, and its lead without noise"
    );
    let noise = rest.sqrt();
    for (basis, order) in [Basis::Characters, Basis::Waves].into_iter().zip(&orders) {
        for count in [1, 2, 4, 6, 8, 9, 10, 11, 13, 16, 24, 32, 40, 48] {
            let chosen = &order[..count];
            let span = basis.span(task, chosen);
            let whole = vec![1.0; span.len()];
            let line =
                [Change::remove(&span, &whole), Change::keep(&span, &whole), Change::shift(task, basis, chosen, SHIFT)]
                    .map(|change| clock::predicted(&clock, &change, noise, SHIFT, 40));
            println!(
                "  {count:>2} {:<10} removed: right {}, lead {:.2}; kept alone: right {}, lead {:.2}; turned: right {}, landed {}",
                basis.name(),
                percent(line[0].0),
                line[0].2,
                percent(line[1].0),
                line[1].2,
                percent(line[2].0),
                if basis == Basis::Waves { percent(line[2].1) } else { "-".into() }
            );
        }
    }
}

/// Every change at a place.
fn change(options: &Options, task: &Task) {
    let network = network(options.program, &options.weights[0]);
    let experiment = Experiment::new(&network, task, options.threads, options.place);
    println!("{}", options.weights[0]);
    let orders = describe(&experiment, task, options.place);
    let sizes = part_sizes(task);
    let every: Vec<u32> = (0..TRIPLES as u32).collect();
    let sample = sample(task);
    // `b` is read again after a later write only before the last block but one.
    let again = matches!(options.place, Place::Divisor { blocks } if blocks + 1 < BLOCKS);
    let wanted = |rows: &str| options.only.as_deref().is_none_or(|only| only == rows);
    let bases = [Basis::Characters, Basis::Waves];
    let counts = bases.map(|basis| needed(&experiment.function.spectrum(task, basis), 0.9));
    let fewest = usize::from(counts[1] < counts[0]);
    println!("fewest components for 90 %: {} {}", counts[fewest], bases[fewest].name());
    let best = options.basis.map_or(fewest, |basis| usize::from(basis == Basis::Waves));
    let count = options.count.unwrap_or(counts[best]);
    let moved = options.shift;

    let run = |triples: &[u32], label: &str, change: &Change, rescale: bool, again: bool, turn: Turn| {
        let reading = read(task, &experiment.answers(triples, change, rescale, again), &sizes, turn);
        print_reading(label, experiment.function.left(change), &reading);
    };
    if wanted("main") {
        println!("\nall {TRIPLES} triples\n{HEAD_LINE}");
        run(&every, "remove all of x", &Change::remove_all(), false, false, None);
        if again {
            run(&every, "remove all of x, again", &Change::remove_all(), false, true, None);
        }
        for index in [best, 1 - best] {
            let (basis, chosen) = (bases[index], &orders[index][..count]);
            let span = basis.span(task, chosen);
            let whole = vec![1.0; span.len()];
            let name = format!("{count} {}", basis.name());
            let (remove, keep) = (Change::remove(&span, &whole), Change::keep(&span, &whole));
            let shift = Change::shift(task, basis, chosen, moved);
            run(&every, &format!("remove {name}"), &remove, false, false, None);
            run(&every, &format!("remove {name}, rescaled"), &remove, true, false, None);
            if again {
                run(&every, &format!("remove {name}, again"), &remove, false, true, None);
            }
            run(&every, &format!("keep {name}"), &keep, false, false, None);
            run(&every, &format!("keep {name}, rescaled"), &keep, true, false, None);
            if again {
                run(&every, &format!("keep {name}, again"), &keep, false, true, None);
            }
            run(&every, &format!("turn {name}"), &shift, false, false, Some((basis, moved)));
            run(&every, &format!("turn {name}, rescaled"), &shift, true, false, Some((basis, moved)));
        }
    }
    if wanted("doses") {
        println!("\nsample of {} triples\n{HEAD_LINE}", sample.len());
        run(&sample, "nothing", &Change::nothing(), false, false, None);
        let mut doses = vec![1, 2, 4, 8, 16, 32, count, FREQUENCIES];
        doses.sort_unstable();
        doses.dedup();
        for (basis, order) in bases.into_iter().zip(&orders) {
            for kind in ["remove", "remove again", "keep", "turn"] {
                if kind == "remove again" && !again {
                    continue;
                }
                for &dose in &doses {
                    let span = basis.span(task, &order[..dose]);
                    let whole = vec![1.0; span.len()];
                    let label = format!("{kind} {dose} {}", basis.name());
                    match kind {
                        "keep" => run(&sample, &label, &Change::keep(&span, &whole), false, false, None),
                        "turn" => {
                            let shift = Change::shift(task, basis, &order[..dose], moved);
                            run(&sample, &label, &shift, false, false, Some((basis, moved)));
                        }
                        _ => run(&sample, &label, &Change::remove(&span, &whole), false, kind == "remove again", None),
                    }
                }
            }
        }
    }
    if wanted("random") {
        println!("\nrandom controls on the sample: median [least, most] of the draws, shares in %");
        let mut control_doses = vec![1, 4, count];
        control_doses.sort_unstable();
        control_doses.dedup();
        for dose in control_doses {
            controls(&experiment, task, &sample, &sizes, bases[best], &orders[best][..dose]);
        }
    }
}

/// The random controls for one choice of components.
fn controls(experiment: &Experiment, task: &Task, sample: &[u32], sizes: &[f64; 3], basis: Basis, chosen: &[usize]) {
    let function = &experiment.function;
    let span = basis.span(task, chosen);
    let size: f64 = span.iter().map(|direction| function.along(direction)).sum();
    let name = format!("{} {} ({} dimensions of {DIMENSIONS})", chosen.len(), basis.name(), span.len());
    let whole = vec![1.0; span.len()];
    let period = if basis == Basis::Characters { UNITS } else { MODULUS };
    let mut random = Random(0x636f_6e74_726f_6c00 + chosen.len() as u64);
    type Draw<'a> = (&'a str, Box<dyn Fn(&mut Random) -> (Change, Turn) + 'a>);
    let of_size = |random: &mut Random, keep: bool| {
        let (directions, missing, _) = random.space_of_size(function, size);
        let mut amounts = vec![1.0; directions.len()];
        let last = amounts.len() - 1;
        amounts[last] = if keep { missing.sqrt() } else { 1.0 - (1.0 - missing).sqrt() };
        if keep { Change::keep(&directions, &amounts) } else { Change::remove(&directions, &amounts) }
    };
    let of_size = &of_size;
    let kinds: [Draw; 7] = [
        (
            "remove as many random directions",
            Box::new(|random| (Change::remove(&random.space(span.len()), &whole), None)),
        ),
        ("remove random directions of the same size", Box::new(move |random| (of_size(random, false), None))),
        ("keep as many random directions", Box::new(|random| (Change::keep(&random.space(span.len()), &whole), None))),
        ("keep random directions of the same size", Box::new(move |random| (of_size(random, true), None))),
        (
            "turn the components by a random shift",
            Box::new(|random| {
                let amount = 1 + random.below(period - 1);
                (Change::shift(task, basis, chosen, amount), Some((basis, amount)))
            }),
        ),
        (
            "turn the components by random phases",
            Box::new(|random| {
                let phase = |&frequency: &usize| {
                    if basis.width(frequency) == 1 {
                        std::f64::consts::PI * random.below(2) as f64
                    } else {
                        std::f64::consts::TAU * random.unit()
                    }
                };
                let phases: Vec<f64> = chosen.iter().map(phase).collect();
                (Change::turn(task, basis, chosen, &phases), Some((basis, 1 + random.below(period - 1))))
            }),
        ),
        (
            "mix the components by a random rotation",
            Box::new(|random| {
                let change = Change::mix(&span, &random.rotation(span.len()));
                (change, Some((basis, 1 + random.below(period - 1))))
            }),
        ),
    ];
    println!("against {name}, {} % of the function", percent(size / function.size()));
    for (label, draw) in &kinds {
        let (mut lefts, mut readings) = (Vec::new(), Vec::new());
        for _ in 0..DRAWS {
            let (change, turn) = draw(&mut random);
            lefts.push(function.left(&change));
            readings.push(read(task, &experiment.answers(sample, &change, false, false), sizes, turn));
        }
        print_draws(&format!("  {label}"), &lefts, &readings);
    }
}

/// Changes in more than one place at once, on the sample: at every read of `b` by `c` from block 2 on, while `b` itself
/// stays as it is; and before the last block at `b` and at `c` together.
fn reads(options: &Options, task: &Task) {
    let network = network(options.program, &options.weights[0]);
    println!("{}", options.weights[0]);
    let sample = sample(task);
    if !options.shared {
        let experiment = Experiment::new(&network, task, options.threads, Place::Divisor { blocks: 1 });
        println!("\nevery read of b by c from block 2 on; sample of {} triples", sample.len());
        for share in [0.9, 0.99] {
            let own = |function: &Function, basis: Basis| function.spectrum(task, basis);
            several(task, share, &own, &|make| experiment.answers_to_changed_reads(&sample, make));
        }
    }
    let experiment = Experiment::new(&network, task, options.threads, Place::Summand { blocks: BLOCKS - 1 });
    println!("\nafter block {} at b and at c together; sample of {} triples", BLOCKS - 1, sample.len());
    for share in [0.9, 0.99] {
        let functions = [&experiment.function_at_divisor(), &experiment.function];
        // The shares in the two rows added, each row's of its own function, or those of the row itself.
        let spectrum = |function: &Function, basis: Basis| {
            if !options.shared {
                return function.spectrum(task, basis);
            }
            let parts = functions.map(|function| (function.spectrum(task, basis), function.size()));
            (0..FREQUENCIES).map(|index| parts.iter().map(|(spectrum, size)| spectrum[index] / size).sum()).collect()
        };
        let counts = functions.map(|function| needed(&spectrum(function, Basis::Characters), share));
        println!("\n{} characters at b and {} at c", counts[0], counts[1]);
        several(task, share, &spectrum, &|make| experiment.answers_to_both(&sample, make));
    }
}

/// What change to make to a function of `x`.
type Make<'a> = dyn Fn(&Function) -> Change + 'a;
/// The sizes by frequency that a place chooses its components by.
type Spectrum<'a> = dyn Fn(&Function, Basis) -> Vec<f64> + 'a;

/// The changes that `reads` makes in several places, given how to run them: each place chooses its components by the
/// spectrum it is given.
/// The *chosen* characters hold `share` of the characters' part of the function there.
fn several(task: &Task, share: f64, spectrum: &Spectrum, run: &dyn Fn(&Make) -> Tallies) {
    println!("\nchosen: the largest characters that hold {} % in each place, or as many waves", percent(share));
    let sizes = part_sizes(task);
    let chosen = |function: &Function, basis: Basis| {
        let count = needed(&spectrum(function, Basis::Characters), share);
        let mut order = ranked(&spectrum(function, basis));
        order.truncate(count);
        order
    };
    let answers = |make: &Make, turn: Turn| read(task, &run(make), &sizes, turn);
    println!("{HEAD_LINE}");
    print_reading("nothing", 1.0, &answers(&|_| Change::nothing(), None));
    print_reading("remove all of x", f64::NAN, &answers(&|_| Change::remove_all(), None));
    for basis in [Basis::Characters, Basis::Waves] {
        let span = |function: &Function| basis.span(task, &chosen(function, basis));
        let remove = |function: &Function| Change::remove(&span(function), &[1.0; DIMENSIONS]);
        let keep = |function: &Function| Change::keep(&span(function), &[1.0; DIMENSIONS]);
        let turn = |function: &Function| Change::shift(task, basis, &chosen(function, basis), SHIFT);
        print_reading(&format!("remove chosen {}", basis.name()), f64::NAN, &answers(&remove, None));
        print_reading(&format!("keep chosen {}", basis.name()), f64::NAN, &answers(&keep, None));
        print_reading(&format!("turn chosen {}", basis.name()), 1.0, &answers(&turn, Some((basis, SHIFT))));
    }
    let basis = Basis::Characters;
    let mut random = Random(0x7265_6164_7300);
    let (mut removals, mut keeps, mut shifts, mut phases) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut amounts = Vec::new();
    for _ in 0..DRAWS {
        // As many random directions as the chosen characters have dimensions, drawn afresh in each place.
        let lot = std::cell::RefCell::new(Random(random.number()));
        let space = |function: &Function| lot.borrow_mut().space(basis.span(task, &chosen(function, basis)).len());
        removals.push(answers(&|function| Change::remove(&space(function), &[1.0; DIMENSIONS]), None));
        keeps.push(answers(&|function| Change::keep(&space(function), &[1.0; DIMENSIONS]), None));
        let amount = 1 + random.below(UNITS - 1);
        let shift = |function: &Function| Change::shift(task, basis, &chosen(function, basis), amount);
        shifts.push(answers(&shift, Some((basis, amount))));
        amounts.push(amount);
        // One phase for each character, the same at every read.
        let drawn: Vec<f64> = (1..=FREQUENCIES)
            .map(|frequency| match basis.width(frequency) {
                1 => std::f64::consts::PI * random.below(2) as f64,
                _ => std::f64::consts::TAU * random.unit(),
            })
            .collect();
        let turn = |function: &Function| {
            let frequencies = chosen(function, basis);
            let own: Vec<f64> = frequencies.iter().map(|&frequency| drawn[frequency - 1]).collect();
            Change::turn(task, basis, &frequencies, &own)
        };
        phases.push(answers(&turn, Some((basis, 1 + random.below(UNITS - 1)))));
    }
    print_draws("  remove as many random directions", &[f64::NAN], &removals);
    print_draws("  keep as many random directions", &[f64::NAN], &keeps);
    print_draws("  turn the chosen characters by a random shift", &[1.0], &shifts);
    let mut landed: Vec<(usize, String)> =
        amounts.iter().zip(&shifts).map(|(&amount, reading)| (amount, percent(reading.landed))).collect();
    landed.sort();
    let landed: Vec<String> = landed.iter().map(|(amount, share)| format!("{amount}: {share}")).collect();
    println!("    landed by the shift's logarithm: {}", landed.join(", "));
    print_draws("  turn the chosen characters by random phases", &[1.0], &phases);
}

fn main() {
    let mut arguments = std::env::args().skip(1);
    let command = arguments.next().unwrap_or_default();
    let options = options(arguments);
    if options.weights.is_empty() {
        fail("name a file of weights");
    }
    let task = Task::new(options.seed, options.hide_pairs);
    match command.as_str() {
        "accuracies" => accuracies(&options, &task),
        "drawn" => drawn(&options),
        "untouched" => untouched(&options, &task),
        "change" => change(&options, &task),
        "reads" => reads(&options, &task),
        _ => fail("the commands are accuracies, drawn, untouched, change and reads"),
    }
}
