//! Looks for second-order limits of AdamW that answer seen questions of `(a / b + c) mod p` wrongly.
//!
//!     second-order-search search MODEL WIDTH [name=value]...
//!     second-order-search rows
//!
//! `MODEL` is `wave` (two real matrices, the wave of the answer is given), `own` (free logits, a trained row for each
//! summand and residue) or `shared` (free logits, one readout for all summands). At a limit of full-batch AdamW with a
//! small rate the energy `loss + count ε Σ h`, `h(x) = -|x| - log(1 - decay |x|) / decay`, is still, and from almost every
//! start it bends down in no direction by more than a margin (`adamW_converges_to_second_order`). `search` goes down this
//! energy from random starts and prints what the points at which it ends answer.
//!
//! | Name | Unless given | Meaning |
//! | --- | --- | --- |
//! | `modulus` | 97 | the modulus `p` |
//! | `seen` | `pairs:1` | `pairs:SHARE` of the pairs `(a / b, c)`, `triples:SHARE` of the triples, or `apart` |
//! | `epsilon`, `decay` | 1e-8, 0.01 | of AdamW; the loss is the mean over the seen triples |
//! | `spread` | 0.1 | the standard deviation of the starts |
//! | `reflected` | false | whether `RealFactors.reflected` in the first two units is added to the start, for `wave` and 97 |
//! | `misled` | 0 | the share of the seen questions with random labels in a first descent, whose end is the start |
//! | `seeds` | `0..8` | the seeds; each draws a seen set and a start |
//! | `plain` | 2000 | steps of the first descent, short ones |
//! | `steps`, `rounds`, `directions` | 2000, 20, 60 | of a later descent; descents; of a look for a direction that bends down |
//! | `whole`, `newton` | 2400, 200 | with at most so many weights the search ends with so many steps of Newton at most |
//! | `threads` | 4 | seeds at a time |
//!
//! `rows` prints the largest quotient of the two sides of the inequality `RealRowsFit` on a grid, for several ratios.

mod balance;
mod descent;
mod linear;
mod newton;
mod problem;
mod random;
mod rows;

use descent::{Limits, descend, second_order_point};
use linear::add_scaled;
use problem::{Model, Problem, Seen};
use random::Random;
use std::sync::atomic::{AtomicU64, Ordering};

type Outcome<T> = Result<T, Box<dyn std::error::Error>>;

struct Settings {
    model: Model,
    width: usize,
    modulus: usize,
    seen: Seen,
    epsilon: f64,
    decay: f64,
    spread: f64,
    reflected: bool,
    misled: f64,
    seeds: std::ops::Range<u64>,
    limits: Limits,
    threads: usize,
}

fn read_settings(arguments: &[String]) -> Outcome<Settings> {
    let [model, width, options @ ..] = arguments else { return Err("search MODEL WIDTH [name=value]...".into()) };
    let model = match model.as_str() {
        "wave" => Model::Wave,
        "own" => Model::OwnReadout,
        "shared" => Model::SharedReadout,
        _ => return Err(format!("no model {model}").into()),
    };
    let mut settings = Settings {
        model,
        width: width.parse()?,
        modulus: 97,
        seen: Seen::Pairs(1.0),
        epsilon: 1e-8,
        decay: 0.01,
        spread: 0.1,
        reflected: false,
        misled: 0.0,
        seeds: 0..8,
        limits: Limits { plain: 2000, steps: 2000, rounds: 20, directions: 60, whole: 2400, newton: 200 },
        threads: 4,
    };
    for option in options {
        let (name, value) = option.split_once('=').ok_or_else(|| format!("{option} is not name=value"))?;
        match name {
            "modulus" => settings.modulus = value.parse()?,
            "seen" => {
                settings.seen = match value.split_once(':') {
                    Some(("pairs", share)) => Seen::Pairs(share.parse()?),
                    Some(("triples", share)) => Seen::Triples(share.parse()?),
                    None if value == "apart" => Seen::Apart,
                    _ => return Err(format!("no set {value}").into()),
                }
            }
            "epsilon" => settings.epsilon = value.parse()?,
            "decay" => settings.decay = value.parse()?,
            "spread" => settings.spread = value.parse()?,
            "reflected" => settings.reflected = value.parse()?,
            "misled" => settings.misled = value.parse()?,
            "seeds" => {
                let (first, after) = value.split_once("..").ok_or("seeds are FIRST..AFTER")?;
                settings.seeds = first.parse()?..after.parse()?;
            }
            "plain" => settings.limits.plain = value.parse()?,
            "steps" => settings.limits.steps = value.parse()?,
            "rounds" => settings.limits.rounds = value.parse()?,
            "directions" => settings.limits.directions = value.parse()?,
            "whole" => settings.limits.whole = value.parse()?,
            "newton" => settings.limits.newton = value.parse()?,
            "threads" => settings.threads = value.parse()?,
            _ => return Err(format!("no option {name}").into()),
        }
    }
    Ok(settings)
}

/// One seed: a line for its end, whether it is taken for a second-order point, and its wrong seen questions.
fn run(settings: &Settings, seed: u64) -> (String, bool, usize) {
    let mut random = Random(1000 + 7919 * seed);
    let Settings { model, width, modulus, seen, epsilon, decay, .. } = *settings;
    let mut problem = Problem::new(model, modulus, width, seen, epsilon, decay, &mut random);
    let most = 0.9 / decay;
    let mut weights: Vec<f64> =
        (0..problem.size()).map(|_| (settings.spread * random.normal()).clamp(-most, most)).collect();
    if settings.reflected {
        add_scaled(1.0, &problem.reflected(), &mut weights);
    }
    if settings.misled > 0.0 {
        let right = problem.labels.clone();
        for label in problem.labels.iter_mut().flatten() {
            if random.uniform() < settings.misled {
                *label = (random.uniform() * modulus as f64) as usize;
            }
        }
        descend(&problem, &mut weights, settings.limits.plain, false);
        problem.labels = right;
    }
    let point = second_order_point(&problem, weights, &mut random, settings.limits);
    let answers = problem.answers(&point.weights);
    let largest = point.weights.iter().fold(0.0f64, |most, value| most.max(value.abs()));
    let line = format!(
        "{seed:>5} {:>8} {:>6}/{:<6} {:>6}/{:<6} {:>12.5e} {:>12.5e} {:>9.1e} {:>9.1e} {largest:>8.2} {:>5} {:>7} {:>7}",
        if point.certified {
            "surely"
        } else if point.settled() {
            "yes"
        } else {
            "no"
        },
        answers.seen_wrong,
        answers.seen,
        answers.hidden_wrong,
        answers.hidden,
        problem.loss(&point.weights),
        point.energy,
        point.slope,
        point.bend,
        problem.rank(&point.weights),
        point.steps,
        point.escapes,
    );
    (line, point.settled(), answers.seen_wrong)
}

fn search(settings: &Settings) {
    println!(
        "# {:?}, width {}, modulus {}, seen {:?}, epsilon {:e}, decay {}, spread {}, reflected {}, misled {}, limits {:?}",
        settings.model,
        settings.width,
        settings.modulus,
        settings.seen,
        settings.epsilon,
        settings.decay,
        settings.spread,
        settings.reflected,
        settings.misled,
        settings.limits
    );
    println!(
        "# seed  settled  seen wrong    hidden wrong          loss       energy     slope      bend  largest  rank   steps escapes"
    );
    let next = AtomicU64::new(settings.seeds.start);
    let mut ends: Vec<(u64, (String, bool, usize))> = std::thread::scope(|scope| {
        let work = || {
            let mut ends = Vec::new();
            loop {
                let seed = next.fetch_add(1, Ordering::Relaxed);
                if seed >= settings.seeds.end {
                    return ends;
                }
                ends.push((seed, run(settings, seed)));
            }
        };
        let threads: Vec<_> = (0..settings.threads).map(|_| scope.spawn(work)).collect();
        threads.into_iter().flat_map(|thread| thread.join().expect("a thread of the search failed")).collect()
    });
    ends.sort_by_key(|(seed, _)| *seed);
    for (_, (line, _, _)) in &ends {
        println!("{line}");
    }
    let count = |settled: bool, wrong: bool| {
        ends.iter().filter(|(_, (_, end, questions))| *end == settled && (*questions > 0) == wrong).count()
    };
    println!(
        "# settled: {} right, {} wrong; not settled: {} right, {} wrong",
        count(true, false),
        count(true, true),
        count(false, false),
        count(false, true)
    );
}

fn main() -> Outcome<()> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match arguments.first().map(String::as_str) {
        Some("search") => search(&read_settings(&arguments[1..])?),
        Some("rows") => {
            println!("# the ratio count epsilon / decay, and the left side of RealRowsFit over the right one at worst");
            for ratio in [100.0, 85.0, 80.0, 75.0, 73.0, 72.0, 60.0, 40.0, 20.0, 9.0, 3.0, 0.9] {
                println!("{ratio:>6} {:>10.3}", rows::worst_quotient(9312.0, 31.0, ratio, 0.01));
            }
        }
        _ => return Err("search or rows".into()),
    }
    Ok(())
}
