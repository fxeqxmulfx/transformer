//! Which layer of product units has the least weight decay among those that lead by 1 at every seen pair `(x, c)` of
//! `(x + c) mod p`, and what does it answer at the hidden pairs?
//!
//!     leads-by-decay ORDER real|complex HIDDEN WIDTH STARTS [--weights] [--hidden-lead LEAD | --coefficient NUMBER]
//!         [--near WAVES NOISE]
//!
//! `HIDDEN` is `none`, pairs as `0,0:1,2`, `random:COUNT:SEED`, or `seed:SEED` for the 500 pairs that the recorded run
//! with this seed hides. `--weights` prints the weights and the scores of the best layer. `--hidden-lead` asks for at
//! least this lead at the hidden pairs too. `--coefficient` lowers the mean cross-entropy at the seen pairs plus this number
//! times the squares of the weights instead, and leaves out the starts that end wrong at a seen pair. `--near` starts at the
//! clock of these waves, as `1,8,64`, with noise on every weight of `NOISE` times the usual size of the weights of the clock.
//! The units that the clock does not need start at the noise alone. The threads are `RAYON_NUM_THREADS`, or four.
//!
//! What it prints are local minima of a search, not proofs.

mod descent;
mod draws;
mod layer;
mod search;

use draws::Draws;
use layer::Layer;
use search::{Found, Task, finish, finish_entropy, lower, lower_entropy};
use std::f64::consts::TAU;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

fn hidden_pairs(order: usize, text: &str) -> Vec<(usize, usize)> {
    if text == "none" {
        return Vec::new();
    }
    if let Some(rest) = text.strip_prefix("random:") {
        let (count, seed) = rest.split_once(':').expect("random:COUNT:SEED");
        let (count, mut draws) = (count.parse::<usize>().unwrap(), Draws::new(seed.parse().unwrap()));
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        while pairs.len() < count {
            let place = (draws.next() % (order * order) as u64) as usize;
            let pair = (place / order, place % order);
            if !pairs.contains(&pair) {
                pairs.push(pair);
            }
        }
        return pairs;
    }
    if let Some(seed) = text.strip_prefix("seed:") {
        assert_eq!(order, 97, "the recorded runs are modulo 97");
        return recorded_pairs(seed.parse().unwrap());
    }
    text.split(':')
        .map(|pair| {
            let (first, second) = pair.split_once(',').expect("a pair is FIRST,SECOND");
            (first.parse().unwrap(), second.parse().unwrap())
        })
        .collect()
}

/// The 500 pairs `(x, c)` that the recorded run with this seed hides, as `Divide::hiding` of
/// `../../capri_milli_mixed/src/data.rs` draws them: a shuffle by SplitMix64, cut after 500.
fn recorded_pairs(seed: u64) -> Vec<(usize, usize)> {
    let mut draws = Draws::at(seed ^ 0x6869646570616972);
    let mut places: Vec<usize> = (0..97 * 97).collect();
    for end in (1..places.len()).rev() {
        let bound = end as u64 + 1;
        let value = loop {
            let value = draws.next();
            if value >= bound.wrapping_neg() % bound {
                break value;
            }
        };
        places.swap(end, (value % bound) as usize);
    }
    places[..500].iter().map(|place| (place / 97, place % 97)).collect()
}

/// What a search lowers.
#[derive(Clone, Copy)]
enum Goal {
    /// The weight decay, with the leads held at 1, and the hidden leads at this number, if any.
    Leads(Option<f64>),
    /// The mean cross-entropy plus this number times the weight decay.
    Entropy(f64),
}

/// Where a search starts.
enum Start {
    /// At random weights.
    Anywhere,
    /// At the clock of these waves, with noise on every weight, as a share of the usual size of its weights.
    Near(Vec<usize>, f64),
}

/// The clock of some waves, all as loud as each other: one unit for each wave, or three with real weights, each turned by a
/// third (`TablePrice.FewWaves`). The units that are left over are zero.
fn clock_of(order: usize, width: usize, complex: bool, waves: &[usize]) -> Layer {
    let turns = if complex { 1 } else { 3 };
    assert!(waves.len() * turns <= width, "the width is too small for these waves");
    let mut weights = vec![0.0; Layer::length(order, width, complex)];
    for unit in 0..waves.len() * turns {
        let turn = (unit % turns) as f64 / 3.0;
        for (role, sign) in [-1.0, -1.0, 1.0].into_iter().enumerate() {
            for value in 0..order {
                let angle = ((waves[unit / turns] * value % order) as f64 * sign / order as f64 + turn) * TAU;
                weights[(role * width + unit) * order + value] = angle.cos();
                if complex {
                    weights[((3 + role) * width + unit) * order + value] = angle.sin();
                }
            }
        }
    }
    Layer { order, width, complex, weights }
}

/// The weights of a start.
fn start_at(task: &Task, start: &Start, width: usize, complex: bool, draws: &mut Draws) -> Layer {
    let order = task.order;
    let length = Layer::length(order, width, complex);
    match start {
        Start::Anywhere => {
            let scale = (0.5 / (width as f64).sqrt()).cbrt() * (0.5 + draws.uniform());
            Layer { order, width, complex, weights: (0..length).map(|_| scale * draws.normal()).collect() }
        }
        Start::Near(waves, noise) => {
            let clock = finish(task, clock_of(order, width, complex, waves)).expect("the clock leads").layer;
            let used = waves.len() * if complex { 1 } else { 3 };
            let usual = (clock.decay() / Layer::length(order, used, complex) as f64).sqrt();
            Layer { weights: clock.weights.iter().map(|own| own + noise * usual * draws.normal()).collect(), ..clock }
        }
    }
}

/// The layers that are right at every seen pair, from all starts, the best first.
fn search_all(task: &Task, width: usize, complex: bool, starts: u64, from: &Start, goal: Goal) -> Vec<(u64, Found)> {
    let order = task.order;
    let found: Mutex<Vec<(u64, Found)>> = Mutex::new(Vec::new());
    let next = AtomicU64::new(0);
    let threads = std::env::var("RAYON_NUM_THREADS").ok().and_then(|text| text.parse().ok()).unwrap_or(4);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let start = next.fetch_add(1, Ordering::Relaxed);
                    if start >= starts {
                        return;
                    }
                    let mut draws = Draws::new(start);
                    let mut layer = start_at(task, from, width, complex, &mut draws);
                    let result = match goal {
                        Goal::Leads(aim) => {
                            lower(task, aim, &mut layer, 40, 2000);
                            finish(task, layer)
                        }
                        Goal::Entropy(coefficient) => {
                            layer.weights.iter_mut().for_each(|weight| *weight *= 2.0);
                            lower_entropy(task, coefficient, &mut layer, 40000);
                            finish_entropy(task, coefficient, layer)
                        }
                    };
                    if let Some(result) = result {
                        eprintln!(
                            "start {start} ends at {:.6}, clock share {:.4}",
                            result.value,
                            clock_share(order, &result.scores)
                        );
                        found.lock().unwrap().push((start, result));
                    }
                }
            });
        }
    });
    let mut found = found.into_inner().unwrap();
    found.sort_by(|first, second| first.1.value.total_cmp(&second.1.value));
    found
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let usage = "leads-by-decay ORDER real|complex HIDDEN WIDTH STARTS [--weights] \
        [--hidden-lead LEAD | --coefficient NUMBER] [--near WAVES NOISE]";
    let [order, kind, hidden, width, starts, options @ ..] = &arguments[..] else { panic!("{usage}") };
    let (mut print, mut goal, mut from) = (false, Goal::Leads(None), Start::Anywhere);
    let mut options = options.iter();
    while let Some(option) = options.next() {
        if option == "--near" {
            let waves = options.next().expect(usage).split(',').map(|wave| wave.parse().expect(usage)).collect();
            from = Start::Near(waves, options.next().and_then(|text| text.parse().ok()).expect(usage));
            continue;
        }
        let mut number = || options.next().and_then(|text| text.parse::<f64>().ok()).expect(usage);
        match option.as_str() {
            "--weights" => print = true,
            "--hidden-lead" => goal = Goal::Leads(Some(number())),
            "--coefficient" => goal = Goal::Entropy(number()),
            _ => panic!("{usage}"),
        }
    }
    let (order, width): (usize, usize) = (order.parse().unwrap(), width.parse().unwrap());
    let mut hidden = hidden_pairs(order, hidden);
    hidden.sort();
    let task = Task::hiding(order, &hidden);
    let found = search_all(&task, width, kind == "complex", starts.parse().unwrap(), &from, goal);
    println!("order {order}, {kind}, hidden {hidden:?}, width {width}, {starts} starts, {} right", found.len());
    let name = if let Goal::Entropy(_) = goal { "loss" } else { "decay" };
    for (start, result) in found.iter().take(12) {
        let hidden_leads = task.hidden_leads(&result.scores);
        let text: Vec<String> = hidden_leads.iter().map(|lead| format!("{lead:.3}")).collect();
        println!(
            "  {name} {:.9} start {start} clock share {:.4} least seen lead {:.3} decay for lead 1 {:.4} hidden leads [{}]",
            result.value,
            clock_share(order, &result.scores),
            task.least_seen_lead(&result.scores),
            result.decay_for_lead_one(&task),
            text.join(" ")
        );
    }
    let values: Vec<f64> = found.iter().map(|(_, result)| result.value).collect();
    let quantile = |share: f64| values[((values.len() - 1) as f64 * share) as usize];
    println!("  of all: 10% {:.6} 50% {:.6} 90% {:.6}", quantile(0.1), quantile(0.5), quantile(0.9));
    describe(&found[0].1);
    if print {
        print_weights(&found[0].1);
    }
}

/// The share of the squares of the centred scores that a function of `q - x - c` alone has.
fn clock_share(order: usize, scores: &[f64]) -> f64 {
    let (mut clock, mut all) = (vec![0.0; order], 0.0);
    for pair in 0..order * order {
        let row = &scores[pair * order..][..order];
        let mean = row.iter().sum::<f64>() / order as f64;
        for candidate in 0..order {
            let distance = (candidate + 2 * order - pair / order - pair % order) % order;
            clock[distance] += (row[candidate] - mean) / (order * order) as f64;
            all += (row[candidate] - mean).powi(2);
        }
    }
    layer::square_sum(&clock) * (order * order) as f64 / all
}

fn describe(result: &Found) {
    let layer = &result.layer;
    for unit in 0..layer.width {
        let root = layer.unit_root(unit);
        if root < 1e-6 {
            continue;
        }
        print!("  unit of decay {:.4}:", 3.0 * root);
        for (role, name) in ["x", "c", "q"].iter().enumerate() {
            let shares = layer.shares(role, unit);
            let mut order: Vec<usize> = (0..shares.len()).collect();
            order.sort_by(|first, second| shares[*second].total_cmp(&shares[*first]));
            let text: Vec<String> = order
                .iter()
                .filter(|frequency| shares[**frequency] > 0.02)
                .take(6)
                .map(|frequency| format!("{frequency}:{:.2}", shares[*frequency]))
                .collect();
            print!(" {name}[{}]", text.join(" "));
        }
        println!();
    }
}

fn print_weights(result: &Found) {
    let layer = &result.layer;
    for unit in 0..layer.width {
        if layer.unit_root(unit) < 1e-6 {
            continue;
        }
        for role in 0..3 {
            for part in 0..Layer::parts(layer.complex) {
                let text: Vec<String> =
                    layer.function(part, role, unit).iter().map(|weight| format!("{weight:8.5}")).collect();
                println!("    {}{} {}", ["x", "c", "q"][role], ["", " times i"][part], text.join(" "));
            }
        }
        println!();
    }
    for pair in 0..layer.order * layer.order {
        let row: Vec<String> =
            result.scores[pair * layer.order..][..layer.order].iter().map(|score| format!("{score:6.2}")).collect();
        println!("    pair {},{}: {}", pair / layer.order, pair % layer.order, row.join(" "));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn best(order: usize, complex: bool, hidden: &[(usize, usize)], width: usize, starts: u64) -> (f64, Vec<f64>) {
        let task = Task::hiding(order, hidden);
        let found = search_all(&task, width, complex, starts, &Start::Anywhere, Goal::Leads(None));
        (found[0].1.value, task.hidden_leads(&found[0].1.scores))
    }

    /// `Transformer.TwoBases.LeadsByDecay.isLeast_decay_seven` and `isLeast_real_clock_decay_seven`.
    #[test]
    fn with_every_pair_seen_it_finds_the_proved_numbers() {
        assert!((best(7, true, &[], 8, 20).0 - 9.0 * 28f64.cbrt()).abs() < 1e-4);
        assert!((best(7, false, &[], 14, 40).0 - 18.0 * 21f64.cbrt()).abs() < 1e-4);
    }

    #[test]
    fn with_real_weights_and_one_pair_hidden_a_cheaper_layer_is_wrong_there() {
        let (decay, leads) = best(7, false, &[(0, 0)], 14, 80);
        assert!(decay < 49.48 && leads[0] < -1.0, "{decay} {leads:?}");
    }

    #[test]
    fn with_complex_weights_and_one_pair_hidden_the_clock_stays() {
        let (decay, leads) = best(7, true, &[(0, 0)], 8, 20);
        assert!((decay - 9.0 * 28f64.cbrt()).abs() < 1e-4 && (leads[0] - 1.0).abs() < 1e-4, "{decay} {leads:?}");
    }

    #[test]
    fn a_recorded_seed_hides_five_hundred_pairs() {
        let mut pairs = recorded_pairs(3);
        assert_eq!(&pairs[..3], &[(66, 62), (38, 71), (27, 68)]);
        pairs.sort();
        pairs.dedup();
        assert_eq!(pairs.len(), 500);
    }
}
