//! Which layer of product units has the least weight decay among those that lead by 1 at every seen pair `(x, c)` of
//! `(x + c) mod p`, and what does it answer at the hidden pairs?
//!
//!     leads-by-decay ORDER real|complex HIDDEN WIDTH STARTS [--weights] [--hidden-lead LEAD]
//!
//! `HIDDEN` is `none`, pairs as `0,0:1,2`, `random:COUNT:SEED`, or `seed:SEED` for the 500 pairs that the recorded run
//! with this seed hides. `--weights` prints the weights and the scores of the best layer. `--hidden-lead` asks for at
//! least this lead at the hidden pairs too. The threads are `RAYON_NUM_THREADS`, or four.
//!
//! What it prints are local minima of a search, not proofs.

mod descent;
mod draws;
mod layer;
mod search;

use draws::Draws;
use layer::Layer;
use search::{Found, Task, finish, lower};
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

/// The layers that lead at every seen pair, from all starts, the cheapest first.
fn search_all(task: &Task, width: usize, complex: bool, starts: u64, aim: Option<f64>) -> Vec<(u64, Found)> {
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
                    let scale = (0.5 / (width as f64).sqrt()).cbrt() * (0.5 + draws.uniform());
                    let length = Layer::length(order, width, complex);
                    let weights = (0..length).map(|_| scale * draws.normal()).collect();
                    let mut layer = Layer { order, width, complex, weights };
                    lower(task, aim, &mut layer, 40, 2000);
                    if let Some(result) = finish(task, layer) {
                        found.lock().unwrap().push((start, result));
                    }
                }
            });
        }
    });
    let mut found = found.into_inner().unwrap();
    found.sort_by(|first, second| first.1.decay.total_cmp(&second.1.decay));
    found
}

fn main() {
    let mut arguments: Vec<String> = std::env::args().skip(1).collect();
    let print = arguments.iter().position(|argument| argument == "--weights").map(|place| arguments.remove(place));
    let aim: Option<f64> = arguments.iter().position(|argument| argument == "--hidden-lead").map(|place| {
        arguments.remove(place);
        arguments.remove(place).parse().expect("--hidden-lead LEAD")
    });
    let [order, kind, hidden, width, starts] = &arguments[..] else {
        panic!("leads-by-decay ORDER real|complex HIDDEN WIDTH STARTS [--weights] [--hidden-lead LEAD]");
    };
    let (order, width): (usize, usize) = (order.parse().unwrap(), width.parse().unwrap());
    let starts: u64 = starts.parse().unwrap();
    let complex = kind == "complex";
    let hidden = hidden_pairs(order, hidden);
    let task = Task::hiding(order, &hidden);
    let found = search_all(&task, width, complex, starts, aim);
    println!("order {order}, {kind}, hidden {hidden:?}, width {width}, {starts} starts, {} lead", found.len());
    for (start, result) in found.iter().take(12) {
        let hidden_leads = task.hidden_leads(&result.scores);
        let text: Vec<String> = hidden_leads.iter().map(|lead| format!("{lead:.3}")).collect();
        println!(
            "  decay {:.6} start {start} clock share {:.4} hidden leads [{}]",
            result.decay,
            clock_share(order, &result.scores),
            text.join(" ")
        );
    }
    let values: Vec<f64> = found.iter().map(|(_, result)| result.decay).collect();
    let quantile = |share: f64| values[((values.len() - 1) as f64 * share) as usize];
    println!("  of all: 10% {:.4} 50% {:.4} 90% {:.4}", quantile(0.1), quantile(0.5), quantile(0.9));
    describe(&found[0].1);
    if print.is_some() {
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
            let text: Vec<String> =
                (0..layer.order).map(|place| format!("{:8.5}", layer.function(0, role, unit)[place])).collect();
            println!("    {} {}", ["x", "c", "q"][role], text.join(" "));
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
        let found = search_all(&task, width, complex, starts, None);
        (found[0].1.decay, task.hidden_leads(&found[0].1.scores))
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
