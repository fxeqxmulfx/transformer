//! The track `symmetry` of `experiments/capri_milli_convergence`: what of the rule `q = (a / b + c) mod 97` does convergence
//! need? The network, the recipe, the triples and the batches stay; the rule changes ([`rules`]).
//!
//! `why symmetry rules SEED...` checks the rules of the seeds: whether the seen pairs fix the hidden ones, and how strongly
//! each couples one function of each token ([`coupling`]).
//! `why symmetry train [--minutes M] [--cap N] [--stop-hidden A] [--stop-held A] [--stop-standing N] [--into NAME [--cool N]]
//! RULE:SEED...` trains one run after another in `runs/why/symmetry/RULE/sSEED`, goes on where a run was left, and stops for good
//! at the cap, at the first report above `A` on the hidden pairs or on the other held-out triples, or at `--stop-standing` if no
//! report has passed 4% yet ([`training`]). With `--into` a copy of the run goes on in the directory `NAME` under it, and with `--cool`
//! that copy has the recipe's cooldown from there on, over `N` updates, and ends with it.
//! `why symmetry read RULE:SEED[=FILE]...` reads the last state of each run, or a file of weights, on the whole
//! table and on the processor ([`reading`]), and
//! `why symmetry times RULE:SEED|LOG...` prints the first reports above the accuracies of the notes.

mod coupling;
mod forward;
mod reading;
mod rules;
mod training;

use crate::Result;
use crate::data::Random;
use rules::{RULES, Rule, Table, closed, eliminated, told_by_one};

/// How many pairs `(x, c)` every run hides whole.
const HIDDEN: usize = 500;

pub fn run(args: &[String]) -> Result<()> {
    let [task, rest @ ..] = args else { return Err("usage: why symmetry rules|train|read|times ...".into()) };
    match task.as_str() {
        "rules" => check(rest),
        "train" => training::train(rest),
        "read" => reading::read(rest),
        "times" => training::times(rest),
        other => Err(format!("why symmetry: {other} is not known").into()),
    }
}

/// `RULE:SEED`.
fn named(name: &str) -> Result<(Rule, u64)> {
    let (rule, seed) = name.split_once(':').ok_or_else(|| format!("why symmetry: {name} is not RULE:SEED"))?;
    Ok((Rule::named(rule)?, seed.parse()?))
}

/// `work` on each item, on as many threads as the job may use, `RAYON_NUM_THREADS` or 6; the results in order.
fn side_by_side<I: Sync, T: Send>(items: &[I], work: impl Fn(&I) -> T + Sync) -> Vec<T> {
    let threads = std::env::var("RAYON_NUM_THREADS").ok().and_then(|count| count.parse().ok()).unwrap_or(6usize);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let worker = || {
        let one = || {
            let at = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            items.get(at).map(|item| (at, work(item)))
        };
        std::iter::from_fn(one).collect::<Vec<_>>()
    };
    let mut results: Vec<(usize, T)> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads.clamp(1, items.len().max(1))).map(|_| scope.spawn(worker)).collect();
        workers.into_iter().flat_map(|worker| worker.join().unwrap()).collect()
    });
    results.sort_by_key(|(at, _)| *at);
    results.into_iter().map(|(_, result)| result).collect()
}

/// Prints of each rule and seed what the pairs seen fix of the 500 hidden and the largest coupling.
fn check(args: &[String]) -> Result<()> {
    let seeds: Vec<u64> = args.iter().map(|seed| seed.parse()).collect::<std::result::Result<_, _>>()?;
    let runs: Vec<(Rule, u64)> = RULES.iter().flat_map(|&rule| seeds.iter().map(move |&seed| (rule, seed))).collect();
    println!(
        "rule seed | least seen triples of a pair (a, b) | least seen cells of a row, a column | hidden pairs fixed by row and column at once, in turn, symbols left | most right from c alone | coupling: largest, median climb | x told by a alone, by b alone | hidden pairs with a quadrangle, share it gives right"
    );
    let lines = side_by_side(&runs, |&(rule, seed)| {
        let table = Table::new(rule, seed);
        let data = table.halves(seed, HIDDEN);
        let least = |counts: &[usize]| counts.iter().copied().filter(|&count| count > 0).min().unwrap_or(0);
        let mut of_pairs = vec![0; 97 * 97];
        let mut seen = vec![false; 97 * 97];
        for row in &data.seen {
            of_pairs[row[0] as usize * 97 + row[1] as usize] += 1;
            seen[table.cell(row)] = true;
        }
        let row = |x: usize| (0..97).filter(|c| seen[x * 97 + c]).count();
        let column = |c: usize| (0..97).filter(|x| seen[x * 97 + c]).count();
        let (rows, columns): (Vec<usize>, Vec<usize>) = ((0..97).map(row).collect(), (0..97).map(column).collect());
        let mut hidden: Vec<usize> = data.hidden.iter().map(|row| table.cell(row)).collect();
        hidden.sort_unstable();
        hidden.dedup();
        let fixed = eliminated(&table.answer, &hidden);
        let commonest = |c: usize| {
            let mut counts = [0; 97];
            (0..97).for_each(|x| counts[table.answer[x * 97 + c]] += 1);
            counts.into_iter().max().unwrap_or(0)
        };
        let from_shift = (0..97).map(commonest).sum::<usize>() as f64 / (97.0 * 97.0);
        let [by_numerator, by_denominator] = told_by_one(&table.quotient);
        let closing = closed(&table.answer, &hidden, &mut Random(seed));
        let mut climbs = coupling::climbs(&table, 200, seed);
        climbs.sort_by(f64::total_cmp);
        format!(
            "{} {seed} | {} | {}, {} | {}, {}, {:.2} | {from_shift:.4} | {:.2}, {:.2} | {by_numerator:.3}, {by_denominator:.3} | {}, {:.3}",
            rule.name(),
            least(&of_pairs),
            least(&rows),
            least(&columns),
            fixed.now,
            fixed.propagated,
            fixed.candidates,
            climbs[climbs.len() - 1],
            climbs[climbs.len() / 2],
            closing.found,
            closing.right,
        )
    });
    lines.iter().for_each(|line| println!("{line}"));
    Ok(())
}
