//! `why roads crossed PLAN OUT`: what each of the first weights, the halves and the batches does to the road, by a
//! crossed design. A block has two seeds, `A` that left the standstill by a rule and `B` that left it by rote, and a
//! run for each choice of one of them for each of the three factors, `LABEL = BLOCK-XYZ` with `X`, `Y` and `Z` the
//! seeds of the first weights, the halves and the batches, `BLOCK-AAB` for one.
//!
//! The effect of a factor is the mean of a reading with `A`'s level less that with `B`'s, over the pairs of runs that
//! differ in that factor alone. If the factor does nothing, the two runs of a pair could change places: so the test
//! flips the signs of the pairs' differences.

use super::reports::{self, Exit};
use super::statistics::{mean, sign_flips};
use super::train;
use crate::Result;
use std::collections::BTreeMap;
use std::path::Path;

const FACTORS: [&str; 3] = ["first weights", "halves", "batches"];
const READINGS: [&str; 3] = ["left by a rule", "hidden loss at the exit", "time of the exit, thousands"];

/// The block and the levels of a label, `false` for `A` and `true` for `B`.
fn cell(label: &str) -> Option<(&str, [bool; 3])> {
    let (block, levels) = label.rsplit_once('-')?;
    let levels: Vec<bool> = levels
        .chars()
        .map(|letter| match letter {
            'A' => Some(false),
            'B' => Some(true),
            _ => None,
        })
        .collect::<Option<_>>()?;
    Some((block, levels.try_into().ok()?))
}

type Cells<'a> = BTreeMap<(&'a str, [bool; 3]), [f64; 3]>;

/// The differences of reading `reading` between the runs of `cells` that differ in `factor` alone, `A` less `B`, by
/// block.
fn differences<'a>(cells: &Cells<'a>, factor: usize, reading: usize) -> BTreeMap<&'a str, Vec<f64>> {
    let mut found = BTreeMap::<&str, Vec<f64>>::new();
    for ((block, levels), readings) in cells.iter().filter(|((_, levels), _)| !levels[factor]) {
        let mut other = *levels;
        other[factor] = true;
        if let Some(against) = cells.get(&(*block, other)) {
            found.entry(block).or_default().push(readings[reading] - against[reading]);
        }
    }
    found
}

pub fn run(args: &[String]) -> Result<()> {
    let [plan, out] = args else { return Err("usage: why roads crossed PLAN OUT".into()) };
    let runs = train::plan(Path::new(plan))?;
    let mut cells = Cells::new();
    println!("| run | exit | hidden loss there | left by |");
    println!("| --- | ---: | ---: | --- |");
    for planned in &runs {
        let path = Path::new(out).join(format!("{}.log", planned.label));
        let Some(key) = cell(&planned.label).filter(|_| path.exists()) else { continue };
        let Some(exit) = reports::leaving(&reports::read(&path)?) else {
            println!("| {} | none | | |", planned.label);
            continue;
        };
        let rule = exit.exit() == Exit::Rule;
        println!(
            "| {} | {} | {:.2} | {} |",
            planned.label,
            exit.update,
            exit.hidden_loss,
            if rule { "rule" } else { "rote" }
        );
        cells.insert(key, [f64::from(u8::from(rule)), exit.hidden_loss, exit.update as f64 / 1000.0]);
    }
    for (reading, name) in READINGS.iter().enumerate() {
        println!("{name}, with A's level less with B's:");
        for (factor, factor_name) in FACTORS.iter().enumerate() {
            let blocks = differences(&cells, factor, reading);
            let all: Vec<f64> = blocks.values().flatten().copied().collect();
            if all.is_empty() {
                continue;
            }
            let by_block: Vec<f64> = blocks.values().map(|values| mean(values)).collect();
            let shown: Vec<String> = by_block.iter().map(|value| format!("{value:+.2}")).collect();
            println!(
                "  {factor_name}: {:+.3} over {} pairs, chance {:.4}; by block {}, chance {:.4}",
                mean(&all),
                all.len(),
                sign_flips(&all),
                shown.join(" "),
                sign_flips(&by_block)
            );
        }
    }
    for (factor, name) in FACTORS.iter().enumerate() {
        let follows = cells.iter().filter(|((_, levels), readings)| levels[factor] == (readings[0] == 0.0)).count();
        println!("the road is that of the seed of the {name} in {follows} of {} runs", cells.len());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A road that the halves decide alone, and times that add up of the first weights and the batches.
    #[test]
    fn the_effects_are_those_put_in() {
        let mut cells = Cells::new();
        for block in ["b1", "b2"] {
            for code in 0..8 {
                let levels = [0, 1, 2].map(|factor| code >> factor & 1 == 1);
                let value = |factor: usize| f64::from(u8::from(!levels[factor]));
                cells.insert((block, levels), [value(1), 7.0, 3.0 * value(0) - 2.0 * value(2)]);
            }
        }
        let effect = |factor: usize, reading: usize| {
            let all: Vec<f64> = differences(&cells, factor, reading).into_values().flatten().collect();
            assert_eq!(all.len(), 8);
            mean(&all)
        };
        assert_eq!([effect(0, 0), effect(1, 0), effect(2, 0)], [0.0, 1.0, 0.0]);
        assert_eq!([effect(0, 2), effect(1, 2), effect(2, 2)], [3.0, 0.0, -2.0]);
        assert_eq!(cell("b1-ABA"), Some(("b1", [false, true, false])));
        assert_eq!((cell("b1-ABC"), cell("b1-AB"), cell("AAA")), (None, None, None));
    }
}
