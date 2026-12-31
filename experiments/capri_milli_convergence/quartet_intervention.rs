//! Frozen FP32 interventions. See tracks/quartet-intervention.md for predictions and comparisons.
#[allow(dead_code)]
#[path = "../capri_milli_mixed/src/why/composition/split.rs"]
mod composition;
#[allow(dead_code)]
#[path = "../capri_milli_mixed/src/data.rs"]
mod data;
#[allow(dead_code)]
#[path = "../capri_milli_mixed/src/model.rs"]
mod model;
mod quartet_corrections;
#[allow(dead_code)]
#[path = "../capri_milli_bases/src/model.rs"]
mod reference;
mod split {
    pub use crate::model::P as MODULUS;
}

use composition::{Names, Split};
use quartet_corrections::{Condition, conditions, quotients};
use reference::{Earlier, Memory, Model, PARAMETERS, Program, WIDTH, product};
use split::MODULUS;
use std::{fs, path::Path};

type Result<Value> = std::result::Result<Value, Box<dyn std::error::Error>>;
const SAMPLE: usize = 16384;
const GROUPS: [&str; 2] = ["ordinary", "division"];

#[derive(Clone, Copy)]
struct Example {
    group: usize,
    shift: usize,
    candidates: [usize; 4],
}

fn candidates(names: &Names, quotient: usize, shift: usize) -> [usize; 4] {
    [1, 96, 22, 75].map(|factor| (names[quotient * factor % MODULUS] + shift) % MODULUS)
}

fn examples(seed: u64, names: &Names) -> Result<Vec<Vec<Vec<Example>>>> {
    let split = Split::new(seed, names)?;
    let inverse = data::inverses();
    let mut batches = vec![vec![Vec::new(); MODULUS]; MODULUS];
    for group in 0..GROUPS.len() {
        for row in &split.groups[group + 1][..SAMPLE] {
            let [numerator, denominator, shift, answer] = row.map(|value| value as usize);
            let quotient = numerator * inverse[denominator] as usize % MODULUS;
            let candidates = candidates(names, quotient, shift);
            if quotient == 0 || candidates[0] != answer {
                return Err("inconsistent composition example".into());
            }
            batches[numerator][denominator].push(Example {
                group,
                shift,
                candidates,
            });
        }
    }
    Ok(batches)
}

#[derive(Clone, Copy, Default)]
struct Counts {
    // Correct, opposite, other pair, or outside the quartet.
    winners: [usize; 4],
    initially_correct: [usize; 4],
    pairs: usize,
    quartets: usize,
}

impl Counts {
    fn observe(
        &mut self,
        scores: &[f32; MODULUS],
        candidates: [usize; 4],
        clean: Option<bool>,
    ) -> bool {
        let [answer, opposite, neighbor, other] = candidates;
        let mut winner = 0;
        let mut outside = f32::NEG_INFINITY;
        for (index, &score) in scores.iter().enumerate() {
            assert!(score.is_finite());
            if score > scores[winner] {
                winner = index;
            }
            if !candidates.contains(&index) {
                outside = outside.max(score);
            }
        }
        let category = match candidates.iter().position(|&class| class == winner) {
            Some(0) => 0,
            Some(1) => 1,
            Some(_) => 2,
            None => 3,
        };
        let pair = scores[answer].min(scores[opposite]);
        self.pairs += usize::from(pair > outside.max(scores[neighbor]).max(scores[other]));
        self.quartets += usize::from(pair.min(scores[neighbor]).min(scores[other]) > outside);
        self.winners[category] += 1;
        self.initially_correct[category] += usize::from(clean.unwrap_or(category == 0));
        category == 0
    }

    fn add(&mut self, other: Self) {
        for index in 0..4 {
            self.winners[index] += other.winners[index];
            self.initially_correct[index] += other.initially_correct[index];
        }
        self.pairs += other.pairs;
        self.quartets += other.quartets;
    }
}

type Totals = Vec<[Counts; GROUPS.len()]>;

fn replay(
    model: &Model,
    first: &Memory,
    edits: &[Condition],
    batches: &[Vec<Vec<Example>>],
    start: usize,
    stride: usize,
) -> Totals {
    let mut totals = vec![[Counts::default(); GROUPS.len()]; edits.len()];
    for numerator in (start..MODULUS).step_by(stride) {
        let quotients = quotients(numerator);
        let mut correct = Vec::new();
        for (index, edit) in edits.iter().enumerate() {
            let [first_source, second_source] = edit.sources(numerator);
            let second = edit.denominator(model, first, second_source, &quotients);
            let mut position = 0;
            for (denominator, examples) in batches[numerator].iter().enumerate().skip(1) {
                if examples.is_empty() {
                    continue;
                }
                let earlier = [
                    Earlier {
                        memory: first,
                        row: first_source,
                    },
                    Earlier {
                        memory: &second,
                        row: denominator - 1,
                    },
                ];
                let mut rows = model.look_up(examples.iter().map(|example| example.shift));
                model.advance(&mut rows, &earlier, |_, _| ());
                for (row, example) in rows.chunks_exact(WIDTH).zip(examples) {
                    let scores = std::array::from_fn(|class| {
                        product(row, &model.table[class * WIDTH..(class + 1) * WIDTH])
                    });
                    let clean = (index != 0).then(|| correct[position]);
                    let right =
                        totals[index][example.group].observe(&scores, example.candidates, clean);
                    if index == 0 {
                        correct.push(right);
                    }
                    position += 1;
                }
            }
            assert_eq!(position, correct.len());
        }
    }
    totals
}

fn measure(
    directory: &Path,
    seed: u64,
    task: &str,
    step: usize,
    threads: usize,
    swaps: bool,
) -> Result<()> {
    let names = composition::naming(seed, task)?;
    let settings = fs::read_to_string(directory.join("settings.txt"))?;
    if !settings.starts_with(&format!("composition 1\nseed {seed}\ntask {task}\n"))
        || !settings.contains(&format!("names {names:?}\n"))
    {
        return Err("seed or task does not match the checkpoint".into());
    }
    let bytes = fs::read(directory.join(format!("weights-{step}.f32")))?;
    if bytes.len() != PARAMETERS * 4 {
        return Err("unexpected checkpoint size".into());
    }
    let weights: Vec<_> = bytes
        .chunks_exact(4)
        .map(|part| f32::from_le_bytes(part.try_into().unwrap()))
        .collect();
    let model = Model::new(&weights, Program::Mixed);
    let first = model.advance(&mut model.look_up(0..MODULUS), &[], |_, _| ());
    let edits = if swaps {
        quartet_corrections::swaps()
    } else {
        conditions(&model, &first)
    };
    let batches = examples(seed, &names)?;
    let mut totals = vec![[Counts::default(); GROUPS.len()]; edits.len()];
    std::thread::scope(|scope| {
        let run = |start| replay(&model, &first, &edits, &batches, start, threads);
        let handles: Vec<_> = (1..=threads)
            .map(|start| scope.spawn(move || run(start)))
            .collect();
        for handle in handles {
            for (target, source) in totals
                .iter_mut()
                .flatten()
                .zip(handle.join().unwrap().into_iter().flatten())
            {
                target.add(source);
            }
        }
    });
    for (groups, edit) in totals.iter().zip(&edits) {
        for (index, counts) in groups.iter().enumerate() {
            let label = GROUPS[index];
            let total = counts.winners.iter().sum::<usize>();
            assert_eq!(total, SAMPLE);
            assert_eq!(
                counts.initially_correct.iter().sum::<usize>(),
                totals[0][index].winners[0]
            );
            print!(
                "{seed}\t{task}\t{step}\t{label}\t{}\t{}\t{total}",
                edit.component, edit.permutation
            );
            for value in counts.winners.into_iter().chain(counts.initially_correct) {
                print!("\t{value}");
            }
            println!("\t{}\t{}", counts.pairs, counts.quartets);
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    let swaps = arguments
        .first()
        .is_some_and(|argument| argument == "--swaps");
    let [directory, seed, task, threads, steps @ ..] = &arguments[usize::from(swaps)..] else {
        return Err("expected a run directory, seed, task, thread count and update numbers".into());
    };
    let threads = threads.parse()?;
    if !(1..MODULUS).contains(&threads) || steps.is_empty() {
        return Err("expected 1 to 96 threads and at least one checkpoint".into());
    }
    println!(concat!(
        "seed\ttask\tstep\tgroup\tcomponent\tpermutation\ttotal\tcorrect\topposite\tother_pair\toutside",
        "\tstayed_correct\tcorrect_to_opposite\tcorrect_to_other_pair\tcorrect_to_outside\texact_pair\texact_quartet"
    ));
    for step in steps {
        measure(
            Path::new(directory),
            seed.parse()?,
            task,
            step.parse()?,
            threads,
            swaps,
        )?;
    }
    Ok(())
}

#[test]
fn follow_the_same_example_through_strict_rankings_and_errors() {
    let mut names = std::array::from_fn(|index| index);
    names.swap(1, 5);
    let labels = candidates(&names, 1, 96);
    assert_eq!(labels, [4, 95, 21, 74]);
    let mut scores = [0.0; MODULUS];
    let mut counts = Counts::default();
    for (class, score) in [(4, 5.0), (95, 4.0), (21, 2.0), (74, 1.0)] {
        scores[class] = score;
    }
    assert!(counts.observe(&scores, labels, None));
    scores[95] = 6.0;
    assert!(!counts.observe(&scores, labels, Some(true)));
    scores[74] = 7.0;
    scores[0] = 2.0;
    assert!(!counts.observe(&scores, labels, Some(true)));
    scores[0] = 8.0;
    assert!(!counts.observe(&scores, labels, Some(false)));
    assert_eq!(counts.winners, [1, 1, 1, 1]);
    assert_eq!(counts.initially_correct, [1, 1, 1, 0]);
    assert_eq!((counts.pairs, counts.quartets), (2, 2));
}
