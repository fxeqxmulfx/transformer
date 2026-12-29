//! Verify every per-hop count before pooling seeds. Give the baseline one row,
//! since v6 has only one pass and both training budgets coincide.
use super::{BUDGETS, Path, TEST_QUESTIONS, UPDATES, Variant, budget, fs};

pub(super) type Counts = [usize; 10];

pub fn original_models() -> [&'static str; 8] {
    std::array::from_fn(|index| if index == 7 { "v6-long" } else { Variant::from_index(index).name() })
}

pub(super) fn load(root: &Path, name: &str, seed: u64, matched: usize) -> Option<Vec<Counts>> {
    let path = root.join(format!("{name}-seed-{seed}/scores.csv"));
    if !path.try_exists().unwrap() {
        return None;
    }
    Some(read(&fs::read_to_string(path).unwrap(), name, seed, matched))
}

fn read(text: &str, name: &str, seed: u64, matched: usize) -> Vec<Counts> {
    let mut lines = text.lines();
    let header = lines.next().unwrap();
    assert_eq!(
        header,
        "model,seed,stage,update,passes,correct,questions,hop1,hop2,hop3,hop4,hop5,hop6,hop7,hop8,hop9,hop10"
    );
    let mut counts = Vec::new();
    for stage in ["matched", "final"] {
        for passes in BUDGETS {
            if name.starts_with("v6") && (stage == "matched" || passes != 1) {
                continue;
            }
            let line = lines.next().expect("missing test condition");
            let mut fields = line.split(',');
            assert_eq!(fields.next().unwrap(), name);
            assert_eq!(fields.next().unwrap().parse::<u64>().unwrap(), seed);
            assert_eq!(fields.next().unwrap(), stage);
            let mut numbers = fields.map(|field| field.parse::<usize>().unwrap());
            let expected = if name == "v6-long" {
                budget(seed).extended
            } else if stage == "matched" {
                matched
            } else {
                UPDATES
            };
            assert_eq!(numbers.next(), Some(expected));
            assert_eq!(numbers.next(), Some(passes));
            let correct = numbers.next().unwrap();
            assert_eq!(numbers.next(), Some(TEST_QUESTIONS));
            let row: Counts = std::array::from_fn(|_| numbers.next().unwrap());
            assert!(numbers.next().is_none());
            assert!(row.iter().all(|&count| count <= TEST_QUESTIONS / 10));
            assert_eq!(row.iter().sum::<usize>(), correct);
            counts.push(row);
        }
    }
    assert!(lines.next().is_none());
    counts
}

pub(super) fn header<const SEEDS: usize>(cohort: [u64; SEEDS]) {
    let columns = cohort.map(|seed| format!("seed{seed}")).join(",");
    println!("model,stage,passes,seeds,accuracy,{columns},hop1,hop2,hop3,hop4,hop5,hop6,hop7,hop8,hop9,hop10");
}

pub(super) fn summarize(name: &str, stage: &str, passes: usize, rows: impl Iterator<Item = Option<Counts>>) {
    let mut pooled = [0; 10];
    let mut cells = Vec::new();
    let mut seeds = 0;
    for row in rows {
        if let Some(row) = row {
            seeds += 1;
            for (total, count) in pooled.iter_mut().zip(row) {
                *total += count;
            }
            cells.push(format!("{:.4}", 100.0 * row.iter().sum::<usize>() as f64 / TEST_QUESTIONS as f64));
        } else {
            cells.push(String::new());
        }
    }
    assert!(seeds > 0);
    let percent = 100.0 / (seeds * TEST_QUESTIONS) as f64;
    let accuracy = pooled.iter().sum::<usize>() as f64 * percent;
    cells.extend(pooled.iter().map(|&count| format!("{:.4}", count as f64 * percent * 10.0)));
    println!("{name},{stage},{passes},{seeds},{accuracy:.4},{}", cells.join(","));
}

pub fn compare<const SEEDS: usize>(root: &Path, cohort: [u64; SEEDS], models: &[&str]) {
    let budgets = cohort.map(budget);
    let limits = budgets.map(|limit| limit.matched);
    let extended = budgets.map(|limit| limit.extended);
    let mut complete = 0;
    header(cohort);
    for &name in models {
        let runs: [_; SEEDS] = std::array::from_fn(|index| load(root, name, cohort[index], limits[index]));
        let Some(first) = runs.iter().flatten().next() else { continue };
        let seeds = runs.iter().flatten().count();
        complete += seeds;
        for condition in 0..first.len() {
            let stage = if name == "v6-long" {
                "extended"
            } else if name == "v6" {
                "both"
            } else if condition < BUDGETS.len() {
                "matched"
            } else {
                "final"
            };
            let passes = BUDGETS[condition % BUDGETS.len()];
            summarize(name, stage, passes, runs.iter().map(|run| run.as_ref().map(|rows| rows[condition])));
        }
    }
    eprintln!("Verified {complete} runs. Matched updates {limits:?}. Extended baseline updates {extended:?}");
}

/// Keep only complete seed blocks, so changing the pair never changes the sample.
pub fn explore(root: &Path) {
    let mut blocks = Vec::new();
    let mut names = original_models().to_vec();
    let controller = Variant::UnnormalizedController.name();
    if (100..=105).all(|seed| root.join(format!("{controller}-seed-{seed}/scores.csv")).is_file()) {
        names.push(controller);
    }
    for seed in 100..=105 {
        let matched = budget(seed).matched;
        let Some(models) = names
            .iter()
            .map(|&name| load(root, name, seed, matched).map(|rows| format!(r#""{name}":{rows:?}"#)))
            .collect::<Option<Vec<_>>>()
        else {
            continue;
        };
        blocks.push(format!(r#""{seed}":{{{}}}"#, models.join(",")));
    }
    assert!(!blocks.is_empty(), "finish all models including the long v6 baseline for at least one seed");
    let page = include_str!("accuracy.html")
        .replace("{{scores}}", &blocks.join(","))
        .replace("{{passes}}", &format!("{BUDGETS:?}"))
        .replace("{{questions}}", &TEST_QUESTIONS.to_string());
    super::replace(&root.join("lookup-accuracy.html"), page.as_bytes());
    eprintln!("Wrote lookup-accuracy.html for {} complete seeds.", blocks.len());
}

#[test]
fn feedback_score_lines_round_trip_in_checkpoint_order() {
    let mut data = String::from(super::SCORE_HEADER);
    let mut expected = Vec::new();
    for (stage, update) in [("matched", 10_124), ("final", UPDATES)] {
        for passes in BUDGETS {
            let row = std::array::from_fn(|index| (update / 100) + passes + index);
            data.push_str(&super::score_line("v7-B3", 100, stage, update, passes, row));
            expected.push(row);
        }
    }
    assert_eq!(read(&data, "v7-B3", 100, 10_124), expected);
}

#[test]
fn accepts_a_consistent_baseline() {
    let data = "model,seed,stage,update,passes,correct,questions,hop1,hop2,hop3,hop4,hop5,hop6,hop7,hop8,hop9,hop10\nv6,101,final,30000,1,40960,40960,4096,4096,4096,4096,4096,4096,4096,4096,4096,4096\n";
    assert_eq!(read(data, "v6", 101, 0), vec![[4096; 10]]);
}

#[test]
#[should_panic]
fn rejects_inconsistent_totals() {
    let data = "model,seed,stage,update,passes,correct,questions,hop1,hop2,hop3,hop4,hop5,hop6,hop7,hop8,hop9,hop10\nv6,101,final,30000,1,0,40960,4096,4096,4096,4096,4096,4096,4096,4096,4096,4096\n";
    read(data, "v6", 101, 0);
}
