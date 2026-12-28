//! Verify every per-hop count before pooling seeds. Give the baseline one row,
//! since v6 has only one pass and both training budgets coincide.
use super::{BUDGETS, Path, TEST_QUESTIONS, UPDATES, Variant, budget, fs};

type Counts = [usize; 10];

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

pub fn compare(root: &Path, cohort: [u64; 3]) {
    let budgets = cohort.map(budget);
    let limits = budgets.map(|limit| limit.matched);
    let extended = budgets.map(|limit| limit.extended);
    let mut complete = 0;
    let columns = cohort.map(|seed| format!("seed{seed}")).join(",");
    println!("model,stage,passes,seeds,accuracy,{columns},hop1,hop2,hop3,hop4,hop5,hop6,hop7,hop8,hop9,hop10");
    for index in 0..=7 {
        let name = if index == 7 { "v6-long" } else { Variant::from_index(index).name() };
        let runs = cohort.map(|seed| {
            let path = root.join(format!("{name}-seed-{seed}/scores.csv"));
            if !path.exists() {
                return None;
            }
            let rows = read(&fs::read_to_string(path).unwrap(), name, seed, limits[(seed - cohort[0]) as usize]);
            complete += 1;
            Some(rows)
        });
        let Some(first) = runs.iter().flatten().next() else { continue };
        let seeds = runs.iter().flatten().count();
        for condition in 0..first.len() {
            let stage = if index == 7 {
                "extended"
            } else if index == 0 {
                "both"
            } else if condition < BUDGETS.len() {
                "matched"
            } else {
                "final"
            };
            let passes = BUDGETS[condition % BUDGETS.len()];
            let mut pooled = [0; 10];
            let mut cells = Vec::new();
            for run in &runs {
                if let Some(rows) = run {
                    let row = rows[condition];
                    for (total, count) in pooled.iter_mut().zip(row) {
                        *total += count;
                    }
                    cells.push(format!("{:.4}", 100.0 * row.iter().sum::<usize>() as f64 / TEST_QUESTIONS as f64));
                } else {
                    cells.push(String::new());
                }
            }
            let percent = 100.0 / (seeds * TEST_QUESTIONS) as f64;
            let accuracy = pooled.iter().sum::<usize>() as f64 * percent;
            cells.extend(pooled.iter().map(|&count| format!("{:.4}", count as f64 * percent * 10.0)));
            println!("{name},{stage},{passes},{seeds},{accuracy:.4},{}", cells.join(","));
        }
    }
    eprintln!("Verified {complete} runs. Matched updates {limits:?}. Extended baseline updates {extended:?}");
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
