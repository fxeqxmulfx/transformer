//! Paired AdamW search for Capri-Milli v5 at the same stopping point as the original cohort.
//! Build the release trainer first. Run this example from the crate directory.
//! Pass `--completed-only` to summarize an interrupted search without starting any training.
use std::fs::{self, File};
use std::path::Path;
use std::process::{Command, Stdio};

const DEFAULT: (&str, &str) = ("0.01", "0.01");
const VALUES: [&str; 4] = ["0.1", "0.01", "0.001", "0.0001"];
const SEEDS: [u32; 3] = [100, 101, 102];

struct ResultRow {
    hidden: f64,
    held: f64,
    late: f64,
    first: Option<usize>,
}

fn accuracy(fields: &[&str], name: &str) -> f64 {
    let index = fields.iter().position(|&field| field == name).expect("missing evaluation set");
    assert_eq!(fields[index + 2], "acc");
    let share: f64 = fields[index + 3].parse().unwrap();
    assert!((0.0..=1.0).contains(&share));
    100.0 * share
}

fn measure(log: &str, rate: &str, decay: &str, seed: u32) -> ResultRow {
    let mut lines = log.lines();
    let model = lines.next().unwrap();
    assert!(model.starts_with("# Capri-Milli v5: "));
    assert!(
        model.contains("width: 128, heads: 4, ffn: 128, layers: 4, tokens: 97, positions: 3, activation: BoundedSilu")
    );
    assert!(model.ends_with(&format!("405664 weights, seed {seed}, rate {rate}, decay {decay}")));
    assert!(lines.next().unwrap().ends_with(
        "451632 triples in each half, 500 pairs (a / b, c) hidden, 2048 windows an update, a schedule of 441047 updates"
    ));
    let mut late = 0.0;
    let mut first = None;
    for update in (250..=160000).step_by(250) {
        let fields: Vec<_> = lines.next().expect("missing report").split_whitespace().collect();
        assert_eq!(fields[0].parse::<usize>().unwrap(), update);
        assert_eq!(fields[1], "train");
        let hidden = accuracy(&fields, "pairs");
        if update > 120000 {
            late += hidden;
        }
        if hidden >= 90.0 && first.is_none() {
            first = Some(update);
        }
    }
    let fields: Vec<_> = lines.next().expect("missing final evaluation").split_whitespace().collect();
    assert_eq!(fields[0], "final");
    assert!(lines.next().is_none());
    ResultRow { hidden: accuracy(&fields, "pairs"), held: accuracy(&fields, "held-out"), late: late / 160.0, first }
}

fn run(rate: &str, decay: &str, seed: u32, completed_only: bool) -> Option<ResultRow> {
    let evaluate = |path: &str| measure(&fs::read_to_string(path).unwrap(), rate, decay, seed);
    let cohort = format!("runs/cohort/s{seed}/train.log");
    if (rate, decay) == DEFAULT && Path::new(&cohort).is_file() {
        return Some(evaluate(&cohort));
    }
    let directory = "runs/optimizer/grid";
    let path = format!("{directory}/rate-{rate}-decay-{decay}-seed-{seed}.log");
    if Path::new(&path).is_file() {
        return Some(evaluate(&path));
    }
    if completed_only {
        return None;
    }
    fs::create_dir_all(directory).unwrap();
    let temporary = format!("{path}.partial");
    eprintln!("training {path}");
    let status = Command::new("target/release/capri-milli-v5")
        .args(["train", "--seed", &seed.to_string(), "--rate", rate, "--decay", decay, "--stop-at", "160000"])
        .stdout(Stdio::from(File::create(&temporary).unwrap()))
        .status()
        .unwrap();
    assert!(status.success(), "{temporary}: trainer failed");
    let result = evaluate(&temporary);
    fs::rename(&temporary, &path).unwrap();
    Some(result)
}

fn main() {
    let arguments = std::env::args().skip(1).collect::<Vec<_>>();
    let completed_only = match arguments.as_slice() {
        [] => false,
        [flag] if flag == "--completed-only" => true,
        _ => {
            eprintln!("usage: optimizer [--completed-only]");
            std::process::exit(2);
        }
    };
    println!("rate decay seed hidden(%) held-out(%) last-40000-sample(%) first-90%");
    for rate in VALUES {
        for decay in VALUES {
            let mut rows = Vec::new();
            for seed in SEEDS {
                let Some(row) = run(rate, decay, seed, completed_only) else { continue };
                let first = row.first.map_or("never".to_string(), |update| update.to_string());
                println!("{rate} {decay} {seed} {:.2} {:.2} {:.2} {first}", row.hidden, row.held, row.late);
                rows.push(row);
            }
            if rows.len() != SEEDS.len() {
                continue;
            }
            let average = |field: fn(&ResultRow) -> f64| rows.iter().map(field).sum::<f64>() / rows.len() as f64;
            let successes = rows.iter().filter(|row| row.hidden >= 90.0).count();
            println!(
                "{rate} {decay} mean {:.3} {:.3} {:.3} successes {successes}/{}",
                average(|row| row.hidden),
                average(|row| row.held),
                average(|row| row.late),
                rows.len()
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fmt::Write;

    fn log() -> String {
        let mut log = String::from(
            "# Capri-Milli v5: Shape { width: 128, heads: 4, ffn: 128, layers: 4, tokens: 97, positions: 3, activation: BoundedSilu }, 405664 weights, seed 100, rate 0.001, decay 0.1\n\
            (a / b + c) mod 97: 451632 triples in each half, 500 pairs (a / b, c) hidden, 2048 windows an update, a schedule of 441047 updates\n",
        );
        for update in (250..=160000).step_by(250) {
            let hidden = if update <= 120000 { "0.1250" } else { "1.0000" };
            writeln!(log, "{update} train 1.0 seen 1.0 acc 0.5 held-out 1.0 acc 0.5 pairs 1.0 acc {hidden} 1.0 s")
                .unwrap();
        }
        log.push_str("final seen 1.0 acc 1.0 held-out 1.0 acc 0.75 pairs 1.0 acc 0.25\n");
        log
    }

    #[test]
    fn threshold_and_tail_use_samples_but_endpoint_uses_whole_sets() {
        let row = measure(&log(), "0.001", "0.1", 100);
        assert_eq!((row.first, row.late, row.hidden, row.held), (Some(120250), 100.0, 25.0, 75.0));
    }

    #[test]
    #[should_panic]
    fn rejects_another_seed() {
        measure(&log(), "0.001", "0.1", 101);
    }

    #[test]
    #[should_panic(expected = "missing final evaluation")]
    fn rejects_an_unfinished_log() {
        measure(log().split_once("final").unwrap().0, "0.001", "0.1", 100);
    }
}
