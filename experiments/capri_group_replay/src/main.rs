use capri_group_replay::{policy, replay};
#[cfg(test)]
mod tests;

use policy::{GROUP_SIZE, Group, Policy, Separate, Shared, Stream, Task};
use replay::{Advantage, Batch, COLUMNS, Measurements, Row, Score, Setting};
use std::fs::{File, create_dir_all};
use std::io::{BufWriter, Result, Write};
use std::ops::Range;
use std::path::PathBuf;

const SEEDS: Range<u64> = 0..1024;
const CONFIRMATION: Range<u64> = 1024..5120;
const ROUNDS: usize = 64;
const GROUP_COUNT: usize = 4_usize.pow(GROUP_SIZE as u32);

fn train(task: Task, mut policy: impl Policy, seed: u64, setting: Setting, score: Score) -> Row {
    let mut stream = Stream(seed);
    let mut measurements = Measurements::default();
    let mut sampling = policy.logits();
    for _ in 0..ROUNDS {
        let group = stream.draw(task, &sampling);
        let batch = Batch::new(task, group, setting.advantage);
        let current = batch.replay(&mut policy, &sampling, setting, score);
        measurements.observe(task, &sampling, &current);
        sampling = current;
    }
    measurements.finish(ROUNDS)
}

fn decode(encoded: usize) -> Group {
    std::array::from_fn(|position| 4 + ((encoded >> (2 * position)) & 3))
}

fn enumerate(setting: Setting, score: Score) -> Row {
    let mut totals = [0.0; COLUMNS.len()];
    let sampling = Separate::default().logits();
    for encoded in 0..GROUP_COUNT {
        let batch = Batch::new(Task::Separate, decode(encoded), setting.advantage);
        let current = batch.replay(&mut Separate::default(), &sampling, setting, score);
        let mut measurements = Measurements::default();
        measurements.observe(Task::Separate, &sampling, &current);
        for (total, value) in totals.iter_mut().zip(measurements.finish(1)) {
            *total += value;
        }
    }
    totals.map(|total| total / GROUP_COUNT as f64)
}

fn write_row(output: &mut impl Write, label: &str, values: Row) -> Result<()> {
    write!(output, "{label}")?;
    for value in values {
        write!(output, ",{value:.14e}")?;
    }
    writeln!(output)
}

fn main() -> Result<()> {
    let mut arguments = std::env::args_os().skip(1);
    let directory = PathBuf::from(arguments.next().expect("supply a run directory"));
    let confirmation = match arguments.next() {
        None => false,
        Some(flag) if flag == "--confirmation" && arguments.next().is_none() => true,
        _ => panic!("expected a run directory and optionally --confirmation"),
    };
    create_dir_all(&directory)?;
    let mut summary = BufWriter::new(File::create(directory.join("summary.csv"))?);
    let mut seeds = BufWriter::new(File::create(directory.join("seeds.csv"))?);
    let header = "task,advantage,passes,rate";
    writeln!(summary, "{header},statistic,{}", COLUMNS.join(","))?;
    writeln!(seeds, "{header},score,seed,{}", COLUMNS.join(","))?;
    for advantage in [Advantage::LeaveOneOut, Advantage::Standardized] {
        if confirmation {
            let setting = Setting {
                advantage,
                passes: 8,
                rate: 1.0,
            };
            compare(
                Task::Shared,
                setting,
                CONFIRMATION,
                &mut summary,
                &mut seeds,
            )?;
            eprintln!("Completed {advantage:?} confirmation");
            continue;
        }
        for passes in [1, 2, 4, 8] {
            for rate in [1.0, 1.0 / passes as f64]
                .into_iter()
                .take(if passes == 1 { 1 } else { 2 })
            {
                let setting = Setting {
                    advantage,
                    passes,
                    rate,
                };
                for score in [Score::Reinforce, Score::Capri] {
                    let label = format!("Exhaustive,{advantage:?},{passes},{rate},{score:?}");
                    write_row(&mut summary, &label, enumerate(setting, score))?;
                }
                for task in [Task::Separate, Task::Shared] {
                    compare(task, setting, SEEDS, &mut summary, &mut seeds)?;
                }
                summary.flush()?;
                eprintln!("Completed {advantage:?}, {passes} passes at {rate}");
            }
        }
    }
    summary.flush()?;
    seeds.flush()
}

fn average(rows: &[Row]) -> Row {
    std::array::from_fn(|column| {
        rows.iter().map(|row| row[column]).sum::<f64>() / rows.len() as f64
    })
}

fn compare(
    task: Task,
    setting: Setting,
    seed_range: Range<u64>,
    summary: &mut impl Write,
    seeds: &mut impl Write,
) -> Result<()> {
    let label = format!(
        "{task:?},{:?},{},{}",
        setting.advantage, setting.passes, setting.rate
    );
    let mut run = |score| -> Result<Vec<Row>> {
        let mut rows = Vec::new();
        for seed in seed_range.clone() {
            let values = match task {
                Task::Separate => train(task, Separate::default(), seed, setting, score),
                Task::Shared | Task::Answer(_) | Task::Suffix(_) => {
                    train(task, Shared::new(seed), seed, setting, score)
                }
            };
            write_row(seeds, &format!("{label},{score:?},{seed}"), values)?;
            rows.push(values);
        }
        Ok(rows)
    };
    let baseline = run(Score::Reinforce)?;
    write_row(summary, &format!("{label},Reinforce"), average(&baseline))?;
    let scores: &[Score] = if matches!(task, Task::Shared) && setting.passes == 8 {
        &[Score::Capri, Score::CenterNegative, Score::CenterPositive]
    } else {
        &[Score::Capri]
    };
    let mut capri = Vec::new();
    for &score in scores {
        let rows = run(score)?;
        if setting.passes == 1 {
            assert_eq!(baseline, rows);
        }
        let method = format!("{label},{score:?}");
        write_row(summary, &method, average(&rows))?;
        paired(summary, &method, &rows, &baseline)?;
        match score {
            Score::Capri => capri = rows,
            Score::CenterNegative => {
                paired(summary, &format!("{method}AgainstCapri"), &rows, &capri)?
            }
            _ => {}
        }
    }
    Ok(())
}

fn paired(summary: &mut impl Write, method: &str, rows: &[Row], baseline: &[Row]) -> Result<()> {
    assert_eq!(rows.len(), baseline.len());
    let differences: Vec<Row> = rows
        .iter()
        .zip(baseline)
        .map(|(current, original)| std::array::from_fn(|column| current[column] - original[column]))
        .collect();
    let difference = average(&differences);
    let count = rows.len() as f64;
    let error = std::array::from_fn(|column| {
        let squares: f64 = differences
            .iter()
            .map(|row| (row[column] - difference[column]).powi(2))
            .sum();
        (squares / (count * (count - 1.0))).sqrt()
    });
    write_row(summary, &format!("{method}Difference"), difference)?;
    write_row(summary, &format!("{method}PairedStandardError"), error)
}
