use super::{ROUNDS, SCORES};
use capri_group_replay::replay::{COLUMNS, Row, Setting};
use std::fs::{File, create_dir_all};
use std::io::{BufWriter, Result, Write};
use std::path::PathBuf;

pub(super) const METRICS: usize = COLUMNS.len() + 9;
type Values = [f64; METRICS];

#[derive(PartialEq)]
pub struct Results(pub(super) Values);

pub(super) fn columns() -> String {
    format!(
        "{},minimum_reward,any_failure,failure_fraction,informative_fraction,no_recent_success,ever_informative,first_reward,first_viable_divergence,first_dead_divergence",
        COLUMNS.join(",")
    )
}

impl Results {
    pub fn new<const COUNT: usize>(
        rows: [Row; COUNT],
        informative: usize,
        recent_success: [bool; COUNT],
        first_move: Option<Row>,
    ) -> Self {
        let mut values = [0.0; METRICS];
        for row in rows {
            for (total, value) in values.iter_mut().zip(row) {
                *total += value / COUNT as f64;
            }
        }
        let minimum = rows.iter().map(|row| row[0]).fold(1.0, f64::min);
        let initial = first_move.unwrap_or_default();
        values[COLUMNS.len()..].copy_from_slice(&[
            minimum,
            f64::from(minimum < 0.5),
            rows.iter().filter(|row| row[0] < 0.5).count() as f64 / COUNT as f64,
            informative as f64 / (COUNT * ROUNDS) as f64,
            recent_success.iter().filter(|&&success| !success).count() as f64 / COUNT as f64,
            f64::from(first_move.is_some()),
            initial[1],
            initial[3],
            initial[4],
        ]);
        Self(values)
    }
}

pub struct Report {
    seeds: BufWriter<File>,
    summary: BufWriter<File>,
}

pub(super) fn write_row(output: &mut impl Write, label: &str, values: &[f64]) -> Result<()> {
    write!(output, "{label}")?;
    for value in values {
        write!(output, ",{value:.14e}")?;
    }
    writeln!(output)
}

pub(super) fn mean<const COUNT: usize>(rows: &[[f64; COUNT]]) -> [f64; COUNT] {
    std::array::from_fn(|column| {
        rows.iter().map(|row| row[column]).sum::<f64>() / rows.len() as f64
    })
}

pub(super) fn paired<const COUNT: usize>(
    rows: &[[f64; COUNT]],
    baseline: &[[f64; COUNT]],
) -> ([f64; COUNT], [f64; COUNT]) {
    assert_eq!(rows.len(), baseline.len());
    let differences: Vec<[f64; COUNT]> = rows
        .iter()
        .zip(baseline)
        .map(|(row, reference)| std::array::from_fn(|column| row[column] - reference[column]))
        .collect();
    let average = mean(&differences);
    let count = differences.len() as f64;
    let error = std::array::from_fn(|column| {
        let squares: f64 = differences
            .iter()
            .map(|row| (row[column] - average[column]).powi(2))
            .sum();
        (squares / (count * (count - 1.0))).sqrt()
    });
    (average, error)
}

impl Report {
    pub fn open(directory: PathBuf) -> Result<Self> {
        create_dir_all(&directory)?;
        let mut seeds = BufWriter::new(File::create(directory.join("seeds.csv"))?);
        let mut summary = BufWriter::new(File::create(directory.join("summary.csv"))?);
        let columns = columns();
        writeln!(seeds, "prompts,advantage,passes,rate,score,seed,{columns}")?;
        writeln!(summary, "prompts,advantage,passes,rate,statistic,{columns}")?;
        Ok(Self { seeds, summary })
    }

    pub fn record(
        &mut self,
        prompts: usize,
        setting: Setting,
        pairs: &[(u64, [Results; 4])],
    ) -> Result<()> {
        let label = format!(
            "{prompts},{:?},{},{}",
            setting.advantage, setting.passes, setting.rate
        );
        let mut series = Vec::new();
        for (index, score) in SCORES.iter().enumerate() {
            let method = format!("{label},{score:?}");
            let mut values = Vec::new();
            for (seed, rows) in pairs {
                write_row(&mut self.seeds, &format!("{method},{seed}"), &rows[index].0)?;
                values.push(rows[index].0);
            }
            write_row(&mut self.summary, &method, &mean(&values))?;
            series.push(values);
        }
        for (index, baseline) in [(1, 0), (2, 0), (3, 0), (2, 1)] {
            let contrast = format!("{label},{:?}Minus{:?}", SCORES[index], SCORES[baseline]);
            let (average, error) = paired(&series[index], &series[baseline]);
            write_row(&mut self.summary, &contrast, &average)?;
            write_row(
                &mut self.summary,
                &format!("{contrast}StandardError"),
                &error,
            )?;
        }
        self.seeds.flush()?;
        self.summary.flush()
    }
}
