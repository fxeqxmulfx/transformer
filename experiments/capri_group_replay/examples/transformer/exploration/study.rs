use super::{BASELINE, COLUMNS, Penalty, Schedule, Treatment};
use crate::{
    Advantage, PROMPTS, Parameters, SUFFIXES, Score, Setting, TASKS, Task, map_seeds, report,
    train_with,
};
use std::fs::{File, create_dir_all};
use std::io::{BufWriter, Result, Write};
use std::ops::Range;
use std::path::PathBuf;

const METRICS: usize = report::METRICS + COLUMNS.len();
type Row = [f64; METRICS];

fn sweep() -> Vec<Treatment> {
    let mut treatments = vec![BASELINE];
    for penalty in [Penalty::PolicyFirst, Penalty::UniformFirst] {
        for schedule in [Schedule::Always, Schedule::Early, Schedule::AllFailed] {
            for strength in [0.03, 0.1, 0.3, 1.0] {
                treatments.push(Treatment {
                    penalty,
                    schedule,
                    strength,
                });
            }
        }
    }
    treatments
}

struct Output {
    seeds: BufWriter<File>,
    summary: BufWriter<File>,
}

impl Output {
    fn open(directory: PathBuf) -> Result<Self> {
        create_dir_all(&directory)?;
        let mut seeds = BufWriter::new(File::create(directory.join("seeds.csv"))?);
        let mut summary = BufWriter::new(File::create(directory.join("summary.csv"))?);
        let keys = "task,score,penalty,schedule,strength";
        let columns = format!("{},{}", report::columns(), COLUMNS.join(","));
        writeln!(seeds, "{keys},seed,{columns}")?;
        writeln!(summary, "{keys},statistic,{columns}")?;
        Ok(Self { seeds, summary })
    }

    fn compare(
        &mut self,
        seeds: Range<u64>,
        name: &str,
        tasks: &[Task; PROMPTS],
        score: Score,
        treatments: &[Treatment],
    ) -> Result<()> {
        let setting = Setting {
            advantage: Advantage::LeaveOneOut,
            passes: 8,
            rate: 0.125,
        };
        assert_eq!(treatments.first(), Some(&BASELINE));
        let mut baseline = Vec::new();
        for &treatment in treatments {
            let label = format!(
                "{name},{score:?},{:?},{:?},{}",
                treatment.penalty, treatment.schedule, treatment.strength
            );
            let rows: Vec<Row> = map_seeds(seeds.clone(), |seed| {
                let (result, diversity) = train_with::<PROMPTS>(
                    Parameters::new(seed),
                    tasks,
                    seed,
                    setting,
                    score,
                    treatment,
                );
                let mut row = [0.0; METRICS];
                row[..report::METRICS].copy_from_slice(&result.0);
                row[report::METRICS..].copy_from_slice(&diversity.means(PROMPTS));
                assert!(row.iter().all(|value| value.is_finite()));
                row
            });
            for (seed, row) in seeds.clone().zip(&rows) {
                report::write_row(&mut self.seeds, &format!("{label},{seed}"), row)?;
            }
            report::write_row(
                &mut self.summary,
                &format!("{label},Mean"),
                &report::mean(&rows),
            )?;
            if treatment == BASELINE {
                baseline = rows;
            } else {
                let (difference, error) = report::paired(&rows, &baseline);
                report::write_row(
                    &mut self.summary,
                    &format!("{label},Difference"),
                    &difference,
                )?;
                report::write_row(
                    &mut self.summary,
                    &format!("{label},PairedStandardError"),
                    &error,
                )?;
            }
            self.seeds.flush()?;
            self.summary.flush()?;
            eprintln!("Completed {label}");
        }
        Ok(())
    }
}

pub enum Study {
    Selection,
    Confirmation,
    Repetitions,
}

pub fn run(directory: PathBuf, seeds: Range<u64>, study: Study) -> Result<()> {
    let mut output = Output::open(directory)?;
    if matches!(study, Study::Selection) {
        return output.compare(seeds, "Exact", &TASKS, Score::CenterNegative, &sweep());
    }
    // Freeze the winners on the selection seeds before testing the new seeds.
    let coverage = Treatment {
        penalty: Penalty::UniformFirst,
        schedule: Schedule::AllFailed,
        strength: 1.0,
    };
    let entropy = Treatment {
        penalty: Penalty::PolicyFirst,
        ..coverage
    };
    let moderate = Treatment {
        strength: 0.3,
        ..coverage
    };
    if matches!(study, Study::Repetitions) {
        let adaptive = Treatment {
            schedule: Schedule::MatchingPairs,
            ..coverage
        };
        for (name, tasks) in [("Exact", &TASKS), ("Suffix", &SUFFIXES)] {
            output.compare(
                seeds.clone(),
                name,
                tasks,
                Score::CenterNegative,
                &[BASELINE, coverage, moderate, adaptive],
            )?;
        }
        return Ok(());
    }
    let treatments = [
        BASELINE,
        coverage,
        entropy,
        moderate,
        Treatment {
            schedule: Schedule::Always,
            ..moderate
        },
        Treatment {
            schedule: Schedule::Early,
            ..moderate
        },
    ];
    output.compare(
        seeds.clone(),
        "Exact",
        &TASKS,
        Score::CenterNegative,
        &treatments,
    )?;
    output.compare(
        seeds.clone(),
        "Suffix",
        &SUFFIXES,
        Score::CenterNegative,
        &treatments[..4],
    )?;
    for score in [Score::Reinforce, Score::Capri] {
        output.compare(
            seeds.clone(),
            "Exact",
            &TASKS,
            score,
            &[BASELINE, coverage, moderate],
        )?;
    }
    Ok(())
}
