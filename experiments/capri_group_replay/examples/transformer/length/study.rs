use super::{COLUMNS, Method, Row, train};
use crate::{map_seeds, report};
use std::fs::{File, create_dir_all};
use std::io::{BufWriter, Result, Write};
use std::ops::Range;
use std::path::PathBuf;

struct Output {
    seeds: Range<u64>,
    records: BufWriter<File>,
    summary: BufWriter<File>,
}

impl Output {
    fn compare<const LENGTH: usize>(&mut self, methods: &[Method], checked: usize) -> Result<()>
    where
        [f64; LENGTH]: Default,
    {
        let mut reference = Vec::new();
        for &method in methods {
            let label = format!("{checked},{method:?}");
            let rows: Vec<Row> = map_seeds(self.seeds.clone(), |seed| {
                train::<LENGTH>(seed, method, checked)
            });
            for (seed, row) in self.seeds.clone().zip(&rows) {
                assert!(row.iter().all(|value| value.is_finite()));
                report::write_row(&mut self.records, &format!("{label},{seed}"), row)?;
            }
            report::write_row(
                &mut self.summary,
                &format!("{label},Mean"),
                &report::mean(&rows),
            )?;
            if method == methods[0] {
                reference = rows;
            } else {
                let (difference, error) = report::paired(&rows, &reference);
                assert_eq!(difference[6], 0.0);
                assert_eq!(error[6], 0.0);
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
            self.records.flush()?;
            self.summary.flush()?;
            eprintln!("Completed {label}");
        }
        Ok(())
    }
}

pub enum Study {
    Sweep,
    Exact,
    Adaptive,
    Prefix,
}

pub fn run(directory: PathBuf, seeds: Range<u64>, study: Study) -> Result<()> {
    create_dir_all(&directory)?;
    let mut output = Output {
        seeds,
        records: BufWriter::new(File::create(directory.join("seeds.csv"))?),
        summary: BufWriter::new(File::create(directory.join("summary.csv"))?),
    };
    let columns = COLUMNS.join(",");
    let key = if matches!(study, Study::Prefix) {
        "reward_bits"
    } else {
        "length"
    };
    writeln!(output.records, "{key},method,seed,{columns}")?;
    writeln!(output.summary, "{key},method,statistic,{columns}")?;
    let methods: &[Method] = match study {
        Study::Exact => &[Method::ObservedFresh, Method::Exact],
        Study::Sweep => &[Method::ObservedFresh, Method::None, Method::Fresh],
        Study::Prefix => {
            let methods = &[Method::None, Method::ObservedFresh, Method::MatchingPairs];
            for checked in [4, 6, 8] {
                output.compare::<8>(methods, checked)?;
            }
            return Ok(());
        }
        Study::Adaptive => &[
            Method::None,
            Method::ObservedFresh,
            Method::InitialOdds,
            Method::MatchingPairs,
            Method::MixedBudget,
        ],
    };
    output.compare::<4>(methods, 4)?;
    output.compare::<6>(methods, 6)?;
    output.compare::<8>(methods, 8)?;
    if !matches!(study, Study::Exact) {
        output.compare::<10>(methods, 10)?;
        output.compare::<12>(methods, 12)?;
    }
    Ok(())
}
