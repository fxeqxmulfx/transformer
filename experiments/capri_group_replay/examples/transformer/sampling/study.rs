use super::Method;
use super::training::{COLUMNS, Row, train};
use crate::{SUFFIXES, TASKS, map_seeds, report};
use std::fs::{File, create_dir_all};
use std::io::{BufWriter, Result, Write};
use std::ops::Range;
use std::path::PathBuf;

pub enum Study {
    Uniform,
    Observed,
}

pub fn run(directory: PathBuf, seeds: Range<u64>, study: Study) -> Result<()> {
    create_dir_all(&directory)?;
    let mut records = BufWriter::new(File::create(directory.join("seeds.csv"))?);
    let mut summary = BufWriter::new(File::create(directory.join("summary.csv"))?);
    let columns = COLUMNS.join(",");
    writeln!(records, "task,method,seed,{columns}")?;
    writeln!(summary, "task,method,statistic,{columns}")?;
    let methods: &[Method] = match study {
        Study::Uniform => &[
            Method::Exact,
            Method::None,
            Method::Root,
            Method::Observed,
            Method::Frozen,
            Method::Fresh,
            Method::Balanced,
            Method::StratifiedPair,
            Method::StratifiedFour,
        ],
        Study::Observed => &[
            Method::Exact,
            Method::None,
            Method::Fresh,
            Method::Observed,
            Method::ObservedFrozen,
            Method::ObservedFresh,
            Method::ObservedInOrder,
        ],
    };
    for (task, tasks) in [("Exact", &TASKS), ("Suffix", &SUFFIXES)] {
        let mut reference = Vec::new();
        for &method in methods {
            let label = format!("{task},{method:?}");
            let rows: Vec<Row> = map_seeds(seeds.clone(), |seed| train(seed, tasks, method));
            for (seed, row) in seeds.clone().zip(&rows) {
                assert!(row.iter().all(|value| value.is_finite()));
                report::write_row(&mut records, &format!("{label},{seed}"), row)?;
            }
            report::write_row(&mut summary, &format!("{label},Mean"), &report::mean(&rows))?;
            if method == Method::Exact {
                reference = rows;
            } else {
                let (difference, error) = report::paired(&rows, &reference);
                report::write_row(&mut summary, &format!("{label},Difference"), &difference)?;
                report::write_row(
                    &mut summary,
                    &format!("{label},PairedStandardError"),
                    &error,
                )?;
            }
            records.flush()?;
            summary.flush()?;
            eprintln!("Completed {label}");
        }
    }
    Ok(())
}
