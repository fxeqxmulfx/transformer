use super::diagnostics::{self, Probes};
use super::training::{self, train};
use super::{Answers, Branch, Method, TaskFamily};
use crate::{map_seeds, report};
use std::fs::{File, create_dir_all};
use std::io::{BufWriter, Result, Write};
use std::ops::Range;
use std::path::PathBuf;

pub fn run(directory: PathBuf, seeds: Range<u64>) -> Result<()> {
    create_dir_all(&directory)?;
    let open = |name: &str| File::create(directory.join(name)).map(BufWriter::new);
    let mut records = open("seeds.csv")?;
    let mut summary = open("summary.csv")?;
    let mut events = open("events.csv")?;
    let mut contrasts = open("branches.csv")?;
    writeln!(records, "family,method,seed,{}", training::COLUMNS)?;
    writeln!(summary, "family,method,statistic,{}", training::COLUMNS)?;
    let totals = diagnostics::COLUMNS
        .map(|name| format!("{name}_sum"))
        .join(",");
    writeln!(events, "family,branch,seed,count,{totals}")?;
    writeln!(
        contrasts,
        "family,branch,statistic,count,{}",
        diagnostics::COLUMNS.join(",")
    )?;

    for family in [
        TaskFamily::Suffix,
        TaskFamily::Fork,
        TaskFamily::Uneven,
        TaskFamily::Copy,
    ] {
        let answers = std::array::from_fn(|prompt| Answers::new(family, prompt));
        let selected = map_seeds(seeds.clone(), |seed| {
            let mut probes = Probes::default();
            let row = train(seed, &answers, Method::Negative, Some(&mut probes));
            assert_eq!(row[4], probes[0].count as f64);
            assert_eq!(row[5], probes[1].count as f64);
            (row, probes)
        });
        for (index, branch) in [Branch::Missed, Branch::Seen].into_iter().enumerate() {
            let probes: Vec<_> = selected.iter().map(|(_, probes)| probes[index]).collect();
            for (seed, probe) in seeds.clone().zip(&probes) {
                assert!(probe.totals.iter().all(|value| value.is_finite()));
                let key = format!("{family:?},{branch:?},{seed},{}", probe.count);
                report::write_row(&mut events, &key, &probe.totals)?;
            }
            if let Some((count, means, errors)) = diagnostics::summarize(&probes) {
                for (name, values) in [("Mean", means), ("StandardError", errors)] {
                    let key = format!("{family:?},{branch:?},{name},{count}");
                    report::write_row(&mut contrasts, &key, &values)?;
                }
            }
        }
        let reference: Vec<_> = selected.into_iter().map(|(row, _)| row).collect();
        for method in [
            Method::Negative,
            Method::DeadOnly,
            Method::NoWinner,
            Method::Reinforce,
            Method::Capri,
        ] {
            let rows = if method == Method::Negative {
                reference.clone()
            } else {
                map_seeds(seeds.clone(), |seed| train(seed, &answers, method, None))
            };
            let label = format!("{family:?},{method:?}");
            for (seed, row) in seeds.clone().zip(&rows) {
                assert!(row.iter().all(|value| value.is_finite()));
                report::write_row(&mut records, &format!("{label},{seed}"), row)?;
            }
            report::write_row(&mut summary, &format!("{label},Mean"), &report::mean(&rows))?;
            if method != Method::Negative {
                let (difference, error) = report::paired(&reference, &rows);
                report::write_row(
                    &mut summary,
                    &format!("{label},NegativeMinusMethod"),
                    &difference,
                )?;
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
        events.flush()?;
        contrasts.flush()?;
    }
    Ok(())
}
