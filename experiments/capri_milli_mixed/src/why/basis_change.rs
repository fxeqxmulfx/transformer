//! The track `basis-change` of `experiments/capri_milli_convergence`: which part of the network turns characters of
//! `x = a / b` into additive waves of `x + c`, and how.
//!
//! `why basis-change parts DIR UPDATE [--threads N] [--draws N] [--out FILE]` takes one saved network apart, on the processor;
//! `why basis-change relearn DIR UPDATE ...` trains it on with some blocks held, see `relearn.rs`;
//! `why basis-change named DIR UPDATE` asks after each write whether the states tell `x`;
//! `why basis-change bends DIR UPDATE` asks what the bends in front of the last units read of `x`, see `bends.rs`;
//! `why basis-change tables DIR UPDATE...` follows the network's own table over `(x, c)` through training;
//! `why basis-change table FILE...` prints the median and the range of each number over the networks.

mod alone;
mod bends;
mod between;
mod compensation;
mod function;
mod means;
mod named;
mod network;
mod parts;
mod relearn;
mod tables;

use crate::Result;
use crate::analysis::{hidden_of, shape_of, weights_of};
use network::{Network, Pairs, Parts};
use parts::{Readings, Subject};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

/// The value of an option, if given.
fn option<T: std::str::FromStr>(args: &[String], name: &str, otherwise: T) -> Result<T> {
    match args.iter().position(|arg| arg == name) {
        Some(at) => {
            args.get(at + 1).and_then(|value| value.parse().ok()).ok_or_else(|| format!("{name} needs a value").into())
        }
        None => Ok(otherwise),
    }
}

fn threads() -> usize {
    std::env::var("RAYON_NUM_THREADS").ok().and_then(|count| count.parse().ok()).unwrap_or(6)
}

/// Takes one network apart: all its parts, or with `bends` the bends in front of the last units alone.
fn take_apart(args: &[String], bends: bool) -> Result<()> {
    let [dir, update, rest @ ..] = args else {
        return Err("usage: why basis-change parts|bends DIR UPDATE [--threads N] [--draws N] [--out FILE]".into());
    };
    let (dir, update) = (Path::new(dir), update.parse::<usize>()?);
    let (shape, seed) = shape_of(dir)?;
    let threads = option(rest, "--threads", threads())?;
    let network = Network::new(&weights_of(dir, update, shape)?, shape);
    let parts = Parts::new(seed, hidden_of(dir)?);
    let start = std::time::Instant::now();
    let means = means::Means::of(&network, threads, &Pairs::all());
    let sample = Pairs::drawn(option(rest, "--draws", 6)?, 1);
    let subject = Subject::new(&network, &means, &parts, sample, threads, seed);
    println!("# {} at {update}, seed {seed}", dir.display());
    let mut readings = Readings::default();
    subject.untouched(&mut readings);
    if bends {
        subject.depths(&mut readings);
        subject.units_read(&mut readings);
        subject.softmax_reads(&mut readings);
        subject.characters_taken(&mut readings);
        [false, true].into_iter().for_each(|at_c| subject.exchanges(&mut readings, at_c));
        subject.plainest_clock(&mut readings);
    } else {
        subject.place(&mut readings);
        subject.inputs(&mut readings);
        subject.roads(&mut readings);
        (0..shape.layers).for_each(|l| subject.softmax_of(&mut readings, l));
        subject.births(&mut readings);
        subject.code(&mut readings);
        subject.adders(&mut readings);
        subject.removals(&mut readings);
        subject.formulas(&mut readings);
    }
    println!("# {:.0} s", start.elapsed().as_secs_f64());
    let out: PathBuf = option(rest, "--out", PathBuf::new())?;
    if !out.as_os_str().is_empty() {
        std::fs::write(
            out,
            format!(
                "{}\n",
                json!({"run": dir.display().to_string(), "update": update, "seed": seed, "readings": readings.0})
            ),
        )?;
    }
    Ok(())
}

/// Whether the states of one network tell `x`.
fn name_values(args: &[String]) -> Result<()> {
    let [dir, update, rest @ ..] = args else {
        return Err("usage: why basis-change named DIR UPDATE [--threads N]".into());
    };
    let (dir, update) = (Path::new(dir), update.parse::<usize>()?);
    let (shape, _) = shape_of(dir)?;
    println!("# {} at {update}", dir.display());
    let network = Network::new(&weights_of(dir, update, shape)?, shape);
    named::print(&network, option(rest, "--threads", threads())?);
    Ok(())
}

/// The network's own table over `(x, c)` at several updates.
fn follow_table(args: &[String]) -> Result<()> {
    let [dir, updates @ ..] = args else { return Err("usage: why basis-change tables DIR UPDATE...".into()) };
    let dir = Path::new(dir);
    let (shape, seed) = shape_of(dir)?;
    let parts = Parts::new(seed, hidden_of(dir)?);
    println!(
        "# {}: right of seen, held out, hidden; the table's share of the state at c after each write; made by each",
        dir.display()
    );
    for update in updates {
        let update = update.parse::<usize>()?;
        let network = Network::new(&weights_of(dir, update, shape)?, shape);
        tables::Tables::of(&network, threads(), &parts).print(update);
    }
    Ok(())
}

/// The median and the range of each number of the files, and each file's own.
fn table(files: &[String]) -> Result<()> {
    let mut names = Vec::<String>::new();
    let mut all = Vec::new();
    for file in files {
        let value: Value = serde_json::from_str(&std::fs::read_to_string(file)?)?;
        let readings: Vec<(String, Option<f64>)> = serde_json::from_value(value["readings"].clone())?;
        names.extend(
            readings.iter().map(|reading| reading.0.clone()).filter(|name| !names.contains(name)).collect::<Vec<_>>(),
        );
        all.push(readings);
    }
    for name in names {
        let own: Vec<Option<f64>> = all
            .iter()
            .map(|readings| readings.iter().find(|reading| reading.0 == name).and_then(|reading| reading.1))
            .collect();
        let mut sorted: Vec<f64> = own.iter().flatten().copied().collect();
        sorted.sort_by(f64::total_cmp);
        let middle = (sorted[(sorted.len() - 1) / 2] + sorted[sorted.len() / 2]) / 2.0;
        let each: Vec<String> = own
            .iter()
            .map(|value| {
                value.map_or("-".into(), |value| {
                    format!("{value:.4}").trim_end_matches('0').trim_end_matches('.').to_string()
                })
            })
            .collect();
        println!("{name:78} {middle:9.3} [{:.3}, {:.3}]  {}", sorted[0], sorted[sorted.len() - 1], each.join(" "));
    }
    Ok(())
}

pub fn run(args: &[String]) -> Result<()> {
    match args.first().map(String::as_str) {
        Some("parts") => take_apart(&args[1..], false),
        Some("bends") => take_apart(&args[1..], true),
        Some("compensate") => compensation::run(&args[1..]),
        Some("tables") => follow_table(&args[1..]),
        Some("named") => name_values(&args[1..]),
        Some("table") => table(&args[1..]),
        Some("relearn") => relearn::relearn(&args[1..]),
        _ => Err("usage: why basis-change parts|bends|compensate|relearn|named|tables|table ...".into()),
    }
}
