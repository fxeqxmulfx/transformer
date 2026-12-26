//! The track `small-model` of `experiments/capri_milli_convergence`: a product model of `(a / b + c) mod p` that
//! stands still, learns a table of the seen pairs and changes to a rule, small enough to have equations.
//!
//! `why small-model train [--name value]...` trains it in binary64 on the processor, see [`training::Setting`]: a line of JSON for each
//! of `--seeds N` from `--seed S`, and with `--out DIR` its reports in `DIR/sSEED.jsonl`.
//! `why small-model foretell ...` sets beside a run what the reduced equations say before it, see [`foretell`].
//! `why small-model exits` and `read` count what the logs of the network and the outputs of these programs say, see [`read`].

mod foretell;
mod network;
mod parts;
mod plant;
mod read;
mod real;
mod reduced;
mod single;
mod task;
mod training;
mod trap;

use crate::Result;
use network::{Loss, Shape, Start};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use training::{Optimizer, Setting, train};

/// The options `--name value`.
struct Options(BTreeMap<String, String>);

impl Options {
    fn new(args: &[String]) -> Result<Self> {
        let pair = |pair: &[String]| match pair {
            [name, value] if name.starts_with("--") => Ok((name[2..].to_string(), value.clone())),
            other => Err(format!("small-model: expected --name value, not {other:?}")),
        };
        Ok(Self(args.chunks(2).map(pair).collect::<std::result::Result<_, _>>()?))
    }

    fn take<T: std::str::FromStr>(&mut self, name: &str, otherwise: T) -> Result<T> {
        match self.0.remove(name) {
            None => Ok(otherwise),
            Some(value) => value.parse().map_err(|_| format!("small-model: --{name} {value}").into()),
        }
    }

    fn finish(self) -> Result<()> {
        match self.0.keys().next() {
            None => Ok(()),
            Some(name) => Err(format!("small-model: no option --{name}").into()),
        }
    }
}

fn setting(options: &mut Options) -> Result<Setting> {
    let prime = options.take("prime", 11)?;
    Ok(Setting {
        zero: options.take("zero", false)?,
        hidden: options.take("hidden", prime * (prime - 1) / 20)?,
        share: options.take("share", 1.0)?,
        shape: Shape {
            prime,
            division: options.take("division", 3 * prime)?,
            clock: options.take("clock", 6 * prime)?,
            table: options.take("table", true)?,
        },
        start: Start {
            division: options.take("start-division", 0.1)?,
            table: options.take("start-table", 0.0)?,
            clock: options.take("start-clock", 0.1)?,
        },
        loss: match options.take("loss", "cross".to_string())?.as_str() {
            "cross" => Loss::Cross,
            "square" => Loss::Square,
            other => return Err(format!("small-model: no loss {other}").into()),
        },
        optimizer: match options.take("optimizer", "descent".to_string())?.as_str() {
            "descent" => Optimizer::Descent,
            "adam" => Optimizer::Adam,
            other => return Err(format!("small-model: no optimizer {other}").into()),
        },
        rate: options.take("rate", 1.0)?,
        decay: options.take("decay", 1e-4)?,
        batch: options.take("batch", 0)?,
        warmup: options.take("warmup", 0)?,
        updates: options.take("updates", 20_000)?,
        report: options.take("report", 100)?,
        then: match options.take("then", 0)? {
            0 => None,
            after => Some((after, options.take("then-rate", 0.0)?, options.take("then-decay", 0.0)?)),
        },
        implant: options.take("implant", 0)?,
        snapshot: options.take("snapshot", 0)?,
        hold: options.take("hold", 0)?,
        exit: options.take("exit", 0.1)?,
        plant: options.take("plant", 0)?,
        plant_size: options.take("plant-size", 0.0)?,
        plant_count: options.take("plant-count", 1)?,
        sham: options.take("sham", false)?,
    })
}

/// Calls `work` on 0, 1, ... below `count` on `threads` threads and returns the results in their order.
fn side_by_side<T: Send>(count: usize, threads: usize, work: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let mut results: Vec<(usize, T)> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads.min(count))
            .map(|_| {
                scope.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        if index >= count {
                            return done;
                        }
                        done.push((index, work(index)));
                    }
                })
            })
            .collect();
        workers.into_iter().flat_map(|worker| worker.join().unwrap()).collect()
    });
    results.sort_by_key(|(index, _)| *index);
    results.into_iter().map(|(_, result)| result).collect()
}

fn training(args: &[String]) -> Result<()> {
    let mut options = Options::new(args)?;
    let (first, count) = (options.take("seed", 0u64)?, options.take("seeds", 1usize)?);
    let threads = options.take("threads", 4usize)?;
    let order = options.take("order", u64::MAX)?;
    let directory: Option<PathBuf> =
        Some(options.take("out", String::new())?).filter(|out| !out.is_empty()).map(PathBuf::from);
    let setting = setting(&mut options)?;
    options.finish()?;
    if let Some(directory) = &directory {
        std::fs::create_dir_all(directory)?;
        std::fs::write(directory.join("command.txt"), std::env::args().collect::<Vec<_>>().join(" ") + "\n")?;
    }
    println!("{setting:?}");
    let runs = side_by_side(count, threads, |index| {
        let seed = first + index as u64;
        let mut file = directory.as_ref().map(|directory| {
            std::io::BufWriter::new(std::fs::File::create(directory.join(format!("s{seed}.jsonl"))).unwrap())
        });
        let order = if order == u64::MAX { seed } else { order };
        let run = train(&setting, seed, order, file.as_mut().map(|file| file as &mut dyn Write));
        println!("{}", run.summary);
        run
    });
    if let Some(directory) = &directory {
        let summaries: Vec<String> = runs.iter().map(|run| run.summary.to_string()).collect();
        std::fs::write(directory.join("summary.jsonl"), summaries.join("\n") + "\n")?;
    }
    Ok(())
}

pub fn run(args: &[String]) -> Result<()> {
    match args {
        [command, rest @ ..] if command == "train" => training(rest),
        [command, rest @ ..] if command == "foretell" => foretell::foretell(rest),
        [command, rest @ ..] if command == "symmetric" => foretell::symmetric(rest),
        [command, rest @ ..] if command == "scaled" => real::scaled(rest),
        [command, rest @ ..] if command == "laws" => real::laws(rest),
        [command, rest @ ..] if command == "trap" => trap::trap(rest),
        [command, rest @ ..] if command == "exits" => read::exits(rest),
        [command, rest @ ..] if command == "read" => read::read(rest),
        _ => Err("usage: why small-model train|foretell|symmetric|scaled|laws|trap|exits|read ...".into()),
    }
}
