//! The track `foretelling` of `experiments/capri_milli_convergence`: can the exit from the standstill and the time of the switch be
//! told from the weights before?
//!
//! `why foretelling times DIR...`: of each run its exit, the first report with 4% of the held-out triples right, and the first
//! reports with 90% of them and with 10%, 50% and 99% of the hidden pairs right; the 50% is the switch.
//!
//! `why foretelling read OUT DIR UPDATE...`: what `reading.rs` reads of the models that `recipe --save DIR` wrote, on the processor
//! alone, a line of JSON each added to `OUT/NAME.jsonl`, `NAME` the last part of `DIR`. Updates that are there already are left out.
//!
//! `why foretelling flows OUT DIR UPDATE...`: the same of what the states know of the operands, `reading::flows`.
//!
//! `why foretelling first-block OUT DIR UPDATE...`: the same of the characters of what the first block makes of the rows, `reading::first_block`.
//!
//! `why foretelling show OUT DIR...`: the features of `features.rs` of each update read, a line each.
//!
//! `why foretelling fit OUT RUNS exit|character|switch FROM-TO FROM-TO`: the fitted foretellers of `tell.rs`, fitted to the first
//! seeds and scored on the second, from what `read` wrote to `OUT` and the logs of the runs `RUNS/sSEED`.
//!
//! `why foretelling single OUT RUNS exit|character|switch UPDATE FEATURE FROM-TO FROM-TO`: the same of one feature that was named beforehand.
//!
//! `why foretelling halves OUT RUNS exit|character|switch UPDATE [only|without FEATURE...]`: the ridge of `fit` with the halves of the seeds drawn at random, and
//! asked for a made-up time that the features do tell, `checks.rs`.
//!
//! `why foretelling carried OUT RUNS UPDATE FROM-TO REPEATS.jsonl...`: the first character told by the size of the leading character of the rows, of the repeats.
//!
//! `why foretelling decided RUNS exit|character|switch REPEATS.jsonl...`: the share of the variance of `ln` of the time that lies between
//! the seeds and not between the repeats of one, of all that `repeat` wrote to the files.
//!
//! `why foretelling imitate RUNS exit|character REPEATS.jsonl LENGTH SEEN_FROM GROWN OTHERWISE [LEVEL]`: the end of the standstill foretold
//! from the first `LENGTH` updates of the repeats by the rule of `growth.rs`, scored against `LEVEL` updates.
//!
//! `why foretelling switch OUT RUNS FROM-TO UPDATE...`: the switch told by the rules of `switch.rs`, which are not fitted to the seeds asked.
//!
//! `why foretelling precursors DIR UPDATE...`: the largest characters in the rows, at `a` and at `b`.
//!
//! `why foretelling winners OUT RUNS REPEATS.jsonl`: whether the same character comes first in the repeats from one checkpoint and in the run.
//!
//! `why foretelling part RUNS exit|character LENGTH FITTING.jsonl TESTING.jsonl`: the end of the standstill told by how fast the characters of the rows
//! part in the first `LENGTH` updates of the repeats, by a line fitted to those of the first file and asked of those of the second.
//!
//! `why foretelling repeat OUT.jsonl exit|character|switch LAST [rows|noise WHICH FACTOR] ORDER... -- DIR:UPDATE...`: each saved model trained on as the cohort was, on the
//! batches of each `ORDER`, until the event or update `LAST`; the order `own` is that of the run itself. At update 0 the moments
//! are 0 in the run too, so its own order must give the run back. With `rows WHICH FACTOR` before the orders the part of the table's rows in one character
//! is first multiplied by a factor, with `noise WHICH FACTOR` noise as large as that change is added; `WHICH` is `leading`, `winner` or a frequency, `push.rs`.
//!
//! `why foretelling pushed RUNS REPEATS.jsonl...`: what those changes did to the time of the first character.

mod checks;
mod decided;
mod features;
mod fits;
mod growth;
mod network;
mod push;
mod reading;
mod record;
mod repeat;
mod switch;
mod tell;
mod winners;

use crate::Result;
use crate::analysis::{hidden_of, shape_of};
use crate::data::Divide;
use crate::model::Shape;
use kernite_cuda::Cuda;
use push::Push;
use record::{OUT, SWITCHED, first, reports};
use serde_json::{Value, json};
use std::io::Write;
use std::path::Path;
use tell::Awaited;

/// The last part of the path of a run.
fn name_of(dir: &Path) -> String {
    dir.file_name().map_or_else(String::new, |name| name.to_string_lossy().into_owned())
}

fn appended(path: &Path) -> Result<std::fs::File> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    Ok(std::fs::OpenOptions::new().create(true).append(true).open(path)?)
}

/// The lines of JSON of a file, none if there is no such file.
fn lines(path: &Path) -> Result<Vec<Value>> {
    match std::fs::read_to_string(path) {
        Ok(text) => Ok(text.lines().map(serde_json::from_str).collect::<std::result::Result<_, _>>()?),
        Err(_) => Ok(Vec::new()),
    }
}

fn times(dirs: &[String]) -> Result<()> {
    println!("run          exit  held 90%  pairs 10%  pairs 50%  pairs 99%   last");
    for dir in dirs {
        let dir = Path::new(dir);
        let reports = reports(dir)?;
        let at = |set, share| first(&reports, set, share).map_or("-".to_string(), |update| update.to_string());
        let last = reports.last().map_or(0, |report| report.update);
        println!(
            "{:8} {:>8} {:>9} {:>10} {:>10} {:>10} {last:>6}",
            name_of(dir),
            at(1, OUT),
            at(1, 0.9),
            at(2, 0.1),
            at(2, SWITCHED),
            at(2, 0.99)
        );
    }
    Ok(())
}

fn read(out: &str, dir: &str, updates: &[String], of: impl Fn(&[f32], Shape, usize) -> Value) -> Result<()> {
    let dir = Path::new(dir);
    let shape = shape_of(dir)?.0;
    let path = Path::new(out).join(format!("{}.jsonl", name_of(dir)));
    let there: Vec<Value> = lines(&path)?.iter().map(|line| line["update"].clone()).collect();
    let mut file = appended(&path)?;
    for update in updates {
        let update: usize = update.parse()?;
        if !there.contains(&json!(update)) {
            writeln!(file, "{}", of(&reading::weights_at(dir, shape, update)?, shape, update))?;
        }
    }
    Ok(())
}

fn repeats(out: &str, event: &str, last: &str, rest: &[String]) -> Result<()> {
    // `rows WHICH FACTOR` or `noise WHICH FACTOR` before the orders changes the rows of every model.
    let (push, rest) = match rest {
        [word, which, factor, rest @ ..] if word == "rows" || word == "noise" => {
            (Some(Push::named(word, which, factor)?), rest)
        }
        _ => (None, rest),
    };
    let (event, last) = (Awaited::named(event)?, last.parse::<usize>()?);
    let at = rest.iter().position(|word| word == "--").ok_or("why foretelling repeat: no -- before the models")?;
    let cuda = Cuda::new()?;
    let mut file = appended(Path::new(out))?;
    for model in &rest[at + 1..] {
        let (dir, update) = model.rsplit_once(':').ok_or("why foretelling repeat: a model is DIR:UPDATE")?;
        let (dir, update) = (Path::new(dir), update.parse::<usize>()?);
        let (shape, seed) = shape_of(dir)?;
        let data = Divide::hiding(seed, hidden_of(dir)?);
        let original = reports(dir)?;
        let came = event.when(&original);
        for order in &rest[..at] {
            let order = if order == "own" { seed } else { order.parse::<u64>()? + 1000 * seed };
            let run = repeat::cohort_run(seed, order, update);
            let start = repeat::start(shape, seed, dir, update)?;
            let (start, pushed) = match push {
                Some(push) => push.applied(&start, shape, dir, seed)?,
                None => (start, Value::Null),
            };
            let mut recipe = repeat::model(&cuda, shape, &start)?;
            let reports = repeat::repeat(&mut recipe, &run, shape, &data, event, last)?;
            let again = reports.last().filter(|(report, ..)| event.came(report)).map(|(report, ..)| report.update);
            let same = reports.iter().zip(original.iter().skip_while(|report| report.update <= update));
            let same = same.take_while(|((one, ..), other)| one == *other).count();
            println!(
                "{} from {update}, order {order}, {pushed}: {event:?} at {again:?}, of the run at {came:?}; {same} of {} reports the same",
                name_of(dir),
                reports.len()
            );
            writeln!(
                file,
                "{}",
                json!({"run": name_of(dir), "from": update, "order": order, "event": format!("{event:?}"),
                "original": came, "again": again, "last": reports.last().map(|(report, ..)| report.update), "same": same,
                "push": pushed,
                "gains": reports.iter().map(|(.., gains)| gains.iter().map(|gain| (gain * 1e3).round() / 1e3).collect::<Vec<_>>()).collect::<Vec<_>>(),
                "reports": reports.iter().map(|(report, ..)| json!([report.update, report.losses, report.right])).collect::<Vec<_>>(),
                "rows": reports.iter().map(|(_, rows, _)| rows.iter().map(|share| (share * 1e6).round() / 1e6).collect::<Vec<_>>()).collect::<Vec<_>>()})
            )?;
        }
    }
    Ok(())
}

/// What the log and the weights of each update read say, a line each.
fn show(readings: &str, dir: &str) -> Result<()> {
    let dir = Path::new(dir);
    let reports = reports(dir)?;
    let mut read = lines(&Path::new(readings).join(format!("{}.jsonl", name_of(dir))))?;
    read.sort_by_key(|line| line["update"].as_u64());
    let names: String =
        features::OF_LOG[..3].iter().chain(&features::OF_WEIGHTS).map(|name| format!(" {:>8.8}", name)).collect();
    println!("{:6}{names}  characters at b, in rows; wave in rows", name_of(dir));
    for line in &read {
        let update = line["update"].as_u64().unwrap_or(0) as usize;
        let of_log = features::of_log(&reports, update).unwrap_or(vec![f64::NAN; 5]);
        let numbers: String =
            of_log[..3].iter().chain(&features::of_weights(line)).map(|value| format!(" {value:8.4}")).collect();
        let place = |name: &str| features::largest(&line[name]).1;
        println!(
            "{update:6}{numbers}  {:3} {:3} {:3}",
            place("charactersAtDenominator"),
            place("tableCharacters"),
            place("tableWaves")
        );
    }
    Ok(())
}

/// The three largest characters of each of `reading::precursors`, in percent.
fn precursors(dir: &str, updates: &[String]) -> Result<()> {
    let dir = Path::new(dir);
    let shape = shape_of(dir)?.0;
    for update in updates {
        let update: usize = update.parse()?;
        let spectra = reading::precursors(&reading::weights_at(dir, shape, update)?, shape);
        let largest = |shares: &Vec<f64>| {
            let mut order: Vec<usize> = (0..shares.len()).collect();
            order.sort_by(|&one, &other| shares[other].total_cmp(&shares[one]));
            order[..3].iter().map(|&at| format!(" {:2}:{:4.1}", at + 1, 100.0 * shares[at])).collect::<String>()
        };
        let shown: Vec<String> = ["rows", "at a", "a at b", "b at b", "x at b"]
            .iter()
            .zip(&spectra)
            .map(|(name, shares)| format!("{name}{}", largest(shares)))
            .collect();
        println!("{} {update:6}  {}", name_of(dir), shown.join("  | "));
    }
    Ok(())
}

pub fn run(args: &[String]) -> Result<()> {
    let usage = "usage: why foretelling times DIR... | precursors DIR UPDATE... | read OUT DIR UPDATE... | flows OUT DIR UPDATE... | first-block OUT DIR UPDATE... | show OUT DIR... | \
                 fit OUT RUNS exit|character|switch FROM-TO FROM-TO | \
                 single OUT RUNS exit|character|switch UPDATE FEATURE FROM-TO FROM-TO | \
                 halves OUT RUNS exit|character|switch UPDATE [only|without FEATURE...] | \
                 carried OUT RUNS UPDATE FROM-TO REPEATS.jsonl... | \
                 decided RUNS exit|character|switch REPEATS.jsonl... | \
                 imitate RUNS exit|character REPEATS.jsonl LENGTH SEEN_FROM GROWN OTHERWISE [LEVEL] | \
                 switch OUT RUNS FROM-TO UPDATE... | winners OUT RUNS REPEATS.jsonl | part RUNS exit|character LENGTH FITTING.jsonl TESTING.jsonl | \
                 repeat OUT.jsonl exit|character|switch LAST [rows|noise WHICH FACTOR] ORDER... -- DIR:UPDATE... | \
                 pushed RUNS REPEATS.jsonl...";
    let [mode, rest @ ..] = args else { return Err(usage.into()) };
    match (mode.as_str(), rest) {
        ("fit", [readings, runs, event, fitting, testing]) => {
            tell::fit(Path::new(readings), Path::new(runs), Awaited::named(event)?, fitting, testing)
        }
        ("decided", [runs, event, files @ ..]) => decided::decided(Path::new(runs), Awaited::named(event)?, files),
        ("halves", [readings, runs, event, update, chosen @ ..]) => {
            checks::random_halves(Path::new(readings), Path::new(runs), Awaited::named(event)?, update.parse()?, chosen)
        }
        ("carried", [readings, runs, update, list, files @ ..]) => {
            checks::carried(Path::new(readings), Path::new(runs), update.parse()?, list, files)
        }
        ("pushed", [runs, files @ ..]) => push::pushed(Path::new(runs), files),
        ("imitate", [runs, event, file, length, seen_from, grown, otherwise, level @ ..]) => {
            let rule =
                growth::Rule { seen_from: seen_from.parse()?, grown: grown.parse()?, otherwise: otherwise.parse()? };
            let level = level.first().map(|text| text.parse::<f64>()).transpose()?.map(f64::ln);
            growth::imitate(Path::new(runs), Awaited::named(event)?, Path::new(file), length.parse()?, rule, level)
        }
        ("switch", [readings, runs, list, updates @ ..]) => {
            let updates = updates.iter().map(|text| text.parse()).collect::<std::result::Result<Vec<usize>, _>>()?;
            switch::switch(Path::new(readings), Path::new(runs), list, &updates)
        }
        ("precursors", [dir, updates @ ..]) => precursors(dir, updates),
        ("part", [runs, event, length, fitting, testing]) => growth::part(
            Path::new(runs),
            Awaited::named(event)?,
            length.parse()?,
            Path::new(fitting),
            Path::new(testing),
        ),
        ("single", [readings, runs, event, update, name, fitting, testing]) => tell::single(
            Path::new(readings),
            Path::new(runs),
            Awaited::named(event)?,
            update.parse()?,
            name,
            [fitting, testing],
        ),
        ("winners", [readings, runs, file]) => winners::winners(Path::new(readings), Path::new(runs), Path::new(file)),
        ("show", [readings, dirs @ ..]) => dirs.iter().try_for_each(|dir| show(readings, dir)),
        ("times", dirs) => times(dirs),
        ("read", [out, dir, updates @ ..]) => read(out, dir, updates, reading::read),
        ("flows", [out, dir, updates @ ..]) => read(out, dir, updates, reading::flows),
        ("first-block", [out, dir, updates @ ..]) => read(out, dir, updates, reading::first_block),
        ("repeat", [out, event, last, rest @ ..]) => repeats(out, event, last, rest),
        _ => Err(usage.into()),
    }
}
