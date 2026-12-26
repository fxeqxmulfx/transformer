//! Trains the network of the recipe on a rule of [`rules`](super::rules), by the updates of
//! `recipe --trainer fused --layers 4 --batch 2048 --epochs 2000 --rate 1e-2 --decay 1e-2 --hide-pairs 500 --seed S --hold 2 1`,
//! of which the plain rule repeats every line of the log. A run that stops leaves its weights and moments, and goes on from
//! them later bit for bit.

use super::rules::{Rule, Table};
use super::{HIDDEN, named};
use crate::data::{Divide, HALF, initial};
use crate::model::Shape;
use crate::recipe::{Recipe, Trainer};
use crate::{EVERY, Result, Run, SAMPLE, SCORE_WINDOWS, Then, answered, asked};
use kernite_cuda::Cuda;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

const BATCH: usize = 2048;
const EPOCHS: usize = 2000;
/// The updates between two files of weights.
const SAVED: usize = 10_000;
/// The held-out accuracy that ends the standstill.
const STANDING: f64 = 0.04;

pub fn shape() -> Shape {
    Shape::new(128, 4, 128, 4)
}

/// The recipe's run of `seed`.
fn recipe_run(seed: u64) -> Run {
    Run {
        seed,
        batch: BATCH,
        updates: (EPOCHS * HALF).div_ceil(BATCH),
        longer: 0,
        warmup: None,
        rate: 1e-2,
        decay: 1e-2,
        decay_until: usize::MAX,
        then: Then::Nothing,
        fewer: None,
        order: seed,
        from: 0,
        trainer: Trainer::Fused,
    }
}

pub fn directory(rule: Rule, seed: u64) -> PathBuf {
    Path::new("runs/why/symmetry").join(rule.name()).join(format!("s{seed}"))
}

fn write_floats(path: &Path, parts: &[&[f32]]) -> Result<()> {
    let bytes: Vec<u8> = parts.iter().flat_map(|part| part.iter().flat_map(|value| value.to_le_bytes())).collect();
    Ok(std::fs::write(path, bytes)?)
}

/// The FP32 numbers of a file.
pub fn floats(path: &Path) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    Ok(bytes.as_chunks::<4>().0.iter().map(|&word| f32::from_le_bytes(word)).collect())
}

/// The state that a run left: its last update and its weights, first and second moments, one after another.
pub fn left_state(directory: &Path) -> Result<Option<(usize, Vec<f32>)>> {
    let Ok(text) = std::fs::read_to_string(directory.join("state.txt")) else { return Ok(None) };
    let update = text.split_whitespace().next().ok_or("state.txt is empty")?.parse()?;
    let state = floats(&directory.join("state.f32"))?;
    if state.len() != 3 * shape().parameters() {
        return Err(format!("{}: state.f32 holds {} numbers", directory.display(), state.len()).into());
    }
    Ok(Some((update, state)))
}

/// A model on the device in training.
pub struct Trained {
    model: Recipe,
    run: Run,
    data: Divide,
    pub update: usize,
}

/// The mean loss and the share right of the first 16,384 triples each of those trained on, of the other held-out ones and of
/// the hidden pairs.
type Report = [(f64, f64); 3];

impl Trained {
    pub fn new(cuda: &Cuda, table: &Table, seed: u64, left: Option<(usize, Vec<f32>)>) -> Result<Self> {
        let (shape, run) = (shape().check()?, recipe_run(seed));
        let weights = initial(seed as u32, shape);
        let mut model = Recipe::new(cuda, shape, &weights, BATCH, SCORE_WINDOWS, EVERY)?.with_trainer(run.trainer);
        let mut update = 0;
        if let Some((from, state)) = left {
            let count = shape.parameters();
            model.resume(&state[..count], &state[count..2 * count], &state[2 * count..])?;
            update = from;
        }
        Ok(Trained { model, run, data: table.halves(seed, HIDDEN), update })
    }

    /// 250 updates, and their mean training loss.
    pub fn go_on(&mut self) -> Result<f64> {
        let example = |i: usize| asked(self.data.seen[i], false);
        let (tokens, targets, hyper) = self.run.windows(self.data.seen.len(), example, self.update, EVERY);
        self.model.load(&tokens, &targets, &hyper)?;
        (0..EVERY).try_for_each(|j| self.model.update(j))?;
        self.update += EVERY;
        Ok(self.model.train_loss()? / (EVERY * BATCH) as f64)
    }

    pub fn report(&mut self) -> Result<Report> {
        let others = &self.data.held[..self.data.held.len() - self.data.hidden.len()];
        let first = |rows: &[crate::data::Row]| rows[..SAMPLE.min(rows.len())].to_vec();
        let sets = [first(&self.data.seen), first(others), first(&self.data.hidden)];
        let [seen, held, hidden] = sets.map(|rows| answered(&mut self.model, &rows, false));
        Ok([seen?, held?, hidden?])
    }

    /// The weights and the first and second moments, one after another.
    pub fn state(&self) -> Result<Vec<f32>> {
        let (first, second) = self.model.moments()?;
        Ok([self.model.weights()?, first, second].concat())
    }
}

/// When a run ends for good.
struct Ends {
    cap: usize,
    hidden: f64,
    standing: usize,
}

/// Trains one run from where it was left until it ends or the time is out; the updates it took.
fn train_one(cuda: &Cuda, rule: Rule, seed: u64, ends: &Ends, until: Instant) -> Result<usize> {
    let directory = directory(rule, seed);
    std::fs::create_dir_all(&directory)?;
    let left = std::fs::read_to_string(directory.join("state.txt")).unwrap_or_default();
    let words: Vec<&str> = left.split_whitespace().collect();
    if let [update, reason] = words[..]
        && (reason == "hidden" || reason == "standing" || update.parse::<usize>()? >= ends.cap)
    {
        return Ok(0);
    }
    let append = |name: &str, text: &str| -> Result<()> {
        let mut file = std::fs::OpenOptions::new().create(true).append(true).open(directory.join(name))?;
        Ok(file.write_all(text.as_bytes())?)
    };
    append("command.txt", &format!("{}\n", std::env::args().collect::<Vec<_>>().join(" ")))?;
    append("commit.txt", &String::from_utf8(Command::new("git").args(["rev-parse", "HEAD"]).output()?.stdout)?)?;
    let table = Table::new(rule, seed);
    let mut trained = Trained::new(cuda, &table, seed, left_state(&directory)?)?;
    let start = trained.update;
    let mut left_standstill = false;
    if start == 0 {
        append("train.log", &format!("# the rule {}, seed {seed}, by the recipe\n", rule.name()))?;
    } else {
        let log = std::fs::read_to_string(directory.join("train.log"))?;
        left_standstill = reports(&log).any(|(_, right)| right[1] >= STANDING);
        append("train.log", &format!("# goes on from update {start}\n"))?;
    }
    let begun = Instant::now();
    let reason = loop {
        let train = trained.go_on()?;
        let [(sl, sa), (hl, ha), (pl, pa)] = trained.report()?;
        let (update, seconds) = (trained.update, begun.elapsed().as_secs_f64());
        append(
            "train.log",
            &format!(
                "{update:6}  train {train:.4}  seen {sl:.4} acc {sa:.4}  held-out {hl:.4} acc {ha:.4}  pairs {pl:.4} acc {pa:.4}  {seconds:6.1} s\n"
            ),
        )?;
        left_standstill |= ha >= STANDING;
        let reason = if pa >= ends.hidden {
            Some("hidden")
        } else if update >= ends.standing && !left_standstill {
            Some("standing")
        } else if update >= ends.cap {
            Some("cap")
        } else if Instant::now() >= until {
            Some("time")
        } else {
            None
        };
        if update % SAVED == 0 {
            write_floats(&directory.join(format!("weights-{update}.f32")), &[&trained.model.weights()?])?;
        }
        if let Some(reason) = reason {
            break reason;
        }
    };
    write_floats(&directory.join("state.f32"), &[&trained.state()?])?;
    std::fs::write(directory.join("state.txt"), format!("{} {reason}\n", trained.update))?;
    println!("{} {seed}: update {} to {}, {reason}", rule.name(), start, trained.update);
    Ok(trained.update - start)
}

pub fn train(args: &[String]) -> Result<()> {
    let mut ends = Ends { cap: 60_000, hidden: 0.9, standing: usize::MAX };
    let (mut minutes, mut runs) = (4.5, Vec::new());
    let mut words = args.iter();
    while let Some(word) = words.next() {
        let mut value = || words.next().ok_or_else(|| format!("why symmetry train: {word} needs a value"));
        match word.as_str() {
            "--minutes" => minutes = value()?.parse()?,
            "--cap" => ends.cap = value()?.parse()?,
            "--stop-hidden" => ends.hidden = value()?.parse()?,
            "--stop-standing" => ends.standing = value()?.parse()?,
            other => runs.push(named(other)?),
        }
    }
    let until = Instant::now() + Duration::from_secs_f64(60.0 * minutes);
    let cuda = Cuda::new()?;
    let mut updates = 0;
    for (rule, seed) in runs {
        if Instant::now() < until {
            updates += train_one(&cuda, rule, seed, &ends, until)?;
        }
    }
    println!("{updates} updates in all");
    Ok(())
}

/// The updates of a log's reports, each with the shares right of the triples trained on, held out and of the hidden pairs, and
/// after them the mean training loss since the last one.
fn reports(log: &str) -> impl Iterator<Item = (usize, [f64; 4])> {
    log.lines().filter_map(|line| {
        let words: Vec<&str> = line.split_whitespace().collect();
        let update = words.first()?.parse().ok()?;
        let after = |name: &str| words[words.iter().position(|&word| word == name)? + 3].parse().ok();
        Some((update, [after("seen")?, after("held-out")?, after("pairs")?, words[2].parse().ok()?]))
    })
}

/// `times RULE:SEED|LOG...`: the first reports above the accuracies named, and the last report.
pub fn times(args: &[String]) -> Result<()> {
    println!(
        "run | training loss below 4.2 | other held-out triples 4%, 10%, 90% | hidden pairs 10%, 50%, 90% | last report: update, seen, held-out, hidden | highest hidden"
    );
    for name in args {
        let path = if name.ends_with(".log") {
            PathBuf::from(name)
        } else {
            directory(named(name)?.0, named(name)?.1).join("train.log")
        };
        let log = std::fs::read_to_string(&path).map_err(|error| format!("{}: {error}", path.display()))?;
        let all: Vec<(usize, [f64; 4])> = reports(&log).collect();
        let first = |set: usize, share: f64| {
            all.iter().find(|(_, right)| right[set] >= share).map_or("-".into(), |(update, _)| update.to_string())
        };
        // Of the first updates the loss is that of the start, above 40, and not yet the 4.57 of a guess.
        let falls = all.iter().find(|(update, right)| *update > 1000 && right[3] < 4.2);
        let falls = falls.map_or("-".into(), |(update, _)| update.to_string());
        let (last, right) = all.last().ok_or("no report")?;
        let highest = all.iter().map(|(_, right)| right[2]).fold(0.0, f64::max);
        println!(
            "{name} | {falls} | {}, {}, {} | {}, {}, {} | {last}, {:.4}, {:.4}, {:.4} | {highest:.4}",
            first(1, 0.04),
            first(1, 0.1),
            first(1, 0.9),
            first(2, 0.1),
            first(2, 0.5),
            first(2, 0.9),
            right[0],
            right[1],
            right[2],
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The plain rule repeats the recorded run of the recipe, line by line, and a run that is left and goes on from its
    /// state is the same bit for bit.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn a_run_is_the_recipe_and_goes_on_where_it_was_left() -> Result<()> {
        let cuda = Cuda::new()?;
        let table = Table::new(Rule::Plain, 100);
        let mut whole = Trained::new(&cuda, &table, 100, None)?;
        let log = std::fs::read_to_string("runs/why/cohort/s100/train.log")?;
        let mut recorded = reports(&log);
        let mut left = None;
        for turn in 0..4 {
            whole.go_on()?;
            let right = whole.report()?.map(|(_, right)| format!("{right:.4}"));
            let (update, shares) = recorded.next().ok_or("the log is short")?;
            assert_eq!(
                (update, [shares[0], shares[1], shares[2]].map(|share| format!("{share:.4}"))),
                (whole.update, right)
            );
            if turn == 1 {
                left = Some((whole.update, whole.state()?));
            }
        }
        let mut again = Trained::new(&cuda, &table, 100, left)?;
        (0..2).try_for_each(|_| again.go_on().map(|_| ()))?;
        assert_eq!(again.state()?, whole.state()?);
        Ok(())
    }
}
