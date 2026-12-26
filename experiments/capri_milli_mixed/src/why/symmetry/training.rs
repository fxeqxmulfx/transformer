//! Trains the network of the recipe on a rule of [`rules`](super::rules), by the updates of
//! `recipe --trainer fused --layers 4 --batch 2048 --epochs 2000 --rate 1e-2 --decay 1e-2 --hide-pairs 500 --seed S --hold 2 1`,
//! of which the plain rule repeats every line of the log. A run that stops leaves its weights and moments, and goes on from
//! them later bit for bit.

use super::rules::{Rule, Table};
use super::{HIDDEN, named};
use crate::data::{Divide, HALF, initial};
use crate::model::Shape;
use crate::recipe::{Recipe, Trainer};
use crate::{EVERY, Result, Run, SAMPLE, SCORE_WINDOWS, Then, answered, asked, scalars};
use kernite_cuda::Cuda;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

const BATCH: usize = 2048;
const EPOCHS: usize = 2000;
const RATE: f64 = 1e-2;
const DECAY: f64 = 1e-2;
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
        rate: RATE,
        decay: DECAY,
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

/// The cooldown of the recipe, a half cosine of the rate from its peak to 0, begun early.
#[derive(Clone, Copy)]
struct Cooldown {
    /// The last update at the peak rate.
    from: usize,
    updates: usize,
}

impl Cooldown {
    /// The rate of update `step` as a fraction of the peak.
    fn peak(self, step: usize) -> f64 {
        0.5 * (1.0 + (std::f64::consts::PI * (step - self.from) as f64 / self.updates as f64).cos())
    }
}

/// A model on the device in training.
pub struct Trained {
    model: Recipe,
    run: Run,
    data: Divide,
    cooldown: Option<Cooldown>,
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
        Ok(Trained { model, run, data: table.halves(seed, HIDDEN), cooldown: None, update })
    }

    /// 250 updates, and their mean training loss.
    pub fn go_on(&mut self) -> Result<f64> {
        let example = |i: usize| asked(self.data.seen[i], false);
        let (tokens, targets, mut hyper) = self.run.windows(self.data.seen.len(), example, self.update, EVERY);
        if let Some(cooldown) = self.cooldown {
            let steps = self.update + 1..=self.update + EVERY;
            hyper = steps.flat_map(|step| scalars(step, cooldown.peak(step), RATE, DECAY)).collect();
        }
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
    /// The shares right of the hidden pairs and of the other held-out triples that end it.
    hidden: f64,
    held: f64,
    standing: usize,
    /// The directory under that of the run in which a copy of it goes on, so that the run itself stays as it was left.
    into: Option<String>,
    /// The updates of a cooldown that begins where the copy does, and ends the run.
    cool: Option<usize>,
}

/// Trains one run from where it was left until it ends or the time is out; the updates it took.
fn train_one(cuda: &Cuda, rule: Rule, seed: u64, ends: &Ends, until: Instant) -> Result<usize> {
    let own = directory(rule, seed);
    let directory = ends.into.as_ref().map_or_else(|| own.clone(), |name| own.join(name));
    std::fs::create_dir_all(&directory)?;
    let left = std::fs::read_to_string(directory.join("state.txt")).unwrap_or_default();
    let words: Vec<&str> = left.split_whitespace().collect();
    if let [update, reason] = words[..]
        && (["hidden", "held", "standing", "cooled"].contains(&reason) || update.parse::<usize>()? >= ends.cap)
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
    let mut state = left_state(&directory)?;
    let from = directory.join("from.txt");
    if state.is_none() && ends.into.is_some() {
        state = left_state(&own)?;
        let (update, _) = state.as_ref().ok_or_else(|| format!("{} has no state to go on from", own.display()))?;
        std::fs::write(&from, format!("{update}\n"))?;
    }
    let mut trained = Trained::new(cuda, &table, seed, state)?;
    if let Some(updates) = ends.cool {
        let from = std::fs::read_to_string(&from)?.trim().parse()?;
        trained.cooldown = Some(Cooldown { from, updates });
    }
    let start = trained.update;
    let mut left_standstill = false;
    if start == 0 {
        append("train.log", &format!("# the rule {}, seed {seed}, by the recipe\n", rule.name()))?;
    } else {
        let log = std::fs::read_to_string(directory.join("train.log"));
        let log = log.or_else(|_| std::fs::read_to_string(own.join("train.log")))?;
        left_standstill = reports(&log).any(|report| report.right[1] >= STANDING);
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
        } else if ha >= ends.held {
            Some("held")
        } else if trained.cooldown.is_some_and(|cooldown| update >= cooldown.from + cooldown.updates) {
            Some("cooled")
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
    let mut ends = Ends { cap: 60_000, hidden: 0.9, held: f64::MAX, standing: usize::MAX, into: None, cool: None };
    let (mut minutes, mut runs) = (4.5, Vec::new());
    let mut words = args.iter();
    while let Some(word) = words.next() {
        let mut value = || words.next().ok_or_else(|| format!("why symmetry train: {word} needs a value"));
        match word.as_str() {
            "--minutes" => minutes = value()?.parse()?,
            "--cap" => ends.cap = value()?.parse()?,
            "--stop-hidden" => ends.hidden = value()?.parse()?,
            "--stop-held" => ends.held = value()?.parse()?,
            "--stop-standing" => ends.standing = value()?.parse()?,
            "--into" => ends.into = Some(value()?.clone()),
            "--cool" => ends.cool = Some(value()?.parse()?),
            other => runs.push(named(other)?),
        }
    }
    if ends.cool.is_some_and(|updates| updates == 0 || updates % EVERY > 0 || ends.into.is_none()) {
        return Err(format!("why symmetry train: --cool takes a multiple of {EVERY} updates, and --into").into());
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

/// A line of a log.
struct Logged {
    update: usize,
    /// The mean training loss since the last one.
    train: f64,
    /// The shares right of the triples trained on, of the other held-out ones and of the hidden pairs.
    right: [f64; 3],
    /// The mean loss on the hidden pairs.
    hidden_loss: f64,
}

fn reports(log: &str) -> impl Iterator<Item = Logged> {
    log.lines().filter_map(|line| {
        let words: Vec<&str> = line.split_whitespace().collect();
        let update = words.first()?.parse().ok()?;
        let after = |name: &str, place: usize| words[words.iter().position(|&word| word == name)? + place].parse().ok();
        Some(Logged {
            update,
            train: words[2].parse().ok()?,
            right: [after("seen", 3)?, after("held-out", 3)?, after("pairs", 3)?],
            hidden_loss: after("pairs", 1)?,
        })
    })
}

/// The loss on the hidden pairs at the exit, the first report with 10% of the other held-out triples right, below which a run adds
/// by a rule and above which by rote: the mark of the track `roads`, set there on ten other seeds before these rules were read by it.
const BY_RULE: f64 = 6.0;

/// `times RULE:SEED|LOG...`: the first reports above the accuracies named, how the run adds at its exit, and the last report.
pub fn times(args: &[String]) -> Result<()> {
    println!(
        "run | training loss below 4.2 | other held-out triples 4%, 10%, 90% | hidden pairs 10%, 50%, 90%, 99% | their loss at the exit, adds by | last report: update, seen, held-out, hidden | highest hidden"
    );
    for name in args {
        let path = if name.ends_with(".log") {
            PathBuf::from(name)
        } else {
            directory(named(name)?.0, named(name)?.1).join("train.log")
        };
        let log = std::fs::read_to_string(&path).map_err(|error| format!("{}: {error}", path.display()))?;
        let all: Vec<Logged> = reports(&log).collect();
        let first = |set: usize, share: f64| {
            all.iter().find(|report| report.right[set] >= share).map_or("-".into(), |report| report.update.to_string())
        };
        // Of the first updates the loss is that of the start, above 40, and not yet the 4.57 of a guess.
        let falls = all.iter().find(|report| report.update > 1000 && report.train < 4.2);
        let falls = falls.map_or("-".into(), |report| report.update.to_string());
        let exit = all.iter().find(|report| report.right[1] >= 0.1).map_or("-".into(), |report| {
            let loss = report.hidden_loss;
            format!("{loss:.2} {}", if loss < BY_RULE { "rule" } else { "rote" })
        });
        let Logged { update: last, right, .. } = all.last().ok_or("no report")?;
        let highest = all.iter().map(|report| report.right[2]).fold(0.0, f64::max);
        println!(
            "{name} | {falls} | {}, {}, {} | {}, {}, {}, {} | {exit} | {last}, {:.4}, {:.4}, {:.4} | {highest:.4}",
            first(1, 0.04),
            first(1, 0.1),
            first(1, 0.9),
            first(2, 0.1),
            first(2, 0.5),
            first(2, 0.9),
            first(2, 0.99),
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

    /// An early cooldown is the recipe's own, moved: that of a schedule ten times as long, from its peak to 0.
    #[test]
    fn a_cooldown_begun_early_is_that_of_the_recipe() {
        let early = Cooldown { from: 28_500, updates: 20_000 };
        for after in 1..=20_000 {
            assert_eq!(early.peak(28_500 + after), crate::warmed(180_000 + after, 200_000, 4_410));
        }
        assert_eq!(early.peak(48_500), 0.0);
    }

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
            let Logged { update, right: shares, .. } = recorded.next().ok_or("the log is short")?;
            assert_eq!((update, shares.map(|share| format!("{share:.4}"))), (whole.update, right));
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
