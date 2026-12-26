//! The track `batch-noise` of `experiments/capri_milli_convergence`: does training need the noise of the batches?
//!
//! `why batch-noise train --out DIR [--seed S] [--from DIR:UPDATE] [--windows W] [--passes K] [--draws KIND] [--order N]
//! [--only N] [--faster F] [--hold R] [--decay D] [--updates N] [--stop-at N] [--until held:A|pairs:A] [--every E] [--save-at N,N...]` trains as `recipe
//! --trainer fused --layers 4 --rate 1e-2 --decay 1e-2 --hide-pairs 500` does, with `K` passes of `W` windows an update, whose
//! mean gradient is that of all `K W` ([`Recipe::update_over`]), drawn by [`Draws`]. The schedule has 441,047 updates
//! whatever the windows. `--faster F` takes the decay away and holds the steps at `F` times their size against the
//! weights at the start, as `recipe --then-decay relative:F`. `--only N` trains on `N` triples of the training half and no others ([`some_of`]), so that
//! `--only N --windows N --draws cycle` has the whole gradient of its loss at every update and no noise. `--hold R` takes the decay away too and makes every update a
//! move of the table and the matrices by `R` of their size, in the direction that AdamW gives it ([`hold::held`]), and its lines end with
//! what fills AdamW's denominator squared at the report before, the draw and the gradient of the loss ([`hold::filling`]).
//!
//! The run ends at the first report above `--until`. Its lines are those of `recipe` with the root mean square of the table and the matrices, and how far the last update and the
//! last report's updates moved them against it. With `--draws fresh` and one pass of 2,048 windows it is `recipe`, bit for
//! bit.
//!
//! `why batch-noise read LOG...` prints the first reports above the accuracies that end the stages. `why batch-noise compare
//! held:A|pairs:A CONTROL KIND...`, each of the last a directory of runs `sSEED/train.log`, prints how many updates after its start
//! each run has its first report at the accuracy, that over the control's of the same seed from the same update on, the mean training loss, the
//! root mean square of a report's last update against the weights, the updates times its square, which is the road that the README's
//! model of a valley says a run has gone (an estimate from one update in each report), and the draw's share of what fills the denominator.
//!
//! `why batch-noise path ...` and `shares PATH.jsonl...` are in [`path`].

mod hold;
mod path;

use crate::data::{self, Divide, Random};
use crate::drift::saved;
use crate::model::Shape;
use crate::recipe::accumulate::Total;
use crate::recipe::{NONE, Recipe, Trainer};
use crate::{Phases, Result, SAMPLE, SCORE_WINDOWS, asked, scalars, size, wsd};
use kernite_cuda::Cuda;
use std::cell::RefCell;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// The updates of the plain recipe: 2,000 epochs of 2,048 windows.
const UPDATES: usize = 441_047;
const RATE: f64 = 1e-2;
const DECAY: f64 = 1e-2;
const HIDDEN: usize = 500;

/// How the windows of an update are drawn from the triples trained on.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Draws {
    /// Each by itself, with replacement, as `recipe` does, and each batch for so many updates in a row.
    Fresh(usize),
    /// Out of one shuffled list, cut in batches that cover it, the same batches in the same order for ever: the
    /// noise of a step stays, and its sum over a pass of the list is 0 but for the few triples that two batches share.
    Cycle,
    /// The same batches' places in a list that is shuffled anew before every pass of it: the noise still sums to 0 over a pass, and
    /// no batch and no order comes again.
    Epochs,
}

impl Draws {
    fn named(name: &str) -> Result<Self> {
        match name.split_once(':') {
            None if name == "fresh" => Ok(Self::Fresh(1)),
            None if name == "cycle" => Ok(Self::Cycle),
            None if name == "epochs" => Ok(Self::Epochs),
            Some(("repeat", times)) => Ok(Self::Fresh(times.parse::<usize>()?.max(1))),
            _ => Err(format!("batch-noise: --draws {name} is not known").into()),
        }
    }
}

/// The windows of every update.
struct Order {
    draws: Draws,
    order: u64,
    /// Windows of an update.
    windows: usize,
    /// The triples trained on, by the list of the cycle or of the first pass.
    list: Vec<u32>,
    /// The list of the pass that was asked for last, and which pass that is.
    pass: RefCell<(usize, Vec<u32>)>,
}

impl Order {
    fn new(draws: Draws, order: u64, windows: usize, count: usize) -> Self {
        let mut list: Vec<u32> = (0..count as u32).collect();
        Random(order ^ 0x6e6f697365).shuffle(&mut list);
        let pass = RefCell::new((0, list.clone()));
        Self { draws, order, windows, list, pass }
    }

    /// The updates until the batches come again.
    fn period(&self) -> usize {
        self.list.len().div_ceil(self.windows)
    }

    /// The triple of window `window` of update `step`, counted from 0.
    fn triple(&self, step: usize, window: usize) -> usize {
        let count = self.list.len();
        match self.draws {
            Draws::Fresh(times) => data::drawn(self.order, (step / times) as u64, self.windows, window, count),
            Draws::Cycle => {
                let start = step % self.period() * count / self.period();
                self.list[(start + window) % count] as usize
            }
            Draws::Epochs => {
                let (pass, batch) = (step / self.period(), step % self.period());
                let mut last = self.pass.borrow_mut();
                if last.0 != pass {
                    let mut list = self.list.clone();
                    Random(data::mix64(self.order ^ data::mix64(pass as u64))).shuffle(&mut list);
                    *last = (pass, list);
                }
                last.1[(batch * count / self.period() + window) % count] as usize
            }
        }
    }
}

/// A run of `train`.
struct Plan {
    seed: u64,
    from: Option<(PathBuf, usize)>,
    windows: usize,
    passes: usize,
    draws: Draws,
    order: Option<u64>,
    only: Option<usize>,
    faster: Option<f64>,
    hold: Option<f64>,
    decay: f64,
    updates: usize,
    stop_at: usize,
    until: Option<(String, f64)>,
    every: usize,
    save_at: Vec<usize>,
    out: PathBuf,
}

/// `DIR:UPDATE`.
fn place(value: &str) -> Result<(PathBuf, usize)> {
    let (dir, update) = value.rsplit_once(':').ok_or("batch-noise: a model is DIR:UPDATE")?;
    Ok((dir.into(), update.parse()?))
}

impl Plan {
    fn new(args: &[String]) -> Result<Self> {
        let mut plan = Plan {
            seed: 0,
            from: None,
            windows: 2048,
            passes: 1,
            draws: Draws::Fresh(1),
            order: None,
            only: None,
            faster: None,
            hold: None,
            decay: DECAY,
            updates: UPDATES,
            stop_at: usize::MAX,
            until: None,
            every: crate::EVERY,
            save_at: Vec::new(),
            out: PathBuf::new(),
        };
        for pair in args.chunks(2) {
            let [name, value] = pair else { return Err(format!("batch-noise: {} needs a value", pair[0]).into()) };
            match name.as_str() {
                "--seed" => plan.seed = value.parse()?,
                "--from" => plan.from = Some(place(value)?),
                "--windows" => plan.windows = value.parse()?,
                "--passes" => plan.passes = value.parse()?,
                "--draws" => plan.draws = Draws::named(value)?,
                "--order" => plan.order = Some(value.parse()?),
                "--only" => plan.only = Some(value.parse()?),
                "--faster" => plan.faster = Some(value.parse()?),
                "--hold" => plan.hold = Some(value.parse()?),
                "--decay" => plan.decay = value.parse()?,
                "--updates" => plan.updates = value.parse()?,
                "--stop-at" => plan.stop_at = value.parse()?,
                "--until" => {
                    let (name, share) = value.split_once(':').ok_or("batch-noise: --until takes held:A or pairs:A")?;
                    plan.until = Some((name.into(), share.parse()?));
                }
                "--every" => plan.every = value.parse()?,
                "--save-at" => {
                    plan.save_at = value.split(',').map(str::parse).collect::<std::result::Result<_, _>>()?
                }
                "--out" => plan.out = value.into(),
                other => return Err(format!("batch-noise: unknown option {other}").into()),
            }
        }
        if plan.out.as_os_str().is_empty() || plan.windows * plan.passes * plan.every == 0 {
            return Err("batch-noise: --out, and windows, passes and updates a report above 0".into());
        }
        if plan.hold.is_some() && (plan.faster.is_some() || plan.every < 2) {
            return Err("batch-noise: --hold is without --faster, and with 2 updates a report or more".into());
        }
        if plan.until.as_ref().is_some_and(|(name, _)| !["held", "pairs"].contains(&name.as_str())) {
            return Err("batch-noise: --until takes held:A or pairs:A".into());
        }
        Ok(plan)
    }
}

/// The shape of the study's runs.
fn shape() -> Shape {
    Shape::new(128, 4, 128, 4)
}

/// The windows and targets of `passes` passes for each of the updates after `step`, slot after slot.
fn windows_of(
    order: &Order,
    triples: &[data::Row],
    step: usize,
    updates: usize,
    passes: usize,
) -> (Vec<u32>, Vec<u32>) {
    let windows = order.windows / passes;
    let rows = 3 * windows;
    let (mut tokens, mut targets) = (vec![0; updates * passes * rows], vec![NONE; updates * passes * rows]);
    let slots = tokens.chunks_mut(rows).zip(targets.chunks_mut(rows));
    for (slot, (tokens, targets)) in slots.enumerate() {
        let (update, pass) = (slot / passes, slot % passes);
        for window in 0..windows {
            let (token, target) = asked(triples[order.triple(step + update, pass * windows + window)], false);
            for position in 0..3 {
                tokens[position * windows + window] = token[position];
                targets[position * windows + window] = target[position];
            }
        }
    }
    (tokens, targets)
}

/// `count` of `rows` drawn by `seed` without replacement, the same for every other setting of a run.
fn some_of(rows: &[data::Row], count: usize, seed: u64) -> Vec<data::Row> {
    let mut rows = rows.to_vec();
    Random(seed ^ 0x6f6e6c79).shuffle(&mut rows);
    rows.truncate(count);
    rows
}

/// The root mean square of `after − before` over that of `after`, over the table and the matrices.
fn moved(before: &[f32], after: &[f32]) -> f64 {
    let count = shape().gains();
    let moves: Vec<f32> = after[..count].iter().zip(&before[..count]).map(|(one, other)| one - other).collect();
    size(&moves) / size(&after[..count])
}

fn train(args: &[String]) -> Result<()> {
    let plan = Plan::new(args)?;
    std::fs::create_dir_all(&plan.out)?;
    std::fs::write(
        plan.out.join("command.txt"),
        format!("capri-milli-mixed why batch-noise train {}\n", args.join(" ")),
    )?;
    let commit = std::process::Command::new("git").args(["rev-parse", "HEAD"]).output()?;
    std::fs::write(plan.out.join("commit.txt"), commit.stdout)?;
    let mut log = std::fs::File::create(plan.out.join("train.log"))?;
    let mut say = |line: String| -> Result<()> {
        println!("{line}");
        Ok(writeln!(log, "{line}")?)
    };
    let shape = shape();
    let data = Divide::hiding(plan.seed, HIDDEN);
    let trained = plan.only.map_or(data.seen.clone(), |count| some_of(&data.seen, count, plan.seed));
    let order = Order::new(plan.draws, plan.order.unwrap_or(plan.seed), plan.windows * plan.passes, trained.len());
    let cuda = Cuda::new()?;
    let (weights, from) = match &plan.from {
        Some((dir, update)) => (saved(dir, shape, *update)?, *update),
        None => (data::initial(plan.seed as u32, shape), 0),
    };
    let first = size(&weights[..shape.gains()]);
    let slots = plan.every * plan.passes;
    let mut model =
        Recipe::new(&cuda, shape, &weights, plan.windows, SCORE_WINDOWS, slots)?.with_trainer(Trainer::Fused);
    let mut total = Total::new(&cuda, &model)?;
    say(format!(
        "# batch-noise: seed {}, from update {from}, {} windows an update in {} passes, {:?} by {}, decay {}, faster {:?}, held at {:?}, on {} triples, the batches come \
         again after {} updates if cycled",
        plan.seed,
        order.windows,
        plan.passes,
        plan.draws,
        order.order,
        plan.decay,
        plan.faster,
        plan.hold,
        trained.len(),
        order.period()
    ))?;
    let mut phases = Phases { first: false, learned: 1.0, switched: 0 };
    let (start, mut step, mut before) = (Instant::now(), from, weights);
    let last = plan.updates.min(plan.stop_at);
    while step < last {
        let updates = plan.every.min(last - step);
        let (tokens, targets) = windows_of(&order, &trained, step, updates, plan.passes);
        let decay = if plan.faster.or(plan.hold).is_some() { 0.0 } else { plan.decay };
        let hyper = |by: f64| -> Vec<f32> {
            let one = |update: usize| {
                let [shrink, rate, root] = scalars(update - from, wsd(update, plan.updates), RATE, decay);
                [shrink, (f64::from(rate) * by) as f32, root]
            };
            (step + 1..=step + updates).flat_map(one).collect()
        };
        model.load(&tokens, &targets, &hyper(plan.faster.unwrap_or(1.0)))?;
        if let Some(times) = plan.faster {
            model.load_hyper_of_weights(&hyper(times * size(&before[..shape.gains()]) / first))?;
        }
        let filled = match plan.hold {
            Some(_) if step > from && updates > 1 => {
                Some(hold::filling_of(&mut model, plan.passes, step - from, &mut total)?)
            }
            _ => None,
        };
        let mut last_but_one = before.clone();
        for update in 0..updates {
            if update + 1 == updates && plan.hold.is_none() {
                last_but_one = model.weights()?;
            }
            let slots = update * plan.passes..(update + 1) * plan.passes;
            if plan.passes == 1 {
                model.update(update)?
            } else {
                model.update_over(slots, update, &mut total)?
            }
            if let Some(share) = plan.hold {
                let mut after = model.weights()?;
                hold::held(&last_but_one, &mut after, share);
                model.place(&after)?;
                if update + 1 < updates {
                    last_but_one = after;
                }
            }
        }
        step += updates;
        let after = model.weights()?;
        let loss = model.train_loss()? / (updates * order.windows) as f64;
        let (line, held) = phases.scores(&mut model, &data, SAMPLE, step)?;
        let (one, all) = (moved(&last_but_one, &after), moved(&before, &after));
        let filled = filled.map_or(String::new(), |[draw, rest]| format!("  draw {draw:.4} rest {rest:.4}"));
        say(format!(
            "{step:6}  train {loss:.4}  {line}  size {:.4} one {one:.3e} all {all:.3e}{filled}  {:6.1} s",
            size(&after[..shape.gains()]),
            start.elapsed().as_secs_f64()
        ))?;
        before = after;
        if plan.save_at.contains(&step) {
            crate::saved_with_hidden_pairs(&plan.out, shape, plan.seed, HIDDEN, step, &model)?;
        }
        let pairs = Report::read(&line).map_or(0.0, |report| report.pairs);
        if plan
            .until
            .as_ref()
            .is_some_and(|(name, share)| if name == "held" { held >= *share } else { pairs >= *share })
        {
            break;
        }
    }
    say(format!("ended after update {step}, {:.1} s", start.elapsed().as_secs_f64()))
}

/// What a line of a log says.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Report {
    update: usize,
    loss: f64,
    held: f64,
    pairs: f64,
    /// How far the last update moved the weights against their size, 0 of a log of `recipe`.
    one: f64,
    /// What filled the denominator, the draw and the gradient of the loss, 0 of a run that did not read it.
    filled: [f64; 2],
}

impl Report {
    /// The report of `line`, whose update and training loss are 0 if it has none.
    fn read(line: &str) -> Option<Self> {
        let words: Vec<&str> = line.split_whitespace().collect();
        let after = |name: &str, more: usize| -> Option<f64> {
            words.get(words.iter().position(|word| *word == name)? + more)?.parse().ok()
        };
        Some(Self {
            update: words.first()?.parse().unwrap_or(0),
            loss: after("train", 1).unwrap_or(0.0),
            held: after("held-out", 3)?,
            pairs: after("pairs", 3).unwrap_or(0.0),
            one: after("one", 1).unwrap_or(0.0),
            filled: ["draw", "rest"].map(|name| after(name, 1).unwrap_or(0.0)),
        })
    }
}

/// The accuracies that end the stages: the other held-out triples' or the hidden pairs'.
const ENDS: [(&str, f64); 6] =
    [("held", 0.04), ("held", 0.5), ("held", 0.9), ("pairs", 0.1), ("pairs", 0.5), ("pairs", 0.99)];

/// The first report at or above each of [`ENDS`].
fn ends(reports: &[Report]) -> [Option<usize>; 6] {
    ENDS.map(|(name, share)| {
        let above = |report: &&Report| if name == "held" { report.held >= share } else { report.pairs >= share };
        reports.iter().find(above).map(|report| report.update)
    })
}

/// `read LOG...`
fn read(logs: &[String]) -> Result<()> {
    println!("{:58}  held 4%    50%    90%  pairs 10%    50%    99%   last  mean loss", "log");
    for log in logs {
        let text = std::fs::read_to_string(log)?;
        let reports: Vec<Report> = text.lines().filter_map(Report::read).filter(|report| report.update > 0).collect();
        let Some(last) = reports.last() else { continue };
        let firsts: String = ends(&reports)
            .iter()
            .map(|end| format!(" {:>6}", end.map_or("-".into(), |update| update.to_string())))
            .collect();
        let loss = reports.iter().map(|report| report.loss).sum::<f64>() / reports.len() as f64;
        let name = Path::new(log).parent().unwrap_or(Path::new(log)).display().to_string();
        println!("{name:58} {firsts} {:>6}  {loss:.4}", last.update);
    }
    Ok(())
}

/// A run as `compare` sees it.
struct Outcome {
    seed: String,
    /// The update it starts from.
    from: usize,
    /// The update of the end asked for, or none.
    end: Option<usize>,
    /// The update of its last report.
    last: usize,
    /// The mean training loss.
    loss: f64,
    /// The mean square of an update's move against the weights, to the end asked for or the last report.
    square: f64,
    /// The draw's share of what filled AdamW's denominator squared, not a number if it was not read.
    draw: f64,
}

/// The first number after `words` in `text`.
fn number_after(text: &str, words: &str) -> Option<usize> {
    let rest = &text[text.find(words)? + words.len()..];
    rest.split(|letter: char| !letter.is_ascii_digit()).find(|word| !word.is_empty())?.parse().ok()
}

/// The runs under `directory`, by seed.
fn outcomes(directory: &Path, name: &str, share: f64) -> Result<Vec<Outcome>> {
    let mut all = Vec::new();
    for entry in std::fs::read_dir(directory)? {
        let entry = entry?;
        let Ok(text) = std::fs::read_to_string(entry.path().join("train.log")) else { continue };
        let from = text.lines().next().and_then(|line| number_after(line, "from update")).unwrap_or(0);
        let reports: Vec<Report> = text.lines().filter_map(Report::read).filter(|report| report.update > 0).collect();
        let Some(last) = reports.last() else { continue };
        let above = |report: &Report| (if name == "held" { report.held } else { report.pairs }) >= share;
        let end = reports.iter().position(above);
        let way = &reports[..end.map_or(reports.len(), |end| end + 1)];
        let mean = |of: fn(&Report) -> f64| way.iter().map(of).sum::<f64>() / way.len() as f64;
        let [draw, rest] = [mean(|report| report.filled[0]), mean(|report| report.filled[1])];
        all.push(Outcome {
            seed: entry.file_name().to_string_lossy().into_owned(),
            from,
            end: end.map(|end| reports[end].update),
            last: last.update,
            loss: mean(|report| report.loss),
            square: mean(|report| report.one.powi(2)),
            draw: draw / (draw + rest),
        });
    }
    all.sort_by(|one, other| one.seed.cmp(&other.seed));
    Ok(all)
}

/// `compare held:A|pairs:A CONTROL KIND...`
fn compare(args: &[String]) -> Result<()> {
    let [end, control, kinds @ ..] = args else {
        return Err("usage: why batch-noise compare held:A|pairs:A CONTROL KIND...".into());
    };
    let (name, share) = end.split_once(':').ok_or("batch-noise: an end is held:A or pairs:A")?;
    let share: f64 = share.parse()?;
    let controls = outcomes(Path::new(control), name, share)?;
    for kind in std::iter::once(control).chain(kinds) {
        let mut logarithms = Vec::new();
        println!("{kind}");
        for run in outcomes(Path::new(kind), name, share)? {
            let Some(control) = controls.iter().find(|control| control.seed == run.seed) else { continue };
            // A run that was given up counts as longer than it was, and is not in the mean.
            let length = run.end.unwrap_or(run.last) - run.from;
            let wait = format!("{}{length}", if run.end.is_some() { "" } else { ">" });
            // The control may start earlier: its wait counts from the update that the run starts from.
            let control = control.end.and_then(|end| end.checked_sub(run.from)).filter(|wait| *wait > 0);
            let ratio = run.end.and(control).map(|control| length as f64 / control as f64);
            logarithms.extend(ratio.map(f64::ln));
            let ratio = ratio.map_or("-".into(), |ratio| format!("{ratio:.2}"));
            println!(
                "  {:6} {wait:>7}  {ratio:>5}  loss {:.4}  one {:.2e}  road {:.4}  draw {:.2}",
                run.seed,
                run.loss,
                run.square.sqrt(),
                run.square * length as f64,
                run.draw
            );
        }
        let count = logarithms.len() as f64;
        let mean = logarithms.iter().sum::<f64>() / count;
        let spread = (logarithms.iter().map(|one| (one - mean).powi(2)).sum::<f64>() / (count - 1.0)).sqrt();
        logarithms.sort_by(f64::total_cmp);
        let median = if logarithms.is_empty() {
            f64::NAN
        } else {
            (logarithms[(logarithms.len() - 1) / 2] + logarithms[logarithms.len() / 2]) / 2.0
        };
        println!(
            "  {count} ratios: median {:.2}, geometric mean {:.2}, spread by a factor {:.2}",
            median.exp(),
            mean.exp(),
            spread.exp()
        );
    }
    Ok(())
}

pub fn run(args: &[String]) -> Result<()> {
    match args.split_first() {
        Some((mode, rest)) if mode == "train" => train(rest),
        Some((mode, rest)) if mode == "read" => read(rest),
        Some((mode, rest)) if mode == "compare" => compare(rest),
        Some((mode, rest)) if mode == "path" => path::path(rest),
        Some((mode, rest)) if mode == "shares" => path::shares(rest),
        _ => Err(
            "usage: why batch-noise train ... | read LOG... | compare END CONTROL KIND... | path ... | shares FILE..."
                .into(),
        ),
    }
}

#[cfg(test)]
mod tests;
