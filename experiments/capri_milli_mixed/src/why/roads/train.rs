//! `why roads train PLAN OUT SECONDS`: the runs of `PLAN`, one a line, one after another, each to its exit from the
//! standstill, its reports to `OUT/LABEL.log`. A run that has its log is done, and none starts later than `SECONDS`
//! after the first, so that a plan can take several turns on the GPU.
//!
//! A line is `LABEL start=START split=SEED order=ORDER [stop=exit|road|never] [limit=N] [save=N,N...]`:
//!
//! - `START` is `SEED`, the first weights of that seed, then any of `~SIZE:DRAW`, every weight of the table and the
//!   matrices times `1 + SIZE · g`, `g` a normal draw of the seed `DRAW`, and `+PART:SEED`, a part of [`parts`] taken
//!   from another seed's first weights;
//! - `split` is the seed of the halves and of their hidden pairs;
//! - `ORDER` is `SEED`, what the batches are drawn by, then any of `@N:SEED`, another seed after update `N`;
//! - the run ends at its exit, or where the late rule names its road, or at `limit`, 60,000 unless given.
//!
//! The recipe is that of the cohort, trained by the fused trainer, so that the run of one seed for all three is the
//! cohort's bit for bit.

use super::reports;
use crate::data::{Divide, Random, initial};
use crate::model::Shape;
use crate::recipe::{Recipe, Trainer};
use crate::{EVERY, Phases, Result, Run, SAMPLE, SCORE_WINDOWS, Then, asked, saved};
use kernite_cuda::Cuda;
use std::ops::Range;
use std::path::Path;
use std::time::Instant;

const BATCH: usize = 2048;
const EPOCHS: usize = 2000;
const RATE: f64 = 1e-2;
const DECAY: f64 = 1e-2;
const HIDDEN: usize = 500;
const LIMIT: usize = 60_000;

/// Where a run ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stop {
    Exit,
    Road,
    Never,
}

/// A line of a plan.
#[derive(Clone, Debug, PartialEq)]
pub struct Planned {
    pub label: String,
    pub start: String,
    pub split: u64,
    /// After which update which seed draws the batches, the first after 0.
    orders: Vec<(usize, u64)>,
    stop: Stop,
    limit: usize,
    save: Vec<usize>,
}

/// The ranges of weights that `name` names: the table's `rows`, a matrix of a block (`query0`, `key0`, `value0`, `out0`,
/// `up0`, `down0`), `attention0`, `ffn0` and `block0`, and without a number those of every block.
pub fn parts(shape: Shape, name: &str) -> Result<Vec<Range<usize>>> {
    let digits = name.len() - name.trim_end_matches(|letter: char| letter.is_ascii_digit()).len();
    let (kind, block) = name.split_at(name.len() - digits);
    let blocks = if block.is_empty() { 0..shape.layers } else { block.parse()?..block.parse::<usize>()? + 1 };
    if blocks.end > shape.layers {
        return Err(format!("why roads: no block {block}").into());
    }
    let range = |l: usize| -> Result<Range<usize>> {
        Ok(match kind {
            "query" => shape.q(l)..shape.k(l),
            "key" => shape.k(l)..shape.v(l),
            "value" => shape.v(l)..shape.out(l),
            "out" => shape.out(l)..shape.up(l),
            "up" => shape.up(l)..shape.down(l),
            "down" => shape.down(l)..shape.q(l + 1),
            "attention" => shape.q(l)..shape.up(l),
            "ffn" => shape.up(l)..shape.q(l + 1),
            "block" => shape.q(l)..shape.q(l + 1),
            other => return Err(format!("why roads: no part {other}").into()),
        })
    };
    if name == "rows" { Ok(vec![0..shape.q(0)]) } else { blocks.map(range).collect() }
}

/// The first weights that `text` names; see the module.
pub fn start(text: &str, shape: Shape) -> Result<Vec<f32>> {
    let base = text.split(['~', '+']).next().unwrap_or_default();
    let mut weights = initial(base.parse()?, shape);
    let mut rest = &text[base.len()..];
    while !rest.is_empty() {
        let end = rest[1..].find(['~', '+']).map_or(rest.len(), |at| at + 1);
        let (one, after) = rest.split_at(end);
        let (what, seed) = one[1..].split_once(':').ok_or(format!("why roads: {one} needs a seed"))?;
        if one.starts_with('~') {
            let size: f64 = what.parse()?;
            let draws = Random(seed.parse::<u64>()? ^ 0x726f616473000003).normals(shape.gains(), size);
            weights.iter_mut().zip(draws).for_each(|(weight, draw)| *weight *= 1.0 + draw);
        } else {
            let other = initial(seed.parse()?, shape);
            parts(shape, what)?.into_iter().for_each(|range| weights[range.clone()].copy_from_slice(&other[range]));
        }
        rest = after;
    }
    Ok(weights)
}

impl Planned {
    /// The run of a line, or nothing of an empty one or a comment.
    fn of(line: &str) -> Result<Option<Self>> {
        let mut words = line.split('#').next().unwrap_or_default().split_whitespace();
        let Some(label) = words.next() else { return Ok(None) };
        let mut planned = Planned {
            label: label.into(),
            start: String::new(),
            split: 0,
            orders: Vec::new(),
            stop: Stop::Exit,
            limit: LIMIT,
            save: Vec::new(),
        };
        let mut split = None;
        for word in words {
            match word.split_once('=').ok_or(format!("why roads: {word} is no NAME=VALUE"))? {
                ("start", value) => planned.start = value.into(),
                ("split", value) => split = Some(value.parse()?),
                ("order", value) => {
                    for (at, piece) in value.split('@').enumerate() {
                        let (after, seed) = if at == 0 {
                            ("0", piece)
                        } else {
                            piece.split_once(':').ok_or("why roads: order takes @N:SEED")?
                        };
                        planned.orders.push((after.parse()?, seed.parse()?));
                    }
                }
                ("stop", "exit") => planned.stop = Stop::Exit,
                ("stop", "road") => planned.stop = Stop::Road,
                ("stop", "never") => planned.stop = Stop::Never,
                ("limit", value) => planned.limit = value.parse()?,
                ("save", value) => {
                    planned.save = value.split(',').map(str::parse).collect::<std::result::Result<_, _>>()?
                }
                (name, value) => return Err(format!("why roads: {name}={value} is not known").into()),
            }
        }
        planned.split = split.ok_or("why roads: a run needs split=")?;
        let updates =
            planned.orders.iter().map(|order| order.0).chain(planned.save.iter().copied()).chain([planned.limit]);
        if planned.start.is_empty()
            || planned.orders.is_empty()
            || updates.into_iter().any(|update| update % EVERY != 0)
        {
            return Err(format!(
                "why roads: {line} needs start= and order=, and updates that are multiples of {EVERY}"
            )
            .into());
        }
        Ok(Some(planned))
    }

    /// The seed that draws the batches of the updates after `step`.
    fn order(&self, step: usize) -> u64 {
        self.orders.iter().rfind(|(after, _)| *after <= step).expect("an order after update 0").1
    }
}

/// The runs of a plan.
pub fn plan(path: &Path) -> Result<Vec<Planned>> {
    let text = std::fs::read_to_string(path).map_err(|error| format!("{}: {error}", path.display()))?;
    text.lines().filter_map(|line| Planned::of(line).transpose()).collect()
}

/// Trains one run: its reports.
fn trained(cuda: &Cuda, planned: &Planned, out: &Path) -> Result<String> {
    let shape = Shape::new(128, 4, 128, 4).check()?;
    let data = Divide::hiding(planned.split, HIDDEN);
    let half = data.seen.len();
    let weights = start(&planned.start, shape)?;
    let mut model = Recipe::new(cuda, shape, &weights, BATCH, SCORE_WINDOWS, EVERY)?.with_trainer(Trainer::Fused);
    let mut run = Run {
        seed: 0,
        batch: BATCH,
        updates: (EPOCHS * half).div_ceil(BATCH),
        longer: 0,
        warmup: None,
        rate: RATE,
        decay: DECAY,
        decay_until: usize::MAX,
        then: Then::Nothing,
        fewer: None,
        order: 0,
        from: 0,
        trainer: Trainer::Fused,
    };
    let mut phases = Phases { first: false, learned: 1.0, switched: 0 };
    let (mut log, mut found) = (String::new(), Vec::new());
    for step in (0..planned.limit).step_by(EVERY) {
        if planned.save.contains(&step) {
            saved(&out.join(&planned.label), shape, planned.split, HIDDEN, step, &model)?;
        }
        let ended = match planned.stop {
            Stop::Exit => reports::leaving(&found).is_some(),
            Stop::Road => reports::without_table(&found).is_some(),
            Stop::Never => false,
        };
        if ended {
            break;
        }
        run.order = planned.order(step);
        let (tokens, targets, hyper) = run.windows(half, |i| asked(data.seen[i], false), step, EVERY);
        model.load(&tokens, &targets, &hyper)?;
        (0..EVERY).try_for_each(|j| model.update(j))?;
        let train = model.train_loss()? / (EVERY * BATCH) as f64;
        let line = phases.scores(&mut model, &data, SAMPLE, step + EVERY)?.0;
        let line = format!("{:6}  train {train:.4}  {line}\n", step + EVERY);
        found.extend(reports::parsed(&line));
        log += &line;
    }
    Ok(log)
}

pub fn run(args: &[String]) -> Result<()> {
    let [path, out, seconds] = args else { return Err("usage: why roads train PLAN OUT SECONDS".into()) };
    let (runs, out, seconds) = (plan(Path::new(path))?, Path::new(out), seconds.parse::<f64>()?);
    std::fs::create_dir_all(out)?;
    let commit = std::process::Command::new("git").args(["rev-parse", "HEAD"]).output()?.stdout;
    let commit = String::from_utf8_lossy(&commit).trim().to_string();
    let (cuda, clock) = (Cuda::new()?, Instant::now());
    for (at, planned) in runs.iter().enumerate() {
        let log = out.join(format!("{}.log", planned.label));
        if log.exists() {
            continue;
        }
        if clock.elapsed().as_secs_f64() > seconds {
            println!("out of time with {} of {} runs looked at", at, runs.len());
            return Ok(());
        }
        let before = clock.elapsed().as_secs_f64();
        let lines = trained(&cuda, planned, out)?;
        let last = lines.lines().last().unwrap_or_default().to_string();
        std::fs::write(&log, format!("# why roads train, commit {commit}: {planned:?}\n{lines}"))?;
        println!("{}  {last}  {:.1} s", planned.label, clock.elapsed().as_secs_f64() - before);
    }
    println!("every run of the plan is done");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_of_a_plan_says_what_it_says() {
        let planned = Planned::of("b1-AAB start=100~1e-4:7+ffn0:101 split=100 order=100@5000:101 limit=40000 # why")
            .unwrap()
            .unwrap();
        assert_eq!(
            (planned.label.as_str(), planned.split, planned.limit, planned.stop),
            ("b1-AAB", 100, 40_000, Stop::Exit)
        );
        assert_eq!([0, 4750, 5000, 9000].map(|step| planned.order(step)), [100, 100, 101, 101]);
        assert_eq!(Planned::of("  # nothing").unwrap(), None);
        for wrong in [
            "x start=1 order=1",
            "x split=1 order=1",
            "x start=1 split=1 order=1@5001:2",
            "x start=1 split=1 order=1 rate=2",
        ] {
            assert!(Planned::of(wrong).is_err(), "{wrong}");
        }
    }

    /// A start is the seeds' weights it names, part by part, and a shaken one stays near.
    #[test]
    fn a_start_is_put_together_of_the_parts_named() {
        let shape = Shape::new(128, 4, 128, 4);
        let (first, second) = (initial(1, shape), initial(2, shape));
        assert_eq!(start("1", shape).unwrap(), first);
        let mixed = start("1+ffn2:2+rows:2", shape).unwrap();
        for at in 0..shape.gains() {
            let of_second = at < shape.q(0) || (shape.up(2)..shape.q(3)).contains(&at);
            assert_eq!(mixed[at], if of_second { second[at] } else { first[at] }, "{at}");
        }
        assert_eq!(start("1+rows:2+block:2", shape).unwrap(), second);
        assert_eq!(start("1+rows:2+attention:2+ffn:2", shape).unwrap(), second);
        let all =
            ["query", "key", "value", "out", "up", "down"].iter().map(|name| format!("+{name}:2")).collect::<String>();
        assert_eq!(start(&format!("1+rows:2{all}"), shape).unwrap(), second);
        let shaken = start("1~1e-4:9", shape).unwrap();
        let change = |values: &[f32]| values.iter().zip(&first).map(|(a, b)| f64::from(a - b).powi(2)).sum::<f64>();
        let size = first[..shape.gains()].iter().map(|&weight| f64::from(weight).powi(2)).sum::<f64>();
        assert!(((change(&shaken) / size).sqrt() / 1e-4 - 1.0).abs() < 0.02);
        assert_ne!(start("1~1e-4:9", shape).unwrap(), start("1~1e-4:8", shape).unwrap());
        assert!(start("1+ffn4:2", shape).is_err() && start("1+nothing:2", shape).is_err());
    }
}
