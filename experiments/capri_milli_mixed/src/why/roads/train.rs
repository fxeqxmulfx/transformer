//! `why roads train PLAN OUT SECONDS`: the runs of `PLAN`, one a line, one after another, each to its exit from the
//! standstill, its reports to `OUT/LABEL.log`. A run that has its log is done, and none starts later than `SECONDS`
//! after the first, so that a plan can take several turns on the GPU.
//!
//! A line is `LABEL start=START split=SEED order=ORDER [data=DATA] [stop=exit|told|road|never] [limit=N]
//! [save=N,N...,end]`:
//!
//! - `START` is `SOURCE`, then any of `~SIZE:DRAW`, every weight of the table and the matrices times `1 + SIZE · g`,
//!   `g` a normal draw of the seed `DRAW`, and `+PART:SOURCE`, a part of [`parts`] taken from other weights. A `SOURCE`
//!   is a seed, for its first weights, or `DIR@N`, for those that a run saved to `DIR` at update `N`. The run goes on
//!   from the update of the first source, with AdamW's moments at 0;
//! - `split` is the seed of the halves and of their hidden pairs;
//! - `ORDER` is `SEED`, what the batches are drawn by, then any of `@N:SEED`, another seed after update `N`;
//! - `DATA` is what they are drawn from, `half` unless given, then any of `@N:DATA`; see [`Drawn`];
//! - the run ends at its exit, with `told` also where a rote road is told before it, or where the late rule names its road, or at `limit`,
//!   60,000 unless given;
//! - `save` names updates to save the weights at, to `OUT/LABEL`, and `end` the last one.
//!
//! The recipe is that of the cohort, trained by the fused trainer, so that the run of one seed for all three is the
//! cohort's bit for bit.

use super::reports;
use crate::data::{Divide, Random, Row, initial};
use crate::model::{P, Shape};
use crate::recipe::{Recipe, Trainer};
use crate::{EVERY, Phases, Result, Run, SAMPLE, SCORE_WINDOWS, Then, answered, asked, saved_with_hidden_pairs};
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
    /// Its exit, or before it the report that tells a rote road; see [`reports::told`].
    Told,
    Road,
    Never,
}

/// The triples that the batches are drawn from, none of a hidden pair and none of the held-out ones that the reports
/// score.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Drawn {
    /// `half`, the seen half of the split, or `half/K`, the first of `K` equal parts of it.
    Half(usize),
    /// `swapped/P`, the half with the last `P` percent of it taken out and as many of the others put in.
    Swapped(usize),
    /// `without/N`, the half but for every triple of `N` of the pairs `(a, b)`, `a` and `b` not 0: divisions that are
    /// not trained on. The reports score held-out triples of theirs apart, as `absent`.
    Without(usize),
    /// `others`, the held-out triples: a run that has seen the half has none of them by rote.
    Others,
    /// `all`, both: 93% of the table.
    All,
}

/// A line of a plan.
#[derive(Clone, Debug, PartialEq)]
pub struct Planned {
    pub label: String,
    pub start: String,
    pub split: u64,
    /// After which update which seed draws the batches, the first after 0, and what they are drawn from.
    orders: Vec<(usize, u64)>,
    data: Vec<(usize, Drawn)>,
    stop: Stop,
    limit: usize,
    save: Vec<usize>,
    save_end: bool,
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
    if name == "rows" { Ok(std::iter::once(0..shape.q(0)).collect()) } else { blocks.map(range).collect() }
}

/// The weights of a source, a seed or `DIR@N`, and the update that they are of.
fn source(text: &str, shape: Shape) -> Result<(Vec<f32>, usize)> {
    match text.rsplit_once('@') {
        None => Ok((initial(text.parse()?, shape), 0)),
        Some((dir, update)) => {
            let update = update.parse()?;
            let weights = crate::drift::saved(Path::new(dir), shape, update);
            Ok((weights.map_err(|error| format!("{text}: {error}"))?, update))
        }
    }
}

/// The weights that `text` names, and the update that the run goes on from; see the module.
pub fn start(text: &str, shape: Shape) -> Result<(Vec<f32>, usize)> {
    let base = text.split(['~', '+']).next().unwrap_or_default();
    let (mut weights, from) = source(base, shape)?;
    let mut rest = &text[base.len()..];
    while !rest.is_empty() {
        let end = rest[1..].find(['~', '+']).map_or(rest.len(), |at| at + 1);
        let (one, after) = rest.split_at(end);
        let (what, of) = one[1..].split_once(':').ok_or(format!("why roads: {one} needs a seed"))?;
        if one.starts_with('~') {
            let size: f64 = what.parse()?;
            let draws = Random(of.parse::<u64>()? ^ 0x726f616473000003).normals(shape.gains(), size);
            weights.iter_mut().zip(draws).for_each(|(weight, draw)| *weight *= 1.0 + draw);
        } else {
            let other = source(of, shape)?.0;
            parts(shape, what)?.into_iter().for_each(|range| weights[range.clone()].copy_from_slice(&other[range]));
        }
        rest = after;
    }
    Ok((weights, from))
}

/// `FIRST@N:NEXT@N:NEXT...`, each read by `read`, with the updates that they hold after.
fn sequence<T>(text: &str, read: impl Fn(&str) -> Result<T>) -> Result<Vec<(usize, T)>> {
    let mut found = Vec::new();
    for (at, piece) in text.split('@').enumerate() {
        let (after, what) =
            if at == 0 { ("0", piece) } else { piece.split_once(':').ok_or("why roads: @N needs :VALUE")? };
        found.push((after.parse()?, read(what)?));
    }
    Ok(found)
}

/// What of a sequence holds in the updates after `step`.
fn holding<T: Copy>(sequence: &[(usize, T)], step: usize) -> T {
    sequence.iter().rfind(|(after, _)| *after <= step).expect("a first one, after update 0").1
}

/// The index of the pair `(a, b)` of a triple.
fn division(&[a, b, _, _]: &Row) -> usize {
    a as usize * P + b as usize
}

/// Whether each pair `(a, b)` is one of the `count` that `split` draws from the 9,216 with neither 0.
fn absent(split: u64, count: usize) -> Vec<bool> {
    let mut pairs: Vec<usize> = (1..P).flat_map(|a| (1..P).map(move |b| a * P + b)).collect();
    Random(split ^ 0x726f616473000004).shuffle(&mut pairs);
    let mut marks = vec![false; P * P];
    pairs[..count].iter().for_each(|&pair| marks[pair] = true);
    marks
}

impl Drawn {
    fn of(text: &str) -> Result<Self> {
        match text {
            "half" => Ok(Drawn::Half(1)),
            "others" => Ok(Drawn::Others),
            "all" => Ok(Drawn::All),
            other if other.starts_with("without/") => Ok(Drawn::Without(other["without/".len()..].parse()?)),
            other => match other.strip_prefix("half/").map(str::parse) {
                Some(Ok(parts)) if parts > 0 => Ok(Drawn::Half(parts)),
                _ if other.starts_with("swapped/") => match other["swapped/".len()..].parse() {
                    Ok(percent) if percent <= 80 => Ok(Drawn::Swapped(percent)),
                    _ => Err(format!("why roads: {other} is not up to 80 percent").into()),
                },
                _ => Err(format!("why roads: no data {other}").into()),
            },
        }
    }

    fn rows(self, data: &Divide, split: u64) -> Vec<Row> {
        let others = || &data.held[SAMPLE..data.held.len() - data.hidden.len()];
        match self {
            Drawn::Half(parts) => data.seen[..data.seen.len() / parts].to_vec(),
            Drawn::Swapped(percent) => {
                let out = data.seen.len() * percent / 100;
                data.seen[..data.seen.len() - out].iter().chain(&others()[..out]).copied().collect()
            }
            Drawn::Without(count) => {
                let absent = absent(split, count);
                data.seen.iter().copied().filter(|row| !absent[division(row)]).collect()
            }
            Drawn::Others => others().to_vec(),
            Drawn::All => data.seen.iter().chain(others()).copied().collect(),
        }
    }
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
            data: vec![(0, Drawn::Half(1))],
            stop: Stop::Exit,
            limit: LIMIT,
            save: Vec::new(),
            save_end: false,
        };
        let mut split = None;
        for word in words {
            match word.split_once('=').ok_or(format!("why roads: {word} is no NAME=VALUE"))? {
                ("start", value) => planned.start = value.into(),
                ("split", value) => split = Some(value.parse()?),
                ("order", value) => planned.orders = sequence(value, |seed| Ok(seed.parse()?))?,
                ("data", value) => planned.data = sequence(value, Drawn::of)?,
                ("stop", "exit") => planned.stop = Stop::Exit,
                ("stop", "told") => planned.stop = Stop::Told,
                ("stop", "road") => planned.stop = Stop::Road,
                ("stop", "never") => planned.stop = Stop::Never,
                ("limit", value) => planned.limit = value.parse()?,
                ("save", value) => {
                    for update in value.split(',') {
                        match update {
                            "end" => planned.save_end = true,
                            update => planned.save.push(update.parse()?),
                        }
                    }
                }
                (name, value) => return Err(format!("why roads: {name}={value} is not known").into()),
            }
        }
        planned.split = split.ok_or("why roads: a run needs split=")?;
        let mut updates = planned.orders.iter().map(|order| order.0).chain(planned.data.iter().map(|data| data.0));
        let whole = updates.all(|update| update.is_multiple_of(EVERY))
            && planned.save.iter().all(|update| update.is_multiple_of(EVERY));
        if planned.start.is_empty() || planned.orders.is_empty() || !whole || !planned.limit.is_multiple_of(EVERY) {
            return Err(
                format!("why roads: {line} needs start=, order=, and updates that are multiples of {EVERY}").into()
            );
        }
        Ok(Some(planned))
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
    let (weights, from) = start(&planned.start, shape)?;
    if !from.is_multiple_of(EVERY) {
        return Err(format!("why roads: update {from} is no multiple of {EVERY}").into());
    }
    let mut model = Recipe::new(cuda, shape, &weights, BATCH, SCORE_WINDOWS, EVERY)?.with_trainer(Trainer::Fused);
    let mut run = Run {
        seed: 0,
        batch: BATCH,
        updates: (EPOCHS * data.seen.len()).div_ceil(BATCH),
        longer: 0,
        warmup: None,
        rate: RATE,
        decay: DECAY,
        decay_until: usize::MAX,
        then: Then::Nothing,
        fewer: None,
        order: 0,
        from,
        trainer: Trainer::Fused,
    };
    let mut phases = Phases { first: false, learned: 1.0, switched: 0 };
    let (mut log, mut found) = (String::new(), Vec::new());
    let mut drawn = holding(&planned.data, from);
    let mut rows = drawn.rows(&data, planned.split);
    // The held-out triples of the divisions that some of the data leave out.
    let missing =
        planned.data.iter().find_map(|(_, drawn)| if let Drawn::Without(count) = drawn { Some(*count) } else { None });
    let missing: Option<Vec<Row>> = missing.map(|count| {
        let (absent, others) = (absent(planned.split, count), data.held.len() - data.hidden.len());
        data.held[..others].iter().copied().filter(|row| absent[division(row)]).take(SAMPLE).collect()
    });
    let mut step = from;
    let keep = |step: usize, model: &Recipe| {
        saved_with_hidden_pairs(&out.join(&planned.label), shape, planned.split, HIDDEN, step, model)
    };
    loop {
        if planned.save.contains(&step) {
            keep(step, &model)?;
        }
        let ended = match planned.stop {
            Stop::Exit => reports::leaving(&found).is_some(),
            Stop::Told => reports::leaving(&found).or_else(|| reports::told(&found)).is_some(),
            Stop::Road => reports::without_table(&found).is_some(),
            Stop::Never => false,
        };
        if ended || step >= planned.limit {
            break;
        }
        run.order = holding(&planned.orders, step);
        if holding(&planned.data, step) != drawn {
            drawn = holding(&planned.data, step);
            rows = drawn.rows(&data, planned.split);
        }
        let (tokens, targets, hyper) = run.windows(rows.len(), |i| asked(rows[i], false), step, EVERY);
        model.load(&tokens, &targets, &hyper)?;
        (0..EVERY).try_for_each(|j| model.update(j))?;
        step += EVERY;
        let train = model.train_loss()? / (EVERY * BATCH) as f64;
        let mut line = phases.scores(&mut model, &data, SAMPLE, step)?.0;
        if let Some(missing) = &missing {
            let (loss, right) = answered(&mut model, missing, false)?;
            line += &format!("  absent {loss:.4} acc {right:.4}");
        }
        let line = format!("{step:6}  train {train:.4}  {line}\n");
        found.extend(reports::parsed(&line));
        log += &line;
    }
    if planned.save_end {
        keep(step, &model)?;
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
        assert_eq!([0, 4750, 5000, 9000].map(|step| holding(&planned.orders, step)), [100, 100, 101, 101]);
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

    /// No data holds a triple of a hidden pair or of a report's held-out ones, and the others are none of the half.
    #[test]
    fn the_data_are_what_their_names_say() {
        let data = Divide::hiding(100, HIDDEN);
        let sets = |drawn: Drawn| drawn.rows(&data, 100).into_iter().collect::<std::collections::HashSet<Row>>();
        let (half, quarter, others, all) =
            (sets(Drawn::Half(1)), sets(Drawn::Half(2)), sets(Drawn::Others), sets(Drawn::All));
        assert_eq!((half.len(), quarter.len(), others.len(), all.len()), (451_632, 225_816, 387_248, 838_880));
        assert!(
            quarter.is_subset(&half) && half.is_disjoint(&others) && half.is_subset(&all) && others.is_subset(&all)
        );
        assert!(data.hidden.iter().chain(&data.held[..SAMPLE]).all(|row| !all.contains(row)));
        let planned =
            Planned::of("x start=1 split=1 order=1 data=half/2@750:others@1000:all save=500,end").unwrap().unwrap();
        assert_eq!(
            [0, 750, 2000].map(|step| holding(&planned.data, step)),
            [Drawn::Half(2), Drawn::Others, Drawn::All]
        );
        assert!(
            planned.save == [500] && planned.save_end && Planned::of("x start=1 split=1 order=1 data=none").is_err()
        );
    }

    /// A start is the seeds' weights it names, part by part, and a shaken one stays near.
    #[test]
    fn a_start_is_put_together_of_the_parts_named() {
        let shape = Shape::new(128, 4, 128, 4);
        let (first, second) = (initial(1, shape), initial(2, shape));
        assert_eq!(start("1", shape).unwrap().0, first);
        let mixed = start("1+ffn2:2+rows:2", shape).unwrap().0;
        for at in 0..shape.gains() {
            let of_second = at < shape.q(0) || (shape.up(2)..shape.q(3)).contains(&at);
            assert_eq!(mixed[at], if of_second { second[at] } else { first[at] }, "{at}");
        }
        assert_eq!(start("1+rows:2+block:2", shape).unwrap().0, second);
        assert_eq!(start("1+rows:2+attention:2+ffn:2", shape).unwrap().0, second);
        let all =
            ["query", "key", "value", "out", "up", "down"].iter().map(|name| format!("+{name}:2")).collect::<String>();
        assert_eq!(start(&format!("1+rows:2{all}"), shape).unwrap().0, second);
        let shaken = start("1~1e-4:9", shape).unwrap().0;
        let change = |values: &[f32]| values.iter().zip(&first).map(|(a, b)| f64::from(a - b).powi(2)).sum::<f64>();
        let size = first[..shape.gains()].iter().map(|&weight| f64::from(weight).powi(2)).sum::<f64>();
        assert!(((change(&shaken) / size).sqrt() / 1e-4 - 1.0).abs() < 0.02);
        assert_ne!(start("1~1e-4:9", shape).unwrap().0, start("1~1e-4:8", shape).unwrap().0);
        assert!(start("1+ffn4:2", shape).is_err() && start("1+nothing:2", shape).is_err());
    }
}
