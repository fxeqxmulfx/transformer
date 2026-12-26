//! `why basis-change relearn`: training with some blocks held, the last one drawn anew if asked, on the task or on one whose
//! values of `x` have other names.

use super::alone::{Alone, Front};
use super::between::{Between, Dose};
use super::option;
use crate::analysis::{hidden_of, shape_of};
use crate::data::{Divide, Random, Row, initial};
use crate::model::{P, Shape};
use crate::recipe::{Recipe, Trainer};
use crate::{EVERY, Result, Run, SAMPLE, SCORE_WINDOWS, Then, answered, asked};
use kernite_cuda::Cuda;
use std::ops::Range;
use std::path::{Path, PathBuf};

/// The names that a task gives to `a / b`, to `c` and to their sum: the answer is `of_answer[of_quotient[a / b] + of_shift[c]]`.
pub struct Names {
    of_quotient: Vec<usize>,
    of_shift: Vec<usize>,
    of_answer: Vec<usize>,
}

impl Names {
    /// Those of a target: one of the three drawn at random by `renamed`, `renamed-shift` and `renamed-answer`, all three by `renamed-all`.
    pub fn of(target: &str, seed: u64) -> Result<Self> {
        let own = || (0..P).collect::<Vec<usize>>();
        let drawn = |more: u64| {
            let mut names = own();
            Random((seed + more) ^ 0x72656e616d6564).shuffle(&mut names);
            names
        };
        let (of_quotient, of_shift, of_answer) = match target {
            "task" => (own(), own(), own()),
            "multiplied" => (own().into_iter().map(|x| 5 * x % P).collect(), own(), own()),
            "renamed" => (drawn(0), own(), own()),
            "renamed-shift" => (own(), drawn(0), own()),
            "renamed-answer" => (own(), own(), drawn(0)),
            "renamed-all" => (drawn(0), drawn(1 << 32), drawn(2 << 32)),
            other => {
                return Err(format!(
                    "no target {other}: task, multiplied, renamed, renamed-shift, renamed-answer or renamed-all"
                )
                .into());
            }
        };
        Ok(Names { of_quotient, of_shift, of_answer })
    }

    /// The rows with the answers by these names.
    pub fn renamed(&self, rows: &[Row]) -> Vec<Row> {
        let answer = |c: u32, q: u32| {
            let (x, c) = ((q as usize + P - c as usize) % P, c as usize);
            self.of_answer[(self.of_quotient[x] + self.of_shift[c]) % P] as u32
        };
        rows.iter().map(|&[a, b, c, q]| [a, b, c, answer(c, q)]).collect()
    }
}

/// The weights a run holds: a range of the table and the matrices, and what of the gains and the offsets.
fn held(shape: Shape, name: &str) -> Result<(Range<usize>, Vec<Range<usize>>)> {
    let last = shape.layers - 1;
    let gains =
        |blocks: Range<usize>| shape.gains() + blocks.start * shape.heads..shape.gains() + blocks.end * shape.heads;
    let offsets = shape.offsets()..shape.parameters();
    let next = |l: usize| if l == last { shape.gains() } else { shape.q(l + 1) };
    Ok(match name {
        "nothing" => (0..0, Vec::new()),
        // The table alone, with no offset: its rows.
        "rows" => (0..shape.q(0), Vec::new()),
        other => match numbered(shape, other)? {
            ("before", l) => (0..shape.q(l), vec![gains(0..l), offsets]),
            // The blocks before one, the table free.
            ("under", l) => (shape.q(0)..shape.q(l), vec![gains(0..l), offsets]),
            ("block", l) => (shape.q(l)..next(l), vec![gains(l..l + 1), offsets]),
            _ => return Err(format!("nothing to hold named {other}").into()),
        },
    })
}

/// The word and the index of the block, from 0, of a name like `before-3`.
fn numbered(shape: Shape, name: &str) -> Result<(&str, usize)> {
    let (word, block) = name.split_once('-').ok_or_else(|| format!("no part named {name}"))?;
    let block: usize = block.parse()?;
    if block == 0 || block > shape.layers {
        return Err(format!("no block {block}").into());
    }
    Ok((word, block - 1))
}

/// The first weights: those saved, the parts named drawn anew.
fn first(shape: Shape, saved: Vec<f32>, redraw: &str, seed: u64) -> Result<Vec<f32>> {
    let mut weights = saved;
    let fresh = initial(seed as u32, shape);
    let ranges = match redraw {
        "nothing" => vec![],
        // Everything drawn anew. No fair control for the last block: the row of `c` then outweighs what it can write, and it
        // never trains; `from-1` keeps the rows.
        "all" => vec![0..shape.parameters()],
        other => match numbered(shape, other)? {
            ("from", l) => vec![shape.q(l)..shape.gains(), shape.gains() + l * shape.heads..shape.offsets()],
            _ => return Err(format!("nothing to draw anew named {other}").into()),
        },
    };
    ranges.into_iter().for_each(|range| weights[range.clone()].copy_from_slice(&fresh[range]));
    Ok(weights)
}

/// What trains: the card, with the gains and the offsets it holds and what stands before the last block, or the processor.
enum Learner {
    Card(Box<Recipe>, Vec<Range<usize>>, Option<Between>),
    Processor(Box<Alone>),
}

impl Learner {
    /// The updates of a run of batches from `step` on, and their mean loss. `weights` are those held.
    fn learn(
        &mut self,
        step: usize,
        (tokens, targets, hyper): (Vec<u32>, Vec<u32>, Vec<f32>),
        batch: usize,
        weights: &[f32],
    ) -> Result<f64> {
        let updates = hyper.len() / 3;
        match self {
            Learner::Card(model, scalars, between) => {
                model.load(&tokens, &targets, &hyper)?;
                for i in 0..updates {
                    if let Some(between) = between.as_ref().filter(|between| between.due(step + i)) {
                        let found = between.measure(model)?;
                        let (share, stale) = (100.0 * found.share, 100.0 * found.stale);
                        println!(
                            "{:6}  table {share:.2}% of the state at c, {stale:.1}% away from the one in use",
                            step + i
                        );
                    }
                    model.update(i)?;
                    for range in &*scalars {
                        model.set(range.start, &weights[range.clone()])?;
                    }
                }
                Ok(model.train_loss()? / (updates * batch) as f64)
            }
            Learner::Processor(alone) => {
                let run = 3 * batch;
                let losses = (0..updates).map(|i| {
                    let (tokens, targets) = (&tokens[i * run..(i + 1) * run], &targets[i * run..(i + 1) * run]);
                    let row = |w: usize| [tokens[w], tokens[batch + w], tokens[2 * batch + w], targets[2 * batch + w]];
                    alone.update(&(0..batch).map(row).collect::<Vec<Row>>(), &hyper[3 * i..3 * i + 3])
                });
                Ok(losses.sum::<f64>() / updates as f64)
            }
        }
    }

    fn right(&mut self, rows: &[Row]) -> Result<f64> {
        match self {
            Learner::Card(model, ..) => Ok(answered(model, rows, false)?.1),
            Learner::Processor(alone) => Ok(alone.answered(rows)),
        }
    }

    /// The same of the network without what stands before its last block, if anything does.
    fn right_when_plain(&mut self, rows: &[Row]) -> Result<Option<f64>> {
        match self {
            Learner::Card(model, _, Some(between)) => between.plain(|| Ok(Some(answered(model, rows, false)?.1))),
            _ => Ok(None),
        }
    }

    fn weights(&self, first: &[f32]) -> Result<Vec<f32>> {
        match self {
            Learner::Card(model, ..) => model.weights(),
            Learner::Processor(alone) => {
                let mut weights = first.to_vec();
                alone.put_back(&mut weights);
                Ok(weights)
            }
        }
    }
}

/// `why basis-change relearn DIR UPDATE [--redraw from-N|all|nothing] [--hold before-N|under-N|block-N|rows|nothing]
/// [--target task|multiplied|renamed|renamed-shift|renamed-answer|renamed-all] [--updates N] [--report N] [--seed S] [--save DIR] [--processor THREADS [--front whole|additive|dealt|with-table|with-dealt [--table UPDATE [--table-share S]]]]
/// [--between watched|additive|dealt|doubled|doubled-dealt [--every N]]`: trains from a saved network at the rate 0.01, after a
/// warmup of 1,000 updates, on the halves of its own run, and stops at the first report, one every
/// `--report` updates, 250 at most, with every hidden pair right. With `--processor` the last block alone is trained, on so many threads and
/// in FP32, everything before it held, on the states at `c` that `--front` names.
/// With `--between` it is what the last block reads at `c` that is changed, on the card, whatever trains, by the table worked out anew every
/// `--every` updates, 100 if not given; the last column of a report is then the hidden pairs asked without the change.
pub fn relearn(args: &[String]) -> Result<()> {
    let [dir, update, rest @ ..] = args else { return Err("usage: why basis-change relearn DIR UPDATE ...".into()) };
    let (dir, update) = (Path::new(dir), update.parse::<usize>()?);
    let text = |name: &str, otherwise: &str| option(rest, name, otherwise.to_string());
    let (redraw, hold, target) = (text("--redraw", "from-4")?, text("--hold", "before-4")?, text("--target", "task")?);
    let updates: usize = option(rest, "--updates", 20_000)?;
    let (shape, seed) = shape_of(dir)?;
    let every: usize = option(rest, "--report", EVERY)?;
    if every == 0 || every > EVERY {
        return Err(format!("--report takes 1 to {EVERY} updates").into());
    }
    let draw: u64 = option(rest, "--seed", seed + 1000)?;
    let save: PathBuf = option(rest, "--save", PathBuf::new())?;
    let weights = first(shape, crate::drift::saved(dir, shape, update)?, &redraw, draw)?;
    let (range, scalars) = held(shape, &hold)?;
    let names = Names::of(&target, draw)?;
    let whole = Divide::hiding(seed, hidden_of(dir)?);
    let [seen, held_out, hidden] = [&whole.seen, &whole.held, &whole.hidden].map(|rows| names.renamed(rows));
    let others = held_out.len() - hidden.len();
    let batch = 2048;
    let threads: usize = option(rest, "--processor", 0)?;
    let mut learner = if threads > 0 {
        if range != (0..shape.q(shape.layers - 1)) {
            return Err("the processor holds everything before the last block".into());
        }
        let share: f64 = option(rest, "--table-share", 0.0)?;
        // The run's own weights at another update, whose table the front is given.
        let table: usize = option(rest, "--table", 0)?;
        let table = if table > 0 { Some(crate::drift::saved(dir, shape, table)?) } else { None };
        Learner::Processor(Box::new(Alone::new(
            &weights,
            shape,
            threads,
            Front::named(&text("--front", "whole")?, draw)?,
            table.as_deref().map(|table| (table, share)),
        )?))
    } else {
        let mut model =
            Recipe::new(&Cuda::new()?, shape, &weights, batch, SCORE_WINDOWS, EVERY)?.with_trainer(Trainer::Fused);
        model.freeze(range);
        let every: usize = option(rest, "--every", 100)?;
        let between = match text("--between", "")?.as_str() {
            "" => None,
            _ if every == 0 => return Err("--every takes 1 or more".into()),
            name => {
                let rows = [&seen[..], &held_out[..]].concat();
                Some(Between::new(&mut model, shape.width, shape.layers - 1, Dose::named(name)?, draw, every, &rows))
            }
        };
        Learner::Card(Box::new(model), scalars.clone(), between)
    };
    #[rustfmt::skip]
    let run = Run { seed: draw, batch, updates: 441_047, longer: 0, warmup: Some(1000), rate: 1e-2, decay: 1e-2, decay_until: usize::MAX,
                    then: Then::Nothing, fewer: None, order: draw, from: 0, trainer: Trainer::Fused };
    println!("# {} at {update}: drawn anew {redraw}, held {hold}, target {target}, seed {draw}", dir.display());
    let start = std::time::Instant::now();
    let mut crossed = [0usize; 4];
    let levels = [0.1, 0.5, 0.9, 0.99];
    let mut step = 0;
    while step < updates {
        let batches = run.windows(seen.len(), |i| asked(seen[i], false), step, every);
        let loss = learner.learn(step, batches, batch, &weights)?;
        step += every;
        let sampled = |rows: &[Row]| rows[..SAMPLE.min(rows.len())].to_vec();
        let mut right = [0.0; 3];
        for (right, rows) in right.iter_mut().zip([sampled(&seen), sampled(&held_out[..others]), sampled(&hidden)]) {
            if !rows.is_empty() {
                *right = learner.right(&rows)?;
            }
        }
        let plain = learner.right_when_plain(&sampled(&hidden))?;
        let without = plain.map_or(String::new(), |right| format!("  without {right:.4}"));
        println!(
            "{step:6}  train {loss:.4}  seen {:.4}  held-out {:.4}  pairs {:.4}{without}  {:6.1} s",
            right[0],
            right[1],
            right[2],
            start.elapsed().as_secs_f64()
        );
        crossed
            .iter_mut()
            .zip(levels)
            .filter(|(at, level)| **at == 0 && right[2] >= *level)
            .for_each(|(at, _)| *at = step);
        if right[2] >= 1.0 && right[1] >= 1.0 && plain.is_none_or(|right| right >= 1.0) {
            break;
        }
    }
    let after = learner.weights(&weights)?;
    let moved = scalars.iter().flat_map(|range| range.clone()).filter(|&i| after[i] != weights[i]).count();
    println!("held gains and offsets that moved: {moved}");
    println!(
        "crossed 10%, 50%, 90%, 99% of the hidden pairs at {} {} {} {} of {step}",
        crossed[0], crossed[1], crossed[2], crossed[3]
    );
    if !save.as_os_str().is_empty() {
        std::fs::create_dir_all(&save)?;
        std::fs::copy(dir.join("shape.txt"), save.join("shape.txt"))?;
        let bytes: Vec<u8> = after.iter().flat_map(|value| value.to_le_bytes()).collect();
        std::fs::write(save.join(format!("weights-{step}.f32")), bytes)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The names are permutations, and the renamed rows ask the name of the sum of the names of `a / b` and of `c`.
    #[test]
    fn rows_are_renamed() -> Result<()> {
        let whole = Divide::new(1);
        for target in ["task", "multiplied", "renamed", "renamed-shift", "renamed-answer", "renamed-all"] {
            let names = Names::of(target, 3)?;
            let all = [&names.of_quotient, &names.of_shift, &names.of_answer];
            for names in all {
                let mut sorted = names.clone();
                sorted.sort_unstable();
                assert!(sorted.into_iter().eq(0..P));
            }
            let own = all.map(|names| names.iter().copied().eq(0..P));
            let expected = match target {
                "task" => [true, true, true],
                "multiplied" | "renamed" => [false, true, true],
                "renamed-shift" => [true, false, true],
                "renamed-answer" => [true, true, false],
                _ => [false, false, false],
            };
            assert_eq!(own, expected, "{target}");
            assert!(target != "renamed-all" || (all[0] != all[1] && all[1] != all[2] && all[0] != all[2]));
            for ([a, b, c, q], plain) in names.renamed(&whole.seen[..500]).into_iter().zip(&whole.seen) {
                let x = super::super::network::quotient(a as usize, b as usize);
                assert_eq!([a, b, c], plain[..3]);
                assert_eq!(all[2][(all[0][x] + all[1][c as usize]) % P], q as usize);
                assert!(target != "task" || q == plain[3]);
            }
        }
        Ok(())
    }

    /// What is held and what is drawn anew are the parts named.
    #[test]
    fn parts_are_held_and_drawn_anew() -> Result<()> {
        let shape = Shape::new(32, 2, 64, 3);
        let saved = vec![7f32; shape.parameters()];
        let changed = |redraw: &str| -> Result<Vec<usize>> {
            Ok(first(shape, saved.clone(), redraw, 1)?
                .iter()
                .enumerate()
                .filter(|(_, w)| **w != 7.0)
                .map(|(i, _)| i)
                .collect())
        };
        let last = changed("from-3")?;
        assert_eq!((last[0], last.len()), (shape.q(2), shape.gains() - shape.q(2) + 2));
        assert!(changed("nothing")?.is_empty() && changed("all")?.len() == shape.parameters());
        assert_eq!(changed("from-2")?[0], shape.q(1));
        assert!(changed("from-4").is_err() && changed("before-2").is_err());
        let (range, scalars) = held(shape, "before-3")?;
        assert_eq!((range, scalars[0].clone()), (0..shape.q(2), shape.gains()..shape.gains() + 4));
        assert_eq!(held(shape, "block-2")?.0, shape.q(1)..shape.q(2));
        assert_eq!(held(shape, "under-3")?.0, shape.q(0)..shape.q(2));
        assert_eq!(held(shape, "rows")?, (0..shape.q(0), Vec::new()));
        Ok(())
    }
}
