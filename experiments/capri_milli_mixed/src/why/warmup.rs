//! The track `warmup` of `experiments/capri_milli_convergence`: which runs leave the standstill, and what differs in the
//! weights of those that do not.
//!
//! `why warmup times LOG...`: of each log of `recipe`, when the run left, when it was first seen to learn by rote, when its training loss
//! first fell below 4.50, and the last report; see [`marks`].
//!
//! `why warmup rows OUT.f32 DIR:UPDATE apart|turned`: writes the weights with the rows of the table less their mean row, or with another
//! direction in the mean row's place; see [`parted`].
//!
//! `why warmup alone SEED PAIRS...`: what the answers trained on can be known from `c`, from `a` and from `b` alone, with that many
//! pairs `(x, c)` hidden; see [`alone`].
//!
//! `why warmup state OUT.jsonl DIR:UPDATE...`: the state of the weights that `recipe --save DIR` wrote at the update, a
//! line each; see [`state`]. Every number is of the windows of a grid, all of [`GRID`]'s values of `a` with all of its
//! values of `b` and of `c`, so that the sums over the grid split exactly by what they are functions of.
//!
//! `why warmup graft OUT.f32 DIR:UPDATE DONOR:UPDATE weights|sizes GROUP...`: writes the weights of the first with the named
//! groups of matrices from the second, or with their sizes alone, each matrix of a block apart; see [`matrices`]. `recipe
//! --from` starts from them.

use crate::Result;
use crate::analysis::{shape_of, weights_of};
use crate::data::{Divide, Random, Row};
use crate::model::{self, P, QK_EPS, Shape, rms_norm, turn};
use serde_json::{Value, json};
use std::io::Write;
use std::ops::Range;
use std::path::Path;

/// How many values of `a`, of `b` and of `c` the grid has.
const GRID: [usize; 3] = [16, 16, 8];
/// Beyond this input SiLU is within `4 / (1 + e⁴) = 0.072` of 0 on the left and of its input on the right.
const FAR: f64 = 4.0;

/// The windows of the grid: `a` and `c` over 1 to 96 in steps of 6 and of 12, `b` the same as `a` plus 2, so that no
/// `b` is 0 and `x = a / b` takes many values.
fn grid() -> Vec<[u32; 3]> {
    let [numerators, denominators, shifts] = GRID;
    let mut windows = Vec::with_capacity(numerators * denominators * shifts);
    for a in 0..numerators as u32 {
        for b in 0..denominators as u32 {
            windows.extend((0..shifts as u32).map(|c| [1 + 6 * a, 3 + 6 * b, 5 + 12 * c]));
        }
    }
    windows
}

/// What a function on the grid can be a function of: the subsets of `a`, `b` and `c`, bit 0 `a`, bit 1 `b`, bit 2 `c`.
const TERMS: [&str; 7] = ["a", "b", "ab", "c", "ac", "bc", "abc"];

/// The shares of the variance over the grid of `values`, a row of `width` a window, that each of [`TERMS`] adds to those of its
/// subsets, and the variance, summed over the row.
fn shares(values: &[f64], width: usize) -> ([f64; 7], f64) {
    let [_, denominators, shifts] = GRID;
    let count = GRID.iter().product::<usize>();
    let coordinates =
        |window: usize| [window / (denominators * shifts), window / shifts % denominators, window % shifts];
    // The sum of squares of the means over the windows that agree in the values of `kept`, less those of its subsets.
    let mut squares = [0.0; 8];
    for kept in 0..8usize {
        let slots: usize = (0..3).filter(|bit| kept >> bit & 1 == 1).map(|bit| GRID[bit]).product();
        let mut means = vec![0.0; slots * width];
        for window in 0..count {
            let at = coordinates(window);
            let slot = (0..3).filter(|bit| kept >> bit & 1 == 1).fold(0, |slot, bit| slot * GRID[bit] + at[bit]);
            let row = &values[window * width..(window + 1) * width];
            means[slot * width..(slot + 1) * width].iter_mut().zip(row).for_each(|(mean, value)| *mean += value);
        }
        let of_slot = slots as f64 / count as f64;
        squares[kept] = means.iter().map(|sum| (sum * of_slot).powi(2)).sum::<f64>() / slots as f64;
    }
    let mut own = squares;
    for kept in 1..8usize {
        own[kept] -= (0..kept).filter(|less| less & kept == *less).map(|less| own[less]).sum::<f64>();
    }
    let variance: f64 = own[1..].iter().sum();
    (std::array::from_fn(|term| own[term + 1] / variance.max(f64::MIN_POSITIVE)), variance)
}

/// `m · x` for `m` stored output by input.
fn apply(matrix: &[f64], x: &[f64]) -> Vec<f64> {
    matrix.chunks(x.len()).map(|row| row.iter().zip(x).map(|(weight, value)| weight * value).sum()).collect()
}

fn mean_square(values: &[f64]) -> f64 {
    values.iter().map(|value| value * value).sum::<f64>() / values.len() as f64
}

fn size(values: &[f64]) -> f64 {
    mean_square(values).sqrt()
}

/// The matrices of each group name: `table`, `query`, `key`, `value`, `out`, `up`, `down` of every block, `gains` and
/// `offsets`; `unseen` names all those whose scale the scores do not see.
fn matrices(shape: Shape, group: &str) -> Result<Vec<Range<usize>>> {
    let blocks = |first: fn(Shape, usize) -> usize, count: usize| -> Vec<Range<usize>> {
        (0..shape.layers).map(|block| first(shape, block)..first(shape, block) + count).collect()
    };
    let (square, rectangle) = (shape.width * shape.width, shape.width * shape.ffn);
    Ok(match group {
        "table" => vec![0..shape.q(0)],
        "query" => blocks(Shape::q, square),
        "key" => blocks(Shape::k, square),
        "value" => blocks(Shape::v, square),
        "out" => blocks(Shape::out, square),
        "up" => blocks(Shape::up, rectangle),
        "down" => blocks(Shape::down, rectangle),
        "gains" => vec![shape.gains()..shape.offsets()],
        "offsets" => vec![shape.offsets()..shape.parameters()],
        "unseen" => {
            let mut all = Vec::new();
            for name in ["table", "query", "key", "value", "out", "down"] {
                all.extend(matrices(shape, name)?);
            }
            all
        }
        other => return Err(format!("why warmup: no group {other}").into()),
    })
}

/// The weights of attention of each head of block `block` at position `at`, over positions 0 to `at`, for the states `x` before
/// the block.
fn attention(weights: &[f64], shape: Shape, block: usize, x: &[Vec<f64>], at: usize) -> Vec<Vec<f64>> {
    let (width, head) = (shape.width, shape.head());
    let frequency: Vec<f64> =
        shape.base().iter().zip(&weights[shape.offsets()..]).map(|(base, offset)| base * offset.exp()).collect();
    let turned = |first: usize, position: usize| -> Vec<Vec<f64>> {
        let angles: Vec<f64> = frequency.iter().map(|one| position as f64 * one).collect();
        let row = apply(&weights[first..first + width * width], &x[position]);
        row.chunks(head).map(|part| turn(&rms_norm(part, QK_EPS), &angles)).collect()
    };
    let queries = turned(shape.q(block), at);
    let keys: Vec<Vec<Vec<f64>>> = (0..=at).map(|position| turned(shape.k(block), position)).collect();
    (0..shape.heads)
        .map(|h| {
            let scale = weights[shape.gains() + block * shape.heads + h] * shape.ssmax()[at];
            let score = |key: &Vec<Vec<f64>>| scale * queries[h].iter().zip(&key[h]).map(|(q, k)| q * k).sum::<f64>();
            let scores: Vec<f64> = keys.iter().map(score).collect();
            let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let parts: Vec<f64> = scores.iter().map(|score| (score - top).exp()).collect();
            let total: f64 = parts.iter().sum();
            parts.iter().map(|part| part / total).collect()
        })
        .collect()
}

/// How many directions the rows of `values`, less their mean, spread over: `(tr C)² / tr C²` of their covariance `C`; and
/// the share of their mean square that is the mean row's.
fn spread(values: &[f64], width: usize) -> (f64, f64) {
    let count = values.len() / width;
    let mean: Vec<f64> =
        (0..width).map(|j| values.chunks(width).map(|row| row[j]).sum::<f64>() / count as f64).collect();
    let centered: Vec<f64> = values.iter().enumerate().map(|(i, value)| value - mean[i % width]).collect();
    // The rows' products with one another have the nonzero eigenvalues of `C`.
    let (mut trace, mut squares) = (0.0, 0.0);
    for i in 0..count {
        for j in 0..count {
            let row = |k: usize| &centered[k * width..(k + 1) * width];
            let product: f64 = row(i).iter().zip(row(j)).map(|(x, y)| x * y).sum();
            squares += product * product;
            trace += if i == j { product } else { 0.0 };
        }
    }
    (trace * trace / squares, mean_square(&mean) / mean_square(values))
}

/// The state of the model on the grid: the root mean square of each matrix, a number a block; the gains and offsets; of the table's
/// normed rows, how many directions they spread over and the share of their mean; of each block's units at `b` and at `c`, the root mean square of
/// their inputs, the share of units `off`, below `-FAR` in every window, and of units `on`, above `FAR` in every window; of each head at
/// `c`, its mean weights on `a`, `b` and `c` and its mean entropy in nats, at `b` its mean weight on `a`; of the stream at `b` and `c`
/// after each block, and of the scores at `c` less their mean over the candidates, the shares of the variance that are functions of `a`,
/// `b`, `c` and of them together.
fn state(weights: &[f64], shape: Shape) -> Value {
    let windows = grid();
    let traces: Vec<model::Trace> = windows.iter().map(|window| model::trace(weights, shape, window)).collect();
    let mut out = serde_json::Map::new();
    for group in ["table", "query", "key", "value", "out", "up", "down"] {
        let sizes: Vec<f64> = matrices(shape, group).unwrap().into_iter().map(|range| size(&weights[range])).collect();
        out.insert(group.into(), json!(sizes));
    }
    out.insert("gains".into(), json!(weights[shape.gains()..shape.offsets()]));
    out.insert("offsets".into(), json!(weights[shape.offsets()..]));
    let rows = model::rows(weights, shape);
    let (directions, common) = spread(&rows.concat(), shape.width);
    out.insert("table_directions".into(), json!(directions));
    out.insert("table_common".into(), json!(common));
    for (name, at) in [("b", 1), ("c", 2)] {
        let (mut input, mut off, mut on, mut stream) = (vec![], vec![], vec![], vec![]);
        let (mut looks, mut entropies) = (vec![], vec![]);
        for block in 0..shape.layers {
            let up = &weights[shape.up(block)..shape.down(block)];
            let raised: Vec<Vec<f64>> =
                traces.iter().map(|trace| apply(up, &trace.states[2 * block + 1][at])).collect();
            input.push((raised.iter().map(|row| mean_square(row)).sum::<f64>() / raised.len() as f64).sqrt());
            let count = |far: &dyn Fn(f64) -> bool| {
                let every = |unit: &usize| raised.iter().all(|row| far(row[*unit]));
                (0..shape.ffn).filter(every).count() as f64 / shape.ffn as f64
            };
            off.push(count(&|value| value < -FAR));
            on.push(count(&|value| value > FAR));
            let mut look = vec![vec![0.0; at + 1]; shape.heads];
            let mut entropy = vec![0.0; shape.heads];
            for trace in &traces {
                for (h, parts) in attention(weights, shape, block, &trace.states[2 * block], at).iter().enumerate() {
                    look[h].iter_mut().zip(parts).for_each(|(sum, part)| *sum += part / traces.len() as f64);
                    let surprise = |part: &f64| if *part > 0.0 { -part * part.ln() } else { 0.0 };
                    entropy[h] += parts.iter().map(surprise).sum::<f64>() / traces.len() as f64;
                }
            }
            looks.push(look);
            entropies.push(entropy);
            let states: Vec<f64> = traces.iter().flat_map(|trace| trace.states[2 * block + 2][at].clone()).collect();
            stream.push(terms(&states, shape.width));
        }
        let reading =
            json!({"input": input, "off": off, "on": on, "attention": looks, "entropy": entropies, "stream": stream});
        out.insert(format!("at_{name}"), reading);
    }
    let scores: Vec<f64> = traces
        .iter()
        .flat_map(|trace| {
            let scores = model::scores(&rows, &trace.states[2 * shape.layers][2]);
            let mean = scores.iter().sum::<f64>() / P as f64;
            scores.into_iter().map(move |score| score - mean)
        })
        .collect();
    out.insert("scores".into(), terms(&scores, P));
    out.insert("scores_size".into(), json!(size(&scores)));
    Value::Object(out)
}

/// [`shares`] by name, with the variance.
fn terms(values: &[f64], width: usize) -> Value {
    let (parts, variance) = shares(values, width);
    let mut out: serde_json::Map<String, Value> =
        TERMS.iter().zip(parts).map(|(name, part)| (name.to_string(), json!(part))).collect();
    out.insert("variance".into(), json!(variance / width as f64));
    Value::Object(out)
}

/// `DIR:UPDATE`.
fn place(word: &str) -> Result<(&Path, usize)> {
    let (dir, update) = word.rsplit_once(':').ok_or("why warmup: a place is DIR:UPDATE")?;
    Ok((Path::new(dir), update.parse()?))
}

fn states(args: &[String]) -> Result<()> {
    let [out, places @ ..] = args else { return Err("usage: why warmup state OUT.jsonl DIR:UPDATE...".into()) };
    let threads = std::env::var("RAYON_NUM_THREADS").ok().and_then(|count| count.parse().ok()).unwrap_or(4);
    let read = |word: &String| -> Result<Value> {
        let (dir, update) = place(word)?;
        let (shape, _) = shape_of(dir)?;
        let mut line = state(&weights_of(dir, update, shape)?, shape);
        line["run"] = json!(dir.display().to_string());
        line["update"] = json!(update);
        Ok(line)
    };
    let mut lines = Vec::new();
    for some in places.chunks(threads) {
        let read: Vec<std::result::Result<Value, String>> = std::thread::scope(|scope| {
            let handles: Vec<_> = some
                .iter()
                .map(|word| scope.spawn(move || read(word).map_err(|error| format!("{word}: {error}"))))
                .collect();
            handles.into_iter().map(|handle| handle.join().expect("a reading panicked")).collect()
        });
        for line in read {
            lines.push(line?.to_string());
        }
    }
    std::fs::File::create(out)?.write_all((lines.join("\n") + "\n").as_bytes())?;
    Ok(())
}

/// The weights with the mean of the table's rows taken from each, so that they have nothing in common, or with `turned`, a random
/// direction of its length in its place, the same for every row and every run: a larger move of the table that leaves the rows as
/// alike as they were, and yet a far smaller blow to the loss. Then the table is brought back to its size, which the scores do not see
/// and AdamW's steps are measured by.
fn parted(weights: &[f64], shape: Shape, turned: bool) -> Vec<f64> {
    let width = shape.width;
    let table = &weights[..shape.q(0)];
    let count = (table.len() / width) as f64;
    let mean: Vec<f64> = (0..width).map(|j| table.chunks(width).map(|row| row[j]).sum::<f64>() / count).collect();
    let mut place = vec![0.0; width];
    if turned {
        place = Random(0x7475726e6564).normals(width, 1.0).into_iter().map(f64::from).collect();
        let times = size(&mean) / size(&place);
        place.iter_mut().for_each(|value| *value *= times);
    }
    let mut moved = weights.to_vec();
    moved[..table.len()].iter_mut().enumerate().for_each(|(i, value)| *value += place[i % width] - mean[i % width]);
    let times = size(table) / size(&moved[..table.len()]);
    moved[..table.len()].iter_mut().for_each(|value| *value *= times);
    moved
}

/// Writes `weights` to `out`, and beside it the `shape.txt` of `source`.
fn written(out: &str, source: &Path, weights: &[f64]) -> Result<()> {
    let bytes: Vec<u8> = weights.iter().flat_map(|weight| (*weight as f32).to_le_bytes()).collect();
    if let Some(dir) = Path::new(out).parent() {
        std::fs::create_dir_all(dir)?;
        std::fs::copy(source.join("shape.txt"), dir.join("shape.txt"))?;
    }
    Ok(std::fs::write(out, bytes)?)
}

/// The weights of `host` with the matrices `ranges` of `donor`, or with their sizes alone.
fn grafted(host: &[f64], donor: &[f64], ranges: &[Range<usize>], sizes: bool) -> Vec<f64> {
    let mut weights = host.to_vec();
    for range in ranges {
        if sizes {
            let times = size(&donor[range.clone()]) / size(&host[range.clone()]);
            weights[range.clone()].iter_mut().for_each(|weight| *weight *= times);
        } else {
            weights[range.clone()].copy_from_slice(&donor[range.clone()]);
        }
    }
    weights
}

fn graft(args: &[String]) -> Result<()> {
    let [out, host, donor, how, groups @ ..] = args else {
        return Err("usage: why warmup graft OUT.f32 DIR:UPDATE DONOR:UPDATE weights|sizes GROUP...".into());
    };
    let sizes = match how.as_str() {
        "weights" => false,
        "sizes" => true,
        other => return Err(format!("why warmup graft: weights or sizes, not {other}").into()),
    };
    let ((host, at), (donor, donor_at)) = (place(host)?, place(donor)?);
    let (shape, _) = shape_of(host)?;
    let mut ranges = Vec::new();
    for group in groups {
        ranges.extend(matrices(shape, group)?);
    }
    let weights = grafted(&weights_of(host, at, shape)?, &weights_of(donor, donor_at, shape)?, &ranges, sizes);
    written(out, host, &weights)
}

/// A report line of `recipe`: the mean training loss of its updates, the share answered of the triples trained on, and of the held-out
/// ones the loss and the share answered.
#[derive(Debug, PartialEq)]
struct Report {
    update: usize,
    train: f64,
    seen: f64,
    held_loss: f64,
    held: f64,
}

fn report(line: &str) -> Option<Report> {
    let words: Vec<&str> = line.split_whitespace().collect();
    let update = words.first()?.parse().ok()?;
    let after = |name: &str, places: usize| {
        words.get(words.iter().position(|word| *word == name)? + places)?.parse::<f64>().ok()
    };
    let (train, seen) = (after("train", 1)?, after("seen", 3)?);
    Some(Report { update, train, seen, held_loss: after("held-out", 1)?, held: after("held-out", 3)? })
}

/// When a run *leaves*, the first of two reports in a row above 10% of the held-out triples; when it is seen to learn *by rote*, the first of
/// two in a row with a held-out loss above 4.8 and less than 3% of the held-out triples right, once that loss has been below 4.6, which
/// the start is not; and the first report with a training loss below 4.50. A run by rote may leave later.
fn marks(reports: &[Report]) -> [Option<usize>; 3] {
    let calm = reports.iter().position(|one| one.held_loss < 4.6).unwrap_or(reports.len());
    let twice = |reports: &[Report], mark: fn(&Report) -> bool| {
        reports.windows(2).find(|pair| pair.iter().all(mark)).map(|pair| pair[0].update)
    };
    let leaves = twice(reports, |one| one.held > 0.1);
    let rote = twice(&reports[calm..], |one| one.held_loss > 4.8 && one.held < 0.03);
    [leaves, rote, reports.iter().find(|one| one.train < 4.5).map(|one| one.update)]
}

fn times(args: &[String]) -> Result<()> {
    println!("log  leaves  by rote  training loss below 4.50  |  last update, trained, held-out, its loss");
    for path in args {
        let text = std::fs::read_to_string(path)?;
        let reports: Vec<Report> = text.lines().filter_map(report).collect();
        let last = reports.last().ok_or(format!("{path} has no report"))?;
        let marks = marks(&reports).map(|mark| mark.map_or("-".to_string(), |update| update.to_string()));
        println!("{path}  {}  |  {} {} {} {}", marks.join(" "), last.update, last.seen, last.held, last.held_loss);
    }
    Ok(())
}

/// How much of the answer, in nats, the best guess from `c`, from `a` and from `b` alone has of the triples `rows`: `ln 97` less the entropy of
/// the answers after each value, over the triples whose `a` is not 0, which leave every answer possible but `q = c`.
fn alone(rows: &[Row]) -> [f64; 3] {
    [2, 0, 1].map(|input| {
        let mut counts = vec![0u32; P * P];
        rows.iter().filter(|row| row[0] != 0).for_each(|row| counts[row[input] as usize * P + row[3] as usize] += 1);
        let total: u32 = counts.iter().sum();
        let entropy: f64 = counts
            .chunks(P)
            .map(|row| {
                let all: u32 = row.iter().sum();
                let surprise = |&count: &u32| f64::from(count) * (f64::from(all) / f64::from(count)).ln();
                row.iter().filter(|&&count| count > 0).map(surprise).sum::<f64>()
            })
            .sum();
        let uniform = if input == 2 { P - 1 } else { P } as f64;
        uniform.ln() - entropy / f64::from(total)
    })
}

pub fn run(args: &[String]) -> Result<()> {
    match args {
        [what, rest @ ..] if what == "times" => times(rest),
        [what, rest @ ..] if what == "state" => states(rest),
        [what, rest @ ..] if what == "graft" => graft(rest),
        [what, out, source, how] if what == "rows" && ["apart", "turned"].contains(&how.as_str()) => {
            let (dir, update) = place(source)?;
            let (shape, _) = shape_of(dir)?;
            written(out, dir, &parted(&weights_of(dir, update, shape)?, shape, how == "turned"))
        }
        [what, seed, counts @ ..] if what == "alone" => {
            for count in counts {
                let [shift, numerator, denominator] = alone(&Divide::hiding(seed.parse()?, count.parse()?).seen);
                println!(
                    "{count} pairs hidden: {shift:.4} nats of the answer from c, {numerator:.4} from a, {denominator:.4} from b"
                );
            }
            Ok(())
        }
        _ => Err("usage: why warmup times|state|graft|rows|alone ...".into()),
    }
}

#[cfg(test)]
mod tests;
