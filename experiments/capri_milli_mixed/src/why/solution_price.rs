//! The track `solution-price` of `experiments/capri_milli_convergence`: what a solution pays under the steps of
//! training, for the table and for the clock, and where training goes from each. `K` values of `c` are the first `K` of
//! the 97 shuffled by the seed of the halves, so that the sets are nested; all three programs keep the triples of those alone.
//!
//! `why solution-price train DIR UPDATE OUT LENGTH K [cool]`: `LENGTH` updates more of the recipe of the runs (rate 10⁻², decay
//! 10⁻², 2,048 windows, the schedule of 2,000 epochs) from the weights of `DIR` at `UPDATE`, with the moments at 0 and
//! the batches of the seed, as `recipe --from` does. A report every 250 updates in the words of `recipe`, the weights at
//! the end to `OUT`. With `cool` the rate falls to 0 on a line over the `LENGTH` updates.
//! It stops early once the hidden pairs are 99% right in 20 reports on end, if they were under 50% at the start.
//!
//! `why solution-price read DIR OUT.jsonl K UPDATE...`: the readings of the weights of `DIR` at each `UPDATE`, one line of
//! JSON each: loss and accuracy of the triples trained on, the other held-out ones and the hidden pairs, the margins over the
//! scores' root mean square, the loss with the scores at one size, the share of the clock, the sizes of the
//! weights whose scale the scores see, and the loss under a blur of the weights.
//!
//! `why solution-price rest FROM TO LOG...`: the rest price from the logs of `recipe` and of `train`: the mean training loss
//! of the reports after `FROM` and up to `TO` at which the network stands on a table or on a clock, and when the hidden pairs came right.

use crate::analysis::{hidden_of, shape_of};
use crate::data::{Divide, Random, Row};
use crate::drift::saved;
use crate::model::{P, Shape};
use crate::recipe::{Recipe, Trainer};
use crate::{EVERY, Result, Run, SAMPLE, SCORE_WINDOWS, Then, answered, asked};
use kernite_cuda::Cuda;
use serde_json::{Value, json};
use std::io::Write;
use std::path::Path;
use std::time::Instant;

/// The updates of the runs: 2,000 epochs of 2,048 windows.
const UPDATES: usize = 441_047;
const BATCH: usize = 2048;
const RATE: f64 = 1e-2;
const DECAY: f64 = 1e-2;
/// Reports on end with the hidden pairs right that end a run that began without them.
const SURE: usize = 20;

/// The sizes of the blur over a matrix's root mean square, its draws, and the triples that it is read on.
const BLURS: [f64; 9] = [0.0, 0.02, 0.03, 0.05, 0.08, 0.12, 0.16, 0.2, 0.25];
const DRAWS: usize = 12;
const BLURRED: usize = 8192;
/// The pairs `(x, c)` whose 96 triples each are asked to average the division out of the scores.
const AVERAGED: usize = 64;
/// The size of the scores at which two solutions' losses are compared, and the loss at which a blur's size is read.
const COMMON: f64 = 4.0;
const LEVEL: f64 = 0.1;

/// Which values of `c` are kept: the first `count` of all of them shuffled by `seed`.
fn shifts(seed: u64, count: usize) -> [bool; P] {
    let mut order: Vec<usize> = (0..P).collect();
    Random(seed ^ 0x736869667473).shuffle(&mut order);
    let mut kept = [false; P];
    order[..count].iter().for_each(|&c| kept[c] = true);
    kept
}

/// The halves of `seed` with `hide` pairs hidden, and of them the triples of `count` values of `c`, in their order.
fn halves(seed: u64, hide: usize, count: usize) -> Divide {
    let mut data = Divide::hiding(seed, hide);
    let kept = shifts(seed, count);
    for rows in [&mut data.seen, &mut data.held, &mut data.hidden] {
        rows.retain(|row| kept[row[2] as usize]);
    }
    data
}

/// The data and shape of a run's directory, for `count` values of `c`.
fn opened(dir: &Path, count: usize) -> Result<(Shape, u64, Divide)> {
    if count == 0 || count > P {
        return Err(format!("solution-price: K is 1 to {P}").into());
    }
    let (shape, seed) = shape_of(dir)?;
    Ok((shape, seed, halves(seed, hidden_of(dir)?, count)))
}

/// The loss and the share answered of the first triples of each of the three sets, those trained on first.
fn report(model: &mut Recipe, data: &Divide, most: usize) -> Result<[(f64, f64); 3]> {
    let others = data.held.len() - data.hidden.len();
    let first = |rows: &[Row]| rows[..most.min(rows.len())].to_vec();
    let sets = [first(&data.seen), first(&data.held[..others]), first(&data.hidden)];
    let mut out = [(0.0, 0.0); 3];
    for (out, rows) in out.iter_mut().zip(&sets) {
        *out = answered(model, rows, false)?;
    }
    Ok(out)
}

fn train(dir: &Path, update: usize, out: &Path, length: usize, count: usize, cool: bool) -> Result<()> {
    let (shape, seed, data) = opened(dir, count)?;
    let cuda = Cuda::new()?;
    let weights = saved(dir, shape, update)?;
    let mut model = Recipe::new(&cuda, shape, &weights, BATCH, SCORE_WINDOWS, EVERY)?.with_trainer(Trainer::Fused);
    let run = Run {
        seed,
        batch: BATCH,
        updates: UPDATES,
        longer: 0,
        warmup: None,
        rate: RATE,
        decay: DECAY,
        decay_until: usize::MAX,
        then: Then::Nothing,
        fewer: None,
        order: seed,
        from: update,
        trainer: Trainer::Fused,
    };
    println!(
        "# {} from update {update} of {}, {count} values of c, {} triples trained on, {} of hidden pairs, seed {seed}",
        if cool { "cooling" } else { "training" },
        dir.display(),
        data.seen.len(),
        data.hidden.len()
    );
    let mut right = 0;
    let before = report(&mut model, &data, SAMPLE)?;
    println!("before  seen {:.4} acc {:.4}  pairs {:.4} acc {:.4}", before[0].0, before[0].1, before[2].0, before[2].1);
    let start = Instant::now();
    let mut done = 0;
    while done < length {
        let now = EVERY.min(length - done);
        let (tokens, targets, mut hyper) =
            run.windows(data.seen.len(), |i| asked(data.seen[i], false), update + done, now);
        if cool {
            cooled(&mut hyper, done, length);
        }
        model.load(&tokens, &targets, &hyper)?;
        (0..now).try_for_each(|slot| model.update(slot))?;
        done += now;
        let loss = model.train_loss()? / (now * BATCH) as f64;
        let [seen, held, pairs] = report(&mut model, &data, SAMPLE)?;
        println!(
            "{:6}  train {loss:.5}  seen {:.4} acc {:.4}  held-out {:.4} acc {:.4}  pairs {:.4} acc {:.4}  {:6.1} s",
            update + done,
            seen.0,
            seen.1,
            held.0,
            held.1,
            pairs.0,
            pairs.1,
            start.elapsed().as_secs_f64()
        );
        right = if pairs.1 >= 0.99 { right + 1 } else { 0 };
        if before[2].1 < 0.5 && right == SURE {
            println!("the hidden pairs are right: stopped");
            break;
        }
    }
    std::fs::create_dir_all(out)?;
    std::fs::copy(dir.join("shape.txt"), out.join("shape.txt"))?;
    let bytes: Vec<u8> = model.weights()?.iter().flat_map(|weight| weight.to_le_bytes()).collect();
    Ok(std::fs::write(out.join(format!("weights-{}.f32", update + done)), bytes)?)
}

/// The scalars of updates `done + 1` on with their rate, and its decay, lowered on a line that is 0 at `length`.
fn cooled(hyper: &mut [f32], done: usize, length: usize) {
    for (at, scalars) in hyper.chunks_mut(3).enumerate() {
        let left = (1.0 - (done + at + 1) as f64 / length as f64) as f32;
        scalars[0] = 1.0 - (1.0 - scalars[0]) * left;
        scalars[1] *= left;
    }
}

/// The scores of `rows`, each row's less their mean.
fn centered(model: &mut Recipe, rows: &[Row]) -> Result<Vec<f32>> {
    let windows: Vec<[u32; 3]> = rows.iter().map(|&[a, b, c, _]| [a, b, c]).collect();
    let mut scores = model.last_logits(&windows)?;
    for row in scores.chunks_mut(P) {
        let mean = row.iter().sum::<f32>() / P as f32;
        row.iter_mut().for_each(|score| *score -= mean);
    }
    Ok(scores)
}

fn root_mean_square(values: &[f32]) -> f64 {
    (values.iter().map(|&value| f64::from(value).powi(2)).sum::<f64>() / values.len().max(1) as f64).sqrt()
}

/// What of the scores is a clock: the shares of their mean square that the function of `q − x − c` closest to them takes,
/// first its shape over the wrong candidates, then its value at the answer against their mean.
fn clock_shares(scores: &[f32], rows: &[Row]) -> (f64, f64) {
    let mut clock = [0.0f64; P];
    for (row, scores) in rows.iter().zip(scores.chunks(P)) {
        for (distance, sum) in clock.iter_mut().enumerate() {
            *sum += f64::from(scores[(row[3] as usize + distance) % P]) / rows.len() as f64;
        }
    }
    let wrong = -clock[0] / (P - 1) as f64;
    let all = root_mean_square(scores).powi(2);
    let shape = clock[1..].iter().map(|value| (value - wrong).powi(2)).sum::<f64>() / P as f64;
    let spike = (clock[0].powi(2) + (P - 1) as f64 * wrong * wrong) / P as f64;
    (shape / all, spike / all)
}

/// The mean cross-entropy of `rows` with the scores times `factor`.
fn loss_at(scores: &[f32], rows: &[Row], factor: f64) -> f64 {
    let one = |(row, scores): (&Row, &[f32])| {
        let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f64 = scores.iter().map(|&score| (factor * f64::from(score - top)).exp()).sum();
        sum.ln() + factor * f64::from(top - scores[row[3] as usize])
    };
    rows.iter().zip(scores.chunks(P)).map(one).sum::<f64>() / rows.len().max(1) as f64
}

/// The margin of each row's answer over the best other candidate, from the least.
fn margins(scores: &[f32], rows: &[Row]) -> Vec<f64> {
    let one = |(row, scores): (&Row, &[f32])| {
        let answer = row[3] as usize;
        let best = (0..P).filter(|&q| q != answer).map(|q| scores[q]).fold(f32::NEG_INFINITY, f32::max);
        f64::from(scores[answer] - best)
    };
    let mut all: Vec<f64> = rows.iter().zip(scores.chunks(P)).map(one).collect();
    all.sort_by(f64::total_cmp);
    all
}

/// Where the curve through `points`, of a size and a loss, first reaches `level`, on lines between the logarithms.
fn crossing(points: &[(f64, f64)], level: f64) -> Option<f64> {
    let pair = points.windows(2).find(|pair| pair[0].1 < level && pair[1].1 >= level)?;
    let [(x0, y0), (x1, y1)] = [pair[0], pair[1]].map(|(size, loss)| (size.max(1e-6).ln(), loss.max(1e-12).ln()));
    Some((x0 + (x1 - x0) * (level.ln() - y0) / (y1 - y0)).exp())
}

/// The table and the matrices of `shape`, with the root mean square that each has in `weights`.
fn sizes(shape: Shape, weights: &[f32]) -> Vec<(std::ops::Range<usize>, f64)> {
    let mut starts = vec![0];
    for l in 0..shape.layers {
        starts.extend([shape.q(l), shape.k(l), shape.v(l), shape.out(l), shape.up(l), shape.down(l)]);
    }
    starts.push(shape.gains());
    starts.windows(2).map(|pair| (pair[0]..pair[1], root_mean_square(&weights[pair[0]..pair[1]]))).collect()
}

/// All 96 triples `(x b, b, c)` of each of the first [`AVERAGED`] pairs `(x, c)` that `seen` has, one pair after the other.
fn whole_pairs(seen: &[Row]) -> Vec<Row> {
    let mut pairs: Vec<(u32, u32)> = Vec::new();
    for &[_, _, c, q] in seen {
        let pair = ((q + P as u32 - c) % P as u32, c);
        if !pairs.contains(&pair) {
            pairs.push(pair);
        }
        if pairs.len() == AVERAGED {
            break;
        }
    }
    let triples = |&(x, c): &(u32, u32)| (1..P as u32).map(move |b| [x * b % P as u32, b, c, (x + c) % P as u32]);
    pairs.iter().flat_map(triples).collect()
}

/// The mean loss of the scores averaged over the 96 triples of each pair, `rows` as [`whole_pairs`] orders them: what is left
/// of the loss when the division makes no error of its own.
fn averaged_loss(scores: &[f32], rows: &[Row]) -> f64 {
    let each = P - 1;
    let mean = |scores: &[f32]| {
        (0..P).map(move |q| (0..each).map(|at| scores[at * P + q]).sum::<f32>() / each as f32).collect::<Vec<_>>()
    };
    let means: Vec<f32> = scores.chunks(each * P).flat_map(mean).collect();
    let answers: Vec<Row> = rows.iter().step_by(each).copied().collect();
    loss_at(&means, &answers, 1.0)
}

/// The mean loss of the triples trained on, that of the pairs with the division averaged out, and the share of the hidden
/// pairs' triples answered under each of [`BLURS`], the mean and its standard error over [`DRAWS`] draws, the same draws for
/// every model.
fn blurs(model: &mut Recipe, shape: Shape, weights: &[f32], data: &Divide) -> Result<Vec<Value>> {
    let mut random = Random(0x626c757232);
    let sizes = sizes(shape, weights);
    let mut losses = vec![Vec::new(); BLURS.len()];
    let (mut answers, mut added) = (losses.clone(), losses.clone());
    let pairs = whole_pairs(&data.seen);
    for _ in 0..DRAWS {
        let draws = random.normals(shape.gains(), 1.0);
        for (at, blur) in BLURS.iter().enumerate() {
            let mut moves = draws.clone();
            for (range, size) in &sizes {
                moves[range.clone()].iter_mut().for_each(|draw| *draw *= (blur * size) as f32);
            }
            model.shake(&moves)?;
            let [seen, _, hidden] = report(model, data, BLURRED)?;
            losses[at].push(seen.0);
            answers[at].push(hidden.1);
            added[at].push(averaged_loss(&centered(model, &pairs)?, &pairs));
        }
    }
    model.shake(&vec![0.0; shape.gains()])?;
    let line = |at: usize| {
        let [(loss, error), (added, added_error), (pairs, _)] = [&losses, &added, &answers].map(|all| mean(&all[at]));
        json!({"blur": BLURS[at], "loss": loss, "error": error, "added": added, "addedError": added_error, "pairs": pairs})
    };
    Ok((0..BLURS.len()).map(line).collect())
}

/// The mean and its standard error.
fn mean(values: &[f64]) -> (f64, f64) {
    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    let variance = values.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / (count - 1.0).max(1.0);
    (mean, (variance / count).sqrt())
}

/// The readings of one model.
fn reading(cuda: &Cuda, shape: Shape, weights: &[f32], data: &Divide) -> Result<Value> {
    let mut model = Recipe::new(cuda, shape, weights, 512, SCORE_WINDOWS, 1)?;
    let [seen, held, pairs] = report(&mut model, data, usize::MAX)?;
    let scores = centered(&mut model, &data.seen)?;
    let size = root_mean_square(&scores);
    let margins = margins(&scores, &data.seen);
    let at = |share: f64| margins[(share * margins.len() as f64) as usize] / size;
    let (shape_share, spike_share) = clock_shares(&scores, &data.seen);
    let curve = blurs(&mut model, shape, weights, data)?;
    let points: Vec<(f64, f64)> =
        curve.iter().map(|one| (one["blur"].as_f64().unwrap(), one["loss"].as_f64().unwrap())).collect();
    let of = |(loss, right): (f64, f64)| json!({"loss": loss, "right": right});
    let ups: Vec<f64> = sizes(shape, weights).iter().skip(5).step_by(6).map(|(_, size)| *size).collect();
    Ok(json!({
        "seen": of(seen), "held": of(held), "pairs": of(pairs),
        "scores": size, "clockShape": shape_share, "clockSpike": spike_share,
        "marginLeast": at(0.0), "marginLow": at(0.01), "marginMiddle": at(0.5),
        "lossAtCommonSize": loss_at(&scores, &data.seen, COMMON / size),
        "all": root_mean_square(&weights[..shape.gains()]), "ups": ups, "gains": &weights[shape.gains()..shape.offsets()],
        "blurs": curve, "survives": crossing(&points, LEVEL),
    }))
}

/// A report line of a log: the update, the training loss and the accuracies on the triples trained on and the hidden pairs.
fn parsed(line: &str) -> Option<(usize, f64, f64, f64)> {
    let words: Vec<&str> = line.split_whitespace().collect();
    let update = words.first()?.parse().ok()?;
    let after = |name: &str, more: usize| -> Option<f64> {
        words.get(words.iter().position(|word| *word == name)? + more)?.parse().ok()
    };
    Some((update, after("train", 1)?, after("seen", 3)?, after("pairs", 3)?))
}

/// The rest price of one log: of each stand its mean loss, the root mean square about it and the reports, then the first reports with
/// the hidden pairs above 10%, 50% and 99%, and the last with them.
fn rested(log: &str, from: usize, to: usize) -> String {
    let all: Vec<_> = log.lines().filter_map(parsed).filter(|line| line.0 > from && line.0 <= to).collect();
    let stand = |name: &str, stands: &dyn Fn(f64, f64) -> bool| {
        let losses: Vec<f64> = all.iter().filter(|line| stands(line.2, line.3)).map(|line| line.1).collect();
        if losses.is_empty() {
            return format!("{name} -");
        }
        let (middle, error) = mean(&losses);
        format!("{name} {middle:.5} ± {error:.5} of {}", losses.len())
    };
    let table = stand("table", &|seen, pairs| seen >= 0.95 && pairs < 0.1);
    let clock = stand("clock", &|_, pairs| pairs >= 0.95);
    let first = |least: f64| all.iter().find(|line| line.3 > least).map_or("-".to_string(), |line| line.0.to_string());
    let last = all.last().map_or("-".to_string(), |line| format!("{} seen {:.3} pairs {:.3}", line.0, line.2, line.3));
    format!("{table}  {clock}  pairs above 10% {} 50% {} 99% {}  last {last}", first(0.1), first(0.5), first(0.99))
}

pub fn run(args: &[String]) -> Result<()> {
    let usage = "usage: why solution-price train DIR UPDATE OUT LENGTH K [cool] | read DIR OUT.jsonl K UPDATE... | rest FROM TO LOG...";
    let words: Vec<&str> = args.iter().map(String::as_str).collect();
    match words[..] {
        ["train", dir, update, out, length, count, ref cool @ ..] if cool.is_empty() || cool == ["cool"] => {
            let (update, length, count) = (update.parse()?, length.parse()?, count.parse()?);
            train(Path::new(dir), update, Path::new(out), length, count, !cool.is_empty())
        }
        ["read", dir, out, count, ref updates @ ..] => {
            let (count, dir) = (count.parse()?, Path::new(dir));
            let (shape, seed, data) = opened(dir, count)?;
            let cuda = Cuda::new()?;
            let mut file = std::fs::OpenOptions::new().create(true).append(true).open(out)?;
            for update in updates {
                let update = update.parse()?;
                let mut line = reading(&cuda, shape, &saved(dir, shape, update)?, &data)?;
                line["model"] = json!(format!("{}:{update}", dir.display()));
                line["shifts"] = json!(count);
                line["seed"] = json!(seed);
                writeln!(file, "{line}")?;
                println!(
                    "{}:{update}  c {count}  seen {:.4} right {:.4}  pairs right {:.4}  survives {}  margin 1% {:.3} middle {:.3}",
                    dir.display(),
                    line["seen"]["loss"].as_f64().unwrap(),
                    line["seen"]["right"].as_f64().unwrap(),
                    line["pairs"]["right"].as_f64().unwrap(),
                    line["survives"],
                    line["marginLow"].as_f64().unwrap(),
                    line["marginMiddle"].as_f64().unwrap()
                );
            }
            Ok(())
        }
        ["rest", from, to, ref logs @ ..] => {
            let (from, to) = (from.parse()?, to.parse()?);
            for log in logs {
                println!("{log}  {}", rested(&std::fs::read_to_string(log)?, from, to));
            }
            Ok(())
        }
        _ => Err(usage.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_values_of_c_are_nested_and_keep_the_pairs() {
        for count in [3, 24, 97] {
            let (small, large) = (shifts(5, count), shifts(5, 97.min(count + 1)));
            assert_eq!(small.iter().filter(|&&kept| kept).count(), count);
            assert!((0..P).all(|c| !small[c] || large[c]));
        }
        let (all, some, kept) = (Divide::hiding(3, 500), halves(3, 500, 12), shifts(3, 12));
        let whole = halves(3, 500, 97);
        assert!(whole.seen == all.seen && whole.held == all.held && whole.hidden == all.hidden);
        for (some, all) in [(&some.seen, &all.seen), (&some.held, &all.held), (&some.hidden, &all.hidden)] {
            assert!(some.iter().all(|row| kept[row[2] as usize]));
            assert_eq!(some.len(), all.iter().filter(|row| kept[row[2] as usize]).count());
        }
        // The hidden triples end the held-out half.
        assert_eq!(some.held[some.held.len() - some.hidden.len()..], some.hidden[..]);
        assert_eq!(some.seen.len() + some.held.len(), 12 * P * (P - 1));
    }

    /// Scores that are a clock are one whole, half shape and half spike as made; a draw for each row has next to none.
    #[test]
    fn a_clock_is_found_and_noise_is_none() {
        let rows: Vec<Row> = Divide::new(1).seen[..20_000].to_vec();
        let mut random = Random(9);
        // Shape of mean square 1 / 97 over the wrong candidates, and a spike of the same mean square.
        let mut clock = [0.0f32; P];
        (clock[1], clock[2]) = ((0.5f32).sqrt(), -(0.5f32).sqrt());
        let top = ((P - 1) as f32 / P as f32).sqrt();
        clock.iter_mut().skip(1).for_each(|value| *value -= top / (P - 1) as f32);
        clock[0] = top;
        let of = |row: &Row| (0..P).map(|q| clock[(q + P - row[3] as usize) % P]).collect::<Vec<_>>();
        let scores: Vec<f32> = rows.iter().flat_map(of).collect();
        let (shape, spike) = clock_shares(&scores, &rows);
        assert!((shape - 0.5).abs() < 1e-3 && (spike - 0.5).abs() < 1e-3, "{shape} {spike}");
        let noise = random.normals(rows.len() * P, 1.0);
        let (shape, spike) = clock_shares(&noise, &rows);
        assert!(shape < 1e-3 && spike < 1e-3, "{shape} {spike}");
    }

    /// Margins and losses worked out by hand.
    #[test]
    fn margins_and_losses_are_those_of_the_scores() {
        let rows: Vec<Row> = vec![[1, 1, 0, 1], [2, 1, 0, 2]];
        let mut scores = vec![0.0f32; 2 * P];
        (scores[1], scores[P + 2], scores[P + 5]) = (3.0, 1.0, 2.0);
        assert_eq!(margins(&scores, &rows), vec![-1.0, 3.0]);
        let others = (P - 1) as f64;
        let want =
            ((1.0 + others * (-6.0f64).exp()).ln() + (4.0f64.exp() + 2.0f64.exp() + others - 1.0).ln() - 2.0) / 2.0;
        assert!((loss_at(&scores, &rows, 2.0) - want).abs() < 1e-9);
    }

    /// Errors of the division that cancel over a pair's triples leave the loss of the pairs' own scores.
    #[test]
    fn the_division_is_averaged_out() {
        let rows = whole_pairs(&Divide::new(2).seen);
        assert_eq!(rows.len(), AVERAGED * (P - 1));
        assert!(rows.iter().all(|&[a, b, c, q]| (a + b * c) % P as u32 == q * b % P as u32));
        let mut scores = vec![0.0f32; rows.len() * P];
        for (at, row) in rows.iter().enumerate() {
            scores[at * P + row[3] as usize] = 3.0;
            // Every other triple takes from the answer what its neighbour gives it.
            let wrong = (row[3] as usize + 1) % P;
            scores[at * P + wrong] = if at % 2 == 0 { 40.0 } else { -40.0 };
        }
        let want = (1.0 + (P - 1) as f64 * (-3.0f64).exp()).ln();
        assert!((averaged_loss(&scores, &rows) - want).abs() < 1e-6);
        assert!(loss_at(&scores, &rows, 1.0) > 15.0);
    }

    /// A loss that goes by the square of the blur is met where the square says.
    #[test]
    fn the_crossing_of_a_square() {
        let points: Vec<(f64, f64)> = BLURS.iter().map(|&blur| (blur, 90.0 * blur * blur)).collect();
        let at = crossing(&points, 0.1).unwrap();
        assert!((at - (0.1f64 / 90.0).sqrt()).abs() < 1e-9, "{at}");
        assert_eq!(crossing(&points, 10.0), None);
    }

    #[test]
    fn cooling_ends_at_a_rate_of_nothing() {
        let mut hyper = [0.9f32, 2.0, 0.5].repeat(4);
        cooled(&mut hyper, 0, 4);
        assert!((hyper[0] - 0.925).abs() < 1e-6 && (hyper[1] - 1.5).abs() < 1e-6 && hyper[2] == 0.5);
        assert_eq!(hyper[9..], [1.0, 0.0, 0.5]);
    }

    #[test]
    fn a_log_is_read_by_its_stands() {
        let line = |update: usize, loss: f64, seen: f64, pairs: f64| {
            format!(
                "{update:6}  train {loss:.4}  seen 0.1 acc {seen:.4}  held-out 0.1 acc 0.9  pairs 1.0 acc {pairs:.4}  1.0 s\n"
            )
        };
        let log = [
            "# a head\n".to_string(),
            line(250, 9.0, 0.99, 0.0),
            line(500, 0.2, 0.96, 0.01),
            line(750, 0.4, 0.97, 0.05),
            line(1000, 0.3, 0.9, 0.05),
            line(1250, 0.1, 0.99, 0.6),
            line(1500, 0.02, 1.0, 1.0),
        ]
        .concat();
        let out = rested(&log, 250, 2000);
        assert!(out.starts_with("table 0.30000 ± 0.10000 of 2  clock 0.02000 ± 0.00000 of 1"), "{out}");
        assert!(out.contains("10% 1250 50% 1250 99% 1500"), "{out}");
    }
}
