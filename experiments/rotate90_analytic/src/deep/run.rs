//! A training run of one residual stack: the updates of a seed, and what they score.
use super::Stack;
use super::model::CHUNK;
use crate::batch::{Batches, Scalars, pack};
use crate::data::{self, HALF, Row, Sampler, Split};
use crate::engine::Engine;
use crate::sweep::Stats;
use crate::{AdamW, Arm, Result};
use kernite_cuda::{Cuda, Event, Stream, Timed};
use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::path::Path;

/// Depth up to which the training of a step runs beside the scoring of the step before it. Deeper
/// stacks fill the GPU with either, so that running both only makes them wait for each other.
const OVERLAP_DEPTH: usize = 64;

/// What a run overlaps its kernels with: a stream of `train` and `update`, one of `score` and
/// `finish`, and the events that order the streams.
struct Overlap {
    updating: Stream,
    scoring: Stream,
    /// Recorded after the `update` of the last step.
    updated: Event,
    /// Recorded after the `finish` of the last step, and so of its scoring.
    scored: Event,
}

impl Overlap {
    fn new(cuda: &Cuda) -> Result<Self> {
        Ok(Self {
            updating: cuda.stream()?,
            scoring: cuda.stream()?,
            updated: cuda.event()?,
            scored: cuda.event()?,
        })
    }
}

/// Train a stack for at most `cap` updates of a seed, until it scores every held-out equation.
/// The curve goes to the new file `path`, and the weights beside it.
pub(crate) fn run(arm: Arm, seed: u32, cap: u32, path: &Path, optimizer: AdamW) -> Result<()> {
    let overlap = arm.depth() <= OVERLAP_DEPTH;
    run_overlapped(arm, seed, cap, path, optimizer, overlap)
}

/// `run`, where `overlap` says whether the training of a step runs beside the scoring of the step
/// before it. The results do not depend on it.
pub(super) fn run_overlapped(
    arm: Arm,
    seed: u32,
    cap: u32,
    path: &Path,
    optimizer: AdamW,
    overlap: bool,
) -> Result<()> {
    let split = Split::new(seed);
    let mut sampler = Sampler::new(seed);
    let initial = data::initial(seed, arm.width(), arm.depth());
    let mut stack = Stack::new(Cuda::new()?, arm.stack_scale(), &initial)?;
    println!(
        "W32 plain residual: {} layers, fixed write scale {:.9}, {} parameters",
        arm.depth(),
        arm.stack_scale(),
        initial.len()
    );
    let heldout = stack.cuda.upload(&pack(&split.heldout))?;
    let training = stack.cuda.upload(&pack(&split.train))?;
    let (correct, loss) = stack.evaluate(&heldout, HALF)?;
    let file = OpenOptions::new().write(true).create_new(true).open(path)?;
    let mut log = BufWriter::new(file);
    writeln!(
        log,
        "step,heldout_correct,heldout_total,heldout_loss,elapsed_seconds"
    )?;
    writeln!(log, "0,{correct},{HALF},{loss:.9},0")?;
    log.flush()?;
    println!(
        "{arm:?} seed {seed} on {}, lr {}, embedding decay {}, other weight decay {}: step 0 {correct}/{HALF}, loss {loss:.5}",
        stack.cuda.name(),
        optimizer.learning_rate,
        optimizer.embedding_decay,
        optimizer.weight_decay
    );
    let mut stats = Stats::default();
    stats.observe(0, correct);
    let marks = (0..CHUNK)
        .map(|_| Ok(stack.cuda.timed_event()?))
        .collect::<Result<Vec<Event<Timed>>>>()?;
    let overlap = overlap.then(|| Overlap::new(&stack.cuda)).transpose()?;
    let start = stack.cuda.timed_event()?;
    start.record()?;
    let mut next = 1;
    'chunks: while next <= cap {
        let last = cap.min(next + CHUNK - 1);
        let batches: Vec<Vec<Row>> = (next..=last)
            .map(|_| sampler.next().iter().map(|&i| split.train[i]).collect())
            .collect();
        let batches = Batches::new(&stack.cuda, &batches)?;
        for (column, step) in (next..=last).enumerate() {
            let batch = batches.at(column);
            let overlap = overlap.as_ref();
            let train_and_update = || -> Result<()> {
                stack.train(batch)?;
                if let Some(overlap) = overlap {
                    overlap.scored.wait()?;
                }
                stack.update::<false>(batch, &Scalars::new(step, optimizer))?;
                if let Some(overlap) = overlap {
                    overlap.updated.record()?;
                }
                Ok(())
            };
            let score_and_finish = || -> Result<()> {
                if let Some(overlap) = overlap {
                    overlap.updated.wait()?;
                }
                stack.score(&heldout, HALF)?;
                stack.finish(HALF, column as u32)?;
                if let Some(overlap) = overlap {
                    overlap.scored.record()?;
                }
                marks[column].record()?;
                Ok(())
            };
            match overlap {
                // SAFETY: the rows that `train` writes are only read by the `update` that follows
                // it on the same stream. `update` waits for `scored`: nothing of the scoring
                // before it is then running, which read what `update` writes, and `finish`, which
                // sets `done`, has run. `score` and `finish` wait for `updated`.
                Some(overlap) => unsafe {
                    overlap.updating.run(train_and_update)?;
                    overlap.scoring.run(score_and_finish)?;
                },
                None => {
                    train_and_update()?;
                    score_and_finish()?;
                }
            }
        }
        let updates = (last - next + 1) as usize;
        marks[updates - 1].sync()?;
        let (counts, totals) = stack.log(updates)?;
        for (column, step) in (next..=last).enumerate() {
            let (correct, loss) = (counts[column] as usize, totals[column] / HALF as f64);
            if !loss.is_finite() {
                log.flush()?;
                return Err("nonfinite evaluation loss".into());
            }
            let seconds = marks[column].duration_since(&start)?.as_secs_f64();
            writeln!(log, "{step},{correct},{HALF},{loss:.9},{seconds:.6}")?;
            stats.observe(step, correct);
            let last_step = correct == HALF || step == cap;
            if last_step || step % 500 == 0 || stats.first99 == Some(step) {
                println!(
                    "{arm:?} seed {seed} step {step}: {correct}/{HALF}, loss {loss:.5}, first99 {:?}, best {:?}, {seconds:.3}s",
                    stats.first99,
                    (stats.best_step, stats.best_correct)
                );
            }
            if last_step {
                log.flush()?;
                // A finished run keeps the weights of the update that finished it: the updates
                // of its chunk after that were skipped.
                let (train, train_loss) = stack.evaluate(&training, HALF)?;
                println!("Training half at step {step}: {train}/{HALF}, loss {train_loss:.7}");
                let weights: Vec<u8> = stack
                    .params
                    .read()?
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect();
                // Row-major little-endian FP32: E followed by each layer matrix in order.
                OpenOptions::new()
                    .create_new(true)
                    .write(true)
                    .open(path.with_extension("f32"))?
                    .write_all(&weights)?;
                break 'chunks;
            }
        }
        log.flush()?;
        next = last + 1;
    }
    let mut engine = Engine::new(arm, seed)?;
    engine.params.write(&stack.params.read()?)?;
    drop(stack);
    for batch in [1, data::BATCH] {
        let ms = engine.prediction_ms(&split.heldout[..batch], 200)?;
        println!(
            "Forward including min-argmax, {batch} device-resident examples: {ms:.6} ms/batch (200 repetitions)"
        );
    }
    Ok(())
}
