//! Factorial ablation of RMSNorm sites in Capri-Milli attention.
mod legacy;

use super::{
    Engine, MILLI_ATTENTION_MASK_BITS, MILLI_JOINT_QK_NORM, MILLI_KEY_INPUT_FLIP, MILLI_KEY_NORM,
    MILLI_QUERY_INPUT_FLIP, MILLI_QUERY_NORM, MILLI_SCORE_NORM_AFTER, MILLI_SCORE_NORM_BEFORE,
    Result, RotaryContext, Shape,
};
use crate::random::Random;
use kernite_cuda::{Cuda, Stream};
use serde_json::json;
use std::{
    fs::{self, File},
    io::{self, BufWriter, LineWriter, Write},
    path::Path,
    sync::atomic::{AtomicUsize, Ordering},
    thread,
    time::Instant,
};

const MODULUS: u32 = 97;
const BATCH: usize = 512;
const LENGTH: usize = 2;
type Example = [u32; 3];

/// The grid's depths, seeds and attention norm masks.
const DEPTHS: [usize; 3] = [32, 64, 128];
const SEEDS: [u32; 3] = [11, 17, 23];

pub(crate) use legacy::collect;

fn split(seed: u32) -> (Vec<Example>, Vec<Example>) {
    let mut data: Vec<_> = (1..MODULUS)
        .flat_map(|b| (0..MODULUS).map(move |q| [(b * q) % MODULUS, b, q]))
        .collect();
    Random::words(&[seed, 0x73706c69]).shuffle(&mut data);
    let held_out = data.split_off(data.len() / 2);
    (data, held_out)
}

#[derive(Default)]
struct Batch {
    tokens: Vec<u32>,
    labels: Vec<u32>,
}

impl Batch {
    fn pack(&mut self, examples: impl IntoIterator<Item = Example>) {
        self.tokens.clear();
        self.labels.clear();
        for [a, b, q] in examples {
            self.tokens.extend([a, b]);
            self.labels.extend([u32::MAX, q]);
        }
    }

    fn size(&self) -> usize {
        self.tokens.len() / LENGTH
    }
}

/// Where a case's kernels run: the null stream, or a worker's stream apart, whose kernels
/// run beside those of the other workers.
struct Queue(Option<Stream>);

impl Queue {
    /// Runs `work` once the work enqueued before it is done. The host's copies in `work`
    /// wait for the null stream's work alone, and not for that of a stream apart.
    fn after<R>(&self, work: impl FnOnce() -> Result<R>) -> Result<R> {
        let Some(stream) = &self.0 else {
            return work();
        };
        stream.sync()?;
        // SAFETY: a case's kernels reach only the memory of its own engine.
        unsafe { stream.run(work) }
    }
}

fn evaluate(engine: &mut Engine, held_out: &[Example], queue: &Queue) -> Result<(usize, f64)> {
    let mut pack = Batch::default();
    let mut correct = 0;
    let mut loss = 0.0;
    for batch in held_out.chunks(BATCH) {
        pack.pack(batch.iter().copied());
        let rows = pack.tokens.len();
        queue.after(|| engine.forward(&pack.tokens, &pack.labels, pack.size(), LENGTH))?;
        let predictions = queue.after(|| Ok(engine.predictions.part(..rows).unwrap().read()?))?;
        correct += predictions
            .chunks_exact(LENGTH)
            .zip(batch)
            .filter(|(prediction, row)| prediction[1] == row[2])
            .count();
        loss += queue
            .after(|| engine.losses(rows))?
            .into_iter()
            .map(f64::from)
            .sum::<f64>();
    }
    Ok((correct, loss / held_out.len() as f64))
}

#[derive(Clone, Copy)]
struct Case {
    mask: u16,
    depth: usize,
    seed: u32,
}

impl Case {
    fn name(self) -> String {
        format!("d{}-s{}-m{}", self.depth, self.seed, self.mask)
    }
}

fn check(budget: u32, peak_rate: f32) -> Result<()> {
    if budget == 0 || !peak_rate.is_finite() || peak_rate <= 0.0 {
        return Err("expected a positive budget and learning rate".into());
    }
    Ok(())
}

pub(crate) fn run(
    mask: u16,
    depth: usize,
    seed: u32,
    budget: u32,
    peak_rate: f32,
    out: &Path,
) -> Result<()> {
    if !DEPTHS.contains(&depth) {
        return Err("expected depth 32, 64 or 128".into());
    }
    check(budget, peak_rate)?;
    let case = Case { mask, depth, seed };
    train(
        case,
        (budget, peak_rate),
        out,
        &Queue(None),
        &mut io::stderr(),
    )
}

fn grid_mask(mask: u16, tie_qk_inputs: bool) -> bool {
    const BOTH: u16 = MILLI_QUERY_NORM | MILLI_KEY_NORM;
    const SCORES: u16 = MILLI_SCORE_NORM_AFTER | MILLI_SCORE_NORM_BEFORE;
    const INPUT_FLIPS: u16 = MILLI_QUERY_INPUT_FLIP | MILLI_KEY_INPUT_FLIP;
    matches!(
        mask & (BOTH | MILLI_JOINT_QK_NORM),
        0 | BOTH | MILLI_JOINT_QK_NORM
    ) && mask & SCORES != SCORES
        && (!tie_qk_inputs || matches!(mask & INPUT_FLIPS, 0 | INPUT_FLIPS))
}

fn grid_cases(bits: u64, tie_qk_inputs: bool) -> impl Iterator<Item = Case> {
    let mask_count = 1u16 << bits;
    let current = bits == u64::from(MILLI_ATTENTION_MASK_BITS);
    DEPTHS.iter().rev().flat_map(move |&depth| {
        SEEDS.iter().flat_map(move |&seed| {
            (0..mask_count)
                .filter(move |&mask| !current || grid_mask(mask, tie_qk_inputs))
                .map(move |mask| Case { mask, depth, seed })
        })
    })
}

#[test]
fn grid_crosses_tied_qk_inputs_with_three_qk_output_and_score_modes() {
    let cases: Vec<_> = grid_cases(u64::from(MILLI_ATTENTION_MASK_BITS), true)
        .filter(|case| case.depth == 128 && case.seed == 11)
        .collect();
    assert_eq!(cases.len(), 2304);
    assert!(!cases.iter().any(|case| matches!(case.mask & 24, 8 | 16)));
    assert!(
        !cases
            .iter()
            .any(|case| matches!(case.mask & 1536, 512 | 1024))
    );
    for inputs in [0, 1, 1536, 1537] {
        for qk in [0, 24, MILLI_JOINT_QK_NORM] {
            for scores in [0, MILLI_SCORE_NORM_AFTER, MILLI_SCORE_NORM_BEFORE] {
                assert!(cases.iter().any(|case| case.mask == (inputs | qk | scores)));
            }
        }
    }
}

/// Runs the grid in `out`, `workers` at once, each on a stream apart of its
/// worker thread. A case's curve and summary go to its directory, and its log beside it.
/// The deepest cases go first, so that the last to start are the shortest.
pub(crate) fn run_grid(
    out: &Path,
    budget: u32,
    peak_rate: f32,
    workers: usize,
    reuse: Option<&Path>,
) -> Result<()> {
    check(budget, peak_rate)?;
    if workers == 0 {
        return Err("expected at least one worker".into());
    }
    let source_bits = if let Some(source) = reuse {
        let bits = legacy::prepare(out, source, budget, peak_rate)?;
        collect(out)?;
        bits
    } else {
        0
    };
    fs::write(
        out.join(legacy::MASK_BITS_FILE),
        format!("{MILLI_ATTENTION_MASK_BITS}\n"),
    )?;
    let cases: Vec<_> = grid_cases(u64::from(MILLI_ATTENTION_MASK_BITS), true)
        .filter(|case| !legacy::covers(case.mask, source_bits))
        .collect();
    let next = AtomicUsize::new(0);
    let failures = AtomicUsize::new(0);
    thread::scope(|scope| {
        for _ in 0..workers.min(cases.len()) {
            scope.spawn(|| {
                let queue = Cuda::new()
                    .and_then(|cuda| cuda.stream_apart(false))
                    .map(|stream| Queue(Some(stream)))
                    .map_err(|e| e.to_string());
                while let Some(&case) = cases.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let name = case.name();
                    println!("{name}");
                    let log = out.join(format!("{name}.log"));
                    let trained = File::create(&log).map_err(Into::into).and_then(|file| {
                        let mut file = LineWriter::new(file);
                        let trained = match &queue {
                            Ok(queue) => {
                                let run = (budget, peak_rate);
                                train(case, run, &out.join(&name), queue, &mut file)
                            }
                            Err(e) => Err(e.clone().into()),
                        };
                        if let Err(e) = &trained {
                            writeln!(file, "Error: {e}")?;
                        }
                        trained
                    });
                    if trained.is_err() {
                        failures.fetch_add(1, Ordering::Relaxed);
                        eprintln!("Failed: {}", log.display());
                    }
                }
            });
        }
    });
    let pending = if reuse.is_some() { collect(out)? } else { 0 };
    match (failures.into_inner(), pending) {
        (0, 0) => Ok(()),
        (0, pending) => Err(format!(
            "{pending} legacy cases still pending. Run capri milli-division-collect {} to retry collection.",
            out.display()
        )
        .into()),
        (failed, _) => Err(format!("{failed} runs failed").into()),
    }
}

fn train(
    case: Case,
    (budget, peak_rate): (u32, f32),
    out: &Path,
    queue: &Queue,
    log: &mut dyn Write,
) -> Result<()> {
    let Case { mask, depth, seed } = case;
    let shape = Shape {
        vocab: MODULUS as usize,
        width: 32,
        heads: 1,
        layers: depth,
        max_batch: BATCH,
        max_length: LENGTH,
        ffn_width: None,
        middle_passes: 1,
    };
    // Built on the null stream: `alloc` zeroes a buffer on the current stream without
    // waiting, and the initial weights are then copied in by the host, which waits for
    // the null stream's zeros but would not wait for those of a stream apart.
    let mut engine = Engine::milli_attention_norms(shape, seed, mask)?;
    let (train, held_out) = split(seed);
    let mut sampler = Random::words(&[seed, 0x62617463]);
    let mut order: Vec<_> = (0..train.len()).collect();
    let mut start = order.len();
    let mut pack = Batch::default();
    fs::create_dir(out)?;
    let mut curve = BufWriter::new(File::create(out.join("curve.csv"))?);
    writeln!(
        curve,
        "step,train_batch_loss,held_out_correct,held_out_loss,seconds"
    )?;
    let started = Instant::now();
    let mut best = 0;
    let mut last = 0;
    let mut first_perfect = None;
    let mut status = "budget";
    let mut steps = 0;
    for step in 0..=budget {
        let mut batch_loss = None;
        if step > 0 {
            if start == order.len() {
                sampler.shuffle(&mut order);
                start = 0;
            }
            let end = (start + BATCH).min(order.len());
            pack.pack(order[start..end].iter().map(|&i| train[i]));
            start = end;
            let batch = queue.after(|| {
                engine.forward_batch(
                    &pack.tokens,
                    &pack.labels,
                    pack.size(),
                    LENGTH,
                    RotaryContext::<2>::Linear,
                )
            })?;
            let loss = queue.after(|| engine.mean_loss(&pack.labels))?;
            if !loss.is_finite() {
                steps = step;
                status = "nonfinite_train_loss";
                break;
            }
            batch_loss = Some(loss);
            queue.after(|| engine.backward(batch))?;
            let rate = peak_rate * step.min(10) as f32 / 10.0;
            if !queue.after(|| engine.adamw_with_profile::<true>(step, rate))? {
                steps = step;
                status = "nonfinite_frequency_gradient";
                break;
            }
        }
        steps = step;
        if step.is_multiple_of(10) || step == budget {
            let (correct, loss) = evaluate(&mut engine, &held_out, queue)?;
            if !loss.is_finite() {
                status = "nonfinite_held_out_loss";
                break;
            }
            last = correct;
            best = best.max(correct);
            let batch_loss = batch_loss.map_or_else(String::new, |loss| loss.to_string());
            let seconds = started.elapsed().as_secs_f64();
            writeln!(curve, "{step},{batch_loss},{correct},{loss},{seconds:.3}")?;
            curve.flush()?;
            writeln!(
                log,
                "mask {mask}, depth {depth}, seed {seed}, step {step}: {correct}/{} ({seconds:.1}s)",
                held_out.len()
            )?;
            if correct == held_out.len() {
                status = "perfect";
                first_perfect = Some(step);
                break;
            }
        }
    }
    let result = json!({
        "mask": mask, "mask_bits": MILLI_ATTENTION_MASK_BITS, "depth": depth,
        "seed": seed, "budget": budget, "peak_rate": peak_rate,
        "status": status, "step": steps, "first_perfect": first_perfect,
        "best_correct": best, "last_correct": last, "held_out": held_out.len(),
        "seconds": started.elapsed().as_secs_f64(), "gpu": engine.gpu(),
    });
    fs::write(out.join("result.tmp"), serde_json::to_vec_pretty(&result)?)?;
    fs::rename(out.join("result.tmp"), out.join("result.json"))?;
    Ok(())
}
