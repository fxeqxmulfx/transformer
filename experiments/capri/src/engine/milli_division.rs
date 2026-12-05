//! Factorial ablation of RMSNorm sites in Capri-Milli attention.
mod batch;
mod cpu;
mod grid;
mod legacy;
mod replay;
mod step;

use super::{
    MILLI_ATTENTION_MASK_BITS, MILLI_JOINT_QK_NORM, MILLI_KEY_INPUT_FLIP, MILLI_KEY_NORM,
    MILLI_QUERY_INPUT_FLIP, MILLI_QUERY_NORM, MILLI_SCORE_MODES, Result,
};
use crate::random::Random;
use kernite_cuda::Cuda;
use replay::SLOTS;
use serde_json::json;
use std::{
    fs::{self, File},
    io::{self, BufWriter, Write},
    path::Path,
    time::Instant,
};

const MODULUS: u32 = 97;
const BATCH: usize = 512;
const LENGTH: usize = 2;
type Example = [u32; 3];

/// The grid's depths, seeds and attention norm masks.
const DEPTHS: [usize; 3] = [32, 64, 128];
const SEEDS: [u32; 3] = [11, 17, 23];

pub(crate) use grid::run_grid;
pub(crate) use legacy::collect;

fn split(seed: u32) -> (Vec<Example>, Vec<Example>) {
    let mut data: Vec<_> = (1..MODULUS)
        .flat_map(|b| (0..MODULUS).map(move |q| [(b * q) % MODULUS, b, q]))
        .collect();
    Random::words(&[seed, 0x73706c69]).shuffle(&mut data);
    let held_out = data.split_off(data.len() / 2);
    (data, held_out)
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

/// Trains one case in `out`, on the CPU where `cpu` says and otherwise on the GPU.
pub(crate) fn run(
    case: (u16, usize, u32),
    budget: u32,
    peak_rate: f32,
    out: &Path,
    cpu: bool,
    silu: bool,
) -> Result<()> {
    let (mask, depth, seed) = case;
    if !DEPTHS.contains(&depth) {
        return Err("expected depth 32, 64 or 128".into());
    }
    check(budget, peak_rate)?;
    let case = Case { mask, depth, seed };
    let run = (budget, peak_rate);
    if cpu {
        let mut core = cpu::Core::new(case)?;
        train(case, run, out, &mut core, &mut io::stderr())
    } else {
        let stream = Cuda::new()?.stream_apart(false)?;
        let mut gpu = replay::Gpu::with_activation(case, &stream, silu)?;
        train(case, run, out, &mut gpu, &mut io::stderr())
    }
}

fn grid_mask(mask: u16, tie_qk_inputs: bool) -> bool {
    const BOTH: u16 = MILLI_QUERY_NORM | MILLI_KEY_NORM;
    const INPUT_FLIPS: u16 = MILLI_QUERY_INPUT_FLIP | MILLI_KEY_INPUT_FLIP;
    matches!(
        mask & (BOTH | MILLI_JOINT_QK_NORM),
        0 | BOTH | MILLI_JOINT_QK_NORM
    ) && (mask & MILLI_SCORE_MODES).count_ones() <= 1
        && (!tie_qk_inputs || matches!(mask & INPUT_FLIPS, 0 | INPUT_FLIPS))
}

fn grid_cases(bits: u64, tie_qk_inputs: bool) -> impl Iterator<Item = Case> {
    let last_mask = ((1u32 << bits) - 1) as u16;
    DEPTHS.iter().rev().flat_map(move |&depth| {
        SEEDS.iter().flat_map(move |&seed| {
            (0..=last_mask)
                .filter(move |&mask| bits < 14 || grid_mask(mask, tie_qk_inputs))
                .map(move |mask| Case { mask, depth, seed })
        })
    })
}

#[test]
fn grid_crosses_tied_inputs_qk_modes_score_orders_and_residual_gains() {
    use super::{
        MILLI_NO_ATTENTION_DEPTH_GAIN, MILLI_SCORE_NORM_AFTER, MILLI_SCORE_NORM_BEFORE,
        MILLI_SCORE_NORM_BOTH,
    };
    let cases: Vec<_> = grid_cases(u64::from(MILLI_ATTENTION_MASK_BITS), true)
        .filter(|case| case.depth == 128 && case.seed == 11)
        .collect();
    assert_eq!(cases.len(), 6144);
    assert!(!cases.iter().any(|case| matches!(case.mask & 24, 8 | 16)));
    assert!(
        !cases
            .iter()
            .any(|case| matches!(case.mask & 1536, 512 | 1024))
    );
    for inputs in [0, 1, 1536, 1537] {
        for qk in [0, 24, MILLI_JOINT_QK_NORM] {
            for scores in [
                0,
                MILLI_SCORE_NORM_AFTER,
                MILLI_SCORE_NORM_BEFORE,
                MILLI_SCORE_NORM_BOTH,
            ] {
                for gain in [0, MILLI_NO_ATTENTION_DEPTH_GAIN] {
                    assert!(
                        cases
                            .iter()
                            .any(|case| case.mask == (inputs | qk | scores | gain))
                    );
                }
            }
        }
    }
}

/// What trains a case: a stream of the GPU, or a core of the CPU.
trait Device {
    /// The held-out score: correct answers and mean loss.
    fn score(&mut self, held_out: &[Example]) -> Result<(usize, f64)>;
    /// Makes the updates from `first` on, one-based, each of a batch at a rate, and gives the mean loss of each and
    /// whether its frequency gradient was finite, in order. It may leave out those after one that was not finite.
    fn updates(&mut self, first: u32, work: &[(Vec<Example>, f32)]) -> Result<Vec<(f64, bool)>>;
    /// The GPU, if the device is one.
    fn gpu(&self) -> Option<String>;
    fn activation(&self) -> &'static str {
        "relu"
    }
}

/// Trains one case on `device`, its updates and held-out scores in turn: a score every ten
/// updates and at the budget, until the budget, a perfect score or a value that is not finite. The
/// curve and the summary go to `out`, and a line of each score to `log`.
fn train(
    case: Case,
    run: (u32, f32),
    out: &Path,
    device: &mut dyn Device,
    log: &mut dyn Write,
) -> Result<()> {
    let mut run = Run::new(case, run, out)?;
    loop {
        let score = device.score(&run.held_out)?;
        if run.scored(score, log)? {
            break;
        }
        let (first, work) = run.work();
        let outcomes = device.updates(first, &work)?;
        if run.updated(first, work.len(), &outcomes)? {
            break;
        }
    }
    run.finish(device.gpu(), device.activation())
}

/// A case in training: its data and batch order, its curve, and what it has reached. `train`
/// takes it through its scores and updates in turn; a batch takes many through theirs at once.
struct Run {
    case: Case,
    budget: u32,
    peak_rate: f32,
    held_out: Vec<Example>,
    batches: Batches,
    out: std::path::PathBuf,
    curve: BufWriter<File>,
    started: Instant,
    best: usize,
    last: usize,
    first_perfect: Option<u32>,
    status: &'static str,
    steps: u32,
    batch_loss: Option<f64>,
}

impl Run {
    /// The case at initialization, its directory `out` made with the header of its curve.
    fn new(case: Case, (budget, peak_rate): (u32, f32), out: &Path) -> Result<Self> {
        let (train, held_out) = split(case.seed);
        let batches = Batches::new(case.seed, train);
        fs::create_dir(out)?;
        let mut curve = BufWriter::new(File::create(out.join("curve.csv"))?);
        writeln!(
            curve,
            "step,train_batch_loss,held_out_correct,held_out_loss,seconds"
        )?;
        Ok(Self {
            case,
            budget,
            peak_rate,
            held_out,
            batches,
            out: out.to_path_buf(),
            curve,
            started: Instant::now(),
            best: 0,
            last: 0,
            first_perfect: None,
            status: "budget",
            steps: 0,
            batch_loss: None,
        })
    }

    /// Takes the held-out score of the current step: correct answers and mean loss. Says whether
    /// the case is done: a loss that is not finite, a perfect score, or the budget.
    fn scored(&mut self, (correct, loss): (usize, f64), log: &mut dyn Write) -> Result<bool> {
        let Case { mask, depth, seed } = self.case;
        if !loss.is_finite() {
            self.status = "nonfinite_held_out_loss";
            return Ok(true);
        }
        self.last = correct;
        self.best = self.best.max(correct);
        let shown = self
            .batch_loss
            .map_or_else(String::new, |loss: f64| loss.to_string());
        let seconds = self.started.elapsed().as_secs_f64();
        let steps = self.steps;
        writeln!(self.curve, "{steps},{shown},{correct},{loss},{seconds:.3}")?;
        self.curve.flush()?;
        writeln!(
            log,
            "mask {mask}, depth {depth}, seed {seed}, step {steps}: {correct}/{} ({seconds:.1}s)",
            self.held_out.len()
        )?;
        if correct == self.held_out.len() {
            self.status = "perfect";
            self.first_perfect = Some(steps);
            return Ok(true);
        }
        Ok(steps == self.budget)
    }

    /// The updates up to the next score, which comes every ten and at the budget: the first one,
    /// one-based, and each one's batch and rate.
    fn work(&mut self) -> (u32, Vec<(Vec<Example>, f32)>) {
        let steps = self.steps;
        let updates = steps + 1..=((steps / SLOTS as u32 + 1) * SLOTS as u32).min(self.budget);
        let work = updates
            .map(|step| (self.batches.next(), rate(self.peak_rate, step)))
            .collect();
        (steps + 1, work)
    }

    /// Takes the mean loss and frequency check of each of the `count` updates from `first`, in
    /// order, as far as the device gave them. Says whether the case is done: a value that is not
    /// finite.
    fn updated(&mut self, first: u32, count: usize, outcomes: &[(f64, bool)]) -> Result<bool> {
        let last_step = first + count as u32 - 1;
        for (step, &(loss, finite_frequencies)) in (first..=last_step).zip(outcomes) {
            self.steps = step;
            if !loss.is_finite() {
                self.status = "nonfinite_train_loss";
                return Ok(true);
            }
            if !finite_frequencies {
                self.status = "nonfinite_frequency_gradient";
                return Ok(true);
            }
            self.batch_loss = Some(loss);
        }
        if self.steps != last_step {
            return Err("the device left out updates that were finite".into());
        }
        Ok(false)
    }

    /// Writes the case's summary, for a run on the GPU `gpu`, or on the CPU, with `activation`.
    fn finish(mut self, gpu: Option<String>, activation: &str) -> Result<()> {
        let Case { mask, depth, seed } = self.case;
        self.curve.flush()?;
        let gains = super::ResidualGains::new(mask, depth);
        let result = json!({
            "mask": mask, "mask_bits": MILLI_ATTENTION_MASK_BITS, "depth": depth,
            "seed": seed, "budget": self.budget, "peak_rate": self.peak_rate,
            "activation": activation,
            "attention_residual_gain": gains.attention, "ffn_residual_gain": gains.depth,
            "status": self.status, "step": self.steps, "first_perfect": self.first_perfect,
            "best_correct": self.best, "last_correct": self.last, "held_out": self.held_out.len(),
            "seconds": self.started.elapsed().as_secs_f64(),
            "device": if gpu.is_some() { "gpu" } else { "cpu" }, "gpu": gpu,
        });
        fs::write(
            self.out.join("result.tmp"),
            serde_json::to_vec_pretty(&result)?,
        )?;
        fs::rename(self.out.join("result.tmp"), self.out.join("result.json"))?;
        Ok(())
    }
}

/// The rate of update `step`, one-based: ten updates of linear warmup to `peak_rate`.
fn rate(peak_rate: f32, step: u32) -> f32 {
    peak_rate * step.min(10) as f32 / 10.0
}

/// The minibatches of a training split, each epoch in an order its seed shuffles: `BATCH`
/// examples, and the rest of the epoch as the last.
struct Batches {
    train: Vec<Example>,
    sampler: Random,
    order: Vec<usize>,
    start: usize,
}

impl Batches {
    fn new(seed: u32, train: Vec<Example>) -> Self {
        let order: Vec<_> = (0..train.len()).collect();
        Self {
            train,
            sampler: Random::words(&[seed, 0x62617463]),
            start: order.len(),
            order,
        }
    }

    fn next(&mut self) -> Vec<Example> {
        if self.start == self.order.len() {
            self.sampler.shuffle(&mut self.order);
            self.start = 0;
        }
        let end = (self.start + BATCH).min(self.order.len());
        let batch = self.order[self.start..end]
            .iter()
            .map(|&i| self.train[i])
            .collect();
        self.start = end;
        batch
    }
}
