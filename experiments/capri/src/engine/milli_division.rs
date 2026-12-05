//! Factorial ablation of RMSNorm sites in Capri-Milli attention.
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
    (budget, peak_rate): (u32, f32),
    out: &Path,
    device: &mut dyn Device,
    log: &mut dyn Write,
) -> Result<()> {
    let Case { mask, depth, seed } = case;
    let (train, held_out) = split(seed);
    let mut sampler = Random::words(&[seed, 0x62617463]);
    let mut order: Vec<_> = (0..train.len()).collect();
    let mut start = order.len();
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
    let mut batch_loss = None;
    'run: loop {
        let (correct, loss) = device.score(&held_out)?;
        if !loss.is_finite() {
            status = "nonfinite_held_out_loss";
            break;
        }
        last = correct;
        best = best.max(correct);
        let shown = batch_loss.map_or_else(String::new, |loss: f64| loss.to_string());
        let seconds = started.elapsed().as_secs_f64();
        writeln!(curve, "{steps},{shown},{correct},{loss},{seconds:.3}")?;
        curve.flush()?;
        writeln!(
            log,
            "mask {mask}, depth {depth}, seed {seed}, step {steps}: {correct}/{} ({seconds:.1}s)",
            held_out.len()
        )?;
        if correct == held_out.len() {
            status = "perfect";
            first_perfect = Some(steps);
            break;
        }
        if steps == budget {
            break;
        }
        // The updates up to the next score, which comes every ten and at the budget.
        let updates = steps + 1..=((steps / SLOTS as u32 + 1) * SLOTS as u32).min(budget);
        let mut work = Vec::with_capacity(SLOTS);
        for step in updates.clone() {
            if start == order.len() {
                sampler.shuffle(&mut order);
                start = 0;
            }
            let end = (start + BATCH).min(order.len());
            let batch: Vec<_> = order[start..end].iter().map(|&i| train[i]).collect();
            start = end;
            work.push((batch, peak_rate * step.min(10) as f32 / 10.0));
        }
        let (first, last_step) = (*updates.start(), *updates.end());
        let outcomes = device.updates(first, &work)?;
        for (step, (loss, finite_frequencies)) in updates.zip(outcomes) {
            steps = step;
            if !loss.is_finite() {
                status = "nonfinite_train_loss";
                break 'run;
            }
            if !finite_frequencies {
                status = "nonfinite_frequency_gradient";
                break 'run;
            }
            batch_loss = Some(loss);
        }
        if steps != last_step {
            return Err("the device left out updates that were finite".into());
        }
    }
    let gpu = device.gpu();
    let gains = super::ResidualGains::new(mask, depth);
    let result = json!({
        "mask": mask, "mask_bits": MILLI_ATTENTION_MASK_BITS, "depth": depth,
        "seed": seed, "budget": budget, "peak_rate": peak_rate,
        "activation": device.activation(),
        "attention_residual_gain": gains.attention, "ffn_residual_gain": gains.depth,
        "status": status, "step": steps, "first_perfect": first_perfect,
        "best_correct": best, "last_correct": last, "held_out": held_out.len(),
        "seconds": started.elapsed().as_secs_f64(),
        "device": if gpu.is_some() { "gpu" } else { "cpu" }, "gpu": gpu,
    });
    fs::write(out.join("result.tmp"), serde_json::to_vec_pretty(&result)?)?;
    fs::rename(out.join("result.tmp"), out.join("result.json"))?;
    Ok(())
}
