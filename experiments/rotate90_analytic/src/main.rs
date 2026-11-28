//! Paired first-hit experiment for the dense baselines in FirstHit.lean and its README.
use data::{HALF, Sampler, Split};
use engine::Engine;
use std::{
    env,
    fs::OpenOptions,
    io::{BufWriter, Write},
    path::Path,
    time::Instant,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
include!(concat!(env!("OUT_DIR"), "/upstream.rs"));
mod check;
mod data;
mod dense;
mod engine;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arm {
    Original,
    Peri,
    PeriGain,
    /// Equation (3) with optional norms on the operand rows and on their rotated sum.
    Input {
        rows: bool,
        sum: bool,
    },
}

impl Arm {
    fn normalizes_operands(self) -> bool {
        matches!(
            self,
            Self::Peri | Self::PeriGain | Self::Input { rows: true, .. }
        )
    }

    fn normalizes_sum(self) -> bool {
        matches!(
            self,
            Self::Peri | Self::PeriGain | Self::Input { sum: true, .. }
        )
    }

    fn has_second_input_norm(self) -> bool {
        matches!(self, Self::Input { sum: true, .. })
    }
}

fn run(arm: Arm, seed: u32, cap: u32, eval_every: u32, path: &Path) -> Result<()> {
    let split = Split::new(seed);
    let mut sampler = Sampler::new(seed);
    let mut gpu = Engine::new(arm, seed)?;
    // Warm all forward/backward kernels before timing, without an optimizer update.
    gpu.forward(&split.train[..512])?;
    gpu.backward(512)?;
    let (initial, loss) = gpu.score(&split.heldout)?;
    gpu.cuda.sync()?;
    let file = OpenOptions::new().create_new(true).write(true).open(path)?;
    let mut log = BufWriter::new(file);
    let (extra_column, initial_gain) = if arm == Arm::PeriGain {
        (",branch_gain", ",1")
    } else {
        ("", "")
    };
    writeln!(
        log,
        "step,heldout_correct,heldout_total,heldout_loss,elapsed_seconds{extra_column}"
    )?;
    writeln!(log, "0,{initial},{HALF},{loss:.9},0{initial_gain}")?;
    log.flush()?;
    println!(
        "{arm:?} seed {seed} on {}: step 0 {initial}/{HALF}, loss {loss:.5}",
        gpu.cuda.name()
    );
    let start = Instant::now();
    let mut first99 = None;
    let mut best = (0, initial);
    for step in 1..=cap {
        let batch: Vec<_> = sampler.next().iter().map(|&i| split.train[i]).collect();
        gpu.forward(&batch)?;
        gpu.backward(batch.len())?;
        gpu.update(step)?;
        if step.is_multiple_of(eval_every) || step == cap {
            let (correct, loss) = gpu.score(&split.heldout)?;
            let secs = start.elapsed().as_secs_f64();
            write!(log, "{step},{correct},{HALF},{loss:.9},{secs:.6}")?;
            if arm == Arm::PeriGain {
                write!(log, ",{:.9}", gpu.branch_gain()?)?;
            }
            writeln!(log)?;
            log.flush()?;
            if correct > best.1 {
                best = (step, correct);
            }
            if 100 * correct >= 99 * HALF && first99.is_none() {
                first99 = Some(step);
            }
            if correct == HALF || step % 500 == 0 || step == cap {
                println!(
                    "{arm:?} seed {seed} step {step}: {correct}/{HALF}, loss {loss:.5}, first99 {first99:?}, best {best:?}, {secs:.3}s"
                );
            }
            if correct == HALF || step == cap {
                let (train, train_loss) = gpu.score(&split.train)?;
                println!("Training half at step {step}: {train}/{HALF}, loss {train_loss:.7}");
                return Ok(());
            }
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [cmd] if cmd == "check" => check::check(),
        [cmd, seed] if cmd == "initial-readout" => check::initial_readout(seed.parse()?),
        [arm, seed, cap, eval_every, output] => {
            let arm = match arm.as_str() {
                "original" => Arm::Original,
                "peri" => Arm::Peri,
                "peri-gain" => Arm::PeriGain,
                "input-both" => Arm::Input { rows: true, sum: true },
                "input-rows" => Arm::Input { rows: true, sum: false },
                "input-sum" => Arm::Input { rows: false, sum: true },
                "input-none" => Arm::Input { rows: false, sum: false },
                _ => return Err("unknown arm; use original, peri, peri-gain, input-both, input-rows, input-sum or input-none".into()),
            };
            let cap: u32 = cap.parse()?;
            let eval_every: u32 = eval_every.parse()?;
            if !(1..=10000).contains(&cap) || !(1..=cap).contains(&eval_every) {
                return Err("require 1 <= evaluation interval <= cap <= 10000".into());
            }
            run(arm, seed.parse()?, cap, eval_every, Path::new(output))
        }
        _ => Err(
            "usage: rotate90-silu check | initial-readout SEED | ARM SEED CAP EVAL_EVERY NEW_CSV"
                .into(),
        ),
    }
}
