//! Floating-point diagnostics for the two native modular-division continuations.
use super::{Lab, Trial, UPDATES};
use crate::Result;
use crate::data::{P, Sampler, Split};
use crate::engine::projected_initial_in;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::num::NonZeroU16;
use std::path::Path;

mod recovery;
mod spectrum;

const BUDGET: u32 = 2000;
const END: u32 = 20000;
const HEADER: &str = concat!(
    "seed,completed,heldout_correct,heldout_margin,train_correct,train_margin,train_code_error,",
    "train_nonzero_alignment,nuclear_excess_lower,nuclear_excess_upper,nonzero_recovery,zero_recovery",
);

#[test]
#[ignore = "runs two native CUDA trajectories and writes the checkpoint diagnostics"]
fn seeded_division_checkpoints() -> Result<()> {
    let out = Path::new("runs/capri-micro-checkpoint-diagnostics");
    fs::create_dir_all(out)?;
    let mut report = BufWriter::new(File::create(out.join("metrics.csv"))?);
    writeln!(report, "{HEADER}")?;
    let mut lab = Lab::new(16, NonZeroU16::new(4).unwrap(), 16, P)?;
    let trial = Trial::parse("anneal:20,200,0.2,0.01,0.01,0.9,0.98,1e-8")?;
    let (plan, optimizer) = (trial.plan()?, trial.optimizer());
    let codes = recovery::Codes::new();
    for seed in [17, 11] {
        let split = Split::new(seed);
        let matchings = spectrum::matchings(&split.train)?;
        let mut sampler = Sampler::new(seed);
        lab.gpu
            .restart(&projected_initial_in(P, seed, 16, 4, 16, 1))?;
        for step in 1..=END {
            let batch: Vec<_> = sampler.next().iter().map(|&i| split.train[i]).collect();
            lab.gpu.forward(&batch)?;
            lab.gpu.backward(batch.len())?;
            if step <= BUDGET {
                lab.gpu.update_with_plan(step, BUDGET, optimizer, plan)?;
            } else {
                let t = step - BUDGET - 1;
                lab.gpu
                    .update_at_rate(step, 100.0 / f64::from(t + 501), optimizer, plan)?;
            }
            let is_checkpoint = (1520..=BUDGET).contains(&step) && step % UPDATES == 0
                || matches!(
                    step,
                    2010 | 2100 | 2250 | 2500 | 3000 | 4000 | 6000 | 10000 | END
                );
            if is_checkpoint {
                let metrics = recovery::measure(&mut lab.gpu, &split, &codes, &matchings)?;
                writeln!(report, "{seed},{step},{}", metrics.csv())?;
                report.flush()?;
                if matches!(step, 1520 | BUDGET | 6000 | END) {
                    println!("seed {seed} update {step}: {}", metrics.csv());
                }
            }
        }
    }
    Ok(())
}
