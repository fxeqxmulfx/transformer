//! Checkpoint format and the shared N-Hop training and scoring loops.
use crate::checkpoint::checkpoint;
pub use crate::checkpoint::{read_checkpoint, replace};
use crate::{
    device::Device,
    lookup::{self, SAMPLES, WINDOWS},
    model::{self, INPUT, LOGITS, Variant},
};
use capri_milli_mixed::{
    Result,
    schedule::{scalars, wsd},
};
use cudarc::driver::CudaGraph;
use std::{path::Path, time::Instant};

pub const UPDATES: usize = 30_000;
pub const TEST_QUESTIONS: usize = 40_960;
const REPORT: usize = 250;
const PERIOD: usize = 2500;

pub fn load(device: &mut Device, path: &Path, count: usize) -> (usize, usize) {
    let (update, bound, values) = read_checkpoint(path, count).unwrap();
    device.upload(0, &values);
    (update, bound)
}

pub fn answer(choices: &[f32; 5]) -> usize {
    assert!(choices.iter().all(|score| score.is_finite()), "nonfinite evaluation");
    (1..5).fold(0, |best, index| if choices[index] > choices[best] { index } else { best })
}

pub fn score(device: &mut Device, graph: &CudaGraph, seed: u64, bound: usize, questions: usize) -> [usize; 11] {
    let mut correct = [0; 11];
    for first in (0..questions).step_by(WINDOWS) {
        let batch = lookup::batch(seed, first, bound, false);
        device.upload(INPUT, &batch);
        graph.launch().unwrap();
        let logits = device.download(LOGITS, WINDOWS * 5);
        for (window, choices) in logits.as_chunks::<5>().0.iter().enumerate() {
            let answer = answer(choices);
            let hops = if bound > 10 { 1 + (first + window) % 10 } else { bound };
            correct[hops] += usize::from(answer == batch[lookup::ROWS + SAMPLES + window] as usize);
        }
    }
    correct
}

pub fn capture(device: &Device, variant: Variant, passes: usize, training: bool) -> CudaGraph {
    let commands = model::plan(variant, passes, training);
    device.capture(&commands)
}

pub struct Training<'run> {
    pub variant: Variant,
    pub name: &'static str,
    pub seed: u64,
    pub directory: &'run Path,
    pub matched: Option<usize>,
    pub updates: usize,
    pub stop_at: usize,
}

pub fn train(device: &mut Device, training: Training<'_>) -> Result<()> {
    train_with_curriculum(device, training, lookup::Curriculum::Original, false)
}

pub fn train_with_curriculum(
    device: &mut Device,
    training: Training<'_>,
    curriculum: lookup::Curriculum,
    checked: bool,
) -> Result<()> {
    let plans = crate::workspace::TrainingPlans::new(training.variant, checked, None);
    train_planned(device, training, curriculum, checked, plans)
}

pub fn train_planned(
    device: &mut Device,
    training: Training<'_>,
    curriculum: lookup::Curriculum,
    checked: bool,
    plans: crate::workspace::TrainingPlans,
) -> Result<()> {
    let Training { variant, name, seed, directory, matched, updates, stop_at } = training;
    let initial = variant.initial(seed);
    let parameters = initial.len();
    let loops = if variant == Variant::Baseline { 1 } else { 5 };
    let latest = directory.join("resume.bin");
    let mut fresh = initial;
    fresh.resize(parameters * 3, 0.);
    device.upload(0, &fresh);
    let mut warmup = lookup::batch(seed, 0, 0, true);
    warmup.extend_from_slice(&[1., 0., 1.]);
    warmup.push(crate::nvfp4::draw(seed, 0));
    device.upload(INPUT, &warmup);
    device.execute(plans.training.last().unwrap());
    device.wait();
    let graphs: Vec<_> = plans
        .training
        .into_iter()
        .zip(&plans.inference)
        .map(|(commands, inference)| crate::zero_mismatch::Step::from_commands(device, commands, inference, checked))
        .collect();
    let validation = device.capture(plans.inference.last().unwrap());
    let (completed, mut bound) = if latest.is_file() {
        let (completed, bound, values) = read_checkpoint(&latest, parameters * 3)?;
        if completed > stop_at {
            return Err(format!("already at update {completed}, past requested update {stop_at}").into());
        }
        device.upload(0, &values);
        (completed, bound)
    } else {
        device.upload(0, &fresh);
        (0, 0)
    };
    let start = Instant::now();
    println!("start {name} seed {seed} parameters {parameters} completed {completed} updates {updates}");
    for update in completed + 1..=stop_at {
        let passes = if loops == 1 { 1 } else { lookup::passes(seed, update) };
        let mut batch = lookup::generate(seed, (update - 1) * WINDOWS, bound, Some(curriculum));
        batch.extend_from_slice(&scalars(update, wsd(update, updates), 0.001, 0.1));
        batch.push(crate::nvfp4::draw(seed, update));
        graphs[passes - 1].advance(device, &batch, update)?;
        if update % REPORT == 0 {
            let count = score(device, &validation, lookup::VALIDATION, bound, 512)[bound];
            println!(
                "step {name} {seed} {update} bound {bound} correct {count}/512 seconds {:.2}",
                start.elapsed().as_secs_f64()
            );
            if count * 10 >= 9 * 512 && bound < 10 {
                bound += 1;
            }
        }
        if matched == Some(update) {
            checkpoint(device, &directory.join("matched.bin"), parameters, update, bound);
        }
        if update % PERIOD == 0 || update == stop_at {
            checkpoint(device, &latest, parameters * 3, update, bound);
        }
    }
    if stop_at == updates {
        checkpoint(device, &directory.join("final.bin"), parameters, updates, bound);
    }
    Ok(())
}
