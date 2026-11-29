//! Restartable queue of all nine-bit masks for a W32 residual stack.
use super::{OPTIMIZER, Placement, Stats, atomic_write, load_queue, report, wave, writer_lock};
use crate::{
    Arm, Result,
    data::{HALF, Sampler, Split},
    engine::Engine,
};
use std::{
    fs,
    io::{BufWriter, ErrorKind, Write},
    num::NonZeroU16,
    path::Path,
    time::Instant,
};

pub fn run_depth(depth: NonZeroU16, seed: u32, cap: u32, directory: &Path) -> Result<()> {
    run_queue(depth, seed, cap, directory, 0..Placement::COUNT)
}

pub(super) fn run_queue(
    depth: NonZeroU16,
    seed: u32,
    cap: u32,
    directory: &Path,
    queue: std::ops::Range<u16>,
) -> Result<()> {
    if !(1..=i32::MAX as u32).contains(&cap) {
        return Err("expected a positive update budget within the AdamW exponent range".into());
    }
    fs::create_dir_all(directory)?;
    let _lock = writer_lock(directory)?;
    let manifest = directory.join("protocol.txt");
    let protocol = format!(
        "rotate90-w32-stack-rms-v1\ndepth={depth}\nseed={seed}\ncap={cap}\nscore_every=1\nlr={}\nwd_e={}\nwd_a={}\n",
        OPTIMIZER.learning_rate, OPTIMIZER.embedding_decay, OPTIMIZER.weight_decay
    );
    if manifest.try_exists()? {
        if fs::read_to_string(&manifest)? != protocol {
            return Err(format!("{} has a different sweep protocol. Choose a fresh output directory to keep its results.", directory.display()).into());
        }
    } else {
        atomic_write(&manifest, protocol.as_bytes())?;
    }
    let (pending, mut output) = load_queue(seed, cap, directory, queue, Some(depth))?;
    let active = directory.join("active");
    let split = Split::new(seed);
    for mask in pending {
        fs::create_dir_all(&active)?;
        for name in ["curve.csv", "best.f32", "nonfinite.txt"] {
            match fs::remove_file(active.join(name)) {
                Ok(()) => {}
                Err(error) if error.kind() == ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
        }
        let stats = train_case(depth, mask, &split, &active, &output)?;
        output.publish(&active, mask, stats)?;
        output.report(None)?;
    }
    Ok(())
}

fn train_case(
    depth: NonZeroU16,
    mask: Placement,
    split: &Split,
    active: &Path,
    output: &wave::Output<'_>,
) -> Result<Stats> {
    let mut engine = Engine::new(Arm::GridStack(depth, mask), output.seed)?;
    let mut sampler = Sampler::new(output.seed);
    let mut curve = BufWriter::new(fs::File::create(active.join("curve.csv"))?);
    writeln!(curve, "{}", report::CURVE_HEADER)?;
    println!("Depth {depth}, mask {} ({})", mask.0, mask.names());
    let mut stats = Stats::default();
    let mut best = Vec::new();
    let mut score = engine.batch_score(&split.heldout)?;
    let start = Instant::now();
    for step in 0..=output.cap {
        if step > 0 {
            let batch: Vec<_> = sampler.next().iter().map(|&i| split.train[i]).collect();
            engine.forward(&batch)?;
            engine.backward(batch.len())?;
            engine.update(step, OPTIMIZER)?;
            score = engine.batch_score(&split.heldout)?;
        }
        let (correct, loss) = score;
        if !loss.is_finite() {
            stats.nonfinite_at = Some(step);
            fs::write(active.join("nonfinite.txt"), format!("{step}\n"))?;
            println!("Mask {} stopped at nonfinite loss on update {step}", mask.0);
            break;
        }
        let seconds = if step == 0 {
            0.0
        } else {
            start.elapsed().as_secs_f64()
        };
        writeln!(curve, "{step},{correct},{HALF},{loss:.9},{seconds:.6}")?;
        if stats.observe(step, correct) {
            best = engine.params.read()?;
        }
        if correct == HALF || step == output.cap {
            break;
        }
        if step.is_multiple_of(500) {
            curve.flush()?;
            output.report(Some(&[(mask, stats)]))?;
        }
    }
    curve.flush()?;
    if !best.is_empty() {
        let bytes: Vec<_> = best.into_iter().flat_map(f32::to_le_bytes).collect();
        fs::write(active.join("best.f32"), bytes)?;
    }
    println!(
        "Mask {} finished: peak {}/{HALF} on update {}, first 99% {:?}, first 100% {:?}",
        mask.0, stats.best_correct, stats.best_step, stats.first99, stats.first100
    );
    Ok(stats)
}
