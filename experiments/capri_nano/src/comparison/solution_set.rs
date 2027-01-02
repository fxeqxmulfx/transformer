//! Replay original fixed-rate GD and measure distance to a whole set
//! of solutions in score space. Held-out labels are evaluation only.
mod projection;
mod windows;

use super::solutions::{Replay, audit_seed, gradients_match, settings};
use super::{
    Architecture, BATCH, Row, Run, Snapshots, Task, VersionTwo, checkpoint_epoch, history, read_weights, selected_seeds,
};
use crate::additive_spectrum::WIDTH;
use crate::additive_spectrum::basis::{Directions, Fourier};
use crate::{Outcome, list};
use projection::Split;
use std::fs;
use std::path::Path;
use windows::{Point, Windows};

fn leading_fraction(weights: &[f64], fourier: &Fourier) -> f64 {
    let table = Directions::new(weights).values;
    let mut powers: Vec<_> = fourier.transform(&table).iter().map(|pair| pair.energy()).collect();
    powers.sort_unstable_by(|left, right| right.total_cmp(left));
    powers[..4].iter().sum::<f64>() / powers.iter().sum::<f64>()
}

fn held_scores(run: &Run, version: &mut VersionTwo, margin: f64, padded: &[Row]) -> Outcome<Split> {
    let mut held = Split::new();
    let mut scratch = run.model.scratch();
    version.prepare(&run.w, WIDTH);
    let mut remaining = run.heldout.len();
    for batch in padded.chunks(BATCH) {
        version.forward(&run.model, batch, &mut scratch);
        let count = remaining.min(batch.len());
        held.observe(&batch[..count], &scratch.z, margin)?;
        remaining -= count;
    }
    Ok(held)
}

// At the final state, evaluate the loss and gradient without updating.
fn last_state(
    run: &mut Run,
    version: &mut VersionTwo,
    partial: &mut [f64],
    margin: f64,
    training: &mut Split,
) -> Outcome<f64> {
    let mut scratch = run.model.scratch();
    let mut loss = 0.0;
    run.g.fill(0.0);
    for rows in run.train.chunks(BATCH) {
        partial.fill(0.0);
        loss += version.gradient(&run.model, &run.w, rows, &mut scratch, partial);
        training.observe(rows, &scratch.z, margin)?;
        for (total, &value) in run.g.iter_mut().zip(partial.iter()) {
            *total += value;
        }
    }
    let scale = (run.train.len() as f64).recip();
    for value in &mut run.g {
        *value *= scale;
    }
    Ok(loss * scale)
}

fn replay(
    folder: &Path,
    seed: u32,
    rate: f64,
    margin: f64,
    widths: &[usize],
    through: &str,
    requested: &[usize],
) -> Outcome {
    let audit = audit_seed(folder, seed, rate, Replay::Disabled, &[], false)?;
    let end = checkpoint_epoch(folder, seed, through)?;
    if !audit.checked_training || end > audit.epoch {
        return Err("expected KL0 training through the requested epoch".into());
    }
    let mut snapshots = Snapshots::new(requested, end, true)?;
    let reference = read_weights(folder, seed, audit.epoch)?;
    let anchor: Vec<_> = reference.as_chunks::<8>().0.iter().copied().map(f64::from_le_bytes).collect();
    let recorded = fs::read_to_string(folder.join(format!("v2-{seed}-gradients.csv")))?;
    let mut gradients = recorded.lines();
    if gradients.next() != Some(history::GRADIENT_HEADER) {
        return Err("missing gradient records".into());
    }
    let mut run = Run::for_task(&settings(seed, rate), Task::Addition, Architecture::Tied);
    let mut partial = vec![0.0; run.w.len()];
    let mut version = VersionTwo::new(&run.model, run.w.len());
    let mut padded = run.heldout.clone();
    padded.resize(padded.len().next_multiple_of(4), padded[0]);
    let fourier = Fourier::new();
    let mut windows = Windows::new(widths, audit.first);
    for epoch in 0..=end {
        snapshots.capture(epoch, &run.w)?;
        let weights = run.w.clone();
        let sizes = history::group_sizes(&weights, WIDTH);
        let basis = leading_fraction(&weights, &fourier);
        let anchor = weights.iter().zip(&anchor).map(|(value, reference)| (value - reference).powi(2)).sum::<f64>();
        let held = held_scores(&run, &mut version, margin, &padded)?;
        let mut training = Split::new();
        let loss = if epoch == end {
            last_state(&mut run, &mut version, &mut partial, margin, &mut training)?
        } else {
            run.step_full_batch(&mut partial, |model, weights, rows, scratch, output| {
                let loss = version.gradient(model, weights, rows, scratch, output);
                training.observe(rows, &scratch.z, margin).map_err(|error| error.to_string())?;
                Ok(loss)
            })?
        };
        if epoch < audit.epoch {
            gradients_match(gradients.next(), epoch, loss, &run.g, sizes)?;
        }
        if (epoch == audit.epoch || audit.first == Some(epoch) || epoch == 467 && epoch < audit.epoch)
            && !read_weights(folder, seed, epoch)?
                .iter()
                .copied()
                .eq(weights.iter().flat_map(|value| value.to_le_bytes()))
        {
            return Err(format!("weight mismatch at epoch {epoch}").into());
        }
        let gradient = run.g.clone();
        let squared = gradient.iter().map(|value| value.powi(2)).sum::<f64>();
        let failures = training.failures + held.failures;
        let robust = training.robust + held.robust;
        let closure = training.closure + held.closure;
        if !basis.is_finite()
            || !robust.is_finite()
            || !squared.is_finite()
            || (failures > 0 && robust < (0.5 - 1e-10) * margin * margin)
            || (audit.first.is_none_or(|hit| epoch < hit) && failures == 0)
            || (audit.first == Some(epoch) && failures > 0)
        {
            return Err(format!("distance and classification checks disagree at epoch {epoch}").into());
        }
        println!(
            "{seed},{rate},{epoch},{margin},{loss},{squared},{basis},{anchor},{},{},{},{},{},{},{},{},{},{},{closure},{robust}",
            training.failures,
            held.failures,
            training.minimum,
            held.minimum,
            training.active,
            held.active,
            training.closure,
            held.closure,
            training.robust,
            held.robust
        );
        windows.record(
            epoch,
            Point { weights, gradient, loss, anchor, training: training.robust, held: held.robust, closure, basis },
        );
    }
    snapshots.publish(folder, seed)?;
    windows.report(seed);
    Ok(())
}

pub fn solution_set(arguments: &[String]) -> Outcome {
    let directories = list::<String>(arguments, "directory", "runs/addition-unit-rate-gradient-100000");
    let directory = Path::new(&directories[0]);
    let rate = list::<f64>(arguments, "learning_rate", "1")[0];
    let margin = list::<f64>(arguments, "margin", "1")[0];
    let widths = list::<usize>(arguments, "windows", "1,4,16,64,128,256,512,1024");
    let through = list::<String>(arguments, "through", "terminal");
    let requested = if arguments.iter().any(|argument| argument.starts_with("snapshot_epochs=")) {
        list::<usize>(arguments, "snapshot_epochs", "0")
    } else {
        Vec::new()
    };
    if !(rate.is_finite() && rate > 0.0 && margin.is_finite() && margin > 0.0)
        || widths.iter().any(|width| !(1..=4096).contains(width))
    {
        return Err("expected a positive learning rate, a positive margin and window widths in 1..4096".into());
    }
    println!(concat!(
        "seed,learning_rate,epoch,margin,loss,gradient_squared,top_four,anchor_squared,",
        "training_failures,held_failures,training_minimum,held_minimum,training_active,held_active,",
        "training_closure,held_closure,training_robust,held_robust,closure_squared,robust_squared"
    ));
    eprintln!("{}", windows::HEADER);
    for seed in selected_seeds(arguments, directory)? {
        replay(&directory.join(format!("seed-{seed}")), seed, rate, margin, &widths, &through[0], &requested)
            .map_err(|error| format!("seed {seed}: {error}"))?;
    }
    Ok(())
}
