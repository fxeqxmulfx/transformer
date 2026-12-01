//! A wave of masks that train in lock step, and the cases that it finishes.
use super::{OPTIMIZER, Placement, atomic_write, progress::Progress, report, report::Stats};
use crate::Result;
use crate::cohort::{CHUNK, Trainer};
use crate::data::HALF;
use crate::stacks::Width;
use std::{fmt::Write, fs, path::Path};

/// Masks that train together.
pub(super) const SIZE: usize = 128;

/// A mask of a wave.
struct Case {
    mask: Placement,
    curve: String,
    stats: Stats,
    state: State,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Running,
    /// It has reached its last update, and its files are not written yet.
    Stopped,
    Written,
    /// Its loss was not finite, so it has no files.
    Failed,
}

impl Case {
    fn new(mask: Placement) -> Self {
        Self {
            mask,
            curve: format!("{}\n", report::CURVE_HEADER),
            stats: Stats::default(),
            state: State::Running,
        }
    }

    /// Add an update, whose time is absent before the first.
    fn observe(
        &mut self,
        step: u32,
        cap: u32,
        (correct, loss): (usize, f64),
        seconds: Option<f64>,
    ) -> Result<()> {
        if !loss.is_finite() {
            self.state = State::Failed;
            let id = self.mask.0;
            return Err(format!("nonfinite evaluation loss in mask {id} at update {step}").into());
        }
        write!(self.curve, "{step},{correct},{HALF},{loss:.9},")?;
        match seconds {
            Some(seconds) => writeln!(self.curve, "{seconds:.6}")?,
            None => writeln!(self.curve, "0")?,
        }
        self.stats.observe(step, correct);
        if correct == HALF || step == cap {
            self.state = State::Stopped;
        }
        Ok(())
    }
}

/// The output directory of a queue, and the cases it holds.
pub(super) struct Output<'a> {
    pub directory: &'a Path,
    pub seed: u32,
    pub cap: u32,
    pub score_every: u32,
    pub depth: Option<std::num::NonZeroU16>,
    pub width: Width,
    pub projected_width: Option<usize>,
    pub projected_columns: &'static [(&'static str, u16)],
    pub save_checkpoints: bool,
    pub total: u16,
    pub optimizer: String,
    pub completed: Vec<(Placement, Stats)>,
}

impl Output<'_> {
    pub fn stack_parameters(&self, depth: std::num::NonZeroU16) -> usize {
        let depth = usize::from(depth.get());
        match self.projected_width {
            Some(hidden) => crate::stacks::Layout::projected(hidden).map_or_else(
                || crate::engine::projected_parameters(32, depth, hidden),
                |layout| layout.parameters(depth),
            ),
            None => self.width.parameters(depth),
        }
    }

    pub fn report(&self, running: Option<&[(Placement, Stats)]>) -> Result<()> {
        report::summary(
            self.directory,
            &self.completed,
            self.depth,
            self.projected_columns,
        )?;
        report::progress(self, running)
    }

    /// Write the cases that have stopped since the last call, `updates` ago, and the report.
    fn settle(
        &mut self,
        trainer: &mut Trainer,
        cases: &mut [Case],
        progress: &mut Progress,
        updates: u32,
    ) -> Result<()> {
        if cases.iter().any(|case| case.state == State::Stopped) {
            progress.clear();
            let training = trainer.training_half()?;
            for (slot, case) in cases.iter_mut().enumerate() {
                if case.state == State::Stopped {
                    let stats = case.stats;
                    let (train, loss) = training[slot];
                    println!(
                        "Mask {} step {}: {}/{HALF}, first99 {:?}, best {:?}. Training half: {train}/{HALF}, loss {loss:.7}",
                        case.mask.0,
                        stats.step,
                        stats.correct,
                        stats.first99,
                        (stats.best_step, stats.best_correct)
                    );
                    self.write(case, &trainer.best(slot)?)?;
                    case.state = State::Written;
                }
            }
        }
        let running: Vec<_> = cases
            .iter()
            .filter(|case| case.state == State::Running)
            .map(|case| (case.mask, case.stats))
            .collect();
        self.report(Some(&running))?;
        let steps = running.iter().map(|(_, stats)| stats.step);
        progress.chunk(updates, self.completed.len(), steps);
        Ok(())
    }

    /// Write a case, with the weights of its best update, and then name it as finished.
    fn write(&mut self, case: &Case, weights: &[f32]) -> Result<()> {
        let active = self.directory.join("active");
        fs::create_dir_all(&active)?;
        // Only the queue writer owns these files, which an interrupted run may have left.
        for name in ["best.f32", "result.csv"] {
            let stale = active.join(name);
            if stale.exists() {
                fs::remove_file(stale)?;
            }
        }
        fs::write(active.join("curve.csv"), &case.curve)?;
        let bytes: Vec<_> = weights.iter().flat_map(|v| v.to_le_bytes()).collect();
        fs::write(active.join("best.f32"), bytes)?;
        self.publish(&active, case.mask, case.stats)
    }

    /// Name an active case as finished once its curve and checkpoint are ready.
    pub(super) fn publish(&mut self, active: &Path, mask: Placement, stats: Stats) -> Result<()> {
        let id = mask.0;
        atomic_write(&active.join("mask.txt"), format!("{id}\n").as_bytes())?;
        let result = format!("{}\n{}\n", report::STATS_HEADER, stats.record());
        fs::write(active.join("result.csv"), result)?;
        fs::rename(active, self.directory.join(format!("case-{id:03}")))?;
        self.completed.push((mask, stats));
        self.completed.sort_unstable_by_key(|(mask, _)| mask.0);
        Ok(())
    }
}

/// Train masks together from the seed's weights, and write each case as it stops. A mask whose
/// loss is not finite fails the wave once the other masks have stopped.
pub(super) fn train(
    trainer: &mut Trainer,
    masks: &[Placement],
    output: &mut Output,
    progress: &mut Progress,
) -> Result<()> {
    let cap = output.cap;
    progress.clear();
    println!(
        "{} masks from {} to {} on {}, seed {}, lr {}, embedding decay {}, other weight decay {}",
        masks.len(),
        masks[0].0,
        masks[masks.len() - 1].0,
        trainer.name(),
        output.seed,
        OPTIMIZER.learning_rate,
        OPTIMIZER.embedding_decay,
        OPTIMIZER.weight_decay
    );
    let mut cases: Vec<_> = masks.iter().map(|&mask| Case::new(mask)).collect();
    let mut failure = None;
    let scores = trainer.begin(masks)?;
    for (slot, case) in cases.iter_mut().enumerate() {
        case.observe(0, cap, scores.get(slot, 0), None)?;
    }
    let mut step = 0;
    let mut updates = 0;
    loop {
        output.settle(trainer, &mut cases, progress, updates)?;
        if cases.iter().all(|case| case.state != State::Running) {
            break;
        }
        let last = (step + CHUNK).min(cap);
        let scores = trainer.advance(step + 1, last)?;
        for (slot, case) in cases.iter_mut().enumerate() {
            for (column, at) in (step + 1..=last).enumerate() {
                if case.state != State::Running {
                    break;
                }
                let seconds = scores.seconds(column);
                if let Err(error) = case.observe(at, cap, scores.get(slot, column), Some(seconds)) {
                    failure.get_or_insert(error);
                }
            }
        }
        updates = last - step;
        step = last;
        if step.is_multiple_of(500) {
            let running = cases.iter().filter(|case| case.state == State::Running);
            progress.clear();
            println!(
                "Update {step}: {} masks are still training",
                running.count()
            );
        }
    }
    failure.map_or(Ok(()), Err)
}
