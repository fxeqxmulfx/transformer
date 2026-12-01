//! Exhaustive W32 normalization placements and the restartable experiment queue.
use crate::cohort::Trainer;
use crate::stacks::Width;
use crate::{AdamW, Result};
use std::{fs, path::Path};

mod depth;
mod embeddings;
mod progress;
mod report;
mod reset;
mod reuse;
#[cfg(test)]
mod tests;
mod wave;
#[cfg(test)]
pub(crate) use depth::run_depth_mask_at_scale;
#[cfg(test)]
pub(crate) use depth::projected_grid_masks;
pub(crate) use depth::{
    run_activation, run_adamw, run_capri_mini, run_initialization, run_projected_norms,
    ProjectedGrid, run_projected_norms_grid, run_sgd,
};
pub use depth::{run_depth, run_depth_masks};
pub(crate) use embeddings::report as embedding_report;
pub(crate) use report::Stats;
pub use reset::reset;

const OPTIMIZER: AdamW = AdamW::ABMOD32_FAST;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placement(pub(crate) u16);

impl Placement {
    pub const NUMERATOR: u16 = 1 << 0;
    pub const DENOMINATOR: u16 = 1 << 1;
    pub const FFN_INPUT: u16 = 1 << 2;
    pub const SKIP: u16 = 1 << 3;
    pub const PRE_RELU: u16 = 1 << 4;
    pub const BRANCH: u16 = 1 << 5;
    pub const HIDDEN: u16 = 1 << 6;
    pub const CLASS: u16 = 1 << 7;
    pub const LOGITS: u16 = 1 << 8;
    /// Extra site available in the projected FFN, outside the nine-bit square sweep.
    pub const DOWN_OUTPUT: u16 = 1 << 9;
    /// The original ten-site projected sweep remains the default.
    pub const PROJECTED_COUNT: u16 = Self::DOWN_OUTPUT << 1;
    pub const POST_ADD: u16 = 1 << 10;
    pub const OPERAND_SUM: u16 = 1 << 11;
    pub const SILU: u16 = 1 << 12;
    pub const AFTER_GAIN: u16 = 1 << 13;
    /// Adds the write of the FFN without the residual gain.
    pub const NO_GAIN: u16 = 1 << 14;
    pub const PROJECTED_EXTENDED_COUNT: u16 = Self::NO_GAIN << 1;
    /// SwiGLU in every layer, `(SiLU(x G) * (x U)) D`, which no mask has with `SILU`. The site before
    /// the activation is two sites: each Up output has its own norm.
    pub const SWIGLU: u16 = 1 << 15;
    pub const COUNT: u16 = 1 << 9;
    /// The one switch of the grid for the norms of the embedding rows, `E[a]`, `E[b]` and `E[q]`.
    pub const EMBEDDINGS: u16 = Self::NUMERATOR | Self::DENOMINATOR | Self::CLASS;

    /// Mask 28 normalizes the FFN input, skip, and pre-ReLU activations.
    pub const ROTATE90_W32: Self = Self(Self::FFN_INPUT | Self::SKIP | Self::PRE_RELU);
    /// Mask 92 adds RMSNorm to the final hidden state before the tied readout.
    pub const ROTATE90_W32_HIDDEN_NORM: Self = Self(Self::ROTATE90_W32.0 | Self::HIDDEN);
    /// The eight combinations of the three sites inside a projected FFN branch.
    #[cfg(test)]
    pub const PROJECTED_BRANCH_MASKS: [u16; 8] = {
        let base = Self::FFN_INPUT | Self::SKIP | Self::HIDDEN;
        [
            base,
            base | Self::PRE_RELU,
            base | Self::BRANCH,
            base | Self::PRE_RELU | Self::BRANCH,
            base | Self::DOWN_OUTPUT,
            base | Self::DOWN_OUTPUT | Self::PRE_RELU,
            base | Self::DOWN_OUTPUT | Self::BRANCH,
            base | Self::DOWN_OUTPUT | Self::PRE_RELU | Self::BRANCH,
        ]
    };

    pub fn has(self, site: u16) -> bool {
        self.0 & site != 0
    }

    fn names(self) -> String {
        let (before, after) = if self.has(Self::SWIGLU) {
            ("gate and value", "after SwiGLU")
        } else if self.has(Self::SILU) {
            ("before SiLU", "after SiLU")
        } else {
            ("before ReLU", "after ReLU")
        };
        let sites = [
            (Self::NUMERATOR, "E[a]"),
            (Self::DENOMINATOR, "E[b]"),
            (Self::FFN_INPUT, "FFN input"),
            (Self::SKIP, "skip"),
            (Self::PRE_RELU, before),
            (Self::BRANCH, after),
            (Self::HIDDEN, "h"),
            (Self::CLASS, "E[q]"),
            (Self::LOGITS, "logits"),
            (Self::DOWN_OUTPUT, "after Down"),
            (Self::POST_ADD, "after residual sum"),
            (Self::OPERAND_SUM, "combined operand embedding"),
            (Self::SILU, "SiLU"),
            (Self::AFTER_GAIN, "after residual gain"),
            (Self::NO_GAIN, "no residual gain"),
            (Self::SWIGLU, "SwiGLU"),
        ];
        let enabled: Vec<_> = sites
            .iter()
            .filter_map(|&(bit, name)| self.has(bit).then_some(name))
            .collect();
        if enabled.is_empty() {
            "none".to_owned()
        } else {
            enabled.join(", ")
        }
    }
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    let temp = path.with_extension("tmp");
    fs::write(&temp, bytes)?;
    fs::rename(temp, path)?;
    Ok(())
}

pub fn run_all(seed: u32, cap: u32, directory: &Path) -> Result<()> {
    run_queue(seed, cap, directory, 0..Placement::COUNT)
}

fn writer_lock(directory: &Path) -> Result<fs::File> {
    let lock = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(directory.join("writer.lock"))?;
    lock.try_lock()
        .map_err(|e| format!("cannot acquire sweep writer lock: {e}"))?;
    Ok(lock)
}

fn protocol(seed: u32, cap: u32) -> String {
    format!(
        "rotate90-w32-rms-v3\nseed={seed}\ncap={cap}\nscore_every=1\nlr={}\nwd_e={}\nwd_a={}\n",
        OPTIMIZER.learning_rate, OPTIMIZER.embedding_decay, OPTIMIZER.weight_decay
    )
}

fn run_queue(seed: u32, cap: u32, directory: &Path, queue: std::ops::Range<u16>) -> Result<()> {
    if !(1..=3_000).contains(&cap) {
        return Err("sweep cap must be in 1..=3000".into());
    }
    fs::create_dir_all(directory)?;
    let _lock = writer_lock(directory)?;
    let manifest = directory.join("protocol.txt");
    if directory.join(reset::PENDING).try_exists()? {
        reset::clear(directory, seed, cap)?;
    } else if manifest.try_exists()? {
        if fs::read_to_string(&manifest)? != protocol(seed, cap) {
            return Err(format!(
                "{} has a different sweep protocol. Choose a fresh output directory to keep its results.",
                directory.display()
            ).into());
        }
    } else {
        atomic_write(&manifest, protocol(seed, cap).as_bytes())?;
    }
    let (pending, mut output) = load_queue(
        queue,
        true,
        wave::Output {
            directory,
            seed,
            cap,
            score_every: 1,
            depth: None,
            width: Width::FULL,
            projected_width: None,
            projected_columns: &[],
            save_checkpoints: true,
            total: Placement::COUNT,
            optimizer: report::adamw_description(OPTIMIZER),
            completed: Vec::new(),
        },
    )?;
    if pending.is_empty() {
        return Ok(());
    }
    let mut trainer = Trainer::new(seed, cap, wave::SIZE.min(pending.len()), OPTIMIZER)?;
    let mut progress = progress::Progress::single(output.total.into(), cap);
    progress.begin(output.completed.len());
    for masks in pending.chunks(wave::SIZE) {
        wave::train(&mut trainer, masks, &mut output, &mut progress)?;
    }
    Ok(())
}

/// Read every committed case under the writer lock and reconstruct the report.
fn load_queue(
    queue: impl IntoIterator<Item = u16>,
    stop_at_perfect: bool,
    mut output: wave::Output<'_>,
) -> Result<(Vec<Placement>, wave::Output<'_>)> {
    let mut pending = Vec::new();
    for id in queue {
        let path = output.directory.join(format!("case-{id:03}"));
        if path.try_exists()? {
            if fs::read_to_string(path.join("mask.txt"))? != format!("{id}\n") {
                return Err(format!("mask does not match {}", path.display()).into());
            }
            let stats = match output.depth {
                Some(depth) => report::read_stack_result(
                    &path,
                    output.cap,
                    output.save_checkpoints.then(|| output.stack_parameters(depth)),
                    stop_at_perfect,
                    output.score_every,
                )?,
                None => report::read_result(&path, output.cap)?,
            };
            output.completed.push((Placement(id), stats));
        } else {
            pending.push(Placement(id));
        }
    }
    output.report(None)?;
    Ok((pending, output))
}
