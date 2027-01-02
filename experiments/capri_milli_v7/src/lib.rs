//! Capri-Milli v7 for answer-first N-Hop Lookup.
//!
//! Norm-E keeps the direct B3 controller and normalizes value heads and
//! projection columns. Eight learned gains start the feedback gates closed.
mod checkpoint;
mod curriculum;
mod device;
mod engine;
mod lookup;
use lookup as dimensions;
mod model;
mod nvfp4;
mod ordered;
mod race;
mod workspace;
mod zero_mismatch;

#[cfg(test)]
mod reference;
#[cfg(test)]
mod tests;

use capri_milli_mixed::Result;
use cudarc::driver::CudaGraph;
use device::Device;
use engine::Training;
use model::{ARCHITECTURE, INPUT, LOGITS, ORIGINAL, Variant};
use std::{fs, path::Path};

pub use curriculum::compare_curricula;
pub use engine::{TEST_QUESTIONS, UPDATES};
pub use model::{BOUNDED_ARCHITECTURE, MAXIMUM_PASSES};
pub use nvfp4::Nvfp4;
pub use race::study;

/// Norm-E's best depth on N-Hop seeds 100–102. Training samples one to five.
pub const DEFAULT_PASSES: usize = 5;

/// Train a single v7 model, preserving the full schedule across interruptions.
/// The directory stores the run identity and the current optimizer checkpoint.
pub fn train(directory: &Path, seed: u32, updates: usize, stop_at: usize) -> Result<()> {
    train_with_checks(directory, seed, updates, stop_at, false)
}

/// Checked training verifies the inference distribution before every update
/// and gives every shared gradient a fixed reduction order.
pub fn train_with_checks(directory: &Path, seed: u32, updates: usize, stop_at: usize, checked: bool) -> Result<()> {
    train_variant(directory, seed, updates, stop_at, checked, ARCHITECTURE, None)
}

/// Reproduce training with the original B3 weights and gate initialization.
pub fn train_original(directory: &Path, seed: u32, updates: usize, stop_at: usize, checked: bool) -> Result<()> {
    train_variant(directory, seed, updates, stop_at, checked, ORIGINAL, None)
}

/// Train the B3 control with one additional RMSNorm per projected value head.
pub fn train_with_normalized_values(
    directory: &Path,
    seed: u32,
    updates: usize,
    stop_at: usize,
    checked: bool,
) -> Result<()> {
    train_variant(directory, seed, updates, stop_at, checked, Variant::NormalizedValues, None)
}

/// Norm-E also normalizes the columns of every linear projection in the blocks.
pub fn train_with_normalized_projections(
    directory: &Path,
    seed: u32,
    updates: usize,
    stop_at: usize,
    checked: bool,
) -> Result<()> {
    train_variant(directory, seed, updates, stop_at, checked, Variant::NormalizedProjections, None)
}

/// Reproduce the first v8 revision with only the column stabilizer.
pub fn train_with_stabilized_projections(
    directory: &Path,
    seed: u32,
    updates: usize,
    stop_at: usize,
    checked: bool,
    rounding: Option<Nvfp4>,
) -> Result<()> {
    train_variant(directory, seed, updates, stop_at, checked, Variant::StabilizedProjections, rounding)
}

/// Train v8 with bounded read queries and gains, preserving learned rotary offsets.
pub fn train_with_bounded_controls(
    directory: &Path,
    seed: u32,
    updates: usize,
    stop_at: usize,
    checked: bool,
    rounding: Option<Nvfp4>,
) -> Result<()> {
    train_variant(directory, seed, updates, stop_at, checked, Variant::BoundedControls, rounding)
}

/// Norm-E training with quantized projection adjoints.
pub fn train_nvfp4(
    directory: &Path,
    seed: u32,
    updates: usize,
    stop_at: usize,
    checked: bool,
    policy: Nvfp4,
) -> Result<()> {
    train_variant(directory, seed, updates, stop_at, checked, ARCHITECTURE, Some(policy))
}

fn train_variant(
    directory: &Path,
    seed: u32,
    updates: usize,
    stop_at: usize,
    checked: bool,
    variant: Variant,
    rounding: Option<Nvfp4>,
) -> Result<()> {
    if updates > i32::MAX as usize || !(1..=updates).contains(&stop_at) {
        return Err("expected 1 <= stop-at <= updates <= 2147483647".into());
    }
    let architecture = if variant == ORIGINAL { "B3" } else { variant.name() };
    let version = if variant.stabilizes_projections() { "v8" } else { "v7" };
    let mut identity = format!(
        "Capri-Milli {version}\ntask n-hop-lookup\narchitecture {architecture}\nseed {seed}\nupdates {updates}\nparameters {}\n",
        variant.parameters()
    );
    if checked {
        identity.push_str("execution kl0\n");
    }
    if let Some(policy) = rounding {
        identity.push_str(&format!("projection-backward nvfp4-{}-v1\n", policy.name()));
    }
    fs::create_dir_all(directory)?;
    let manifest = directory.join("model.txt");
    if manifest.try_exists()? {
        if fs::read_to_string(&manifest)? != identity {
            return Err("model, seed, schedule or execution mode differs from the saved run".into());
        }
    } else {
        if directory.join("resume.bin").try_exists()? || directory.join("final.bin").try_exists()? {
            return Err(format!("choose a new training directory or resume one with a {version} model.txt").into());
        }
        engine::replace(&manifest, identity.as_bytes());
    }
    let finished = directory.join("final.bin");
    if finished.try_exists()? {
        let (completed, _, _) = engine::read_checkpoint(&finished, variant.parameters())?;
        if completed != updates || completed > stop_at {
            return Err(format!("saved final checkpoint is at update {completed}").into());
        }
        return Ok(());
    }
    let training =
        Training { variant, name: variant.name(), seed: u64::from(seed), directory, matched: None, updates, stop_at };
    let plans = workspace::TrainingPlans::new(variant, checked, rounding);
    let mut device = Device::with_capacity(false, plans.elements);
    engine::train_planned(&mut device, training, lookup::Curriculum::Original, checked, plans)
}

/// The original loader accepts the historical v7 architectures and bare weights.
pub type CapriMilliV7 = CapriMilli<false>;

/// A trained model with a reusable inference graph for one pass count.
/// The two versions have identical tensor shapes but different column maps.
pub struct CapriMilli<const STABILIZED_COLUMNS: bool> {
    graph: CudaGraph,
    device: Device,
    variant: Variant,
    update: usize,
    passes: usize,
}

impl<const STABILIZED_COLUMNS: bool> CapriMilli<STABILIZED_COLUMNS> {
    /// Use seven passes for B3 and the value-only control, five for Norm-E.
    pub fn load(checkpoint: &Path) -> Result<Self> {
        Self::load_at(checkpoint, None)
    }

    /// Load frozen weights with a fixed number of core passes.
    pub fn with_passes(checkpoint: &Path, passes: usize) -> Result<Self> {
        if !(1..=MAXIMUM_PASSES).contains(&passes) {
            return Err(format!("passes must be between 1 and {MAXIMUM_PASSES}").into());
        }
        Self::load_at(checkpoint, Some(passes))
    }

    fn load_at(checkpoint: &Path, passes: Option<usize>) -> Result<Self> {
        let path = if checkpoint.is_dir() { checkpoint.join("final.bin") } else { checkpoint.to_owned() };
        let manifest = path.with_file_name("model.txt");
        let variant = if STABILIZED_COLUMNS {
            // Bare v7 weights have the same length. Require a v8 run identity.
            let identity = fs::read_to_string(manifest)?;
            if identity.lines().next() != Some("Capri-Milli v8") {
                return Err("expected a Capri-Milli v8 model.txt".into());
            }
            match identity.lines().find_map(|line| line.strip_prefix("architecture ")) {
                Some(BOUNDED_ARCHITECTURE) => Variant::BoundedControls,
                Some(name) if name == Variant::StabilizedProjections.name() => Variant::StabilizedProjections,
                _ => return Err("unknown v8 architecture in model.txt".into()),
            }
        } else if manifest.try_exists()? {
            let identity = fs::read_to_string(manifest)?;
            match identity.lines().find_map(|line| line.strip_prefix("architecture ")) {
                Some("B3") => ORIGINAL,
                Some(name) if name == Variant::NormalizedValues.name() => Variant::NormalizedValues,
                Some(name) if name == Variant::NormalizedProjections.name() => Variant::NormalizedProjections,
                _ => return Err("unknown architecture in model.txt".into()),
            }
        } else if fs::metadata(&path)?.len() == (8 + 4 * Variant::NormalizedProjections.parameters()) as u64 {
            // The eight additional gains distinguish a bare Norm-E weights file.
            Variant::NormalizedProjections
        } else {
            ORIGINAL
        };
        let passes = passes.unwrap_or(if variant.normalizes_projections() { DEFAULT_PASSES } else { 7 });
        // Old ablation weights have identical lengths. Check the original
        // label when the file is still next to its experiment scores.
        let scores = path.with_file_name("scores.csv");
        if scores.try_exists()? {
            let contents = fs::read_to_string(scores)?;
            let name = contents.lines().nth(1).and_then(|line| line.split(',').next());
            if name != Some(variant.name()) && !(variant == ORIGINAL && name == Some("v7")) {
                return Err("score file does not match the checkpoint architecture".into());
            }
        }
        let (update, _, weights) = engine::read_checkpoint(&path, variant.parameters())?;
        let plan = workspace::Plan::new(variant, passes, false, false);
        let capacity = [false, true]
            .into_iter()
            .map(|ordered| workspace::Plan::audit(variant, passes, ordered).elements)
            .fold(plan.elements, usize::max);
        let mut device = Device::with_capacity(false, capacity);
        device.upload(0, &weights);
        device.upload(INPUT, &lookup::batch(lookup::TEST, 0, 11, false));
        device.execute(&plan.commands);
        device.wait();
        let graph = device.capture(&plan.commands);
        Ok(Self { graph, device, variant, update, passes })
    }

    pub fn name(&self) -> &'static str {
        self.variant.name()
    }

    pub fn passes(&self) -> usize {
        self.passes
    }

    pub fn update(&self) -> usize {
        self.update
    }

    /// Check 640 training questions against independently packed inference prefixes.
    pub fn verify_zero_mismatch(&mut self) -> Result<()> {
        zero_mismatch::audit(&mut self.device, &self.graph, self.variant, self.passes)
    }

    /// Correct answers for each hop count from one through ten, 4,096 trials each.
    pub fn evaluate(&mut self) -> [usize; 10] {
        let counts = engine::score(&mut self.device, &self.graph, lookup::TEST, 11, TEST_QUESTIONS);
        counts[1..].try_into().unwrap()
    }

    /// Five answer logits at the last token of an unpadded input window.
    pub fn logits(&mut self, tokens: &[u32]) -> Result<[f32; 5]> {
        let batch = prediction_batch(tokens)?;
        self.device.upload(INPUT, &batch);
        self.graph.launch()?;
        let scores = self.device.download(LOGITS, 5);
        if !scores.iter().all(|score| score.is_finite()) {
            return Err("nonfinite prediction".into());
        }
        Ok(scores.try_into().unwrap())
    }

    /// Index of the highest-scoring answer letter, from zero through four.
    pub fn predict(&mut self, tokens: &[u32]) -> Result<usize> {
        Ok(engine::answer(&self.logits(tokens)?))
    }

    /// The FP32 distribution calculated by the same classifier used for training.
    pub fn probabilities(&mut self, tokens: &[u32]) -> Result<[f32; 5]> {
        self.logits(tokens)?;
        let distribution: [f32; 5] = self.device.download(model::PROBABILITIES, 5).try_into().unwrap();
        if !distribution.iter().all(|value| value.is_finite()) {
            return Err("nonfinite probabilities".into());
        }
        Ok(distribution)
    }
}

fn prediction_batch(tokens: &[u32]) -> Result<Vec<f32>> {
    if !(1..=lookup::POSITIONS).contains(&tokens.len()) || tokens.iter().any(|&token| token as usize >= lookup::PADDING)
    {
        return Err("expected 1 to 144 unpadded token IDs in 0..=66".into());
    }
    let mut batch = vec![0.; lookup::ROWS + 2 * lookup::SAMPLES];
    batch[..lookup::ROWS].fill(lookup::PADDING as f32);
    for (slot, &token) in batch.iter_mut().zip(tokens) {
        *slot = token as f32;
    }
    batch[lookup::ROWS] = (tokens.len() - 1) as f32;
    Ok(batch)
}
