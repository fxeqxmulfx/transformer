//! Capri-Milli v7 for answer-first N-Hop Lookup.
//!
//! The default Norm-E architecture keeps the direct B3 controller, normalizes
//! each projected value head and each block projection column, and learns
//! eight gains that start with the feedback gates closed.
mod checkpoint;
mod curriculum;
mod device;
mod engine;
mod lookup;
use lookup as dimensions;
mod model;
mod ordered;
mod race;
mod zero_mismatch;

#[cfg(test)]
#[path = "../../capri_milli_v6/src/reference.rs"]
mod reference;
#[cfg(test)]
mod tests;

use capri_milli_mixed::Result;
use cudarc::driver::CudaGraph;
use device::Device;
use engine::Training;
use model::{INPUT, LOGITS, Variant};
use std::{fs, path::Path};

pub use curriculum::compare_curricula;
pub use engine::{TEST_QUESTIONS, UPDATES};
pub use model::MAXIMUM_PASSES;
pub use race::study;

const ARCHITECTURE: Variant = Variant::NormalizedProjections;
const ORIGINAL: Variant = Variant::UnnormalizedController;
/// Norm-E's best depth on all three paired seeds. Training samples one to five.
pub const DEFAULT_PASSES: usize = 5;

/// Train a single v7 model, preserving the full schedule across interruptions.
/// The directory stores the run identity and the current optimizer checkpoint.
pub fn train(directory: &Path, seed: u32, updates: usize, stop_at: usize) -> Result<()> {
    train_with_checks(directory, seed, updates, stop_at, false)
}

/// Checked training verifies the inference distribution before every update
/// and gives every shared gradient a fixed reduction order.
pub fn train_with_checks(directory: &Path, seed: u32, updates: usize, stop_at: usize, checked: bool) -> Result<()> {
    train_variant(directory, seed, updates, stop_at, checked, ARCHITECTURE)
}

/// Reproduce training with the original B3 weights and gate initialization.
pub fn train_original(directory: &Path, seed: u32, updates: usize, stop_at: usize, checked: bool) -> Result<()> {
    train_variant(directory, seed, updates, stop_at, checked, ORIGINAL)
}

/// Train the B3 control with one additional RMSNorm per projected value head.
pub fn train_with_normalized_values(
    directory: &Path,
    seed: u32,
    updates: usize,
    stop_at: usize,
    checked: bool,
) -> Result<()> {
    train_variant(directory, seed, updates, stop_at, checked, Variant::NormalizedValues)
}

/// Norm-E also normalizes the columns of every linear projection in the blocks.
pub fn train_with_normalized_projections(
    directory: &Path,
    seed: u32,
    updates: usize,
    stop_at: usize,
    checked: bool,
) -> Result<()> {
    train_variant(directory, seed, updates, stop_at, checked, Variant::NormalizedProjections)
}

fn train_variant(
    directory: &Path,
    seed: u32,
    updates: usize,
    stop_at: usize,
    checked: bool,
    variant: Variant,
) -> Result<()> {
    if updates > i32::MAX as usize || !(1..=updates).contains(&stop_at) {
        return Err("expected 1 <= stop-at <= updates <= 2147483647".into());
    }
    let architecture = if variant == ORIGINAL { "B3" } else { variant.name() };
    let mut identity = format!(
        "Capri-Milli v7\ntask n-hop-lookup\narchitecture {architecture}\nseed {seed}\nupdates {updates}\nparameters {}\n",
        variant.parameters()
    );
    if checked {
        identity.push_str("execution kl0\n");
    }
    fs::create_dir_all(directory)?;
    let manifest = directory.join("model.txt");
    if manifest.try_exists()? {
        if fs::read_to_string(&manifest)? != identity {
            return Err("model, seed, schedule or execution mode differs from the saved run".into());
        }
    } else {
        if directory.join("resume.bin").try_exists()? || directory.join("final.bin").try_exists()? {
            return Err("choose a new training directory or resume one with a v7 model.txt".into());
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
    engine::train_with_curriculum(&mut Device::new(false), training, lookup::Curriculum::Original, checked)
}

/// A trained model with a reusable inference graph for one pass count.
pub struct CapriMilliV7 {
    graph: CudaGraph,
    device: Device,
    variant: Variant,
    update: usize,
    passes: usize,
}

impl CapriMilliV7 {
    /// Use five passes for Norm-E and preserve seven for historical weights.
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
        let variant = if manifest.try_exists()? {
            let identity = fs::read_to_string(manifest)?;
            match identity.lines().find_map(|line| line.strip_prefix("architecture ")) {
                Some("B3") => ORIGINAL,
                Some(name) if name == Variant::NormalizedValues.name() => Variant::NormalizedValues,
                Some(name) if name == Variant::NormalizedProjections.name() => Variant::NormalizedProjections,
                _ => return Err("unknown architecture in model.txt".into()),
            }
        } else if fs::metadata(&path)?.len() == (8 + 4 * ARCHITECTURE.parameters()) as u64 {
            // The eight additional gains distinguish a bare Norm-E weights file.
            ARCHITECTURE
        } else {
            ORIGINAL
        };
        let passes = passes.unwrap_or(if variant == ARCHITECTURE { DEFAULT_PASSES } else { 7 });
        // Old ablation weights have identical lengths. Check the original
        // label when the file is still next to its experiment scores.
        let scores = path.with_file_name("scores.csv");
        if scores.try_exists()? {
            let contents = fs::read_to_string(scores)?;
            let name = contents.lines().nth(1).and_then(|line| line.split(',').next());
            if name != Some(variant.name()) && !(variant == ORIGINAL && name == Some("v7")) {
                return Err("expected weights from Capri-Milli v7 or the B3 study".into());
            }
        }
        let (update, _, weights) = engine::read_checkpoint(&path, variant.parameters())?;
        let mut device = Device::new(false);
        device.upload(0, &weights);
        device.upload(INPUT, &lookup::batch(lookup::TEST, 0, 11, false));
        let plan = model::plan(variant, passes, false);
        device.execute(&plan);
        device.wait();
        let graph = device.capture(&plan);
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
