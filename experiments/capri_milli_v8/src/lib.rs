//! Capri-Milli v8 shares the v7 Norm-E execution plans. Each projection
//! column uses the denominator sqrt(sum of squares + 0.00001).
use capri_milli_mixed::Result;
use std::path::Path;

pub use capri_milli_v7::{DEFAULT_PASSES, MAXIMUM_PASSES, Nvfp4, TEST_QUESTIONS, UPDATES};

/// Only load checkpoints identified as v8 by their accompanying model.txt.
pub type CapriMilliV8 = capri_milli_v7::CapriMilli<true>;

/// Train with the original schedule and resume a matching v8 run.
pub fn train(directory: &Path, seed: u32, updates: usize, stop_at: usize) -> Result<()> {
    train_with_checks(directory, seed, updates, stop_at, false)
}

/// Optionally check the training distribution and order the reductions.
pub fn train_with_checks(directory: &Path, seed: u32, updates: usize, stop_at: usize, checked: bool) -> Result<()> {
    capri_milli_v7::train_with_stabilized_projections(directory, seed, updates, stop_at, checked, None)
}

/// Apply the selected rounding policy to the projection adjoints.
pub fn train_nvfp4(
    directory: &Path,
    seed: u32,
    updates: usize,
    stop_at: usize,
    checked: bool,
    policy: Nvfp4,
) -> Result<()> {
    capri_milli_v7::train_with_stabilized_projections(directory, seed, updates, stop_at, checked, Some(policy))
}

#[cfg(test)]
mod tests {
    use super::*;
    use capri_milli_v7::CapriMilliV7;
    use std::fs;

    #[test]
    fn identical_shapes_do_not_allow_cross_version_resume_or_inference() {
        let directory = std::env::temp_dir().join(format!("capri-milli-v8-manifest-{}", std::process::id()));
        fs::create_dir(&directory).unwrap();
        let manifest = directory.join("model.txt");
        let identity = |version| {
            format!(
                "Capri-Milli {version}\ntask n-hop-lookup\narchitecture {version}-norm-e\nseed 101\nupdates 1\nparameters 666152\n"
            )
        };
        // A completed fixture exercises both trainer identities without an optimizer step.
        let mut weights = vec![0; 8 + 4 * 666_152];
        weights[0] = 1;
        fs::write(directory.join("final.bin"), weights).unwrap();
        assert!(CapriMilliV8::load(&directory).is_err());
        fs::write(&manifest, identity("v7")).unwrap();
        capri_milli_v7::train(&directory, 101, 1, 1).unwrap();
        assert!(train(&directory, 101, 1, 1).is_err());
        assert!(CapriMilliV8::load(&directory).is_err());
        fs::write(&manifest, identity("v8")).unwrap();
        train(&directory, 101, 1, 1).unwrap();
        assert!(capri_milli_v7::train(&directory, 101, 1, 1).is_err());
        assert!(CapriMilliV7::load(&directory).is_err());
        fs::remove_dir_all(directory).unwrap();
    }
}
