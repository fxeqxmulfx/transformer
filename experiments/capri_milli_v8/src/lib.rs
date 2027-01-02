//! Capri-Milli v8 stabilizes projection columns, bounds the read queries
//! and gains, and retains the v7 rotary frequencies and optimizer.
use capri_milli_mixed::Result;
use std::path::Path;

pub use capri_milli_v7::{BOUNDED_ARCHITECTURE, DEFAULT_PASSES, MAXIMUM_PASSES, Nvfp4, TEST_QUESTIONS, UPDATES};

/// Only load checkpoints identified as v8 by their accompanying model.txt.
pub type CapriMilliV8 = capri_milli_v7::CapriMilli<true>;

/// Train with the original schedule and resume a matching v8 run.
pub fn train(directory: &Path, seed: u32, updates: usize, stop_at: usize) -> Result<()> {
    train_with_checks(directory, seed, updates, stop_at, false)
}

/// Optionally check the training distribution and order the reductions.
pub fn train_with_checks(directory: &Path, seed: u32, updates: usize, stop_at: usize, checked: bool) -> Result<()> {
    capri_milli_v7::train_with_bounded_controls(directory, seed, updates, stop_at, checked, None)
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
    capri_milli_v7::train_with_bounded_controls(directory, seed, updates, stop_at, checked, Some(policy))
}

#[cfg(test)]
mod tests {
    use super::*;
    use capri_milli_v7::CapriMilliV7;
    use std::fs;

    // Reproduce the real activation calculation in gradient.md. The sign of
    // the scaled second derivative locates the maximum on the positive axis.
    fn maximum_slope(bound: f64) -> (f64, f64) {
        let (mut lower, mut upper) = (0.0, 8.0);
        for _ in 0..60 {
            let argument = (lower + upper) * 0.5;
            let tangent = (argument / bound).tanh();
            let sigmoid = 1.0 / (1.0 + (-argument).exp());
            let curvature = 2.0
                - 2.0 * tangent / (bound * (1.0 - sigmoid))
                - bound * tangent * (2.0 * sigmoid - 1.0) / (1.0 - tangent * tangent);
            if curvature > 0.0 {
                lower = argument;
            } else {
                upper = argument;
            }
        }
        let argument = (lower + upper) * 0.5;
        let tangent = (argument / bound).tanh();
        let sigmoid = 1.0 / (1.0 + (-argument).exp());
        (argument, sigmoid * (1.0 - tangent * tangent + bound * tangent * (1.0 - sigmoid)))
    }

    #[test]
    fn bounded_activation_reaches_unit_slope_at_the_historical_scale() {
        let (mut lower, mut upper) = (6.0, 7.0);
        let (argument, slope) = maximum_slope(lower);
        assert!((argument - 1.776513227).abs() < 1.0e-9);
        assert!((slope - 0.998160692).abs() < 1.0e-9);
        assert!(maximum_slope(upper).1 > 1.0);
        for _ in 0..54 {
            let midpoint = (lower + upper) * 0.5;
            if maximum_slope(midpoint).1 < 1.0 {
                lower = midpoint;
            } else {
                upper = midpoint;
            }
        }
        assert!((upper - 6.07676355567).abs() < 1.0e-11);
        println!("scale 6 peaks at {argument} with slope {slope}, unit slope at scale {upper}");
    }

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
        // A completed fixture exercises the trainer identities without an optimizer step.
        let mut weights = vec![0; 8 + 4 * 666_152];
        weights[0] = 1;
        fs::write(directory.join("final.bin"), weights).unwrap();
        assert!(CapriMilliV8::load(&directory).is_err());
        fs::write(&manifest, identity("v7")).unwrap();
        capri_milli_v7::train(&directory, 101, 1, 1).unwrap();
        assert!(train(&directory, 101, 1, 1).is_err());
        assert!(CapriMilliV8::load(&directory).is_err());
        fs::write(&manifest, identity("v8")).unwrap();
        capri_milli_v7::train_with_stabilized_projections(&directory, 101, 1, 1, false, None).unwrap();
        assert!(train(&directory, 101, 1, 1).is_err());
        fs::write(&manifest, identity("v8").replace("v8-norm-e", "unknown")).unwrap();
        assert!(CapriMilliV8::load(&directory).is_err());
        let current = identity("v8").replace("v8-norm-e", BOUNDED_ARCHITECTURE);
        fs::write(&manifest, &current).unwrap();
        train(&directory, 101, 1, 1).unwrap();
        assert!(capri_milli_v7::train_with_stabilized_projections(&directory, 101, 1, 1, false, None).is_err());
        assert!(capri_milli_v7::train(&directory, 101, 1, 1).is_err());
        assert!(CapriMilliV7::load(&directory).is_err());
        assert!(train_nvfp4(&directory, 101, 1, 1, true, Nvfp4::Weights).is_err());
        fs::write(&manifest, format!("{current}execution kl0\nprojection-backward nvfp4-weights-v1\n")).unwrap();
        train_nvfp4(&directory, 101, 1, 1, true, Nvfp4::Weights).unwrap();
        assert!(train_with_checks(&directory, 101, 1, 1, true).is_err());
        fs::remove_dir_all(directory).unwrap();
    }
}
