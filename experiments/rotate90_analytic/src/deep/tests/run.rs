//! Whole bounded runs with the kernels of a step overlapped with those of the one before it, and
//! one after another.
use super::*;
use std::fs;
use std::path::Path;

/// What a run wrote: whether it failed and how, the curve without its seconds, and the weights.
type Outcome = (
    std::result::Result<(), String>,
    Vec<Vec<String>>,
    Option<Vec<u8>>,
);

fn outcome(depth: u16, cap: u32, optimizer: AdamW, overlap: bool, path: &Path) -> Result<Outcome> {
    let arm = Arm::Abmod32Stack(depth.try_into()?);
    let ran = crate::deep::run::run_overlapped(arm, 11, cap, path, optimizer, overlap);
    let curve = fs::read_to_string(path)?
        .lines()
        .map(|line| line.split(',').take(4).map(String::from).collect())
        .collect();
    Ok((
        ran.map_err(|error| error.to_string()),
        curve,
        fs::read(path.with_extension("f32")).ok(),
    ))
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_overlapped_runs_are_the_sequential_ones() -> Result<()> {
    let directory = std::env::temp_dir().join(format!("rotate90-overlap-{}", std::process::id()));
    fs::create_dir_all(&directory)?;
    // Runs that end by their cap, one of them over two chunks, and one whose rate overflows its
    // weights, which ends the run and skips the updates queued after it.
    let divergent = AdamW {
        learning_rate: 1e300,
        weight_decay: 0.0,
        embedding_decay: 0.0,
    };
    let cases = [
        (1u16, 130, AdamW::ABMOD32_FAST, false),
        (2, 110, AdamW::ABMOD32_FAST, false),
        (16, 20, AdamW::ABMOD32_FAST, false),
        (2, 40, divergent, true),
    ];
    for (case, (depth, cap, optimizer, fails)) in cases.into_iter().enumerate() {
        let path = |overlap: bool| directory.join(format!("{case}-{overlap}.csv"));
        let sequential = outcome(depth, cap, optimizer, false, &path(false))?;
        let overlapped = outcome(depth, cap, optimizer, true, &path(true))?;
        assert_eq!(overlapped, sequential, "depth {depth}, {cap} updates");
        assert_eq!(overlapped.0.is_err(), fails, "depth {depth}");
    }
    fs::remove_dir_all(directory)?;
    Ok(())
}
