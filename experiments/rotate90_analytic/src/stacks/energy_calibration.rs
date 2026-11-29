//! Calibrate the residual gain from a depth-256 initialization, then train
//! smaller stacks at the calibrated gain and the ordinary depth-based gain.
use super::Shape;
use super::plain::{Plain, W};
use crate::data::{Split, initial};
use crate::sweep::{run_depth_mask_at_scale, run_depth_masks};
use crate::{Placement, Result};
use std::{
    env, fs,
    io::{BufWriter, Write},
    num::NonZeroU16,
    path::PathBuf,
};

const MASKS: [Placement; 2] = [Placement(28), Placement(92)];
const REFERENCE_DEPTH: usize = 256;
const CAP: u32 = 20_000;
const PANEL: usize = 128;

/// This offset keeps the depth-256 multiplier and halves the standard multiplier at depth 16.
fn shifted_mask28_scale(depth: usize) -> f32 {
    let offset = 64.0;
    let reference = f64::from(Shape::at_depth(REFERENCE_DEPTH).scale);
    (reference * ((REFERENCE_DEPTH as f64 + offset) / (depth as f64 + offset)).sqrt()) as f32
}

#[test]
#[ignore = "requires NVIDIA CUDA and ROTATE90_MASK28_TRANSFER_DIR"]
fn gpu_compare_mask28_shallow_scales() -> Result<()> {
    let root = PathBuf::from(
        env::var_os("ROTATE90_MASK28_TRANSFER_DIR")
            .ok_or("set ROTATE90_MASK28_TRANSFER_DIR to a fresh directory")?,
    );
    assert_eq!(shifted_mask28_scale(256), Shape::at_depth(256).scale);
    assert_eq!(
        shifted_mask28_scale(16),
        Shape::at_scale_depth(16, 64).scale
    );
    for seed in [11, 17, 23] {
        for depth in [2, 4, 8, 16] {
            let directory = root.join(format!("seed-{seed}/depth-{depth}"));
            let layers = NonZeroU16::new(depth).unwrap();
            let depth = usize::from(depth);
            let alternatives = [
                ("standard", Shape::at_depth(depth).scale),
                (
                    "quarter-budget",
                    Shape::at_scale_depth(depth, 2 * depth).scale,
                ),
                ("shifted", shifted_mask28_scale(depth)),
            ];
            for (name, alpha) in alternatives {
                println!("Seed {seed}, depth {depth}, {name}: alpha {alpha:.9}");
                run_depth_mask_at_scale(
                    layers,
                    seed,
                    CAP,
                    &directory.join(name),
                    Placement(28),
                    alpha,
                )?;
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA CUDA and ROTATE90_ENERGY_CALIBRATION_DIR"]
fn gpu_calibrate_shallow_residual_energy() -> Result<()> {
    let root = PathBuf::from(
        env::var_os("ROTATE90_ENERGY_CALIBRATION_DIR")
            .ok_or("set ROTATE90_ENERGY_CALIBRATION_DIR to a fresh directory")?,
    );
    let mut table = BufWriter::new(fs::File::create_new(root.join("calibration.csv"))?);
    writeln!(
        table,
        "seed,depth,mask,reference_alpha,reference_energy,standard_alpha,pilot_energy,calibrated_alpha,realized_energy,reference_budget,standard_budget,realized_budget"
    )?;
    let reference_alpha = f64::from(Shape::at_depth(REFERENCE_DEPTH).scale);
    for seed in [11, 17, 23] {
        let split = Split::new(seed);
        let rows = &split.train[..PANEL];
        let reference_weights = initial(seed, W, REFERENCE_DEPTH);
        let references = MASKS.map(|mask| {
            Plain::new(mask, &reference_weights, REFERENCE_DEPTH)
                .response_energy(rows, reference_alpha)
        });
        for depth in [2, 4, 8] {
            let directory = root.join(format!("seed-{seed}/depth-{depth}"));
            fs::create_dir_all(&directory)?;
            let layers = NonZeroU16::new(depth).unwrap();
            let depth = usize::from(depth);
            let weights = initial(seed, W, depth);
            let standard = f64::from(Shape::at_depth(depth).scale);
            let mut gains = [0.0; MASKS.len()];
            for (index, mask) in MASKS.into_iter().enumerate() {
                let plain = Plain::new(mask, &weights, depth);
                let reference = references[index];
                let pilot = plain.response_energy(rows, standard);
                let gain = (reference / (512.0 * pilot)).sqrt() as f32;
                if !gain.is_finite() || gain <= 0.0 {
                    return Err(format!(
                        "invalid gain for seed {seed}, depth {depth}, mask {}",
                        mask.0
                    )
                    .into());
                }
                let realized = plain.response_energy(rows, f64::from(gain));
                let original_budget = standard.powi(2) * pilot;
                let target = reference / 512.0;
                let realized_budget = f64::from(gain).powi(2) * realized;
                writeln!(
                    table,
                    "{seed},{depth},{},{reference_alpha:.12},{reference:.12},{standard:.12},{pilot:.12},{gain:.12},{realized:.12},{target:.12},{original_budget:.12},{realized_budget:.12}",
                    mask.0,
                )?;
                gains[index] = gain;
            }
            table.flush()?;
            println!("Seed {seed}, depth {depth}: standard {standard:.6}, calibrated {gains:?}");
            run_depth_masks(
                layers,
                seed,
                CAP,
                &directory.join("standard"),
                layers,
                MASKS.iter().map(|mask| mask.0).collect(),
            )?;
            for (mask, gain) in MASKS.into_iter().zip(gains) {
                run_depth_mask_at_scale(
                    layers,
                    seed,
                    CAP,
                    &directory.join(format!("calibrated-{:03}", mask.0)),
                    mask,
                    gain,
                )?;
            }
        }
    }
    Ok(())
}
