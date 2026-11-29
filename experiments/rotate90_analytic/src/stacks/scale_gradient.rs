//! Observe the derivative of the loss with respect to the common residual
//! scale on matched W32 trajectories of masks 28 and 92.
use super::plain::{Plain, W};
use super::{Cases, Shape, run};
use crate::data::{HALF, Row, Split, initial};
use crate::{AdamW, Placement, Result};
use std::{
    env, fs,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};

const MASKS: [Placement; 2] = [Placement(28), Placement(92)];
const CAP: u32 = 20_000;
const SEED: u32 = 11;
const PANEL: usize = 128;
const OBSERVED_STEPS: [u32; 7] = [100, 300, 700, 3_000, 6_000, 10_000, 15_000];

struct Snapshot {
    source: Option<Placement>,
    step: u32,
    weights: Vec<f32>,
}

struct Capture {
    curves: [BufWriter<fs::File>; 2],
    snapshots: Vec<Snapshot>,
}

impl Capture {
    fn curve_path(path: &Path, mask: Placement) -> PathBuf {
        path.join(format!("mask-{:03}-curve.csv", mask.0))
    }

    fn new(path: &Path, depth: usize) -> Result<Self> {
        let mut curves = [
            BufWriter::new(fs::File::create_new(Self::curve_path(path, MASKS[0]))?),
            BufWriter::new(fs::File::create_new(Self::curve_path(path, MASKS[1]))?),
        ];
        for curve in &mut curves {
            writeln!(curve, "step,heldout_correct,heldout_total,heldout_loss")?;
        }
        Ok(Self {
            curves,
            snapshots: vec![Snapshot {
                source: None,
                step: 0,
                weights: initial(SEED, W, depth),
            }],
        })
    }
}

impl Cases for Capture {
    fn observe(
        &mut self,
        mask: Placement,
        step: u32,
        correct: usize,
        loss: f64,
        _seconds: f64,
    ) -> Result<()> {
        let index = MASKS.iter().position(|&m| m == mask).unwrap();
        writeln!(self.curves[index], "{step},{correct},{HALF},{loss:.9}")?;
        Ok(())
    }

    fn nonfinite(&mut self, mask: Placement, step: u32) -> Result<()> {
        Err(format!("mask {}: nonfinite loss at update {step}", mask.0).into())
    }

    fn finished(&mut self, mask: Placement, _best: Option<Vec<f32>>) -> Result<()> {
        let index = MASKS.iter().position(|&m| m == mask).unwrap();
        self.curves[index].flush()?;
        Ok(())
    }

    fn chunk(&mut self) -> Result<()> {
        Ok(())
    }

    fn checkpoint(
        &mut self,
        mask: Placement,
        step: u32,
        finished: bool,
        weights: impl FnOnce() -> Result<Vec<f32>>,
    ) -> Result<()> {
        if step > 0 && (finished || OBSERVED_STEPS.contains(&step)) {
            self.snapshots.push(Snapshot {
                source: Some(mask),
                step,
                weights: weights()?,
            });
        }
        Ok(())
    }
}

/// The unrounded forward makes the adjoint check a derivative of the same function.
#[test]
fn common_scale_adjoint_matches_central_differences() {
    let split = Split::new(SEED);
    let rows = &split.heldout[..16];
    let weights = initial(SEED, W, 4);
    for mask in MASKS {
        let plain = Plain::new(mask, &weights, 4);
        let loss = |scale| {
            rows.iter()
                .map(|&row| plain.score_at::<false>(row, scale).0)
                .sum::<f64>()
                / rows.len() as f64
        };
        let scale = 0.17;
        let perturbation = 1e-6;
        let gradient = plain.gradient_at::<false>(rows, rows.len(), scale);
        let analytic: f64 = gradient.scale.iter().sum();
        let numerical =
            (loss(scale + perturbation) - loss(scale - perturbation)) / (2.0 * perturbation);
        assert!((gradient.loss - loss(scale)).abs() < 1e-12);
        assert!(
            (analytic - numerical).abs() < 3e-7 * numerical.abs().max(1.0),
            "mask {}: analytic {analytic}, finite difference {numerical}",
            mask.0,
        );
    }
}

fn measure(
    root: &Path,
    shape: Shape,
    panels: [(&str, &[Row]); 2],
    summary: &mut impl Write,
    layers: &mut impl Write,
) -> Result<()> {
    let Shape { depth, scale_depth } = shape;
    let alpha = f64::from((2.0 * scale_depth as f32).sqrt().recip());
    let directory = root.join(format!("depth-{depth}-scale-{scale_depth}"));
    fs::create_dir(&directory)?;
    let mut capture = Capture::new(&directory, depth)?;
    run(
        shape,
        SEED,
        CAP,
        AdamW::ABMOD32_FAST,
        MASKS.into_iter().collect(),
        MASKS.len(),
        &mut capture,
    )?;
    println!(
        "Scoring {} fixed checkpoints from {}",
        capture.snapshots.len(),
        directory.display()
    );
    for snapshot in capture.snapshots {
        let step = snapshot.step;
        let source = snapshot
            .source
            .map_or_else(|| "shared".into(), |mask| mask.0.to_string());
        let path = directory.join(format!("mask-{source}-step-{step:05}.f32"));
        let weights: Vec<_> = snapshot
            .weights
            .iter()
            .flat_map(|&v| v.to_le_bytes())
            .collect();
        fs::File::create_new(path)?.write_all(&weights)?;
        for (panel, rows) in panels {
            for eval in MASKS {
                let plain = Plain::new(eval, &snapshot.weights, depth);
                // This is the BF16-forward straight-through derivative used by the trainer.
                let gradient = plain.gradient_at::<true>(rows, rows.len(), alpha);
                let total: f64 = gradient.scale.iter().sum();
                if !total.is_finite() || !gradient.loss.is_finite() {
                    return Err(format!(
                        "nonfinite probe in {depth}/{scale_depth} mask {source} step {step}"
                    )
                    .into());
                }
                let id = format!(
                    "{depth},{scale_depth},{alpha:.9},{source},{step},{panel},{}",
                    eval.0
                );
                writeln!(
                    summary,
                    "{id},{:.9},{total:.9},{:.9}",
                    gradient.loss,
                    alpha * total
                )?;
                for (index, v) in gradient.scale.iter().enumerate() {
                    writeln!(layers, "{id},{},{v:.12}", index + 1)?;
                }
            }
        }
    }
    summary.flush()?;
    layers.flush()?;
    Ok(())
}

/// Replay the residual-scale control and probe both readouts at each fixed checkpoint.
#[test]
#[ignore = "requires NVIDIA CUDA and ROTATE90_SCALE_PROBE_DIR"]
fn gpu_measure_common_scale_gradient() -> Result<()> {
    let root = PathBuf::from(
        env::var_os("ROTATE90_SCALE_PROBE_DIR")
            .ok_or("set ROTATE90_SCALE_PROBE_DIR to a fresh directory")?,
    );
    let split = Split::new(SEED);
    let panels = [
        ("train", &split.train[..PANEL]),
        ("heldout", &split.heldout[..PANEL]),
    ];
    let mut summary = BufWriter::new(fs::File::create_new(root.join("scale-gradient.csv"))?);
    let mut layers = BufWriter::new(fs::File::create_new(
        root.join("scale-gradient-by-layer.csv"),
    )?);
    let columns = "depth,scale_depth,alpha,source_mask,step,panel,eval_mask";
    writeln!(summary, "{columns},loss,d_loss_d_alpha,d_loss_d_log_alpha")?;
    writeln!(layers, "{columns},layer,d_loss_d_alpha")?;
    for (depth, scale_depth) in [(16, 16), (16, 256), (256, 256), (256, 16)] {
        measure(
            &root,
            Shape { depth, scale_depth },
            panels,
            &mut summary,
            &mut layers,
        )?;
    }
    Ok(())
}
