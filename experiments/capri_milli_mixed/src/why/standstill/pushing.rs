//! How fast the loss makes the lift grow, to first order in one update.
//!
//! AdamW moves the weights by `rate · step`, `step` the first moment over the root of the second, less the decay. With the
//! weights held still, `step` is meaned over batches; its slope along the gradient of a part of the lift is how fast training
//! moves that part. While the softmax is flat, the loss falls by the lift, so of `step` the part that the lift itself asks for is
//! `M ∇lift`, `M` one over the root of the second moment: `own` is the rate of growth that the lift gives itself.

use super::editing::{Aim, Bench};
use super::reading::{Lift, kinds};
use super::{Result, parted};
use crate::analysis::hidden_of;
use crate::data::Divide;
use crate::drift::{dot, groups, opened, saved};
use kernite_cuda::Cuda;
use serde_json::{Value, json};

const RATE: f64 = 1e-2;
const DECAY: f64 = 1e-2;
/// Characters read beside the whole lift, those of the largest parts of it.
const LARGEST: usize = 3;

/// A line for each model.
pub fn push(cuda: &Cuda, model: &str, write: &mut dyn FnMut(&Value) -> Result<()>) -> Result<()> {
    let (dir, updates) = parted(model)?;
    let (on, with) = opened(cuda, dir, RATE, DECAY)?;
    let bench = Bench { cuda, shape: on.shape, kinds: kinds(&Divide::hiding(with.run.seed, hidden_of(dir)?)) };
    for update in updates.split(',') {
        let update: usize = update.parse()?;
        let weights = saved(dir, on.shape, update)?;
        let survey = bench.survey(&weights)?;
        let lift = Lift::of(&survey.distance[0]);
        let (scale, step) = on.reader_of(&weights)?.preconditioner(&with.run, &with.trained, update)?;
        let weights_64: Vec<f64> = weights.iter().map(|&weight| f64::from(weight)).collect();
        let mut order: Vec<usize> = (0..lift.characters.len()).collect();
        order.sort_by(|&one, &other| lift.characters[other].total_cmp(&lift.characters[one]));
        let aims = std::iter::once(("lift".to_string(), Aim::lift()))
            .chain(order[..LARGEST].iter().map(|at| ((at + 1).to_string(), Aim::character(at + 1))))
            .chain(std::iter::once(("sham".to_string(), Aim::scrambled(with.run.seed))));
        let mut parts = Vec::new();
        for (name, aim) in aims {
            let gradient = aim.gradient(&bench, &weights, &survey)?;
            let own = |range: std::ops::Range<usize>| -> f64 {
                range.map(|at| RATE * gradient[at] * gradient[at] * scale[at]).sum()
            };
            let of_groups: Value = groups(on.shape)
                .into_iter()
                .map(|(name, range)| {
                    (name, json!([own(range.clone()), RATE * dot(&gradient[range.clone()], &step[range])]))
                })
                .collect();
            parts.push(json!({"of": name, "value": aim.value(&survey), "own": own(0..gradient.len()),
                "training": RATE * dot(&gradient, &step),
                "decay": -RATE * DECAY * dot(&gradient[..on.shape.gains()], &weights_64[..on.shape.gains()]),
                "groups": of_groups}));
        }
        let mut line = survey.value();
        (line["dir"], line["seed"], line["update"]) =
            (dir.to_string_lossy().into(), with.run.seed.into(), update.into());
        line["parts"] = parts.into();
        write(&line)?;
    }
    Ok(())
}
