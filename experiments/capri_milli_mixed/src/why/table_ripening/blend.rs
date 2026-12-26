//! Weights moved by hand along the way that training took from one model to another, in parts of the network.

use super::forge::model_named;
use crate::Result;
use crate::analysis::shape_of;
use crate::data::Random;
use crate::drift::{groups, saved};
use crate::model::Shape;
use std::path::Path;

/// The places of the weights of a part: a group such as `ffn1`, `up1` or `down1`, all of the units of an FFN, or behind `half0-` and `half1-` one half of them,
/// drawn once for all.
fn places(shape: Shape, part: &str) -> Result<Vec<usize>> {
    let (half, name) = match part.split_once('-') {
        Some(("half0", name)) => (Some(false), name),
        Some(("half1", name)) => (Some(true), name),
        _ => (None, part),
    };
    let unknown = || format!("table-ripening: no part {part}");
    let layer = |prefix: &str| {
        name.strip_prefix(prefix).and_then(|digits| digits.parse::<usize>().ok()).filter(|&layer| layer < shape.layers)
    };
    let (layer, up, down) = match (layer("ffn"), layer("up"), layer("down")) {
        (Some(l), ..) => (l, true, true),
        (_, Some(l), _) => (l, true, false),
        (_, _, Some(l)) => (l, false, true),
        _ if half.is_none() => {
            let (_, range) = groups(shape).into_iter().find(|group| group.0 == name).ok_or_else(unknown)?;
            return Ok(range.collect());
        }
        _ => return Err(unknown().into()),
    };
    let mut random = Random(0x756e697473 + layer as u64);
    let sides: Vec<bool> = (0..shape.ffn).map(|_| random.below(2) == 1).collect();
    let mut out = Vec::new();
    for unit in (0..shape.ffn).filter(|&unit| half.is_none_or(|half| sides[unit] == half)) {
        if up {
            out.extend(shape.up(layer) + unit * shape.width..shape.up(layer) + (unit + 1) * shape.width);
        }
        if down {
            out.extend((0..shape.width).map(|channel| shape.down(layer) + channel * shape.ffn + unit));
        }
    }
    Ok(out)
}

fn model(name: &str) -> Result<(Shape, Vec<f32>)> {
    let (dir, update) = model_named(name)?;
    let shape = shape_of(dir)?.0;
    Ok((shape, saved(dir, shape, update)?))
}

/// Writes `weights` to `out` under the update of `like` and with its shape.
fn written(out: &Path, like: &str, weights: &[f32]) -> Result<()> {
    let (dir, update) = model_named(like)?;
    std::fs::create_dir_all(out)?;
    std::fs::copy(dir.join("shape.txt"), out.join("shape.txt"))?;
    let bytes: Vec<u8> = weights.iter().flat_map(|weight| weight.to_le_bytes()).collect();
    Ok(std::fs::write(out.join(format!("weights-{update}.f32")), bytes)?)
}

/// `why table-ripening blend`: `base + factor · (to − from)` on `parts`, `base` elsewhere.
pub(super) fn blend(out: &Path, base: &str, factor: f64, to: &str, from: &str, parts: &str) -> Result<()> {
    let ((shape, mut weights), (_, to), (_, from)) = (model(base)?, model(to)?, model(from)?);
    for part in parts.split(',') {
        for at in places(shape, part)? {
            weights[at] = (f64::from(weights[at]) + factor * (f64::from(to[at]) - f64::from(from[at]))) as f32;
        }
    }
    written(out, base, &weights)
}

/// `why table-ripening average`: the mean of the weights of these models, under the update of the first.
pub(super) fn average(out: &Path, names: &[String]) -> Result<()> {
    let models = names.iter().map(|name| Ok(model(name)?.1)).collect::<Result<Vec<_>>>()?;
    let mean =
        |at: usize| (models.iter().map(|weights| f64::from(weights[at])).sum::<f64>() / models.len() as f64) as f32;
    written(out, &names[0], &(0..models[0].len()).map(mean).collect::<Vec<_>>())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Up and Down are the FFN, the halves of either are all of it, and a group is itself.
    #[test]
    fn the_parts_are_the_weights_named() {
        let shape = Shape::new(128, 4, 128, 2);
        let sorted = |parts: &[&str]| -> Vec<usize> {
            let mut all: Vec<usize> = parts.iter().flat_map(|part| places(shape, part).unwrap()).collect();
            all.sort_unstable();
            all
        };
        let whole: Vec<usize> = (shape.up(1)..shape.gains()).collect();
        assert_eq!(sorted(&["ffn1"]), whole);
        assert_eq!(sorted(&["up1", "down1"]), whole);
        assert_eq!(sorted(&["half0-ffn1", "half1-ffn1"]), whole);
        assert_eq!(sorted(&["half0-up0", "half1-up0"]), (shape.up(0)..shape.down(0)).collect::<Vec<_>>());
        assert_eq!(sorted(&["rows"]), (0..shape.q(0)).collect::<Vec<_>>());
        assert!(places(shape, "ffn2").is_err() && places(shape, "half0-rows").is_err());
    }

    /// Half way from one model to another on one part, and the mean of the two.
    #[test]
    fn a_blend_lies_on_the_way() -> Result<()> {
        let shape = Shape::new(128, 4, 128, 2);
        let dir = std::env::temp_dir().join(format!("table-ripening-blend-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        std::fs::write(
            dir.join("shape.txt"),
            "width 128 heads 4 ffn 128 layers 2 tokens 97 positions 3 activation silu seed 1\n",
        )?;
        for (update, value) in [(0, 1.0f32), (250, 3.0)] {
            std::fs::write(dir.join(format!("weights-{update}.f32")), value.to_le_bytes().repeat(shape.parameters()))?;
        }
        let name = |update: usize| format!("{}:{update}", dir.display());
        blend(&dir.join("half"), &name(0), 0.5, &name(250), &name(0), "up1")?;
        let half = saved(&dir.join("half"), shape, 0)?;
        assert!(
            (0..shape.parameters())
                .all(|at| half[at] == if (shape.up(1)..shape.down(1)).contains(&at) { 2.0 } else { 1.0 })
        );
        average(&dir.join("mean"), &[name(250), name(0)])?;
        assert!(saved(&dir.join("mean"), shape, 250)?.iter().all(|&weight| weight == 2.0));
        Ok(std::fs::remove_dir_all(&dir)?)
    }
}
