//! How far the weights of two models stand apart, matrix by matrix and unit by unit.

use super::forge::model_named;
use crate::Result;
use crate::analysis::shape_of;
use crate::drift::{groups, saved};
use crate::model::Shape;
use std::path::Path;

fn cosine(one: impl Iterator<Item = (f32, f32)>) -> f64 {
    let (mut with, mut first, mut second) = (0.0, 0.0, 0.0);
    for (a, b) in one {
        let (a, b) = (f64::from(a), f64::from(b));
        (with, first, second) = (with + a * b, first + a * a, second + b * b);
    }
    with / (first * second).sqrt().max(f64::MIN_POSITIVE)
}

/// Of each unit of block `l` the cosine of what it reads, its row of Up, in the two models, and that of what it writes, its column of Down.
fn units(shape: Shape, l: usize, one: &[f32], other: &[f32]) -> Vec<(f64, f64)> {
    let of = |unit: usize| {
        let read = shape.up(l) + unit * shape.width..shape.up(l) + (unit + 1) * shape.width;
        let written = move || (0..shape.width).map(move |channel| shape.down(l) + channel * shape.ffn + unit);
        (cosine(read.map(|at| (one[at], other[at]))), cosine(written().map(|at| (one[at], other[at]))))
    };
    (0..shape.ffn).map(of).collect()
}

/// `why table-ripening weights`.
pub(super) fn weights(names: &[String]) -> Result<()> {
    let mut models = Vec::new();
    for name in names {
        let (dir, update) = model_named(name)?;
        let shape = shape_of(dir)?.0;
        models.push((shape, saved(dir, shape, update)?));
    }
    let shape = models[0].0;
    for (name, range) in groups(shape).into_iter().filter(|(_, range)| range.start < shape.gains()) {
        println!("cosines of {name}");
        for (_, one) in &models {
            let with = |(_, other): &(Shape, Vec<f32>)| format!(" {:6.3}", cosine(range.clone().map(|at| (one[at], other[at]))));
            println!("{}", models.iter().map(with).collect::<String>());
        }
    }
    if let [(_, one), (_, other), ..] = &models[..] {
        for l in 0..shape.layers {
            let mut of = units(shape, l, one, other);
            of.sort_by(|one, other| one.0.total_cmp(&other.0));
            let at = |share: f64| of[((shape.ffn - 1) as f64 * share) as usize];
            let show: String = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0].iter().map(|&share| format!(" {:.2}/{:.2}", at(share).0, at(share).1)).collect();
            println!("units of FFN {l}, first and second model, by what they read, read/written: {show}");
        }
    }
    Ok(())
}

/// `why table-ripening graft`.
pub(super) fn graft(out: &Path, stock: &str, scion: &str, names: &str) -> Result<()> {
    let ((dir, update), (from, at)) = (model_named(stock)?, model_named(scion)?);
    let shape = shape_of(dir)?.0;
    let (mut weights, other) = (saved(dir, shape, update)?, saved(from, shape, at)?);
    let groups = groups(shape);
    for name in names.split(',') {
        let (_, range) = groups.iter().find(|group| group.0 == name).ok_or(format!("table-ripening: no group {name}"))?;
        weights[range.clone()].copy_from_slice(&other[range.clone()]);
    }
    std::fs::create_dir_all(out)?;
    std::fs::copy(dir.join("shape.txt"), out.join("shape.txt"))?;
    let bytes: Vec<u8> = weights.iter().flat_map(|weight| weight.to_le_bytes()).collect();
    Ok(std::fs::write(out.join(format!("weights-{update}.f32")), bytes)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One unit turned about reads and writes the opposite, and the others stay.
    #[test]
    fn a_unit_is_its_row_and_its_column() {
        let shape = Shape::new(128, 4, 128, 2);
        let one = crate::data::Random(1).normals(shape.parameters(), 1.0);
        let mut other = one.clone();
        (0..128).for_each(|at| other[shape.up(1) + 5 * 128 + at] *= -2.0);
        (0..128).for_each(|at| other[shape.down(1) + at * 128 + 5] *= -1.0);
        for (unit, (read, written)) in units(shape, 1, &one, &other).into_iter().enumerate() {
            let want = if unit == 5 { -1.0 } else { 1.0 };
            assert!((read - want).abs() < 1e-6 && (written - want).abs() < 1e-6, "{unit}: {read} {written}");
        }
    }
}
