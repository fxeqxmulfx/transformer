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

/// The length of the way from the first of each pair to the second over the length of the first.
fn way(pairs: impl Iterator<Item = (f32, f32)>) -> f64 {
    let (way, first) = pairs.fold((0.0, 0.0), |(way, first), (a, b)| {
        (way + (f64::from(b) - f64::from(a)).powi(2), first + f64::from(a).powi(2))
    });
    (way / first.max(f64::MIN_POSITIVE)).sqrt()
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
            let with = |(_, other): &(Shape, Vec<f32>)| {
                format!(" {:6.3}", cosine(range.clone().map(|at| (one[at], other[at]))))
            };
            println!("{}", models.iter().map(with).collect::<String>());
        }
    }
    let groups: Vec<_> = groups(shape).into_iter().filter(|(_, range)| range.start < shape.gains()).collect();
    for ((_, other), name) in models.iter().zip(names).skip(1) {
        let of = |(group, range): &(String, std::ops::Range<usize>)| {
            format!("  {group} {:.2}", way(range.clone().map(|at| (models[0].1[at], other[at]))))
        };
        println!("way from {} to {name}, over the size:{}", names[0], groups.iter().map(of).collect::<String>());
    }
    for (three, names) in models.windows(3).zip(names.windows(3)) {
        println!(
            "steps through {}, {} and {}:{}",
            names[0],
            names[1],
            names[2],
            steadiness(&groups, [&three[0].1, &three[1].1, &three[2].1])
        );
    }
    if let [(_, one), (_, other), ..] = &models[..] {
        for l in 0..shape.layers {
            let mut of = units(shape, l, one, other);
            of.sort_by(|one, other| one.0.total_cmp(&other.0));
            let at = |share: f64| of[((shape.ffn - 1) as f64 * share) as usize];
            let show: String = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
                .iter()
                .map(|&share| format!(" {:.2}/{:.2}", at(share).0, at(share).1))
                .collect();
            println!("units of FFN {l}, first and second model, by what they read, read/written: {show}");
        }
    }
    Ok(())
}

/// `why table-ripening sizes`: the root mean square of each matrix, a line for each model.
pub(super) fn sizes(names: &[String]) -> Result<()> {
    for name in names {
        let (dir, update) = model_named(name)?;
        let shape = shape_of(dir)?.0;
        let weights = saved(dir, shape, update)?;
        let size = |range: std::ops::Range<usize>| {
            (weights[range.clone()].iter().map(|&weight| f64::from(weight).powi(2)).sum::<f64>() / range.len() as f64)
                .sqrt()
        };
        let mut line = format!("rows {:.3}", size(0..shape.q(0)));
        for l in 0..shape.layers {
            let starts = [shape.q(l), shape.k(l), shape.v(l), shape.out(l), shape.up(l), shape.down(l), shape.q(l + 1)];
            line += "  ";
            starts.windows(2).for_each(|pair| line += &format!(" {:.3}", size(pair[0]..pair[1])));
        }
        println!("{line}  {name}");
    }
    Ok(())
}

/// Of three models of one run in their order, the cosine of the later step with the earlier one, group by group: 1 on a straight way, 0 for a walk without
/// memory, −1/2 for places drawn anew each time.
fn steadiness(groups: &[(String, std::ops::Range<usize>)], three: [&[f32]; 3]) -> String {
    let of = |(name, range): &(String, std::ops::Range<usize>)| {
        format!(
            "  {name} {:+.2}",
            cosine(range.clone().map(|at| (three[1][at] - three[0][at], three[2][at] - three[1][at])))
        )
    };
    groups.iter().map(of).collect()
}

/// `why table-ripening graft`.
pub(super) fn graft(out: &Path, stock: &str, scion: &str, names: &str) -> Result<()> {
    let ((dir, update), (from, at)) = (model_named(stock)?, model_named(scion)?);
    let shape = shape_of(dir)?.0;
    let (mut weights, other) = (saved(dir, shape, update)?, saved(from, shape, at)?);
    let groups = groups(shape);
    for name in names.split(',') {
        let (_, range) =
            groups.iter().find(|group| group.0 == name).ok_or(format!("table-ripening: no group {name}"))?;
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

    /// From (3, 4) to (3, 1) is 3 of 5.
    #[test]
    fn a_way_is_measured_by_the_start() {
        assert!((way([(3.0, 3.0), (4.0, 1.0)].into_iter()) - 0.6).abs() < 1e-12);
    }

    #[test]
    fn a_straight_way_is_steady() {
        let groups = [("all".to_string(), 0..3)];
        assert_eq!(steadiness(&groups, [&[0.0, 1.0, 0.0], &[1.0, 1.0, 0.0], &[3.0, 1.0, 0.0]]), "  all +1.00");
        assert_eq!(steadiness(&groups, [&[0.0, 1.0, 0.0], &[1.0, 1.0, 0.0], &[1.0, 1.0, 2.0]]), "  all +0.00");
    }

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
