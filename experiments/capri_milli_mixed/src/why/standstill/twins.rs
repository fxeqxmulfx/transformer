//! The noise that training itself has: pairs of runs from the same weights on other batches. Half the difference of the two, `δ`, has no
//! part of what both do, and `√2 δ` is as large as what one run walks at random.

use super::editing::Bench;
use super::reading::Lift;
use super::{Result, parted, training};
use crate::analysis::{hidden_of, shape_of};
use crate::data::{Divide, Random};
use crate::drift::saved;
use crate::model::{P, Shape};
use kernite_cuda::Cuda;
use serde_json::{Value, json};

/// Updates that both runs of a pair take together before they part, for the moments.
const SETTLE: usize = 250;

/// The root mean square of the walk of each matrix, and of what the rows of the table do not walk together, in steps of the rate for each
/// root of an update.
fn walked(shape: Shape, walk: &[f64], updates: usize) -> Value {
    let unit = 1e-2 * (updates as f64).sqrt();
    let size = |values: &mut dyn Iterator<Item = f64>, count: usize| {
        (values.map(|one| one * one).sum::<f64>() / count as f64).sqrt() / unit
    };
    let sizes: Vec<f64> = super::editing::matrices(shape)
        .into_iter()
        .map(|range| size(&mut walk[range.clone()].iter().copied(), range.len()))
        .collect();
    let mean = |channel: usize| (0..P).map(|v| walk[v * shape.width + channel]).sum::<f64>() / P as f64;
    let means: Vec<f64> = (0..shape.width).map(mean).collect();
    let count = P * shape.width;
    let apart = size(&mut (0..count).map(|at| walk[at] - means[at % shape.width]), count);
    json!({"matrices": sizes, "rows_apart": apart})
}

/// A line for each model and pair: the lifts at the common start, and of that start moved by the pair's walk each way, by an independent
/// step of the same size for every weight, and by the same for the weights of each matrix put in another order.
pub fn twins(
    cuda: &Cuda,
    model: &str,
    updates: usize,
    pairs: usize,
    write: &mut dyn FnMut(&Value) -> Result<()>,
) -> Result<()> {
    let (dir, update) = parted(model)?;
    let (shape, seed) = shape_of(dir)?;
    let update: usize = update.parse()?;
    let data = Divide::hiding(seed, hidden_of(dir)?);
    let bench = Bench { cuda, shape, kinds: super::reading::kinds(&data) };
    let runs = |from: &[f32], at: usize, order: u64, count: usize| {
        training::updated(cuda, shape, from, &data, [at, count], order)
    };
    let settled = runs(&saved(dir, shape, update)?, update, seed, SETTLE)?;
    let start = bench.survey(&settled)?.value();
    for pair in 0..pairs as u64 {
        let ends = [1000 + 2 * pair, 1001 + 2 * pair].map(|order| runs(&settled, update + SETTLE, order, updates));
        let [one, other] = ends;
        let (one, other) = (one?, other?);
        let walk: Vec<f64> = one
            .iter()
            .zip(&other)
            .map(|(one, other)| (f64::from(*one) - f64::from(*other)) / std::f64::consts::SQRT_2)
            .collect();
        let mut random = Random(pair ^ 0x7477696e);
        let mut mixed = walk.clone();
        super::editing::matrices(shape).into_iter().for_each(|range| random.shuffle(&mut mixed[range]));
        let both = |walk: &[f64]| -> Result<Vec<Value>> {
            [1.0, -1.0]
                .iter()
                .map(|side| Ok(bench.survey(&super::editing::moved(&settled, walk, *side))?.value()))
                .collect()
        };
        let ends = [bench.survey(&one)?, bench.survey(&other)?].map(|survey| Lift::of(&survey.distance[0]).value());
        let line = json!({"model": model, "seed": seed, "update": update, "updates": updates, "pair": pair, "start": start,
            "walk": walked(shape, &walk, updates), "walked": both(&walk)?, "mixed": both(&mixed)?, "ends": ends});
        write(&line)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Independent steps of the rate have the size 1, and steps that all rows take together leave nothing apart.
    #[test]
    fn the_walk_is_in_steps_of_the_rate() {
        let shape = Shape::new(128, 4, 128, 2);
        let normal: Vec<f64> = Random(2).normals(shape.parameters(), 0.1).iter().map(|&one| f64::from(one)).collect();
        let value = walked(shape, &normal, 100);
        assert!((value["matrices"][0].as_f64().unwrap() - 1.0).abs() < 0.03);
        assert!((value["rows_apart"].as_f64().unwrap() - 1.0).abs() < 0.03);
        let together: Vec<f64> = (0..shape.parameters()).map(|at| normal[at % shape.width]).collect();
        assert!(walked(shape, &together, 100)["rows_apart"].as_f64().unwrap() < 1e-9);
    }
}
