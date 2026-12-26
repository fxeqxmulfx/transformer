//! Where the attention looks: the share of its weight that each head of `b` gives to `a`, and that each head of `c` gives to `a` and
//! to `b`, meaned over windows of `a` not 0, and over windows of `a = 0`.

use crate::data::Random;
use crate::model::{P, QK_EPS, Shape, rms_norm, trace, turn};
use serde_json::{Value, json};

/// Windows that the means are over.
const WINDOWS: usize = 256;

/// What the heads look at in windows of `a` not 0, `looks`, and in windows of `a = 0`, `looks_of_zero`.
pub fn looking(weights: &[f32], shape: Shape) -> Value {
    let weights: Vec<f64> = weights.iter().map(|&weight| f64::from(weight)).collect();
    let of = |zero| meaned(&weights, shape, zero);
    json!({"looks": of(false), "looks_of_zero": of(true)})
}

/// By block and head, the weights at `b` on `a`, at `c` on `a` and at `c` on `b`.
fn meaned(weights: &[f64], shape: Shape, zero: bool) -> Vec<Vec<[f64; 3]>> {
    let mut random = Random(0x6c6f6f6b);
    let mut sums = vec![vec![[0.0; 3]; shape.heads]; shape.layers];
    let turns: Vec<f64> =
        shape.base().iter().zip(&weights[shape.offsets()..]).map(|(base, offset)| base * offset.exp()).collect();
    let (head, ssmax) = (shape.head(), shape.ssmax());
    for _ in 0..WINDOWS {
        let numerator = if zero { 0 } else { 1 + random.below(P - 1) as u32 };
        let window = [numerator, 1 + random.below(P - 1) as u32, random.below(P) as u32];
        let states = trace(weights, shape, &window).states;
        for (l, sums) in sums.iter_mut().enumerate() {
            let state = &states[2 * l];
            for (h, sums) in sums.iter_mut().enumerate() {
                // The query or the key of a position, `matrix` where its weights begin.
                let one = |matrix: usize, t: usize| {
                    let row = |channel: usize| {
                        let from = matrix + (h * head + channel) * shape.width;
                        weights[from..from + shape.width].iter().zip(&state[t]).map(|(one, other)| one * other).sum()
                    };
                    let angles: Vec<f64> = turns.iter().map(|turn| t as f64 * turn).collect();
                    turn(&rms_norm(&(0..head).map(row).collect::<Vec<f64>>(), QK_EPS), &angles)
                };
                let keys: Vec<Vec<f64>> = (0..3).map(|t| one(shape.k(l), t)).collect();
                let looks = |t: usize| -> Vec<f64> {
                    let query = one(shape.q(l), t);
                    let scale = weights[shape.gains() + l * shape.heads + h] * ssmax[t];
                    let score =
                        |u: usize| scale * query.iter().zip(&keys[u]).map(|(one, other)| one * other).sum::<f64>();
                    let scores: Vec<f64> = (0..=t).map(score).collect();
                    let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let all: f64 = scores.iter().map(|score| (score - top).exp()).sum();
                    scores.iter().map(|score| (score - top).exp() / all).collect()
                };
                let (at_b, at_c) = (looks(1), looks(2));
                [at_b[0], at_c[0], at_c[1]].iter().zip(sums).for_each(|(one, sum)| *sum += one / WINDOWS as f64);
            }
        }
    }
    sums
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data;

    /// With queries of 0 every head looks at each position alike.
    #[test]
    fn a_head_without_a_query_looks_everywhere_alike() {
        let shape = Shape::new(32, 2, 32, 2);
        let mut weights = data::initial(1, shape);
        (0..shape.layers).for_each(|l| weights[shape.q(l)..shape.k(l)].fill(0.0));
        let looks = looking(&weights, shape)["looks"].clone();
        for head in looks.as_array().unwrap().iter().flat_map(|block| block.as_array().unwrap()) {
            for (one, want) in head.as_array().unwrap().iter().zip([0.5, 1.0 / 3.0, 1.0 / 3.0]) {
                assert!((one.as_f64().unwrap() - want).abs() < 1e-9);
            }
        }
    }
}
