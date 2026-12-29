//! Binary64 reference for the full forward pass. Materialize all the scores and normalize
//! once, independently of the online softmax used in the GPU kernel.
//!
//! A copy of `capri_milli_v6/src/reference.rs` for the v7 kernels. Since 2026-12-29 v7
//! normalizes query and key heads with the row epsilon; v6 keeps 2^-23 for its heads.

use capri_milli_mixed::model::{self, Shape};

/// The epsilon of every RMS norm in v7: embedding rows, writes and heads.
const EPSILON: f64 = 1e-5;

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(first, second)| first * second).sum()
}

fn softmax(scores: &[f64]) -> Vec<f64> {
    let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let terms: Vec<_> = scores.iter().map(|score| (score - maximum).exp()).collect();
    let total: f64 = terms.iter().sum();
    terms.iter().map(|term| term / total).collect()
}

pub fn read(sources: &[Vec<f64>], query: &[f64], gamma: f64) -> Vec<f64> {
    let mut weights = vec![gamma; sources.len()];
    weights[0] = 1.0;
    let mass: f64 = weights.iter().sum();
    let scores: Vec<_> = weights
        .iter()
        .zip(sources)
        .map(|(weight, row)| weight.ln() + dot(query, row) / (query.len() as f64).sqrt())
        .collect();
    let mut result = vec![0.0; query.len()];
    for (probability, row) in softmax(&scores).iter().zip(sources) {
        for (output, value) in result.iter_mut().zip(row) {
            *output += mass * probability * value;
        }
    }
    result
}

fn project(weights: &[f64], start: usize, outputs: usize, input: &[f64]) -> Vec<f64> {
    weights[start..start + outputs * input.len()].chunks_exact(input.len()).map(|row| dot(row, input)).collect()
}

fn attention(shape: Shape, weights: &[f64], layer: usize, inputs: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let head_width = shape.head();
    let frequencies: Vec<_> =
        shape.base().iter().zip(&weights[shape.offsets()..]).map(|(base, offset)| base * offset.exp()).collect();
    let rotated = |start| {
        inputs
            .iter()
            .enumerate()
            .map(|(position, input)| {
                let angles: Vec<_> = frequencies.iter().map(|frequency| position as f64 * frequency).collect();
                project(weights, start, shape.width, input)
                    .chunks_exact(head_width)
                    .flat_map(|head| model::turn(&model::rms_norm(head, EPSILON), &angles))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    };
    let queries = rotated(shape.q(layer));
    let keys = rotated(shape.k(layer));
    let values: Vec<_> = inputs.iter().map(|input| project(weights, shape.v(layer), shape.width, input)).collect();
    let factors = shape.ssmax();
    queries
        .iter()
        .enumerate()
        .map(|(position, query)| {
            let mut mixed = vec![0.0; shape.width];
            for head in 0..shape.heads {
                let channels = head * head_width..(head + 1) * head_width;
                let gain = weights[shape.gains() + layer * shape.heads + head] * factors[position];
                let scores: Vec<_> = keys[..=position]
                    .iter()
                    .map(|key| gain * dot(&query[channels.clone()], &key[channels.clone()]))
                    .collect();
                for (probability, value) in softmax(&scores).iter().zip(&values) {
                    for channel in channels.clone() {
                        mixed[channel] += probability * value[channel];
                    }
                }
            }
            project(weights, shape.out(layer), shape.width, &mixed)
        })
        .collect()
}

/// Every row of every depth read, including the initial lookup, for one causal window.
pub fn states(shape: Shape, weights: &[f64], window: &[u32]) -> Vec<Vec<Vec<f64>>> {
    trace(shape, weights, window, |_, _, _| {}).0
}

type Rows = Vec<Vec<Vec<f64>>>;

/// Return the depth reads by branch and normalized sources by position.
/// The callback receives the number of writes so far and the position in the window.
pub fn trace(
    shape: Shape,
    weights: &[f64],
    window: &[u32],
    mut transform: impl FnMut(usize, usize, &mut [f64]),
) -> (Rows, Rows) {
    let embedding = |token: &u32| {
        let start = *token as usize * shape.width;
        model::rms_norm(&weights[start..start + shape.width], EPSILON)
    };
    let mut sources: Vec<_> = window.iter().map(|token| vec![embedding(token)]).collect();
    let mut inputs = vec![window.iter().map(embedding).collect::<Vec<_>>()];
    let mut queries = weights[shape.parameters()..].chunks_exact(shape.width);
    let mut append = |writes: Vec<Vec<f64>>| {
        let query = queries.next().unwrap();
        sources
            .iter_mut()
            .zip(writes)
            .enumerate()
            .map(|(position, (history, write))| {
                history.push(model::rms_norm(&write, EPSILON));
                let mut input = read(history, query, shape.gamma());
                transform(history.len() - 1, position, &mut input);
                input
            })
            .collect::<Vec<_>>()
    };
    for layer in 0..shape.layers {
        let writes = attention(shape, weights, layer, inputs.last().unwrap());
        inputs.push(append(writes));
        let writes = inputs
            .last()
            .unwrap()
            .iter()
            .map(|input| {
                let raised = project(weights, shape.up(layer), shape.ffn, input);
                let activated: Vec<_> = raised.into_iter().map(model::bounded_silu).collect();
                project(weights, shape.down(layer), shape.width, &activated)
            })
            .collect();
        inputs.push(append(writes));
    }
    assert_eq!(queries.len(), 0);
    (inputs, sources)
}

pub fn logits(shape: Shape, weights: &[f64], windows: &[[u32; 3]]) -> Vec<f64> {
    let table = model::rows(weights, shape);
    windows
        .iter()
        .flat_map(|window| {
            let inputs = states(shape, weights, window);
            model::scores(&table, &inputs.last().unwrap()[2])
        })
        .collect()
}
