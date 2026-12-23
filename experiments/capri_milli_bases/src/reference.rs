//! The same network in FP64, one triple at a time and entry by entry from `Transformer.CapriMilli.V3.Defs`, to
//! check `model.rs` against, with SiLU and the other order of the file for `capri_milli_mixed`.

use crate::{model::*, split::MODULUS};

fn normalized(values: &[f64], epsilon: f64) -> Vec<f64> {
    let square = values.iter().map(|value| value * value).sum::<f64>() / values.len() as f64;
    values.iter().map(|value| value / (square + epsilon).sqrt()).collect()
}

fn apply(parameters: &[f32], at: usize, outputs: usize, row: &[f64]) -> Vec<f64> {
    let weight = |output: usize, input: usize| f64::from(parameters[at + output * row.len() + input]);
    (0..outputs)
        .map(|output| row.iter().enumerate().map(|(input, value)| weight(output, input) * value).sum())
        .collect()
}

fn add_write(row: &mut [f64], write: &[f64]) {
    let scale = 1.0 / (2.0 * LAYERS as f64).sqrt();
    row.iter_mut().zip(normalized(write, ROW_EPSILON)).for_each(|(value, write)| *value += scale * write);
}

/// The rows of the three positions at every state, and the logits of the 97 classes at the last token.
pub fn answer(parameters: &[f32], program: Program, tokens: [usize; CONTEXT]) -> (Vec<[Vec<f64>; CONTEXT]>, Vec<f64>) {
    let table = |token: usize| -> Vec<f64> {
        let row: Vec<f64> = parameters[token * WIDTH..(token + 1) * WIDTH].iter().map(|&value| value.into()).collect();
        normalized(&row, ROW_EPSILON)
    };
    let turned = |row: &[f64], head: usize, position: usize| -> Vec<f64> {
        let part = normalized(&row[head * HEAD_WIDTH..(head + 1) * HEAD_WIDTH], HEAD_EPSILON);
        let angle = |band: usize| {
            position as f64
                * ROTARY_BASE.powf(-2.0 * band as f64 / HEAD_WIDTH as f64)
                * f64::from(parameters[program.offsets_at() + band]).exp()
        };
        let first = (0..BANDS).map(|band| part[band] * angle(band).cos() - part[band + BANDS] * angle(band).sin());
        let second = (0..BANDS).map(|band| part[band + BANDS] * angle(band).cos() + part[band] * angle(band).sin());
        first.chain(second).collect()
    };
    let mut rows = tokens.map(table);
    let mut states = vec![rows.clone()];
    for layer in 0..LAYERS {
        let [projection, out, up, down] = matrices_at(layer);
        let role = |role: usize, row: &[f64]| apply(parameters, projection + role * WIDTH * WIDTH, WIDTH, row);
        let mixed: [Vec<f64>; CONTEXT] = std::array::from_fn(|position| {
            let mut mixed = vec![0.0; WIDTH];
            for head in 0..HEADS {
                let query = turned(&role(0, &rows[position]), head, position);
                let gain = f64::from(parameters[program.gains_at() + layer * HEADS + head]);
                let growth = (position as f64 + 1f64.exp()).ln() / (HEAD_WIDTH as f64).sqrt();
                let weights: Vec<f64> = (0..=position)
                    .map(|place| {
                        let key = turned(&role(1, &rows[place]), head, place);
                        let product: f64 = query.iter().zip(key).map(|(query, key)| query * key).sum();
                        (gain * growth * product).exp()
                    })
                    .collect();
                for place in 0..=position {
                    let value = role(2, &rows[place]);
                    for channel in head * HEAD_WIDTH..(head + 1) * HEAD_WIDTH {
                        mixed[channel] += weights[place] / weights.iter().sum::<f64>() * value[channel];
                    }
                }
            }
            mixed
        });
        for (row, mixed) in rows.iter_mut().zip(mixed) {
            add_write(row, &apply(parameters, out, WIDTH, &mixed));
        }
        states.push(rows.clone());
        for row in &mut rows {
            let bound = 6.07676355567;
            let activate = |value: f64| match program {
                Program::Mixed => value / (1.0 + (-value).exp()),
                Program::Third => bound * (value / bound).tanh() / (1.0 + (-value).exp()),
            };
            let units: Vec<f64> = apply(parameters, up, UNITS, row).into_iter().map(activate).collect();
            add_write(row, &apply(parameters, down, WIDTH, &units));
        }
        states.push(rows.clone());
    }
    let last = &rows[CONTEXT - 1];
    let logit = |class: usize| table(class).iter().zip(last).map(|(left, right)| left * right).sum();
    let logits = (0..MODULUS).map(logit).collect();
    (states, logits)
}
