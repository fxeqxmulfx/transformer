//! The last block of a network trained alone on the processor, in FP32: the rows and the blocks before it are held, so that their
//! states are worked out once for the whole table. The batches and AdamW's scalars are those of the runs on the card.

use super::network::{Change, Network, Pairs, product, softmax};
use crate::Result;
use crate::data::Row;
use crate::model::{Activation, P, QK_EPS, ROW_EPS, Shape};

/// The six matrices of a block: Q, K, V, Out, Up, Down.
const MATRICES: usize = 6;

pub struct Alone {
    shape: Shape,
    threads: usize,
    network: Network,
    /// The table's rows, value by width and width by value.
    rows: Vec<f32>,
    columns: Vec<f32>,
    /// The states before the block: at `a` by `a`, at `b` by `x` and `b`, at `c` by `x`, `b` and `c`.
    states: [Vec<f32>; 3],
    /// The block's matrices as `Shape` orders them, output by input, then its gains; and AdamW's moments.
    pub weights: Vec<f32>,
    moments: [Vec<f32>; 2],
    /// `a / b` by `a` and `b`.
    quotients: Vec<usize>,
    /// Where each matrix starts, its outputs and its inputs.
    places: [(usize, usize, usize); MATRICES],
}

/// Inputs and cotangents of the outputs of one matrix, a row for each time an example uses it.
#[derive(Clone, Default)]
struct Uses {
    inputs: Vec<f32>,
    cotangents: Vec<f32>,
}

impl Uses {
    fn push(&mut self, input: &[f32], cotangent: &[f32]) {
        self.inputs.extend_from_slice(input);
        self.cotangents.extend_from_slice(cotangent);
    }

    /// Adds the sum of `cotangent ⊗ input` over the uses to `gradient`, output by input.
    fn add_to(&self, gradient: &mut [f32], outputs: usize, inputs: usize) {
        // As many uses at a time as the first cache holds.
        const USES: usize = 48;
        let mut row = vec![0f32; inputs];
        for (some, cotangents) in self.inputs.chunks(USES * inputs).zip(self.cotangents.chunks(USES * outputs)) {
            let mut column = [0f32; USES];
            let column = &mut column[..some.len() / inputs];
            for (output, gradient) in gradient.chunks_exact_mut(inputs).enumerate() {
                column.iter_mut().zip(cotangents.chunks_exact(outputs)).for_each(|(value, all)| *value = all[output]);
                product(some, column, &mut row);
                gradient.iter_mut().zip(&row).for_each(|(sum, value)| *sum += value);
            }
        }
    }
}

fn dot(first: &[f32], second: &[f32]) -> f32 {
    let mut sums = [0f32; 8];
    let (some, other) = (first.chunks_exact(8), second.chunks_exact(8));
    let rest: f32 = some.remainder().iter().zip(other.remainder()).map(|(a, b)| a * b).sum();
    for (a, b) in some.zip(other) {
        sums.iter_mut().zip(a.iter().zip(b)).for_each(|(sum, (a, b))| *sum += a * b);
    }
    sums.iter().sum::<f32>() + rest
}

/// `matrix`, `rows × columns`, turned over.
fn turned_over(matrix: &[f32], columns: usize) -> Vec<f32> {
    let rows = matrix.len() / columns;
    (0..matrix.len()).map(|i| matrix[i % rows * columns + i / rows]).collect()
}

/// `RMSNorm(row)` in place, and the root mean square it is divided by.
fn normed(row: &mut [f32], floor: f64) -> f32 {
    let size = (dot(row, row) / row.len() as f32 + floor as f32).sqrt();
    row.iter_mut().for_each(|value| *value /= size);
    size
}

/// The cotangent of what an RMSNorm reads, from that of the `row` it gives, in place.
fn back_through_norm(row: &[f32], size: f32, cotangent: &mut [f32]) {
    let along = dot(row, cotangent) / row.len() as f32;
    cotangent.iter_mut().zip(row).for_each(|(cotangent, value)| *cotangent = (*cotangent - along * value) / size);
}

/// One worker's part of a batch: its uses of the matrices, the cotangents of the keys and the values at `a` by `a`, the gradient of the
/// gains, the loss and the answers that are right.
struct Work {
    uses: [Uses; MATRICES],
    at_a: [Vec<f32>; 2],
    gains: Vec<f32>,
    loss: f64,
    right: usize,
}

/// The matrices of the block, input by output and output by input, and its keys, their sizes and its values at `a`.
struct Forms {
    ahead: Vec<Vec<f32>>,
    back: Vec<Vec<f32>>,
    keys: Vec<f32>,
    sizes: Vec<Vec<f32>>,
    values: Vec<f32>,
}

impl Alone {
    /// The last block of `weights` on the states that the blocks before it give.
    pub fn new(weights: &[f32], shape: Shape, threads: usize) -> Result<Self> {
        if shape.activation != Activation::Silu {
            return Err("the processor trains blocks of SiLU alone".into());
        }
        let Shape { width, heads, ffn, layers, .. } = shape;
        let wide: Vec<f64> = weights.iter().map(|&value| f64::from(value)).collect();
        let network = Network::new(&wide, shape);
        let last = layers - 1;
        let runs = network.fold(
            threads,
            &Pairs::all(),
            &Change::default(),
            |_| [vec![0f32; P * width], vec![0f32; P * P * width]],
            |[at_b, at_c], run| {
                at_b[run.b * width..(run.b + 1) * width].copy_from_slice(&run.states_b[2 * last]);
                at_c[run.b * P * width..(run.b + 1) * P * width].copy_from_slice(&run.states[2 * last]);
            },
        );
        let (at_b, at_c): (Vec<_>, Vec<_>) = runs.into_iter().map(|[at_b, at_c]| (at_b, at_c)).unzip();
        let start = shape.q(last);
        let place = |at: usize, outputs: usize, inputs: usize| (at - start, outputs, inputs);
        let places = [
            place(shape.q(last), width, width),
            place(shape.k(last), width, width),
            place(shape.v(last), width, width),
            place(shape.out(last), width, width),
            place(shape.up(last), ffn, width),
            place(shape.down(last), width, ffn),
        ];
        let mut quotients = vec![0; P * P];
        (0..P).for_each(|x| (1..P).for_each(|b| quotients[x * b % P * P + b] = x));
        let gains = shape.gains() + last * heads;
        let own = [&weights[start..shape.gains()], &weights[gains..gains + heads]].concat();
        Ok(Alone {
            shape,
            threads,
            rows: network.rows.clone(),
            columns: turned_over(&network.rows, width),
            states: [network.states_a[last].clone(), at_b.concat(), at_c.concat()],
            moments: [vec![0.0; own.len()], vec![0.0; own.len()]],
            weights: own,
            places,
            quotients,
            network,
        })
    }

    fn forms(&self) -> Forms {
        let width = self.shape.width;
        let matrix = |&(at, outputs, inputs): &(usize, usize, usize)| self.weights[at..at + outputs * inputs].to_vec();
        let back: Vec<Vec<f32>> = self.places.iter().map(matrix).collect();
        let ahead: Vec<Vec<f32>> =
            back.iter().zip(&self.places).map(|(matrix, place)| turned_over(matrix, place.2)).collect();
        let (mut keys, mut values, mut sizes) = (vec![0f32; P * width], vec![0f32; P * width], Vec::new());
        for (state, (key, value)) in
            self.states[0].chunks_exact(width).zip(keys.chunks_exact_mut(width).zip(values.chunks_exact_mut(width)))
        {
            sizes.push(self.headed(&ahead[1], state, 0, key));
            product(&ahead[2], state, value);
        }
        Forms { ahead, back, keys, sizes, values }
    }

    /// The heads of `state · matrix`, each normed and turned to position `t`, and the sizes they are divided by.
    fn headed(&self, matrix: &[f32], state: &[f32], t: usize, out: &mut [f32]) -> Vec<f32> {
        product(matrix, state, out);
        let head = self.shape.head();
        let sizes = out.chunks_exact_mut(head).map(|head| normed(head, QK_EPS)).collect();
        out.chunks_exact_mut(head).for_each(|head| self.turn(head, t, 1.0));
        sizes
    }

    /// Turns a head to position `t`, or back from it by the sign −1.
    fn turn(&self, head: &mut [f32], t: usize, sign: f32) {
        let (cos, sin) = &self.network.turns[t];
        let (low, high) = head.split_at_mut(cos.len());
        for (((low, high), cos), sin) in low.iter_mut().zip(high).zip(cos).zip(sin) {
            let (l, h, sin) = (*low, *high, sign * sin);
            (*low, *high) = (l * cos - h * sin, h * cos + l * sin);
        }
    }

    /// The cotangent of `state · matrix` from that of its heads `out`, normed and turned.
    fn back_through_heads(&self, out: &[f32], sizes: &[f32], t: usize, cotangent: &mut [f32]) {
        let head = self.shape.head();
        for ((cotangent, out), &size) in cotangent.chunks_exact_mut(head).zip(out.chunks_exact(head)).zip(sizes) {
            back_through_norm(out, size, cotangent);
            self.turn(cotangent, t, -1.0);
        }
    }

    /// One worker's rows, forward and, if `learns`, back, each example's loss divided by `count`.
    fn work(&self, forms: &Forms, rows: &[Row], count: usize, learns: bool) -> Work {
        let Shape { width, heads, ffn, .. } = self.shape;
        let (head, gamma) = (self.shape.head(), self.network.gamma);
        let late = self.shape.ssmax()[2] as f32;
        let gains = &self.weights[self.weights.len() - heads..];
        let mut work = Work {
            uses: Default::default(),
            at_a: [vec![0.0; P * width], vec![0.0; P * width]],
            gains: vec![0.0; heads],
            loss: 0.0,
            right: 0,
        };
        let row = || vec![0f32; width];
        let (mut query, mut mixed, mut write, mut back) = (row(), row(), row(), row());
        let (mut keys, mut values) = ([row(), row(), row()], [row(), row(), row()]);
        let (mut inputs, mut acts, mut scores) = (vec![0f32; ffn], vec![0f32; ffn], vec![0f32; P]);
        let mut weights = vec![[0f32; 3]; heads];
        for &[a, b, c, answer] in rows {
            let [a, b, c, answer] = [a, b, c, answer].map(|value| value as usize);
            let x = self.quotients[a * P + b];
            let part = |i: usize| i * width..(i + 1) * width;
            let before = [&self.states[1][part(x * P + b)], &self.states[2][part((x * P + b) * P + c)]];
            let query_sizes = self.headed(&forms.ahead[0], before[1], 2, &mut query);
            keys[0].copy_from_slice(&forms.keys[part(a)]);
            values[0].copy_from_slice(&forms.values[part(a)]);
            let mut key_sizes = [forms.sizes[a].clone(), Vec::new(), Vec::new()];
            for t in 1..3 {
                key_sizes[t] = self.headed(&forms.ahead[1], before[t - 1], t, &mut keys[t]);
                product(&forms.ahead[2], before[t - 1], &mut values[t]);
            }
            for (h, weights) in weights.iter_mut().enumerate() {
                let part = h * head..(h + 1) * head;
                *weights = [0, 1, 2].map(|t| late * gains[h] * dot(&query[part.clone()], &keys[t][part.clone()]));
                softmax(weights);
                for i in part {
                    mixed[i] = weights[0] * values[0][i] + weights[1] * values[1][i] + weights[2] * values[2][i];
                }
            }
            product(&forms.ahead[3], &mixed, &mut write);
            let first_size = normed(&mut write, ROW_EPS);
            let first_write = write.clone();
            let mut state: Vec<f32> =
                before[1].iter().zip(&write).map(|(state, value)| state + gamma * value).collect();
            product(&forms.ahead[4], &state, &mut inputs);
            acts.iter_mut().zip(&inputs).for_each(|(act, input)| *act = input / (1.0 + (-input).exp()));
            let middle = state.clone();
            product(&forms.ahead[5], &acts, &mut write);
            let second_size = normed(&mut write, ROW_EPS);
            state.iter_mut().zip(&write).for_each(|(state, value)| *state += gamma * value);
            product(&self.columns, &state, &mut scores);
            let best = (0..P).max_by(|&i, &j| scores[i].total_cmp(&scores[j])).unwrap_or(0);
            work.right += usize::from(best == answer);
            softmax(&mut scores);
            work.loss -= f64::from(scores[answer].max(f32::MIN_POSITIVE)).ln();
            if !learns {
                continue;
            }
            scores[answer] -= 1.0;
            scores.iter_mut().for_each(|value| *value /= count as f32);
            // The feed-forward.
            let mut at_state = row();
            product(&self.rows, &scores, &mut at_state);
            let mut cotangent: Vec<f32> = at_state.iter().map(|value| gamma * value).collect();
            back_through_norm(&write, second_size, &mut cotangent);
            work.uses[5].push(&acts, &cotangent);
            let mut at_inputs = vec![0f32; ffn];
            product(&forms.back[5], &cotangent, &mut at_inputs);
            for (value, input) in at_inputs.iter_mut().zip(&inputs) {
                let open = 1.0 / (1.0 + (-input).exp());
                *value *= open * (1.0 + input * (1.0 - open));
            }
            work.uses[4].push(&middle, &at_inputs);
            product(&forms.back[4], &at_inputs, &mut back);
            // The attention.
            cotangent.iter_mut().zip(at_state.iter().zip(&back)).for_each(|(c, (s, b))| *c = gamma * (s + b));
            back_through_norm(&first_write, first_size, &mut cotangent);
            work.uses[3].push(&mixed, &cotangent);
            product(&forms.back[3], &cotangent, &mut back);
            let mut at_query = row();
            let mut at_keys = [row(), row(), row()];
            let mut at_values = [row(), row(), row()];
            for (h, weights) in weights.iter().enumerate() {
                let part = h * head..(h + 1) * head;
                let gives = [0, 1, 2].map(|t| dot(&values[t][part.clone()], &back[part.clone()]));
                let mean: f32 = gives.iter().zip(weights).map(|(give, weight)| give * weight).sum();
                for t in 0..3 {
                    let at_score = weights[t] * (gives[t] - mean);
                    work.gains[h] += late * at_score * dot(&query[part.clone()], &keys[t][part.clone()]);
                    let scaled = late * gains[h] * at_score;
                    for i in part.clone() {
                        at_query[i] += scaled * keys[t][i];
                        at_keys[t][i] = scaled * query[i];
                        at_values[t][i] = weights[t] * back[i];
                    }
                }
            }
            self.back_through_heads(&query, &query_sizes, 2, &mut at_query);
            work.uses[0].push(before[1], &at_query);
            for t in 0..3 {
                self.back_through_heads(&keys[t], &key_sizes[t], t, &mut at_keys[t]);
            }
            for t in 1..3 {
                work.uses[1].push(before[t - 1], &at_keys[t]);
                work.uses[2].push(before[t - 1], &at_values[t]);
            }
            for (sums, own) in work.at_a.iter_mut().zip([&at_keys[0], &at_values[0]]) {
                sums[part(a)].iter_mut().zip(own).for_each(|(sum, value)| *sum += value);
            }
        }
        work
    }

    /// The mean loss of `rows` and its gradient, in the order of `weights`.
    fn gradient(&self, rows: &[Row]) -> (f64, Vec<f32>) {
        let forms = self.forms();
        let parts: Vec<(f64, Vec<f32>)> = std::thread::scope(|scope| {
            let (forms, count) = (&forms, rows.len());
            let workers: Vec<_> = rows
                .chunks(rows.len().div_ceil(self.threads))
                .map(|rows| {
                    scope.spawn(move || {
                        let mut work = self.work(forms, rows, count, true);
                        for (uses, sums) in work.uses[1..3].iter_mut().zip(&work.at_a) {
                            uses.push(&self.states[0], sums);
                        }
                        let mut gradient = vec![0f32; self.weights.len()];
                        for (uses, &(at, outputs, inputs)) in work.uses.iter().zip(&self.places) {
                            uses.add_to(&mut gradient[at..at + outputs * inputs], outputs, inputs);
                        }
                        let gains = gradient.len() - work.gains.len();
                        gradient[gains..].copy_from_slice(&work.gains);
                        (work.loss / count as f64, gradient)
                    })
                })
                .collect();
            workers.into_iter().map(|worker| worker.join().expect("a worker failed")).collect()
        });
        parts
            .into_iter()
            .reduce(|(loss, mut sums), (more, gradient)| {
                sums.iter_mut().zip(&gradient).for_each(|(sum, value)| *sum += value);
                (loss + more, sums)
            })
            .expect("a batch has rows")
    }

    /// One update of AdamW with the scalars `[shrink, step, root]` of the card's runs, and the mean loss before it. The gains do not decay.
    pub fn update(&mut self, rows: &[Row], hyper: &[f32]) -> f64 {
        let (loss, gradient) = self.gradient(rows);
        let decayed = self.weights.len() - self.shape.heads;
        let [first, second] = &mut self.moments;
        for (i, (((weight, first), second), gradient)) in
            self.weights.iter_mut().zip(first).zip(second).zip(&gradient).enumerate()
        {
            *first += 0.1 * (gradient - *first);
            *second = 0.98 * *second + 0.02 * gradient * gradient;
            let kept = if i < decayed { hyper[0] } else { 1.0 };
            *weight = *weight * kept - hyper[1] * *first / (second.sqrt() / hyper[2] + 1e-8);
        }
        loss
    }

    /// The share of `rows` answered right.
    pub fn answered(&self, rows: &[Row]) -> f64 {
        let forms = self.forms();
        let right: usize = std::thread::scope(|scope| {
            let forms = &forms;
            let workers: Vec<_> = rows
                .chunks(rows.len().div_ceil(self.threads))
                .map(|rows| scope.spawn(move || self.work(forms, rows, 1, false).right))
                .collect();
            workers.into_iter().map(|worker| worker.join().expect("a worker failed")).sum()
        });
        right as f64 / rows.len() as f64
    }

    /// All weights of the network, the block's put back into `weights`.
    pub fn put_back(&self, weights: &mut [f32]) {
        let (start, last, heads) = (self.shape.q(self.shape.layers - 1), self.shape.layers - 1, self.shape.heads);
        let (matrices, gains) = self.weights.split_at(self.weights.len() - heads);
        weights[start..self.shape.gains()].copy_from_slice(matrices);
        let at = self.shape.gains() + last * heads;
        weights[at..at + heads].copy_from_slice(gains);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{Split, initial};
    use crate::model::loss;

    /// The loss is that of the reference in binary64, and the gradient is its slope along weights of each matrix and each gain.
    #[test]
    fn gradients_are_the_slopes_of_the_loss() -> Result<()> {
        let shape = Shape::new(32, 2, 48, 2);
        let mut weights = initial(5, shape);
        let gains = shape.gains();
        (0..shape.layers * shape.heads).for_each(|i| weights[gains + i] = 1.0 + 0.3 * i as f32);
        let rows: Vec<Row> = Split::new(1).train[..24].to_vec();
        let alone = Alone::new(&weights, shape, 3)?;
        let (value, gradient) = alone.gradient(&rows);
        let wide: Vec<f64> = weights.iter().map(|&value| f64::from(value)).collect();
        assert!((value - loss(&wide, shape, &rows)).abs() < 1e-5);
        let start = shape.q(1);
        let ends = [shape.q(1), shape.k(1), shape.v(1), shape.out(1), shape.up(1), shape.down(1)];
        let mut places: Vec<usize> = ends.iter().flat_map(|at| (0..12).map(move |i| at + 83 * i + 7)).collect();
        places.extend([gains + 2, gains + 3]);
        let scale = gradient.iter().fold(0f32, |most, value| most.max(value.abs()));
        for at in places {
            let slope = |step: f64| {
                let mut moved = wide.clone();
                moved[at] += step;
                loss(&moved, shape, &rows)
            };
            let slope = (slope(1e-5) - slope(-1e-5)) / 2e-5;
            let own = if at >= gains { gradient[gradient.len() - 4 + at - gains] } else { gradient[at - start] };
            assert!((slope - f64::from(own)).abs() < 1e-4 * f64::from(scale) + 1e-6, "{at}: {slope} {own}");
        }
        Ok(())
    }

    /// Training the block alone brings the loss down, and only its own weights change.
    #[test]
    fn a_block_alone_learns() -> Result<()> {
        let shape = Shape::new(32, 2, 48, 2);
        let weights = initial(6, shape);
        let rows: Vec<Row> = Split::new(1).train[..64].to_vec();
        let mut alone = Alone::new(&weights, shape, 2)?;
        let losses: Vec<f64> = (1..=60)
            .map(|step| {
                alone.update(&rows, &[1.0, 0.01 / (1.0 - 0.9f32.powi(step)), (1.0 - 0.98f32.powi(step)).sqrt()])
            })
            .collect();
        assert!(losses[59] < 0.3 * losses[0], "{losses:?}");
        let mut after = weights.clone();
        alone.put_back(&mut after);
        let changed: Vec<usize> = (0..weights.len()).filter(|&i| after[i] != weights[i]).collect();
        assert!(changed[0] >= shape.q(1) && *changed.last().unwrap() < shape.offsets());
        assert!(!changed.iter().any(|&i| (shape.gains()..shape.gains() + 2).contains(&i)));
        Ok(())
    }
}
