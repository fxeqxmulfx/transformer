//! The last block of a network trained alone on the processor, in FP32: the rows and the blocks before it are held, so that their
//! states are worked out once for the whole table. The batches and AdamW's scalars are those of the runs on the card.

use super::network::{Change, Network, Pairs, product, softmax};
use crate::Result;
use crate::data::{Row, mix64};
use crate::model::{Activation, P, QK_EPS, ROW_EPS, Shape};

/// The examples worked out at a time, whose states the first cache holds.
const USES: usize = 32;
/// The six matrices of a block: Q, K, V, Out, Up, Down.
const MATRICES: usize = 6;

/// What of the state at `c` before the block is kept. In the mean over `b` it is a function of `x`, one of `c` and the rest, `i(x, c)`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Front {
    Whole,
    /// `i(x, c)` taken away.
    Additive,
    /// `i` of a pair drawn at random for each triple in its place, by the seed.
    Dealt(u64),
    /// The `i` of another network added to its own, that of the same pair or, dealt by the seed, of one drawn at random for each triple.
    WithTable,
    WithDealt(u64),
}

impl Front {
    pub fn named(name: &str, seed: u64) -> Result<Self> {
        match name {
            "whole" => Ok(Front::Whole),
            "additive" => Ok(Front::Additive),
            "dealt" => Ok(Front::Dealt(seed)),
            "with-table" => Ok(Front::WithTable),
            "with-dealt" => Ok(Front::WithDealt(seed)),
            other => Err(format!("no front {other}: whole, additive, dealt, with-table or with-dealt").into()),
        }
    }

    /// Changes the states at `c`, by `x`, `b` and `c`, their own `i` being `rest`, and that of the other network `table`.
    fn apply(self, states: &mut [f32], width: usize, rest: &[f64], table: &[f64]) {
        let own = matches!(self, Front::Additive | Front::Dealt(_));
        let (added, seed) = match self {
            Front::Whole | Front::Additive => (None, None),
            Front::Dealt(seed) => (Some(rest), Some(seed)),
            Front::WithTable => (Some(table), None),
            Front::WithDealt(seed) => (Some(table), Some(seed)),
        };
        for i in (0..P * P * P).filter(|i| i / P % P != 0) {
            let pair = i / (P * P) * P + i % P;
            let state = &mut states[i * width..(i + 1) * width];
            if own {
                state.iter_mut().zip(&rest[pair * width..]).for_each(|(s, r)| *s -= *r as f32);
            }
            if let Some(added) = added {
                let pair = seed.map_or(pair, |seed| dealt_pair(seed, i));
                state.iter_mut().zip(&added[pair * width..]).for_each(|(s, r)| *s += *r as f32);
            }
        }
    }
}

/// The pair `(x, c)` that the seed deals to the triple `i`, by `x`, `b` and `c`.
pub fn dealt_pair(seed: u64, i: usize) -> usize {
    (mix64(seed ^ mix64(i as u64)) % (P * P) as u64) as usize
}

/// `i(x, c)` of the states at `c`, by `x`, `b` and `c`: their mean over `b` without its functions of `x` and of `c`; and its variance
/// and the whole mean's.
fn rest_of(states: &[f32], width: usize) -> (Vec<f64>, [f64; 2]) {
    let at = |x: usize, b: usize, c: usize| ((x * P + b) * P + c) * width;
    let mut rest = vec![0f64; P * P * width];
    for (x, all) in rest.chunks_exact_mut(P * width).enumerate() {
        for b in 1..P {
            all.iter_mut().zip(&states[at(x, b, 0)..]).for_each(|(sum, value)| *sum += f64::from(*value));
        }
        all.iter_mut().for_each(|sum| *sum /= (P - 1) as f64);
    }
    interaction(rest, width)
}

/// A table by `x`, `c` and channel without its functions of `x` and of `c`; and the variance of what is left and the whole table's.
pub fn interaction(mut rest: Vec<f64>, width: usize) -> (Vec<f64>, [f64; 2]) {
    let (mut whole, mut own) = (0.0, 0.0);
    for v in 0..width {
        let value = |x: usize, c: usize| (x * P + c) * width + v;
        let mean = |of: &dyn Fn(usize) -> usize| (0..P).map(|i| rest[of(i)]).sum::<f64>() / P as f64;
        let of_x: Vec<f64> = (0..P).map(|x| mean(&|c| value(x, c))).collect();
        let of_c: Vec<f64> = (0..P).map(|c| mean(&|x| value(x, c))).collect();
        let all = of_x.iter().sum::<f64>() / P as f64;
        for x in 0..P {
            for c in 0..P {
                let part = &mut rest[value(x, c)];
                whole += (*part - all).powi(2);
                *part -= of_x[x] + of_c[c] - all;
                own += part.powi(2);
            }
        }
    }
    (rest, [own, whole])
}

/// The states before block `last`: at `b` by `x` and `b`, and at `c` by `x`, `b` and `c`.
fn states_before(network: &Network, last: usize, threads: usize) -> (Vec<f32>, Vec<f32>) {
    let width = network.shape.width;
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
    (at_b.concat(), at_c.concat())
}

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

/// Each input times `matrix`, input by output, four rows of the matrix at a time for all inputs.
#[target_feature(enable = "avx2,fma")]
fn products_of_lanes(matrix: &[f32], inputs: &[f32], width: usize, outs: &mut [f32], outputs: usize) {
    outs.fill(0.0);
    for (four, rows) in matrix.chunks(4 * outputs).enumerate() {
        for (input, out) in inputs.chunks_exact(width).zip(outs.chunks_exact_mut(outputs)) {
            let some = &input[4 * four..];
            if rows.len() < 4 * outputs {
                for (one, row) in some.iter().zip(rows.chunks_exact(outputs)) {
                    out.iter_mut().zip(row).for_each(|(o, a)| *o = one.mul_add(*a, *o));
                }
                continue;
            }
            let (first, rest) = rows.split_at(outputs);
            let (second, rest) = rest.split_at(outputs);
            let (third, fourth) = rest.split_at(outputs);
            for ((((o, a), b), c), d) in out.iter_mut().zip(first).zip(second).zip(third).zip(fourth) {
                *o = some[3].mul_add(*d, some[2].mul_add(*c, some[1].mul_add(*b, some[0].mul_add(*a, *o))));
            }
        }
    }
}

/// Each of the `inputs`, rows of `width`, times `matrix`, input by output.
fn products(matrix: &[f32], inputs: &[f32], width: usize, outs: &mut [f32], outputs: usize) {
    assert!(matrix.len() == width * outputs && inputs.len() / width == outs.len() / outputs);
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: the processor has both sets of instructions.
        return unsafe { products_of_lanes(matrix, inputs, width, outs, outputs) };
    }
    inputs.chunks_exact(width).zip(outs.chunks_exact_mut(outputs)).for_each(|(input, out)| product(matrix, input, out));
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
    (0..columns).flat_map(|column| (0..rows).map(move |row| matrix[row * columns + column])).collect()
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
    sizes: Vec<f32>,
    values: Vec<f32>,
}

impl Alone {
    /// The last block of `weights` on the states that the blocks before it give, changed as `front` says, by the network of the weights
    /// `other`, whose table is scaled to hold the share of the variance beside it, or left as it is by a share of 0.
    pub fn new(
        weights: &[f32],
        shape: Shape,
        threads: usize,
        front: Front,
        other: Option<(&[f32], f64)>,
    ) -> Result<Self> {
        if shape.activation != Activation::Silu {
            return Err("the processor trains blocks of SiLU alone".into());
        }
        let Shape { width, heads, ffn, layers, .. } = shape;
        let last = layers - 1;
        let network_of =
            |weights: &[f32]| Network::new(&weights.iter().map(|&value| f64::from(value)).collect::<Vec<f64>>(), shape);
        let network = network_of(weights);
        let (at_b, mut at_c) = states_before(&network, last, threads);
        let (rest, [own, whole]) = rest_of(&at_c, width);
        let table = other.map(|(weights, share)| {
            let (mut table, [size, _]) = rest_of(&states_before(&network_of(weights), last, threads).1, width);
            let factor = if share > 0.0 { (share / (1.0 - share) * (whole - own) / size).sqrt() } else { 1.0 };
            table.iter_mut().for_each(|value| *value *= factor);
            table
        });
        if matches!(front, Front::WithTable | Front::WithDealt(_)) && table.is_none() {
            return Err("a front with a table needs the network it is of".into());
        }
        front.apply(&mut at_c, width, &rest, table.as_deref().unwrap_or(&[]));
        let (_, [now, of]) = rest_of(&at_c, width);
        println!(
            "# the front at c, {front:?}: {:.1}% of its variance over (x, c) was neither of x nor of c, now {:.1}%",
            100.0 * own / whole,
            100.0 * now / of
        );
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
            states: [network.states_a[last].clone(), at_b, at_c],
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
        let (mut keys, mut values) = (vec![0f32; P * width], vec![0f32; P * width]);
        let sizes = self.heads_of(&ahead[1], &self.states[0], 0, &mut keys);
        products(&ahead[2], &self.states[0], width, &mut values, width);
        Forms { ahead, back, keys, sizes, values }
    }

    /// The heads of each state times `matrix`, each head normed and turned to position `t`, and the sizes they are divided by.
    fn heads_of(&self, matrix: &[f32], states: &[f32], t: usize, out: &mut [f32]) -> Vec<f32> {
        products(matrix, states, self.shape.width, out, self.shape.width);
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
        let heads = self.shape.heads;
        let mut work = Work {
            uses: Default::default(),
            at_a: [vec![0.0; P * self.shape.width], vec![0.0; P * self.shape.width]],
            gains: vec![0.0; heads],
            loss: 0.0,
            right: 0,
        };
        for rows in rows.chunks(USES) {
            self.some(forms, rows, count, learns, &mut work);
        }
        work
    }

    /// Up to `USES` rows of `work`, each matrix read once for all of them.
    fn some(&self, forms: &Forms, rows: &[Row], count: usize, learns: bool, work: &mut Work) {
        let Shape { width, heads, ffn, .. } = self.shape;
        let (head, gamma) = (self.shape.head(), self.network.gamma);
        let late = self.shape.ssmax()[2] as f32;
        let gains = &self.weights[self.weights.len() - heads..];
        let part = |i: usize| i * width..(i + 1) * width;
        let wide = || vec![0f32; rows.len() * width];
        let (mut at_b, mut at_c) = (wide(), wide());
        for (n, &[a, b, c, _]) in rows.iter().enumerate() {
            let [a, b, c] = [a, b, c].map(|value| value as usize);
            let pair = self.quotients[a * P + b] * P + b;
            at_b[part(n)].copy_from_slice(&self.states[1][part(pair)]);
            at_c[part(n)].copy_from_slice(&self.states[2][part(pair * P + c)]);
        }
        // The attention: the keys and the values at `a`, `b` and `c`.
        let (mut query, mut keys, mut values) = (wide(), [wide(), wide(), wide()], [wide(), wide(), wide()]);
        let query_sizes = self.heads_of(&forms.ahead[0], &at_c, 2, &mut query);
        let mut key_sizes = [Vec::new(), Vec::new(), Vec::new()];
        for (n, row) in rows.iter().enumerate() {
            let a = row[0] as usize;
            keys[0][part(n)].copy_from_slice(&forms.keys[part(a)]);
            values[0][part(n)].copy_from_slice(&forms.values[part(a)]);
            key_sizes[0].extend_from_slice(&forms.sizes[a * heads..(a + 1) * heads]);
        }
        for (t, state) in [(1, &at_b), (2, &at_c)] {
            key_sizes[t] = self.heads_of(&forms.ahead[1], state, t, &mut keys[t]);
            products(&forms.ahead[2], state, width, &mut values[t], width);
        }
        let mut weights = vec![[0f32; 3]; rows.len() * heads];
        let mut mixed = wide();
        for (h, weights) in weights.iter_mut().enumerate() {
            let part = h * head..(h + 1) * head;
            *weights = [0, 1, 2].map(|t| late * gains[h % heads] * dot(&query[part.clone()], &keys[t][part.clone()]));
            softmax(weights);
            for i in part {
                mixed[i] = weights[0] * values[0][i] + weights[1] * values[1][i] + weights[2] * values[2][i];
            }
        }
        let mut first = wide();
        products(&forms.ahead[3], &mixed, width, &mut first, width);
        let first_sizes: Vec<f32> = first.chunks_exact_mut(width).map(|row| normed(row, ROW_EPS)).collect();
        let middle: Vec<f32> = at_c.iter().zip(&first).map(|(state, value)| state + gamma * value).collect();
        // The feed-forward.
        let mut inputs = vec![0f32; rows.len() * ffn];
        products(&forms.ahead[4], &middle, width, &mut inputs, ffn);
        let acts: Vec<f32> = inputs.iter().map(|input| input / (1.0 + (-input).exp())).collect();
        let mut second = wide();
        products(&forms.ahead[5], &acts, ffn, &mut second, width);
        let second_sizes: Vec<f32> = second.chunks_exact_mut(width).map(|row| normed(row, ROW_EPS)).collect();
        let last: Vec<f32> = middle.iter().zip(&second).map(|(state, value)| state + gamma * value).collect();
        let mut scores = vec![0f32; rows.len() * P];
        products(&self.columns, &last, width, &mut scores, P);
        for (scores, row) in scores.chunks_exact_mut(P).zip(rows) {
            let answer = row[3] as usize;
            let best = (0..P).max_by(|&i, &j| scores[i].total_cmp(&scores[j])).unwrap_or(0);
            work.right += usize::from(best == answer);
            softmax(scores);
            work.loss -= f64::from(scores[answer].max(f32::MIN_POSITIVE)).ln();
            scores[answer] -= 1.0;
            scores.iter_mut().for_each(|value| *value /= count as f32);
        }
        if !learns {
            return;
        }
        // Back through the feed-forward.
        let mut at_state = wide();
        products(&self.rows, &scores, P, &mut at_state, width);
        let mut cotangent: Vec<f32> = at_state.iter().map(|value| gamma * value).collect();
        for (n, size) in second_sizes.iter().enumerate() {
            back_through_norm(&second[part(n)], *size, &mut cotangent[part(n)]);
        }
        work.uses[5].push(&acts, &cotangent);
        let mut at_inputs = vec![0f32; rows.len() * ffn];
        products(&forms.back[5], &cotangent, width, &mut at_inputs, ffn);
        for (value, input) in at_inputs.iter_mut().zip(&inputs) {
            let open = 1.0 / (1.0 + (-input).exp());
            *value *= open * (1.0 + input * (1.0 - open));
        }
        work.uses[4].push(&middle, &at_inputs);
        let mut back = wide();
        products(&forms.back[4], &at_inputs, ffn, &mut back, width);
        // Back through the attention.
        cotangent.iter_mut().zip(at_state.iter().zip(&back)).for_each(|(c, (s, b))| *c = gamma * (s + b));
        for (n, size) in first_sizes.iter().enumerate() {
            back_through_norm(&first[part(n)], *size, &mut cotangent[part(n)]);
        }
        work.uses[3].push(&mixed, &cotangent);
        products(&forms.back[3], &cotangent, width, &mut back, width);
        let (mut at_query, mut at_keys, mut at_values) = (wide(), [wide(), wide(), wide()], [wide(), wide(), wide()]);
        for (h, weights) in weights.iter().enumerate() {
            let part = h * head..(h + 1) * head;
            let gives = [0, 1, 2].map(|t| dot(&values[t][part.clone()], &back[part.clone()]));
            let mean: f32 = gives.iter().zip(weights).map(|(give, weight)| give * weight).sum();
            for t in 0..3 {
                let at_score = weights[t] * (gives[t] - mean);
                work.gains[h % heads] += late * at_score * dot(&query[part.clone()], &keys[t][part.clone()]);
                let scaled = late * gains[h % heads] * at_score;
                for i in part.clone() {
                    at_query[i] += scaled * keys[t][i];
                    at_keys[t][i] = scaled * query[i];
                    at_values[t][i] = weights[t] * back[i];
                }
            }
        }
        self.back_through_heads(&query, &query_sizes, 2, &mut at_query);
        work.uses[0].push(&at_c, &at_query);
        for t in 0..3 {
            self.back_through_heads(&keys[t], &key_sizes[t], t, &mut at_keys[t]);
        }
        for (t, state) in [(1, &at_b), (2, &at_c)] {
            work.uses[1].push(state, &at_keys[t]);
            work.uses[2].push(state, &at_values[t]);
        }
        for (n, row) in rows.iter().enumerate() {
            let a = row[0] as usize;
            for (sums, own) in work.at_a.iter_mut().zip([&at_keys[0], &at_values[0]]) {
                sums[part(a)].iter_mut().zip(&own[part(n)]).for_each(|(sum, value)| *sum += value);
            }
        }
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
        let alone = Alone::new(&weights, shape, 3, Front::Whole, None)?;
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

    /// A front taken to be additive is a function of `x` plus one of `c` in the mean over `b`, and a dealt one keeps the size of the rest.
    #[test]
    fn fronts_are_changed_as_named() {
        let width = 3;
        let mut random = crate::data::Random(8);
        let [of_x, of_c, rest] = [P, P, P * P].map(|count| random.normals(count * width, 1.0));
        let states: Vec<f32> = (0..P * P * P * width)
            .map(|i| {
                let (triple, v) = (i / width, i % width);
                let (x, c) = (triple / (P * P), triple % P);
                of_x[x * width + v] + of_c[c * width + v] + rest[(x * P + c) * width + v]
            })
            .collect();
        let share_of = |states: &[f32]| {
            let (_, [own, whole]) = rest_of(states, width);
            own / whole
        };
        let (own, share) = (rest_of(&states, width).0, share_of(&states));
        assert!((share - 1.0 / 3.0).abs() < 0.05);
        let after = |front: Front| {
            let mut changed = states.clone();
            front.apply(&mut changed, width, &own, &own);
            ((), share_of(&changed), changed)
        };
        assert!(after(Front::Whole).2 == states);
        // Twice the rest: four times its variance.
        assert!((after(Front::WithTable).1 - 4.0 / 6.0).abs() < 0.05);
        assert!((after(Front::WithDealt(5)).1 - share).abs() < 0.02);
        assert!(after(Front::Additive).1 < 1e-9);
        let (_, left, dealt) = after(Front::Dealt(3));
        assert!(left < 0.01, "{left}");
        let size = |states: &[f32]| {
            let rows = states.iter().enumerate().filter(|(i, _)| i / width / P % P != 0);
            rows.map(|(_, value)| f64::from(*value).powi(2)).sum::<f64>()
        };
        assert!((size(&dealt) / size(&states) - 1.0).abs() < 0.05);
    }

    /// Training the block alone brings the loss down, and only its own weights change.
    #[test]
    fn a_block_alone_learns() -> Result<()> {
        let shape = Shape::new(32, 2, 48, 2);
        let weights = initial(6, shape);
        let rows: Vec<Row> = Split::new(1).train[..64].to_vec();
        let mut alone = Alone::new(&weights, shape, 2, Front::Whole, None)?;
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
