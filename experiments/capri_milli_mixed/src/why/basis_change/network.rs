//! A forward pass in FP32 on the processor that reads the answer's position for all 97 values of `c` at once and can
//! change one part of the network at a time.

use crate::analysis::index;
use crate::data::{Divide, mix64};
use crate::model::{P, POSITIONS, QK_EPS, ROW_EPS, Shape};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// The weights of a block, each matrix input by output.
struct Block {
    query: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    out: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
    /// The factor of the scores of each head, of the positions `b` and `c`.
    scale: [Vec<f32>; 2],
}

pub struct Network {
    pub shape: Shape,
    pub gamma: f32,
    /// The normalized rows of the 97 numbers.
    pub rows: Vec<f32>,
    blocks: Vec<Block>,
    /// The cosine and the sine of each band at each position.
    pub turns: Vec<(Vec<f32>, Vec<f32>)>,
    /// The state at `a` before each block, by `a`.
    pub states_a: Vec<Vec<f32>>,
    /// The keys and the values of each block at `a`, by `a`.
    first: Vec<(Vec<f32>, Vec<f32>)>,
}

/// What the units of a feed-forward give for their inputs, in place of SiLU: `a + b n + c n²` of the input `n`.
pub type Curve = Vec<[f32; 3]>;

/// Attention weights of `c` in place of the softmax's.
#[derive(Clone)]
pub enum Softmax {
    /// The same for every triple, heads by source.
    Held(Vec<f32>),
    /// Of another triple of the pool, drawn by the seed.
    Dealt(Arc<Vec<f32>>, u64),
    /// By `x` and `c`, heads by source.
    Told(Arc<Vec<f32>>),
}

/// The changes made in one pass. States are counted from 0, the table's row, by the writes behind them; writes from
/// 0, the first attention.
#[derive(Clone, Default)]
pub struct Change {
    /// Added to state `i` at `b`, by `x`.
    pub shift_b: Vec<(usize, Vec<f32>)>,
    /// Added to state `i` at `c`, by `x` and `c`.
    pub shift_c: Vec<(usize, Vec<f32>)>,
    /// The attention weights of block `l` at `c`.
    pub softmax: Vec<(usize, Softmax)>,
    /// The attention weights of block `l` at `b`, heads by the sources `a` and `b`.
    pub softmax_b: Vec<(usize, Vec<f32>)>,
    /// The values that `c` reads in block `l` in place of those of `b`, the same for all, and of `c`, by `c`.
    pub values: Vec<(usize, [Vec<f32>; 2])>,
    /// The root mean square that write `i` at `c` is divided by.
    pub size: Vec<(usize, f32)>,
    /// The curves of the units of block `l` at `b`, and at `c`.
    pub curve_b: Vec<(usize, Curve)>,
    pub curve_c: Vec<(usize, Curve)>,
    /// Errors added to the units of block `l`, those of another row of the pool, drawn by the seed.
    pub errors_b: Vec<(usize, Arc<Vec<f32>>, u64)>,
    pub errors_c: Vec<(usize, Arc<Vec<f32>>, u64)>,
    /// Two units of block `l` that write each other's columns of Down, at `c` or at `b`: the first times the factor on the second's,
    /// the second over it on the first's.
    pub exchange: Vec<(usize, bool, [usize; 2], f32)>,
    /// The units' inputs of block `l` at `c`, by `x` and `c`.
    pub input: Vec<(usize, Vec<f32>)>,
    /// What the units of block `l`, at `c` or at `b`, give whatever they read; NaN leaves a unit alone.
    pub fixed: Vec<(usize, bool, Vec<f32>)>,
}

/// What a pass leaves of one pair `(a, b)` and all 97 values of `c`.
pub struct Run {
    pub x: usize,
    pub a: usize,
    pub b: usize,
    /// The states at `b`, and the inputs and the outputs of each block's units there.
    pub states_b: Vec<Vec<f32>>,
    pub inputs_b: Vec<Vec<f32>>,
    pub acts_b: Vec<Vec<f32>>,
    /// The attention weights of each block at `b`, heads by the sources `a` and `b`.
    pub weights_b: Vec<Vec<f32>>,
    /// The states at `c`, `97 × width` each.
    pub states: Vec<Vec<f32>>,
    /// The attention weights of each block at `c`, `97 × heads × 3`.
    pub weights: Vec<Vec<f32>>,
    /// The root mean square of each write at `c` before it is normed.
    pub sizes: Vec<Vec<f32>>,
    pub inputs: Vec<Vec<f32>>,
    pub acts: Vec<Vec<f32>>,
    /// `97 × 97`, `c` by candidate.
    pub scores: Vec<f32>,
}

impl Run {
    fn new(shape: Shape) -> Self {
        let Shape { width, ffn, layers, heads, .. } = shape;
        let many = |count: usize, length: usize| vec![vec![0f32; length]; count];
        Run {
            x: 0,
            a: 0,
            b: 0,
            states_b: many(2 * layers + 1, width),
            inputs_b: many(layers, ffn),
            acts_b: many(layers, ffn),
            weights_b: many(layers, heads * 2),
            states: many(2 * layers + 1, P * width),
            weights: many(layers, P * heads * POSITIONS),
            sizes: many(2 * layers, P),
            inputs: many(layers, P * ffn),
            acts: many(layers, P * ffn),
            scores: vec![0.0; P * P],
        }
    }
}

fn transposed(matrix: &[f64], outputs: usize, inputs: usize) -> Vec<f32> {
    (0..inputs * outputs).map(|i| matrix[i % outputs * inputs + i / outputs] as f32).collect()
}

/// `out = input · matrix`, the matrix input by output, by fused steps of eight lanes.
#[target_feature(enable = "avx2,fma")]
fn product_of_lanes(matrix: &[f32], input: &[f32], out: &mut [f32]) {
    out.fill(0.0);
    let outputs = out.len();
    let fours = input.len() / 4;
    for (some, rows) in input.chunks_exact(4).zip(matrix.chunks_exact(4 * outputs)) {
        let (first, rest) = rows.split_at(outputs);
        let (second, rest) = rest.split_at(outputs);
        let (third, fourth) = rest.split_at(outputs);
        for ((((o, a), b), c), d) in out.iter_mut().zip(first).zip(second).zip(third).zip(fourth) {
            *o = some[3].mul_add(*d, some[2].mul_add(*c, some[1].mul_add(*b, some[0].mul_add(*a, *o))));
        }
    }
    for (one, row) in input[4 * fours..].iter().zip(matrix[4 * fours * outputs..].chunks_exact(outputs)) {
        out.iter_mut().zip(row).for_each(|(o, a)| *o = one.mul_add(*a, *o));
    }
}

/// `out = input · matrix`, the matrix input by output.
pub fn product(matrix: &[f32], input: &[f32], out: &mut [f32]) {
    assert_eq!(matrix.len(), input.len() * out.len());
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: the processor has both sets of instructions.
        return unsafe { product_of_lanes(matrix, input, out) };
    }
    out.fill(0.0);
    for (one, row) in input.iter().zip(matrix.chunks_exact(out.len())) {
        out.iter_mut().zip(row).for_each(|(o, a)| *o += one * a);
    }
}

fn mean_square(row: &[f32]) -> f32 {
    row.iter().map(|value| value * value).sum::<f32>() / row.len() as f32
}

/// The softmax of `scores` in place.
pub fn softmax(scores: &mut [f32]) {
    let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    scores.iter_mut().for_each(|score| *score = (*score - top).exp());
    let total: f32 = scores.iter().sum();
    scores.iter_mut().for_each(|score| *score /= total);
}

fn of<T>(changes: &[(usize, T)], at: usize) -> Option<&T> {
    changes.iter().find(|change| change.0 == at).map(|change| &change.1)
}

fn exchanged(changes: &[(usize, bool, [usize; 2], f32)], l: usize, at_c: bool, acts: &mut [f32]) {
    for (_, _, [first, second], factor) in changes.iter().filter(|change| (change.0, change.1) == (l, at_c)) {
        (acts[*first], acts[*second]) = (acts[*second] / factor, acts[*first] * factor);
    }
}

fn fixed(changes: &[(usize, bool, Vec<f32>)], l: usize, at_c: bool, acts: &mut [f32]) {
    for (_, _, fixed) in changes.iter().filter(|change| (change.0, change.1) == (l, at_c)) {
        acts.iter_mut().zip(fixed).filter(|(_, fixed)| !fixed.is_nan()).for_each(|(act, fixed)| *act = *fixed);
    }
}

/// The pairs `(x, b)` that a pass reads, by `x`.
pub struct Pairs(pub Vec<Vec<usize>>);

impl Pairs {
    pub fn all() -> Self {
        Pairs(vec![(1..P).collect(); P])
    }

    /// `count` values of `b` for each `x`, drawn without replacement.
    pub fn drawn(count: usize, seed: u64) -> Self {
        let mut random = crate::data::Random(seed ^ 0x62617369735f6368);
        let draw = |_| {
            let mut all: Vec<usize> = (1..P).collect();
            random.shuffle(&mut all);
            all.truncate(count);
            all
        };
        Pairs((0..P).map(draw).collect())
    }

    pub fn count(&self) -> usize {
        self.0.iter().map(Vec::len).sum()
    }
}

impl Network {
    pub fn new(weights: &[f64], shape: Shape) -> Self {
        let Shape { width, heads, ffn, layers, .. } = shape;
        let square = |at: usize| transposed(&weights[at..at + width * width], width, width);
        let position_factor = shape.ssmax();
        let blocks: Vec<Block> = (0..layers)
            .map(|l| Block {
                query: square(shape.q(l)),
                key: square(shape.k(l)),
                value: square(shape.v(l)),
                out: square(shape.out(l)),
                up: transposed(&weights[shape.up(l)..shape.up(l) + ffn * width], ffn, width),
                down: transposed(&weights[shape.down(l)..shape.down(l) + width * ffn], width, ffn),
                scale: [1, 2].map(|t| {
                    (0..heads).map(|h| (weights[shape.gains() + l * heads + h] * position_factor[t]) as f32).collect()
                }),
            })
            .collect();
        let offsets = &weights[shape.offsets()..];
        let frequency: Vec<f64> = shape.base().iter().zip(offsets).map(|(base, offset)| base * offset.exp()).collect();
        let turns = (0..POSITIONS)
            .map(|t| {
                let angles = frequency.iter().map(|f| t as f64 * f);
                (angles.clone().map(|a| a.cos() as f32).collect(), angles.map(|a| a.sin() as f32).collect())
            })
            .collect();
        let rows = crate::model::rows(weights, shape).into_iter().flatten().map(|value| value as f32).collect();
        let mut network = Network {
            shape,
            gamma: shape.gamma() as f32,
            rows,
            blocks,
            turns,
            states_a: Vec::new(),
            first: Vec::new(),
        };
        (network.first, network.states_a) = network.first_position();
        network
    }

    /// The matrix of Up, of Down and of V of block `l`, input by output.
    pub fn up(&self, l: usize) -> &[f32] {
        &self.blocks[l].up
    }

    pub fn down(&self, l: usize) -> &[f32] {
        &self.blocks[l].down
    }

    pub fn value(&self, l: usize) -> &[f32] {
        &self.blocks[l].value
    }

    /// The projection of `state` whose heads are each normed and turned to position `t`.
    fn headed(&self, matrix: &[f32], state: &[f32], t: usize, out: &mut [f32]) {
        product(matrix, state, out);
        let bands = self.shape.bands();
        let (cos, sin) = &self.turns[t];
        for head in out.chunks_exact_mut(self.shape.head()) {
            let size = (mean_square(head) + QK_EPS as f32).sqrt().recip();
            let (low, high) = head.split_at_mut(bands);
            for (((low, high), cos), sin) in low.iter_mut().zip(high).zip(cos).zip(sin) {
                let (l, h) = (*low * size, *high * size);
                (*low, *high) = (l * cos - h * sin, h * cos + l * sin);
            }
        }
    }

    /// Adds `γ · RMSNorm(row · matrix)` to `state`, normed by `held` if given, and returns the root mean square.
    fn write(&self, matrix: &[f32], row: &[f32], state: &mut [f32], held: Option<f32>, spare: &mut [f32]) -> f32 {
        product(matrix, row, spare);
        let size = (mean_square(spare) + ROW_EPS as f32).sqrt();
        let factor = self.gamma / held.unwrap_or(size);
        state.iter_mut().zip(spare).for_each(|(state, value)| *state += factor * *value);
        size
    }

    fn activation(&self, input: f32) -> f32 {
        self.shape.activation.of(f64::from(input)) as f32
    }

    /// Runs the position of `a`, which sees itself alone, and keeps its keys and values and its states before the blocks.
    #[allow(clippy::type_complexity)]
    fn first_position(&self) -> (Vec<(Vec<f32>, Vec<f32>)>, Vec<Vec<f32>>) {
        let Shape { width, ffn, layers, .. } = self.shape;
        let mut kept = vec![(vec![0f32; P * width], vec![0f32; P * width]); layers];
        let mut states = vec![vec![0f32; P * width]; layers];
        let (mut spare, mut input) = (vec![0f32; width], vec![0f32; ffn]);
        for a in 0..P {
            let mut state = self.rows[a * width..(a + 1) * width].to_vec();
            for (l, block) in self.blocks.iter().enumerate() {
                let part = a * width..(a + 1) * width;
                states[l][part.clone()].copy_from_slice(&state);
                self.headed(&block.key, &state, 0, &mut kept[l].0[part.clone()]);
                product(&block.value, &state, &mut kept[l].1[part.clone()]);
                let mixed = kept[l].1[part].to_vec();
                self.write(&block.out, &mixed, &mut state, None, &mut spare);
                product(&block.up, &state, &mut input);
                input.iter_mut().for_each(|value| *value = self.activation(*value));
                self.write(&block.down, &input, &mut state, None, &mut spare);
            }
        }
        (kept, states)
    }

    /// Runs the pair `(x · b, b)` with every `c`.
    fn pass(&self, change: &Change, x: usize, b: usize, run: &mut Run) {
        let Shape { width, heads, ffn, layers, .. } = self.shape;
        let head = self.shape.head();
        let a = x * b % P;
        (run.x, run.a, run.b) = (x, a, b);
        let mut spare = vec![0f32; width];
        let mut query = vec![0f32; width];
        let mut mixed = vec![0f32; width];
        let mut key = [vec![0f32; width], vec![0f32; width]];
        let mut value = [vec![0f32; width], vec![0f32; width]];
        let mut state = self.rows[b * width..(b + 1) * width].to_vec();
        let mut states: Vec<f32> = self.rows[..P * width].to_vec();
        let shifted = |i: usize, state: &mut [f32]| {
            if let Some(shift) = of(&change.shift_b, i) {
                state.iter_mut().zip(&shift[x * width..(x + 1) * width]).for_each(|(s, v)| *s += v);
            }
        };
        let shifted_all = |i: usize, states: &mut [f32]| {
            if let Some(shift) = of(&change.shift_c, i) {
                states.iter_mut().zip(&shift[x * P * width..(x + 1) * P * width]).for_each(|(s, v)| *s += v);
            }
        };
        shifted(0, &mut state);
        shifted_all(0, &mut states);
        run.states_b[0].copy_from_slice(&state);
        run.states[0].copy_from_slice(&states);
        for l in 0..layers {
            let block = &self.blocks[l];
            let (keys_a, values_a) =
                (&self.first[l].0[a * width..(a + 1) * width], &self.first[l].1[a * width..(a + 1) * width]);
            // Position b.
            self.headed(&block.key, &state, 1, &mut key[0]);
            product(&block.value, &state, &mut value[0]);
            self.headed(&block.query, &state, 1, &mut query);
            for h in 0..heads {
                let part = h * head..(h + 1) * head;
                let dot = |key: &[f32]| {
                    block.scale[0][h]
                        * query[part.clone()].iter().zip(&key[part.clone()]).map(|(q, k)| q * k).sum::<f32>()
                };
                let mut weight = [dot(keys_a), dot(&key[0])];
                softmax(&mut weight);
                if let Some(held) = of(&change.softmax_b, l) {
                    weight.copy_from_slice(&held[2 * h..2 * h + 2]);
                }
                run.weights_b[l][2 * h..2 * h + 2].copy_from_slice(&weight);
                for i in part.clone() {
                    mixed[i] = weight[0] * values_a[i] + weight[1] * value[0][i];
                }
            }
            self.write(&block.out, &mixed, &mut state, None, &mut spare);
            shifted(2 * l + 1, &mut state);
            run.states_b[2 * l + 1].copy_from_slice(&state);
            product(&block.up, &state, &mut run.inputs_b[l]);
            let (curve, errors) = (of(&change.curve_b, l), change.errors_b.iter().find(|change| change.0 == l));
            let error = errors.map(|(_, pool, seed)| other(pool, ffn, *seed, x * P + b));
            for u in 0..ffn {
                let n = run.inputs_b[l][u];
                let given =
                    curve.map_or_else(|| self.activation(n), |curve| curve[u][0] + n * (curve[u][1] + n * curve[u][2]));
                run.acts_b[l][u] = given + error.map_or(0.0, |error| error[u]);
            }
            fixed(&change.fixed, l, false, &mut run.acts_b[l]);
            exchanged(&change.exchange, l, false, &mut run.acts_b[l]);
            self.write(&block.down, &run.acts_b[l], &mut state, None, &mut spare);
            shifted(2 * l + 2, &mut state);
            run.states_b[2 * l + 2].copy_from_slice(&state);
            // Position c.
            let sizes = [of(&change.size, 2 * l).copied(), of(&change.size, 2 * l + 1).copied()];
            let (held, values) = (of(&change.softmax, l), of(&change.values, l));
            if let Some([at_b, _]) = values {
                value[0].copy_from_slice(at_b);
            }
            for c in 0..P {
                let state = &mut states[c * width..(c + 1) * width];
                self.headed(&block.key, state, 2, &mut key[1]);
                match values {
                    Some([_, at_c]) => value[1].copy_from_slice(&at_c[c * width..(c + 1) * width]),
                    None => product(&block.value, state, &mut value[1]),
                }
                self.headed(&block.query, state, 2, &mut query);
                let weights = &mut run.weights[l][c * heads * POSITIONS..(c + 1) * heads * POSITIONS];
                match held {
                    Some(Softmax::Held(held)) => weights.copy_from_slice(held),
                    Some(Softmax::Dealt(pool, seed)) => {
                        weights.copy_from_slice(other(pool, heads * POSITIONS, *seed, (x * P + b) * P + c))
                    }
                    Some(Softmax::Told(table)) => {
                        let row = heads * POSITIONS;
                        weights.copy_from_slice(&table[(x * P + c) * row..(x * P + c + 1) * row])
                    }
                    None => {
                        for (h, weight) in weights.chunks_exact_mut(POSITIONS).enumerate() {
                            let part = h * head..(h + 1) * head;
                            let dot = |key: &[f32]| {
                                block.scale[1][h]
                                    * query[part.clone()]
                                        .iter()
                                        .zip(&key[part.clone()])
                                        .map(|(q, k)| q * k)
                                        .sum::<f32>()
                            };
                            (weight[0], weight[1], weight[2]) = (dot(keys_a), dot(&key[0]), dot(&key[1]));
                            softmax(weight);
                        }
                    }
                }
                for (h, weight) in weights.chunks_exact(POSITIONS).enumerate() {
                    for i in h * head..(h + 1) * head {
                        mixed[i] = weight[0] * values_a[i] + weight[1] * value[0][i] + weight[2] * value[1][i];
                    }
                }
                run.sizes[2 * l][c] = self.write(&block.out, &mixed, state, sizes[0], &mut spare);
            }
            shifted_all(2 * l + 1, &mut states);
            run.states[2 * l + 1].copy_from_slice(&states);
            let (curve, errors) = (of(&change.curve_c, l), change.errors_c.iter().find(|change| change.0 == l));
            let table = of(&change.input, l);
            for c in 0..P {
                let state = &mut states[c * width..(c + 1) * width];
                let input = &mut run.inputs[l][c * ffn..(c + 1) * ffn];
                match table {
                    Some(table) => input.copy_from_slice(&table[(x * P + c) * ffn..(x * P + c + 1) * ffn]),
                    None => product(&block.up, state, input),
                }
                let error = errors.map(|(_, pool, seed)| other(pool, ffn, *seed, (x * P + b) * P + c));
                let acts = &mut run.acts[l][c * ffn..(c + 1) * ffn];
                for (u, (act, &n)) in acts.iter_mut().zip(&*input).enumerate() {
                    let given = curve
                        .map_or_else(|| self.activation(n), |curve| curve[u][0] + n * (curve[u][1] + n * curve[u][2]));
                    *act = given + error.map_or(0.0, |error| error[u]);
                }
                fixed(&change.fixed, l, true, acts);
                exchanged(&change.exchange, l, true, acts);
                run.sizes[2 * l + 1][c] = self.write(&block.down, acts, state, sizes[1], &mut spare);
            }
            shifted_all(2 * l + 2, &mut states);
            run.states[2 * l + 2].copy_from_slice(&states);
        }
        for (state, scores) in states.chunks_exact(width).zip(run.scores.chunks_exact_mut(P)) {
            for (score, row) in scores.iter_mut().zip(self.rows.chunks_exact(width)) {
                *score = row.iter().zip(state).map(|(r, s)| r * s).sum();
            }
        }
    }

    /// Runs the pairs with `change`, folding those of each `x` into a state of its own.
    pub fn fold<T: Send>(
        &self,
        threads: usize,
        pairs: &Pairs,
        change: &Change,
        make: impl Fn(usize) -> T + Sync,
        visit: impl Fn(&mut T, &Run) + Sync,
    ) -> Vec<T> {
        let next = AtomicUsize::new(0);
        let done: Mutex<Vec<Option<T>>> = Mutex::new((0..P).map(|_| None).collect());
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| {
                    let mut run = Run::new(self.shape);
                    loop {
                        let x = next.fetch_add(1, Ordering::Relaxed);
                        if x >= P {
                            break;
                        }
                        let mut state = make(x);
                        for &b in &pairs.0[x] {
                            self.pass(change, x, b, &mut run);
                            visit(&mut state, &run);
                        }
                        done.lock().unwrap()[x] = Some(state);
                    }
                });
            }
        });
        done.into_inner().unwrap().into_iter().map(|state| state.expect("every x ran")).collect()
    }
}

/// The row of `pool`, `length` long, that the seed deals to row `at`.
fn other(pool: &[f32], length: usize, seed: u64, at: usize) -> &[f32] {
    let row = (mix64(seed ^ mix64(at as u64)) % (pool.len() / length) as u64) as usize;
    &pool[row * length..(row + 1) * length]
}

/// Of each triple its part of the table: 0 seen in training, 1 held out, 2 of a hidden pair.
pub struct Parts(Vec<u8>);

impl Parts {
    pub fn new(seed: u64, hide: usize) -> Self {
        let data = Divide::hiding(seed, hide);
        let mut part = vec![0u8; P * (P - 1) * P];
        for (rows, of) in [(&data.held, 1), (&data.hidden, 2)] {
            rows.iter().for_each(|row| part[index(row[0] as usize, row[1] as usize, row[2] as usize)] = of);
        }
        Parts(part)
    }

    pub fn of(&self, a: usize, b: usize, c: usize) -> usize {
        self.0[index(a, b, c)] as usize
    }
}

/// What a changed network answers.
#[derive(Clone, Copy, Debug, Default)]
pub struct Outcome {
    /// The share right of the seen, the held-out and the hidden triples, and of all.
    pub right: [f64; 3],
    pub all: f64,
    /// The mean lead of the right answer over the best other.
    pub lead: f64,
}

/// Runs the pairs with `change` and counts the right answers; and the mean inputs of the last units by `x`, `97 × ffn`.
pub fn tally(network: &Network, threads: usize, pairs: &Pairs, change: &Change, parts: &Parts) -> (Outcome, Vec<f32>) {
    let (ffn, last) = (network.shape.ffn, network.shape.layers - 1);
    struct Tally {
        inputs: Vec<f64>,
        right: [f64; 3],
        count: [f64; 3],
        lead: f64,
    }
    let make = |_| Tally { inputs: vec![0.0; ffn], right: [0.0; 3], count: [0.0; 3], lead: 0.0 };
    let visit = |tally: &mut Tally, run: &Run| {
        for inputs in run.inputs[last].chunks_exact(ffn) {
            tally.inputs.iter_mut().zip(inputs).for_each(|(sum, n)| *sum += f64::from(*n));
        }
        for (c, scores) in run.scores.chunks_exact(P).enumerate() {
            let answer = (run.x + c) % P;
            let best = scores
                .iter()
                .enumerate()
                .filter(|(q, _)| *q != answer)
                .map(|(_, score)| *score)
                .fold(f32::NEG_INFINITY, f32::max);
            let part = parts.of(run.a, run.b, c);
            tally.count[part] += 1.0;
            tally.right[part] += f64::from(scores[answer] > best);
            tally.lead += f64::from(scores[answer] - best);
        }
    };
    let tallies = network.fold(threads, pairs, change, make, visit);
    let sum = |f: &dyn Fn(&Tally) -> f64| tallies.iter().map(f).sum::<f64>();
    let count: f64 = sum(&|t| t.count.iter().sum());
    let inputs = tallies
        .iter()
        .zip(&pairs.0)
        .flat_map(|(t, of)| t.inputs.iter().map(move |sum| (sum / (of.len() * P) as f64) as f32))
        .collect();
    let outcome = Outcome {
        right: [0, 1, 2].map(|i| sum(&|t| t.right[i]) / sum(&|t| t.count[i]).max(1.0)),
        all: sum(&|t| t.right.iter().sum()) / count,
        lead: sum(&|t| t.lead) / count,
    };
    (outcome, inputs)
}

/// The `x` of a pair.
#[cfg(test)]
pub fn quotient(a: usize, b: usize) -> usize {
    a * crate::data::inverses()[b] as usize % P
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::trace;

    fn network(seed: u32) -> (Vec<f64>, Shape, Network) {
        let shape = Shape::new(16, 2, 24, 3);
        let weights: Vec<f64> = crate::data::initial(seed, shape).into_iter().map(|w| 3.0 * f64::from(w)).collect();
        let network = Network::new(&weights, shape);
        (weights, shape, network)
    }

    /// Every state at `b` and `c` and the scores are those of the binary64 model.
    #[test]
    fn the_pass_is_the_models() {
        let (weights, shape, network) = network(5);
        let pairs = Pairs::drawn(1, 3);
        let rows = crate::model::rows(&weights, shape);
        let worst = network.fold(
            4,
            &pairs,
            &Change::default(),
            |_| 0f64,
            |worst, run| {
                assert_eq!(quotient(run.a, run.b), run.x);
                for c in (run.x % 7..P).step_by(19) {
                    let exact = trace(&weights, shape, &[run.a as u32, run.b as u32, c as u32]);
                    for (i, states) in exact.states.iter().enumerate() {
                        for j in 0..shape.width {
                            *worst = worst.max((states[1][j] - f64::from(run.states_b[i][j])).abs());
                            *worst = worst.max((states[2][j] - f64::from(run.states[i][c * shape.width + j])).abs());
                        }
                    }
                    let scores = crate::model::scores(&rows, &exact.states[2 * shape.layers][2]);
                    scores
                        .iter()
                        .zip(&run.scores[c * P..])
                        .for_each(|(z, y)| *worst = worst.max((z - f64::from(*y)).abs()));
                }
            },
        );
        let worst = worst.into_iter().fold(0.0, f64::max);
        assert!(worst < 2e-4, "{worst}");
    }

    /// Parts put in place of themselves change nothing, and other parts do.
    #[test]
    fn a_change_by_nothing_changes_nothing() {
        let (_, shape, network) = network(6);
        let pairs = Pairs::drawn(1, 4);
        let scores = |change: &Change| {
            network.fold(2, &pairs, change, |_| Vec::new(), |all: &mut Vec<f32>, run| all.extend(&run.scores)).concat()
        };
        let plain = scores(&Change::default());
        // With one pair for each `x`, the inputs by `x` and `c` are the pass's own.
        let inputs = network
            .fold(2, &pairs, &Change::default(), |_| Vec::new(), |all: &mut Vec<f32>, run| all.extend(&run.inputs[2]))
            .concat();
        let own = Change {
            shift_b: vec![(3, vec![0.0; P * shape.width])],
            shift_c: vec![(5, vec![0.0; P * P * shape.width])],
            input: vec![(2, inputs)],
            fixed: vec![(1, true, vec![f32::NAN; shape.ffn])],
            ..Change::default()
        };
        let far = |other: &[f32]| plain.iter().zip(other).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(far(&scores(&own)) < 1e-6);
        let weights = network
            .fold(2, &pairs, &Change::default(), |_| Vec::new(), |all: &mut Vec<f32>, run| all.extend(&run.weights[1]))
            .concat();
        let own = Change { softmax: vec![(1, Softmax::Told(Arc::new(weights)))], ..Change::default() };
        assert!(far(&scores(&own)) < 1e-6);
        let held =
            Change { softmax: vec![(2, Softmax::Held([0.2, 0.3, 0.5].repeat(shape.heads)))], ..Change::default() };
        assert!(far(&scores(&held)) > 1e-3);
        let line = Change { curve_c: vec![(2, vec![[0.0, 0.5, 0.0]; shape.ffn])], ..Change::default() };
        assert!(far(&scores(&line)) > 1e-3);
    }

    /// The parts are the halves of the run and its hidden pairs.
    #[test]
    fn parts_are_the_halves() {
        let parts = Parts::new(3, 500);
        let count = |part: u8| parts.0.iter().filter(|&&p| p == part).count();
        assert_eq!((count(0), count(1), count(2)), (crate::data::HALF, crate::data::HALF - 48_000, 48_000));
    }
}
