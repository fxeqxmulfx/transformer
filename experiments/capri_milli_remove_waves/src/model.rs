//! The network of `capri_milli_bases/src/model.rs` (Capri-Milli v2 and v3 on the division task, FP32), taken apart into
//! its eight writes, so that rows can be changed between them. Rows of one call stand at one position, and every row
//! sees rows of its own in the memories of the earlier positions.

use crate::split::MODULUS;

pub const WIDTH: usize = 128;
pub const UNITS: usize = 128;
pub const HEADS: usize = 4;
pub const HEAD_WIDTH: usize = WIDTH / HEADS;
pub const BANDS: usize = HEAD_WIDTH / 2;
pub const LAYERS: usize = 4;
pub const CONTEXT: usize = 3;
pub const ROW_EPSILON: f64 = 1e-5;
pub const HEAD_EPSILON: f64 = 1.0 / (1u64 << 23) as f64;
pub const ROTARY_BASE: f64 = 10000.0;
/// The states of the stream: the table's row, then what each attention and each feed-forward leaves.
pub const STATES: usize = 2 * LAYERS + 1;
/// `SILU_BOUND` (6.07676355567 in FP32) of the program of commit `d7cb80923`, which trained every recorded run of `capri_milli_v3`.
const RECORDED_BOUND: f32 = 6.076_763_6;
const PER_LAYER: usize = 4 * WIDTH * WIDTH + 2 * WIDTH * UNITS;
/// The table and the matrices come first; after them the gains and the offsets of the bands.
pub const SCALARS_AT: usize = MODULUS * WIDTH + LAYERS * PER_LAYER;
pub const PARAMETERS: usize = SCALARS_AT + BANDS + LAYERS * HEADS;
/// The rows that go through a matrix together, and the outputs that are summed together.
const TOGETHER: usize = 6;
const LANES: usize = 16;
/// The rows whose projections stand in memory at a time.
const PORTION: usize = 96;

/// The program that trained a network.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Program {
    /// `capri_milli_mixed`: SiLU, the gains before the offsets.
    Mixed,
    /// `capri_milli_v3`: bounded-silu, the offsets before the gains.
    Third,
}

impl Program {
    pub fn offsets_at(self) -> usize {
        SCALARS_AT + if self == Self::Mixed { LAYERS * HEADS } else { 0 }
    }

    pub fn gains_at(self) -> usize {
        SCALARS_AT + if self == Self::Third { BANDS } else { 0 }
    }

    fn activate(self, values: &mut [f32]) {
        for value in values {
            let linear = match self {
                Self::Mixed => *value,
                Self::Third => {
                    let growth = exponential(2.0 * *value / RECORDED_BOUND);
                    RECORDED_BOUND * ((growth - 1.0) / (growth + 1.0))
                }
            };
            *value = linear / (1.0 + exponential(-*value));
        }
    }
}

/// `exp` to a few units in the last place, without a branch or a call, so that the compiler can take eight at a time.
fn exponential(value: f32) -> f32 {
    let value = value.clamp(-87.0, 87.0);
    let halvings = (value * std::f32::consts::LOG2_E).round_ties_even();
    let rest = halvings.mul_add(-0.693_359_4, value);
    let rest = halvings.mul_add(2.121_944_4e-4, rest);
    let series = [1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0];
    let sum = series.into_iter().fold(0.0f32, |sum, coefficient| sum.mul_add(rest, coefficient));
    sum * f32::from_bits(((halvings as i32 + 127) << 23) as u32)
}

/// Where the queries, keys and values, `Out`, `Up` and `Down` of a block begin in the file.
pub fn matrices_at(layer: usize) -> [usize; 4] {
    let projection = MODULUS * WIDTH + layer * PER_LAYER;
    let out = projection + 3 * WIDTH * WIDTH;
    let up = out + WIDTH * WIDTH;
    [projection, out, up, up + WIDTH * UNITS]
}

/// A matrix by groups of 16 outputs, the last group filled up with zeros. In a group the weights from one input are
/// neighbours.
struct Matrix {
    inputs: usize,
    outputs: usize,
    weights: Vec<[f32; LANES]>,
}

impl Matrix {
    /// `rows` has the weights of an output next to each other.
    fn new(rows: &[f32], inputs: usize) -> Self {
        let outputs = rows.len() / inputs;
        let weights = (0..outputs.div_ceil(LANES)).flat_map(|group| {
            (0..inputs).map(move |input| {
                std::array::from_fn(|lane| rows.get((group * LANES + lane) * inputs + input).copied().unwrap_or(0.0))
            })
        });
        Self { inputs, outputs, weights: weights.collect() }
    }

    fn apply(&self, rows: &[f32]) -> Vec<f32> {
        let mut results = vec![0.0; rows.len() / self.inputs * self.outputs];
        let together = rows.chunks(TOGETHER * self.inputs).zip(results.chunks_mut(TOGETHER * self.outputs));
        for (rows, results) in together {
            // A short last portion is filled up with its first row, and what that gives is left out.
            let rows: [&[f32]; TOGETHER] =
                std::array::from_fn(|row| rows.chunks_exact(self.inputs).nth(row).unwrap_or(&rows[..self.inputs]));
            for (group, weights) in self.weights.chunks_exact(self.inputs).enumerate() {
                let sums = sum_together(rows, weights);
                let lanes = LANES.min(self.outputs - group * LANES);
                for (sums, results) in sums.iter().zip(results.chunks_exact_mut(self.outputs)) {
                    results[group * LANES..][..lanes].copy_from_slice(&sums[..lanes]);
                }
            }
        }
        results
    }
}

fn sum_together(rows: [&[f32]; TOGETHER], weights: &[[f32; LANES]]) -> [[f32; LANES]; TOGETHER] {
    let mut sums = [[0.0f32; LANES]; TOGETHER];
    let rows = rows.map(|row| &row[..weights.len()]);
    for (input, weights) in weights.iter().enumerate() {
        for (sums, row) in sums.iter_mut().zip(rows) {
            let value = row[input];
            for (sum, weight) in sums.iter_mut().zip(weights) {
                *sum = value.mul_add(*weight, *sum);
            }
        }
    }
    sums
}

struct Block {
    projection: Matrix,
    out: Matrix,
    up: Matrix,
    down: Matrix,
    gains: [f32; HEADS],
}

/// The keys and values of the rows of a position, block after block. A block whose keys nobody will ask for is empty.
#[derive(Clone, Default)]
pub struct Memory {
    pub blocks: [KeysAndValues; LAYERS],
}

#[derive(Clone, Default)]
pub struct KeysAndValues {
    keys: Vec<f32>,
    values: Vec<f32>,
}

/// The memory of an earlier position and, for every row of a call, the row that it sees there.
#[derive(Clone, Copy)]
pub struct Earlier<'memory> {
    pub memory: &'memory Memory,
    pub rows: &'memory [usize],
}

pub struct Model {
    /// The normalized rows of the table, which begin the stream and read the answer off.
    pub table: Vec<f32>,
    readout: Matrix,
    blocks: Vec<Block>,
    /// Cosine and sine of the angle of each band at each position.
    turns: [[(f32, f32); BANDS]; CONTEXT],
    program: Program,
}

pub fn product(left: &[f32], right: &[f32]) -> f32 {
    let mut sums = [0.0f32; 16];
    for (left, right) in left.chunks_exact(16).zip(right.chunks_exact(16)) {
        for lane in 0..16 {
            sums[lane] = left[lane].mul_add(right[lane], sums[lane]);
        }
    }
    sums.iter().sum()
}

fn normalize(values: &mut [f32], epsilon: f64) {
    let scale = 1.0 / (product(values, values) / values.len() as f32 + epsilon as f32).sqrt();
    values.iter_mut().for_each(|value| *value *= scale);
}

/// `rows += γ · rms(writes)`, `γ = 1 / √(2 L)` at one pass.
fn add_writes(rows: &mut [f32], mut writes: Vec<f32>) {
    let scale = 1.0 / (2.0 * LAYERS as f32).sqrt();
    for (row, write) in rows.chunks_exact_mut(WIDTH).zip(writes.chunks_exact_mut(WIDTH)) {
        normalize(write, ROW_EPSILON);
        row.iter_mut().zip(write).for_each(|(value, write)| *value = write.mul_add(scale, *value));
    }
}

impl Model {
    pub fn new(parameters: &[f32], program: Program) -> Self {
        assert_eq!(parameters.len(), PARAMETERS, "the file is not of 4 blocks, width 128, 4 heads and 128 units");
        let mut table = parameters[..MODULUS * WIDTH].to_vec();
        table.chunks_exact_mut(WIDTH).for_each(|row| normalize(row, ROW_EPSILON));
        let blocks = (0..LAYERS).map(|layer| {
            let [projection, out, up, down] = matrices_at(layer);
            let matrix =
                |at: usize, outputs: usize, inputs| Matrix::new(&parameters[at..at + outputs * inputs], inputs);
            Block {
                projection: matrix(projection, 3 * WIDTH, WIDTH),
                out: matrix(out, WIDTH, WIDTH),
                up: matrix(up, UNITS, WIDTH),
                down: matrix(down, WIDTH, UNITS),
                gains: std::array::from_fn(|head| parameters[program.gains_at() + layer * HEADS + head]),
            }
        });
        let turns = std::array::from_fn(|position| {
            std::array::from_fn(|band| {
                let frequency = ROTARY_BASE.powf(-2.0 * band as f64 / HEAD_WIDTH as f64);
                let angle = position as f64 * frequency * f64::from(parameters[program.offsets_at() + band]).exp();
                (angle.cos() as f32, angle.sin() as f32)
            })
        });
        Self { readout: Matrix::new(&table, WIDTH), table, blocks: blocks.collect(), turns, program }
    }

    /// The table's rows of the tokens, one after another.
    pub fn look_up(&self, tokens: impl Iterator<Item = usize>) -> Vec<f32> {
        tokens.flat_map(|token| &self.table[token * WIDTH..(token + 1) * WIDTH]).copied().collect()
    }

    /// The scores of the 97 classes for every row.
    pub fn scores(&self, rows: &[f32]) -> Vec<f32> {
        self.readout.apply(rows)
    }

    fn turn(&self, row: &mut [f32], position: usize) {
        for part in row.chunks_exact_mut(HEAD_WIDTH) {
            normalize(part, HEAD_EPSILON);
            for (band, &(cosine, sine)) in self.turns[position].iter().enumerate() {
                let (first, second) = (part[band], part[band + BANDS]);
                part[band] = first * cosine - second * sine;
                part[band + BANDS] = second * cosine + first * sine;
            }
        }
    }

    /// The values that a row sees, mixed by its attention, head by head. `seen` has the keys and values of the rows
    /// before it.
    fn mix(&self, block: &Block, projected: &[f32], seen: &[(&[f32], &[f32])], mixed: &mut [f32]) {
        let position = seen.len();
        let growth = (position as f32 + std::f32::consts::E).ln() / (HEAD_WIDTH as f32).sqrt();
        let own = (&projected[WIDTH..2 * WIDTH], &projected[2 * WIDTH..]);
        let at = |place: usize| seen.get(place).copied().unwrap_or(own);
        for (head, gain) in block.gains.iter().enumerate() {
            let part = head * HEAD_WIDTH..(head + 1) * HEAD_WIDTH;
            let query = &projected[part.clone()];
            let mut weights = [0.0f32; CONTEXT];
            for (place, weight) in weights.iter_mut().enumerate().take(position + 1) {
                *weight = gain * growth * product(query, &at(place).0[part.clone()]);
            }
            let largest = weights[..=position].iter().fold(f32::NEG_INFINITY, |largest, &score| largest.max(score));
            weights[..=position].iter_mut().for_each(|weight| *weight = (*weight - largest).exp());
            let sum: f32 = weights[..=position].iter().sum();
            for (place, weight) in weights.iter().enumerate().take(position + 1) {
                let weight = weight / sum;
                let target = mixed[part.clone()].iter_mut();
                let values = &at(place).1[part.clone()];
                target.zip(values).for_each(|(target, value)| *target = value.mul_add(weight, *target));
            }
        }
    }

    /// Adds the write of a block's attention to rows of the position after `earlier`. With `keep`, their keys and
    /// values are appended there.
    pub fn attend(&self, layer: usize, rows: &mut [f32], earlier: &[Earlier], mut keep: Option<&mut KeysAndValues>) {
        let block = &self.blocks[layer];
        for (portion, rows) in rows.chunks_mut(PORTION * WIDTH).enumerate() {
            let mut projected = block.projection.apply(rows);
            let mut mixed = vec![0.0; rows.len()];
            let pairs = projected.chunks_exact_mut(3 * WIDTH).zip(mixed.chunks_exact_mut(WIDTH));
            for (row, (projected, mixed)) in pairs.enumerate() {
                self.turn(&mut projected[..2 * WIDTH], earlier.len());
                let seen = |earlier: &Earlier<'_>| {
                    let at = earlier.rows[portion * PORTION + row] * WIDTH;
                    at..at + WIDTH
                };
                match earlier {
                    [] => self.mix(block, projected, &[], mixed),
                    [first] => {
                        let memory = &first.memory.blocks[layer];
                        self.mix(block, projected, &[(&memory.keys[seen(first)], &memory.values[seen(first)])], mixed);
                    }
                    [first, second] => {
                        let memories = [&first.memory.blocks[layer], &second.memory.blocks[layer]];
                        let seen = [
                            (&memories[0].keys[seen(first)], &memories[0].values[seen(first)]),
                            (&memories[1].keys[seen(second)], &memories[1].values[seen(second)]),
                        ];
                        self.mix(block, projected, &seen, mixed);
                    }
                    _ => unreachable!("three positions"),
                }
                if let Some(keep) = &mut keep {
                    keep.keys.extend_from_slice(&projected[WIDTH..2 * WIDTH]);
                    keep.values.extend_from_slice(&projected[2 * WIDTH..]);
                }
            }
            add_writes(rows, block.out.apply(&mixed));
        }
    }

    /// Adds the write of a block's feed-forward.
    pub fn feed(&self, layer: usize, rows: &mut [f32]) {
        for rows in rows.chunks_mut(PORTION * WIDTH) {
            let mut units = self.blocks[layer].up.apply(rows);
            self.program.activate(&mut units);
            add_writes(rows, self.blocks[layer].down.apply(&units));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_exponential() {
        for step in -8600..=8600 {
            let value = step as f32 / 100.0;
            let expected = f64::from(value).exp();
            let error = (f64::from(exponential(value)) - expected).abs() / expected;
            assert!(error < 3e-7, "{value}: {error}");
        }
    }
}
