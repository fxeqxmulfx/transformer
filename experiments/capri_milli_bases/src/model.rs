//! The network of `capri_milli_v3.cu` on the division task in FP32: 4 blocks, width 128, 4 heads, 128 units,
//! one pass, bounded-silu; and that of `capri_milli_mixed`, which is the same with SiLU and with the gains and the
//! offsets of the bands in the other order in the file. All rows of a call stand at one position; positions 0 and 1
//! do not see the summand, so their keys and values are computed once for each numerator and each pair of numerator
//! and denominator.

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
/// The states of the stream that are read: the table's row, then what each attention and feed-forward leaves.
pub const STATES: usize = 2 * LAYERS + 1;
/// `SILU_BOUND` of the program of commit `d7cb80923`, which trained every recorded run of `capri_milli_v3`.
const RECORDED_BOUND: f32 = 6.07676355567;
const PER_LAYER: usize = 4 * WIDTH * WIDTH + 2 * WIDTH * UNITS;
/// The table and the matrices come first; after them the gains and the offsets of the bands.
pub const SCALARS_AT: usize = MODULUS * WIDTH + LAYERS * PER_LAYER;
pub const PARAMETERS: usize = SCALARS_AT + BANDS + LAYERS * HEADS;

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

    fn activate(self, value: f32) -> f32 {
        let linear = match self {
            Self::Mixed => value,
            Self::Third => RECORDED_BOUND * (value / RECORDED_BOUND).tanh(),
        };
        linear / (1.0 + (-value).exp())
    }
}

/// Where the queries, keys and values, `Out`, `Up` and `Down` of a block begin in the file.
pub fn matrices_at(layer: usize) -> [usize; 4] {
    let projection = MODULUS * WIDTH + layer * PER_LAYER;
    let out = projection + 3 * WIDTH * WIDTH;
    let up = out + WIDTH * WIDTH;
    [projection, out, up, up + WIDTH * UNITS]
}

/// A matrix by columns: the weights from one input to all outputs are neighbours.
struct Matrix {
    outputs: usize,
    columns: Vec<f32>,
}

impl Matrix {
    /// The file has the weights of an output next to each other.
    fn new(rows: &[f32], inputs: usize) -> Self {
        let outputs = rows.len() / inputs;
        let columns = (0..inputs).flat_map(|input| (0..outputs).map(move |output| rows[output * inputs + input]));
        Self { outputs, columns: columns.collect() }
    }

    fn apply(&self, rows: &[f32]) -> Vec<f32> {
        let inputs = self.columns.len() / self.outputs;
        let mut results = vec![0.0; rows.len() / inputs * self.outputs];
        for (row, result) in rows.chunks_exact(inputs).zip(results.chunks_exact_mut(self.outputs)) {
            let four = 4 * self.outputs;
            for (values, columns) in row.chunks_exact(4).zip(self.columns.chunks_exact(four)) {
                let (first, rest) = columns.split_at(self.outputs);
                let (second, rest) = rest.split_at(self.outputs);
                let (third, fourth) = rest.split_at(self.outputs);
                for (output, result) in result.iter_mut().enumerate() {
                    let sum = values[0].mul_add(first[output], *result);
                    let sum = values[1].mul_add(second[output], sum);
                    let sum = values[2].mul_add(third[output], sum);
                    *result = values[3].mul_add(fourth[output], sum);
                }
            }
        }
        results
    }
}

struct Block {
    projection: Matrix,
    out: Matrix,
    up: Matrix,
    down: Matrix,
    gains: [f32; HEADS],
}

/// The keys and values of the rows of a call, block after block.
#[derive(Default)]
pub struct Memory {
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

/// One row of a memory, that every row of a later call sees.
pub struct Earlier<'memory> {
    pub memory: &'memory Memory,
    pub row: usize,
}

pub struct Model {
    /// The normalized rows of the table, which begin the stream and read the answer off.
    pub table: Vec<f32>,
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
        Self { table, blocks: blocks.collect(), turns, program }
    }

    /// The table's rows of the tokens, one after another.
    pub fn look_up(&self, tokens: impl Iterator<Item = usize>) -> Vec<f32> {
        tokens.flat_map(|token| &self.table[token * WIDTH..(token + 1) * WIDTH]).copied().collect()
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

    /// The values that a row sees, mixed by its attention, head by head.
    fn mix(&self, block: &Block, layer: usize, projected: &[f32], earlier: &[Earlier], mixed: &mut [f32]) {
        let position = earlier.len();
        let growth = (position as f32 + std::f32::consts::E).ln() / (HEAD_WIDTH as f32).sqrt();
        for head in 0..HEADS {
            let part = head * HEAD_WIDTH..(head + 1) * HEAD_WIDTH;
            let seen = |place: usize| -> (&[f32], &[f32]) {
                match earlier.get(place) {
                    Some(Earlier { memory, row }) => {
                        let part = row * WIDTH + part.start..row * WIDTH + part.end;
                        (&memory.keys[layer][part.clone()], &memory.values[layer][part])
                    }
                    None => (
                        &projected[WIDTH + part.start..WIDTH + part.end],
                        &projected[2 * WIDTH + part.start..2 * WIDTH + part.end],
                    ),
                }
            };
            let query = &projected[part.clone()];
            let mut weights = [0.0f32; CONTEXT];
            for place in 0..=position {
                weights[place] = block.gains[head] * growth * product(query, seen(place).0);
            }
            let largest = weights[..=position].iter().fold(f32::NEG_INFINITY, |largest, &score| largest.max(score));
            weights[..=position].iter_mut().for_each(|weight| *weight = (*weight - largest).exp());
            let sum: f32 = weights[..=position].iter().sum();
            for place in 0..=position {
                let weight = weights[place] / sum;
                let target = mixed[part.clone()].iter_mut();
                target.zip(seen(place).1).for_each(|(target, value)| *target = value.mul_add(weight, *target));
            }
        }
    }

    /// Runs the four blocks over rows of the position after `earlier`, in place, and returns their keys and values.
    /// `observe` gets the number of each state and the rows there.
    pub fn advance(&self, rows: &mut [f32], earlier: &[Earlier], observe: impl FnMut(usize, &[f32])) -> Memory {
        self.advance_with_units(rows, earlier, observe, |_, _| ())
    }

    /// As in `advance`, with access to the activated units before the down projection of each block.
    /// The callback receives the zero-based layer and one contiguous slice of units per input row.
    pub fn advance_with_units(
        &self,
        rows: &mut [f32],
        earlier: &[Earlier],
        mut observe: impl FnMut(usize, &[f32]),
        mut intervene: impl FnMut(usize, &mut [f32]),
    ) -> Memory {
        let mut memory = Memory::default();
        observe(0, rows);
        for (layer, block) in self.blocks.iter().enumerate() {
            let mut projected = block.projection.apply(rows);
            let mut mixed = vec![0.0; rows.len()];
            let (mut keys, mut values) = (Vec::with_capacity(rows.len()), Vec::with_capacity(rows.len()));
            for (projected, mixed) in projected.chunks_exact_mut(3 * WIDTH).zip(mixed.chunks_exact_mut(WIDTH)) {
                self.turn(&mut projected[..2 * WIDTH], earlier.len());
                self.mix(block, layer, projected, earlier, mixed);
                keys.extend_from_slice(&projected[WIDTH..2 * WIDTH]);
                values.extend_from_slice(&projected[2 * WIDTH..]);
            }
            add_writes(rows, block.out.apply(&mixed));
            observe(2 * layer + 1, rows);
            let mut units = block.up.apply(rows);
            units.iter_mut().for_each(|unit| *unit = self.program.activate(*unit));
            intervene(layer, &mut units);
            add_writes(rows, block.down.apply(&units));
            observe(2 * layer + 2, rows);
            memory.keys.push(keys);
            memory.values.push(values);
        }
        memory
    }
}
