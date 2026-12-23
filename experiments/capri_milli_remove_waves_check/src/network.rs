//! The forward pass of `capri_milli_v2.cu` and `capri_milli_v3.cu` (one pass) on the window `a, b, c`, in FP32,
//! cut open after every write so that the rows of the stream can be changed.

use crate::matrix::{Packed, exponential};
use crate::task::MODULUS;

pub const WIDTH: usize = 128;
pub const HEADS: usize = 4;
pub const HEAD: usize = WIDTH / HEADS;
pub const BANDS: usize = HEAD / 2;
/// The units between Up and Down.
pub const UNITS: usize = 128;
pub const BLOCKS: usize = 4;
pub const POSITIONS: usize = 3;
const ROW_EPSILON: f32 = 1e-5;
/// 2⁻²³.
const HEAD_EPSILON: f32 = f32::EPSILON;
const ROTARY_BASE: f64 = 10_000.0;
/// The constant of bounded-silu in the recorded runs, of commit `d7cb80923`.
pub const BOUND: f64 = 6.076_763_555_67;
/// The weights of a block's matrices, and of the whole network.
const BLOCK: usize = 4 * WIDTH * WIDTH + 2 * UNITS * WIDTH;
pub const PARAMETERS: usize = MODULUS * WIDTH + BLOCKS * (BLOCK + HEADS) + BANDS;

/// Which program trained the weights.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Program {
    /// Capri-Milli v2 as `capri_milli_mixed` trains it: SiLU, and in the file the gains before the offsets.
    Second,
    /// Capri-Milli v3: bounded-silu, the offsets before the gains.
    Third,
}

/// Where the parts of the weights start in a file.
pub struct Layout {
    pub blocks: [usize; BLOCKS],
    pub gains: usize,
    pub offsets: usize,
}

impl Layout {
    pub fn new(program: Program) -> Self {
        let after = MODULUS * WIDTH + BLOCKS * BLOCK;
        let (gains, offsets) = match program {
            Program::Second => (after, after + BLOCKS * HEADS),
            Program::Third => (after + BANDS, after),
        };
        Self { blocks: std::array::from_fn(|block| MODULUS * WIDTH + block * BLOCK), gains, offsets }
    }
}

struct Block {
    query_key_value: Packed,
    output: Packed,
    up: Packed,
    down: Packed,
    gains: [f32; HEADS],
}

pub struct Network {
    program: Program,
    /// The table's rows, normalized.
    pub table: Vec<f32>,
    readout: Packed,
    blocks: Vec<Block>,
    /// Cosine and sine of each band's angle at each position.
    angles: [[(f32, f32); BANDS]; POSITIONS],
    /// `ln(t + e) / √head` at each position `t`.
    sharpness: [f32; POSITIONS],
}

/// The scale of a write, `1 / √(2 · blocks)`.
fn write_scale() -> f32 {
    (1.0 / (2.0 * BLOCKS as f64).sqrt()) as f32
}

/// The keys, turned to their position, and the values that a block keeps of the rows at one position.
#[derive(Clone, Default)]
pub struct Memory {
    pub keys: Vec<f32>,
    pub values: Vec<f32>,
}

/// What the rows of a batch can attend to besides themselves: a memory and, for each row, the entry it reads.
pub type Earlier<'a> = (&'a Memory, &'a [u32]);

/// The buffers of one thread.
#[derive(Default)]
pub struct Workspace {
    projected: Vec<f32>,
    mixed: Vec<f32>,
    write: Vec<f32>,
    units: Vec<f32>,
    /// The sum over rows of the attention that each block's heads pay to each position, if asked for.
    pub attention: Option<Box<[[[f64; POSITIONS]; HEADS]; BLOCKS]>>,
}

/// `1 / √(mean square + epsilon)`.
fn inverse_size(values: &[f32], epsilon: f32) -> f32 {
    (values.iter().map(|value| value * value).sum::<f32>() / values.len() as f32 + epsilon).sqrt().recip()
}

fn add_normalized(rows: &mut [f32], write: &[f32]) {
    let scale = write_scale();
    for (row, write) in rows.as_chunks_mut::<WIDTH>().0.iter_mut().zip(write.as_chunks::<WIDTH>().0) {
        let factor = scale * inverse_size(write, ROW_EPSILON);
        row.iter_mut().zip(write).for_each(|(value, write)| *value += factor * write);
    }
}

impl Workspace {
    /// Buffers that also sum the shares of attention.
    pub fn attending() -> Self {
        Self { attention: Some(Box::default()), ..Self::default() }
    }
}

impl Network {
    pub fn new(program: Program, weights: &[f32]) -> Self {
        assert_eq!(weights.len(), PARAMETERS, "not the weights of this shape");
        let layout = Layout::new(program);
        let mut table = weights[..MODULUS * WIDTH].to_vec();
        for row in table.as_chunks_mut::<WIDTH>().0 {
            let factor = inverse_size(row, ROW_EPSILON);
            row.iter_mut().for_each(|value| *value *= factor);
        }
        let blocks = (0..BLOCKS)
            .map(|block| {
                let at = layout.blocks[block];
                let square = WIDTH * WIDTH;
                let matrix = |start: usize, outputs: usize, inputs: usize| {
                    Packed::new(&weights[start..start + outputs * inputs], outputs, inputs)
                };
                Block {
                    query_key_value: matrix(at, 3 * WIDTH, WIDTH),
                    output: matrix(at + 3 * square, WIDTH, WIDTH),
                    up: matrix(at + 4 * square, UNITS, WIDTH),
                    down: matrix(at + 4 * square + UNITS * WIDTH, WIDTH, UNITS),
                    gains: std::array::from_fn(|head| weights[layout.gains + block * HEADS + head]),
                }
            })
            .collect();
        let angles = std::array::from_fn(|position| {
            std::array::from_fn(|band| {
                let frequency = ROTARY_BASE.powf(-2.0 * band as f64 / HEAD as f64);
                let angle = position as f64 * frequency * f64::from(weights[layout.offsets + band]).exp();
                (angle.cos() as f32, angle.sin() as f32)
            })
        });
        let sharpness = std::array::from_fn(|position| {
            ((position as f64 + std::f64::consts::E).ln() / (HEAD as f64).sqrt()) as f32
        });
        let readout = Packed::new(&table, MODULUS, WIDTH);
        Self { program, table, readout, blocks, angles, sharpness }
    }

    /// Normalizes a head of queries or keys and turns it to its position.
    fn turned(&self, position: usize, head: &[f32], scale: f32, turned: &mut [f32]) {
        let factor = inverse_size(head, HEAD_EPSILON) * scale;
        for (band, &(cosine, sine)) in self.angles[position].iter().enumerate() {
            let (first, second) = (head[band] * factor, head[band + BANDS] * factor);
            turned[band] = first * cosine - second * sine;
            turned[band + BANDS] = second * cosine + first * sine;
        }
    }

    /// The attention of `block` adds its write to `rows`, which stand at `position` and read the `earlier`
    /// positions and themselves; `own`, if given, receives their keys and values.
    pub fn attend(
        &self,
        block: usize,
        position: usize,
        rows: &mut [f32],
        earlier: &[Earlier],
        own: Option<(&mut [f32], &mut [f32])>,
        workspace: &mut Workspace,
    ) {
        assert_eq!(earlier.len(), position);
        let weights = &self.blocks[block];
        let count = rows.len() / WIDTH;
        workspace.projected.resize(3 * count * WIDTH, 0.0);
        workspace.mixed.resize(count * WIDTH, 0.0);
        workspace.write.resize(count * WIDTH, 0.0);
        weights.query_key_value.apply(rows, &mut workspace.projected);
        let mut own = own;
        let mut keys = [0.0; WIDTH];
        for row in 0..count {
            let (queries, rest) = workspace.projected[3 * row * WIDTH..][..3 * WIDTH].split_at(WIDTH);
            let (raw_keys, values) = rest.split_at(WIDTH);
            let mixed = &mut workspace.mixed[row * WIDTH..][..WIDTH];
            for head in 0..HEADS {
                let span = head * HEAD..(head + 1) * HEAD;
                let mut query = [0.0; HEAD];
                self.turned(
                    position,
                    &queries[span.clone()],
                    weights.gains[head] * self.sharpness[position],
                    &mut query,
                );
                self.turned(position, &raw_keys[span.clone()], 1.0, &mut keys[span.clone()]);
                let dot = |key: &[f32]| query.iter().zip(key).map(|(query, key)| query * key).sum::<f32>();
                let mut scores = [f32::NEG_INFINITY; POSITIONS];
                for (score, (memory, entries)) in scores.iter_mut().zip(earlier) {
                    *score = dot(&memory.keys[entries[row] as usize * WIDTH..][span.clone()]);
                }
                scores[position] = dot(&keys[span.clone()]);
                let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let shares = scores.map(|score| (score - top).exp());
                let total: f32 = shares.iter().sum();
                let mixed = &mut mixed[span.clone()];
                mixed.fill(0.0);
                let mut add = |share: f32, values: &[f32]| {
                    mixed.iter_mut().zip(values).for_each(|(mixed, value)| *mixed += share / total * value);
                };
                for (share, (memory, entries)) in shares.iter().zip(earlier) {
                    add(*share, &memory.values[entries[row] as usize * WIDTH..][span.clone()]);
                }
                add(shares[position], &values[span]);
                if let Some(attention) = &mut workspace.attention {
                    let sums = &mut attention[block][head];
                    sums.iter_mut().zip(shares).for_each(|(sum, share)| *sum += f64::from(share / total));
                }
            }
            if let Some((own_keys, own_values)) = &mut own {
                own_keys[row * WIDTH..][..WIDTH].copy_from_slice(&keys);
                own_values[row * WIDTH..][..WIDTH].copy_from_slice(values);
            }
        }
        weights.output.apply(&workspace.mixed, &mut workspace.write);
        add_normalized(rows, &workspace.write);
    }

    /// The feed-forward of `block` adds its write to `rows`.
    pub fn feed_forward(&self, block: usize, rows: &mut [f32], workspace: &mut Workspace) {
        let count = rows.len() / WIDTH;
        workspace.units.resize(count * UNITS, 0.0);
        workspace.write.resize(count * WIDTH, 0.0);
        self.blocks[block].up.apply(rows, &mut workspace.units);
        match self.program {
            Program::Second => workspace.units.iter_mut().for_each(|unit| *unit /= 1.0 + exponential(-*unit)),
            Program::Third => {
                let (bound, double) = (BOUND as f32, (2.0 / BOUND) as f32);
                for unit in &mut workspace.units {
                    // tanh(u / c) = 1 − 2 / (e^(2 u / c) + 1)
                    let bounded = bound * (1.0 - 2.0 / (exponential(double * *unit) + 1.0));
                    *unit = bounded / (1.0 + exponential(-*unit));
                }
            }
        }
        self.blocks[block].down.apply(&workspace.units, &mut workspace.write);
        add_normalized(rows, &workspace.write);
    }

    /// The scores of the 97 classes for every row.
    pub fn scores(&self, rows: &[f32], scores: &mut [f32]) {
        self.readout.apply(rows, scores);
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// The scores of one window in FP64, written index by index from the kernels of `capri_milli_v2.cu`, and the
    /// row of every position after every write.
    pub fn reference(program: Program, weights: &[f32], window: [usize; 3]) -> (Vec<f64>, Vec<[Vec<f64>; 3]>) {
        reference_changed(program, weights, window, None)
    }

    /// The same when after so many writes the row at a position is replaced.
    pub fn reference_changed(
        program: Program,
        weights: &[f32],
        window: [usize; 3],
        replaced: Option<(usize, usize, Vec<f64>)>,
    ) -> (Vec<f64>, Vec<[Vec<f64>; 3]>) {
        let layout = Layout::new(program);
        let weight = |index: usize| f64::from(weights[index]);
        let normalized = |values: &[f64], epsilon: f64| -> Vec<f64> {
            let square: f64 = values.iter().map(|value| value * value).sum::<f64>() / values.len() as f64;
            values.iter().map(|value| value / (square + epsilon).sqrt()).collect()
        };
        let table_row = |token: usize| {
            normalized(&(0..WIDTH).map(|channel| weight(token * WIDTH + channel)).collect::<Vec<_>>(), 1e-5)
        };
        let product = |start: usize, outputs: usize, input: &[f64]| -> Vec<f64> {
            (0..outputs)
                .map(|output| {
                    (0..input.len()).map(|index| weight(start + output * input.len() + index) * input[index]).sum()
                })
                .collect()
        };
        let mut rows = window.map(table_row);
        let mut states = vec![rows.clone()];
        for block in 0..BLOCKS {
            let at = layout.blocks[block];
            let projected: Vec<Vec<f64>> = rows.iter().map(|row| product(at, 3 * WIDTH, row)).collect();
            // Query or key `channel` of `head` at `position`, normalized and turned.
            let turned = |position: usize, kind: usize, head: usize| -> Vec<f64> {
                let raw = &projected[position][kind * WIDTH + head * HEAD..][..HEAD];
                let raw = normalized(raw, 2f64.powi(-23));
                (0..HEAD)
                    .map(|channel| {
                        let band = channel % (HEAD / 2);
                        let angle = position as f64
                            * 10000f64.powf(-2.0 * band as f64 / HEAD as f64)
                            * weight(layout.offsets + band).exp();
                        if channel < HEAD / 2 {
                            raw[band] * angle.cos() - raw[band + HEAD / 2] * angle.sin()
                        } else {
                            raw[band + HEAD / 2] * angle.cos() + raw[band] * angle.sin()
                        }
                    })
                    .collect()
            };
            let mut writes = Vec::new();
            for position in 0..3 {
                let mut mixed = vec![0.0; WIDTH];
                for head in 0..HEADS {
                    let factor = weight(layout.gains + block * HEADS + head)
                        * ((position.min(2) as f64 + std::f64::consts::E).ln() / (HEAD as f64).sqrt());
                    let query = turned(position, 0, head);
                    let scores: Vec<f64> = (0..=position)
                        .map(|from| {
                            let key = turned(from, 1, head);
                            (0..HEAD).map(|channel| factor * query[channel] * key[channel]).sum()
                        })
                        .collect();
                    let total: f64 = scores.iter().map(|score: &f64| score.exp()).sum();
                    for (from, score) in scores.iter().enumerate() {
                        for channel in 0..HEAD {
                            let place = head * HEAD + channel;
                            mixed[place] += score.exp() / total * projected[from][2 * WIDTH + place];
                        }
                    }
                }
                writes.push(normalized(&product(at + 3 * WIDTH * WIDTH, WIDTH, &mixed), 1e-5));
            }
            let mut write = |rows: &mut [Vec<f64>; 3], writes: Vec<Vec<f64>>| {
                for (row, write) in rows.iter_mut().zip(writes) {
                    row.iter_mut().zip(write).for_each(|(value, write)| *value += write / 8f64.sqrt());
                }
                if let Some((_, position, row)) = replaced.as_ref().filter(|(writes, ..)| *writes == states.len()) {
                    rows[*position].clone_from(row);
                }
                states.push(rows.clone());
            };
            write(&mut rows, writes);
            let writes = rows
                .iter()
                .map(|row| {
                    let units: Vec<f64> = product(at + 4 * WIDTH * WIDTH, UNITS, row)
                        .into_iter()
                        .map(|unit| match program {
                            Program::Second => unit / (1.0 + (-unit).exp()),
                            Program::Third => BOUND * (unit / BOUND).tanh() / (1.0 + (-unit).exp()),
                        })
                        .collect();
                    normalized(&product(at + 4 * WIDTH * WIDTH + UNITS * WIDTH, WIDTH, &units), 1e-5)
                })
                .collect();
            write(&mut rows, writes);
        }
        let scores = (0..MODULUS)
            .map(|class| table_row(class).iter().zip(&rows[2]).map(|(table, value)| table * value).sum())
            .collect();
        (scores, states)
    }
}
