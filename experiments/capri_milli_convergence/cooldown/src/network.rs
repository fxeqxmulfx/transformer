//! The network of `../capri_milli_mixed/src/model.rs` in binary64 for one window `a, b, c`: the 97 scores at `c`, and the
//! gradient of any function of them in all 405,664 numbers.

use crate::task::PRIME;

pub const WIDTH: usize = 128;
pub const HEADS: usize = 4;
pub const HEAD: usize = WIDTH / HEADS;
pub const BANDS: usize = HEAD / 2;
pub const LAYERS: usize = 4;
pub const POSITIONS: usize = 3;
pub const ROW_EPSILON: f64 = 1e-5;
pub const HEAD_EPSILON: f64 = 1.0 / 8_388_608.0;
const BLOCK: usize = 6 * WIDTH * WIDTH;
/// The numbers that the decay shrinks: the table and the matrices, the first of a weight file.
pub const DECAYED: usize = PRIME * WIDTH + LAYERS * BLOCK;
pub const PARAMETERS: usize = DECAYED + LAYERS * HEADS + BANDS;

type Row = [f64; WIDTH];

/// The matrix `part` of a block: `0..4` are the queries, keys, values and `Out`, `4` is `Up` and `5` is `Down`.
pub fn matrix(block: usize, part: usize) -> std::ops::Range<usize> {
    let first = PRIME * WIDTH + block * BLOCK + part * WIDTH * WIDTH;
    first..first + WIDTH * WIDTH
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    const LANES: usize = 32;
    let mut sums = [0.0; LANES];
    for (left, right) in left.chunks_exact(LANES).zip(right.chunks_exact(LANES)) {
        for lane in 0..LANES {
            sums[lane] = left[lane].mul_add(right[lane], sums[lane]);
        }
    }
    sums.iter().sum()
}

fn add_scaled(target: &mut [f64], factor: f64, source: &[f64]) {
    for (target, source) in target.iter_mut().zip(source) {
        *target = factor.mul_add(*source, *target);
    }
}

/// `matrix · input`, for a matrix stored output by input.
fn apply(matrix: &[f64], input: &Row) -> Row {
    let mut output = [0.0; WIDTH];
    for (output, line) in output.iter_mut().zip(matrix.chunks_exact(WIDTH)) {
        *output = dot(line, input);
    }
    output
}

/// Adds to `input` and to `slopes` what the slope `output` of `matrix · read` gives them.
fn apply_back(matrix: &[f64], slopes: &mut [f64], read: &Row, output: &Row, input: &mut Row) {
    for ((line, slopes), &output) in matrix.chunks_exact(WIDTH).zip(slopes.chunks_exact_mut(WIDTH)).zip(output) {
        add_scaled(input, output, line);
        add_scaled(slopes, output, read);
    }
}

/// `row / √(mean square + epsilon)`.
fn normalize(row: &mut [f64], epsilon: f64) {
    let scale = (dot(row, row) / row.len() as f64 + epsilon).sqrt().recip();
    row.iter_mut().for_each(|number| *number *= scale);
}

/// The slope of a row before `normalize`, from that after it.
fn normalize_back(row: &[f64], epsilon: f64, slope: &mut [f64]) {
    let scale = (dot(row, row) / row.len() as f64 + epsilon).sqrt().recip();
    let along = dot(row, slope) * scale * scale / row.len() as f64;
    for (slope, number) in slope.iter_mut().zip(row) {
        *slope = scale * (*slope - along * number);
    }
}

/// What the backward pass needs of one position in one block.
#[derive(Clone, Copy)]
struct Cell {
    stream: Row,
    query_raw: Row,
    key_raw: Row,
    query: Row,
    key: Row,
    value: Row,
    shares: [[f64; POSITIONS]; HEADS],
    products: [[f64; POSITIONS]; HEADS],
    mixed: Row,
    attended: Row,
    middle: Row,
    inputs: Row,
    units: Row,
    written: Row,
}

const EMPTY: Cell = Cell {
    stream: [0.0; WIDTH],
    query_raw: [0.0; WIDTH],
    key_raw: [0.0; WIDTH],
    query: [0.0; WIDTH],
    key: [0.0; WIDTH],
    value: [0.0; WIDTH],
    shares: [[0.0; POSITIONS]; HEADS],
    products: [[0.0; POSITIONS]; HEADS],
    mixed: [0.0; WIDTH],
    attended: [0.0; WIDTH],
    middle: [0.0; WIDTH],
    inputs: [0.0; WIDTH],
    units: [0.0; WIDTH],
    written: [0.0; WIDTH],
};

/// The numbers of a forward pass.
pub struct Trace {
    cells: Box<[[Cell; POSITIONS]; LAYERS]>,
    last: Row,
    pub scores: [f64; PRIME],
}

impl Trace {
    pub fn new() -> Self {
        Self { cells: Box::new([[EMPTY; POSITIONS]; LAYERS]), last: [0.0; WIDTH], scores: [0.0; PRIME] }
    }
}

/// A checkpoint with its normalized table and its turns.
pub struct Network {
    pub weights: Vec<f64>,
    pub table: Vec<f64>,
    pub angles: [[f64; BANDS]; POSITIONS],
}

impl Network {
    pub fn read(path: &std::path::Path) -> std::io::Result<Self> {
        let bytes = std::fs::read(path)?;
        assert_eq!(bytes.len(), 4 * PARAMETERS, "{}: not 405,664 numbers", path.display());
        let number = |four: &[u8]| f64::from(f32::from_le_bytes([four[0], four[1], four[2], four[3]]));
        Ok(Self::new(bytes.chunks_exact(4).map(number).collect()))
    }

    pub fn new(weights: Vec<f64>) -> Self {
        let mut table = weights[..PRIME * WIDTH].to_vec();
        table.chunks_exact_mut(WIDTH).for_each(|row| normalize(row, ROW_EPSILON));
        let offsets = &weights[DECAYED + LAYERS * HEADS..];
        let angles = std::array::from_fn(|position| {
            std::array::from_fn(|band| {
                position as f64 * 10_000f64.powf(-2.0 * band as f64 / HEAD as f64) * offsets[band].exp()
            })
        });
        Self { table, angles, weights }
    }

    fn write_scale() -> f64 {
        1.0 / (2.0 * LAYERS as f64).sqrt()
    }

    fn turned(&self, raw: &Row, position: usize) -> Row {
        let mut row = *raw;
        for head in row.chunks_exact_mut(HEAD) {
            normalize(head, HEAD_EPSILON);
            let (left, right) = head.split_at_mut(BANDS);
            for band in 0..BANDS {
                let (sine, cosine) = self.angles[position][band].sin_cos();
                let (old_left, old_right) = (left[band], right[band]);
                left[band] = old_left * cosine - old_right * sine;
                right[band] = old_right * cosine + old_left * sine;
            }
        }
        row
    }

    fn turned_back(&self, raw: &Row, turned: &Row, position: usize, slope: &mut Row, offsets: &mut [f64]) {
        for head in 0..HEADS {
            let channels = head * HEAD..(head + 1) * HEAD;
            let (left, right) = slope[channels.clone()].split_at_mut(BANDS);
            let (now_left, now_right) = turned[channels.clone()].split_at(BANDS);
            for band in 0..BANDS {
                let angle = self.angles[position][band];
                let (sine, cosine) = angle.sin_cos();
                offsets[band] += angle * (right[band] * now_left[band] - left[band] * now_right[band]);
                let (new_left, new_right) = (left[band], right[band]);
                left[band] = new_left * cosine + new_right * sine;
                right[band] = new_right * cosine - new_left * sine;
            }
            normalize_back(&raw[channels.clone()], HEAD_EPSILON, &mut slope[channels]);
        }
    }

    fn sharpness(position: usize) -> f64 {
        (position as f64 + std::f64::consts::E).ln() / (HEAD as f64).sqrt()
    }

    /// The 97 scores of the window, with all that `backward` needs.
    pub fn forward(&self, tokens: [usize; POSITIONS], trace: &mut Trace) {
        let scale = Self::write_scale();
        let mut streams: [Row; POSITIONS] = std::array::from_fn(|position| {
            self.table[tokens[position] * WIDTH..(tokens[position] + 1) * WIDTH].try_into().expect("a row of the table")
        });
        for (block, cells) in trace.cells.iter_mut().enumerate() {
            let part = |part: usize| &self.weights[matrix(block, part)];
            for (position, cell) in cells.iter_mut().enumerate() {
                cell.stream = streams[position];
                cell.query_raw = apply(part(0), &cell.stream);
                cell.key_raw = apply(part(1), &cell.stream);
                cell.value = apply(part(2), &cell.stream);
                cell.query = self.turned(&cell.query_raw, position);
                cell.key = self.turned(&cell.key_raw, position);
            }
            for position in 0..POSITIONS {
                let mut mixed = [0.0; WIDTH];
                for head in 0..HEADS {
                    let channels = head * HEAD..(head + 1) * HEAD;
                    let factor = self.weights[DECAYED + block * HEADS + head] * Self::sharpness(position);
                    let mut products = [0.0; POSITIONS];
                    for (seen, product) in products.iter_mut().enumerate().take(position + 1) {
                        *product = dot(&cells[position].query[channels.clone()], &cells[seen].key[channels.clone()]);
                    }
                    let top = (0..=position).map(|seen| factor * products[seen]).fold(f64::NEG_INFINITY, f64::max);
                    let mut shares = [0.0; POSITIONS];
                    for seen in 0..=position {
                        shares[seen] = (factor * products[seen] - top).exp();
                    }
                    let total: f64 = shares.iter().sum();
                    shares.iter_mut().for_each(|share| *share /= total);
                    for seen in 0..=position {
                        add_scaled(&mut mixed[channels.clone()], shares[seen], &cells[seen].value[channels.clone()]);
                    }
                    cells[position].shares[head] = shares;
                    cells[position].products[head] = products;
                }
                let cell = &mut cells[position];
                cell.mixed = mixed;
                cell.attended = apply(part(3), &cell.mixed);
                let mut write = cell.attended;
                normalize(&mut write, ROW_EPSILON);
                cell.middle = cell.stream;
                add_scaled(&mut cell.middle, scale, &write);
                cell.inputs = apply(part(4), &cell.middle);
                cell.units = cell.inputs.map(|input| input / (1.0 + (-input).exp()));
                cell.written = apply(part(5), &cell.units);
                write = cell.written;
                normalize(&mut write, ROW_EPSILON);
                streams[position] = cell.middle;
                add_scaled(&mut streams[position], scale, &write);
            }
        }
        trace.last = streams[POSITIONS - 1];
        for (score, row) in trace.scores.iter_mut().zip(self.table.chunks_exact(WIDTH)) {
            *score = dot(row, &trace.last);
        }
    }

    /// Writes to `gradient` the gradient of the function of the scores of the last `forward` whose slope in them is `slopes`.
    pub fn backward(&self, tokens: [usize; POSITIONS], trace: &Trace, slopes: &[f64; PRIME], gradient: &mut [f64]) {
        let scale = Self::write_scale();
        gradient.fill(0.0);
        let mut upstream = [[0.0; WIDTH]; POSITIONS];
        let mut table = vec![0.0; PRIME * WIDTH];
        for ((row, slope_row), &slope) in self.table.chunks_exact(WIDTH).zip(table.chunks_exact_mut(WIDTH)).zip(slopes)
        {
            if slope != 0.0 {
                add_scaled(&mut upstream[POSITIONS - 1], slope, row);
                add_scaled(slope_row, slope, &trace.last);
            }
        }
        let (decayed, free) = gradient.split_at_mut(DECAYED);
        let (gains, offsets) = free.split_at_mut(LAYERS * HEADS);
        for (block, cells) in trace.cells.iter().enumerate().rev() {
            let part = |part: usize| &self.weights[matrix(block, part)];
            let mut queries = [[0.0; WIDTH]; POSITIONS];
            let mut keys = [[0.0; WIDTH]; POSITIONS];
            let mut values = [[0.0; WIDTH]; POSITIONS];
            for (position, cell) in cells.iter().enumerate() {
                let mut write = upstream[position].map(|slope| scale * slope);
                normalize_back(&cell.written, ROW_EPSILON, &mut write);
                let mut units = [0.0; WIDTH];
                apply_back(part(5), &mut decayed[matrix(block, 5)], &cell.units, &write, &mut units);
                for (unit, &input) in units.iter_mut().zip(&cell.inputs) {
                    let open = 1.0 / (1.0 + (-input).exp());
                    *unit *= open * (1.0 + input * (1.0 - open));
                }
                let mut middle = upstream[position];
                apply_back(part(4), &mut decayed[matrix(block, 4)], &cell.middle, &units, &mut middle);
                write = middle.map(|slope| scale * slope);
                normalize_back(&cell.attended, ROW_EPSILON, &mut write);
                let mut mixed = [0.0; WIDTH];
                apply_back(part(3), &mut decayed[matrix(block, 3)], &cell.mixed, &write, &mut mixed);
                upstream[position] = middle;
                for head in 0..HEADS {
                    let channels = head * HEAD..(head + 1) * HEAD;
                    let gain = self.weights[DECAYED + block * HEADS + head];
                    let by_share: [f64; POSITIONS] =
                        std::array::from_fn(|seen| dot(&mixed[channels.clone()], &cells[seen].value[channels.clone()]));
                    let mean: f64 = (0..=position).map(|seen| cell.shares[head][seen] * by_share[seen]).sum();
                    for seen in 0..=position {
                        let share = cell.shares[head][seen];
                        add_scaled(&mut values[seen][channels.clone()], share, &mixed[channels.clone()]);
                        let by_product = share * (by_share[seen] - mean) * Self::sharpness(position);
                        gains[block * HEADS + head] += by_product * cell.products[head][seen];
                        let factor = by_product * gain;
                        add_scaled(
                            &mut queries[position][channels.clone()],
                            factor,
                            &cells[seen].key[channels.clone()],
                        );
                        add_scaled(&mut keys[seen][channels.clone()], factor, &cell.query[channels.clone()]);
                    }
                }
            }
            for (position, cell) in cells.iter().enumerate() {
                self.turned_back(&cell.query_raw, &cell.query, position, &mut queries[position], offsets);
                self.turned_back(&cell.key_raw, &cell.key, position, &mut keys[position], offsets);
                let input = &mut upstream[position];
                apply_back(part(0), &mut decayed[matrix(block, 0)], &cell.stream, &queries[position], input);
                apply_back(part(1), &mut decayed[matrix(block, 1)], &cell.stream, &keys[position], input);
                apply_back(part(2), &mut decayed[matrix(block, 2)], &cell.stream, &values[position], input);
            }
        }
        for (position, &token) in tokens.iter().enumerate() {
            add_scaled(&mut table[token * WIDTH..(token + 1) * WIDTH], 1.0, &upstream[position]);
        }
        for (token, slope) in table.chunks_exact_mut(WIDTH).enumerate() {
            let row = token * WIDTH..(token + 1) * WIDTH;
            normalize_back(&self.weights[row.clone()], ROW_EPSILON, slope);
            decayed[row].copy_from_slice(slope);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The slope along a random direction is that of the function, by a quotient of differences.
    #[test]
    fn the_gradient_is_the_slope() {
        let mut state = 7u64;
        let mut draw = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as f64 / 2f64.powi(31) - 0.5
        };
        let mut weights: Vec<f64> = (0..PARAMETERS).map(|_| draw() * 0.3).collect();
        weights[DECAYED..DECAYED + LAYERS * HEADS].iter_mut().for_each(|gain| *gain += 1.0);
        let direction: Vec<f64> = (0..PARAMETERS).map(|_| draw()).collect();
        let slopes: [f64; PRIME] = std::array::from_fn(|class| (class as f64).sin());
        let tokens = [5, 17, 90];
        let value = |step: f64| {
            let moved = weights.iter().zip(&direction).map(|(weight, along)| weight + step * along).collect();
            let mut trace = Trace::new();
            Network::new(moved).forward(tokens, &mut trace);
            trace.scores.iter().zip(&slopes).map(|(score, slope)| score * slope).sum::<f64>()
        };
        let network = Network::new(weights.clone());
        let mut trace = Trace::new();
        network.forward(tokens, &mut trace);
        let mut gradient = vec![0.0; PARAMETERS];
        network.backward(tokens, &trace, &slopes, &mut gradient);
        // Each group of the numbers by itself, so that no error hides behind a larger one.
        for range in [
            0..PRIME * WIDTH,
            matrix(1, 0),
            matrix(1, 1),
            matrix(1, 2),
            matrix(1, 3),
            matrix(2, 4),
            matrix(2, 5),
            DECAYED..DECAYED + 16,
            DECAYED + 16..PARAMETERS,
        ] {
            let masked: Vec<f64> =
                (0..PARAMETERS).map(|at| if range.contains(&at) { direction[at] } else { 0.0 }).collect();
            let along = |step: f64| {
                let moved = weights.iter().zip(&masked).map(|(weight, along)| weight + step * along).collect();
                let mut trace = Trace::new();
                Network::new(moved).forward(tokens, &mut trace);
                trace.scores.iter().zip(&slopes).map(|(score, slope)| score * slope).sum::<f64>()
            };
            let measured = (along(1e-5) - along(-1e-5)) / 2e-5;
            let told: f64 = gradient.iter().zip(&masked).map(|(slope, along)| slope * along).sum();
            assert!((measured - told).abs() < 1e-6 * (1.0 + told.abs()), "{range:?}: {measured} {told}");
        }
        assert!(value(0.0).is_finite());
    }
}
