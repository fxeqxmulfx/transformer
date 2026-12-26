//! The gradient of the mean loss of many windows at once in FP32, for training. The rows of all matrices here are first the
//! windows' first positions, then their second and then their third ones.

use crate::network::{
    BANDS, DECAYED, HEAD, HEAD_EPSILON, HEADS, LAYERS, Network, PARAMETERS, POSITIONS, ROW_EPSILON, WIDTH, matrix,
};
use crate::task::{PRIME, Triple};

/// The windows of a pack.
pub const PACK: usize = 64;
const ROWS: usize = POSITIONS * PACK;
/// A pack without a gradient for windows whose residuals are all below this.
const FAINT: f32 = 1e-7;

type Matrix = Vec<f32>;

fn empty(rows: usize) -> Matrix {
    vec![0.0; rows * WIDTH]
}

/// Adds `left · right` to `sum`, all of `WIDTH` columns. `entry(row, inner)` is an entry of `left`.
fn add_product(sum: &mut [f32], right: &[f32], entry: impl Fn(usize, usize) -> f32) {
    const TOGETHER: usize = 6;
    const LANES: usize = 16;
    for (group, rows) in sum.chunks_mut(TOGETHER * WIDTH).enumerate() {
        let count = rows.len() / WIDTH;
        for column in (0..WIDTH).step_by(LANES) {
            let mut kept = [[0f32; LANES]; TOGETHER];
            for (inner, line) in right.chunks_exact(WIDTH).enumerate() {
                let part: &[f32; LANES] = line[column..column + LANES].try_into().expect("a part of a row");
                for (row, kept) in kept.iter_mut().enumerate().take(count) {
                    let factor = entry(group * TOGETHER + row, inner);
                    for lane in 0..LANES {
                        kept[lane] = factor.mul_add(part[lane], kept[lane]);
                    }
                }
            }
            for (row, kept) in kept.iter().enumerate().take(count) {
                for (target, more) in rows[row * WIDTH + column..][..LANES].iter_mut().zip(kept) {
                    *target += more;
                }
            }
        }
    }
}

fn dot(left: &[f32], right: &[f32]) -> f32 {
    const LANES: usize = 16;
    let mut sums = [0f32; LANES];
    for (left, right) in left.chunks_exact(LANES).zip(right.chunks_exact(LANES)) {
        for lane in 0..LANES {
            sums[lane] = left[lane].mul_add(right[lane], sums[lane]);
        }
    }
    sums.iter().sum()
}

fn add_scaled(target: &mut [f32], factor: f32, source: &[f32]) {
    target.iter_mut().zip(source).for_each(|(target, source)| *target = factor.mul_add(*source, *target));
}

fn scale_of(row: &[f32], epsilon: f64) -> f32 {
    (dot(row, row) / row.len() as f32 + epsilon as f32).sqrt().recip()
}

fn normalize_back(row: &[f32], epsilon: f64, slope: &mut [f32]) {
    let scale = scale_of(row, epsilon);
    let along = dot(row, slope) * scale * scale / row.len() as f32;
    slope.iter_mut().zip(row).for_each(|(slope, number)| *slope = scale * (*slope - along * number));
}

/// What the backward pass needs of one block.
struct Layer {
    stream: Matrix,
    raw: [Matrix; 2],
    turned: [Matrix; 2],
    values: Matrix,
    shares: Vec<[f32; POSITIONS]>,
    products: Vec<[f32; POSITIONS]>,
    mixed: Matrix,
    attended: Matrix,
    middle: Matrix,
    inputs: Matrix,
    units: Matrix,
    written: Matrix,
}

/// The weights as the products read them.
pub struct Pass {
    weights: Matrix,
    /// The matrices with their rows and columns exchanged, where they stand in the weights.
    turned: Matrix,
    table: Matrix,
    table_turned: Matrix,
    angles: [[(f32, f32, f32); BANDS]; POSITIONS],
}

/// The row of a position of a window.
fn row(position: usize, window: usize) -> usize {
    position * PACK + window
}

impl Pass {
    pub fn new(network: &Network) -> Self {
        let weights: Matrix = network.weights.iter().map(|&number| number as f32).collect();
        let mut turned = weights[..DECAYED].to_vec();
        for block in 0..LAYERS {
            for part in 0..6 {
                let place = matrix(block, part);
                let (from, to) = (&weights[place.clone()], &mut turned[place]);
                for output in 0..WIDTH {
                    for input in 0..WIDTH {
                        to[input * WIDTH + output] = from[output * WIDTH + input];
                    }
                }
            }
        }
        let table: Matrix = network.table.iter().map(|&number| number as f32).collect();
        // Padded to `WIDTH` classes; the last of them are no classes.
        let mut table_turned = empty(WIDTH);
        for class in 0..PRIME {
            for channel in 0..WIDTH {
                table_turned[channel * WIDTH + class] = table[class * WIDTH + channel];
            }
        }
        let angles =
            network.angles.map(|angles| angles.map(|angle| (angle as f32, angle.sin() as f32, angle.cos() as f32)));
        Self { weights, turned, table, table_turned, angles }
    }

    /// `rows · matrixᵀ`, the matrix applied to each row.
    fn apply(&self, block: usize, part: usize, rows: &[f32]) -> Matrix {
        let mut written = empty(ROWS);
        add_product(&mut written, &self.turned[matrix(block, part)], |row, inner| rows[row * WIDTH + inner]);
        written
    }

    fn turn(&self, raw: &[f32]) -> Matrix {
        let mut turned = raw.to_vec();
        for (at, head) in turned.chunks_exact_mut(HEAD).enumerate() {
            let scale = scale_of(head, HEAD_EPSILON);
            let (left, right) = head.split_at_mut(BANDS);
            for (band, &(_, sine, cosine)) in self.angles[at / (HEADS * PACK)].iter().enumerate() {
                let (old_left, old_right) = (scale * left[band], scale * right[band]);
                left[band] = old_left * cosine - old_right * sine;
                right[band] = old_right * cosine + old_left * sine;
            }
        }
        turned
    }

    fn turn_back(&self, raw: &[f32], turned: &[f32], slopes: &mut [f32], offsets: &mut [f32]) {
        for (at, slope) in slopes.chunks_exact_mut(HEAD).enumerate() {
            let now = &turned[at * HEAD..(at + 1) * HEAD];
            let (left, right) = slope.split_at_mut(BANDS);
            for (band, &(angle, sine, cosine)) in self.angles[at / (HEADS * PACK)].iter().enumerate() {
                offsets[band] += angle * (right[band] * now[band] - left[band] * now[BANDS + band]);
                let (new_left, new_right) = (left[band], right[band]);
                left[band] = new_left * cosine + new_right * sine;
                right[band] = new_right * cosine - new_left * sine;
            }
            normalize_back(&raw[at * HEAD..(at + 1) * HEAD], HEAD_EPSILON, slope);
        }
    }

    fn sharpness(position: usize) -> f32 {
        ((position as f64 + std::f64::consts::E).ln() / (HEAD as f64).sqrt()) as f32
    }

    fn add_write(stream: &[f32], write: &[f32]) -> Matrix {
        let mut next = stream.to_vec();
        for (next, write) in next.chunks_exact_mut(WIDTH).zip(write.chunks_exact(WIDTH)) {
            add_scaled(next, scale_of(write, ROW_EPSILON) / (2.0 * LAYERS as f32).sqrt(), write);
        }
        next
    }

    fn write_back(written: &[f32], upstream: &[f32]) -> Matrix {
        let mut slopes: Matrix = upstream.iter().map(|slope| slope / (2.0 * LAYERS as f32).sqrt()).collect();
        for (slope, written) in slopes.chunks_exact_mut(WIDTH).zip(written.chunks_exact(WIDTH)) {
            normalize_back(written, ROW_EPSILON, slope);
        }
        slopes
    }

    fn block(&self, block: usize, stream: Matrix) -> (Matrix, Layer) {
        let raw = [self.apply(block, 0, &stream), self.apply(block, 1, &stream)];
        let turned = [self.turn(&raw[0]), self.turn(&raw[1])];
        let values = self.apply(block, 2, &stream);
        let mut mixed = empty(ROWS);
        let mut shares = vec![[0.0; POSITIONS]; ROWS * HEADS];
        let mut products = shares.clone();
        for position in 0..POSITIONS {
            for window in 0..PACK {
                for head in 0..HEADS {
                    let place = |position: usize| row(position, window) * WIDTH + head * HEAD;
                    let own = place(position);
                    let factor = self.weights[DECAYED + block * HEADS + head] * Self::sharpness(position);
                    let (mut product, mut share) = ([0.0; POSITIONS], [0.0; POSITIONS]);
                    for seen in 0..=position {
                        product[seen] = dot(&turned[0][own..own + HEAD], &turned[1][place(seen)..place(seen) + HEAD]);
                    }
                    let top = (0..=position).map(|seen| factor * product[seen]).fold(f32::NEG_INFINITY, f32::max);
                    for seen in 0..=position {
                        share[seen] = (factor * product[seen] - top).exp();
                    }
                    let total: f32 = share.iter().sum();
                    share.iter_mut().for_each(|share| *share /= total);
                    for seen in 0..=position {
                        add_scaled(&mut mixed[own..own + HEAD], share[seen], &values[place(seen)..place(seen) + HEAD]);
                    }
                    shares[row(position, window) * HEADS + head] = share;
                    products[row(position, window) * HEADS + head] = product;
                }
            }
        }
        let attended = self.apply(block, 3, &mixed);
        let middle = Self::add_write(&stream, &attended);
        let inputs = self.apply(block, 4, &middle);
        let units: Matrix = inputs.iter().map(|&input| input / (1.0 + (-input).exp())).collect();
        let written = self.apply(block, 5, &units);
        let next = Self::add_write(&middle, &written);
        (next, Layer { stream, raw, turned, values, shares, products, mixed, attended, middle, inputs, units, written })
    }

    /// Adds to `gradient` that of the sum of the losses of the `PACK` windows.
    pub fn add_gradient(&self, windows: &[Triple], gradient: &mut [f32]) {
        assert_eq!((windows.len(), gradient.len()), (PACK, PARAMETERS));
        let mut stream = empty(ROWS);
        for (window, triple) in windows.iter().enumerate() {
            for position in 0..POSITIONS {
                let at = row(position, window) * WIDTH;
                stream[at..at + WIDTH].copy_from_slice(&self.table[triple[position] * WIDTH..][..WIDTH]);
            }
        }
        let mut layers = Vec::with_capacity(LAYERS);
        for block in 0..LAYERS {
            let (next, layer) = self.block(block, stream);
            layers.push(layer);
            stream = next;
        }
        let last = &stream[row(POSITIONS - 1, 0) * WIDTH..];
        let mut scores = empty(PACK);
        add_product(&mut scores, &self.table_turned, |row, inner| last[row * WIDTH + inner]);
        let mut heaviest = 0f32;
        for (scores, triple) in scores.chunks_exact_mut(WIDTH).zip(windows) {
            scores[PRIME..].fill(0.0);
            let classes = &mut scores[..PRIME];
            let top = classes.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            classes.iter_mut().for_each(|score| *score = (*score - top).exp());
            let total: f32 = classes.iter().sum();
            classes.iter_mut().for_each(|score| *score /= total);
            classes[triple[3]] = 0.0;
            let residual: f32 = classes.iter().sum();
            classes[triple[3]] = -residual;
            heaviest = heaviest.max(residual);
        }
        if heaviest < FAINT {
            return;
        }
        let mut table = empty(PRIME);
        add_product(&mut table, last, |class, window| scores[window * WIDTH + class]);
        let mut upstream = empty(ROWS);
        let mut padded = self.table.clone();
        padded.resize(WIDTH * WIDTH, 0.0);
        add_product(&mut upstream[row(POSITIONS - 1, 0) * WIDTH..], &padded, |row, class| scores[row * WIDTH + class]);
        let (decayed, free) = gradient.split_at_mut(DECAYED);
        let (gains, offsets) = free.split_at_mut(LAYERS * HEADS);
        for (block, layer) in layers.iter().enumerate().rev() {
            // What the slopes of an output give the matrix and its input.
            let mut back = |part: usize, slopes: &[f32], read: &[f32], input: &mut [f32]| {
                add_product(&mut decayed[matrix(block, part)], read, |output, row| slopes[row * WIDTH + output]);
                add_product(input, &self.weights[matrix(block, part)], |row, output| slopes[row * WIDTH + output]);
            };
            let mut units = empty(ROWS);
            back(5, &Self::write_back(&layer.written, &upstream), &layer.units, &mut units);
            for (unit, &input) in units.iter_mut().zip(&layer.inputs) {
                let open = 1.0 / (1.0 + (-input).exp());
                *unit *= open * (1.0 + input * (1.0 - open));
            }
            back(4, &units, &layer.middle, &mut upstream);
            let mut mixed = empty(ROWS);
            back(3, &Self::write_back(&layer.attended, &upstream), &layer.mixed, &mut mixed);
            let (mut queries, mut keys, mut values) = (empty(ROWS), empty(ROWS), empty(ROWS));
            for position in 0..POSITIONS {
                for window in 0..PACK {
                    for head in 0..HEADS {
                        let place = |position: usize| row(position, window) * WIDTH + head * HEAD;
                        let own = place(position)..place(position) + HEAD;
                        let at = row(position, window) * HEADS + head;
                        let (share, product) = (&layer.shares[at], &layer.products[at]);
                        let slope = &mixed[own.clone()];
                        let by_share: [f32; POSITIONS] =
                            std::array::from_fn(|seen| dot(slope, &layer.values[place(seen)..place(seen) + HEAD]));
                        let mean: f32 = (0..=position).map(|seen| share[seen] * by_share[seen]).sum();
                        let gain = self.weights[DECAYED + block * HEADS + head];
                        for seen in 0..=position {
                            let other = place(seen)..place(seen) + HEAD;
                            add_scaled(&mut values[other.clone()], share[seen], slope);
                            let by_product = share[seen] * (by_share[seen] - mean) * Self::sharpness(position);
                            gains[block * HEADS + head] += by_product * product[seen];
                            let factor = by_product * gain;
                            add_scaled(&mut queries[own.clone()], factor, &layer.turned[1][other.clone()]);
                            add_scaled(&mut keys[other], factor, &layer.turned[0][own.clone()]);
                        }
                    }
                }
            }
            self.turn_back(&layer.raw[0], &layer.turned[0], &mut queries, offsets);
            self.turn_back(&layer.raw[1], &layer.turned[1], &mut keys, offsets);
            back(0, &queries, &layer.stream, &mut upstream);
            back(1, &keys, &layer.stream, &mut upstream);
            back(2, &values, &layer.stream, &mut upstream);
        }
        for (window, triple) in windows.iter().enumerate() {
            for position in 0..POSITIONS {
                let at = row(position, window) * WIDTH;
                add_scaled(&mut table[triple[position] * WIDTH..][..WIDTH], 1.0, &upstream[at..at + WIDTH]);
            }
        }
        for (token, slope) in table.chunks_exact_mut(WIDTH).enumerate() {
            let place = token * WIDTH..(token + 1) * WIDTH;
            normalize_back(&self.weights[place.clone()], ROW_EPSILON, slope);
            add_scaled(&mut decayed[place], 1.0, slope);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::measure::gradient;
    use crate::network::Trace;
    use crate::random::Random;

    /// The gradient of a pack is the sum of those of its windows, which `network` tests by differences.
    #[test]
    fn a_pack_is_its_windows() {
        let mut random = Random(5);
        let mut weights: Vec<f64> = (0..PARAMETERS).map(|_| 0.3 * random.normal()).collect();
        weights[DECAYED..DECAYED + LAYERS * HEADS].iter_mut().for_each(|gain| *gain += 1.0);
        let network = Network::new(weights);
        let windows: Vec<Triple> = (0..PACK).map(|_| std::array::from_fn(|_| random.below(PRIME))).collect();
        let mut together = vec![0f32; PARAMETERS];
        Pass::new(&network).add_gradient(&windows, &mut together);
        let (mut trace, mut written) = (Trace::new(), vec![0.0; PARAMETERS]);
        let mut apart = vec![0.0; PARAMETERS];
        for &window in &windows {
            gradient(&network, window, true, &mut trace, &mut written);
            apart.iter_mut().zip(&written).for_each(|(sum, slope)| *sum += slope);
        }
        let groups = (0..LAYERS).flat_map(|block| (0..6).map(move |part| matrix(block, part)));
        for group in groups.chain([0..PRIME * WIDTH, DECAYED..DECAYED + 16, DECAYED + 16..PARAMETERS]) {
            let error: f64 = group.clone().map(|at| (f64::from(together[at]) - apart[at]).powi(2)).sum();
            let size: f64 = group.clone().map(|at| apart[at].powi(2)).sum();
            assert!(size > 0.0 && error < 1e-8 * size, "{group:?}: {error:e} of {size:e}");
        }
    }
}
