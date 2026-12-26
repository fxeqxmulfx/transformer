//! The residual stream of a saved model in FP32 on the processor, one position of a window at a time. As the
//! attention is causal, a position sees the earlier ones only by their keys and values, so those can be
//! computed once, or taken from another window.

use crate::model::{P, QK_EPS, ROW_EPS, Shape};

pub(super) struct Network {
    pub(super) shape: Shape,
    weights: Vec<f32>,
    /// The normalized rows of the table.
    rows: Vec<f32>,
    /// The turn of each band at position 1.
    frequency: Vec<f32>,
    /// SSMax's factor of each position, without the gain.
    ssmax: Vec<f32>,
}

/// The turned keys and the values of one position, `layers × width` each.
#[derive(Clone)]
pub(super) struct Memory {
    keys: Vec<f32>,
    values: Vec<f32>,
}

/// One position of a window: its stream after the table and after each write, `(2 layers + 1) × width`, and
/// what later positions see of it.
pub(super) struct Place {
    pub(super) states: Vec<f32>,
    pub(super) memory: Memory,
}

/// `⟨left, right⟩`, summed in 16 lanes.
fn dot(left: &[f32], right: &[f32]) -> f32 {
    let mut lanes = [0f32; 16];
    let (left, right) = (left.chunks_exact(16), right.chunks_exact(16));
    let rest: f32 = left.remainder().iter().zip(right.remainder()).map(|(one, other)| one * other).sum();
    for (left, right) in left.zip(right) {
        for lane in 0..16 {
            lanes[lane] += left[lane] * right[lane];
        }
    }
    lanes.iter().sum::<f32>() + rest
}

fn normalize(row: &mut [f32], epsilon: f64) {
    let scale = (f64::from(dot(row, row)) / row.len() as f64 + epsilon).sqrt().recip() as f32;
    row.iter_mut().for_each(|value| *value *= scale);
}

impl Network {
    pub(super) fn new(shape: Shape, weights: Vec<f32>) -> Self {
        let mut rows = weights[..shape.tokens * shape.width].to_vec();
        rows.chunks_mut(shape.width).for_each(|row| normalize(row, ROW_EPS));
        let offsets = &weights[shape.offsets()..];
        let turn = |(base, &offset): (&f64, &f32)| (base * f64::from(offset).exp()) as f32;
        let frequency = shape.base().iter().zip(offsets).map(turn).collect();
        let ssmax = shape.ssmax().iter().map(|&factor| factor as f32).collect();
        Network { shape, weights, rows, frequency, ssmax }
    }

    fn apply(&self, at: usize, inputs: &[f32], outputs: usize) -> Vec<f32> {
        let matrix = &self.weights[at..at + outputs * inputs.len()];
        matrix.chunks_exact(inputs.len()).map(|row| dot(row, inputs)).collect()
    }

    /// The heads of `projected`, each normalized, then turned by the angles of `position`.
    fn turned(&self, mut projected: Vec<f32>, position: usize) -> Vec<f32> {
        let bands = self.shape.bands();
        for head in projected.chunks_mut(self.shape.head()) {
            normalize(head, QK_EPS);
            let (low, high) = head.split_at_mut(bands);
            for band in 0..bands {
                let (sine, cosine) = (position as f32 * self.frequency[band]).sin_cos();
                (low[band], high[band]) =
                    (low[band] * cosine - high[band] * sine, high[band] * cosine + low[band] * sine);
            }
        }
        projected
    }

    /// Position `position` of a window, where `token` stands after positions that left the memories `earlier`.
    pub(super) fn place(&self, token: usize, position: usize, earlier: &[&Memory]) -> Place {
        let Shape { width, heads, ffn, layers, activation, .. } = self.shape;
        let (head, gamma) = (self.shape.head(), self.shape.gamma() as f32);
        let mut stream = self.rows[token * width..][..width].to_vec();
        let mut states = stream.clone();
        let mut memory = Memory { keys: Vec::new(), values: Vec::new() };
        for layer in 0..layers {
            let queries = self.turned(self.apply(self.shape.q(layer), &stream, width), position);
            memory.keys.extend(self.turned(self.apply(self.shape.k(layer), &stream, width), position));
            memory.values.extend(self.apply(self.shape.v(layer), &stream, width));
            let mut mixed = vec![0f32; width];
            for number in 0..heads {
                let gain = self.weights[self.shape.gains() + layer * heads + number] * self.ssmax[position];
                let query = &queries[number * head..][..head];
                let at = layer * width + number * head;
                let seen: Vec<&Memory> = earlier.iter().copied().chain([&memory]).collect();
                let scores: Vec<f32> = seen.iter().map(|one| gain * dot(query, &one.keys[at..][..head])).collect();
                let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let total: f32 = scores.iter().map(|score| (score - top).exp()).sum();
                for (one, score) in seen.iter().zip(&scores) {
                    let share = (score - top).exp() / total;
                    let to = &mut mixed[number * head..][..head];
                    to.iter_mut().zip(&one.values[at..][..head]).for_each(|(to, value)| *to += share * value);
                }
            }
            let mut write = self.apply(self.shape.out(layer), &mixed, width);
            normalize(&mut write, ROW_EPS);
            stream.iter_mut().zip(&write).for_each(|(value, one)| *value += gamma * one);
            states.extend_from_slice(&stream);
            let mut units = self.apply(self.shape.up(layer), &stream, ffn);
            units.iter_mut().for_each(|unit| *unit = activation.of(f64::from(*unit)) as f32);
            let mut write = self.apply(self.shape.down(layer), &units, width);
            normalize(&mut write, ROW_EPS);
            stream.iter_mut().zip(&write).for_each(|(value, one)| *value += gamma * one);
            states.extend_from_slice(&stream);
        }
        Place { states, memory }
    }

    /// The 97 scores that the last state of `place` gives.
    pub(super) fn scores(&self, place: &Place) -> Vec<f32> {
        let width = self.shape.width;
        let last = &place.states[place.states.len() - width..];
        self.rows.chunks_exact(width).take(P).map(|row| dot(row, last)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::initial;
    use crate::model::trace;

    /// The states are those of the binary64 reference.
    #[test]
    fn the_places_are_the_reference() {
        let shape = Shape::new(32, 2, 64, 3);
        let mut weights = initial(5, shape);
        weights[shape.gains()..shape.offsets()].iter_mut().enumerate().for_each(|(at, gain)| *gain = 1.0 + at as f32);
        weights[shape.offsets()..].iter_mut().enumerate().for_each(|(at, offset)| *offset = 0.1 * at as f32);
        let wide: Vec<f64> = weights.iter().map(|&weight| f64::from(weight)).collect();
        let network = Network::new(shape, weights);
        for window in [[5u32, 17, 80], [0, 96, 0]] {
            let reference = trace(&wide, shape, &window);
            let mut memories: Vec<Memory> = Vec::new();
            for (position, &token) in window.iter().enumerate() {
                let place = network.place(token as usize, position, &memories.iter().collect::<Vec<_>>());
                for (write, state) in place.states.chunks(shape.width).enumerate() {
                    for (one, other) in state.iter().zip(&reference.states[write][position]) {
                        assert!((f64::from(*one) - other).abs() < 2e-5, "write {write}: {one} against {other}");
                    }
                }
                memories.push(place.memory);
            }
        }
    }
}
