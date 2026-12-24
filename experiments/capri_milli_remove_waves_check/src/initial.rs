//! The initial weights that `capri_milli_v3.cu` draws from a seed, which its runs did not keep: `initial` of
//! `capri_milli_v2.cu` with the generators of the C++ library it was built with (`std::mt19937_64`, and
//! `std::normal_distribution` of libstdc++, Marsaglia's polar method).

use crate::network::{BANDS, BLOCKS, HEADS, PARAMETERS, UNITS, WIDTH};
use crate::task::MODULUS;

const STATE: usize = 312;

/// `std::mt19937_64`.
struct Twister {
    state: [u64; STATE],
    next: usize,
}

impl Twister {
    fn new(seed: u64) -> Self {
        let mut state = [seed; STATE];
        for index in 1..STATE {
            let last = state[index - 1];
            state[index] = 6_364_136_223_846_793_005u64.wrapping_mul(last ^ (last >> 62)).wrapping_add(index as u64);
        }
        Self { state, next: STATE }
    }

    fn draw(&mut self) -> u64 {
        if self.next == STATE {
            for index in 0..STATE {
                let joined = (self.state[index] & !0x7fff_ffff) | (self.state[(index + 1) % STATE] & 0x7fff_ffff);
                let twist = if joined & 1 == 1 { 0xb502_6f5a_a966_19e9 } else { 0 };
                self.state[index] = self.state[(index + 156) % STATE] ^ (joined >> 1) ^ twist;
            }
            self.next = 0;
        }
        let mut value = self.state[self.next];
        self.next += 1;
        value ^= (value >> 29) & 0x5555_5555_5555_5555;
        value ^= (value << 17) & 0x71d6_7fff_eda6_0000;
        value ^= (value << 37) & 0xfff7_eee0_0000_0000;
        value ^ (value >> 43)
    }
}

/// `std::normal_distribution<double>(0, 1)` of libstdc++.
struct Normal {
    twister: Twister,
    saved: Option<f64>,
}

impl Normal {
    fn draw(&mut self) -> f64 {
        if let Some(saved) = self.saved.take() {
            return saved;
        }
        loop {
            let mut uniform = || 2.0 * (self.twister.draw() as f64 / 2f64.powi(64)) - 1.0;
            let (first, second) = (uniform(), uniform());
            let square = first * first + second * second;
            if square <= 1.0 && square != 0.0 {
                let factor = (-2.0 * square.ln() / square).sqrt();
                self.saved = Some(first * factor);
                return second * factor;
            }
        }
    }
}

/// The nearest BF16 value, ties to even.
fn rounded(value: f32) -> f32 {
    let bits = value.to_bits();
    let up = (bits & 0xffff) + ((bits >> 16) & 1) > 0x8000;
    f32::from_bits((bits & 0xffff_0000).wrapping_add(u32::from(up) << 16))
}

/// The weights before the first update of a run of `capri_milli_v3.cu` with `seed`, in its file's order.
pub fn initial(seed: u64) -> Vec<f32> {
    let mut normal = Normal { twister: Twister::new(seed), saved: None };
    let mut weights = Vec::with_capacity(PARAMETERS);
    let mut draw = |count: usize, inputs: usize| {
        weights.extend((0..count).map(|_| rounded((normal.draw() / (inputs as f64).sqrt()) as f32)));
    };
    draw(MODULUS * WIDTH, WIDTH);
    for _ in 0..BLOCKS {
        draw(4 * WIDTH * WIDTH + UNITS * WIDTH, WIDTH);
        draw(WIDTH * UNITS, UNITS);
    }
    weights.extend([0.0; BANDS]);
    weights.extend([1.0; BLOCKS * HEADS]);
    weights
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The 10,000th draw of `std::mt19937_64` from its default seed 5489 is fixed by the C++ standard.
    #[test]
    fn the_generator_is_that_of_the_standard() {
        let mut twister = Twister::new(5489);
        let last = (0..10_000).map(|_| twister.draw()).last();
        assert_eq!(last, Some(9_981_545_732_273_789_042));
    }

    #[test]
    fn the_weights_have_the_right_sizes() {
        let weights = initial(0);
        assert_eq!(weights.len(), PARAMETERS);
        let table = &weights[..MODULUS * WIDTH];
        let square: f32 = table.iter().map(|value| value * value).sum::<f32>() / table.len() as f32;
        assert!((square * WIDTH as f32 - 1.0).abs() < 0.05);
    }
}
