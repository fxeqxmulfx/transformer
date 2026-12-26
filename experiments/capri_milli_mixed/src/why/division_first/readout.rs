//! What a linear readout finds of the quotient `x = a / b` in states of the network. The 96 · 96 pairs `(a, b)` of nonzero numbers are the square
//! of the multiplicative group, a product of two cycles of 96 by the discrete logarithms, so `log x = log a − log b`.
//!
//! The functions asked for are the characters 1 to 48 of `x` and its additive waves 1 to 48. The very same functions times a character of `b` are
//! no functions of `x` but as rough ones: what the readout finds of those, the decoy, says how much of what it finds of `x` is
//! special to `x`. A state that knows nothing of `a` and `b` together gives a little less than 0 of either.

use crate::data::Random;
use crate::model::P;
use crate::spectral::ORDER;
use std::f64::consts::TAU;

/// Pairs `(a, b)` of nonzero numbers, in the order of `log a`, then `log b`.
pub(super) const PAIRS: usize = ORDER * ORDER;
/// The character of `b` in the decoy.
pub(super) const DECOY: usize = 7;

/// `5^log` modulo 97 of each logarithm.
pub(super) fn powers() -> Vec<usize> {
    let mut power = 1;
    (0..ORDER)
        .map(|_| {
            let now = power;
            power = power * 5 % P;
            now
        })
        .collect()
}

/// `cos` and `sin` of `turns` over `period`.
fn turned(turns: usize, period: usize) -> [f32; 2] {
    let (sine, cosine) = (TAU * (turns % period) as f64 / period as f64).sin_cos();
    [cosine as f32, sine as f32]
}

fn ratio(pair: usize) -> usize {
    (pair / ORDER + ORDER - pair % ORDER) % ORDER
}

/// `states`, `width` numbers each, less their mean.
pub(super) fn centered(states: &[f32], width: usize) -> Vec<f32> {
    let count = states.len() / width;
    let mut mean = vec![0f64; width];
    for state in states.chunks_exact(width) {
        mean.iter_mut().zip(state).for_each(|(sum, &value)| *sum += f64::from(value) / count as f64);
    }
    let less = |(&value, mean): (&f32, &f64)| (f64::from(value) - mean) as f32;
    states.chunks_exact(width).flat_map(|state| state.iter().zip(&mean).map(less)).collect()
}

/// Factors the symmetric positive `matrix` of `width` as `L Lᵀ` in place, `L` below the diagonal.
fn factor(matrix: &mut [f64], width: usize) {
    for column in 0..width {
        for row in column..width {
            let known: f64 = (0..column).map(|at| matrix[row * width + at] * matrix[column * width + at]).sum();
            let rest = matrix[row * width + column] - known;
            matrix[row * width + column] =
                if row == column { rest.sqrt() } else { rest / matrix[column * width + column] };
        }
    }
}

/// `x` of `L Lᵀ x = right`.
fn solve(factor: &[f64], width: usize, right: &[f64]) -> Vec<f64> {
    let mut out = right.to_vec();
    for row in 0..width {
        let known: f64 = (0..row).map(|at| factor[row * width + at] * out[at]).sum();
        out[row] = (out[row] - known) / factor[row * width + row];
    }
    for row in (0..width).rev() {
        let known: f64 = (row + 1..width).map(|at| factor[at * width + row] * out[at]).sum();
        out[row] = (out[row] - known) / factor[row * width + row];
    }
    out
}

/// What a readout asks for: the characters 1 to 48 of the quotient, then its waves 1 to 48, all times the conjugate of a character of `b`, at each pair.
struct Asked {
    /// Of each function, its values at the logarithms of the quotient.
    functions: Vec<Vec<[f32; 2]>>,
    /// The character of `b` at its logarithms.
    twist: Vec<[f32; 2]>,
}

impl Asked {
    fn new(twist: usize) -> Self {
        let characters = (1..=ORDER / 2).map(|number| (0..ORDER).map(|log| turned(number * log, ORDER)).collect());
        let waves = (1..=ORDER / 2).map(|number| powers().iter().map(|power| turned(number * power, P)).collect());
        Asked {
            functions: characters.chain(waves).collect(),
            twist: (0..ORDER).map(|log| turned(twist * log, ORDER)).collect(),
        }
    }

    fn at(&self, pair: usize, function: usize) -> [f32; 2] {
        let ([real, imaginary], [cosine, sine]) = (self.functions[function][ratio(pair)], self.twist[pair % ORDER]);
        [real * cosine + imaginary * sine, imaginary * cosine - real * sine]
    }
}

/// The squared error of each function, and its power, on the states `asked`, of a ridge regression fitted on the states `fitted`. The state `at` is of the pair
/// `pairs[at % pairs.len()]`.
fn errors(
    states: &[f32],
    width: usize,
    pairs: &[usize],
    ask: &Asked,
    fitted: &[usize],
    asked: &[usize],
) -> [Vec<f64>; 2] {
    let state = |at: usize| &states[at * width..][..width];
    let mut spread = vec![0f64; width * width];
    let mut along = vec![0f64; 2 * ORDER * width];
    for &at in fitted {
        let one = state(at);
        for (row, &value) in one.iter().enumerate() {
            let to = &mut spread[row * width..][..=row];
            to.iter_mut().zip(one).for_each(|(sum, &other)| *sum += f64::from(value * other));
        }
        for function in 0..ORDER {
            for (part, goal) in ask.at(pairs[at % pairs.len()], function).into_iter().enumerate() {
                let to = &mut along[(2 * function + part) * width..][..width];
                to.iter_mut().zip(one).for_each(|(sum, &value)| *sum += f64::from(goal * value));
            }
        }
    }
    let ridge = 1e-4 * (0..width).map(|at| spread[at * width + at]).sum::<f64>() / width as f64 + 1e-12;
    (0..width).for_each(|at| spread[at * width + at] += ridge);
    factor(&mut spread, width);
    let readers: Vec<Vec<f32>> = along
        .chunks_exact(width)
        .map(|right| solve(&spread, width, right).into_iter().map(|value| value as f32).collect())
        .collect();
    let mut out = [vec![0f64; ORDER], vec![0f64; ORDER]];
    for &at in asked {
        for function in 0..ORDER {
            for (part, goal) in ask.at(pairs[at % pairs.len()], function).into_iter().enumerate() {
                let read: f32 =
                    readers[2 * function + part].iter().zip(state(at)).map(|(one, other)| one * other).sum();
                out[0][function] += f64::from(goal - read).powi(2);
                out[1][function] += f64::from(goal).powi(2);
            }
        }
    }
    out
}

/// `count` of the pairs, in an order drawn once for all.
pub(super) fn drawn(count: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..PAIRS).collect();
    Random(0x7265616461626c65).shuffle(&mut order);
    order.truncate(count);
    order
}

/// How well a linear readout of the states of the pairs `pairs` gives each character 1 to 48 of the quotient, then each additive wave 1 to 48, all times the conjugate of
/// the character `twist` of `b`: one minus the squared error over the function's own power, fitted on one half of the pairs and asked the other half, both ways round. 1 is a
/// perfect readout.
pub(super) fn readable(states: &[f32], width: usize, pairs: &[usize], twist: usize) -> Vec<f64> {
    let (states, ask, half) = (centered(states, width), Asked::new(twist), pairs.len() / 2);
    let halves: [Vec<usize>; 2] = [(0..half).collect(), (half..pairs.len()).collect()];
    let both =
        [[0, 1], [1, 0]].map(|[fitted, asked]| errors(&states, width, pairs, &ask, &halves[fitted], &halves[asked]));
    (0..ORDER).map(|at| 1.0 - (both[0][0][at] + both[1][0][at]) / (both[0][1][at] + both[1][1][at])).collect()
}

/// The same with states at several values of `c`, those of all `pairs` at one value after another: fitted on one half of the pairs at the first `known` values, asked the other half at the other
/// values. What it finds is of the quotient whatever `c` is. The states of each value are centered by themselves.
pub(super) fn readable_across(states: &[f32], width: usize, pairs: &[usize], known: usize, twist: usize) -> Vec<f64> {
    let (count, half) = (pairs.len(), pairs.len() / 2);
    let states: Vec<f32> = states.chunks_exact(count * width).flat_map(|one| centered(one, width)).collect();
    let values = states.len() / (count * width);
    let of = |value: usize, pairs: std::ops::Range<usize>| pairs.map(move |at| value * count + at);
    let fitted: Vec<usize> = (0..known).flat_map(|value| of(value, 0..half)).collect();
    let asked: Vec<usize> = (known..values).flat_map(|value| of(value, half..count)).collect();
    let [errors, whole] = errors(&states, width, pairs, &Asked::new(twist), &fitted, &asked);
    errors.iter().zip(&whole).map(|(error, whole)| 1.0 - error / whole).collect()
}

/// How many values of the nonzero quotient the characters 1 to 48 of `readout` tell apart that pass `mark`; all 96 as soon as an additive wave of it does.
pub(super) fn classes(readout: &[f64], mark: f64) -> usize {
    if readout[ORDER / 2..].iter().any(|&one| one >= mark) {
        return ORDER;
    }
    let passing = (1..=ORDER / 2).filter(|number| readout[number - 1] >= mark);
    let divisor = passing.fold(ORDER, |divisor, number| {
        let (mut large, mut small) = (divisor, number);
        while small > 0 {
            (large, small) = (small, large % small);
        }
        large
    });
    ORDER / divisor
}

#[cfg(test)]
mod tests {
    use super::*;

    const WIDTH: usize = 16;

    /// Noise of every pair, and `signal(pair, entry)` on top of it.
    fn states(noise: f64, signal: impl Fn(usize, usize) -> f64) -> Vec<f32> {
        let mut out = Random(9).normals(PAIRS * WIDTH, noise.max(1e-9));
        for (at, value) in out.iter_mut().enumerate() {
            *value += signal(at / WIDTH, at % WIDTH) as f32;
        }
        out
    }

    fn largest(values: &[f64]) -> f64 {
        values.iter().copied().fold(f64::NEG_INFINITY, f64::max)
    }

    /// A cosine of `turns` over `period`, laid along the entries.
    fn wave(turns: usize, period: usize, entry: usize) -> f64 {
        (TAU * (turns % period) as f64 / period as f64 + entry as f64).cos()
    }

    /// Noise says nothing of the quotient, and neither does a function of `a` plus one of `b`, whatever its size.
    #[test]
    fn nothing_is_read_where_nothing_is() {
        let of = |log: usize, entry: usize| ((log * log + 7 * entry) % 13) as f64;
        let sum = |pair: usize, entry: usize| of(pair / ORDER, entry) + 3.0 * of(pair % ORDER, entry + 5);
        for states in [states(1.0, |_, _| 0.0), states(0.0, sum)] {
            let mixed = drawn(PAIRS);
            let placed: Vec<f32> = mixed.iter().flat_map(|pair| states[pair * WIDTH..][..WIDTH].to_vec()).collect();
            assert!(largest(&readable(&placed, WIDTH, &mixed, 0)) < 0.01);
        }
    }

    /// An additive wave of the quotient is found as that wave and no other function, and tells all quotients apart.
    #[test]
    fn a_wave_of_the_quotient_is_found() {
        let (powers, pairs) = (powers(), drawn(PAIRS));
        let states = states(1e-3, |at, entry| wave(4 * powers[ratio(pairs[at])], P, entry));
        let read = readable(&states, WIDTH, &pairs, 0);
        assert!(read[ORDER / 2 + 3] > 0.99, "{}", read[ORDER / 2 + 3]);
        assert!(largest(&read[..ORDER / 2]) < 0.1 && largest(&readable(&states, WIDTH, &pairs, DECOY)) < 0.01);
        assert_eq!(classes(&read, 0.4), ORDER);
    }

    /// The character 7 of the quotient is found, as that one and no other, and so are the sign, 48, and 36; they tell 96, 2 and 8 classes of quotients
    /// apart. Times the decoy's character of `b`, a character of the quotient is no function of it.
    #[test]
    fn a_character_of_the_quotient_is_found() {
        let pairs = drawn(PAIRS);
        for (number, told) in [(7, 96), (48, 2), (36, 8)] {
            let clean = states(1e-3, |at, entry| wave(number * ratio(pairs[at]), ORDER, entry));
            let read = readable(&clean, WIDTH, &pairs, 0);
            assert!(read[number - 1] > 0.999);
            assert!((1..=48).filter(|&other| other != number).all(|other| read[other - 1] < 0.01));
            assert!(largest(&readable(&clean, WIDTH, &pairs, DECOY)) < 0.01);
            assert_eq!(classes(&read, 0.4), told);
        }
        let twisted =
            states(1e-3, |at, entry| wave(7 * ratio(pairs[at]) + (ORDER - DECOY) * (pairs[at] % ORDER), ORDER, entry));
        assert!(largest(&readable(&twisted, WIDTH, &pairs, 0)) < 0.01);
        assert!(readable(&twisted, WIDTH, &pairs, DECOY)[6] > 0.999);
        assert_eq!(classes(&vec![0.0; ORDER], 0.4), 1);
    }

    /// A function of the quotient that all values of `c` share is found across them. One laid another way at each value is found at one of them, and not
    /// across.
    #[test]
    fn a_quotient_tied_to_the_shift_is_not_read_across() {
        let (pairs, count) = (&drawn(PAIRS)[..768], 768);
        let laid = |tied: bool| -> Vec<f32> {
            let mut out = Vec::new();
            for shift in 0..6 {
                for (at, &pair) in pairs.iter().enumerate() {
                    let turn = |entry: usize| if tied { entry * (shift + 1) * (shift + 2) + 5 * shift } else { entry };
                    let noise = |entry: usize| 1e-3 * ((at * 31 + entry * 17 + shift * 7) % 11) as f64;
                    out.extend(
                        (0..WIDTH).map(|entry| (wave(5 * ratio(pair), ORDER, turn(entry)) + noise(entry)) as f32),
                    );
                }
            }
            out
        };
        for tied in [false, true] {
            let states = laid(tied);
            let one = readable(&states[..count * WIDTH], WIDTH, pairs, 0);
            let across = readable_across(&states, WIDTH, pairs, 4, 0);
            assert!(one[4] > 0.99, "{}", one[4]);
            assert!(if tied { across[4] < 0.5 } else { across[4] > 0.99 }, "{tied} {}", across[4]);
        }
    }
}
