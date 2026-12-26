//! `why depth hand two|three`: networks that do the task by weights written by hand, asked all 903,264 triples in binary64.
//!
//! Write `l(v)` for the logarithm of `v` to the base 5, `x = a / b` and `s = x + c`. The table's row of `v` holds a constant,
//! its logarithm and the waves `(cos, sin)(2πkv/97)` of some frequencies `k`, and one more number that makes all rows as long.
//! In every block one half of the heads looks at the position before, by the turn of LeRoPE's first band, the other half at its own.
//!
//! - *two*: 2 blocks and 192 units. Attention 1 brings `l(a)` to `b`. The first feed-forward layer sees `t = l(a) − l(b)`,
//!   one of 191 whole numbers, and any function of `x` is a function of `t`: a unit that is 0 up to a corner and a line after it
//!   for each corner, 191, and one more for the constant, write the waves of `x`. Attention 2 brings them to `c`. The second
//!   feed-forward layer adds in waves, 5 units a frequency, and writes the waves of `s`, which the rows read.
//! - *three*: 3 blocks and 128 units. Attention 1 brings `l(a) mod 3` and `l(a) mod 32`. The first feed-forward layer does the
//!   same for each of the two remainders of `l(x)`, with 5 and 63 units, and writes which remainder it is, and with 3 more whether `x` is 0. The second has a unit
//!   for each `x`, on if both remainders are its own, and writes the waves of `x`. Attention 3 and the third add as before.
//!
//! In both, the attentions also take away most of `c`'s own waves at `c`, which would vote for the answer `c`.
//!
//! With a third argument `DIR` the network is also written to `DIR` as weights of update 0, so that `why depth train LABEL --from DIR:0 --stop-at 0`
//! asks it in the arithmetic of the trainer.

use crate::Result;
use crate::data::inverses;
use crate::model::{self, P, Shape};
use std::f64::consts::{SQRT_2, TAU};

/// The steepness of the units, at which SiLU is 0 below a corner and a line above it, to `40 e^−40`.
const STEEP: f64 = 40.0;
/// Units a frequency of the addition.
const PHASES: usize = 5;
/// The window that the sizes of the writes are read off, as no size hangs on the window.
const SAMPLE: [u32; 3] = [5, 7, 11];

/// `5^j mod 97`, and the logarithm of each nonzero residue.
fn powers() -> (Vec<usize>, Vec<i64>) {
    let powers: Vec<usize> = std::iter::successors(Some(1), |power| Some(power * 5 % P)).take(P - 1).collect();
    let mut logs = vec![0; P];
    powers.iter().enumerate().for_each(|(j, &power)| logs[power] = j as i64);
    (powers, logs)
}

/// A network under construction.
struct Hand {
    shape: Shape,
    weights: Vec<f64>,
    frequencies: Vec<usize>,
}

/// A run of the stream's channels.
type Channels = std::ops::Range<usize>;

impl Hand {
    fn new(ffn: usize, layers: usize, frequencies: &[usize]) -> Self {
        let shape = Shape::new(128, 4, ffn, layers);
        Hand { shape, weights: vec![0.0; shape.parameters()], frequencies: frequencies.to_vec() }
    }

    /// The waves of `v`, `(cos, sin)` of each frequency.
    fn waves(&self, v: usize) -> Vec<f64> {
        let angle = |k: usize| TAU * (k * v % P) as f64 / P as f64;
        self.frequencies.iter().flat_map(|&k| [angle(k).cos(), angle(k).sin()]).collect()
    }

    /// The rows: 1 at channel 0, then `digits(v)`, each at most 1 by its size, times `scale`, then the channel that makes
    /// all rows as long, and the waves on `waves`.
    fn table(&mut self, digits: impl Fn(usize) -> Vec<f64>, scale: f64, waves: &Channels) {
        let (width, count) = (self.shape.width, digits(0).len());
        let height = ((width as f64 - 1.0 - scale * scale * count as f64) / self.frequencies.len() as f64).sqrt();
        for v in 0..P {
            let digits = digits(v);
            let square: f64 = digits.iter().map(|digit| digit * digit).sum();
            let wave = self.waves(v);
            let row = &mut self.weights[v * width..(v + 1) * width];
            row[0] = 1.0;
            row[1..=count].iter_mut().zip(&digits).for_each(|(to, digit)| *to = scale * digit);
            row[1 + count] = scale * (count as f64 - square).sqrt();
            row[waves.clone()].iter_mut().zip(&wave).for_each(|(to, wave)| *to = height * wave);
        }
    }

    /// The stream of the sample window at position `t` after `write` writes.
    fn state(&self, write: usize, t: usize) -> Vec<f64> {
        model::trace(&self.weights, self.shape, &SAMPLE).states[write][t].clone()
    }

    fn size(state: &[f64], channels: &Channels) -> f64 {
        state[channels.clone()].iter().map(|value| value * value).sum::<f64>().sqrt()
    }

    /// The attention of block `l`: heads 1 and 2 bring the channels `from` of the position before to `to`, and heads 3 and 4 take
    /// away `away` of the length of the channels `own`. The write has one length, `γ √width`; `from` gets what is left of it.
    fn attention(&mut self, l: usize, from: &Channels, to: &Channels, own: &Channels, away: f64) {
        let (shape, width, head) = (self.shape, self.shape.width, self.shape.head());
        // At the position before for a head that looks there, else at its own: `c`'s for all that is read of the sample.
        let at = 2 * l;
        let (before, itself) = (self.state(at, 1), self.state(at, 2));
        let length = shape.gamma() * (width as f64).sqrt();
        let brought = (length * length - away * away).sqrt();
        let mut set = |matrix: usize, output: usize, input: usize, value: f64| {
            self.weights[matrix + output * width + input] = value;
        };
        for h in 0..4 {
            set(shape.q(l), h * head, 0, 1.0);
            // The first band turns by 1 a position, so a key turned by 1 fits best the query one position on.
            let turn: f64 = if h < 2 { 1.0 } else { 0.0 };
            set(shape.k(l), h * head, 0, turn.cos());
            set(shape.k(l), h * head + head / 2, 0, turn.sin());
        }
        let (size_before, size_own) = (Hand::size(&before, from), Hand::size(&itself, own));
        for (i, (from, to)) in from.clone().zip(to.clone()).enumerate() {
            set(shape.v(l), i, from, 1.0);
            set(shape.out(l), to, i, brought / size_before);
        }
        for (i, own) in own.clone().enumerate() {
            set(shape.v(l), 2 * head + i, own, 1.0);
            set(shape.out(l), own, 2 * head + i, -away / size_own);
        }
        self.weights[shape.gains() + 4 * l..shape.gains() + 4 * (l + 1)].fill(12.0);
    }

    /// Unit `unit` of block `l` reads `inputs`, channel by channel, times [`STEEP`], and writes `outputs` over it.
    fn unit(&mut self, l: usize, unit: usize, inputs: &[(usize, f64)], outputs: &[(usize, f64)]) {
        let (shape, width) = (self.shape, self.shape.width);
        assert!(unit < shape.ffn, "unit {unit} of {}", shape.ffn);
        inputs.iter().for_each(|&(channel, value)| self.weights[shape.up(l) + unit * width + channel] += STEEP * value);
        for &(channel, value) in outputs {
            self.weights[shape.down(l) + channel * shape.ffn + unit] += value / STEEP;
        }
    }

    /// Units from `first` on that write to `to` the function `values` of `t`, the whole number that `inputs` add up to: of
    /// `t ≤ from` the value at `from`, then that of each whole number up to `from + values.len() − 1`. Gives the next free unit.
    fn function(
        &mut self,
        l: usize,
        first: usize,
        inputs: &[(usize, f64)],
        from: i64,
        values: &[Vec<f64>],
        to: &Channels,
    ) -> usize {
        let one = 1.0 / self.state(2 * l + 1, 1)[0];
        let outputs = |of: &dyn Fn(usize) -> f64| -> Vec<(usize, f64)> {
            to.clone().enumerate().map(|(i, channel)| (channel, of(i))).collect()
        };
        let constant = usize::from(values[0].iter().any(|&value| value != 0.0));
        if constant == 1 {
            self.unit(l, first, &[(0, one)], &outputs(&|i| values[0][i]));
        }
        let slope = |at: usize, i: usize| values[at + 1][i] - values[at][i];
        for corner in 0..values.len() - 1 {
            let mut reads = inputs.to_vec();
            reads.push((0, -one * (from + corner as i64) as f64));
            let bend = |i: usize| slope(corner, i) - if corner > 0 { slope(corner - 1, i) } else { 0.0 };
            self.unit(l, first + constant + corner, &reads, &outputs(&bend));
        }
        first + constant + values.len() - 1
    }

    /// The addition in block `l`: from the waves on `one` and on `other` those of the sum, on `other`.
    fn addition(&mut self, l: usize, one: &Channels, other: &Channels) {
        let state = self.state(2 * l + 1, 2);
        let each = (self.frequencies.len() as f64).sqrt();
        let (of_one, of_other) = (each / Hand::size(&state, one), each / Hand::size(&state, other));
        for k in 0..self.frequencies.len() {
            for phase in 0..PHASES {
                let angle = TAU * phase as f64 / PHASES as f64;
                let (one, other) = (one.start + 2 * k, other.start + 2 * k);
                let (cos, sin) = (angle.cos(), angle.sin());
                let reads = [
                    (one, of_one * cos),
                    (one + 1, of_one * sin),
                    (other, of_other * cos),
                    (other + 1, of_other * sin),
                ];
                self.unit(
                    l,
                    PHASES * k + phase,
                    &reads,
                    &[(other, (2.0 * angle).cos()), (other + 1, (2.0 * angle).sin())],
                );
            }
        }
    }
}

/// Channels `start` to `start + count`, and `start` moved on.
fn next(start: &mut usize, count: usize) -> Channels {
    *start += count;
    *start - count..*start
}

/// The network of two blocks.
fn two() -> Hand {
    let frequencies = [1, 5, 8, 11, 14, 16, 19, 21, 24, 26, 29, 30, 33, 35, 38, 40, 42, 44, 46, 48];
    let mut hand = Hand::new(256, 2, &frequencies);
    let (powers, logs) = powers();
    let waves = 2 * frequencies.len();
    let mut free = 1;
    let (own, before) = (next(&mut free, 2), next(&mut free, 2));
    let (table, quotient, brought) = (next(&mut free, waves), next(&mut free, waves), next(&mut free, waves));
    // 0 has no logarithm: −200 puts `t` below −96, out of the reach of the others.
    let scale = 2.0;
    let log = |v: usize| if v == 0 { -1.0 } else { logs[v] as f64 / 200.0 };
    hand.table(|v| vec![log(v)], scale, &table);
    let size = Hand::size(&hand.state(0, 2), &table);
    let length = hand.shape.gamma() * 128f64.sqrt();
    let away = (size - 0.6) / 2.0;
    assert!(away < length);
    hand.attention(0, &own, &before, &table, away);
    let state = hand.state(1, 1);
    // What one step of the logarithm is, on the channels of `a` brought to `b` and of `b`.
    let step = |channel: usize, v: u32| state[channel] / logs[v as usize] as f64;
    let reads = [(before.start, 1.0 / step(before.start, SAMPLE[0])), (own.start, -1.0 / step(own.start, SAMPLE[1]))];
    let quotients: Vec<Vec<f64>> = std::iter::once(0)
        .chain((-95i64..=95).map(|t| powers[t.rem_euclid(96) as usize]))
        .map(|x| hand.waves(x))
        .collect();
    hand.function(0, 0, &reads, -96, &quotients, &quotient);
    hand.attention(1, &quotient, &brought, &table, away);
    hand.addition(1, &brought, &table);
    hand
}

/// The network of three blocks and no more units than channels.
fn three() -> Hand {
    let frequencies = [1, 5, 9, 14, 17, 21, 24, 28, 31, 35, 38, 41, 44, 47];
    let mut hand = Hand::new(128, 3, &frequencies);
    let (_, logs) = powers();
    let waves = 2 * frequencies.len();
    let mut free = 1;
    let (own, before, remainders) = (next(&mut free, 3), next(&mut free, 3), next(&mut free, 36));
    let (table, quotient, brought) = (next(&mut free, waves), next(&mut free, waves), next(&mut free, waves));
    let parts = [(3i64, 10.0), (32, 100.0)];
    // Of 0, both remainders far below the others.
    let digit = |v: usize, (modulus, most): (i64, f64)| if v == 0 { -1.0 } else { (logs[v] % modulus) as f64 / most };
    hand.table(|v| parts.map(|part| digit(v, part)).to_vec(), 2.0, &table);
    let size = Hand::size(&hand.state(0, 2), &table);
    // Attention 2 has nothing to bring, so all of its write takes away.
    let length = hand.shape.gamma() * 128f64.sqrt();
    let away = (size - 0.6 - length) / 2.0;
    hand.attention(0, &own, &before, &table, away);
    let mut unit = 0;
    let (scale_before, scale_own) = (Hand::size(&hand.state(1, 1), &before), Hand::size(&hand.state(1, 1), &own));
    for (at, (modulus, most)) in parts.into_iter().enumerate() {
        // The channels are as long as `scale √2` in the table, for a digit of 1 a `scale`.
        let reads = [(before.start + at, most * SQRT_2 / scale_before), (own.start + at, -most * SQRT_2 / scale_own)];
        let place =
            if at == 0 { remainders.start..remainders.start + 3 } else { remainders.start + 3..remainders.start + 35 };
        // From `−modulus` on, where nothing is on; the remainder of `t` is on at each `t` above.
        let on =
            |t: i64| (0..modulus).map(|r| if t > -modulus && t.rem_euclid(modulus) == r { 1.0 } else { 0.0 }).collect();
        let values: Vec<Vec<f64>> = (-modulus..modulus).map(on).collect();
        unit = hand.function(0, unit, &reads, -modulus, &values, &place);
        if at == 0 {
            // Channel 36 says that `x` is 0: √2 up to −10, as long as the two remainders of another `x`, and 0 from −2 on.
            let values: Vec<Vec<f64>> = vec![vec![SQRT_2], vec![0.0]];
            let eighth = reads.map(|(channel, value)| (channel, value / 8.0));
            let constant = 1.0 / hand.state(1, 1)[0];
            // `t / 8 + 10 / 8` is 0 at −10 and 1 at −2.
            let shifted: Vec<(usize, f64)> = eighth.into_iter().chain([(0, constant * 10.0 / 8.0)]).collect();
            let zero = remainders.end - 1..remainders.end;
            unit = hand.function(0, unit, &shifted, 0, &values, &zero);
            // The line goes on below 0: from 1 on it is held at 0.
            let after: Vec<(usize, f64)> = shifted.iter().copied().chain([(0, -constant)]).collect();
            hand.unit(0, unit, &after, &[(zero.start, SQRT_2)]);
            unit += 1;
        }
    }
    hand.attention(1, &own, &own, &table, length);
    let state = hand.state(3, 1);
    let on = 1.0 / (Hand::size(&state, &remainders) / SQRT_2);
    let constant = 1.0 / state[0];
    for x in 0..P {
        let outputs: Vec<(usize, f64)> = quotient.clone().zip(hand.waves(x)).collect();
        if x == 0 {
            hand.unit(1, 0, &[(remainders.end - 1, on / SQRT_2)], &outputs);
        } else {
            let t = logs[x] as usize;
            let reads = [(remainders.start + t % 3, on), (remainders.start + 3 + t % 32, on), (0, -constant)];
            hand.unit(1, x, &reads, &outputs);
        }
    }
    hand.attention(2, &quotient, &brought, &table, away);
    hand.addition(2, &brought, &table);
    hand
}

/// Of the triples of `values` of `a`, how many are answered right, and the least margin of the answer over the others.
fn asked(weights: &[f64], shape: Shape, values: impl Iterator<Item = usize>) -> (usize, f64) {
    let (inverse, rows) = (inverses(), model::rows(weights, shape));
    let (mut right, mut least) = (0, f64::INFINITY);
    for a in values {
        for b in 1..P {
            for c in 0..P {
                let answer = (a * inverse[b] as usize + c) % P;
                let trace = model::trace(weights, shape, &[a as u32, b as u32, c as u32]);
                let scores = model::scores(&rows, &trace.states[2 * shape.layers][2]);
                let other = (0..P).filter(|&q| q != answer).map(|q| scores[q]).fold(f64::NEG_INFINITY, f64::max);
                right += usize::from(scores[answer] > other);
                least = least.min(scores[answer] - other);
            }
        }
    }
    (right, least)
}

/// `weights` in `dir` as `recipe --save` writes those of an update 0, in FP32.
fn write(dir: &std::path::Path, weights: &[f64], shape: Shape) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let Shape { width, heads, ffn, layers, tokens, positions, .. } = shape;
    let activation = shape.activation.name();
    std::fs::write(
        dir.join("shape.txt"),
        format!(
            "width {width} heads {heads} ffn {ffn} layers {layers} tokens {tokens} positions {positions} activation {activation} seed 0\n"
        ),
    )?;
    let bytes: Vec<u8> = weights.iter().flat_map(|&weight| (weight as f32).to_le_bytes()).collect();
    Ok(std::fs::write(dir.join("weights-0.f32"), bytes)?)
}

pub fn hand(args: &[String]) -> Result<()> {
    let hand = match args {
        [name, ..] if name == "two" => two(),
        [name, ..] if name == "three" => three(),
        _ => return Err("usage: why depth hand two|three [DIR]".into()),
    };
    let (weights, shape) = (&hand.weights, hand.shape);
    if let [_, dir] = args {
        write(std::path::Path::new(dir), weights, shape)?;
    }
    let used = |l: usize| {
        let unit = |unit: usize| {
            weights[shape.up(l) + unit * shape.width..][..shape.width].iter().any(|&weight| weight != 0.0)
        };
        (0..shape.ffn).filter(|&at| unit(at)).count()
    };
    println!("{shape:?}, units used {:?}", (0..shape.layers).map(used).collect::<Vec<_>>());
    let threads = 6;
    let parts: Vec<(usize, f64)> = std::thread::scope(|scope| {
        let part = |first: usize| scope.spawn(move || asked(weights, shape, (first..P).step_by(threads)));
        let parts: Vec<_> = (0..threads).map(part).collect();
        parts.into_iter().map(|part| part.join().expect("a part failed")).collect()
    });
    let right: usize = parts.iter().map(|part| part.0).sum();
    let least = parts.iter().map(|part| part.1).fold(f64::INFINITY, f64::min);
    println!("right {right} of {}, least margin {least:.3}", P * (P - 1) * P);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Both networks answer right on all triples of two values of `a`, 0 among them.
    #[test]
    fn the_networks_by_hand_are_right() {
        for hand in [two(), three()] {
            let (right, least) = asked(&hand.weights, hand.shape, [0, 37].into_iter());
            assert_eq!(right, 2 * 96 * 97, "{:?}: least margin {least}", hand.shape);
        }
    }
}
