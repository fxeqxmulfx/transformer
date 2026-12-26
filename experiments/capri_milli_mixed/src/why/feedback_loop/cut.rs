//! The cut of the loop: a loss whose parts see different clocks.
//!
//! Every row of scores is read by the distance `d = q − s` of the candidate from the answer, so that a clock is one
//! function of `d` for all rows. Over a batch the mean score at each distance is the profile. Its frequencies
//! `1..=48` hold two things: waves, at the few frequencies that the clock uses, and a spike at the answer, which has
//! one amplitude at all of them, the background. The clock is the waves less the background, its value at the
//! answer included.
//!
//! The residual of a row under an offset is `softmax(scores + offset) − onehot`. A cut takes it twice: `own`, of
//! the scores as they are, and `shown`, of the scores with the clock replaced. The gradient by the scores is
//! `shown + Π (own − shown)`, `Π` the projection of the batch on the clock's waves: the clock is pushed as it
//! is without the cut, and all the rest of the scores as if the clock were the one shown.

use crate::model::P;
use std::f64::consts::TAU;
use std::ops::Range;

/// The frequencies of a function of the distance, each with its mirror.
pub const FREQUENCIES: usize = P / 2;

/// A function of the distance from the answer.
pub type Profile = [f64; P];

/// `[cosine, sine]` of each 97th of a turn.
fn turns() -> &'static [[f64; 2]; P] {
    static TURNS: std::sync::OnceLock<[[f64; 2]; P]> = std::sync::OnceLock::new();
    TURNS.get_or_init(|| {
        std::array::from_fn(|step| {
            let (sine, cosine) = (TAU * step as f64 / P as f64).sin_cos();
            [cosine, sine]
        })
    })
}

/// The amplitudes `[cosine, sine]` of `profile` at each frequency from 1 to 48.
pub fn amplitudes(profile: &Profile) -> Vec<[f64; 2]> {
    let turns = turns();
    let at = |frequency: usize| {
        let mut sums = [0.0; 2];
        for (distance, value) in profile.iter().enumerate() {
            let [cosine, sine] = turns[frequency * distance % P];
            sums[0] += value * cosine * 2.0 / P as f64;
            sums[1] += value * sine * 2.0 / P as f64;
        }
        sums
    };
    (1..=FREQUENCIES).map(at).collect()
}

/// The clock's frequencies, and what turns a profile into its waves at them.
pub struct Waves {
    pub frequencies: Vec<usize>,
    /// `[cosine, sine]` of every frequency and distance.
    turns: Vec<[f64; 2]>,
}

impl Waves {
    pub fn new(frequencies: Vec<usize>) -> Self {
        let turn = |at: usize| turns()[frequencies[at / P] * (at % P) % P];
        let turns = (0..frequencies.len() * P).map(turn).collect();
        Self { frequencies, turns }
    }

    /// Every frequency: all functions of the distance but the constant ones. The clock in a profile is then all that it has beside
    /// the background, and the background the middle cosine of all, as most frequencies are not the clock's.
    pub fn all() -> Self {
        Self::new((1..=FREQUENCIES).collect())
    }

    /// The `count` frequencies of `profile` whose cosines stand furthest above the background, the largest first.
    pub fn of(profile: &Profile, count: usize) -> Self {
        let amplitudes = amplitudes(profile);
        let mut order: Vec<usize> = (1..=FREQUENCIES).collect();
        order.sort_by(|a, b| amplitudes[b - 1][0].total_cmp(&amplitudes[a - 1][0]));
        order.truncate(count);
        Self::new(order)
    }

    /// The sum of the waves of amplitudes `[cosine, sine]`.
    pub fn sum(&self, amplitudes: &[[f64; 2]]) -> Profile {
        let mut out = [0.0; P];
        for (turns, [cosine, sine]) in self.turns.chunks(P).zip(amplitudes) {
            out.iter_mut().zip(turns).for_each(|(sum, turn)| *sum += cosine * turn[0] + sine * turn[1]);
        }
        out
    }

    /// The projection of `profile` on the waves.
    pub fn projected(&self, profile: &Profile) -> Profile {
        let all = amplitudes(profile);
        self.sum(&self.frequencies.iter().map(|&frequency| all[frequency - 1]).collect::<Vec<_>>())
    }

    /// The background of `profile`: the middle cosine of the frequencies that are not the clock's, or of all if all are.
    pub fn background(&self, profile: &Profile) -> f64 {
        let all = amplitudes(profile);
        let every = self.frequencies.len() == FREQUENCIES;
        let others = (1..=FREQUENCIES).filter(|frequency| every || !self.frequencies.contains(frequency));
        let mut cosines: Vec<f64> = others.map(|frequency| all[frequency - 1][0]).collect();
        cosines.sort_by(f64::total_cmp);
        let middle = cosines.len() / 2;
        if cosines.len() % 2 == 1 { cosines[middle] } else { (cosines[middle - 1] + cosines[middle]) / 2.0 }
    }

    /// The clock in `profile`: its waves less the background.
    pub fn clock(&self, profile: &Profile) -> Profile {
        let (all, background) = (amplitudes(profile), self.background(profile));
        let above = |&frequency: &usize| [all[frequency - 1][0] - background, all[frequency - 1][1]];
        self.sum(&self.frequencies.iter().map(above).collect::<Vec<_>>())
    }
}

/// The root mean square of a profile.
pub fn size(profile: &Profile) -> f64 {
    (profile.iter().map(|value| value * value).sum::<f64>() / P as f64).sqrt()
}

/// The rows of `scores` from their answers on: entry `d` of a row is the score at the distance `d`, less the row's mean.
pub fn turned(scores: &[f32], answers: &[u32]) -> Vec<f32> {
    let mut out = vec![0.0; scores.len()];
    for ((out, row), &answer) in out.as_chunks_mut::<P>().0.iter_mut().zip(scores.chunks(P)).zip(answers) {
        let (before, after) = row.split_at(answer as usize);
        out[..after.len()].copy_from_slice(after);
        out[after.len()..].copy_from_slice(before);
        let mean = sum(out) / P as f32;
        out.iter_mut().for_each(|value| *value -= mean);
    }
    out
}

/// The rows of [`turned`] back by candidate.
pub fn turned_back(rows: &[f32], answers: &[u32]) -> Vec<f32> {
    let mut out = vec![0.0; rows.len()];
    for ((out, row), &answer) in out.chunks_mut(P).zip(rows.chunks(P)).zip(answers) {
        let (from_answer, before) = row.split_at(P - answer as usize);
        out[answer as usize..].copy_from_slice(from_answer);
        out[..answer as usize].copy_from_slice(before);
    }
    out
}

/// The sum of the rows.
fn summed(rows: &[f32]) -> Profile {
    let mut sums = [0f64; P];
    for some in rows.chunks(64 * P) {
        let mut part = [0f32; P];
        some.as_chunks::<P>().0.iter().for_each(|row| part.iter_mut().zip(row).for_each(|(sum, value)| *sum += value));
        sums.iter_mut().zip(part).for_each(|(sum, one)| *sum += f64::from(one));
    }
    sums
}

/// The sum of the rows, each with its distances shuffled by the order of its answer.
fn summed_by(rows: &[f32], answers: &[u32], shuffles: &[usize]) -> Profile {
    let mut sums = [0f64; P];
    for (row, &answer) in rows.chunks(P).zip(answers) {
        let order = &shuffles[answer as usize * P..][..P];
        row.iter().zip(order).for_each(|(&value, &to)| sums[to] += f64::from(value));
    }
    sums
}

/// The mean of the rows.
pub fn profile(rows: &[f32]) -> Profile {
    let count = (rows.len() / P) as f64;
    summed(rows).map(|sum| sum / count)
}

/// `e^x` for `x ≤ 0` to a few parts in 10⁷, in a form that vectorizes: `2^n` from the bits times a polynomial.
#[inline(always)]
fn exponential(x: f32) -> f32 {
    let x = if x < -80.0 { -80.0 } else { x };
    let turns = x * std::f32::consts::LOG2_E;
    // Adding and taking away 1.5 · 2²³ rounds to an integer.
    let shifted = turns + 12_582_912.0;
    let whole = shifted - 12_582_912.0;
    let rest = (turns - whole) * std::f32::consts::LN_2;
    // The integer is in the low bits, past those of 1.5 · 2²³.
    let power = shifted.to_bits().wrapping_sub(0x4b40_0000 - 127) << 23;
    let series = 1.0
        + rest * (1.0 + rest * (0.5 + rest * (1.0 / 6.0 + rest * (1.0 / 24.0 + rest * (1.0 / 120.0 + rest / 720.0)))));
    series * f32::from_bits(power)
}

/// Eight sums and eight tops side by side, which vectorize where one does not.
#[inline(always)]
fn sum(row: &[f32; P]) -> f32 {
    let (eights, rest) = row.as_chunks::<8>();
    let mut sums = [0f32; 8];
    eights.iter().for_each(|eight| (0..8).for_each(|at| sums[at] += eight[at]));
    sums.iter().sum::<f32>() + rest.iter().sum::<f32>()
}

#[inline(always)]
fn top(row: &[f32; P]) -> f32 {
    let (eights, rest) = row.as_chunks::<8>();
    let mut tops = [f32::NEG_INFINITY; 8];
    eights
        .iter()
        .for_each(|eight| (0..8).for_each(|at| tops[at] = if eight[at] > tops[at] { eight[at] } else { tops[at] }));
    tops.iter().chain(rest).copied().fold(f32::NEG_INFINITY, f32::max)
}

/// `softmax(row + offset) − onehot` of a row of [`turned`], into `out`, and its loss.
#[inline(always)]
fn residual(row: &[f32; P], offset: &[f32; P], out: &mut [f32; P]) -> f32 {
    (0..P).for_each(|at| out[at] = row[at] + offset[at]);
    let top = top(out);
    let answer = out[0];
    out.iter_mut().for_each(|value| *value = exponential(*value - top));
    let sum = sum(out);
    let scale = 1.0 / sum;
    out.iter_mut().for_each(|value| *value *= scale);
    out[0] -= 1.0;
    sum.ln() + top - answer
}

/// The residuals of `rows` with an offset for each, and the sum of their losses.
fn residuals<'a>(rows: &[f32], offset: impl Fn(usize) -> &'a [f32; P]) -> (Vec<f32>, f64) {
    let (mut out, mut loss) = (vec![0.0; rows.len()], 0.0);
    let (rows, _) = rows.as_chunks::<P>();
    let (outs, _) = out.as_chunks_mut::<P>();
    for (window, (row, out)) in rows.iter().zip(outs).enumerate() {
        loss += f64::from(residual(row, offset(window), out));
    }
    (out, loss)
}

/// What the parts of the scores other than the clock see of it.
pub enum Shown {
    /// The clock as it is.
    Own,
    /// This clock in place of the network's.
    Clock(Profile),
    /// The network's clock, and beside it what [`Shown::Clock`] would add to it, but with the candidates of
    /// each answer shuffled: a change of the scores of the same size that is no clock.
    Shuffled(Profile),
    /// The network's clock, and beside it these numbers on shuffled candidates: a change of a size that does not hang on
    /// the network.
    Beside(Profile),
    /// The same as [`Shown::Beside`] for the clock's own push too: a burden that all of the network sees alike.
    Burden(Profile),
    /// The clock as it is, which a spring of this strength pulls to this clock. With [`Waves::all`] no clock can grow beside it.
    Held(Profile, f64),
    /// The same spring on the scores by shuffled candidates: it puts these numbers there, which are no clock, and holds them.
    HeldBeside(Profile, f64),
    /// The network's clock, which a spring of this strength pulls to 0, while the loss is that of the scores with this clock added
    /// from outside: the relief of a clock without a clock in the weights.
    Lent(Profile, f64),
    /// The network's clock, which a spring of this strength pulls to this one, while the loss is that of the scores without any:
    /// a clock in the weights without its relief.
    Unseen(Profile, f64),
    /// The clock as it is and the answer's score higher by this number: less work and no clock.
    Lead(f64),
}

/// One batch under a cut.
pub struct Cut {
    /// The gradient by the scores, by candidate, of the mean loss.
    pub cotangents: Vec<f32>,
    /// The mean losses of the scores as they are and with the clock shown.
    pub losses: [f64; 2],
    /// The clock of the batch.
    pub clock: Profile,
}

/// A shuffle of the candidates for each answer, `97 × 97`, by distances: a bijection of the 97 distances for each. It is a
/// Latin square, `α(d) + β(s)` of two random orders: over the answers every distance goes to every place once. So
/// numbers put on shuffled candidates have the mean 0 at each distance and hold no part of any clock, nor of the spike.
pub fn shuffles(seed: u64) -> Vec<usize> {
    let mut random = crate::data::Random(seed ^ 0x6375742073687566);
    let mut order = || {
        let mut order: Vec<usize> = (0..P).collect();
        random.shuffle(&mut order);
        order
    };
    let (of_distance, of_answer) = (order(), order());
    of_answer.iter().flat_map(|by| of_distance.iter().map(move |at| (at + by) % P)).collect()
}

fn narrow(profile: &Profile) -> [f32; P] {
    profile.map(|value| value as f32)
}

/// `work` on the two halves of `windows` windows, side by side.
fn in_halves<T: Send>(windows: usize, work: impl Fn(Range<usize>) -> T + Sync) -> [T; 2] {
    let middle = (windows / 2).next_multiple_of(64).min(windows);
    std::thread::scope(|scope| {
        let first = scope.spawn(|| work(0..middle));
        let second = work(middle..windows);
        [first.join().unwrap(), second]
    })
}

/// The mean of the rows of two halves, of the sums of each.
fn joined(windows: usize, [one, other]: [&Profile; 2]) -> Profile {
    std::array::from_fn(|at| (one[at] + other[at]) / windows as f64)
}

/// The gradient of a batch of `scores`, `windows × 97` by candidate, of the right `answers`, under `shown`.
pub fn cut(waves: &Waves, shown: &Shown, shuffles: &[usize], scores: &[f32], answers: &[u32]) -> Cut {
    let windows = answers.len();
    let turned = in_halves(windows, |half| {
        let rows = turned(&scores[half.start * P..half.end * P], &answers[half.clone()]);
        let sums = if matches!(shown, Shown::HeldBeside(..)) {
            summed_by(&rows, &answers[half], shuffles)
        } else {
            summed(&rows)
        };
        (rows, sums)
    });
    let clock = waves.clock(&joined(windows, [&turned[0].1, &turned[1].1]));
    let change = |to: &Profile| -> Profile { std::array::from_fn(|at| to[at] - clock[at]) };
    let on_shuffled = |offset: Profile| -> Vec<[f32; P]> {
        let offset = narrow(&offset);
        shuffles.chunks(P).map(|order| std::array::from_fn(|at| offset[order[at]])).collect()
    };
    // The offsets that the clock's own push does not see: none, one for all rows, or one for each answer.
    let offsets = match shown {
        Shown::Own | Shown::Held(..) | Shown::HeldBeside(..) => Vec::new(),
        Shown::Clock(to) => vec![narrow(&change(to))],
        Shown::Lent(lent, _) => vec![narrow(lent)],
        Shown::Unseen(..) => vec![narrow(&change(&[0.0; P]))],
        Shown::Lead(lead) => vec![std::array::from_fn(|at| if at == 0 { *lead as f32 } else { 0.0 })],
        Shown::Shuffled(to) => on_shuffled(change(to)),
        Shown::Beside(numbers) | Shown::Burden(numbers) => on_shuffled(*numbers),
    };
    let residuals = in_halves(windows, |half| {
        let rows = &turned[usize::from(half.start > 0)].0;
        let (own, own_loss) = residuals(rows, |_| &[0f32; P]);
        if offsets.is_empty() {
            return (own, [own_loss, own_loss], [0.0; P]);
        }
        let of = |window: usize| {
            if offsets.len() == 1 { &offsets[0] } else { &offsets[answers[half.start + window] as usize] }
        };
        let (out, loss) = residuals(rows, of);
        let (own_sums, sums) = (summed(&own), summed(&out));
        (out, [own_loss, loss], std::array::from_fn(|at| own_sums[at] - sums[at]))
    });
    let pull = |to: &Profile, strength: f64| change(to).map(|value| -strength * value);
    // One push for all rows, or one for each answer.
    let pushes = match shown {
        Shown::Held(to, strength) | Shown::Unseen(to, strength) => vec![narrow(&pull(to, *strength))],
        Shown::Lent(_, strength) => vec![narrow(&pull(&[0.0; P], *strength))],
        Shown::HeldBeside(to, strength) => on_shuffled(pull(to, *strength)),
        Shown::Own | Shown::Burden(_) => vec![[0.0; P]],
        _ => vec![narrow(&waves.projected(&joined(windows, [&residuals[0].2, &residuals[1].2])))],
    };
    let scale = 1.0 / windows as f32;
    let cotangents = in_halves(windows, |half| {
        let mut out = residuals[usize::from(half.start > 0)].0.clone();
        for (row, &answer) in out.as_chunks_mut::<P>().0.iter_mut().zip(&answers[half.clone()]) {
            let push = if pushes.len() == 1 { &pushes[0] } else { &pushes[answer as usize] };
            (0..P).for_each(|at| row[at] = (row[at] + push[at]) * scale);
        }
        turned_back(&out, &answers[half])
    });
    let loss = |at: usize| (residuals[0].1[at] + residuals[1].1[at]) / windows as f64;
    Cut { cotangents: cotangents.concat(), losses: [loss(0), loss(1)], clock }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::Random;

    fn normals(seed: u64, count: usize, size: f64) -> Vec<f32> {
        Random(seed).normals(count, size)
    }

    /// Scores of a clock of `clock`, a spike of `spike` at the answer and a table of `table`, with their answers.
    fn scores(windows: usize, clock: &Profile, spike: f64, table: f64) -> (Vec<f32>, Vec<u32>) {
        let mut random = Random(17);
        let answers: Vec<u32> = (0..windows).map(|_| random.below(P) as u32).collect();
        let mut out = normals(5, windows * P, table);
        for (row, &answer) in out.chunks_mut(P).zip(&answers) {
            for (candidate, value) in row.iter_mut().enumerate() {
                let distance = (candidate + P - answer as usize) % P;
                *value += (clock[distance] + if distance == 0 { spike } else { 0.0 }) as f32;
            }
        }
        (out, answers)
    }

    fn known() -> (Waves, Profile) {
        let waves = Waves::new(vec![42, 13, 48]);
        let clock = waves.sum(&[[0.9, 0.1], [0.6, 0.0], [0.4, -0.05]]);
        (waves, clock)
    }

    /// The clock, its frequencies and the spike are read off scores that also hold a table, to the noise of the batch.
    #[test]
    fn the_clock_is_found_beside_a_spike_and_a_table() {
        let (_, clock) = known();
        let (windows, spike, table) = (2048, 6.0, 3.5);
        let (scores, answers) = scores(windows, &clock, spike, table);
        let mean = profile(&turned(&scores, &answers));
        let waves = Waves::of(&mean, 3);
        assert_eq!(waves.frequencies, vec![42, 13, 48]);
        let found = waves.clock(&mean);
        // An amplitude's error is 3.5 √(2 / (97 · 2048)) = 0.011.
        let worst = found.iter().zip(&clock).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        assert!(worst < 0.08, "{worst}");
        assert!((waves.background(&mean) - 2.0 * spike / P as f64).abs() < 0.01);
    }

    /// The residuals are those of the exact softmax, and the loss too.
    #[test]
    fn the_residuals_are_exact() {
        let (_, clock) = known();
        let (scores, answers) = scores(64, &clock, 4.0, 3.0);
        let rows = turned(&scores, &answers);
        let (out, loss) = residuals(&rows, |_| &[0f32; P]);
        let mut exact_loss = 0.0;
        for ((row, out), &answer) in scores.chunks(P).zip(turned_back(&out, &answers).chunks(P)).zip(&answers) {
            let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f64> = row.iter().map(|value| f64::from(value - top).exp()).collect();
            let sum: f64 = weights.iter().sum();
            exact_loss += sum.ln() + f64::from(top - row[answer as usize]);
            for (candidate, weight) in weights.iter().enumerate() {
                let want = weight / sum - f64::from(u8::from(candidate == answer as usize));
                assert!((f64::from(out[candidate]) - want).abs() < 2e-6, "{candidate}: {} for {want}", out[candidate]);
            }
        }
        assert!((loss - exact_loss).abs() < 1e-3);
    }

    fn mean_rows(cotangents: &[f32], answers: &[u32]) -> Profile {
        let mut sums = [0.0; P];
        for (row, &answer) in cotangents.chunks(P).zip(answers) {
            (0..P).for_each(|at| sums[at] += f64::from(row[(at + answer as usize) % P]));
        }
        sums
    }

    /// On the clock's waves the cut's gradient is that of the scores as they are, and off them that of the scores with the
    /// other clock. Shown its own clock, it is the plain gradient.
    #[test]
    fn the_cut_splits_the_gradient() {
        let (waves, clock) = known();
        let (scores, answers) = scores(512, &clock, 3.0, 2.0);
        let of = |shown: &Shown| cut(&waves, shown, &shuffles(1), &scores, &answers);
        let plain = of(&Shown::Own);
        let same = of(&Shown::Clock(plain.clock));
        let apart = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(apart(&plain.cotangents, &same.cotangents) < 1e-8);
        let blind = of(&Shown::Clock([0.0; P]));
        assert!(blind.losses[1] > blind.losses[0]);
        // By hand: the scores less the clock.
        let mut without = scores.clone();
        for (row, &answer) in without.chunks_mut(P).zip(&answers) {
            (0..P).for_each(|at| row[(at + answer as usize) % P] -= plain.clock[at] as f32);
        }
        let other = cut(&waves, &Shown::Own, &[], &without, &answers);
        assert!((other.losses[0] - blind.losses[1]).abs() < 1e-5);
        let [own, shown, both] = [&plain, &other, &blind].map(|cut| mean_rows(&cut.cotangents, &answers));
        let part = waves.projected(&both);
        let want = waves.projected(&own);
        assert!((0..P).all(|at| (part[at] - want[at]).abs() < 1e-6));
        let [rest, off] = [&both, &shown].map(|all| {
            let on = waves.projected(all);
            std::array::from_fn::<f64, P, _>(|at| all[at] - on[at])
        });
        assert!((0..P).all(|at| (rest[at] - off[at]).abs() < 1e-6));
        // Off the mean over the rows nothing changes: every row moves by one profile.
        let moves: Vec<f32> = blind.cotangents.iter().zip(&other.cotangents).map(|(a, b)| a - b).collect();
        let rows = turned(&moves, &answers);
        assert!(rows.chunks(P).all(|row| apart(row, &rows[..P]) < 1e-7));
    }

    /// `cargo test --release feedback_loop -- --ignored --nocapture`: the time of a batch on one thread.
    #[test]
    #[ignore]
    fn time_of_a_cut() {
        let (waves, clock) = known();
        let (scores, answers) = scores(2048, &clock, 3.0, 2.0);
        let orders = shuffles(1);
        for (name, shown) in
            [("own", Shown::Own), ("clock", Shown::Clock([0.0; P])), ("shuffled", Shown::Shuffled([0.0; P]))]
        {
            let start = std::time::Instant::now();
            let sum: f32 = (0..200).map(|_| cut(&waves, &shown, &orders, &scores, &answers).cotangents[5]).sum();
            println!("{name}: {:.3} ms, {sum}", start.elapsed().as_secs_f64() * 5.0);
        }
    }

    /// The shuffled offset has the size of the clock's in every row, and its mean over the answers is none.
    #[test]
    fn the_shuffles_keep_the_size() {
        let (_, clock) = known();
        let orders = shuffles(9);
        let mut mean = [0.0; P];
        for order in orders.chunks(P) {
            let mut sorted = order.to_vec();
            sorted.sort_unstable();
            assert_eq!(sorted, (0..P).collect::<Vec<_>>());
            (0..P).for_each(|at| mean[at] += clock[order[at]] / P as f64);
        }
        assert!(size(&mean) < 1e-12 * size(&clock).max(1.0), "{}", size(&mean));
    }

    /// The spring on all frequencies finds the whole clock beside the spike, and the one on shuffled candidates finds what is there.
    #[test]
    fn the_springs_see_what_they_hold() {
        let (_, clock) = known();
        let (mut scores, answers) = scores(2048, &clock, 5.0, 1.0);
        let (all, orders) = (Waves::all(), shuffles(7));
        let held = cut(&all, &Shown::Held([0.0; P], 0.5), &[], &scores, &answers);
        let worst = |a: &Profile, b: &Profile| (0..P).map(|at| (a[at] - b[at]).abs()).fold(0.0, f64::max);
        // The noise of a distance is 1 / √2048 = 0.022.
        assert!(worst(&held.clock, &clock) < 0.11, "{}", worst(&held.clock, &clock));
        let beside = |scores: &[f32], to: Profile| cut(&all, &Shown::HeldBeside(to, 0.5), &orders, scores, &answers);
        assert!(size(&beside(&scores, clock).clock) < 0.15, "{}", size(&beside(&scores, clock).clock));
        for (row, &answer) in scores.chunks_mut(P).zip(&answers) {
            let order = &orders[answer as usize * P..][..P];
            (0..P).for_each(|at| row[(at + answer as usize) % P] += clock[order[at]] as f32);
        }
        let found = beside(&scores, [0.0; P]);
        assert!(worst(&found.clock, &clock) < 0.25, "{}", worst(&found.clock, &clock));
        // Its push goes against what is there: along the numbers added the scores fall.
        let own = cut(&all, &Shown::Own, &[], &scores, &answers);
        let push: Vec<f32> = found.cotangents.iter().zip(&own.cotangents).map(|(a, b)| a - b).collect();
        let along = summed_by(&turned(&push, &answers), &answers, &orders);
        assert!((0..P).all(|at| (along[at] - 0.5 * found.clock[at]).abs() < 1e-4));
    }

    /// `scores` with `numbers` added by the distance from the answer.
    fn with(scores: &[f32], answers: &[u32], numbers: &Profile) -> Vec<f32> {
        let mut out = scores.to_vec();
        for (row, &answer) in out.chunks_mut(P).zip(answers) {
            (0..P).for_each(|at| row[(at + answer as usize) % P] += numbers[at] as f32);
        }
        out
    }

    /// The gradient of a lent clock is the plain one of the scores with that clock, and of an unseen one that of the scores
    /// without theirs, each with the spring's push on the network's own: to 0, and to the clock held.
    #[test]
    fn a_clock_is_lent_or_unseen() {
        let (_, clock) = known();
        let (scores, answers) = scores(512, &clock.map(|value| value / 2.0), 6.0, 2.0);
        let (all, spring) = (Waves::all(), 0.1);
        let of = |scores: &[f32], shown: &Shown| cut(&all, shown, &[], scores, &answers);
        let own = of(&scores, &Shown::Own).clock;
        let check = |got: Cut, seen: Vec<f32>, to: &Profile| {
            let plain = of(&seen, &Shown::Own);
            assert!((got.losses[1] - plain.losses[0]).abs() < 1e-5);
            for (window, &answer) in answers.iter().enumerate() {
                for distance in 0..P {
                    let at = window * P + (distance + answer as usize) % P;
                    let push = spring * (own[distance] - to[distance]) / answers.len() as f64;
                    assert!((f64::from(got.cotangents[at]) - f64::from(plain.cotangents[at]) - push).abs() < 1e-7);
                }
            }
        };
        check(of(&scores, &Shown::Lent(clock, spring)), with(&scores, &answers, &clock), &[0.0; P]);
        let without = with(&scores, &answers, &own.map(|value| -value));
        check(of(&scores, &Shown::Unseen(clock, spring)), without, &clock);
    }

    /// A burden is the plain gradient of the scores with the numbers added.
    #[test]
    fn a_burden_is_seen_by_all() {
        let (waves, clock) = known();
        let (scores, answers) = scores(512, &clock, 3.0, 2.0);
        let orders = shuffles(4);
        let burden = cut(&waves, &Shown::Burden(clock), &orders, &scores, &answers);
        let mut with = scores.clone();
        for (row, &answer) in with.chunks_mut(P).zip(&answers) {
            let order = &orders[answer as usize * P..][..P];
            (0..P).for_each(|at| row[(at + answer as usize) % P] += clock[order[at]] as f32);
        }
        let plain = cut(&waves, &Shown::Own, &[], &with, &answers);
        assert!((plain.losses[0] - burden.losses[1]).abs() < 1e-5);
        assert!(plain.cotangents.iter().zip(&burden.cotangents).all(|(a, b)| (a - b).abs() < 1e-8));
    }

    /// The spring's gradient is zero where the clock is the one held to, and points from it elsewhere.
    #[test]
    fn the_spring_pulls_to_the_clock_held() {
        let (waves, clock) = known();
        let (scores, answers) = scores(512, &clock, 3.0, 2.0);
        let own = cut(&waves, &Shown::Own, &[], &scores, &answers);
        let still = cut(&waves, &Shown::Held(own.clock, 0.5), &[], &scores, &answers);
        assert_eq!(own.cotangents, still.cotangents);
        let half = own.clock.map(|value| value / 2.0);
        let pulled = cut(&waves, &Shown::Held(half, 0.5), &[], &scores, &answers);
        let push =
            mean_rows(&pulled.cotangents.iter().zip(&own.cotangents).map(|(a, b)| a - b).collect::<Vec<_>>(), &answers);
        // Strength 0.5 times half the clock.
        assert!((0..P).all(|at| (push[at] - 0.25 * own.clock[at]).abs() < 1e-5));
    }
}
