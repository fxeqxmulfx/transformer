//! The reduced equations of the product model, near its saddles: three complex numbers for each unit and wave.
//!
//! Take the wave `l` of the quotient in the unit `i` of the division: `x`, `y` and `z` are the amplitudes of `u_i`, of `v_i`
//! turned back, and of the table's column `T_i` turned back and times `√p`. Take the wave `k` of the unit `j` of the sum: they are
//! those of `f_j`, read in directions of length 1, of `g_j` and of `w_j` turned back. Under gradient descent both obey, with
//! `*` the complex conjugate,
//!
//! `x' = push · (y z)* − decay · x`,  `y' = push · (x z)* − decay · y`,  `z' = push · (x y)* − decay · z`.
//!
//! Only the push differs: `rest / (n √p)` of the division, `n = p − 1`, and `rest · d / n` of the sum, `d` the length of the products
//! of a pair and `rest` the part of the answer that is still missing, 1 at the start. Two facts solve it while the push is constant:
//!
//! - without decay `(x, y, z)` grows without bound at the time [`wait`]`(x, y, z) / push`, a number of the start alone;
//! - with decay the same road is walked in the clock `(1 − e^(−decay · t)) / decay`, which never passes `1 / decay`. So the
//!   time is `−ln (1 − decay · wait / push) / decay`, and there is none if `decay · wait ≥ push`: [`time_of`].

use super::network::{Loss, Shape, add_product, forward, slope, transposed};
use super::task::Task;
use std::f64::consts::TAU;

/// A complex number.
pub type Complex = [f64; 2];

fn conjugate_product(left: Complex, right: Complex) -> Complex {
    [left[0] * right[0] - left[1] * right[1], -(left[0] * right[1] + left[1] * right[0])]
}

fn size(value: Complex) -> f64 {
    value[0].hypot(value[1])
}

fn moved(from: &[Complex; 3], by: f64, along: &[Complex; 3]) -> [Complex; 3] {
    std::array::from_fn(|i| std::array::from_fn(|j| from[i][j] + by * along[i][j]))
}

fn velocity(triple: &[Complex; 3]) -> [Complex; 3] {
    let [x, y, z] = *triple;
    [conjugate_product(y, z), conjugate_product(x, z), conjugate_product(x, y)]
}

/// The time at which the triple, pushed by 1 without decay, is infinite. Runge–Kutta to a thousand times its first size, and then the
/// time that three equal and aligned numbers take.
pub fn wait(triple: [Complex; 3]) -> f64 {
    let largest = |triple: &[Complex; 3]| triple.iter().map(|&value| size(value)).fold(0.0, f64::max);
    let first = largest(&triple);
    if first == 0.0 {
        return f64::INFINITY;
    }
    let (mut now, mut time) = (triple, 0.0);
    while largest(&now) < 1e3 * first {
        let step = 0.02 / largest(&now);
        let one = velocity(&now);
        let two = velocity(&moved(&now, step / 2.0, &one));
        let three = velocity(&moved(&now, step / 2.0, &two));
        let four = velocity(&moved(&now, step, &three));
        for i in 0..3 {
            for j in 0..2 {
                now[i][j] += step / 6.0 * (one[i][j] + 2.0 * two[i][j] + 2.0 * three[i][j] + four[i][j]);
            }
        }
        time += step;
        if time * first > 1e3 {
            return f64::INFINITY;
        }
    }
    time + 1.0 / largest(&now)
}

/// The time at which a triple of the wait `wait` leaves under a constant push and decay; infinite if it dies.
pub fn time_of(wait: f64, push: f64, decay: f64) -> f64 {
    if push <= 0.0 {
        return f64::INFINITY;
    }
    let clock = wait / push;
    match decay * clock {
        0.0 => clock,
        part if part < 1.0 => -(1.0 - part).ln() / decay,
        _ => f64::INFINITY,
    }
}

/// The time at which a unit `(f, g, w)` of the sum is infinite without decay, pushed by the slope of the loss as it stands: `pushes` is
/// minus that slope in the cells `(i, c, q)` that the units and the table add into. It is [`wait`] with no wave put in: the push on a
/// small unit is of degree 2 in it whatever `pushes` is, so [`time_of`] turns it into the time under decay, exactly while `pushes` stays.
pub fn unit_wait(pushes: &[f64], division: usize, unit: [&[f64]; 3]) -> f64 {
    let prime = unit[1].len();
    let velocity = |state: &[f64]| -> Vec<f64> {
        let (reader, rest) = state.split_at(division);
        let (shift, writer) = rest.split_at(prime);
        let mut along = vec![0.0; state.len()];
        let mut mixed = vec![0.0; prime * prime];
        add_product(&mut mixed, reader, pushes, division);
        for (c, row) in mixed.chunks_exact(prime).enumerate() {
            along[division + c] = row.iter().zip(writer).map(|(push, writer)| push * writer).sum();
            along[division + prime..].iter_mut().zip(row).for_each(|(sum, push)| *sum += push * shift[c]);
        }
        let outer: Vec<f64> = shift.iter().flat_map(|shift| writer.iter().map(move |writer| shift * writer)).collect();
        for (along, row) in along.iter_mut().zip(pushes.chunks_exact(prime * prime)) {
            *along = row.iter().zip(&outer).map(|(push, outer)| push * outer).sum();
        }
        along
    };
    let length = |state: &[f64]| state.iter().map(|value| value * value).sum::<f64>().sqrt();
    let mut now = unit.concat();
    let (first, mut time) = (length(&now), 0.0);
    let mut speed = length(&velocity(&now)) / first;
    let limit = 1e4 / speed.max(1e-300);
    loop {
        let one = velocity(&now);
        speed = length(&one) / length(&now);
        if length(&now) > 300.0 * first {
            // From here on the length grows by its square: `length' = speed₀ length²`, infinite after `1 / speed`.
            return time + 1.0 / speed;
        }
        if time > limit {
            return f64::INFINITY;
        }
        let step = 0.03 / speed;
        let add = |by: f64, along: &[f64]| -> Vec<f64> { now.iter().zip(along).map(|(value, along)| value + by * along).collect() };
        let two = velocity(&add(step / 2.0, &one));
        let three = velocity(&add(step / 2.0, &two));
        let four = velocity(&add(step, &three));
        for i in 0..now.len() {
            now[i] += step / 6.0 * (one[i] + 2.0 * two[i] + 2.0 * three[i] + four[i]);
        }
        time += step;
    }
}

/// The least primitive root of a prime.
fn primitive_root(prime: usize) -> usize {
    let order = |g: usize| (1..prime).scan(1, |power, _| Some(std::mem::replace(power, *power * g % prime))).skip(1).all(|power| power != 1);
    (2..prime).find(|&g| order(g)).unwrap()
}

/// `(1 / count) Σ_t values(t) e^(−2πi l t / count)`.
fn amplitude(values: impl Fn(usize) -> f64, count: usize, wave: usize) -> Complex {
    let mut sum = [0.0; 2];
    for t in 0..count {
        let angle = TAU * (wave * t % count) as f64 / count as f64;
        sum[0] += values(t) * angle.cos();
        sum[1] -= values(t) * angle.sin();
    }
    sum.map(|part| part / count as f64)
}

fn conjugate(value: Complex) -> Complex {
    [value[0], -value[1]]
}

/// The push on the division at the start.
pub fn first_push(prime: usize) -> f64 {
    1.0 / ((prime - 1) as f64 * (prime as f64).sqrt())
}

/// The first weights' [`wait`] of each unit of the division at each wave `1..=n / 2`, the table's start left out: `[unit][wave − 1]`.
pub fn division_waits(shape: &Shape, weights: &[f64]) -> Vec<Vec<f64>> {
    let (prime, order) = (shape.prime, shape.prime - 1);
    let root = primitive_root(prime);
    let powers: Vec<usize> = (0..order).scan(1, |power, _| Some(std::mem::replace(power, *power * root % prime))).collect();
    let ranges = shape.ranges();
    let of = |group: usize, unit: usize, wave: usize| {
        let values = &weights[ranges[group].clone()];
        amplitude(|t| values[powers[t] * shape.division + unit], order, wave)
    };
    (0..shape.division)
        .map(|unit| (1..=order / 2).map(|wave| wait([of(0, unit, wave), conjugate(of(1, unit, wave)), [0.0; 2]])).collect())
        .collect()
}

/// What the switch hangs on in one model: the push on each wave of the sum and each unit's [`wait`] at it.
pub struct Switch {
    /// The length of the products of a pair, their mean over the pairs of a quotient.
    pub length: f64,
    /// The part of the answer that is missing in each wave `1..=(p − 1) / 2`, 1 for scores that are 0.
    pub rest: Vec<f64>,
    /// `[unit][wave − 1]`, for a push of 1.
    pub waits: Vec<Vec<f64>>,
    /// Each unit's [`unit_wait`] under the slope of the loss as it stands.
    pub units: Vec<f64>,
}

impl Switch {
    pub fn of(loss: Loss, shape: &Shape, task: &Task, weights: &[f64]) -> Self {
        let Shape { prime, division, clock, .. } = *shape;
        let pass = forward(shape, task, weights);
        // The mean of the products over the pairs of a quotient.
        let mut means = vec![0.0; prime * division];
        let mut counts = vec![0.0f64; prime];
        for (&[_, _, x], row) in task.pairs.iter().zip(pass.products.chunks_exact(division)) {
            counts[x] += 1.0;
            means[x * division..].iter_mut().zip(row).for_each(|(mean, value)| *mean += value);
        }
        let there = counts.iter().filter(|&&count| count > 0.0).count() as f64;
        for (row, count) in means.chunks_exact_mut(division).zip(&counts) {
            row.iter_mut().for_each(|mean| *mean /= count.max(1.0));
        }
        let length = (means.iter().map(|mean| mean * mean).sum::<f64>() / there).sqrt();
        // The missing part: minus the slope of the loss, by the candidate past the answer.
        let mut shares = vec![0.0; task.part.len()];
        task.trained.iter().for_each(|&triple| shares[triple] = 1.0 / task.trained.len() as f64);
        let mut scores = pass.scores;
        slope(loss, task, &mut scores, &shares);
        let mut pushes = vec![0.0; division * prime * prime];
        add_product(&mut pushes, &transposed(&pass.products, division), &scores, task.pairs.len());
        pushes.iter_mut().for_each(|push| *push = -*push);
        let mut missing = vec![0.0; prime];
        for (triple, row) in scores.chunks_exact(prime).enumerate() {
            let answer = task.answer(triple);
            row.iter().enumerate().for_each(|(q, push)| missing[(q + prime - answer) % prime] -= push);
        }
        let half = (prime - 1) / 2;
        let rest = (1..=half).map(|k| prime as f64 * amplitude(|s| missing[s], prime, k)[0]).collect();
        let ranges = shape.ranges();
        let [reader, shift, writer] = [3, 4, 5].map(|group| &weights[ranges[group].clone()]);
        let waits = (0..clock)
            .map(|j| {
                let row = &reader[j * division..][..division];
                let read = |x: usize| means[x * division..][..division].iter().zip(row).map(|(mean, f)| mean * f).sum::<f64>() / length;
                let read: Vec<f64> = (0..prime).map(read).collect();
                let wave = |k: usize| {
                    wait([
                        amplitude(|x| read[x], prime, k),
                        amplitude(|c| shift[j * prime + c], prime, k),
                        conjugate(amplitude(|q| writer[j * prime + q], prime, k)),
                    ])
                };
                (1..=half).map(wave).collect()
            })
            .collect();
        let units = (0..clock)
            .map(|j| {
                let unit = [&reader[j * division..][..division], &shift[j * prime..][..prime], &writer[j * prime..][..prime]];
                unit_wait(&pushes, division, unit)
            })
            .collect();
        Self { length, rest, waits, units }
    }

    /// The time from here at which the first unit of each wave leaves, if the push stays as it is.
    pub fn times(&self, prime: usize, decay: f64) -> Vec<f64> {
        let first = |k: usize| {
            let push = self.rest[k] * self.length / (prime - 1) as f64;
            self.waits.iter().map(|waits| time_of(waits[k], push, decay)).fold(f64::INFINITY, f64::min)
        };
        (0..self.rest.len()).map(first).collect()
    }
}

/// The model of three numbers, where every wave of the division has `copies` units of one size, every wave of the sum as many of another,
/// and all their phases fit: `division` and `cells` are the amplitudes of `u` and `v` and of the table, `unit` that of `f`, `g` and `w`, each as `2 |x|` above.
#[derive(Clone, Copy, Debug)]
pub struct Symmetric {
    pub prime: f64,
    pub copies: f64,
    /// The share of the pairs `(x, c)` that is hidden.
    pub hidden: f64,
    pub decay: f64,
    pub loss: Loss,
}

impl Symmetric {
    /// The leads of the table and of the units.
    pub fn leads(&self, [division, cells, unit]: [f64; 3]) -> [f64; 2] {
        let (p, n) = (self.prime, self.prime - 1.0);
        let square = division * division;
        [
            n * self.copies * square * cells / (8.0 * p.sqrt()),
            p * self.copies * (n * self.copies).sqrt() * square * unit.powi(3) / 32.0,
        ]
    }

    /// The missing part of the answer where it leads by `lead`.
    pub fn rest(&self, lead: f64) -> f64 {
        match self.loss {
            Loss::Square => 1.0 - lead,
            Loss::Cross => self.prime / (lead.exp() + self.prime - 1.0),
        }
    }

    pub fn velocity(&self, state: [f64; 3]) -> [f64; 3] {
        let (p, n) = (self.prime, self.prime - 1.0);
        let [division, cells, unit] = state;
        let [table, clock] = self.leads(state);
        let rest = self.rest(table + clock);
        [
            rest * (division * cells / (2.0 * n * p.sqrt()) + 4.0 * clock / (n * n * self.copies * division)) - self.decay * division,
            rest * division * division / (2.0 * n * p.sqrt() * (1.0 - self.hidden)) - self.decay * cells,
            rest * (n * self.copies).sqrt() * (division * unit).powi(2) / (8.0 * p) - self.decay * unit,
        ]
    }

    /// The states from `state` on, by Runge–Kutta with steps of `step`, one for each of `count`.
    pub fn run(&self, state: [f64; 3], step: f64, count: usize) -> Vec<[f64; 3]> {
        let add = |from: [f64; 3], by: f64, along: [f64; 3]| std::array::from_fn(|i| from[i] + by * along[i]);
        let mut now = state;
        (0..count)
            .map(|_| {
                let before = now;
                let one = self.velocity(now);
                let two = self.velocity(add(now, step / 2.0, one));
                let three = self.velocity(add(now, step / 2.0, two));
                let four = self.velocity(add(now, step, three));
                now = std::array::from_fn(|i| now[i] + step / 6.0 * (one[i] + 2.0 * two[i] + 2.0 * three[i] + four[i]));
                before
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::why::small_model::network::backward;

    /// Three equal aligned numbers `r` are infinite at `1 / r`; two equal ones and a 0 at `π / (2 r)`, as `r / cos (r t)` solves them;
    /// opposed ones first go through their least.
    #[test]
    fn the_wait_of_known_triples() {
        let real = |x: f64, y: f64, z: f64| [[x, 0.0], [y, 0.0], [z, 0.0]];
        assert!((wait(real(0.1, 0.1, 0.1)) - 10.0).abs() < 1e-4);
        assert!((wait(real(0.1, 0.1, 0.0)) - 5.0 * std::f64::consts::PI).abs() < 1e-3);
        assert!((wait(real(0.0, 0.1, 0.1)) - wait(real(0.1, 0.1, 0.0))).abs() < 1e-6);
        assert!(wait(real(0.1, 0.1, -0.05)) > wait(real(0.1, 0.1, 0.0)));
        // A turn of the phases that keeps their sum changes nothing.
        let turned = [[0.0, 0.1], [0.0, -0.1], [0.1, 0.0]];
        assert!((wait(turned) - 10.0).abs() < 1e-4);
    }

    /// The closed form of the time under decay against the equation itself.
    #[test]
    fn the_decay_bends_the_clock() {
        let (push, decay) = (0.03, 0.001);
        let time = time_of(1.0 / 0.05, push, decay);
        let mut value = 0.05f64;
        let mut now = 0.0;
        while value < 1e4 {
            let step = 1e-4 / (push * value + decay);
            let middle = value + step / 2.0 * (push * value * value - decay * value);
            value += step * (push * middle * middle - decay * middle);
            now += step;
        }
        assert!((now / time - 1.0).abs() < 1e-3, "{now} {time}");
        assert_eq!(time_of(1.0 / 0.03, push, decay), f64::INFINITY);
    }

    /// The reduced equations against the gradient of the model: weights that are pure waves, scores near 0.
    #[test]
    fn the_pushes_are_those_of_the_gradient() {
        let prime = 11;
        let task = Task::new(prime, false, 0, 1.0, 0);
        let shape = Shape { prime, division: 1, clock: 0, table: true };
        let ranges = shape.ranges();
        let root = primitive_root(prime);
        assert_eq!(root, 2);
        let mut weights = vec![0.0; shape.sizes().iter().sum()];
        let small = 1e-3;
        let angle = |t: usize| TAU * (3 * t) as f64 / 10.0;
        let mut power = 1;
        let mut logs = vec![0; prime];
        for t in 0..10 {
            logs[power] = t;
            weights[ranges[0].start + power] = small * (angle(t) + 0.3).cos();
            weights[ranges[1].start + power] = small * (angle(t) - 0.4).cos();
            power = power * root % prime;
        }
        for c in 0..prime {
            for x in 1..prime {
                weights[ranges[2].start + c * prime + (c + x) % prime] = small * (angle(logs[x]) + 0.7).cos() / (prime as f64).sqrt();
            }
        }
        let mut pass = forward(&shape, &task, &weights);
        let mut scores = std::mem::take(&mut pass.scores);
        slope(Loss::Cross, &task, &mut scores, &vec![1.0 / 1100.0; 1100]);
        let gradient = backward(&shape, &task, &weights, &pass, &scores);
        // Amplitudes `small / 2 · e^(i phase)`, so the push on `u` is `first_push · small² / 4` along the phase that fits, −0.4 + 0.7.
        let push = first_push(prime) * small * small / 2.0;
        let mut power = 1;
        for t in 0..10 {
            let found = -gradient[ranges[0].start + power];
            assert!((found - push * (angle(t) + 0.3).cos()).abs() < 1e-3 * push, "{t}: {found} {push}");
            power = power * root % prime;
        }
    }

    /// The velocity of the three numbers is minus the slope of their loss and decay over the mass of each, the squares of the weights
    /// that one unit of it stands for.
    #[test]
    fn three_numbers_move_as_the_model() {
        let model = Symmetric { prime: 11.0, copies: 3.0, hidden: 0.0, decay: 0.01, loss: Loss::Cross };
        let (p, n, m) = (11.0f64, 10.0f64, 3.0f64);
        let mass = [n * n * m / 2.0, n * n * m / 4.0, 3.0 * p * p * m / 4.0];
        let energy = |state: [f64; 3]| {
            let lead: f64 = model.leads(state).iter().sum();
            // A lead of 1 is an indicator less its mean, whose square is `1 − 1 / p`; the equations count each wave once.
            let loss = (1.0 + (p - 1.0) * (-lead).exp()).ln() / (1.0 - 1.0 / p);
            loss + 0.5 * model.decay * state.iter().zip(mass).map(|(value, mass)| mass * value * value).sum::<f64>()
        };
        let state = [0.8, 0.7, 0.4];
        let velocity = model.velocity(state);
        for i in 0..3 {
            let moved = |by: f64| {
                let mut state = state;
                state[i] += by;
                energy(state)
            };
            let slope = (moved(1e-5) - moved(-1e-5)) / 2e-5;
            assert!((velocity[i] * mass[i] + slope).abs() < 1e-6, "{i}: {} {}", velocity[i] * mass[i], -slope);
        }
    }
}
