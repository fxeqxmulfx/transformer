//! `why basis-change bends DIR UPDATE`: what the two bends in front of the last units at `c`, the SiLU of the last feed-forward but one and the
//! softmax of the last attention, read of `x`, and which part of it makes the waves; the same pair of parts made linear at every depth; and characters
//! taken out of `x` at `b`. Written after the review of the track.

use super::function::{Basis, FREQUENCIES, Spectrum, centered, functions_of, power, projected, random_functions};
use super::means::{Additive, told_by};
use super::named;
use super::network::{Change, Pairs, Run, Softmax, softmax};
use super::parts::{Readings, Subject, column, median, negated, spread, write_name};
use crate::data::Random;
use crate::model::{P, POSITIONS};
use std::sync::Arc;

/// What is put in the place of a function `f` of `x`, of mean 0. A character is 0 at `x = 0`, so the value of `f` there is kept beside characters
/// and what is drawn, with as much taken off the other values that the mean stays 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kept {
    Nothing,
    Whole,
    /// Its best characters, so many.
    Characters(usize),
    /// All but those.
    Others(usize),
    /// Its best waves.
    Waves(usize),
    /// So many characters drawn among all but as many best, and twice so many random directions, both at the power of as many best characters.
    DrawnCharacters(usize),
    DrawnDirections(usize),
}

impl Kept {
    const ALL: [(Kept, &str); 9] = [
        (Kept::Nothing, "nothing"),
        (Kept::Whole, "all"),
        (Kept::Characters(1), "its best character"),
        (Kept::Characters(3), "its 3 best characters"),
        (Kept::Characters(6), "its 6 best characters"),
        (Kept::Others(3), "all but its 3 best characters"),
        (Kept::Waves(3), "its 3 best waves"),
        (Kept::DrawnCharacters(3), "3 drawn characters"),
        (Kept::DrawnDirections(3), "6 random directions"),
    ];

    fn of(self, function: &[f32], random: &mut Random) -> Vec<f32> {
        let apart: Vec<f32> =
            (0..P).map(|x| if x == 0 { function[0] } else { -function[0] / (P - 1) as f32 }).collect();
        let rest: Vec<f32> = function.iter().zip(&apart).map(|(all, apart)| all - apart).collect();
        let best = |count: usize| {
            let order = Spectrum::of(&rest, Basis::Characters).order();
            (projected(&rest, &functions_of(Basis::Characters, &order[..count])), order)
        };
        let with_apart = |table: Vec<f32>| table.iter().zip(&apart).map(|(all, apart)| all + apart).collect();
        let sized = |table: Vec<f32>, like: &[f32]| {
            let factor = (power(like) / power(&table).max(1e-30)).sqrt() as f32;
            with_apart(table.into_iter().map(|value| factor * value).collect())
        };
        match self {
            Kept::Nothing => vec![0.0; P],
            Kept::Whole => function.to_vec(),
            Kept::Characters(count) => with_apart(best(count).0),
            Kept::Others(count) => function.iter().zip(best(count).0).map(|(all, best)| all - best).collect(),
            Kept::Waves(count) => {
                let order = Spectrum::of(function, Basis::Waves).order();
                let mut out = projected(function, &functions_of(Basis::Waves, &order[..count]));
                out[0] = function[0];
                out
            }
            Kept::DrawnCharacters(count) => {
                let (like, order) = best(count);
                let mut others = order[count..].to_vec();
                random.shuffle(&mut others);
                sized(projected(&rest, &functions_of(Basis::Characters, &others[..count])), &like)
            }
            Kept::DrawnDirections(count) => {
                let like = best(count).0;
                sized(projected(&rest, &random_functions(2 * count, random)), &like)
            }
        }
    }

    /// The same of each column of a table of functions of `x`.
    fn of_columns(self, table: &[f32], seed: u64) -> Vec<f32> {
        let columns = table.len() / P;
        let mut random = Random(seed ^ 0x6b657074);
        let mut out = vec![0f32; table.len()];
        for j in 0..columns {
            let kept = self.of(&column(table, columns, j), &mut random);
            kept.into_iter().enumerate().for_each(|(x, value)| out[x * columns + j] = value);
        }
        out
    }
}

/// A table `m + F(x) + g(c)`, `F` in the place of the functions of `x`.
fn with_quotient(parts: &Additive, of_quotient: Vec<f32>) -> Vec<f32> {
    Additive { mean: parts.mean.clone(), of_quotient, of_shift: parts.of_shift.clone() }.table()
}

impl Subject<'_> {
    /// Runs the sample with a change: the shares right and of the waves left, and of the pairs `(x, b)` whose state at `c` in front of the last units,
    /// in the mean over `c`, is nearest to the mean of their own `x`.
    fn right_waves_and_named(&self, change: &Change) -> [f64; 3] {
        let (width, state) = (self.network.shape.width, 2 * self.last() + 1);
        let (right, inputs) = self.run(change);
        let visit = |all: &mut Vec<f32>, run: &Run| {
            let mean = |v: usize| run.states[state].iter().skip(v).step_by(width).sum::<f32>() / P as f32;
            all.extend((0..width).map(mean));
        };
        let states = self.network.fold(self.threads, &self.sample, change, |_| Vec::new(), visit).concat();
        [100.0 * right, 100.0 * self.waves_read(&inputs), named::share(&states, width)]
    }

    /// The pair of parts that the first study named, softmax `l + 1` held and SiLU `l` at `c` by lines, at every depth, and each part alone.
    pub fn depths(&self, readings: &mut Readings) {
        let mut put = |name: String, change: Change| {
            let [right, waves, named] = self.right_waves_and_named(&change);
            readings.put(format!("right: {name}"), right);
            readings.put(format!("waves: {name}"), waves);
            readings.put(format!("x named: {name}"), named);
        };
        put("untouched".into(), Change::default());
        for l in 1..=self.last() {
            let softmax = || vec![self.hold(l)];
            let curve_c = || vec![self.lines(l - 1, true)];
            put(format!("softmax {} at c held", l + 1), Change { softmax: softmax(), ..Change::default() });
            put(format!("SiLU {l} at c by lines"), Change { curve_c: curve_c(), ..Change::default() });
            put(
                format!("softmax {} at c held and SiLU {l} at c by lines", l + 1),
                Change { softmax: softmax(), curve_c: curve_c(), ..Change::default() },
            );
            let curve_b = vec![self.lines(l - 1, false)];
            put(format!("SiLU {l} at b by lines"), Change { curve_b, ..Change::default() });
        }
    }

    /// Tries what may stand in the place of the functions of `x` that a part reads; `change` makes the network of a table of them.
    fn replaced(&self, readings: &mut Readings, name: &str, functions: &[f32], change: impl Fn(Vec<f32>) -> Change) {
        let waves: Vec<f64> = Kept::ALL
            .iter()
            .map(|(kept, words)| {
                let (right, inputs) = self.run(&change(kept.of_columns(functions, self.seed)));
                readings.put(format!("right: {name} read {words} of x"), 100.0 * right);
                self.waves_read(&inputs)
            })
            .collect();
        readings.put(format!("waves: {name} read nothing of x"), 100.0 * waves[0]);
        readings.put(format!("waves: {name} read all of x"), 100.0 * waves[1]);
        for ((_, words), own) in Kept::ALL.iter().zip(&waves).skip(2) {
            readings.put(format!("gain: {name} read {words} of x"), 100.0 * (own - waves[0]) / (waves[1] - waves[0]));
        }
    }

    /// How narrow the functions of `x` are that a part reads, each column weighted.
    fn narrowness(&self, readings: &mut Readings, name: &str, functions: &[f32], weights: &[f64]) {
        let columns = weights.len();
        let total: f64 = weights.iter().sum();
        let weigh = |of: &dyn Fn(&[f32]) -> f64| {
            (0..columns)
                .filter(|&j| weights[j] > 1e-9 * total)
                .map(|j| weights[j] * of(&column(functions, columns, j)))
                .sum::<f64>()
                / total
        };
        let best = |basis: Basis, count: usize| {
            move |f: &[f32]| {
                let mut shares = Spectrum::of(f, basis).shares;
                shares.sort_by(|a, b| b.total_cmp(a));
                100.0 * shares[..count].iter().sum::<f64>()
            }
        };
        readings.put(
            format!("{name}: characters for 90% of the x one reads"),
            weigh(&|f| Spectrum::of(f, Basis::Characters).holding(0.9).len() as f64),
        );
        for count in [1, 3] {
            readings
                .put(format!("{name}: share of its best {count} characters"), weigh(&best(Basis::Characters, count)));
            readings.put(format!("{name}: share of its best {count} waves"), weigh(&best(Basis::Waves, count)));
        }
        readings.put(format!("{name}: values in use of the x one reads"), weigh(&|f| P as f64 * spread(f)));
    }

    /// What the units of the last feed-forward but one read of `x` at `c`.
    pub fn units_read(&self, readings: &mut Readings) {
        let (l, ffn, width) = (self.last() - 1, self.network.shape.ffn, self.network.shape.width);
        let name = format!("units {} at c", l + 1);
        let parts = Additive::of(&self.means.inputs[l]);
        self.replaced(readings, &name, &parts.of_quotient, |functions| Change {
            input: vec![(l, with_quotient(&parts, functions))],
            ..Change::default()
        });
        // Each unit by the power of what it writes about x, as in `coders`.
        let writes: Vec<f64> = self.network.down(l).chunks_exact(width).map(power).collect();
        let weights_of =
            |given: &[f32]| -> Vec<f64> { (0..ffn).map(|u| power(&column(given, ffn, u)) * writes[u]).collect() };
        let fired = Additive::of(&self.means.fired[l]).of_quotient;
        self.narrowness(readings, &name, &parts.of_quotient, &weights_of(&fired));
        // What the units give for `m + F(x) + g(c)`, in the mean over c, and at how many values.
        let given = |functions: &[f32]| -> Vec<f32> {
            let mut out = vec![0f32; P * ffn];
            for (i, row) in with_quotient(&parts, functions.to_vec()).chunks_exact(ffn).enumerate() {
                let sums = out[i / P * ffn..(i / P + 1) * ffn].iter_mut();
                sums.zip(row).for_each(|(sum, n)| {
                    *sum += self.network.shape.activation.of(f64::from(*n)) as f32 / P as f32;
                });
            }
            centered(&out)
        };
        let in_use = |given: &[f32]| {
            let weights = weights_of(given);
            let total: f64 = weights.iter().sum();
            let each = (0..ffn).filter(|&u| weights[u] > 1e-9 * total);
            each.map(|u| weights[u] * P as f64 * spread(&column(given, ffn, u))).sum::<f64>() / total
        };
        readings.put(format!("{name}: values in use of what they give"), in_use(&fired));
        readings.put(format!("{name}: the same for m + f(x) + g(c)"), in_use(&given(&parts.of_quotient)));
        // The level by chance: random numbers of the same variance in the place of f, whose narrowness is the bend's own.
        let mut random = Random(self.seed ^ 0x676175737369616e);
        let draws: Vec<f64> = (0..5)
            .map(|_| {
                let mut drawn = centered(&random.normals(P * ffn, 1.0));
                for u in 0..ffn {
                    let own = power(&column(&parts.of_quotient, ffn, u)) / power(&column(&drawn, ffn, u));
                    (0..P).for_each(|x| drawn[x * ffn + u] *= own.sqrt() as f32);
                }
                in_use(&given(&drawn))
            })
            .collect();
        readings.put(format!("{name}: the same for random numbers of the variance of f"), median(&draws));
    }

    /// What the softmax of the last attention reads of `x` at `c`: the log-odds of `a` and of `b` against `c`, in the mean over `b`.
    pub fn softmax_reads(&self, readings: &mut Readings) {
        let (l, heads) = (self.last(), self.network.shape.heads);
        let odds = 2 * heads;
        let visit = |sums: &mut Vec<f64>, run: &Run| {
            for (sums, weights) in sums.chunks_exact_mut(2).zip(run.weights[l].chunks_exact(POSITIONS)) {
                let log = |t: usize| f64::from(weights[t].max(f32::MIN_POSITIVE)).ln();
                sums.iter_mut().enumerate().for_each(|(t, sum)| *sum += log(t) - log(2));
            }
        };
        let sums = self
            .network
            .fold(self.threads, &Pairs::all(), &Change::default(), |_| vec![0f64; P * odds], visit)
            .concat();
        let table: Vec<f32> = sums.into_iter().map(|sum| (sum / (P - 1) as f64) as f32).collect();
        let parts = Additive::of(&table);
        let name = format!("softmax {} at c", l + 1);
        self.replaced(readings, &name, &parts.of_quotient, |functions| {
            let mut weights = Vec::with_capacity(P * P * heads * POSITIONS);
            for odds in with_quotient(&parts, functions).chunks_exact(2) {
                let mut row = [odds[0], odds[1], 0.0];
                softmax(&mut row);
                weights.extend(row);
            }
            Change { softmax: vec![(l, Softmax::Told(Arc::new(weights)))], ..Change::default() }
        });
        let weights: Vec<f64> = (0..odds).map(|j| power(&column(&parts.of_quotient, odds, j))).collect();
        self.narrowness(readings, &name, &parts.of_quotient, &weights);
    }

    /// The four best characters of `x` taken out of the state at `b`, after each write in front of the last block; the control gives each value what
    /// is taken from another one. With each, how much of the state's variance over the pairs `(x, b)` is a function of `x` at all.
    pub fn characters_taken(&self, readings: &mut Readings) {
        let width = self.network.shape.width;
        let count = self.sample.count() as f64;
        let mut random = Random(self.seed ^ 0x74616b656e);
        for i in 1..=2 * self.last() {
            let place = format!("x at b after {}", write_name(i));
            let visit = |squares: &mut f64, run: &Run| *squares += power(&run.states_b[i]);
            let squares: f64 =
                self.network.fold(self.threads, &self.sample, &Change::default(), |_| 0.0, visit).iter().sum();
            let table = centered(&self.means.states_b[i]);
            let mean = power(&self.means.states_b[i]) - power(&table);
            readings.put(
                format!("{place}: share of the state's variance"),
                100.0 * power(&table) / P as f64 / (squares / count - mean / P as f64),
            );
            let spectrum = Spectrum::of(&table, Basis::Characters);
            readings.put(format!("{place}: characters for 90%"), spectrum.holding(0.9).len() as f64);
            let taken = projected(&table, &functions_of(Basis::Characters, &spectrum.order()[..4]));
            readings.put(format!("{place}: share of its 4 best characters"), 100.0 * power(&taken) / power(&table));
            let try_out = |table: Vec<f32>| {
                let (right, inputs) = self.run(&Change { shift_b: vec![(i, negated(table))], ..Change::default() });
                (100.0 * right, 100.0 * self.waves_read(&inputs))
            };
            let (right, waves) = try_out(taken.clone());
            readings.put(format!("right: {place} without its 4 best characters"), right);
            readings.put(format!("waves: {place} without its 4 best characters"), waves);
            let dealt: Vec<(f64, f64)> = (0..3)
                .map(|_| {
                    let mut values: Vec<usize> = (0..P).collect();
                    random.shuffle(&mut values);
                    try_out(values.iter().flat_map(|&x| taken[x * width..(x + 1) * width].to_vec()).collect())
                })
                .collect();
            let (right, waves): (Vec<f64>, Vec<f64>) = dealt.into_iter().unzip();
            readings.put(format!("right: {place}, those of another value taken"), median(&right));
            readings.put(format!("waves: {place}, those of another value taken"), median(&waves));
        }
    }

    /// The columns of Down exchanged between the units of two values, over all values with a unit of their own, in four pairings.
    pub fn exchanges(&self, readings: &mut Readings, at_c: bool) {
        let l = self.last() - 1;
        let own = self.coders(readings, l, at_c);
        let mut values: Vec<usize> = (0..P).filter(|&x| own[x].is_some()).collect();
        if values.len() < 24 {
            return;
        }
        let mut random = Random(self.seed ^ 0x616c6c7061697273);
        let (mut moved, mut stayed) = (Vec::new(), Vec::new());
        for _ in 0..4 {
            random.shuffle(&mut values);
            for pair in values.chunks_exact(2) {
                let [Some((first, at_first)), Some((second, at_second))] = [own[pair[0]], own[pair[1]]] else {
                    continue;
                };
                let change = Change {
                    exchange: vec![(l, at_c, [first, second], (at_second / at_first) as f32)],
                    ..Change::default()
                };
                let few = Pairs(
                    (0..P).map(|x| if pair.contains(&x) { (1..P).step_by(8).collect() } else { vec![] }).collect(),
                );
                let visit = |hits: &mut [f64; 3], run: &Run| {
                    let other = pair[usize::from(run.x == pair[0])];
                    for (c, scores) in run.scores.chunks_exact(P).enumerate() {
                        let best = (0..P).max_by(|&a, &b| scores[a].total_cmp(&scores[b])).unwrap_or(0);
                        hits[0] += f64::from(best == (other + c) % P);
                        hits[1] += f64::from(best == (run.x + c) % P);
                        hits[2] += 1.0;
                    }
                };
                let hits = self.network.fold(self.threads, &few, &change, |_| [0.0; 3], visit);
                let sum = |i: usize| hits.iter().map(|hits| hits[i]).sum::<f64>();
                moved.push(100.0 * sum(0) / sum(2));
                stayed.push(100.0 * sum(1) / sum(2));
            }
        }
        let mean = |all: &[f64]| all.iter().sum::<f64>() / all.len() as f64;
        let name = format!(
            "columns of Down exchanged, all values with a unit of their own, units {} at {}",
            l + 1,
            if at_c { "c" } else { "b" }
        );
        readings.put(format!("{name}: exchanges"), moved.len() as f64);
        readings.put(format!("{name}: answers on the other value"), mean(&moved));
        readings.put(format!("{name}: answers still right"), mean(&stayed));
        readings.put(
            format!("{name}: exchanges that move most answers"),
            100.0 * moved.iter().filter(|&&share| share >= 50.0).count() as f64 / moved.len() as f64,
        );
    }

    /// The least that a formula of the scores has to beat: the right answer above all others, which are equal, up to one factor.
    pub fn plainest_clock(&self, readings: &mut Readings) {
        let peak: Vec<f64> = (0..P).map(|t| f64::from(u8::from(t == 0)) - 1.0 / P as f64).collect();
        readings.put(
            "share of the scores: the right answer above all others equal",
            100.0 * self.means.likeness(&told_by(&peak)),
        );
        let chance = 100.0 * 3.0 / FREQUENCIES as f64;
        readings.put("share of 3 drawn characters by chance", chance);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::logs;
    use std::f64::consts::TAU;

    /// A function of three characters and a value at 0 is its own three best characters, and nothing of it is left without them but that value; what is drawn
    /// has their power.
    #[test]
    fn parts_of_a_function_are_the_ones_named() {
        let log = logs();
        let mut function: Vec<f32> = (0..P)
            .map(|x| {
                let of = |k: usize| (TAU * (k * log[x]) as f64 / (P - 1) as f64 + k as f64).cos();
                if x == 0 { 0.0 } else { (of(3) + 0.8 * of(11) + 0.6 * of(40)) as f32 }
            })
            .collect();
        let sum_of_squares = power(&function);
        (0..P).for_each(|x| function[x] += if x == 0 { 2.0 } else { -2.0 / (P - 1) as f32 });
        let mut random = Random(9);
        let near = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-4);
        assert!(near(&Kept::Characters(3).of(&function, &mut random), &function));
        assert!(near(&Kept::Whole.of(&function, &mut random), &function));
        let apart: Vec<f32> = (0..P).map(|x| if x == 0 { 2.0 } else { -2.0 / (P - 1) as f32 }).collect();
        assert!(near(&Kept::Others(3).of(&function, &mut random), &apart));
        assert!((power(&Kept::Characters(1).of(&function, &mut random)) - power(&apart) - 48.0).abs() < 1e-3);
        // Some noise, so that something of it lies in the characters drawn.
        let noise: Vec<f32> = centered(&random.normals(P, 0.1));
        let noisy: Vec<f32> = function.iter().zip(&noise).map(|(a, b)| a + b).collect();
        for kept in [Kept::DrawnCharacters(3), Kept::DrawnDirections(3)] {
            let drawn = kept.of(&noisy, &mut random);
            let rest: Vec<f32> = drawn.iter().zip(&apart).map(|(a, b)| a - b).collect();
            assert!((power(&rest) / sum_of_squares - 1.0).abs() < 0.15, "{kept:?} {}", power(&rest) / sum_of_squares);
            let along: f64 = rest.iter().zip(&function).map(|(a, b)| f64::from(a * b)).sum();
            assert!(along / sum_of_squares < 0.6, "{kept:?}");
        }
        assert_eq!(Kept::Nothing.of(&function, &mut random), vec![0.0; P]);
        let wave: Vec<f32> = (0..P).map(|x| (TAU * (7 * x % P) as f64 / P as f64 + 0.3).cos() as f32).collect();
        assert!(near(&Kept::Waves(1).of(&wave, &mut random), &wave));
        // A wave of one phase leans to some characters, but no three of them hold a third of it.
        assert!(power(&Kept::Characters(3).of(&wave, &mut random)) < 0.33 * power(&wave));
    }
}
