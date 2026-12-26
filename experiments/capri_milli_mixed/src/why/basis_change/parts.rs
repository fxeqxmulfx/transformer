//! `why basis-change parts DIR UPDATE`: which part of a finished network turns characters of `x` into waves, one part changed
//! at a time.

use super::function::{Basis, FREQUENCIES, Spectrum, centered, functions_of, power, projected, random_functions};
use super::means::{Additive, Means, clock, right, scores_of_block, scores_of_units, told_by, units_on_candidates};
use super::network::{Change, Network, Pairs, Parts, Run, Softmax, product, tally};
use crate::data::Random;
use crate::model::{P, POSITIONS};
use std::f64::consts::TAU;
use std::sync::Arc;

/// Named numbers of one network.
#[derive(Default)]
pub struct Readings(pub Vec<(String, f64)>);

impl Readings {
    pub fn put(&mut self, name: impl Into<String>, value: f64) {
        let name = name.into();
        println!("{name:78} {value:10.4}");
        self.0.push((name, value));
    }
}

/// A network with what its experiments share.
pub struct Subject<'a> {
    pub network: &'a Network,
    pub means: &'a Means,
    parts: &'a Parts,
    pub sample: Pairs,
    pub threads: usize,
    pub seed: u64,
    /// Each last unit's part in the scores, of sum 1: its power over `x` and `c` times that over the candidates.
    weights: Vec<f64>,
    /// The waves used, the largest first: the fewest that hold 90% of the wave power of the functions of `x` and of `c` in the
    /// last units' inputs, each unit by its part.
    pub used: Vec<usize>,
    /// The used waves of `x` in the last units' inputs, `97 × ffn`, and each unit's part over their power.
    whole: Vec<f32>,
    scale: Vec<f64>,
}

/// The share of function that the frequencies hold, of a list of shares.
fn held(shares: &[f64], frequencies: &[usize]) -> f64 {
    frequencies.iter().map(|k| shares[k - 1]).sum()
}

pub fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    if sorted.is_empty() { f64::NAN } else { (sorted[(sorted.len() - 1) / 2] + sorted[sorted.len() / 2]) / 2.0 }
}

/// Column `j` of a table of `columns`.
pub fn column(table: &[f32], columns: usize, j: usize) -> Vec<f32> {
    table.iter().skip(j).step_by(columns).copied().collect()
}

pub fn negated(table: Vec<f32>) -> Vec<f32> {
    table.into_iter().map(|value| -value).collect()
}

/// How many of the 96 directions of the functions of `x` a table of mean 0 uses: the square of the sum of its principal variances over the
/// sum of their squares, 1 for one function, 2 for a wave or a character with both phases, 96 for 97 values equally far from one another.
fn directions(table: &[f32]) -> f64 {
    let columns = table.len() / P;
    let rows: Vec<&[f32]> = table.chunks_exact(columns).collect();
    let mut squares = 0.0;
    for a in &rows {
        for b in &rows {
            squares += a.iter().zip(*b).map(|(a, b)| f64::from(a * b)).sum::<f64>().powi(2);
        }
    }
    power(table).powi(2) / squares
}

/// The name of write `i`, from 1.
pub fn write_name(i: usize) -> String {
    format!("{} {}", if i % 2 == 1 { "attention" } else { "feed-forward" }, i.div_ceil(2))
}

/// How many of the 97 values a function of mean 0 uses, as a share: 1 for a sign, 2/3 for a wave, 1/97 for one value.
pub fn spread(function: &[f32]) -> f64 {
    let fourth: f64 = function.iter().map(|&v| f64::from(v).powi(4)).sum();
    power(function).powi(2) / fourth / P as f64
}

impl<'a> Subject<'a> {
    pub fn new(
        network: &'a Network,
        means: &'a Means,
        parts: &'a Parts,
        sample: Pairs,
        threads: usize,
        seed: u64,
    ) -> Self {
        let (ffn, last) = (network.shape.ffn, network.shape.layers - 1);
        let candidates = units_on_candidates(network);
        let mut weights: Vec<f64> = (0..ffn)
            .map(|u| {
                let fired = column(&means.fired[last], ffn, u);
                let mean = fired.iter().map(|&f| f64::from(f)).sum::<f64>() / fired.len() as f64;
                fired.iter().map(|&f| (f64::from(f) - mean).powi(2)).sum::<f64>() * power(&column(&candidates, ffn, u))
            })
            .collect();
        let total: f64 = weights.iter().sum();
        weights.iter_mut().for_each(|w| *w /= total);
        let inputs = Additive::of(&means.inputs[last]);
        let mut waves = vec![0.0; FREQUENCIES];
        for (u, weight) in weights.iter().enumerate() {
            for table in [&inputs.of_quotient, &inputs.of_shift] {
                let own = Spectrum::of(&column(table, ffn, u), Basis::Waves);
                waves.iter_mut().zip(own.shares).for_each(|(sum, share)| *sum += weight * share / 2.0);
            }
        }
        let spectrum = Spectrum { shares: waves };
        let used = spectrum.holding(0.9 * spectrum.shares.iter().sum::<f64>());
        let whole = projected(&inputs.of_quotient, &functions_of(Basis::Waves, &used));
        let scale = (0..ffn).map(|u| weights[u] / power(&column(&whole, ffn, u)).max(1e-12)).collect();
        Subject { network, means, parts, sample, threads, seed, weights, used, whole, scale }
    }

    pub fn last(&self) -> usize {
        self.network.shape.layers - 1
    }

    /// How much of the used waves of `x` the units read in `inputs`, `97 × ffn`: 1 in the untouched network.
    pub fn waves_read(&self, inputs: &[f32]) -> f64 {
        let ffn = self.network.shape.ffn;
        inputs
            .iter()
            .zip(&self.whole)
            .enumerate()
            .map(|(i, (a, b))| self.scale[i % ffn] * f64::from(*a) * f64::from(*b))
            .sum()
    }

    /// Runs the sample with a change; puts the share right, and how much of the used waves of `x` comes to the last units.
    fn try_out(&self, readings: &mut Readings, name: &str, change: &Change) -> f64 {
        let (all, inputs) = self.run(change);
        readings.put(format!("right: {name}"), 100.0 * all);
        readings.put(format!("waves: {name}"), 100.0 * self.waves_read(&inputs));
        all
    }

    /// The share right, and the last units' inputs by `x`.
    pub fn run(&self, change: &Change) -> (f64, Vec<f32>) {
        let ffn = self.network.shape.ffn;
        let (outcome, inputs) = tally(self.network, self.threads, &self.sample, change, self.parts);
        assert_eq!(inputs.len(), P * ffn);
        (outcome.all, inputs)
    }

    /// The untouched network, on the sample.
    pub fn untouched(&self, readings: &mut Readings) {
        let (plain, inputs) = tally(self.network, self.threads, &self.sample, &Change::default(), self.parts);
        for (name, right) in ["seen", "held out", "hidden"].iter().zip(plain.right) {
            readings.put(format!("right: untouched, {name}"), 100.0 * right);
        }
        readings.put("lead: untouched", plain.lead);
        readings.put("waves: untouched", 100.0 * self.waves_read(&inputs));
    }

    /// Which basis is the narrower for `x` after each write.
    pub fn place(&self, readings: &mut Readings) {
        let mut change = 0;
        for i in 1..self.means.states.len() {
            // What block 4 leaves at b is read by nobody.
            let at_b = (i <= 2 * self.last()).then(|| ("b", &self.means.states_b[i]));
            for (position, table) in at_b.into_iter().chain([("c", &self.means.states[i])]) {
                let [waves, characters] =
                    [Basis::Waves, Basis::Characters].map(|basis| Spectrum::of(&centered(table), basis));
                let count = [waves.holding(0.9).len(), characters.holding(0.9).len()];
                readings.put(format!("x at {position} after {}: waves for 90%", write_name(i)), count[0] as f64);
                readings.put(format!("x at {position} after {}: characters for 90%", write_name(i)), count[1] as f64);
                readings.put(
                    format!("x at {position} after {}: share of the used waves", write_name(i)),
                    100.0 * held(&waves.shares, &self.used),
                );
                if position == "c" && change == 0 && count[0] < count[1] {
                    change = i;
                }
            }
        }
        let [at_b, at_c] = [&self.means.states_b, &self.means.states].map(|states| centered(&states[2 * self.last()]));
        readings.put("x at b before the last block: directions in use, of 96", directions(&at_b));
        readings.put("x at c before the last block: directions in use, of 96", directions(&at_c));
        let of_shift = Additive::of(&self.means.states[2 * self.last()]).of_shift;
        for (name, table) in [("c at c before the last block", &of_shift), ("the table's rows", &self.network.rows)] {
            for (basis, plural) in [(Basis::Waves, "waves"), (Basis::Characters, "characters")] {
                readings.put(
                    format!("{name}: {plural} for 90%"),
                    Spectrum::of(&centered(table), basis).holding(0.9).len() as f64,
                );
            }
        }
        readings.put("share of the used waves by chance", 100.0 * self.used.len() as f64 / FREQUENCIES as f64);
        readings.put("the first write at c with fewer waves than characters", change as f64);
    }

    /// The last units' inputs: how much of them is a sum of a function of `x` and one of `c`, and in which waves.
    pub fn inputs(&self, readings: &mut Readings) {
        let (ffn, last) = (self.network.shape.ffn, self.last());
        let table = &self.means.inputs[last];
        let parts = Additive::of(table);
        let (mut additive, mut of_pair, mut one, mut same) = (0.0, 0.0, 0.0, 0.0);
        let (mut by_x, mut by_c, mut characters) = (Vec::new(), Vec::new(), Vec::new());
        for (u, weight) in self.weights.iter().enumerate() {
            let [of_x, of_c] = [&parts.of_quotient, &parts.of_shift].map(|table| column(table, ffn, u));
            let total = self.means.input_variance[u].max(1e-12);
            let cells = column(table, ffn, u).iter().map(|&n| (f64::from(n) - parts.mean[u]).powi(2)).sum::<f64>()
                / (P * P) as f64;
            of_pair += weight * cells / total;
            additive += weight * (power(&of_x) + power(&of_c)) / P as f64 / total;
            let (x, c) = (Spectrum::of(&of_x, Basis::Waves).largest(), Spectrum::of(&of_c, Basis::Waves).largest());
            same += if x.0 == c.0 { *weight } else { 0.0 };
            one += weight * x.1;
            by_x.push(x.1);
            by_c.push(c.1);
            characters.push(Spectrum::of(&of_x, Basis::Characters).largest().1);
        }
        readings.put("last units' inputs: share that is a function of (x, c)", 100.0 * of_pair);
        readings.put("last units' inputs: share that is one of x plus one of c", 100.0 * additive);
        readings.put("last units' inputs: waves used", self.used.len() as f64);
        println!("the waves used: {:?}", self.used);
        readings.put("last units: best wave of the function of x, median unit", 100.0 * median(&by_x));
        readings.put("last units: best wave of the function of x, by weight", 100.0 * one);
        readings.put("last units: best character of the function of x, median unit", 100.0 * median(&characters));
        readings.put("last units: best wave of the function of c, median unit", 100.0 * median(&by_c));
        readings.put("last units: one wave for x and c, by weight", 100.0 * same);
    }

    /// `states`, 97 rows, as the last units read them, with the last attention's write already in.
    fn read_by_units(&self, states: &[f32]) -> Vec<f32> {
        let (width, ffn) = (self.network.shape.width, self.network.shape.ffn);
        let mut out = vec![0f32; states.len() / width * ffn];
        for (out, state) in out.chunks_exact_mut(ffn).zip(states.chunks_exact(width)) {
            product(self.network.up(self.last()), state, out);
        }
        out
    }

    fn mean_softmax(&self, l: usize) -> Vec<f32> {
        let weights = self.network.shape.heads * POSITIONS;
        (0..weights).map(|i| (0..P).map(|c| self.means.softmax[l][c * weights + i]).sum::<f32>() / P as f32).collect()
    }

    /// Which write at `c` holds the used waves of `x` that the last units read. The shares add up to 100.
    pub fn roads(&self, readings: &mut Readings) {
        let mut before = Additive::of(&self.means.states[0]).of_quotient;
        for i in 1..=2 * self.last() + 1 {
            let after = Additive::of(&self.means.states[i]).of_quotient;
            let write: Vec<f32> = after.iter().zip(&before).map(|(a, b)| a - b).collect();
            readings.put(
                format!("used waves of x to the last units: from {} at c", write_name(i)),
                100.0 * self.waves_read(&self.read_by_units(&write)),
            );
            before = after;
        }
    }

    /// What the softmax of block `l` at `c` computes: of each head's weight on `b`, its deviation, the shares that are functions of `x`
    /// and of `c`, and how the function of `x` divides.
    pub fn softmax_of(&self, readings: &mut Readings, l: usize) {
        let heads = self.network.shape.heads;
        let visit = |sum: &mut Vec<f32>, run: &Run| sum.iter_mut().zip(&run.weights[l]).for_each(|(s, p)| *s += p);
        let table = self
            .network
            .fold(self.threads, &self.sample, &Change::default(), |_| vec![0f32; P * heads * POSITIONS], visit)
            .concat();
        let count = self.sample.0[0].len() as f32;
        let table: Vec<f32> = table.into_iter().map(|sum| sum / count).collect();
        let parts = Additive::of(&table);
        for h in 0..heads {
            let j = h * POSITIONS + 1;
            let (own, of_x, of_c) = (
                column(&table, heads * POSITIONS, j),
                column(&parts.of_quotient, heads * POSITIONS, j),
                column(&parts.of_shift, heads * POSITIONS, j),
            );
            let variance = own.iter().map(|&p| (f64::from(p) - parts.mean[j]).powi(2)).sum::<f64>() / (P * P) as f64;
            let name = format!("softmax {}, head {}, weight on b", l + 1, h + 1);
            readings.put(format!("{name}: mean"), parts.mean[j]);
            readings.put(format!("{name}: deviation"), self.means.softmax_variance[l][j].sqrt());
            readings.put(format!("{name}: share that is a function of x"), 100.0 * power(&of_x) / P as f64 / variance);
            readings.put(format!("{name}: share that is a function of c"), 100.0 * power(&of_c) / P as f64 / variance);
            readings.put(
                format!("{name}: its function of x, best wave"),
                100.0 * Spectrum::of(&of_x, Basis::Waves).largest().1,
            );
            readings.put(
                format!("{name}: its function of x, best character"),
                100.0 * Spectrum::of(&of_x, Basis::Characters).largest().1,
            );
        }
    }

    /// Lines in place of SiLU, of the units of block `l`, at `c` or at `b`.
    pub fn lines(&self, l: usize, at_c: bool) -> (usize, Vec<[f32; 3]>) {
        (l, Means::curves(&if at_c { &self.means.moments } else { &self.means.moments_b }[l], 1))
    }

    pub fn hold(&self, l: usize) -> (usize, Softmax) {
        (l, Softmax::Held(self.mean_softmax(l)))
    }

    fn deal(&self, l: usize) -> (usize, Softmax) {
        let visit = |all: &mut Vec<f32>, run: &Run| all.extend(&run.weights[l]);
        let pool = self.network.fold(self.threads, &self.sample, &Change::default(), |_| Vec::new(), visit).concat();
        (l, Softmax::Dealt(Arc::new(pool), self.seed + 11))
    }

    /// The errors of the lines of block `l`'s units, one row for each triple of the sample, or pair at `b`, dealt out.
    fn deal_errors(&self, l: usize, at_c: bool) -> (usize, Arc<Vec<f32>>, u64) {
        let (ffn, lines) = (self.network.shape.ffn, self.lines(l, at_c).1);
        let visit = |all: &mut Vec<f32>, run: &Run| {
            let (inputs, acts) = if at_c { (&run.inputs[l], &run.acts[l]) } else { (&run.inputs_b[l], &run.acts_b[l]) };
            for (inputs, acts) in inputs.chunks_exact(ffn).zip(acts.chunks_exact(ffn)) {
                all.extend(inputs.iter().zip(acts).zip(&lines).map(|((n, y), line)| y - line[0] - n * line[1]));
            }
        };
        let pool = self.network.fold(self.threads, &self.sample, &Change::default(), |_| Vec::new(), visit).concat();
        (l, Arc::new(pool), self.seed + 12)
    }

    /// Every nonlinear part alone made linear, and several at once: which of them make the waves.
    pub fn births(&self, readings: &mut Readings) {
        let last = self.last();
        for l in 0..=last {
            self.try_out(
                readings,
                &format!("softmax {} at c held", l + 1),
                &Change { softmax: vec![self.hold(l)], ..Change::default() },
            );
        }
        for l in 0..last {
            self.try_out(
                readings,
                &format!("SiLU {} at c by lines", l + 1),
                &Change { curve_c: vec![self.lines(l, true)], ..Change::default() },
            );
        }
        for l in 0..last {
            let softmax_b = vec![(l, self.means.softmax_b[l].clone())];
            self.try_out(readings, &format!("softmax {} at b held", l + 1), &Change { softmax_b, ..Change::default() });
        }
        for l in 0..last {
            self.try_out(
                readings,
                &format!("SiLU {} at b by lines", l + 1),
                &Change { curve_b: vec![self.lines(l, false)], ..Change::default() },
            );
        }
        // The controls: the same variation, dealt out among the triples.
        for l in [last - 1, last] {
            self.try_out(
                readings,
                &format!("softmax {} at c dealt", l + 1),
                &Change { softmax: vec![self.deal(l)], ..Change::default() },
            );
        }
        let dealt = Change {
            curve_c: vec![self.lines(last - 1, true)],
            errors_c: vec![self.deal_errors(last - 1, true)],
            ..Change::default()
        };
        self.try_out(readings, &format!("SiLU {last} at c by lines, their errors dealt"), &dealt);
        let dealt = Change {
            curve_b: vec![self.lines(last - 1, false)],
            errors_b: vec![self.deal_errors(last - 1, false)],
            ..Change::default()
        };
        self.try_out(readings, &format!("SiLU {last} at b by lines, their errors dealt"), &dealt);
        // The last two at c, the only ones after which the waves may be few, and each with its norm.
        let two =
            Change { softmax: vec![self.hold(last)], curve_c: vec![self.lines(last - 1, true)], ..Change::default() };
        self.try_out(readings, "both last nonlinear parts at c: softmax 4 held and SiLU 3 by lines", &two);
        let dealt =
            Change { softmax: vec![self.deal(last)], errors_c: vec![self.deal_errors(last - 1, true)], ..two.clone() };
        self.try_out(readings, "both last nonlinear parts at c, their variation dealt", &dealt);
        let block = |blocks: &[usize]| Change {
            softmax: blocks.iter().map(|&l| self.hold(l)).collect(),
            curve_c: blocks.iter().filter(|&&l| l < last).map(|&l| self.lines(l, true)).collect(),
            ..Change::default()
        };
        self.try_out(readings, "block 3 at c linear and softmax 4 held", &block(&[last - 1, last]));
        self.try_out(readings, "all of c linear before the last units", &block(&(0..=last).collect::<Vec<_>>()));
        let at_b = Change {
            softmax_b: (1..last).map(|l| (l, self.means.softmax_b[l].clone())).collect(),
            curve_b: (1..last).map(|l| self.lines(l, false)).collect(),
            ..Change::default()
        };
        self.try_out(readings, "blocks 2 and 3 at b linear", &at_b);
        let three = Change { curve_b: vec![self.lines(last - 1, false)], ..two };
        self.try_out(readings, "SiLU 3 by lines at b and at c, softmax 4 held", &three);
        // The last attention by its weights alone, and by its values alone.
        let width = self.network.shape.width;
        let mean_b: Vec<f32> = (0..width)
            .map(|j| column(&self.means.states_b[2 * last], width, j).iter().sum::<f32>() / P as f32)
            .collect();
        let of_c = Additive::of(&self.means.states[2 * last]);
        let mut values = [vec![0f32; width], vec![0f32; P * width]];
        product(self.network.value(last), &mean_b, &mut values[0]);
        for (c, value) in values[1].chunks_exact_mut(width).enumerate() {
            let state: Vec<f32> = (0..width).map(|j| of_c.mean[j] as f32 + of_c.of_shift[c * width + j]).collect();
            product(self.network.value(last), &state, value);
        }
        self.try_out(
            readings,
            "last attention by its weights alone",
            &Change { values: vec![(last, values)], ..Change::default() },
        );
        self.try_out(
            readings,
            "norm of the last attention held",
            &Change { size: vec![(2 * last, self.means.sizes[2 * last][0] as f32)], ..Change::default() },
        );
    }

    /// The units of block `l` as functions of `x`, at `c` or at `b`: how many values and how many characters each needs. Returns for each
    /// value the unit that has at least half of its power there, if any: the strongest, with what it gives there.
    pub fn coders(&self, readings: &mut Readings, l: usize, at_c: bool) -> Vec<Option<(usize, f64)>> {
        let (width, ffn) = (self.network.shape.width, self.network.shape.ffn);
        let name = format!("units {} at {}", l + 1, if at_c { "c" } else { "b" });
        let acts = &self.means.acts_b[l];
        let (table, mean) = if at_c {
            let parts = Additive::of(&self.means.fired[l]);
            (parts.of_quotient, parts.mean)
        } else {
            (
                centered(acts),
                (0..ffn).map(|v| column(acts, ffn, v).iter().map(|&y| f64::from(y)).sum::<f64>() / P as f64).collect(),
            )
        };
        let units: Vec<Vec<f32>> = (0..ffn).map(|v| column(&table, ffn, v)).collect();
        // Each unit by the power of what it writes about x.
        let weights: Vec<f64> = units
            .iter()
            .enumerate()
            .map(|(v, f)| power(f) * power(&self.network.down(l)[v * width..(v + 1) * width]))
            .collect();
        let total: f64 = weights.iter().sum();
        let weigh = |of: &dyn Fn(&[f32]) -> f64| {
            units.iter().zip(&weights).filter(|(_, w)| **w > 1e-9 * total).map(|(f, w)| w * of(f)).sum::<f64>() / total
        };
        readings.put(format!("{name}: values of x in use, of 97"), weigh(&|f| 97.0 * spread(f)));
        let mut order: Vec<usize> = (0..ffn).collect();
        order.sort_by(|&a, &b| weights[b].total_cmp(&weights[a]));
        let sums = order.iter().scan(0.0, |sum, &v| {
            *sum += weights[v];
            Some(*sum)
        });
        readings.put(
            format!("{name}: how many write 90% of what they write about x"),
            (1 + sums.take_while(|sum| *sum < 0.9 * total).count()) as f64,
        );
        // A unit fires where SiLU's mean output is above 0.
        let fires = |v: usize| (0..P).filter(|x| f64::from(units[v][*x]) + mean[v] > 0.0).count() as f64;
        readings.put(
            format!("{name}: values of x at which they fire"),
            weights.iter().enumerate().map(|(v, w)| w * fires(v)).sum::<f64>() / total,
        );
        readings.put(
            format!("{name}: characters for 90% of the x they give"),
            weigh(&|f| Spectrum::of(f, Basis::Characters).holding(0.9).len() as f64),
        );
        readings.put(
            format!("{name}: best wave of the x they give"),
            weigh(&|f| 100.0 * Spectrum::of(f, Basis::Waves).largest().1),
        );
        if l + 1 == self.last() {
            // The strongest writers alone, the others at their mean output, as long as 90% of the waves come.
            let moments = if at_c { &self.means.moments[l] } else { &self.means.moments_b[l] };
            let alone = |count: usize| {
                let fixed = (0..ffn)
                    .map(|v| if order[..count].contains(&v) { f32::NAN } else { moments[v].mean_output() as f32 })
                    .collect();
                self.run(&Change { fixed: vec![(l, at_c, fixed)], ..Change::default() })
            };
            let (mut low, mut high) = (0, ffn);
            while high - low > 1 {
                let middle = usize::midpoint(low, high);
                if self.waves_read(&alone(middle).1) >= 0.9 { high = middle } else { low = middle }
            }
            readings.put(format!("{name}: the fewest strongest for 90% of the waves"), high as f64);
            let (right, inputs) = alone(0);
            readings.put(format!("right: {name} at their means"), 100.0 * right);
            readings.put(format!("waves: {name} at their means"), 100.0 * self.waves_read(&inputs));
        }
        if at_c {
            // How the units' inputs, their means over the triples of a pair (x, c), divide.
            let parts = Additive::of(&self.means.inputs[l]);
            let shares = |v: usize| -> [f64; 3] {
                let whole = column(&self.means.inputs[l], ffn, v)
                    .iter()
                    .map(|&n| (f64::from(n) - parts.mean[v]).powi(2))
                    .sum::<f64>();
                let [x, c] = [&parts.of_quotient, &parts.of_shift]
                    .map(|table| P as f64 * power(&column(table, ffn, v)) / whole.max(1e-12));
                [x, c, 1.0 - x - c]
            };
            for (i, part) in ["a function of x", "a function of c", "neither"].iter().enumerate() {
                let mean = weights.iter().enumerate().map(|(v, w)| w * shares(v)[i]).sum::<f64>() / total;
                readings.put(format!("{name}: share of what they read that is {part}"), 100.0 * mean);
            }
        }
        let mut own: Vec<Option<(usize, f64)>> = vec![None; P];
        let mut strongest = [0f64; P];
        for (v, f) in units.iter().enumerate() {
            let x = (0..P).max_by(|&a, &b| f[a].abs().total_cmp(&f[b].abs())).unwrap_or(0);
            let at = f64::from(f[x]);
            if at * at >= 0.5 * power(f) && weights[v] > strongest[x] {
                strongest[x] = weights[v];
                own[x] = Some((v, at));
            }
        }
        readings.put(format!("{name}: values with a unit of their own"), own.iter().flatten().count() as f64);
        own
    }

    /// The table edited: the units of two values write each other's columns of Down. How many of the answers of the two values go
    /// to the other's, and how many of all others stay right.
    pub fn edits(&self, readings: &mut Readings, l: usize, at_c: bool, own: &[Option<(usize, f64)>]) {
        let mut values: Vec<usize> = (0..P).filter(|&x| own[x].is_some()).collect();
        Random(self.seed ^ 0x65646974).shuffle(&mut values);
        let (mut moved, mut stayed, mut others, mut count) = (0.0, 0.0, 0.0, 0.0);
        for pair in values.chunks_exact(2).take(12) {
            let [Some((first, at_first)), Some((second, at_second))] = [own[pair[0]], own[pair[1]]] else { continue };
            let change = Change {
                exchange: vec![(l, at_c, [first, second], (at_second / at_first) as f32)],
                ..Change::default()
            };
            let visit = |hits: &mut [f64; 3], run: &Run| {
                let other = pair.iter().position(|&x| x == run.x).map(|at| pair[1 - at]);
                for (c, scores) in run.scores.chunks_exact(P).enumerate() {
                    let best = (0..P).max_by(|&a, &b| scores[a].total_cmp(&scores[b])).unwrap_or(0);
                    hits[0] += f64::from(best == (run.x + c) % P);
                    hits[1] += f64::from(other.is_some_and(|other| best == (other + c) % P));
                    hits[2] += 1.0;
                }
            };
            let hits = self.network.fold(self.threads, &self.sample, &change, |_| [0.0; 3], visit);
            let sum =
                |i: usize, inside: bool| (0..P).filter(|x| pair.contains(x) == inside).map(|x| hits[x][i]).sum::<f64>();
            moved += sum(1, true) / sum(2, true);
            stayed += sum(0, true) / sum(2, true);
            others += sum(0, false) / sum(2, false);
            count += 1.0;
        }
        if count > 0.0 {
            let name = format!("columns of Down exchanged, units {} at {}", l + 1, if at_c { "c" } else { "b" });
            readings.put(format!("{name}: pairs of values"), count);
            readings.put(format!("{name}: their answers on each other's"), 100.0 * moved / count);
            readings.put(format!("{name}: their answers still right"), 100.0 * stayed / count);
            readings.put(format!("{name}: right for all other values"), 100.0 * others / count);
        }
    }

    /// The code of the values that the feed-forwards make, at both positions, and the table that Down keeps of them.
    pub fn code(&self, readings: &mut Readings) {
        for l in 0..self.last() {
            for at_c in [false, true] {
                let own = self.coders(readings, l, at_c);
                if own.iter().flatten().count() >= 24 {
                    self.edits(readings, l, at_c, &own);
                }
            }
        }
    }

    /// The last block's units: by lines, by parabolas, with parts of their inputs, and fewer of them.
    pub fn adders(&self, readings: &mut Readings) {
        let (ffn, last) = (self.network.shape.ffn, self.last());
        let lines = Change { curve_c: vec![self.lines(last, true)], ..Change::default() };
        self.try_out(readings, "SiLU 4 by lines", &lines);
        self.try_out(
            readings,
            "SiLU 4 by lines, their errors dealt",
            &Change { errors_c: vec![self.deal_errors(last, true)], ..lines },
        );
        let parabolas =
            Change { curve_c: vec![(last, Means::curves(&self.means.moments[last], 2))], ..Change::default() };
        self.try_out(readings, "SiLU 4 by parabolas", &parabolas);
        let parts = Additive::of(&self.means.inputs[last]);
        let others: Vec<usize> = (1..=FREQUENCIES).filter(|k| !self.used.contains(k)).collect();
        for (name, table) in [
            ("m + f(x) + g(c)", parts.table()),
            ("the used waves alone", parts.in_waves(&self.used).table()),
            ("one wave each", parts.in_one_wave().table()),
            ("all other waves alone", parts.in_waves(&others).table()),
        ] {
            self.try_out(
                readings,
                &format!("last units read {name}"),
                &Change { input: vec![(last, table)], ..Change::default() },
            );
        }
        let candidates = units_on_candidates(self.network);
        // Each unit's share of the scores that the units give together: its covariance with them.
        let mut useful = vec![0f64; ffn];
        for fired in self.means.fired[last].chunks_exact(ffn) {
            let mut scores = vec![0f32; P];
            for (score, row) in scores.iter_mut().zip(candidates.chunks_exact(ffn)) {
                *score = row.iter().zip(fired).map(|(d, f)| d * f).sum();
            }
            for (u, sum) in useful.iter_mut().enumerate() {
                *sum += f64::from(fired[u])
                    * scores
                        .iter()
                        .zip(candidates.iter().skip(u).step_by(ffn))
                        .map(|(s, d)| f64::from(s * d))
                        .sum::<f64>();
            }
        }
        let mut order: Vec<usize> = (0..ffn).collect();
        order.sort_by(|&a, &b| useful[b].total_cmp(&useful[a]));
        let kept = |some: &[usize]| -> f64 {
            let fixed: Vec<f32> = (0..ffn)
                .map(|u| if some.contains(&u) { f32::NAN } else { self.means.moments[last][u].mean_output() as f32 })
                .collect();
            self.run(&Change { fixed: vec![(last, true, fixed)], ..Change::default() }).0
        };
        let (mut low, mut high) = (0, ffn);
        while high - low > 1 {
            let middle = usize::midpoint(low, high);
            if kept(&order[..middle]) >= 0.99 { high = middle } else { low = middle }
        }
        readings.put("last units: the fewest best for 99% right", high as f64);
        let mut random = Random(self.seed ^ 0x756e697473);
        let draws: Vec<f64> = (0..5)
            .map(|_| {
                let mut all = order.clone();
                random.shuffle(&mut all);
                100.0 * kept(&all[..high])
            })
            .collect();
        readings.put("right: as many last units drawn, the median draw", median(&draws));
        readings.put("right: as many last units drawn, the best draw", draws.into_iter().fold(0.0, f64::max));
    }

    /// Functions of `x` taken out of both rows in front of the last block, and, for what a linear map would do, with its softmax and norm
    /// held; and by the formula, out of the used waves alone.
    pub fn removals(&self, readings: &mut Readings) {
        let (last, width) = (self.last(), self.network.shape.width);
        let at_b = centered(&self.means.states_b[2 * last]);
        let at_c = centered(&self.means.states[2 * last]);
        let inputs = Additive::of(&self.means.inputs[last]).in_waves(&self.used);
        // Both rows side by side, the one at b as often as there are values of c.
        let joint: Vec<f32> = at_b.iter().map(|v| v * (P as f32).sqrt()).collect();
        let both: Vec<f32> = joint
            .chunks_exact(width)
            .zip(at_c.chunks_exact(P * width))
            .flat_map(|(b, c)| b.iter().chain(c).copied())
            .collect();
        let order = Spectrum::of(&both, Basis::Characters).order();
        let mut random = Random(self.seed ^ 0x72656d6f7661);
        let mut take = |name: &str, functions: &[Vec<f64>]| {
            let gone = |table: &[f32]| negated(projected(table, functions));
            readings.put(
                format!("before block 4 without {name}: the share of x taken"),
                100.0 * power(&gone(&both)) / power(&both),
            );
            let change = Change {
                shift_b: vec![(2 * last, gone(&at_b))],
                shift_c: vec![(2 * last, gone(&at_c))],
                ..Change::default()
            };
            self.try_out(readings, &format!("before block 4 without {name}"), &change);
            let linear = Change {
                softmax: vec![self.hold(last)],
                size: vec![(2 * last, self.means.sizes[2 * last][0] as f32)],
                ..change
            };
            self.try_out(readings, &format!("before block 4 without {name}, attention 4 linear"), &linear);
            let mut parts = Additive {
                mean: inputs.mean.clone(),
                of_quotient: inputs.of_quotient.clone(),
                of_shift: inputs.of_shift.clone(),
            };
            parts.of_quotient.iter_mut().zip(gone(&inputs.of_quotient)).for_each(|(a, b)| *a += b);
            readings.put(
                format!("right: the formula without {name}"),
                100.0 * right(&scores_of_units(self.network, &parts.table(), None)),
            );
        };
        take("the 24 strongest characters", &functions_of(Basis::Characters, &order[..24]));
        take("the 24 weakest characters", &functions_of(Basis::Characters, &order[24..]));
        take("48 random directions", &random_functions(48, &mut random));
        take("the used waves", &functions_of(Basis::Waves, &self.used));
        take("as many strongest characters", &functions_of(Basis::Characters, &order[..self.used.len()]));
        let others: Vec<usize> = (1..=FREQUENCIES).filter(|k| !self.used.contains(k)).collect();
        take("all other waves", &functions_of(Basis::Waves, &others));
    }

    /// The scores by formulas of the waves used.
    pub fn formulas(&self, readings: &mut Readings) {
        let last = self.last();
        let mut put = |name: &str, formula: &[f32]| {
            readings.put(format!("share of the scores: {name}"), 100.0 * self.means.share(formula));
            readings.put(format!("the same up to one factor: {name}"), 100.0 * self.means.likeness(formula));
            readings.put(format!("right: {name}"), 100.0 * right(formula));
        };
        put("the mean of (x, c)", &self.means.scores);
        put("the network's own clock", &told_by(&clock(&self.means.scores)));
        let functions = functions_of(Basis::Waves, &self.used);
        let in_used = |clock: &[f64]| -> Vec<f64> {
            projected(&clock.iter().map(|&v| v as f32).collect::<Vec<f32>>(), &functions)
                .into_iter()
                .map(f64::from)
                .collect()
        };
        put("the network's own clock in the used waves", &told_by(&in_used(&clock(&self.means.scores))));
        let parts = Additive::of(&self.means.inputs[last]);
        put("units that read the mean of (x, c)", &scores_of_units(self.network, &self.means.inputs[last], None));
        let waves = parts.in_waves(&self.used);
        let formula = scores_of_units(self.network, &waves.table(), None);
        put("units that read the used waves", &formula);
        let stream = Additive::of(&self.means.states[2 * last + 1]).in_waves(&self.used).table();
        put(
            "the stream and the units, both in the used waves",
            &scores_of_block(self.network, &stream, &waves.table()),
        );
        put("units that read one wave each", &scores_of_units(self.network, &parts.in_one_wave().table(), None));
        let parabolas = Means::curves(&self.means.moments[last], 2);
        put("clock of the units that read the used waves", &told_by(&in_used(&clock(&formula))));
        let told = closed_form(
            &waves,
            &units_on_candidates(self.network),
            &parabolas,
            &self.used,
            self.means.sizes[2 * last + 1][0],
        );
        put("closed form: one amplitude a wave from the weights", &told_by(&told));
    }
}

/// `Σ_j Re[G_j e^{i ω_j t}]` at each distance `t` of a candidate from `x + c`, `G_j = Σ_u s_u A_uj B_uj D_uj e^{i(δ − φ − θ)} / (2 ρ)`: unit `u`
/// reads `A cos(ω_j x + φ) + B cos(ω_j c + θ)`, squares it with the coefficient `s_u` and gives candidate `q` `D cos(ω_j q + δ)`, `ρ` the root
/// mean square of the write.
pub fn closed_form(
    inputs: &Additive,
    candidates: &[f32],
    parabolas: &[[f32; 3]],
    used: &[usize],
    size: f64,
) -> Vec<f64> {
    let units = inputs.mean.len();
    let amplitude = |table: &[f32], u: usize, j: usize| -> [f64; 2] {
        let mut sum = [0.0; 2];
        for v in 0..P {
            let angle = TAU * (j * v % P) as f64 / P as f64;
            let value = 2.0 / P as f64 * f64::from(table[v * units + u]);
            sum[0] += value * angle.cos();
            sum[1] -= value * angle.sin();
        }
        sum
    };
    let times = |a: [f64; 2], b: [f64; 2]| [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
    let mut out = vec![0.0; P];
    for &j in used {
        let mut sum = [0.0; 2];
        for (u, parabola) in parabolas.iter().enumerate() {
            let both = times(amplitude(&inputs.of_quotient, u, j), amplitude(&inputs.of_shift, u, j));
            let all = times(amplitude(candidates, u, j), [both[0], -both[1]]);
            sum = [0, 1].map(|i| sum[i] + f64::from(parabola[2]) * all[i] / (2.0 * size));
        }
        for (t, value) in out.iter_mut().enumerate() {
            let angle = TAU * (j * t % P) as f64 / P as f64;
            *value += sum[0] * angle.cos() - sum[1] * angle.sin();
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One value apart from all others is one direction, 97 values each apart are 96, a wave with both phases 2.
    #[test]
    fn directions_are_counted() {
        let apart: Vec<f32> = (0..P * P).map(|i| f32::from(i / P == i % P)).collect();
        assert!((directions(&centered(&apart)) - 96.0).abs() < 1e-3);
        let one: Vec<f32> = (0..P).map(|x| f32::from(x == 5)).collect();
        assert!((directions(&centered(&one)) - 1.0).abs() < 1e-3);
        let wave: Vec<f32> = functions_of(Basis::Waves, &[9]).concat().into_iter().map(|v| v as f32).collect();
        let wave: Vec<f32> = (0..2 * P).map(|i| wave[i % 2 * P + i / 2]).collect();
        assert!((directions(&wave) - 2.0).abs() < 1e-3);
    }

    /// Units that add in three waves by squaring: the closed form is the clock of their scores, and the whole of them when their
    /// phases cancel what is no sum.
    #[test]
    fn the_closed_form_is_the_clock_of_units_that_square() {
        let used = [3, 10, 41];
        let (steps, units) = (8, 3 * 8 * 8);
        let mut inputs =
            Additive { mean: vec![0.5; units], of_quotient: vec![0.0; P * units], of_shift: vec![0.0; P * units] };
        let mut candidates = vec![0f32; P * units];
        for u in 0..units {
            let j = used[u / 64];
            let (phase, other) = (TAU * (u % steps) as f64 / 8.0, TAU * (u / steps % steps) as f64 / 8.0);
            for v in 0..P {
                let angle = TAU * (j * v % P) as f64 / P as f64;
                inputs.of_quotient[v * units + u] = (0.3 * (angle + phase).cos()) as f32;
                inputs.of_shift[v * units + u] = (0.7 * (angle + other).cos()) as f32;
                candidates[v * units + u] = (0.1 * (u / 64 + 1) as f64 * (angle + phase + other).cos()) as f32;
            }
        }
        let parabolas = vec![[0.2, 0.4, 0.25]; units];
        let told = closed_form(&inputs, &candidates, &parabolas, &used, 2.0);
        // 64 units a wave, each 0.25 · 0.3 · 0.7 · 0.1 (i + 1) / (2 · 2).
        for (t, value) in told.iter().enumerate() {
            let exact: f64 = (0..3)
                .map(|i| {
                    64.0 * 0.25 * 0.3 * 0.7 * 0.1 * (i + 1) as f64 / 4.0
                        * (TAU * (used[i] * t % P) as f64 / P as f64).cos()
                })
                .sum();
            assert!((value - exact).abs() < 1e-6, "{t}: {value} {exact}");
        }
        // The scores that the units give one by one.
        let table = inputs.table();
        for (x, c, q) in [(3, 90, 11), (0, 0, 0), (55, 60, 18), (96, 1, 40)] {
            let score: f64 = (0..units)
                .map(|u| {
                    let n = f64::from(table[(x * P + c) * units + u]);
                    (0.2 + 0.4 * n + 0.25 * n * n) * f64::from(candidates[q * units + u]) / 2.0
                })
                .sum();
            let t = (q + 2 * P - x - c) % P;
            assert!((score - told[t]).abs() < 1e-5, "{score} {}", told[t]);
        }
    }
}
