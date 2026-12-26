//! Twins of one network that part at a saved epoch (`waves/count.md`): each arm takes the whole state of the
//! network, Adam's moments and the order of its minibatches included, changes one thing, and trains on. The
//! difference between the arms is then the effect of that thing.
//!
//! - `plain` changes nothing;
//! - `raise=F` and `lower=F` multiply a random half of the 48 waves of the number table by `F` and the other half by
//!   `1/F`, and the other way round: they give the same waves a head start and a handicap;
//! - `raise-down=F` and `lower-down=F` do the same to the waves of `w` through `Down`, by `F³`, so that the first lead is
//!   that of a table changed by `F`. Not a clean change, see `race_lead::scale_down`;
//! - `level` gives all waves of the table one power and, through `Down`, all waves one amplitude in the answers (`race_lead`).
//!   Not clean either;
//! - `spread=F` multiplies the spread of the logarithms of the 48 amplitudes of the clock by about `F`, through the number
//!   table alone: `0` makes the waves nearly level, `2` doubles every head start;
//! - `sharpness=T` trains on the cross-entropy of `T` times the logits from here on;
//! - `epsilon=E` gives AdamW another `epsilon` from here on: a gradient well below it moves the weights in proportion to itself;
//! - `offset=N:B` adds `B` in the loss to the logits of the candidates `q` with `log a − log b − log q = ±D`, `D` the
//!   `N`-th draw of the seed: the network is as it was, but these wrong answers now cost more.

use crate::Result;
use crate::data::{self, P, Random, Row, Sampler, Split};
use crate::engine::{AdamW, Engine, State};
use crate::explain::Spectrum;
use crate::model::Shape;
use crate::probe;
use crate::race_count;
use crate::race_lead;
use crate::spectrum::discrete_log;
use std::collections::BTreeMap;

const ORDER: usize = P - 1;
const FREQUENCIES: usize = ORDER / 2;

pub const HEADER: &str = "seed,from,arm,epoch,frequency,mark,amplitude,table_share,push,numerator_read,divisor_read,write,\
                          table_kept,up_kept,write_kept,table_slope,up_slope,down_slope";

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Arm {
    Plain,
    Tilt { factor: f64, raised: bool, down: bool },
    Level,
    Spread(f64),
    Sharpness(f64),
    Epsilon(f64),
    Offset { draw: usize, bonus: f64 },
}

impl std::str::FromStr for Arm {
    type Err = Box<dyn std::error::Error + Send + Sync>;

    fn from_str(text: &str) -> Result<Self> {
        match text {
            "plain" => return Ok(Self::Plain),
            "level" => return Ok(Self::Level),
            _ => {}
        }
        let (name, value) = text.split_once('=').ok_or("an arm is plain, level or NAME=VALUE")?;
        match name {
            "raise" | "lower" | "raise-down" | "lower-down" => Ok(Self::Tilt {
                factor: value.parse()?,
                raised: name.starts_with("raise"),
                down: name.ends_with("-down"),
            }),
            "spread" => Ok(Self::Spread(value.parse()?)),
            "sharpness" => Ok(Self::Sharpness(value.parse()?)),
            "epsilon" => Ok(Self::Epsilon(value.parse()?)),
            "offset" => {
                let (draw, bonus) = value.split_once(':').ok_or("offset=DRAW:BONUS")?;
                Ok(Self::Offset { draw: draw.parse()?, bonus: bonus.parse()? })
            }
            _ => Err(format!("unknown arm {name}").into()),
        }
    }
}

/// Which half of the 48 waves a seed raises: 24 times `1`, 24 times `−1`.
pub fn halves(seed: u32) -> Vec<f64> {
    let mut marks: Vec<f64> = (0..FREQUENCIES).map(|place| if place % 2 == 0 { 1.0 } else { -1.0 }).collect();
    Random(u64::from(seed) ^ 0x6865_6164_5f73_7461).shuffle(&mut marks);
    marks
}

/// The offset `1..=48` of one draw of a seed.
pub fn offset(seed: u32, draw: usize) -> usize {
    let mut offsets: Vec<usize> = (1..=FREQUENCIES).collect();
    Random(u64::from(seed) ^ 0x6f66_6673_6574_0001).shuffle(&mut offsets);
    offsets[draw]
}

impl Arm {
    /// What the arm does to each wave: its sign in a tilt, `1 − cos(2πkD/96)` for an offset `D`.
    fn marks(self, seed: u32) -> Vec<f64> {
        match self {
            Self::Tilt { .. } => halves(seed),
            Self::Offset { draw, .. } => {
                (1..=FREQUENCIES).map(|frequency| race_count::gap(frequency, offset(seed, draw))).collect()
            }
            _ => vec![0.0; FREQUENCIES],
        }
    }

    /// The weights that the arm starts from.
    fn weights(self, seed: u32, params: &[f32], shape: Shape) -> Vec<f32> {
        let gains: Vec<f64> = match self {
            Self::Tilt { factor, raised, down } => {
                let power = if raised { 1.0 } else { -1.0 } * if down { 3.0 } else { 1.0 };
                let gains: Vec<f64> = halves(seed).iter().map(|mark| factor.powf(power * mark)).collect();
                if down {
                    return race_lead::scale_down(params, shape, &gains);
                }
                gains
            }
            Self::Level => return race_lead::level(params, shape),
            Self::Spread(factor) => spread_gains(&race_count::read(params, shape).clock, factor),
            _ => return params.to_vec(),
        };
        scale_waves(params, shape.width, &gains)
    }
}

/// The gains of the table's waves that turn `ln S_k` into `factor · ln S_k` about its mean: the table stands three
/// times in `S_k`. A wave with no positive amplitude is left as it is.
pub fn spread_gains(clock: &[f64], factor: f64) -> Vec<f64> {
    let logs: Vec<f64> = clock.iter().filter(|&&scale| scale > 0.0).map(|scale| scale.ln()).collect();
    let mean = logs.iter().sum::<f64>() / logs.len() as f64;
    let gain = |&scale: &f64| if scale > 0.0 { ((factor - 1.0) * (scale.ln() - mean) / 3.0).exp() } else { 1.0 };
    clock.iter().map(gain).collect()
}

/// The weights with the wave `k` of the number table times `gains[k − 1]`.
pub fn scale_waves(params: &[f32], width: usize, gains: &[f64]) -> Vec<f32> {
    let rows =
        params[..P * width].chunks(width).map(|row| row.iter().map(|&value| f64::from(value)).collect()).collect();
    let table = Spectrum::of(&rows).table(|frequency| (if frequency == 0 { 1.0 } else { gains[frequency - 1] }, 0));
    let mut changed = params.to_vec();
    changed.iter_mut().zip(table.iter().flatten()).for_each(|(weight, &value)| *weight = value as f32);
    changed
}

/// `p − e_y` over the rows for the softmax `p` of `sharpness` times the logits, to which `bonus` is added at
/// the candidates `±offset` steps of the discrete log from the answer.
fn residual(logits: &[f32], rows: &[Row], sharpness: f64, bonus: Option<(usize, f64)>, log: &[usize]) -> Vec<f32> {
    let mut all = Vec::with_capacity(logits.len());
    for (row, &[a, _, label]) in logits.chunks(P).zip(rows) {
        let mut values: Vec<f64> = row.iter().map(|&logit| sharpness * f64::from(logit)).collect();
        if let Some((offset, bonus)) = bonus
            && a != 0
        {
            for (candidate, value) in values.iter_mut().enumerate().skip(1) {
                let distance = (log[label as usize] + ORDER - log[candidate]) % ORDER;
                if distance.min(ORDER - distance) == offset {
                    *value += bonus;
                }
            }
        }
        let top = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = values.iter().map(|value| (value - top).exp()).collect();
        let total: f64 = weights.iter().sum();
        all.extend(weights.iter().enumerate().map(|(candidate, weight)| {
            ((weight / total - if candidate == label as usize { 1.0 } else { 0.0 }) / rows.len() as f64) as f32
        }));
    }
    all
}

/// `−∂L/∂S_k` for a wave `S_k cos(2πk(log a − log b − log q)/96)` added to the logits of this network: `Σ_Δ p(Δ)
/// (1 − cos(2πkΔ/96))`, `p(Δ)` the mean probability on the trained cells of the candidate `Δ` steps off.
fn push(engine: &mut Engine, rows: &[Row], log: &[usize]) -> Result<Vec<f64>> {
    let mut wrong = vec![0.0; ORDER];
    for (row, &[a, _, label]) in probe::probabilities(engine, rows)?.iter().zip(rows) {
        if a != 0 {
            for candidate in 1..P {
                wrong[(log[label as usize] + ORDER - log[candidate]) % ORDER] += row[candidate] / rows.len() as f64;
            }
        }
    }
    let of =
        |frequency| wrong.iter().enumerate().map(move |(offset, weight)| weight * race_count::gap(frequency, offset));
    Ok((1..=FREQUENCIES).map(|frequency| of(frequency).sum()).collect())
}

/// Trains one arm of `seed` on from `state`, the state after epoch `from`, and hands the state and the push on
/// every wave to `read` at each of `epochs`.
pub fn run(
    engine: &mut Engine,
    shape: Shape,
    (seed, from, state): (u32, usize, &State),
    (arm, adamw): (Arm, AdamW),
    epochs: &[usize],
    mut read: impl FnMut(usize, State, Vec<f64>) -> Result<()>,
) -> Result<()> {
    let (_, log) = discrete_log();
    let split = Split::new(seed);
    engine.restore(&State { params: arm.weights(seed, &state.params, shape), ..state.clone() })?;
    let mut sampler = Sampler::new(seed, split.train.len());
    let updates = split.train.len().div_ceil(data::BATCH);
    for _ in 0..from * updates {
        sampler.next();
    }
    let (sharpness, bonus) = match arm {
        Arm::Sharpness(sharpness) => (sharpness, None),
        Arm::Offset { draw, bonus } => (1.0, Some((offset(seed, draw), bonus))),
        _ => (1.0, None),
    };
    let adamw = if let Arm::Epsilon(epsilon) = arm { AdamW { epsilon, ..adamw } } else { adamw };
    for epoch in from..=epochs.iter().copied().max().unwrap_or(from) {
        if epoch > from {
            for _ in 0..updates {
                let batch: Vec<Row> = sampler.next().iter().map(|&place| split.train[place]).collect();
                engine.forward(&batch)?;
                let logits = engine.read_logits(batch.len())?;
                engine.backward_logits(&residual(&logits, &batch, sharpness, bonus, &log))?;
                engine.update(adamw)?;
            }
        }
        if epochs.contains(&epoch) {
            let push = push(engine, &split.train, &log)?;
            read(epoch, engine.state()?, push)?;
        }
    }
    Ok(())
}

/// The 48 rows of one reading; `first` holds the weights that the arm started from.
pub fn rows(
    (seed, from, name): (u32, usize, &str),
    arm: Arm,
    epoch: usize,
    (first, state): (&[f32], &State),
    push: &[f64],
    shape: Shape,
) -> String {
    let reading = race_count::read(&state.params, shape);
    let factors = race_lead::factors(first, &state.params, shape);
    let kernel = race_lead::kernel(&state.params, state.under_root(), shape);
    let marks = arm.marks(seed);
    (0..FREQUENCIES)
        .map(|place| {
            let more: String =
                factors[place].iter().chain(&kernel[place][1..]).map(|value| format!(",{value:.6e}")).collect();
            format!(
                "{seed},{from},{name},{epoch},{},{:.4},{:.6e},{:.6e},{:.6e}{more}\n",
                place + 1,
                marks[place],
                reading.clock[place],
                reading.table[place],
                push[place]
            )
        })
        .collect()
}

/// The 48 waves of one reading, read back.
#[derive(Clone, Debug, Default)]
pub struct Field {
    pub mark: Vec<f64>,
    pub amplitude: Vec<f64>,
    pub table: Vec<f64>,
    pub push: Vec<f64>,
    /// The nine columns after `push`, which files of 24 December do not have: empty for those.
    pub more: Vec<[f64; 9]>,
}

impl Field {
    fn shares(&self) -> Vec<f64> {
        let total: f64 = self.amplitude.iter().filter(|&&value| value > 0.0).sum();
        self.amplitude.iter().map(|value| value / total).collect()
    }
}

/// `(from, arm, epoch) → seed → waves` of the rows that `rows` wrote.
pub type Fields = BTreeMap<(usize, String, usize), BTreeMap<u32, Field>>;

pub fn fields(texts: &[String]) -> Result<Fields> {
    let mut all = Fields::new();
    for line in texts.iter().flat_map(|text| text.lines()).filter(|line| !line.starts_with("seed")) {
        let parts: Vec<&str> = line.split(',').collect();
        let [seed, from, arm, epoch, _, mark, amplitude, table, push, ref more @ ..] = parts[..] else {
            return Err(format!("{line}: nine columns or eighteen").into());
        };
        let of_seed = all.entry((from.parse()?, arm.into(), epoch.parse()?)).or_default();
        let field = of_seed.entry(seed.parse()?).or_default();
        if field.mark.len() == FREQUENCIES {
            return Err(format!("{line}: this reading is in two of the files").into());
        }
        field.mark.push(mark.parse()?);
        field.amplitude.push(amplitude.parse()?);
        field.table.push(table.parse()?);
        field.push.push(push.parse()?);
        if !more.is_empty() {
            let values: Vec<f64> = more.iter().map(|value| value.parse()).collect::<std::result::Result<_, _>>()?;
            field.more.push(values.try_into().map_err(|_| format!("{line}: nine columns or eighteen"))?);
        }
    }
    Ok(all)
}

/// `mean ± standard error`, over networks.
fn mean_error(values: &[f64]) -> String {
    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    let square = values.iter().map(|value| (value - mean).powi(2)).sum::<f64>();
    format!("{mean:.2} ± {:.2} [{count}]", (square / (count * (count - 1.0).max(1.0))).sqrt())
}

/// The pairs of tilted arms in the files: the table's and those of `Down`.
fn tilted(all: &Fields) -> Vec<(String, String)> {
    let arm = |prefix: &str| all.keys().map(|key| key.1.clone()).find(|name| name.starts_with(prefix));
    [("raise=", "lower="), ("raise-down=", "lower-down=")]
        .into_iter()
        .filter_map(|(raise, lower)| Some((arm(raise)?, arm(lower)?)))
        .collect()
}

/// Of the waves with 5% of the sum of `amplitude`, the part whose `sign · mark` is positive; none if there is no such wave.
fn from_the_half(amplitude: &[f64], marks: &[f64], sign: f64) -> Option<f64> {
    let total: f64 = amplitude.iter().filter(|&&value| value > 0.0).sum();
    let main: Vec<usize> = (0..amplitude.len()).filter(|&place| amplitude[place] >= 0.05 * total).collect();
    let raised = main.iter().filter(|&&place| sign * marks[place] > 0.0).count();
    (!main.is_empty()).then(|| raised as f64 / main.len() as f64)
}

/// The mean of `mark · ln(raised / lowered)` over the waves of `chosen`: how far the raised half is ahead.
fn lead(raised: &Field, lowered: &Field, chosen: &[usize], marks: &[f64]) -> f64 {
    let of = |&place: &usize| marks[place] * (raised.amplitude[place] / lowered.amplitude[place]).ln();
    chosen.iter().map(of).sum::<f64>() / chosen.len() as f64
}

/// The rank correlation of `x` and `y`.
pub fn rank_correlation(x: &[f64], y: &[f64]) -> f64 {
    let ranks = |values: &[f64]| -> Vec<f64> {
        values
            .iter()
            .map(|value| {
                let below = values.iter().filter(|other| *other < value).count();
                let level = values.iter().filter(|other| *other == value).count();
                below as f64 + (level as f64 - 1.0) / 2.0
            })
            .collect()
    };
    let (x, y) = (ranks(x), ranks(y));
    let mean = (x.len() as f64 - 1.0) / 2.0;
    let product = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| (x - mean) * (y - mean)).sum::<f64>();
    product(&x, &y) / (product(&x, &x) * product(&y, &y)).sqrt()
}

fn spread(values: Vec<f64>) -> String {
    if values.is_empty() {
        return "none".into();
    }
    let count = values.len();
    let [low, median, high] = race_count::middle(values);
    format!("{median:.2} ({low:.2} to {high:.2}) [{count}]")
}

/// The head start: for each epoch the lead of the raised waves over the same waves lowered, how much the waves of
/// the plain twin have grown, the exponent `ln(lead / first lead) / growth`, and the winners in the raised half. The chance level of the
/// last is not 1/2: beside it stand the winners that the plain twin's amplitudes would have had the first lead been kept as it was.
pub fn lead_table(all: &Fields) -> Vec<String> {
    let mut lines = vec!["arm from epoch | lead | lead over the first | networks where it rose | growth of the plain twin, ln | exponent | lead with the halves of another seed | winners raised | the same if the first lead only stayed".into()];
    let starts: std::collections::BTreeSet<usize> = all.keys().map(|key| key.0).collect();
    for (from, (raise, lower)) in starts.iter().flat_map(|&from| tilted(all).into_iter().map(move |pair| (from, pair)))
    {
        let at = |name: &str, epoch: usize| all.get(&(from, name.to_string(), epoch));
        let epochs: Vec<usize> = all.keys().filter(|key| key.0 == from && key.1 == raise).map(|key| key.2).collect();
        for &epoch in &epochs {
            let [mut leads, mut ratios, mut growths, mut exponents, mut strangers, mut winners, mut kept] =
                [const { Vec::new() }; 7];
            let Some(seeds) = at(&raise, epoch) else { continue };
            for (seed, up) in seeds {
                let field = |name: &str, epoch: usize| at(name, epoch).and_then(|seeds| seeds.get(seed));
                let (Some(down), Some(plain)) = (field(&lower, epoch), field("plain", epoch)) else { continue };
                let (Some(first_up), Some(first_down), Some(first)) =
                    (field(&raise, from), field(&lower, from), field("plain", from))
                else {
                    continue;
                };
                let alive = [up, down, plain, first_up, first_down, first];
                let chosen: Vec<usize> =
                    (0..FREQUENCIES).filter(|&place| alive.iter().all(|field| field.amplitude[place] > 0.0)).collect();
                let now = lead(up, down, &chosen, &up.mark);
                let ratio = now / lead(first_up, first_down, &chosen, &up.mark);
                let growth =
                    chosen.iter().map(|&place| (plain.amplitude[place] / first.amplitude[place]).ln()).sum::<f64>()
                        / chosen.len() as f64;
                leads.push(now);
                ratios.push(ratio);
                growths.push(growth);
                if epoch > from && ratio > 0.0 {
                    exponents.push(ratio.ln() / growth);
                }
                strangers.push(lead(up, down, &chosen, &halves(seed + 1000)));
                for (arm, sign) in [(up, 1.0), (down, -1.0)] {
                    winners.extend(from_the_half(&arm.amplitude, &up.mark, sign));
                    let half = sign * lead(first_up, first_down, &chosen, &up.mark) / 2.0;
                    let moved: Vec<f64> =
                        plain.amplitude.iter().zip(&up.mark).map(|(value, mark)| value * (half * mark).exp()).collect();
                    kept.extend(from_the_half(&moved, &up.mark, sign));
                }
            }
            let rose = ratios.iter().filter(|&&ratio| ratio > 1.0).count();
            let mean = |values: &[f64]| values.iter().sum::<f64>() / values.len().max(1) as f64;
            lines.push(format!(
                "{raise} {from} {epoch} | {} | {} | {rose} of {} | {} | {} | {} | {:.3} | {:.3}",
                spread(leads),
                spread(ratios.clone()),
                ratios.len(),
                spread(growths),
                spread(exponents),
                spread(strangers),
                mean(&winners),
                mean(&kept)
            ));
        }
    }
    lines
}

/// The root of a function that rises through zero on `low..high`, by halving.
fn root(mut low: f64, mut high: f64, rises: impl Fn(f64) -> f64) -> f64 {
    for _ in 0..50 {
        let middle = (low + high) / 2.0;
        if rises(middle) < 0.0 { low = middle } else { high = middle }
    }
    (low + high) / 2.0
}

/// The exponent `θ` of `d ln y/dt = c y^θ` across waves of one network that share `c`: under it every `y^(−θ)`
/// falls by the same amount, so the last amplitudes follow from the first ones and one number. Least squares in
/// `ln y` over a grid of `θ` in steps of 0.05 and of that number.
pub fn exponent_across(first: &[f64], last: &[f64]) -> f64 {
    let pairs: Vec<(f64, f64)> = first
        .iter()
        .zip(last)
        .filter(|(first, last)| **first > 0.0 && **last > 0.0)
        .map(|(first, last)| (first.ln(), last.ln()))
        .collect();
    let mean = pairs.iter().map(|pair| pair.0).sum::<f64>() / pairs.len() as f64;
    let error = |exponent: f64, growth: f64| -> f64 {
        let foretold = |start: f64| {
            if exponent.abs() < 1e-9 {
                return start + growth;
            }
            let fall = (-exponent * mean).exp() - (-exponent * (mean + growth)).exp();
            -((-exponent * start).exp() - fall).ln() / exponent
        };
        let square = |&(start, end): &(f64, f64)| (end - foretold(start)).powi(2);
        let total: f64 = pairs.iter().map(square).sum();
        if total.is_nan() { f64::INFINITY } else { total }
    };
    let best = |exponent: f64| (0..=750).map(|step| error(exponent, step as f64 * 0.004)).fold(f64::INFINITY, f64::min);
    let grid = (-10..=30).map(|step| f64::from(step) * 0.05).map(|exponent| (best(exponent), exponent));
    grid.min_by(|x, y| x.0.total_cmp(&y.0)).map_or(f64::NAN, |found| found.1)
}

/// The lead between one reading and the next. Under `d ln y_k/dt = c_k y_k^θ`, `c_k` any speed of the wave's own, a small
/// lead of the wave `k` grows as `exp(θ G_k)`, `G_k` the growth of `ln y_k` in the plain twin; the table gives the `θ`
/// at which the leads of the first reading, each grown so, add up to those of the second. Beside it the part of the lead
/// that the three tables in `S_k` hold, the rest, which the units hold, and the exponent across the waves of the plain twin. The last
/// column takes for `G_k` the mean growth in the two tilted arms: where a tilt has changed all amplitudes at once, only that one is a growth of theirs.
pub fn settled_table(all: &Fields) -> Vec<String> {
    let mut lines = vec!["arm from, first to second reading | exponent of the lead, wave by wave | exponent across the plain waves | lead held by the tables at the second | by the units | exponent of the lead by the tilted arms' own growth".into()];
    let mut pairs = Vec::new();
    for (raise, lower) in tilted(all) {
        let ends: Vec<(usize, usize)> = all.keys().filter(|key| key.1 == raise).map(|key| (key.0, key.2)).collect();
        let next = ends.windows(2).map(|pair| [pair[0], pair[1]]).filter(|pair| pair[0].0 == pair[1].0);
        // Beside the neighbouring readings, those of the runs of 24 December, for files that were read more often.
        let known = [[45, 70], [70, 100], [100, 150]].into_iter().flat_map(|epochs| {
            let starts: std::collections::BTreeSet<usize> = ends.iter().map(|end| end.0).collect();
            starts.into_iter().map(move |from| epochs.map(|epoch| (from, epoch)))
        });
        let known = known.filter(|pair| pair.iter().all(|end| ends.contains(end)));
        let every: std::collections::BTreeSet<[(usize, usize); 2]> = next.chain(known).collect();
        pairs.extend(every.into_iter().map(|pair| (raise.clone(), lower.clone(), pair)));
    }
    for (raise, lower, pair) in pairs {
        let (from, first, second) = (pair[0].0, pair[0].1, pair[1].1);
        let [mut own, mut across, mut tables, mut units, mut by_own] = [const { Vec::new() }; 5];
        let get = |name: &str, epoch: usize, seed: u32| all.get(&(from, name.into(), epoch))?.get(&seed);
        for &seed in all[&(from, raise.clone(), second)].keys() {
            let six = [&raise, &lower, "plain"].map(|name| [first, second].map(|epoch| get(name, epoch, seed)));
            let [[Some(up), Some(later_up)], [Some(down), Some(later_down)], [Some(plain), Some(later_plain)]] = six
            else {
                continue;
            };
            let fields = [up, later_up, down, later_down, plain, later_plain];
            let chosen: Vec<usize> =
                (0..FREQUENCIES).filter(|&place| fields.iter().all(|field| field.amplitude[place] > 0.0)).collect();
            let marks = halves(seed);
            let ahead = |up: &[f64], down: &[f64], place: usize| marks[place] * (up[place] / down[place]).ln();
            let growth =
                |now: &Field, later: &Field, place: usize| (later.amplitude[place] / now.amplitude[place]).ln();
            let exponent_by = |growth: &dyn Fn(usize) -> f64| {
                root(-3.0, 5.0, |exponent| {
                    let grown = |&place: &usize| {
                        ahead(&up.amplitude, &down.amplitude, place) * (exponent * growth(place)).exp()
                            - ahead(&later_up.amplitude, &later_down.amplitude, place)
                    };
                    chosen.iter().map(grown).sum()
                })
            };
            own.push(exponent_by(&|place| growth(plain, later_plain, place)));
            by_own.push(exponent_by(&|place| (growth(up, later_up, place) + growth(down, later_down, place)) / 2.0));
            across.push(exponent_across(&plain.amplitude, &later_plain.amplitude));
            let mean = |x: &[f64], y: &[f64]| {
                chosen.iter().map(|&place| ahead(x, y, place)).sum::<f64>() / chosen.len() as f64
            };
            let of_tables = 1.5 * mean(&later_up.table, &later_down.table);
            tables.push(of_tables);
            units.push(mean(&later_up.amplitude, &later_down.amplitude) - of_tables);
        }
        lines.push(format!(
            "{raise} {from}, {first} to {second} | {} | {} | {} | {} | {}",
            spread(own),
            spread(across),
            spread(tables),
            spread(units),
            spread(by_own)
        ));
    }
    lines
}

/// Where the lead stands: for each pair of tilted arms and epoch the lead of the amplitude, those of the table's wave, of `Up` and of `Down`
/// (the table's part of `u`, `v` and `w` taken off), the exponent that the flow would give it there (`race_lead::flow_exponent`), the shares of the table and of `Down`
/// in the speed of the plain twin's waves, how much of each of the plain twin's waves still lies along the wave at the parting, and the sum of the
/// amplitudes in the tilted arms over the plain twin's: a clean tilt leaves it at 1.
pub fn place_table(all: &Fields) -> Vec<String> {
    let mut lines = vec!["arm from epoch | lead of the amplitude | of the table | of Up | of Down | exponent of the flow | table's share of the speed | Down's | of the plain wave along the first one: table | u and v | w | sum of amplitudes over the plain twin's".into()];
    for (raise, lower) in tilted(all) {
        for ((from, _, epoch), seeds) in all.iter().filter(|(key, _)| key.1 == raise) {
            let mut columns = [const { Vec::new() }; 11];
            for (seed, up) in seeds {
                let get = |name: &str| all.get(&(*from, name.into(), *epoch))?.get(seed);
                let (Some(down), Some(plain)) = (get(&lower), get("plain")) else { continue };
                if [up, down, plain].iter().any(|field| field.more.len() < FREQUENCIES) {
                    continue;
                }
                let alive = |field: &Field, place: usize| field.amplitude[place] > 0.0;
                let chosen: Vec<usize> =
                    (0..FREQUENCIES).filter(|&p| [up, down, plain].iter().all(|field| alive(field, p))).collect();
                let mean = |of: &dyn Fn(usize) -> f64| {
                    chosen.iter().map(|&place| of(place)).sum::<f64>() / chosen.len() as f64
                };
                let ahead = |of: &dyn Fn(&Field, usize) -> f64| {
                    mean(&|place| up.mark[place] * (of(up, place) / of(down, place)).ln())
                };
                let table = ahead(&|field, place| field.table[place].sqrt());
                let read = ahead(&|field, place| field.more[place][0].hypot(field.more[place][1])) - table;
                let write = ahead(&|field, place| field.more[place][2]) - table;
                let share =
                    |which: usize| mean(&|place| plain.more[place][which] / plain.more[place][6..].iter().sum::<f64>());
                let shares = [6, 7, 8].map(share);
                let row = [
                    ahead(&|field, place| field.amplitude[place]),
                    table,
                    read,
                    write,
                    race_lead::flow_exponent([table, read, write], shares),
                    shares[0],
                    shares[2],
                ];
                let along = [3, 4, 5].map(|which| mean(&|place| plain.more[place][which]));
                let sum = |field: &Field| field.amplitude.iter().filter(|&&value| value > 0.0).sum::<f64>();
                let size = (sum(up) + sum(down)) / 2.0 / sum(plain);
                let row = row.into_iter().chain(along).chain([size]);
                columns.iter_mut().zip(row).for_each(|(column, value)| column.push(value));
            }
            if !columns[0].is_empty() {
                let texts: Vec<String> = columns.iter().map(|column| mean_error(column)).collect();
                lines.push(format!("{raise} {from} {epoch} | {}", texts.join(" | ")));
            }
        }
    }
    lines
}

/// The spread of the head starts: for each `spread` arm and the plain twin the effective number at the start, the number that
/// the race (`race_count::Race`, exponent 2/3, nothing fitted) run on from the network's own first clock has when the loss of
/// the clock falls to 0.1, and the numbers of the networks: at the first reading with a loss of 0.1 or less, with and
/// without the wave 48, and at each epoch. Then both counts, the effective number and the waves above 5%, less those of the
/// plain twin at its own fall and at the same epoch.
pub fn spread_table(all: &Fields, shape: Shape) -> Vec<String> {
    let mut lines = vec![];
    let arms: std::collections::BTreeSet<(usize, String)> = all
        .keys()
        .filter(|key| key.1.starts_with("spread") || key.1 == "level")
        .map(|key| (key.0, key.1.clone()))
        .collect();
    let starts: std::collections::BTreeSet<usize> = arms.iter().map(|arm| arm.0).collect();
    let arms = starts.into_iter().map(|from| (from, "plain".to_string())).chain(arms);
    let (mut every_race, mut every_fall) = (Vec::new(), Vec::new());
    for (from, arm) in arms {
        let Some(first) = all.get(&(from, arm.clone(), from)) else { continue };
        let race = race_count::Race::of(shape.width, shape.hidden, 1.0);
        let readings: Vec<(usize, &BTreeMap<u32, Field>)> =
            all.iter().filter(|(key, _)| key.0 == from && key.1 == arm).map(|(key, seeds)| (key.2, seeds)).collect();
        let [mut begun, mut foretold, mut fallen, mut epochs, mut raced, mut ordinary] = [const { Vec::new() }; 6];
        for (seed, field) in first {
            begun.push(race_count::effective(&field.amplitude));
            let finish = race.follow(&field.amplitude, 1.0, &[0.1]);
            let foretells = finish.first().map(|finish| race_count::effective(&finish.scales));
            foretold.extend(foretells);
            let low = |&&(_, seeds): &&(usize, &BTreeMap<u32, Field>)| {
                seeds.get(seed).is_some_and(|field| race_count::clock_loss(&field.amplitude).0 <= 0.1)
            };
            if let (Some(foretells), Some((epoch, seeds))) = (foretells, readings.iter().find(low)) {
                raced.push(foretells.ln());
                fallen.push(race_count::effective(&seeds[seed].amplitude));
                ordinary.push(race_count::effective(&seeds[seed].amplitude[..FREQUENCIES - 1]));
                epochs.push(*epoch as f64);
            }
        }
        let logs: Vec<f64> = fallen.iter().map(|count: &f64| count.ln()).collect();
        let within = if logs.len() > 2 { rank_correlation(&raced, &logs) } else { f64::NAN };
        every_race.extend(raced);
        every_fall.extend(logs);
        lines.push(format!(
            "{from} {arm} | at the start {} | foretold at 0.1 {} | at the fall {} | there without wave 48 {} | its epoch {} | rank correlation of the two {within:.2}",
            spread(begun),
            spread(foretold),
            spread(fallen),
            spread(ordinary),
            spread(epochs)
        ));
        for (epoch, seeds) in readings {
            let numbers = seeds.values().map(|field| race_count::effective(&field.amplitude)).collect();
            let above = seeds.values().map(|field| race_count::above(&field.amplitude, 0.05) as f64).collect();
            let losses = seeds.values().map(|field| race_count::clock_loss(&field.amplitude).0).collect();
            lines.push(format!(
                "    epoch {epoch} | N {} | above 5% {} | loss of the clock {}",
                spread(numbers),
                spread(above),
                spread(losses)
            ));
        }
    }
    if every_race.len() > 2 {
        lines.push(format!("all arms together: rank correlation {:.2}", rank_correlation(&every_race, &every_fall)));
    }
    lines.extend(count_table(all));
    lines
}

/// The two counts of each `spread` or `level` arm less those of the plain twin, over all waves and without the wave 48.
fn count_table(all: &Fields) -> Vec<String> {
    let mut lines = vec!["arm at | N, all waves: arm, less the plain twin's | above 5%, all waves: arm, less the plain twin's | more, fewer | N of the waves 1 to 47 | above 5% of the waves 1 to 47".into()];
    let fall = |from: usize, arm: &str, seed: u32| {
        all.iter()
            .filter(|(key, _)| key.0 == from && key.1 == arm)
            .filter_map(|(_, seeds)| seeds.get(&seed))
            .find(|field| race_count::clock_loss(&field.amplitude).0 <= 0.1)
    };
    for ((from, arm, epoch), seeds) in all {
        if !(arm.starts_with("spread") || arm == "level") {
            continue;
        }
        let last = all.keys().filter(|key| key.0 == *from && key.1 == *arm).map(|key| key.2).max() == Some(*epoch);
        for at_the_fall in [false, true].into_iter().filter(|&at_the_fall| last || !at_the_fall) {
            let mut columns = [const { Vec::new() }; 8];
            for (seed, field) in seeds {
                let pair = if at_the_fall {
                    (fall(*from, arm, *seed), fall(*from, "plain", *seed))
                } else {
                    (Some(field), all.get(&(*from, "plain".into(), *epoch)).and_then(|seeds| seeds.get(seed)))
                };
                let (Some(field), Some(plain)) = pair else { continue };
                for (place, waves) in [FREQUENCIES, FREQUENCIES - 1].into_iter().enumerate() {
                    let number = |field: &Field| race_count::effective(&field.amplitude[..waves]);
                    let above = |field: &Field| race_count::above(&field.amplitude[..waves], 0.05) as f64;
                    columns[4 * place].push(number(field));
                    columns[4 * place + 1].push(number(field) - number(plain));
                    columns[4 * place + 2].push(above(field));
                    columns[4 * place + 3].push(above(field) - above(plain));
                }
            }
            if !columns[0].is_empty() {
                let [n, n_less, above, above_less, m, m_less, over, over_less] = &columns;
                let [more, fewer] = [1.0, -1.0].map(|sign| above_less.iter().filter(|&&x| sign * x > 0.0).count());
                let two = |x: &[f64], y: &[f64]| format!("{}, {}", mean_error(x), mean_error(y));
                lines.push(format!(
                    "{arm} {} | {} | {} | {more}, {fewer} | {} | {}",
                    if at_the_fall { "the fall".into() } else { epoch.to_string() },
                    two(n, n_less),
                    two(above, above_less),
                    two(m, m_less),
                    two(over, over_less)
                ));
            }
        }
    }
    lines
}

/// `values` less its mean and less what the lines through each of `held` say of it (least squares, one after the other,
/// each made free of those before).
fn less(values: &[f64], held: &[Vec<f64>]) -> Vec<f64> {
    let centred = |values: &[f64]| -> Vec<f64> {
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        values.iter().map(|value| value - mean).collect()
    };
    let product = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>();
    let without = |values: Vec<f64>, line: &Vec<f64>| -> Vec<f64> {
        let slope = product(&values, line) / product(line, line);
        values.iter().zip(line).map(|(value, other)| value - slope * other).collect()
    };
    let mut lines: Vec<Vec<f64>> = Vec::new();
    for other in held {
        let free = lines.iter().fold(centred(other), without);
        lines.push(free);
    }
    lines.iter().fold(centred(values), without)
}

/// What the plain twin still foretells of a network made level at the parting: over the waves 1 to 47 the correlation of the
/// logarithms of the amplitudes with the plain twin's at the same epoch, then with the plain twin's amplitude and table power at the parting
/// held fixed, then that with another network's amplitudes in place of the twin's; and the spread of `ln S` before and after the holding.
pub fn speed_table(all: &Fields) -> Vec<String> {
    let mut lines = vec!["arm epoch | correlation with the plain twin | first amplitude and table held | the same with another network | with the plain twin's first amplitude | spread of ln S | what is left of it".into()];
    for ((from, arm, epoch), seeds) in all.iter().filter(|(key, _)| key.1 == "level" || key.1 == "spread=0") {
        let plain = |epoch: usize| all.get(&(*from, "plain".to_string(), epoch));
        let (Some(first), Some(now)) = (plain(*from), plain(*epoch)) else { continue };
        if epoch == from {
            continue;
        }
        let mut columns = [const { Vec::new() }; 6];
        for (seed, field) in seeds {
            let (Some(begun), Some(twin)) = (first.get(seed), now.get(seed)) else { continue };
            let Some((_, other)) = now.range(seed + 1..).next().or_else(|| now.iter().next()) else { continue };
            let fields = [field, begun, twin, other];
            let chosen: Vec<usize> =
                (0..FREQUENCIES - 1).filter(|&place| fields.iter().all(|field| field.amplitude[place] > 0.0)).collect();
            let logs = |values: &[f64]| chosen.iter().map(|&place| values[place].ln()).collect::<Vec<f64>>();
            let [own, start, twin, other] = fields.map(|field| logs(&field.amplitude));
            let held = [start.clone(), logs(&begun.table)];
            let size = |values: &[f64]| (values.iter().map(|x| x * x).sum::<f64>() / values.len() as f64).sqrt();
            let row = [
                correlation(&own, &twin),
                correlation(&less(&own, &held), &less(&twin, &held)),
                correlation(&less(&own, &held), &less(&other, &held)),
                correlation(&own, &start),
                size(&less(&own, &[])),
                size(&less(&own, &held)),
            ];
            columns.iter_mut().zip(row).for_each(|(column, value)| column.push(value));
        }
        if !columns[0].is_empty() {
            let texts: Vec<String> = columns.iter().map(|column| mean_error(column)).collect();
            lines.push(format!("{arm} {epoch} | {}", texts.join(" | ")));
        }
    }
    lines
}

/// The correlation of `x` and `y`.
fn correlation(x: &[f64], y: &[f64]) -> f64 {
    let count = x.len() as f64;
    let (mean_x, mean_y) = (x.iter().sum::<f64>() / count, y.iter().sum::<f64>() / count);
    let product = |x: &[f64], mean_x: f64, y: &[f64], mean_y: f64| {
        x.iter().zip(y).map(|(x, y)| (x - mean_x) * (y - mean_y)).sum::<f64>()
    };
    product(x, mean_x, y, mean_y) / (product(x, mean_x, x, mean_x) * product(y, mean_y, y, mean_y)).sqrt()
}

/// Every arm against the plain twins: in how many networks its effective number is above the twin's, and the
/// correlation over the 47 ordinary waves (48 is a wave of signs, ahead in every network) of its positive amplitudes with those of
/// its own twin and with those of other networks'.
pub fn twin_table(all: &Fields) -> Vec<String> {
    let mut lines =
        vec!["from arm epoch | above the plain twin | mean difference | strengths with the own twin's | with other networks'".into()];
    let positive =
        |field: &Field| -> Vec<f64> { field.amplitude[..FREQUENCIES - 1].iter().map(|value| value.max(0.0)).collect() };
    let mean = |values: &[f64]| values.iter().sum::<f64>() / values.len().max(1) as f64;
    for ((from, arm, epoch), seeds) in all.iter().filter(|(key, _)| key.1 != "plain") {
        let Some(plain) = all.get(&(*from, "plain".into(), *epoch)) else { continue };
        let [mut differences, mut own, mut strange] = [const { Vec::new() }; 3];
        for (seed, field) in seeds {
            for (other, twin) in plain {
                let same = correlation(&positive(field), &positive(twin));
                if other == seed {
                    own.push(same);
                    differences.push(race_count::effective(&field.amplitude) - race_count::effective(&twin.amplitude));
                } else {
                    strange.push(same);
                }
            }
        }
        lines.push(format!(
            "{from} {arm} {epoch} | {} of {} | {:.2} | {:.2} | {:.2}",
            differences.iter().filter(|&&difference| difference > 0.0).count(),
            differences.len(),
            mean(&differences),
            mean(&own),
            mean(&strange)
        ));
    }
    lines
}

/// The late waves: for each arm and epoch the number of waves, those above 5% that were below it at the start and the
/// other way round, and the rank correlations, over the waves below 5% at the start, of the last amplitude with the first,
/// with the first push, and with `amplitude^(2/3) · push`. A raw correlation with the push says little, since the amplitudes differ far
/// more: the last column is the correlation of the growth of `ln S` with `ln push`, the first `ln S` held fixed.
pub fn late_table(all: &Fields) -> Vec<String> {
    let mut lines = vec!["from arm epoch | effective number | above 5% | newcomers | gone | sum of amplitudes | rank correlation with the first amplitude | with the first push | with amplitude^(2/3) push | newcomers' rank by the last, of the losers | growth with the first push, first amplitude held".into()];
    for ((from, arm, epoch), seeds) in all {
        let Some(first) = all.get(&(*from, arm.clone(), *from)) else { continue };
        let [mut numbers, mut above, mut fresh, mut gone, mut sums] = [const { Vec::new() }; 5];
        let [mut by_amplitude, mut by_push, mut by_both, mut places, mut at_equal] = [const { Vec::new() }; 5];
        for (seed, field) in seeds {
            let Some(start) = first.get(seed) else { continue };
            let (before, now) = (start.shares(), field.shares());
            numbers.push(race_count::effective(&field.amplitude));
            above.push(now.iter().filter(|&&share| share >= 0.05).count() as f64);
            let newcomers: Vec<usize> =
                (0..FREQUENCIES).filter(|&place| before[place] < 0.05 && now[place] >= 0.05).collect();
            fresh.push(newcomers.len() as f64);
            gone.push((0..FREQUENCIES).filter(|&place| before[place] >= 0.05 && now[place] < 0.05).count() as f64);
            sums.push(field.amplitude.iter().filter(|&&value| value > 0.0).sum());
            if epoch > from {
                let losers: Vec<usize> = (0..FREQUENCIES).filter(|&place| before[place] < 0.05).collect();
                let of = |value: &dyn Fn(usize) -> f64| losers.iter().map(|&place| value(place)).collect::<Vec<f64>>();
                let last = of(&|place| field.amplitude[place]);
                let speed = |place: usize| start.amplitude[place].max(0.0).powf(2.0 / 3.0) * start.push[place];
                by_amplitude.push(rank_correlation(&last, &of(&|place| start.amplitude[place])));
                by_push.push(rank_correlation(&last, &of(&|place| start.push[place])));
                by_both.push(rank_correlation(&last, &of(&speed)));
                let alive: Vec<usize> = losers
                    .iter()
                    .copied()
                    .filter(|&place| start.amplitude[place] > 0.0 && field.amplitude[place] > 0.0)
                    .collect();
                let logs = |of: &dyn Fn(usize) -> f64| alive.iter().map(|&place| of(place).ln()).collect::<Vec<f64>>();
                let held = [logs(&|place| start.amplitude[place])];
                let growth = logs(&|place| field.amplitude[place] / start.amplitude[place]);
                let value = correlation(&less(&growth, &held), &less(&logs(&|place| start.push[place]), &held));
                at_equal.extend(value.is_finite().then_some(value));
                places.extend(
                    newcomers
                        .iter()
                        .map(|&place| 1.0 + losers.iter().filter(|&&other| speed(other) > speed(place)).count() as f64),
                );
            }
        }
        lines.push(format!(
            "{from} {arm} {epoch} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {}, above 0 in {}",
            spread(numbers),
            spread(above),
            spread(fresh),
            spread(gone),
            spread(sums),
            spread(by_amplitude),
            spread(by_push),
            spread(by_both),
            spread(places),
            mean_error(&at_equal),
            at_equal.iter().filter(|&&value| value > 0.0).count()
        ));
    }
    lines
}

/// The chosen wrong answers: over the waves below 5% at the start, the rank correlation of the difference of the
/// amplitudes between the two offset arms with the difference of their marks, and the same with the marks of other
/// seeds' offsets; then the mean mark of the newcomers of an arm by its own offset and by the other arm's, how many of them came in both
/// arms, whatever the offset, and the marks of those that came in one arm alone.
pub fn offset_table(all: &Fields) -> Vec<String> {
    let mut lines = vec!["from epoch | rank correlation, losers | networks above 0 | with other networks' offsets | all waves | newcomers' mean mark, own offset | by the other arm's | newcomers | of them in both arms | marks of the others, own offset and the other arm's".into()];
    let names: Vec<String> = {
        let names: std::collections::BTreeSet<String> =
            all.keys().map(|key| key.1.clone()).filter(|name| name.starts_with("offset")).collect();
        names.into_iter().collect()
    };
    let [one, two] = &names[..] else { return lines };
    for ((from, arm, epoch), seeds) in all {
        let (Some(other), Some(first)) =
            (all.get(&(*from, two.clone(), *epoch)), all.get(&(*from, arm.clone(), *from)))
        else {
            continue;
        };
        if arm != one || epoch == from {
            continue;
        }
        let [mut own, mut strange, mut every, mut marks, mut crossed, mut alone, mut alone_crossed] =
            [const { Vec::new() }; 7];
        for (seed, field) in seeds {
            let (Some(twin), Some(start)) = (other.get(seed), first.get(seed)) else { continue };
            let before = start.shares();
            let losers: Vec<usize> = (0..FREQUENCIES).filter(|&place| before[place] < 0.05).collect();
            let difference = |places: &[usize], x: &[f64], y: &[f64]| -> Vec<f64> {
                places.iter().map(|&place| x[place] - y[place]).collect()
            };
            let effect = difference(&losers, &field.amplitude, &twin.amplitude);
            own.push(rank_correlation(&effect, &difference(&losers, &field.mark, &twin.mark)));
            let everyone: Vec<usize> = (0..FREQUENCIES).collect();
            every.push(rank_correlation(
                &difference(&everyone, &field.amplitude, &twin.amplitude),
                &difference(&everyone, &field.mark, &twin.mark),
            ));
            for (stranger, one) in seeds {
                if let Some(two) = other.get(stranger).filter(|_| stranger != seed) {
                    strange.push(rank_correlation(&effect, &difference(&losers, &one.mark, &two.mark)));
                }
            }
            for (arm, by_other) in [(field, twin), (twin, field)] {
                let (now, there) = (arm.shares(), by_other.shares());
                for place in losers.iter().copied().filter(|&place| now[place] >= 0.05) {
                    marks.push(arm.mark[place]);
                    crossed.push(by_other.mark[place]);
                    if there[place] < 0.05 {
                        alone.push(arm.mark[place]);
                        alone_crossed.push(by_other.mark[place]);
                    }
                }
            }
        }
        let positive = own.iter().filter(|&&value| value > 0.0).count();
        let mean = |values: &[f64]| values.iter().sum::<f64>() / values.len().max(1) as f64;
        lines.push(format!(
            "{from} {epoch} | {} | {positive} of {} | {} | {} | {:.2} | {:.2} | {} | {} | {:.2} and {:.2}",
            spread(own.clone()),
            own.len(),
            spread(strange),
            spread(every),
            mean(&marks),
            mean(&crossed),
            marks.len(),
            marks.len() - alone.len(),
            mean(&alone),
            mean(&alone_crossed)
        ));
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arms_parse() -> Result<()> {
        assert_eq!("raise=1.1".parse::<Arm>()?, Arm::Tilt { factor: 1.1, raised: true, down: false });
        assert_eq!("lower-down=1.1".parse::<Arm>()?, Arm::Tilt { factor: 1.1, raised: false, down: true });
        assert_eq!("level".parse::<Arm>()?, Arm::Level);
        assert_eq!("epsilon=1e-12".parse::<Arm>()?, Arm::Epsilon(1e-12));
        assert_eq!("offset=1:6".parse::<Arm>()?, Arm::Offset { draw: 1, bonus: 6.0 });
        assert!("tilt=2".parse::<Arm>().is_err());
        assert_eq!(halves(7).iter().sum::<f64>(), 0.0);
        assert_ne!(offset(7, 0), offset(7, 1));
        Ok(())
    }

    /// Gains of one leave the table as it was; another gain moves the share of its own wave alone.
    #[test]
    fn waves_of_the_table_are_scaled_one_by_one() {
        let params = data::initial(5, 16, 1, 8);
        let same = scale_waves(&params, 16, &[1.0; FREQUENCIES]);
        assert!(same.iter().zip(&params).all(|(x, y)| (x - y).abs() < 1e-6));
        let mut gains = [1.0; FREQUENCIES];
        gains[10] = 2.0;
        let changed = scale_waves(&params, 16, &gains);
        let power = |params: &[f32]| -> Vec<f64> {
            let rows =
                params[..P * 16].chunks(16).map(|row| row.iter().map(|&value| f64::from(value)).collect()).collect();
            let table = Spectrum::of(&rows);
            let total: f64 = rows.iter().skip(1).flatten().map(|value: &f64| value * value).sum();
            table.shares().iter().map(|share| share * total).collect()
        };
        for (place, (before, after)) in power(&params).iter().zip(power(&changed)).enumerate() {
            let gain = if place == 11 { 4.0 } else { 1.0 };
            assert!((after / before - gain).abs() < 1e-4, "{place}: {before} {after}");
        }
    }

    /// The bonus stands at the two candidates a step of `offset` away, and nothing else changes the softmax.
    #[test]
    fn the_bonus_is_at_its_offset() {
        let (_, log) = discrete_log();
        let logits = vec![0.0f32; P];
        let rows = [[3u32, 5, 3 * 39 % 97]];
        let plain = residual(&logits, &rows, 1.0, None, &log);
        assert!((plain[0] - 1.0 / 97.0).abs() < 1e-6 && plain.iter().sum::<f32>().abs() < 1e-5);
        let raised = residual(&logits, &rows, 1.0, Some((7, 2.0)), &log);
        let higher: Vec<usize> = (0..P).filter(|&candidate| raised[candidate] > plain[candidate]).collect();
        assert_eq!(higher.len(), 2);
        for candidate in higher {
            let distance = (log[rows[0][2] as usize] + ORDER - log[candidate]) % ORDER;
            assert_eq!(distance.min(ORDER - distance), 7);
        }
    }

    /// Leads that grow by the law read as its exponent, across the waves and wave by wave, whatever the waves' own speeds.
    #[test]
    fn the_exponent_of_a_law_is_found() -> Result<()> {
        let grown = |start: f64, speed: f64| (start.powf(-0.6) - 0.6 * speed).powf(-1.0 / 0.6);
        let first: Vec<f64> = (0..FREQUENCIES).map(|place| 0.01 * (1.0 + place as f64 / 24.0)).collect();
        let last: Vec<f64> = first.iter().map(|&start| grown(start, 8.0)).collect();
        assert!((exponent_across(&first, &last) - 0.6).abs() < 1e-9);
        let (marks, mut text) = (halves(3), String::new());
        for (arm, sign) in [("plain", 0.0), ("raise=1.1", 1.0), ("lower=1.1", -1.0)] {
            for (epoch, time) in [(10, 0.0), (20, 1.0)] {
                for (place, start) in first.iter().enumerate() {
                    let speed = time * (4.0 + 4.0 * (place % 5) as f64 / 5.0);
                    let amplitude = grown(start * (sign * marks[place] * 0.001f64).exp(), speed);
                    text += &format!("3,10,{arm},{epoch},{},{},{amplitude},1,0\n", place + 1, marks[place]);
                }
            }
        }
        let lines = settled_table(&fields(&[text])?);
        assert!(lines[1].contains("10 to 20 | 0.60 (0.60 to 0.60) [1]"), "{}", lines[1]);
        Ok(())
    }

    /// Leads put into the three factors by hand are found where they stand, and the winners that a kept lead alone would bring are counted.
    #[test]
    fn a_lead_is_found_where_it_stands() -> Result<()> {
        let (marks, mut text) = (halves(3), String::new());
        for (arm, sign) in [("plain", 0.0), ("raise-down=1.1", 1.0), ("lower-down=1.1", -1.0)] {
            for (place, mark) in marks.iter().enumerate() {
                let [table, up, down] = [0.1, 0.02, 0.05].map(|lead: f64| (sign * mark * lead / 2.0).exp());
                let amplitude = table.powi(3) * up * up * down;
                let read = table * up;
                text += &format!(
                    "3,10,{arm},10,{},{mark},{amplitude},{},1,{read},{read},{},1,1,1,3,2,1\n",
                    place + 1,
                    table * table,
                    table * down
                );
            }
        }
        let all = fields(&[text])?;
        let lines = place_table(&all);
        assert!(
            lines[1].contains("| 0.39 ± 0.00 [1] | 0.10 ± 0.00 [1] | 0.02 ± 0.00 [1] | 0.05 ± 0.00 [1] | 0.67"),
            "{}",
            lines[1]
        );
        // Forty-eight waves of the same size have none above 5%, three of them do.
        assert_eq!(from_the_half(&[1.0; FREQUENCIES], &marks, 1.0), None);
        assert_eq!(from_the_half(&[1.0, 1.0, 1.0], &[1.0, -1.0, 1.0], 1.0), Some(2.0 / 3.0));
        Ok(())
    }

    /// What is left of a sum of two lines and a third part is that part, made free of the lines.
    #[test]
    fn what_is_held_is_taken_out() {
        let line: Vec<f64> = (0..20).map(f64::from).collect();
        let square: Vec<f64> = line.iter().map(|x| x * x).collect();
        let part: Vec<f64> = line.iter().map(|x| (x * 1.7).sin()).collect();
        let held = [line.clone(), square.clone()];
        let sum: Vec<f64> = (0..20).map(|place| 3.0 * line[place] - 0.2 * square[place] + part[place]).collect();
        let (left, free) = (less(&sum, &held), less(&part, &held));
        assert!(left.iter().zip(&free).all(|(x, y)| (x - y).abs() < 1e-9));
        assert!(held.iter().all(|line| correlation(&left, line).abs() < 1e-9));
    }

    /// The gains bring the logarithms together or apart, three tables in each amplitude.
    #[test]
    fn a_spread_of_zero_makes_the_waves_level() {
        let clock = [0.1, 0.2, 0.4, -0.1];
        let after = |factor: f64| -> Vec<f64> {
            clock.iter().zip(spread_gains(&clock, factor)).map(|(scale, gain)| scale * gain.powi(3)).collect()
        };
        assert!(after(0.0)[..3].iter().all(|scale| (scale - 0.2).abs() < 1e-12) && after(0.0)[3] == -0.1);
        assert!((after(2.0)[2] / after(2.0)[0] - 16.0).abs() < 1e-9);
    }

    /// An arm with the twin's waves at twice the strength keeps them all and has the same number.
    #[test]
    fn an_arm_is_read_against_its_own_twin() -> Result<()> {
        let mut text = String::new();
        for seed in 1..=2 {
            for (arm, factor) in [("plain", 1.0), ("sharpness=3", 2.0)] {
                for place in 0..FREQUENCIES {
                    let amplitude = if place % (seed + 2) == 0 { factor } else { -0.1 };
                    text += &format!("{seed},5,{arm},9,{},0,{amplitude},1,0\n", place + 1);
                }
            }
        }
        let lines = twin_table(&fields(&[text.clone()])?);
        assert!(lines[1].starts_with("5 sharpness=3 9 | 0 of 2 | 0.00 | 1.00 | "), "{}", lines[1]);
        assert!(fields(&[text.clone(), text]).is_err());
        Ok(())
    }

    #[test]
    fn ranks_correlate() {
        assert!((rank_correlation(&[1.0, 2.0, 5.0], &[0.1, 0.4, 0.5]) - 1.0).abs() < 1e-12);
        assert!((rank_correlation(&[1.0, 2.0, 5.0], &[3.0, 2.0, 1.0]) + 1.0).abs() < 1e-12);
    }

    /// A lead that doubles while the plain twin grows by a factor of `e` reads as an exponent of `ln 2`.
    #[test]
    fn the_exponent_is_read_from_the_lead() -> Result<()> {
        let mut text = String::new();
        let marks = halves(3);
        for (epoch, growth, ahead) in [(10, 1.0f64, 0.1f64), (20, std::f64::consts::E, 0.2)] {
            for (arm, sign) in [("plain", 0.0), ("raise=1.1", 1.0), ("lower=1.1", -1.0)] {
                for place in 0..FREQUENCIES {
                    let amplitude = growth * (sign * marks[place] * ahead / 2.0).exp();
                    text += &format!("3,10,{arm},{epoch},{},{},{amplitude},0,0\n", place + 1, marks[place]);
                }
            }
        }
        let lines = lead_table(&fields(&[text])?);
        assert!(
            lines[2].contains("| 2.00 (2.00 to 2.00) [1] | 1 of 1 | 1.00 (1.00 to 1.00) [1] | 0.69"),
            "{}",
            lines[2]
        );
        Ok(())
    }
}
