//! Twins of one network that part at a saved epoch (`waves/count.md`): each arm takes the whole state of the
//! network, Adam's moments and the order of its minibatches included, changes one thing, and trains on. The
//! difference between the arms is then the effect of that thing.
//!
//! - `plain` changes nothing;
//! - `raise=F` and `lower=F` multiply a random half of the 48 waves of the number table by `F` and the other half by
//!   `1/F`, and the other way round: they give the same waves a head start and a handicap;
//! - `sharpness=T` trains on the cross-entropy of `T` times the logits from here on;
//! - `offset=N:B` adds `B` in the loss to the logits of the candidates `q` with `log a − log b − log q = ±D`, `D` the
//!   `N`-th draw of the seed: the network is as it was, but these wrong answers now cost more.

use crate::Result;
use crate::data::{self, P, Random, Row, Sampler, Split};
use crate::engine::{AdamW, Engine, State};
use crate::explain::Spectrum;
use crate::model::Shape;
use crate::probe;
use crate::race_count;
use crate::spectrum::discrete_log;
use std::collections::BTreeMap;

const ORDER: usize = P - 1;
const FREQUENCIES: usize = ORDER / 2;

pub const HEADER: &str = "seed,from,arm,epoch,frequency,mark,amplitude,table_share,push";

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Arm {
    Plain,
    Tilt { factor: f64, raised: bool },
    Sharpness(f64),
    Offset { draw: usize, bonus: f64 },
}

impl std::str::FromStr for Arm {
    type Err = Box<dyn std::error::Error + Send + Sync>;

    fn from_str(text: &str) -> Result<Self> {
        if text == "plain" {
            return Ok(Self::Plain);
        }
        let (name, value) = text.split_once('=').ok_or("an arm is plain or NAME=VALUE")?;
        match name {
            "raise" | "lower" => Ok(Self::Tilt { factor: value.parse()?, raised: name == "raise" }),
            "sharpness" => Ok(Self::Sharpness(value.parse()?)),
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
    fn weights(self, seed: u32, params: &[f32], width: usize) -> Vec<f32> {
        let Self::Tilt { factor, raised } = self else {
            return params.to_vec();
        };
        let marks = halves(seed);
        let sign = if raised { 1.0 } else { -1.0 };
        let gains: Vec<f64> = marks.iter().map(|mark| factor.powf(sign * mark)).collect();
        scale_waves(params, width, &gains)
    }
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

/// Trains one arm of `seed` on from `state`, the state after epoch `from`, and hands the weights and the push on
/// every wave to `read` at each of `epochs`.
pub fn run(
    engine: &mut Engine,
    shape: Shape,
    (seed, from, state): (u32, usize, &State),
    (arm, adamw): (Arm, AdamW),
    epochs: &[usize],
    mut read: impl FnMut(usize, Vec<f32>, Vec<f64>) -> Result<()>,
) -> Result<()> {
    let (_, log) = discrete_log();
    let split = Split::new(seed);
    engine.restore(&State { params: arm.weights(seed, &state.params, shape.width), ..state.clone() })?;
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
            read(epoch, engine.weights()?, push)?;
        }
    }
    Ok(())
}

/// The 48 rows of one reading.
pub fn rows(
    (seed, from, name): (u32, usize, &str),
    arm: Arm,
    epoch: usize,
    params: &[f32],
    push: &[f64],
    shape: Shape,
) -> String {
    let reading = race_count::read(params, shape);
    let marks = arm.marks(seed);
    (0..FREQUENCIES)
        .map(|place| {
            format!(
                "{seed},{from},{name},{epoch},{},{:.4},{:.6e},{:.6e},{:.6e}\n",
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
    pub push: Vec<f64>,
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
        let [seed, from, arm, epoch, _, mark, amplitude, _, push] = parts[..] else {
            return Err(format!("{line}: nine columns").into());
        };
        let of_seed = all.entry((from.parse()?, arm.into(), epoch.parse()?)).or_default();
        let field = of_seed.entry(seed.parse()?).or_default();
        field.mark.push(mark.parse()?);
        field.amplitude.push(amplitude.parse()?);
        field.push.push(push.parse()?);
    }
    Ok(all)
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
/// the plain twin have grown, the exponent `ln(lead / first lead) / growth`, and the winners in the raised half.
pub fn lead_table(all: &Fields) -> Vec<String> {
    let mut lines = vec!["from epoch | lead | lead over the first | networks where it rose | growth of the plain twin, ln | exponent | lead with the halves of another seed | winners raised".into()];
    let arm = |prefix: &str| all.keys().map(|key| key.1.clone()).find(|name| name.starts_with(prefix));
    let (Some(raise), Some(lower)) = (arm("raise"), arm("lower")) else {
        return lines;
    };
    let starts: std::collections::BTreeSet<usize> = all.keys().map(|key| key.0).collect();
    for from in starts {
        let at = |name: &str, epoch: usize| all.get(&(from, name.to_string(), epoch));
        let epochs: Vec<usize> = all.keys().filter(|key| key.0 == from && key.1 == raise).map(|key| key.2).collect();
        for &epoch in &epochs {
            let [mut leads, mut ratios, mut growths, mut exponents, mut strangers, mut winners] =
                [const { Vec::new() }; 6];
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
                    let main: Vec<usize> = arm
                        .shares()
                        .iter()
                        .enumerate()
                        .filter(|(_, share)| **share >= 0.05)
                        .map(|(place, _)| place)
                        .collect();
                    if !main.is_empty() {
                        winners.push(
                            main.iter().filter(|&&place| sign * up.mark[place] > 0.0).count() as f64
                                / main.len() as f64,
                        );
                    }
                }
            }
            let rose = ratios.iter().filter(|&&ratio| ratio > 1.0).count();
            lines.push(format!(
                "{from} {epoch} | {} | {} | {rose} of {} | {} | {} | {} | {:.3}",
                spread(leads),
                spread(ratios.clone()),
                ratios.len(),
                spread(growths),
                spread(exponents),
                spread(strangers),
                winners.iter().sum::<f64>() / winners.len().max(1) as f64
            ));
        }
    }
    lines
}

/// The late waves: for each arm and epoch the number of waves, those above 5% that were below it at the start and the
/// other way round, and the rank correlations, over the waves below 5% at the start, of the last amplitude with the first,
/// with the first push, and with `amplitude^(2/3) · push`.
pub fn late_table(all: &Fields) -> Vec<String> {
    let mut lines = vec!["from arm epoch | effective number | above 5% | newcomers | gone | sum of amplitudes | rank correlation with the first amplitude | with the first push | with amplitude^(2/3) push | newcomers' rank by the last, of the losers".into()];
    for ((from, arm, epoch), seeds) in all {
        let Some(first) = all.get(&(*from, arm.clone(), *from)) else { continue };
        let [mut numbers, mut above, mut fresh, mut gone, mut sums] = [const { Vec::new() }; 5];
        let [mut by_amplitude, mut by_push, mut by_both, mut places] = [const { Vec::new() }; 4];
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
                places.extend(
                    newcomers
                        .iter()
                        .map(|&place| 1.0 + losers.iter().filter(|&&other| speed(other) > speed(place)).count() as f64),
                );
            }
        }
        lines.push(format!(
            "{from} {arm} {epoch} | {} | {} | {} | {} | {} | {} | {} | {} | {}",
            spread(numbers),
            spread(above),
            spread(fresh),
            spread(gone),
            spread(sums),
            spread(by_amplitude),
            spread(by_push),
            spread(by_both),
            spread(places)
        ));
    }
    lines
}

/// The chosen wrong answers: over the waves below 5% at the start, the rank correlation of the difference of the
/// amplitudes between the two offset arms with the difference of their marks, and the same with the marks of other
/// seeds' offsets; then the mean mark of the newcomers of an arm by its own offset and by the other arm's.
pub fn offset_table(all: &Fields) -> Vec<String> {
    let mut lines = vec!["from epoch | rank correlation, losers | networks above 0 | with other networks' offsets | all waves | newcomers' mean mark, own offset | by the other arm's | newcomers".into()];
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
        let [mut own, mut strange, mut every, mut marks, mut crossed] = [const { Vec::new() }; 5];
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
                let now = arm.shares();
                for place in losers.iter().copied().filter(|&place| now[place] >= 0.05) {
                    marks.push(arm.mark[place]);
                    crossed.push(by_other.mark[place]);
                }
            }
        }
        let positive = own.iter().filter(|&&value| value > 0.0).count();
        let mean = |values: &[f64]| values.iter().sum::<f64>() / values.len().max(1) as f64;
        lines.push(format!(
            "{from} {epoch} | {} | {positive} of {} | {} | {} | {:.2} | {:.2} | {}",
            spread(own.clone()),
            own.len(),
            spread(strange),
            spread(every),
            mean(&marks),
            mean(&crossed),
            marks.len()
        ));
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arms_parse() -> Result<()> {
        assert_eq!("raise=1.1".parse::<Arm>()?, Arm::Tilt { factor: 1.1, raised: true });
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
