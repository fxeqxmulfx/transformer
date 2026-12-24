//! How many waves a one-block network ends with, and why (`waves/count.md`).
//!
//! Three things: the number of waves of a checkpoint, read from its logits (`Reading`); what `m` waves can
//! do, from the arithmetic of `Z/96` alone (`least_gap`, `needed_scale`); and a race of 48 numbers with no
//! fitted constant (`Race`), which foretells the count from the width, the hidden width and the start.
//!
//! The *clock* of a network is the part of its logits that depends on `log a − log b − log q` alone,
//! `z(Δ) = Σ_k S_k cos(2πkΔ/96)`; `S_k` is the amplitude of the wave `k` in the answers. The
//! *effective number* of amplitudes is `(Σ S)² / Σ S²`: `m` for `m` equal ones.

use crate::data::{P, Random};
use crate::explain::{Spectrum, Wave};
use crate::model::{self, Shape};
use crate::neurons;
use std::f64::consts::TAU;

const ORDER: usize = P - 1;
const FREQUENCIES: usize = ORDER / 2;

/// `(Σ x)² / Σ x²` of the positive ones.
pub fn effective(values: &[f64]) -> f64 {
    let positive = || values.iter().filter(|&&value| value > 0.0);
    let squares: f64 = positive().map(|value| value * value).sum();
    if squares > 0.0 { positive().sum::<f64>().powi(2) / squares } else { 0.0 }
}

/// How many values are at least `fraction` of the sum of the positive ones.
pub fn above(values: &[f64], fraction: f64) -> usize {
    let total: f64 = values.iter().filter(|&&value| value > 0.0).sum();
    values.iter().filter(|&&value| value > 0.0 && value >= fraction * total).count()
}

/// `1 − cos(2πkΔ/96)`.
pub fn gap(frequency: usize, offset: usize) -> f64 {
    static GAPS: std::sync::LazyLock<Vec<f64>> =
        std::sync::LazyLock::new(|| (0..ORDER).map(|step| 1.0 - (TAU * step as f64 / ORDER as f64).cos()).collect());
    GAPS[(frequency * offset) % ORDER]
}

/// What a clock of amplitudes `scales` (of the frequencies `1..=48`) leaves wrong: its cross-entropy, and
/// the push `−∂L/∂S_k` on each amplitude, `Σ_Δ p(Δ) (1 − cos(2πkΔ/96))`.
pub fn clock_loss(scales: &[f64]) -> (f64, Vec<f64>) {
    let weights: Vec<f64> = (1..ORDER)
        .map(|offset| {
            let margin: f64 = scales.iter().enumerate().map(|(place, scale)| scale * gap(place + 1, offset)).sum();
            (-margin).exp()
        })
        .collect();
    let wrong: f64 = weights.iter().sum();
    let push = (1..=FREQUENCIES)
        .map(|frequency| {
            weights.iter().zip(1..).map(|(weight, offset)| weight * gap(frequency, offset)).sum::<f64>() / (1.0 + wrong)
        })
        .collect();
    (wrong.ln_1p(), push)
}

/// The least margin of a clock of equal waves on `frequencies` whose amplitudes add up to 1.
pub fn least_gap(frequencies: &[usize]) -> f64 {
    (1..ORDER)
        .map(|offset| frequencies.iter().map(|&frequency| gap(frequency, offset)).sum::<f64>())
        .fold(f64::INFINITY, f64::min)
        / frequencies.len() as f64
}

fn equal_clock(frequencies: &[usize], total: f64) -> Vec<f64> {
    let mut scales = vec![0.0; FREQUENCIES];
    frequencies.iter().for_each(|&frequency| scales[frequency - 1] = total / frequencies.len() as f64);
    scales
}

/// The least sum of the amplitudes at which equal waves on `frequencies` have a loss of `target`, or
/// infinity if `10⁵` is not enough.
pub fn needed_scale(frequencies: &[usize], target: f64) -> f64 {
    let loss = |total: f64| clock_loss(&equal_clock(frequencies, total)).0;
    let (mut low, mut high) = (0.0, 1e5);
    if loss(high) > target {
        return f64::INFINITY;
    }
    for _ in 0..60 {
        let middle = (low + high) / 2.0;
        if loss(middle) > target { low = middle } else { high = middle }
    }
    high
}

/// The race. The clock's amplitude of a wave is a product of six factors of about equal size, three
/// tables, two reads of `Up` and one row of `Down`, so along the gradient flow its logarithm grows at a
/// speed `y^(2/3)` times the push of the loss. The write is normalized: `S_k = B y_k / (N + Σ y)`, with
/// `B = g W` the longest logit a normalized write can give and `N` what the write holds beside the clock.
#[derive(Clone, Copy, Debug)]
pub struct Race {
    /// `B = g W`.
    pub bound: f64,
    /// `Σ S_k` at the start, were every unit's phases in line.
    pub start: f64,
    /// The spread of `ln y_k` at the start.
    pub spread: f64,
    /// The exponent of the head start, 2/3 for six factors.
    pub exponent: f64,
    /// Every wave gets the same push: the loss says when the race stops and nothing else.
    pub level: bool,
}

/// The state of a race when its loss has fallen to a target.
pub struct Finish {
    pub scales: Vec<f64>,
}

impl Race {
    /// The race of a network of these sizes at the initial weights of `data::initial`, every weight times
    /// `up_factor` in `Up` (the scale of the table and of `Down` goes out through the norms).
    ///
    /// A signal `Up_i · r` has variance 1 over the numbers, so `1/48` on each frequency: the amplitudes
    /// are Rayleigh with mean square `2/48`, those of `w` with `2/48 · W/H`; the mean of a product of three is
    /// `(π/4)^(3/2)` of the product of the roots. `s² = E f(h)²` for `h` of variance 2. The spread is that of
    /// the rows' power on a frequency, `1/√W`, to the power 3/2, and that of a sum of `H` products,
    /// `√((4/π)³ − 1) / √H`.
    pub fn of(width: usize, hidden: usize, up_factor: f64) -> Self {
        let (width, hidden) = (width as f64, hidden as f64);
        let shape = Shape { bound: Some(6.0), ..Shape::new(2, 1, 2) };
        let deviation = 2.0f64.sqrt() * up_factor;
        let (mut square, mut mass) = (0.0, 0.0);
        for step in -400..=400 {
            let place = f64::from(step) / 50.0;
            let density = (-place * place / 2.0).exp();
            square += density * shape.activate(deviation * place).powi(2);
            mass += density;
        }
        let write = (square / mass).sqrt();
        let amplitude = (2.0 / FREQUENCIES as f64).sqrt();
        let product = (std::f64::consts::PI / 4.0).powf(1.5) * amplitude.powi(3) * up_factor.powi(2);
        let gain = 0.5f64.sqrt();
        Self {
            bound: gain * width,
            start: FREQUENCIES as f64 * gain / write * (width * hidden).sqrt() * product / 8.0,
            spread: (2.25 / width + ((4.0 / std::f64::consts::PI).powi(3) - 1.0) / hidden).sqrt(),
            exponent: 2.0 / 3.0,
            level: false,
        }
    }

    /// The same with the two numbers that this start gets wrong set at one size: at epoch 45 of twelve networks of
    /// width and hidden width 128 the amplitudes added up to 0.60 and their effective number was 39.9, a spread
    /// of 0.43. Other sizes keep the scaling of `of`.
    pub fn calibrated(width: usize, hidden: usize, up_factor: f64) -> Self {
        let (race, base) = (Self::of(width, hidden, up_factor), Self::of(128, 128, 1.0));
        Self { start: race.start * 0.60 / base.start, spread: race.spread * 0.43 / base.spread, ..race }
    }

    /// Runs the race from the draw `seed` until the loss falls to each of `targets`, largest first.
    pub fn run(self, seed: u64, targets: &[f64]) -> Vec<Finish> {
        let draws = Random(seed ^ 0x7261_6365).normals(FREQUENCIES, self.spread);
        let total: f64 = draws.iter().map(|&log| f64::from(log).exp()).sum();
        let scales: Vec<f64> = draws.into_iter().map(|log| self.start / total * f64::from(log).exp()).collect();
        self.follow(&scales, 1.0, targets)
    }

    /// The waves that live side by side when the sum of the amplitudes stays at `total`: the race from the
    /// draw `seed`, run until it stands still. Two equal waves of `m` part when a small lead grows. A lead
    /// `δ` in `ln y` speeds its wave up by `exponent · δ`, and slows it down through the loss, by
    /// `S_k Var(c_k) / E(c_k) · δ`, `c_k = 1 − cos(2πkΔ/96)` over the wrong answers. Were these all equally
    /// likely, the variance would be 1/2 and the mean 1, and `m` waves would stay level as long as
    /// `total / m > 2 · exponent`.
    pub fn standing(self, seed: u64, total: f64) -> Vec<f64> {
        let mut logs: Vec<f64> =
            Random(seed ^ 0x7261_6365).normals(FREQUENCIES, self.spread).into_iter().map(f64::from).collect();
        let mut scales = Vec::new();
        for _ in 0..60_000 {
            let sum: f64 = logs.iter().map(|log| log.exp()).sum();
            scales = logs.iter().map(|log| total * log.exp() / sum).collect();
            let push = clock_loss(&scales).1;
            let speeds: Vec<f64> =
                scales.iter().zip(&push).map(|(scale, push)| scale.powf(self.exponent) * push).collect();
            let mean: f64 = speeds.iter().zip(&scales).map(|(speed, scale)| speed * scale / total).sum();
            let fastest = speeds.iter().map(|speed| (speed - mean).abs()).fold(0.0, f64::max);
            // A wave that has all but gone moves by itself; the field stands when the living ones do.
            let living = speeds.iter().zip(&scales).filter(|(_, scale)| **scale > 1e-3 * total);
            if living.map(|(speed, _)| (speed / mean - 1.0).abs()).fold(0.0, f64::max) < 1e-4 {
                break;
            }
            logs.iter_mut()
                .zip(speeds)
                .for_each(|(log, speed)| *log = (*log + 0.05 * (speed - mean) / fastest).max(-60.0));
        }
        scales
    }

    /// Runs the race from these amplitudes, on the cross-entropy of `sharpness` times the logits, until
    /// that loss falls to each of `targets`. A wave with no positive amplitude does not start.
    pub fn follow(self, scales: &[f64], sharpness: f64, targets: &[f64]) -> Vec<Finish> {
        let mut logs: Vec<f64> = scales.iter().map(|&scale| scale.max(1e-12).ln()).collect();
        let start: f64 = logs.iter().map(|log| log.exp()).sum();
        // `B Σy / (N + Σy) = Σy` at the start.
        let beside = self.bound - start.min(0.99 * self.bound);
        let mut finishes = Vec::new();
        for _ in 0..40_000 {
            let sizes: Vec<f64> = logs.iter().map(|log| log.exp()).collect();
            let sum: f64 = sizes.iter().sum();
            let scales: Vec<f64> = sizes.iter().map(|size| self.bound * size / (beside + sum)).collect();
            let (loss, mut push) = clock_loss(&scales.iter().map(|scale| sharpness * scale).collect::<Vec<_>>());
            if self.level {
                push.fill(1.0);
            }
            while finishes.len() < targets.len() && loss <= targets[finishes.len()] {
                finishes.push(Finish { scales: scales.clone() });
            }
            if finishes.len() == targets.len() {
                break;
            }
            let speeds: Vec<f64> =
                sizes.iter().zip(&push).map(|(size, push)| (size / sum).powf(self.exponent) * push).collect();
            let fastest = speeds.iter().copied().fold(0.0, f64::max);
            logs.iter_mut().zip(speeds).for_each(|(log, speed)| *log += 0.02 * speed / fastest);
        }
        finishes
    }
}

/// The waves of one checkpoint.
#[derive(Clone, Debug)]
pub struct Reading {
    /// `S_k` for `k = 1..=48`, from the logits of every cell with `a, b, q ≠ 0`.
    pub clock: Vec<f64>,
    /// The mean loss of a network that had the clock alone.
    pub clock_loss: f64,
    /// The share of each frequency in the power of the rows, the constant left out.
    pub table: Vec<f64>,
    /// The units' strength whose `u` peaks at each frequency.
    pub strength: Vec<f64>,
    /// How many units, of those with at least a tenth of the mean strength, peak at each frequency.
    pub units: Vec<usize>,
    /// The mean scale that the write is divided by.
    pub scale: f64,
}

pub fn read(params: &[f32], shape: Shape) -> Reading {
    let weights: Vec<f64> = params.iter().copied().map(f64::from).collect();
    let rows = (0..P).map(|number| model::rms_norm(&weights[number * shape.width..][..shape.width])).collect();
    let shares = Spectrum::of(&rows).shares();
    let signals = neurons::signals(&weights, shape);
    let mut strength = vec![0.0; FREQUENCIES];
    let all = neurons::units(params, shape);
    let mean = all.iter().map(|unit| unit.strength).sum::<f64>() / all.len() as f64;
    let mut units = vec![0; FREQUENCIES];
    for unit in &all {
        strength[unit.k[0] - 1] += unit.strength;
        units[unit.k[0] - 1] += usize::from(unit.strength >= mean / 10.0);
    }
    let (width, hidden, gain) = (shape.width, shape.hidden, shape.gain());
    let down = &weights[shape.down(0)..];
    // `⟨Down_i, Down_j⟩ / W`: the mean square of the write is a quadratic form of the activations.
    let gram: Vec<Vec<f64>> = (0..hidden)
        .map(|unit| {
            let row = &down[unit * width..][..width];
            (0..hidden)
                .map(|other| {
                    row.iter().zip(&down[other * width..][..width]).map(|(x, y)| x * y).sum::<f64>() / width as f64
                })
                .collect()
        })
        .collect();
    let mut by_offset = vec![0.0; ORDER];
    let mut scale_sum = 0.0;
    for numerator in 0..ORDER {
        for divisor in 0..ORDER {
            let values: Vec<f64> = signals.iter().map(|[u, v, _]| shape.activate(u[numerator] + v[divisor])).collect();
            let square: f64 = values
                .iter()
                .zip(&gram)
                .map(|(value, row)| value * row.iter().zip(&values).map(|(x, y)| x * y).sum::<f64>())
                .sum();
            let scale = (square + model::RMS_EPS).sqrt();
            scale_sum += scale;
            for (value, [_, _, candidate]) in values.iter().zip(&signals) {
                let factor = gain * value / scale;
                // The candidate `q` with `log q = log a − log b − Δ`.
                let mut place = (numerator + ORDER - divisor) % ORDER;
                for sum in &mut by_offset {
                    *sum += factor * candidate[place];
                    place = if place == 0 { ORDER - 1 } else { place - 1 };
                }
            }
        }
    }
    let cells = (ORDER * ORDER) as f64;
    by_offset.iter_mut().for_each(|sum| *sum /= cells);
    let clock: Vec<f64> = (1..=FREQUENCIES)
        .map(|frequency| {
            let wave = Wave::of(&by_offset, frequency);
            wave.amplitude * wave.phase.cos()
        })
        .collect();
    Reading {
        clock_loss: clock_loss(&clock).0,
        clock,
        table: shares[1..=FREQUENCIES].to_vec(),
        strength,
        units,
        scale: scale_sum / cells,
    }
}

pub const HEADER: &str = "run,epoch,clock_effective,clock_above,table_effective,strength_effective,main,scale_sum,\
                          write_scale,least_gap,clock_loss,units_used,clock_shares";

impl Reading {
    pub fn row(&self, run: &str, epoch: usize) -> String {
        let total: f64 = self.clock.iter().filter(|&&scale| scale > 0.0).sum();
        let mut order: Vec<usize> = (0..FREQUENCIES).collect();
        order.sort_by(|&x, &y| self.clock[y].total_cmp(&self.clock[x]));
        let margin = |offset: usize| -> f64 {
            self.clock.iter().enumerate().map(|(place, scale)| scale * gap(place + 1, offset)).sum()
        };
        let least = (1..ORDER).map(margin).fold(f64::INFINITY, f64::min) / total;
        let shares: Vec<String> =
            order[..16].iter().map(|&place| format!("{}:{:.3}", place + 1, self.clock[place] / total)).collect();
        format!(
            "{run},{epoch},{:.3},{},{:.3},{:.3},{},{total:.4},{:.4},{least:.4},{:.4e},{},{}",
            effective(&self.clock),
            above(&self.clock, 0.05),
            effective(&self.table),
            effective(&self.strength),
            above(&self.strength, 0.05),
            self.scale,
            self.clock_loss,
            self.units.iter().sum::<usize>(),
            shares.join(" ")
        )
    }
}

/// The median of the draws, with the 10th and the 90th percentile.
pub fn middle(mut values: Vec<f64>) -> [f64; 3] {
    values.sort_by(f64::total_cmp);
    [1, 5, 9].map(|tenth| values[(values.len() - 1) * tenth / 10])
}

/// What the arithmetic alone says of `m` equal waves on random frequencies: the least gap, the median over `draws` sets, and for
/// each loss the median and the least of the scale needed. For two waves the sets are all 1128 pairs, since more than a tenth of
/// them never reach a small loss and the median of a few draws swings.
pub fn arithmetic(count: usize, draws: u64, targets: &[f64]) -> (f64, Vec<[f64; 2]>) {
    let pairs = (1..=FREQUENCIES).flat_map(|one| (one + 1..=FREQUENCIES).map(move |two| vec![one, two]));
    let drawn = (0..draws).map(|draw| {
        let mut all: Vec<usize> = (1..=FREQUENCIES).collect();
        Random(draw ^ ((count as u64) << 32)).shuffle(&mut all);
        all.truncate(count);
        all
    });
    let sets: Vec<Vec<usize>> = if count == 2 { pairs.collect() } else { drawn.collect() };
    let gaps = middle(sets.iter().map(|set| least_gap(set)).collect())[1];
    let scales = |&target: &f64| {
        let scales: Vec<f64> = sets.iter().map(|set| needed_scale(set, target)).collect();
        let least = scales.iter().copied().fold(f64::INFINITY, f64::min);
        [middle(scales)[1], least]
    };
    (gaps, targets.iter().map(scales).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data;

    /// A pair costs ten times what six waves do, but its best choice a third of its median.
    #[test]
    fn two_waves_are_dear() {
        let (_, two) = arithmetic(2, 1, &[0.1]);
        assert!((two[0][0] - 106.7).abs() < 0.3 && (two[0][1] - 35.3).abs() < 0.1, "{two:?}");
        let (_, six) = arithmetic(6, 101, &[0.1]);
        assert!((six[0][0] - 9.5).abs() < 0.4, "{six:?}");
    }

    #[test]
    fn equal_amplitudes_are_counted() {
        assert!((effective(&[2.0, 2.0, 0.0, 2.0, -1.0]) - 3.0).abs() < 1e-12);
        assert_eq!(above(&[10.0, 0.4, 5.0, -3.0], 0.05), 2);
    }

    /// The push is minus the derivative of the loss.
    #[test]
    fn the_push_is_the_slope_of_the_loss() {
        let scales: Vec<f64> = (0..FREQUENCIES).map(|place| 0.05 * (place % 7) as f64).collect();
        let (_, push) = clock_loss(&scales);
        for place in [0, 11, 47] {
            let shifted = |step: f64| {
                let mut scales = scales.clone();
                scales[place] += step;
                clock_loss(&scales).0
            };
            let slope = (shifted(1e-5) - shifted(-1e-5)) / 2e-5;
            assert!((slope + push[place]).abs() < 1e-8, "{place}: {slope} against {}", push[place]);
        }
    }

    /// One generator of the group gives the gap `1 − cos(2π/96)`, all 48 waves a gap of 1 or 49/48; and the
    /// needed scale reaches its loss.
    #[test]
    fn gaps_of_one_wave_and_of_all() {
        assert!((least_gap(&[5]) - (1.0 - (TAU / 96.0).cos())).abs() < 1e-12);
        let all: Vec<usize> = (1..=FREQUENCIES).collect();
        assert!((least_gap(&all) - 1.0).abs() < 0.03, "{}", least_gap(&all));
        let set = [3, 7, 19, 32, 41];
        let scale = needed_scale(&set, 0.01);
        assert!((clock_loss(&equal_clock(&set, scale)).0 - 0.01).abs() < 1e-6);
    }

    /// The clock read from the units is the part of the model's own logits at `log a − log b − log q`.
    #[test]
    fn the_clock_is_in_the_logits() {
        let shape = Shape { bound: Some(6.0), ..Shape::new(12, 1, 16) };
        let params = data::initial(11, 12, 1, 16);
        let weights: Vec<f64> = params.iter().map(|&value| f64::from(value)).collect();
        let reading = read(&params, shape);
        let (_, log) = crate::spectrum::discrete_log();
        for frequency in [1usize, 17, 48] {
            let mut sum = 0.0;
            for a in 1..P {
                for b in 1..P {
                    let logits = model::logits(&weights, shape, a as u32, b as u32);
                    for q in 1..P {
                        let offset = (log[a] + 2 * ORDER - log[b] - log[q]) % ORDER;
                        sum += logits[q] * (1.0 - gap(frequency, offset));
                    }
                }
            }
            let weight = if frequency == 48 { 1.0 } else { 2.0 };
            let expected = weight * sum / (ORDER * ORDER * ORDER) as f64;
            assert!((reading.clock[frequency - 1] - expected).abs() < 1e-9, "{frequency}");
        }
    }

    /// With no spread every frequency stays level but for the arithmetic of its order, and with more spread
    /// fewer waves are left.
    #[test]
    fn spread_thins_the_field() {
        let race = Race::of(128, 128, 1.0);
        let count = |spread: f64| effective(&Race { spread, ..race }.run(1, &[0.01])[0].scales);
        let counts = [0.0, 0.1, 0.4].map(count);
        assert!(counts[0] > 40.0 && counts[0] > counts[1] && counts[1] > counts[2], "{counts:?}");
    }
}
