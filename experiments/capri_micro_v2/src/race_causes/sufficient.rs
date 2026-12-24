//! S16 of `task.md`, track *fit-sufficient*: which part of the first weights is enough to keep the winners
//! (`waves/fit-sufficient.md`). An *arm* keeps one thing of a start and draws the rest anew; the network is then
//! trained on the start's own half and batches, and its winners are compared with those of the whole start.
//!
//! `causes sufficient train|host OUT.csv FRAME ARMS SEEDS [REFERENCE.csv]` trains, `causes sufficient shared OUT.csv
//! SEEDS` reads the shared runs in the same format, `causes sufficient compare FILE.csv...` prints the tables, `causes sufficient
//! differ FRAME FIRST SECOND FILE.csv...` compares two arms start by start, `causes sufficient combine FRAME FACTOR:ARM,...
//! FILE.csv... [/ FILE.csv...]` takes any signed sum of arms, over several sets of runs.
//! In the frame `natural` a start is what its seed draws; in the frame `equal` the 47 row powers are first made equal
//! and the 48th half of that, its expected share. `equal-all` and `natural-all` train on the whole table.

use super::*;
use crate::model::rms_norm;
use moments::Wanted;
use std::f64::consts::TAU;

mod moments;

type Vectors = Vec<Vec<f64>>;

const WIDTH: usize = 128;
const HIDDEN: usize = 128;
const ORDER: usize = P - 1;
/// The seeds of what an arm draws anew lie from here on.
const FRESH: u32 = 1_000_000;
/// At the end of a frame's name: the networks are trained on the whole table, and no half can meddle.
const WHOLE_TABLE: &str = "-all";

const SHAPE: Shape = Shape { width: WIDTH, depth: 1, hidden: HIDDEN, input_norm: false, bound: Some(BOUND) };

/// Every arm; its place here is a part of the seed of what it draws anew.
const ARMS: [&str; 53] = [
    "whole",
    "order",
    "half",
    "channels",
    "rows-turned",
    "table",
    "units",
    "table-and-up",
    "table-and-down",
    "mixed-together",
    "mixed-apart",
    "up-signs",
    "down-signs",
    "both-signs",
    "powers",
    "totals",
    "totals-and-copies",
    "amplitudes",
    "phase-sums",
    "readings",
    "labels",
    "own-units",
    "other-units",
    "random-units",
    "moved-waves",
    "moved-readings",
    "amplitudes-and-sums",
    "seconds-own",
    "moments-own",
    "together-and-thirds",
    "together-and-thirds-across",
    "one-wave",
    "one-readings",
    "one-plane",
    "together-and-mean",
    "other-mean",
    "other-zero",
    "random-others",
    "each-signs",
    "other-wave",
    "units-32",
    "units-64",
    "units-96",
    "blend-50",
    "blend-70",
    "blend-85",
    "blend-95",
    "blend-99",
    "negated",
    "noise",
    "both-and-channels",
    "up-coins",
    "each-coins",
];

fn dot(first: &[f64], second: &[f64]) -> f64 {
    first.iter().zip(second).map(|(first, second)| first * second).sum()
}

fn add_scaled(sum: &mut [f64], factor: f64, row: &[f64]) {
    sum.iter_mut().zip(row).for_each(|(sum, value)| *sum += factor * value);
}

fn scaled(row: &[f64], factor: f64) -> Vec<f64> {
    row.iter().map(|value| factor * value).collect()
}

fn length(row: &[f64]) -> f64 {
    dot(row, row).sqrt()
}

/// `J r`, `(u, v) ↦ (−v, u)` on each pair of channels.
fn quarter(row: &[f64]) -> Vec<f64> {
    row.chunks_exact(2).flat_map(|pair| [-pair[1], pair[0]]).collect()
}

fn gaussian(random: &mut Random, count: usize) -> Vec<f64> {
    random.normals(count, 1.0).into_iter().map(f64::from).collect()
}

/// Every vector times the matrix with the rows `matrix`.
fn times(vectors: &Vectors, matrix: &Vectors) -> Vectors {
    let one = |vector: &Vec<f64>| {
        let mut out = vec![0.0; matrix[0].len()];
        vector.iter().zip(matrix).for_each(|(&factor, row)| add_scaled(&mut out, factor, row));
        out
    };
    vectors.iter().map(one).collect()
}

/// A random orthogonal matrix, by Gram and Schmidt; with `complex` one that commutes with `J`.
fn turn(random: &mut Random, size: usize, complex: bool) -> Vectors {
    let mut rows: Vectors = Vec::new();
    while rows.len() < size {
        let mut row = gaussian(random, size);
        for _ in 0..2 {
            for other in &rows {
                let along = dot(&row, other);
                add_scaled(&mut row, -along, other);
            }
        }
        let row = scaled(&row, length(&row).recip());
        let turned = quarter(&row);
        rows.push(row);
        if complex {
            rows.push(turned);
        }
    }
    rows
}

/// The first weights: the rows of the table by number, what each unit reads with and what it writes.
#[derive(Clone)]
struct Start {
    rows: Vectors,
    up: Vectors,
    down: Vectors,
}

impl Start {
    fn new(weights: &[f32]) -> Self {
        let value = |place: usize| f64::from(weights[place]);
        Self {
            rows: (0..P).map(|x| (0..WIDTH).map(|channel| value(x * WIDTH + channel)).collect()).collect(),
            up: (0..HIDDEN)
                .map(|unit| (0..WIDTH).map(|channel| value(SHAPE.up(0) + channel * HIDDEN + unit)).collect())
                .collect(),
            down: (0..HIDDEN)
                .map(|unit| (0..WIDTH).map(|channel| value(SHAPE.down(0) + unit * WIDTH + channel)).collect())
                .collect(),
        }
    }

    fn of_seed(seed: u32) -> Self {
        Self::new(&data::initial(seed, WIDTH, 1, HIDDEN))
    }

    fn weights(&self) -> Vec<f32> {
        let mut weights: Vec<f32> = self.rows.iter().flatten().map(|&value| value as f32).collect();
        for channel in 0..WIDTH {
            weights.extend(self.up.iter().map(|unit| unit[channel] as f32));
        }
        weights.extend(self.down.iter().flatten().map(|&value| value as f32));
        weights
    }
}

/// The waves of the normalized rows over the logarithm: `r_t = Σ_k cosine[k] cos(2πkt/96) + sine[k] sin(2πkt/96)`,
/// `k` from 0 to 48.
#[derive(Clone)]
struct Waves {
    cosine: Vectors,
    sine: Vectors,
}

/// The number whose logarithm is each of `0..96`.
fn numbers() -> Vec<usize> {
    let (_, log) = crate::spectrum::discrete_log();
    let mut numbers = vec![0; ORDER];
    (1..P).for_each(|number| numbers[log[number]] = number);
    numbers
}

fn angle(frequency: usize, place: usize) -> f64 {
    TAU * ((frequency * place) % ORDER) as f64 / ORDER as f64
}

impl Waves {
    fn of(rows: &Vectors) -> Self {
        let numbers = numbers();
        let rows: Vectors = numbers.iter().map(|&number| rms_norm(&rows[number])).collect();
        let wave = |frequency: usize, part: fn(f64) -> f64| {
            let weight = if frequency == 0 || frequency == FREQUENCIES { 1.0 } else { 2.0 } / ORDER as f64;
            let mut sum = vec![0.0; WIDTH];
            rows.iter()
                .enumerate()
                .for_each(|(place, row)| add_scaled(&mut sum, weight * part(angle(frequency, place)), row));
            sum
        };
        let mut sine: Vectors = (0..=FREQUENCIES).map(|frequency| wave(frequency, f64::sin)).collect();
        // The sines of the constant and of 48 vanish on whole logarithms.
        (sine[0], sine[FREQUENCIES]) = (vec![0.0; WIDTH], vec![0.0; WIDTH]);
        Self { cosine: (0..=FREQUENCIES).map(|frequency| wave(frequency, f64::cos)).collect(), sine }
    }

    /// The power of each frequency, from the constant on.
    fn powers(&self) -> Vec<f64> {
        let power = |frequency: usize| {
            let weight = if frequency == 0 || frequency == FREQUENCIES { 1.0 } else { 0.5 };
            weight
                * (dot(&self.cosine[frequency], &self.cosine[frequency])
                    + dot(&self.sine[frequency], &self.sine[frequency]))
        };
        (0..=FREQUENCIES).map(power).collect()
    }

    /// The table of these waves; the row of 0 and the raw length of every row are those of `like`.
    fn rows(&self, like: &Vectors) -> Vectors {
        let mut rows = like.clone();
        for (place, number) in numbers().into_iter().enumerate() {
            let mut row = vec![0.0; WIDTH];
            for frequency in 0..=FREQUENCIES {
                let angle = angle(frequency, place);
                add_scaled(&mut row, angle.cos(), &self.cosine[frequency]);
                add_scaled(&mut row, angle.sin(), &self.sine[frequency]);
            }
            rows[number] = scaled(&row, length(&like[number]) / length(&row));
        }
        rows
    }
}

/// The least changed rows whose frequencies have the powers `wanted`: scale the waves, normalize the rows, again.
fn with_powers(rows: &Vectors, wanted: &[f64]) -> Vectors {
    let mut rows = rows.clone();
    for _ in 0..200 {
        let mut waves = Waves::of(&rows);
        let powers = waves.powers();
        if powers.iter().zip(wanted).all(|(power, wanted)| (power / wanted - 1.0).abs() < 1e-5) {
            break;
        }
        for (frequency, (power, wanted)) in powers.iter().zip(wanted).enumerate() {
            let gain = (wanted / power).sqrt();
            waves.cosine[frequency].iter_mut().chain(&mut waves.sine[frequency]).for_each(|value| *value *= gain);
        }
        rows = waves.rows(&rows);
    }
    rows
}

/// The powers with those of 1 to 47 made equal, the 48th half of that, and the constant's kept.
fn even(powers: &[f64]) -> Vec<f64> {
    let each = powers[1..].iter().sum::<f64>() / (FREQUENCIES as f64 - 0.5);
    let mut wanted = vec![each; FREQUENCIES + 1];
    (wanted[0], wanted[FREQUENCIES]) = (powers[0], each / 2.0);
    wanted
}

/// What vectors read along directions: `units × directions`.
fn read_along(units: &Vectors, directions: &Vectors) -> Vectors {
    units.iter().map(|unit| directions.iter().map(|direction| dot(unit, direction)).collect()).collect()
}

/// Move `units` so that their readings along `directions` come to what `wanted` makes of the present ones, by
/// `rounds` steps along the directions. The start is kept as far as the readings leave it free.
fn bring(units: &mut Vectors, directions: &Vectors, step: f64, rounds: usize, wanted: impl Fn(&Vectors) -> Vectors) {
    let squares: Vec<f64> = directions.iter().map(|direction| dot(direction, direction).max(1e-12)).collect();
    for _ in 0..rounds {
        let readings = read_along(units, directions);
        let wanted = wanted(&readings);
        for ((unit, readings), wanted) in units.iter_mut().zip(&readings).zip(&wanted) {
            for (place, direction) in directions.iter().enumerate() {
                let factor = step * (wanted[place] - readings[place]) / squares[place];
                if factor != 0.0 {
                    add_scaled(unit, factor, direction);
                }
            }
        }
    }
}

/// `cosine[1], sine[1], …, cosine[48], sine[48]`, and with `turned` the same through `J` after them.
fn directions(waves: &Waves, turned: bool) -> Vectors {
    let mut all: Vectors = (1..=FREQUENCIES)
        .flat_map(|frequency| [waves.cosine[frequency].clone(), waves.sine[frequency].clone()])
        .collect();
    if turned {
        let more: Vectors = all.iter().map(|direction| quarter(direction)).collect();
        all.extend(more);
    }
    all
}

/// The length of each pair `(cosine, sine)` of readings.
fn lengths(readings: &[f64]) -> Vec<f64> {
    readings.chunks_exact(2).map(|pair| pair[0].hypot(pair[1])).collect()
}

/// `readings` with the pair at each place given a new length.
fn with_lengths(readings: &[f64], wanted: impl Fn(usize, f64) -> f64) -> Vec<f64> {
    readings
        .chunks_exact(2)
        .enumerate()
        .flat_map(|(place, pair)| {
            let length = pair[0].hypot(pair[1]).max(1e-12);
            let gain = wanted(place, length) / length;
            [gain * pair[0], gain * pair[1]]
        })
        .collect()
}

/// `Σ_i` of the squared lengths, by pair.
fn totals(readings: &Vectors) -> Vec<f64> {
    let mut sums = vec![0.0; readings[0].len() / 2];
    for unit in readings {
        sums.iter_mut().zip(lengths(unit)).for_each(|(sum, length)| *sum += length * length);
    }
    sums
}

/// The copies `C_k = Re Σ_i û_ik conj ŵ_ik`.
fn copies(up: &Vectors, down: &Vectors) -> Vec<f64> {
    let mut sums = vec![0.0; FREQUENCIES];
    for (up, down) in up.iter().zip(down) {
        for (place, sum) in sums.iter_mut().enumerate() {
            *sum += up[2 * place] * down[2 * place] + up[2 * place + 1] * down[2 * place + 1];
        }
    }
    sums
}

fn flat(vectors: &Vectors) -> Vec<f64> {
    vectors.iter().flatten().copied().collect()
}

/// The phase of the wave that a pair of readings makes, `A cos φ` and `−A sin φ`.
fn phase(pair: &[f64]) -> f64 {
    (-pair[1]).atan2(pair[0])
}

/// The phase sums `φ_u − φ_v − φ_w` of a unit, by frequency.
fn phase_sums(up: &[f64], down: &[f64]) -> Vec<f64> {
    (0..FREQUENCIES)
        .map(|place| {
            let pair = |readings: &[f64], from: usize| phase(&readings[from + 2 * place..][..2]);
            pair(up, 0) - pair(up, 2 * FREQUENCIES) - pair(down, 0)
        })
        .collect()
}

/// Turn each wave that the units of `start` write by what its phase sum lacks to that of `whole`, as nearly as the rows allow, the
/// lengths of the rows of `Down` kept; the mean cosine of what is still lacking.
fn keep_sums(start: &mut Start, whole: &Start, waves: &Waves) -> f64 {
    let (both, plain) = (directions(waves, true), directions(waves, false));
    let sums = |start: &Start| -> Vectors {
        let (up, down) = (read_along(&start.up, &both), read_along(&start.down, &plain));
        up.iter().zip(&down).map(|(up, down)| phase_sums(up, down)).collect()
    };
    let (own, now) = (sums(whole), sums(start));
    let wanted: Vectors = read_along(&start.down, &plain)
        .iter()
        .zip(now.iter().zip(&own))
        .map(|(down, (now, own))| {
            let turned = |(place, pair): (usize, &[f64])| {
                let (length, phase) = (pair[0].hypot(pair[1]), phase(pair) + now[place] - own[place]);
                [length * phase.cos(), -length * phase.sin()]
            };
            down.chunks_exact(2).enumerate().flat_map(turned).collect()
        })
        .collect();
    let before: Vec<f64> = start.down.iter().map(|unit| length(unit)).collect();
    bring(&mut start.down, &plain, 0.4, 60, |_| wanted.clone());
    for (unit, before) in start.down.iter_mut().zip(before) {
        *unit = scaled(unit, before / length(unit));
    }
    let cosines: Vec<f64> = flat(&sums(start)).iter().zip(flat(&own)).map(|(now, own)| (now - own).cos()).collect();
    mean(&cosines)
}

/// The frequency with the largest `A B C` in each unit.
fn strongest(start: &Start) -> Vec<usize> {
    let waves = Waves::of(&start.rows);
    let up = read_along(&start.up, &directions(&waves, true));
    let down = read_along(&start.down, &directions(&waves, false));
    up.iter()
        .zip(&down)
        .map(|(up, down)| {
            let (up, down) = (lengths(up), lengths(down));
            let size = |place: usize| up[place] * up[place + FREQUENCIES] * down[place];
            1 + (0..FREQUENCIES).max_by(|&first, &second| size(first).total_cmp(&size(second))).unwrap()
        })
        .collect()
}

/// The unitary map (it commutes with `J`) that exchanges the waves of the pairs and leaves what is orthogonal to them:
/// the waves are first made orthonormal by the least change (Newton and Schulz's inverse root).
fn exchange(waves: &Waves, pairs: &[(usize, usize)]) -> impl Fn(&Vectors) -> Vectors + use<> {
    let mut own: Vectors = Vec::new();
    for &(first, second) in pairs {
        for wave in [&waves.cosine[first], &waves.sine[first], &waves.cosine[second], &waves.sine[second]] {
            own.push(scaled(wave, 0.8 / length(wave)));
            own.push(quarter(own.last().expect("just pushed")));
        }
    }
    for _ in 0..200 {
        let gram = read_along(&own, &own);
        let change = times(&gram, &own);
        own.iter_mut().zip(change).for_each(|(row, change)| {
            row.iter_mut().zip(change).for_each(|(value, change)| *value = 1.5 * *value - 0.5 * change)
        });
    }
    // Each pair holds eight vectors, four of each wave.
    let partner = |place: usize| if place % 8 < 4 { place + 4 } else { place - 4 };
    move |vectors: &Vectors| {
        vectors
            .iter()
            .map(|vector| {
                let along: Vec<f64> = own.iter().map(|own| dot(vector, own)).collect();
                let mut out = vector.clone();
                for (place, own) in own.iter().enumerate() {
                    add_scaled(&mut out, along[partner(place)] - along[place], own);
                }
                out
            })
            .collect()
    }
}

/// A random place below `count`.
fn place_of(random: &mut Random, count: usize) -> usize {
    let mut places: Vec<usize> = (0..count).collect();
    random.shuffle(&mut places);
    places[0]
}

/// What a network is trained on and how its frequencies are named.
struct Built {
    start: Start,
    half: u32,
    order: u32,
    /// The frequency of the whole start that each frequency `1..=48` stands for.
    origin: Vec<usize>,
    /// 1 for a winner of the whole start that was exchanged, 2 for its partner.
    marks: Vec<u8>,
    /// How well the arm keeps what it is meant to keep.
    kept: f64,
}

/// The start of `seed` in a frame.
fn framed(frame: &str, seed: u32) -> Result<Start> {
    let mut start = Start::of_seed(seed);
    match frame.strip_suffix(WHOLE_TABLE).unwrap_or(frame) {
        "natural" => {}
        "equal" => start.rows = with_powers(&start.rows, &even(&Waves::of(&start.rows).powers())),
        _ => return Err("a frame is natural or equal".into()),
    }
    Ok(start)
}

/// The start of an arm. `winners` are those of the whole start.
fn build(frame: &str, arm: &str, seed: u32, winners: Option<&[usize]>) -> Result<Built> {
    let place = ARMS.iter().position(|&name| name == arm).ok_or_else(|| format!("no arm {arm}"))? as u32;
    let whole = framed(frame, seed)?;
    let mut start = whole.clone();
    let fresh = Start::of_seed(FRESH + 10_000 * place + seed);
    let mut random = Random(u64::from(FRESH + 10_000 * place + seed) ^ 0x7375666669636501);
    let (mut half, mut order, mut kept) = (seed, seed, 1.0_f64);
    let mut origin: Vec<usize> = (0..=FREQUENCIES).collect();
    let mut marks = vec![0; FREQUENCIES + 1];
    let waves = Waves::of(&whole.rows);
    let powers = waves.powers();
    let (both, plain) = (directions(&waves, true), directions(&waves, false));
    let winners = || winners.ok_or_else(|| format!("{arm} needs the winners of the whole start {seed}"));
    match arm {
        "whole" => {}
        "order" => order += 10_000,
        "half" => half += 10_000,
        "channels" => {
            let turn = turn(&mut random, WIDTH, true);
            start =
                Start { rows: times(&start.rows, &turn), up: times(&start.up, &turn), down: times(&start.down, &turn) };
        }
        "rows-turned" => start.rows = times(&start.rows, &turn(&mut random, WIDTH, false)),
        "table" => (start.up, start.down) = (fresh.up, fresh.down),
        "units" => start.rows = with_powers(&fresh.rows, &powers),
        "table-and-up" => start.down = fresh.down,
        "table-and-down" => start.up = fresh.up,
        "mixed-together" => {
            let turn = turn(&mut random, HIDDEN, false);
            (start.up, start.down) = (times(&turn, &start.up), times(&turn, &start.down));
        }
        "mixed-apart" => {
            start.up = times(&turn(&mut random, HIDDEN, false), &start.up);
            start.down = times(&turn(&mut random, HIDDEN, false), &start.down);
        }
        "up-signs" | "down-signs" | "both-signs" | "each-signs" => {
            let mut half = || {
                let mut units: Vec<usize> = (0..HIDDEN).collect();
                random.shuffle(&mut units);
                units.truncate(HIDDEN / 2);
                units
            };
            let first = half();
            // `each-signs`: the units whose `Down` turns are drawn apart from those whose `Up` turns.
            let second = if arm == "each-signs" { half() } else { first.clone() };
            if arm != "down-signs" {
                first.iter().for_each(|&unit| start.up[unit].iter_mut().for_each(|value| *value = -*value));
            }
            if arm != "up-signs" {
                second.iter().for_each(|&unit| start.down[unit].iter_mut().for_each(|value| *value = -*value));
            }
        }
        "seconds-own" | "moments-own" => {
            (start.up, start.down) = (fresh.up, fresh.down);
            let wanted = if arm == "seconds-own" { Wanted::Seconds } else { Wanted::Both };
            kept = moments::move_until(&mut start, &whole, &both, wanted);
        }
        "together-and-thirds" | "together-and-thirds-across" => {
            let turn = turn(&mut random, HIDDEN, false);
            (start.up, start.down) = (times(&turn, &start.up), times(&turn, &start.down));
            kept = moments::mix_until(&mut start, &whole, &both, arm == "together-and-thirds");
        }
        "together-and-mean" => {
            let turn = turn(&mut random, HIDDEN, false);
            (start.up, start.down) = (times(&turn, &start.up), times(&turn, &start.down));
            // What the units read of the constant of every input, `m + J m`.
            let mean: Vec<f64> =
                waves.cosine[0].iter().zip(quarter(&waves.cosine[0])).map(|(one, turned)| one + turned).collect();
            kept = moments::mix_until_mean(&mut start, &whole, &both, &mean);
        }
        "other-mean" => {
            // Another constant of the same length, no wave touched.
            let mut moved = waves.clone();
            let mean = gaussian(&mut random, WIDTH);
            moved.cosine[0] = scaled(&mean, length(&waves.cosine[0]) / length(&mean));
            start.rows = with_powers(&moved.rows(&start.rows), &powers);
        }
        "other-zero" => start.rows[0] = fresh.rows[0].clone(),
        "other-wave" => {
            // The control of `other-mean`: the plane of one wave drawn anew, twice the power of the constant.
            let frequency = 1 + place_of(&mut random, FREQUENCIES - 1);
            let mut moved = waves.clone();
            (moved.cosine[frequency], moved.sine[frequency]) =
                (gaussian(&mut random, WIDTH), gaussian(&mut random, WIDTH));
            for wave in [&mut moved.cosine[frequency], &mut moved.sine[frequency]] {
                *wave = scaled(wave, (powers[frequency] / WIDTH as f64).sqrt());
            }
            marks[frequency] = 2;
            start.rows = with_powers(&moved.rows(&start.rows), &powers);
        }
        "units-32" | "units-64" | "units-96" => {
            // So many units, drawn at random, stay to the last digit.
            let mut units: Vec<usize> = (0..HIDDEN).collect();
            random.shuffle(&mut units);
            for &unit in &units[arm["units-".len()..].parse()?..] {
                start.up[unit] = fresh.up[unit].clone();
                start.down[unit] = fresh.down[unit].clone();
            }
        }
        "blend-50" | "blend-70" | "blend-85" | "blend-95" | "blend-99" => {
            // `t` of every weight of `Up` and `Down` and `√(1 − t²)` of a fresh one: the same Gaussian law, correlation `t`.
            let own = arm["blend-".len()..].parse::<f64>()? / 100.0;
            let new = (1.0 - own * own).sqrt();
            let weights = start.up.iter_mut().chain(&mut start.down).flatten();
            let others = fresh.up.iter().chain(&fresh.down).flatten();
            weights.zip(others).for_each(|(weight, other)| *weight = own * *weight + new * other);
        }
        // Correlation −1. Changing the sign of all weights changes nothing, so this is also the table's sign.
        "negated" => {
            start.up.iter_mut().chain(&mut start.down).flatten().for_each(|weight| *weight = -*weight);
        }
        "noise" => {
            // The control of `other-mean`: the same squared change, twice the constant's power, spread over the rows at random.
            let share = 2.0 * powers[0] / powers.iter().sum::<f64>();
            for row in &mut start.rows[1..] {
                let size = length(row) * (share / WIDTH as f64).sqrt();
                add_scaled(row, size, &gaussian(&mut random, WIDTH));
            }
            start.rows = with_powers(&start.rows, &powers);
        }
        "up-coins" | "each-coins" => {
            // `up-signs` and `each-signs` with a coin for every unit, not half of the units: other signs of nearly the same law.
            for unit in 0..HIDDEN {
                if random.unit() < 0.5 {
                    start.up[unit].iter_mut().for_each(|value| *value = -*value);
                }
                if arm == "each-coins" && random.unit() < 0.5 {
                    start.down[unit].iter_mut().for_each(|value| *value = -*value);
                }
            }
        }
        "both-and-channels" => {
            // The signs of `both-signs`, and new axes for Adam.
            start = build(frame, "both-signs", seed, None)?.start;
            let turn = turn(&mut random, WIDTH, true);
            start =
                Start { rows: times(&start.rows, &turn), up: times(&start.up, &turn), down: times(&start.down, &turn) };
        }
        "powers" => {
            start = fresh;
            start.rows = with_powers(&start.rows, &powers);
        }
        "totals" | "totals-and-copies" => {
            let (up, down) = (read_along(&whole.up, &both), read_along(&whole.down, &plain));
            let (up_totals, down_totals, own_copies) = (totals(&up), totals(&down), copies(&up, &down));
            start = fresh;
            start.rows = with_powers(&start.rows, &powers);
            let waves = Waves::of(&start.rows);
            let (both, plain) = (directions(&waves, true), directions(&waves, false));
            let scale = |readings: &Vectors, wanted: &[f64]| -> Vectors {
                let present = totals(readings);
                let gain = |place: usize, length: f64| length * (wanted[place] / present[place]).sqrt();
                readings.iter().map(|unit| with_lengths(unit, gain)).collect()
            };
            bring(&mut start.up, &both, 0.3, 200, |readings| scale(readings, &up_totals));
            let up = read_along(&start.up, &both);
            bring(&mut start.down, &plain, 0.4, 200, |readings| {
                let mut wanted = scale(readings, &down_totals);
                if arm == "totals-and-copies" {
                    let present = copies(&up, readings);
                    for (wanted, up) in wanted.iter_mut().zip(&up) {
                        for place in 0..FREQUENCIES {
                            let factor = (own_copies[place] - present[place]) / up_totals[place];
                            wanted[2 * place] += factor * up[2 * place];
                            wanted[2 * place + 1] += factor * up[2 * place + 1];
                        }
                    }
                }
                wanted
            });
            let (up, down) = (read_along(&start.up, &both), read_along(&start.down, &plain));
            // 1 less the largest relative error of a total.
            for (now, own) in totals(&up).iter().zip(&up_totals).chain(totals(&down).iter().zip(&down_totals)) {
                kept = kept.min(1.0 - (now / own - 1.0).abs());
            }
            if arm == "totals-and-copies" {
                kept = kept.min(correlation(&copies(&up, &down), &own_copies));
            }
        }
        "amplitudes" | "amplitudes-and-sums" => {
            (start.up, start.down) = (fresh.up, fresh.down);
            for (units, whole, directions, step) in
                [(&mut start.up, &whole.up, &both, 0.3), (&mut start.down, &whole.down, &plain, 0.4)]
            {
                let own: Vectors = read_along(whole, directions).iter().map(|unit| lengths(unit)).collect();
                bring(units, directions, step, 300, |readings| {
                    readings.iter().zip(&own).map(|(unit, own)| with_lengths(unit, |place, _| own[place])).collect()
                });
                let now: Vectors = read_along(units, directions).iter().map(|unit| lengths(unit)).collect();
                kept = f64::min(kept, correlation(&flat(&now), &flat(&own)));
            }
            if arm == "amplitudes-and-sums" {
                kept = kept.min(keep_sums(&mut start, &whole, &waves));
                let amplitudes = |units: &Vectors| -> Vec<f64> {
                    read_along(units, &plain).iter().flat_map(|unit| lengths(unit)).collect()
                };
                kept = kept.min(correlation(&amplitudes(&start.down), &amplitudes(&whole.down)));
            }
        }
        "phase-sums" => {
            (start.up, start.down) = (fresh.up, fresh.down);
            kept = keep_sums(&mut start, &whole, &waves);
        }
        "readings" => {
            let (up, down) = (read_along(&whole.up, &both), read_along(&whole.down, &plain));
            start.rows = with_powers(&fresh.rows, &powers);
            let waves = Waves::of(&start.rows);
            for (units, wanted, directions, step) in [
                (&mut start.up, up, directions(&waves, true), 0.3),
                (&mut start.down, down, directions(&waves, false), 0.4),
            ] {
                let before: Vec<f64> = units.iter().map(|unit| length(unit)).collect();
                bring(units, &directions, step, 60, |_| wanted.clone());
                for (unit, before) in units.iter_mut().zip(before) {
                    *unit = scaled(unit, before / length(unit));
                }
                kept = f64::min(kept, correlation(&flat(&read_along(units, &directions)), &flat(&wanted)));
            }
        }
        "labels" => {
            // The waves of 1 to 47 change their names, with all that the units read of them; 48, a sign, stays.
            random.shuffle(&mut origin[1..FREQUENCIES]);
            let mut moved = waves.clone();
            for (frequency, &from) in origin.iter().enumerate() {
                moved.cosine[frequency] = waves.cosine[from].clone();
                moved.sine[frequency] = waves.sine[from].clone();
            }
            let wanted: Vec<f64> = origin.iter().map(|&from| powers[from]).collect();
            start.rows = with_powers(&moved.rows(&start.rows), &wanted);
        }
        "own-units" | "other-units" | "random-units" | "random-others" => {
            let winners = winners()?;
            let mut own: Vec<bool> = strongest(&whole).iter().map(|wave| winners.contains(wave)).collect();
            kept = own.iter().filter(|&&own| own).count() as f64 / HIDDEN as f64;
            match arm {
                "other-units" => own.iter_mut().for_each(|own| *own = !*own),
                "random-units" => random.shuffle(&mut own),
                "random-others" => {
                    own.iter_mut().for_each(|own| *own = !*own);
                    random.shuffle(&mut own);
                }
                _ => {}
            }
            for unit in (0..HIDDEN).filter(|&unit| !own[unit]) {
                start.up[unit] = fresh.up[unit].clone();
                start.down[unit] = fresh.down[unit].clone();
            }
        }
        "moved-waves" | "moved-readings" | "one-wave" | "one-readings" | "one-plane" => {
            let mut winners: Vec<usize> = winners()?.iter().copied().filter(|&winner| winner != FREQUENCIES).collect();
            if arm.starts_with("one") {
                random.shuffle(&mut winners);
                winners.truncate(1);
            }
            let mut losers: Vec<usize> = (1..FREQUENCIES).filter(|wave| !winners.contains(wave)).collect();
            random.shuffle(&mut losers);
            let pairs: Vec<(usize, usize)> = winners.into_iter().zip(losers).collect();
            for &(winner, loser) in &pairs {
                (marks[winner], marks[loser]) = (1, 2);
            }
            if ["moved-waves", "one-wave", "one-plane"].contains(&arm) {
                let mut moved = waves.clone();
                for &(winner, loser) in &pairs {
                    moved.cosine.swap(winner, loser);
                    moved.sine.swap(winner, loser);
                }
                let mut wanted = powers.clone();
                pairs.iter().for_each(|&(winner, loser)| wanted.swap(winner, loser));
                start.rows = with_powers(&moved.rows(&start.rows), &wanted);
            }
            if ["moved-readings", "one-readings", "one-plane"].contains(&arm) {
                let exchange = exchange(&waves, &pairs);
                (start.up, start.down) = (exchange(&start.up), exchange(&start.down));
            }
            // What the units now read at one wave of a pair against what they read at the other.
            let now = Waves::of(&start.rows);
            let along = |start: &Start, waves: &Waves, frequency: usize| {
                let wave = vec![waves.cosine[frequency].clone(), waves.sine[frequency].clone()];
                let turned: Vectors = wave.iter().map(|wave| quarter(wave)).collect();
                [read_along(&start.up, &wave), read_along(&start.up, &turned), read_along(&start.down, &wave)]
                    .iter()
                    .flat_map(flat)
                    .collect::<Vec<f64>>()
            };
            let fidelity: Vec<f64> = pairs
                .iter()
                .map(|&(winner, loser)| {
                    // Under `one-plane` the readings stay with the names.
                    let from = if arm == "one-plane" { loser } else { winner };
                    correlation(&along(&start, &now, loser), &along(&whole, &waves, from))
                })
                .collect();
            kept = mean(&fidelity);
        }
        _ => unreachable!("the arm was found above"),
    }
    Ok(Built { start, half, order, origin, marks, kept })
}

const HEADER: &str = "frame,arm,seed,frequency,origin,mark,table_share,drive,size,main";

/// The rows of one trained network.
fn lines(frame: &str, arm: &str, seed: u32, weights: &[f32], origin: &[usize], marks: &[u8]) -> Vec<String> {
    let main = crate::explain::main_frequencies(weights, SHAPE);
    let line = |(place, strength): (usize, waves::Strength)| {
        let (frequency, waves::Strength { table, drive, size, .. }) = (place + 1, strength);
        format!(
            "{frame},{arm},{seed},{frequency},{},{},{table:.6e},{drive:.6e},{size:.6e},{}",
            origin[frequency],
            marks[frequency],
            u8::from(main.contains(&frequency))
        )
    };
    waves::strengths(weights, SHAPE).into_iter().enumerate().map(line).collect()
}

fn appended(path: &Path) -> Result<std::fs::File> {
    let fresh = !path.exists();
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
    if fresh {
        writeln!(file, "{HEADER}")?;
    }
    Ok(file)
}

/// Train one arm of one start and add its rows to `out`.
fn one(
    trainer: &mut impl Trainer,
    frame: &str,
    arm: &str,
    seed: u32,
    built: &Built,
    mut out: &std::fs::File,
) -> Result<()> {
    let clock = std::time::Instant::now();
    let mut split = Split::new(built.half);
    if frame.ends_with(WHOLE_TABLE) {
        split.train.extend_from_slice(&split.heldout);
    }
    trainer.begin(built.start.weights())?;
    let mut sampler = Sampler::new(built.order, split.train.len());
    for _ in 0..UPDATES {
        let batch: Vec<Row> = sampler.next().iter().map(|&place| split.train[place]).collect();
        trainer.step(&batch, PLAIN)?;
    }
    let text = lines(frame, arm, seed, &trainer.weights()?, &built.origin, &built.marks).join("\n") + "\n";
    out.write_all(text.as_bytes())?;
    let correct = trainer.answers(&split.heldout)?.0;
    println!("{frame},{arm},{seed},kept {:.3},held out {correct},{:.1} s", built.kept, clock.elapsed().as_secs_f64());
    Ok(())
}

/// One trained network: by the frequency of the whole start that each of its own stands for.
#[derive(Clone)]
struct Network {
    outcome: Outcome,
    sizes: Vec<f64>,
    marks: Vec<u8>,
}

type Networks = BTreeMap<(String, String), BTreeMap<u32, Network>>;

fn networks(files: &[&str]) -> Result<Networks> {
    let mut all = Networks::new();
    for file in files {
        for line in std::fs::read_to_string(file)?.lines().skip(1) {
            let fields: Vec<&str> = line.split(',').collect();
            let network =
                all.entry((fields[0].into(), fields[1].into())).or_default().entry(fields[2].parse()?).or_insert_with(
                    || Network {
                        outcome: Outcome { wins: vec![0.0; FREQUENCIES], shares: vec![0.0; FREQUENCIES] },
                        sizes: vec![0.0; FREQUENCIES],
                        marks: vec![0; FREQUENCIES],
                    },
                );
            let place = fields[4].parse::<usize>()? - 1;
            network.marks[place] = fields[5].parse()?;
            network.outcome.shares[place] = fields[6].parse()?;
            network.sizes[place] = fields[8].parse()?;
            network.outcome.wins[place] = fields[9].parse()?;
        }
    }
    Ok(all)
}

/// The winners of the whole starts of a frame, by seed.
fn winners(frame: &str, reference: Option<&str>) -> Result<BTreeMap<u32, Vec<usize>>> {
    let Some(file) = reference else { return Ok(BTreeMap::new()) };
    let all = networks(&[file])?;
    let whole = all.get(&(frame.to_string(), "whole".to_string())).ok_or("the reference has no whole starts")?;
    let of = |network: &Network| (1..=FREQUENCIES).filter(|&wave| network.outcome.wins[wave - 1] > 0.0).collect();
    Ok(whole.iter().map(|(&seed, network)| (seed, of(network))).collect())
}

fn seeds(text: &str) -> Result<Vec<u32>> {
    match text.split_once("..") {
        Some((first, last)) => Ok((first.parse()?..=last.parse()?).collect()),
        None => Ok(text.split(',').map(str::parse).collect::<std::result::Result<_, _>>()?),
    }
}

fn estimate(values: &[f64]) -> (f64, f64) {
    let center = mean(values);
    let variance = values.iter().map(|value| (value - center).powi(2)).sum::<f64>() / (values.len() as f64 - 1.0);
    (center, (variance / values.len() as f64).sqrt())
}

/// The correlation of the logarithms of the final strengths over the waves 1 to 47: no threshold, and without the
/// 48th, which wins in half of the networks whatever the start.
fn logarithms(first: &Network, second: &Network) -> f64 {
    let of = |network: &Network| network.sizes[..FREQUENCIES - 1].iter().map(|size| size.ln()).collect::<Vec<f64>>();
    correlation(&of(first), &of(second))
}

/// `causes sufficient combine FRAME FACTOR:ARM,... FILE.csv... [/ FILE.csv...]`: a sum of arms, each by its agreement
/// with the whole start, start by start. A start that several sets of files hold (parted by `/`; the same arm, drawn
/// again) counts once, with the mean of its values.
fn combine(frame: &str, terms: &[(f64, &str)], files: &[&str]) -> Result<()> {
    let sets = files.split(|&file| file == "/").map(networks).collect::<Result<Vec<Networks>>>()?;
    let label: Vec<String> = terms.iter().map(|(factor, arm)| format!("{factor:+}:{arm}")).collect();
    for (name, measure) in [
        ("winners", (|one, other| overlap(&one.outcome, &other.outcome)) as fn(&Network, &Network) -> f64),
        ("logarithms", logarithms),
    ] {
        let mut by_start: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
        for all in &sets {
            let runs = |arm: &str| {
                all.get(&(frame.to_string(), arm.to_string())).ok_or_else(|| format!("no networks of {arm}"))
            };
            let arms = terms.iter().map(|&(factor, arm)| Ok((factor, runs(arm)?))).collect::<Result<Vec<_>>>()?;
            for (&seed, whole) in runs("whole")? {
                let value =
                    |(factor, runs): &(f64, &BTreeMap<u32, Network>)| Some(factor * measure(runs.get(&seed)?, whole));
                if let Some(sum) = arms.iter().map(value).sum::<Option<f64>>() {
                    by_start.entry(seed).or_default().push(sum);
                }
            }
        }
        let draws: usize = by_start.values().map(Vec::len).sum();
        let values: Vec<f64> = by_start.values().map(|values| mean(values)).collect();
        let (value, error) = estimate(&values);
        let higher = values.iter().filter(|&&value| value > 0.0).count();
        println!(
            "{frame},{},{name},{value:.3},{error:.3},above 0 in {higher} of {} starts,{draws} draws",
            label.join(" "),
            values.len()
        );
    }
    Ok(())
}

/// `causes sufficient compare FILE.csv...`: every arm against the whole starts of its frame.
fn compare(files: &[&str]) -> Result<()> {
    let all = networks(files)?;
    println!(
        "frame,arm,networks,winners,overlap,error,least,most,other starts,without 48,agreement of shares,error,\
         other starts,agreement of sizes,agreement of logarithms,error,other starts,its winners won,partners won"
    );
    for ((frame, arm), runs) in &all {
        let Some(whole) = all.get(&(frame.clone(), "whole".to_string())) else { continue };
        let pairs: Vec<(&Network, &Network)> =
            runs.iter().filter_map(|(seed, run)| whole.get(seed).map(|whole| (run, whole))).collect();
        if pairs.len() < 2 {
            continue;
        }
        let matched = |measure: &dyn Fn(&Network, &Network) -> f64| -> Vec<f64> {
            pairs.iter().map(|(run, whole)| measure(run, whole)).collect()
        };
        let others = |measure: &dyn Fn(&Network, &Network) -> f64| {
            let count = pairs.len();
            let values: Vec<f64> = (0..count)
                .flat_map(|first| (0..count).filter(move |&second| second != first).map(move |second| (first, second)))
                .map(|(first, second)| measure(pairs[first].0, pairs[second].1))
                .collect();
            mean(&values)
        };
        let wins = |first: &Network, second: &Network| overlap(&first.outcome, &second.outcome);
        let without = |first: &Network, second: &Network| {
            correlation(&first.outcome.wins[..FREQUENCIES - 1], &second.outcome.wins[..FREQUENCIES - 1])
        };
        let shares = |first: &Network, second: &Network| agreement(&first.outcome, &second.outcome);
        let roots = |first: &Network, second: &Network| {
            let root = |sizes: &[f64]| sizes.iter().map(|size| size.cbrt()).collect::<Vec<f64>>();
            correlation(&root(&first.sizes), &root(&second.sizes))
        };
        let (logs, logs_error) = estimate(&matched(&logarithms));
        let count = mean(&pairs.iter().map(|(run, _)| run.outcome.wins.iter().sum()).collect::<Vec<f64>>());
        let (value, error) = estimate(&matched(&wins));
        let (low, high) = range(&matched(&wins));
        let (agreed, agreed_error) = estimate(&matched(&shares));
        let marked = |mark: u8| {
            let won: Vec<f64> = pairs
                .iter()
                .flat_map(|(run, _)| {
                    (0..FREQUENCIES).filter(|&place| run.marks[place] == mark).map(|place| run.outcome.wins[place])
                })
                .collect();
            if won.is_empty() { String::new() } else { format!("{} of {}", won.iter().sum::<f64>(), won.len()) }
        };
        println!(
            "{frame},{arm},{},{count:.1},{value:.3},{error:.3},{low:.2},{high:.2},{:.3},{:.3},{agreed:.3},{agreed_error:.3},{:.3},{:.3},{logs:.3},{logs_error:.3},{:.3},{},{}",
            pairs.len(),
            others(&wins),
            mean(&matched(&without)),
            others(&shares),
            mean(&matched(&roots)),
            others(&logarithms),
            marked(1),
            marked(2)
        );
    }
    Ok(())
}

/// `causes sufficient train|host OUT.csv FRAME ARM,ARM SEEDS [REFERENCE.csv]`, `causes sufficient shared OUT.csv SEEDS`,
/// `causes sufficient check FRAME ARM,ARM SEEDS [REFERENCE.csv]` or `causes sufficient compare FILE.csv...`.
pub fn command(words: &[&str]) -> Result<()> {
    match words {
        [how @ ("train" | "host"), out, frame, arms, list, reference @ ..] => {
            let (file, winners) = (appended(Path::new(out))?, winners(frame, reference.first().copied())?);
            let done = networks(&[out])?;
            let jobs: Vec<(&str, u32)> = arms
                .split(',')
                .flat_map(|arm| seeds(list).into_iter().flatten().map(move |seed| (arm, seed)))
                .filter(|(arm, seed)| {
                    !done.get(&(frame.to_string(), arm.to_string())).is_some_and(|runs| runs.contains_key(seed))
                })
                .collect();
            let own = |seed: &u32| winners.get(seed).map(Vec::as_slice);
            if *how == "train" {
                let cuda = Cuda::new()?;
                let mut engine = Engine::new(&cuda, SHAPE, &data::initial(0, WIDTH, 1, HIDDEN))?;
                // Two threads build the starts ahead, so that the card does not wait for them.
                let (jobs, own, next) = (&jobs, &own, &std::sync::atomic::AtomicUsize::new(0));
                return std::thread::scope(|scope| {
                    let (send, receive) = std::sync::mpsc::sync_channel(4);
                    for _ in 0..2 {
                        let send = send.clone();
                        scope.spawn(move || {
                            while let Some((arm, seed)) =
                                jobs.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
                            {
                                let built = build(frame, arm, *seed, own(seed)).map_err(|error| error.to_string());
                                if send.send((*arm, *seed, built)).is_err() {
                                    return;
                                }
                            }
                        });
                    }
                    drop(send);
                    receive
                        .into_iter()
                        .try_for_each(|(arm, seed, built)| one(&mut engine, frame, arm, seed, &built?, &file))
                });
            }
            let next = std::sync::atomic::AtomicUsize::new(0);
            std::thread::scope(|scope| {
                let work = || -> Result<()> {
                    let mut trainer = Host::new(SHAPE, data::initial(0, WIDTH, 1, HIDDEN));
                    while let Some((arm, seed)) = jobs.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                        one(&mut trainer, frame, arm, *seed, &build(frame, arm, *seed, own(seed))?, &file)?;
                    }
                    Ok(())
                };
                let workers: Vec<_> = (0..3).map(|_| scope.spawn(work)).collect();
                workers.into_iter().try_for_each(|worker| worker.join().expect("a worker trains its networks"))
            })
        }
        ["check", frame, arms, list, reference @ ..] => {
            let winners = winners(frame, reference.first().copied())?;
            for arm in arms.split(',') {
                let kept: Vec<f64> = seeds(list)?
                    .iter()
                    .map(|seed| build(frame, arm, *seed, winners.get(seed).map(Vec::as_slice)).map(|built| built.kept))
                    .collect::<Result<_>>()?;
                println!("{frame},{arm},kept {:.3},{:?}", mean(&kept), range(&kept));
            }
            Ok(())
        }
        ["shared", out, list] => {
            let mut file = appended(Path::new(out))?;
            let (origin, marks) = ((0..=FREQUENCIES).collect::<Vec<usize>>(), vec![0; FREQUENCIES + 1]);
            for seed in seeds(list)? {
                let run = format!("runs/race/seeds/ckpt/bounded-6-w128-d1-h128-s{seed}-0.001_0.01_1e-8/e00300.bin");
                let weights = State::load(Path::new(&run))?.params;
                writeln!(file, "{}", lines("natural", "whole", seed, &weights, &origin, &marks).join("\n"))?;
            }
            Ok(())
        }
        ["compare", files @ ..] => compare(files),
        ["differ", frame, first, second, files @ ..] => combine(frame, &[(1.0, first), (-1.0, second)], files),
        ["combine", frame, terms, files @ ..] => {
            let terms = terms
                .split(',')
                .map(|term| {
                    let (factor, arm) = term.split_once(':').ok_or("a term is FACTOR:ARM")?;
                    Ok((factor.parse()?, arm))
                })
                .collect::<Result<Vec<(f64, &str)>>>()?;
            combine(frame, &terms, files)
        }
        _ => Err("usage: causes sufficient train|host|check|shared|compare|differ|combine ...".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(first: &[f64], second: &[f64], error: f64) {
        assert_eq!(first.len(), second.len());
        for (first, second) in first.iter().zip(second) {
            assert!((first - second).abs() < error, "{first} {second}");
        }
    }

    /// The powers, the squared readings of the units and their copies at every frequency.
    fn numbers_of(start: &Start) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let waves = Waves::of(&start.rows);
        let (up, down) =
            (read_along(&start.up, &directions(&waves, true)), read_along(&start.down, &directions(&waves, false)));
        (waves.powers(), totals(&up), totals(&down), copies(&up, &down))
    }

    /// Weights read back as they were, and the waves read as `waves` reads them.
    #[test]
    fn a_start_is_the_weights() {
        let weights = data::initial(5, WIDTH, 1, HIDDEN);
        let start = Start::new(&weights);
        assert_eq!(start.weights(), weights);
        let (powers, up, down, _) = numbers_of(&start);
        for (place, strength) in waves::strengths(&weights, SHAPE).iter().enumerate() {
            let total: f64 = powers.iter().sum();
            assert!((strength.table - powers[place + 1] / total).abs() < 1e-9);
            let own = [up[place], up[place + FREQUENCIES], down[place]].map(f64::sqrt);
            close(&strength.roles, &own, 1e-6);
        }
    }

    #[test]
    fn powers_are_made_equal() -> Result<()> {
        let powers = Waves::of(&framed("equal", 7)?.rows).powers();
        close(&powers[1..FREQUENCIES], &[powers[1]; FREQUENCIES - 1], 1e-3);
        assert!((powers[FREQUENCIES] - powers[1] / 2.0).abs() < 1e-3);
        Ok(())
    }

    /// Turning the channels of everything changes no logit; mixing the units keeps the totals and, done to both
    /// matrices alike, the copies; signs keep every amplitude.
    #[test]
    fn each_arm_keeps_its_own() -> Result<()> {
        let whole = framed("equal", 9)?;
        let (powers, up, down, own_copies) = numbers_of(&whole);
        let logits = |start: &Start| {
            let weights: Vec<f64> = start.weights().into_iter().map(f64::from).collect();
            crate::model::logits(&weights, SHAPE, 12, 7)
        };
        close(&logits(&build("equal", "channels", 9, None)?.start), &logits(&whole), 1e-2);
        for (arm, same_copies) in
            [("mixed-together", true), ("mixed-apart", false), ("both-signs", true), ("up-signs", false)]
        {
            let numbers = numbers_of(&build("equal", arm, 9, None)?.start);
            close(&numbers.0, &powers, 1e-3);
            close(&numbers.1, &up, 1e-3);
            close(&numbers.2, &down, 1e-3);
            assert_eq!(correlation(&numbers.3, &own_copies) > 0.999, same_copies, "{arm}");
        }
        let built = build("equal", "totals-and-copies", 9, None)?;
        let numbers = numbers_of(&built.start);
        assert!(correlation(&numbers.3, &own_copies) > 0.99 && built.kept > 0.99, "{}", built.kept);
        Ok(())
    }

    /// Signs drawn apart keep the amplitudes and lose the map; another constant leaves the waves, another plane all waves but one.
    #[test]
    fn what_is_drawn_anew_is_only_that() -> Result<()> {
        let whole = framed("equal", 13)?;
        let (powers, up, down, own_copies) = numbers_of(&whole);
        let numbers = numbers_of(&build("equal", "each-signs", 13, None)?.start);
        close(&numbers.1, &up, 1e-3);
        close(&numbers.2, &down, 1e-3);
        assert!(correlation(&numbers.3, &own_copies) < 0.5);
        let waves = Waves::of(&whole.rows);
        let kept = |arm: &str| -> Result<(f64, usize)> {
            let built = build("equal", arm, 13, None)?;
            let now = Waves::of(&built.start.rows);
            close(&now.powers(), &powers, 1e-3);
            let same = |frequency: &usize| correlation(&now.cosine[*frequency], &waves.cosine[*frequency]) > 0.99;
            Ok((correlation(&now.cosine[0], &waves.cosine[0]), (1..=FREQUENCIES).filter(same).count()))
        };
        let (constant, same) = kept("other-mean")?;
        assert!(constant.abs() < 0.4 && same == FREQUENCIES, "{constant} {same}");
        let (constant, same) = kept("other-wave")?;
        assert!(constant > 0.95 && same == FREQUENCIES - 1, "{constant} {same}");
        Ok(())
    }

    /// A blend has the correlation of its name and the same law, a share of the units is kept whole, noise is of the size of
    /// another constant, and turning every sign, the table's too, changes no logit.
    #[test]
    fn scales_are_what_they_say() -> Result<()> {
        let whole = framed("equal", 15)?;
        for (arm, own) in [("blend-50", 0.5), ("blend-85", 0.85), ("blend-99", 0.99), ("negated", -1.0)] {
            let start = build("equal", arm, 15, None)?.start;
            assert_eq!(start.rows, whole.rows);
            for (now, before) in [(&start.up, &whole.up), (&start.down, &whole.down)] {
                assert!((correlation(&flat(now), &flat(before)) - own).abs() < 0.02, "{arm}");
                assert!((length(&flat(now)) / length(&flat(before)) - 1.0).abs() < 0.02, "{arm}");
            }
        }
        let start = build("equal", "units-32", 15, None)?.start;
        let same = |unit: &usize| start.up[*unit] == whole.up[*unit] && start.down[*unit] == whole.down[*unit];
        assert_eq!((0..HIDDEN).filter(same).count(), 32);
        let changed = |arm: &str| -> Result<f64> {
            let rows = build("equal", arm, 15, None)?.start.rows;
            let far = rows.iter().zip(&whole.rows).map(|(now, before)| {
                let change: Vec<f64> = now.iter().zip(before).map(|(now, before)| now - before).collect();
                dot(&change, &change) / dot(before, before)
            });
            Ok(far.sum::<f64>() / ORDER as f64)
        };
        let ratio = changed("noise")? / changed("other-mean")?;
        assert!((0.7..1.4).contains(&ratio), "{ratio}");
        let logits = |start: &Start| {
            let weights: Vec<f64> = start.weights().into_iter().map(f64::from).collect();
            crate::model::logits(&weights, SHAPE, 12, 7)
        };
        let mut negated = build("equal", "negated", 15, None)?.start;
        negated.rows.iter_mut().flatten().for_each(|value| *value = -*value);
        close(&logits(&negated), &logits(&whole), 1e-9);
        let start = build("equal", "each-coins", 15, None)?.start;
        let turned = |now: &Vectors, before: &Vectors| {
            let signs = now.iter().zip(before).map(|(now, before)| dot(now, before) / dot(before, before));
            signs.inspect(|sign| assert!((sign.abs() - 1.0).abs() < 1e-12)).filter(|&sign| sign < 0.0).count()
        };
        let counts = [turned(&start.up, &whole.up), turned(&start.down, &whole.down)];
        assert!(counts.iter().all(|count| (40..=88).contains(count)), "{counts:?}");
        let [both, turned] = ["both-signs", "both-and-channels"].map(|arm| build("equal", arm, 15, None));
        close(&logits(&both?.start), &logits(&turned?.start), 1e-2);
        Ok(())
    }

    /// A renamed wave takes its readings along, and an exchange gives a loser what the units read of the winner.
    #[test]
    fn waves_move_with_their_readings() -> Result<()> {
        let whole = framed("equal", 11)?;
        let (_, up, ..) = numbers_of(&whole);
        let built = build("equal", "labels", 11, None)?;
        let (_, moved, ..) = numbers_of(&built.start);
        let expected: Vec<f64> = built.origin[1..].iter().map(|&from| up[from - 1]).collect();
        assert!(correlation(&moved[..FREQUENCIES - 1], &expected[..FREQUENCIES - 1]) > 0.9);
        for arm in ["moved-waves", "moved-readings"] {
            let built = build("equal", arm, 11, Some(&[3, 5, 48]))?;
            assert_eq!((built.marks[3], built.marks[5], built.marks[48]), (1, 1, 0));
            assert_eq!(built.marks.iter().filter(|&&mark| mark == 2).count(), 2);
            assert!(built.kept > 0.9, "{arm} {}", built.kept);
        }
        Ok(())
    }

    #[test]
    fn turns_are_orthogonal_and_complex_ones_commute() {
        let mut random = Random(3);
        for complex in [false, true] {
            let turn = turn(&mut random, 16, complex);
            for (place, row) in read_along(&turn, &turn).iter().enumerate() {
                let unit: Vec<f64> = (0..16).map(|other| f64::from(u8::from(other == place))).collect();
                close(row, &unit, 1e-12);
            }
            let vector = vec![gaussian(&mut random, 16)];
            let first = times(&vec![quarter(&vector[0])], &turn);
            let same = first[0].iter().zip(quarter(&times(&vector, &turn)[0])).all(|(x, y)| (x - y).abs() < 1e-12);
            assert_eq!(same, complex);
        }
    }
}
