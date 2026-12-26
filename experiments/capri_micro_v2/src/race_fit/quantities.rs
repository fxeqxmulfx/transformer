//! The quantities of a wave that can be read off the weights of a network and that keep the symmetries of the race:
//! nothing changes when the units are put in another order or when `x → 1/x` conjugates every wave.

use super::*;
use std::io::Write;

/// The columns of `read` after the arm, the start, the epoch and the frequency.
pub const NAMES: [&str; 98] = [
    // What the network holds of the wave: its share of the rows' power, `Σ A B C / 8` and the drive.
    "row_power",
    "size",
    "drive",
    // Of the rows alone: `e·e` (more cosine than sine), its square (circle or line), `e* J e` squared, how few channels
    // hold the wave, the constant along the wave and along its quarter turn, the row of 0 along it, and the planes of
    // the doubled and of the mirrored wave.
    "cosine_excess",
    "ellipticity",
    "turn_square",
    "channel_peak",
    "constant_along",
    "constant_turned",
    "constant_along_square",
    "constant_turned_square",
    "zero_along",
    "doubled_plane",
    "mirrored_plane",
    // Sums over the units of powers of the amplitudes of `u`, `v`, `w`.
    "u_square",
    "v_square",
    "w_square",
    "u_fourth",
    "v_fourth",
    "w_fourth",
    "uv_square",
    "uw_square",
    "vw_square",
    "pace",
    "uvw_square",
    "participation",
    // Copies: `Re Σ u w̄` and so on, of two waves at a time, with and without conjugation.
    "copy_uw",
    "copy_vw",
    "copy_uv",
    "twist_uw",
    "twist_vw",
    "twist_uv",
    "copy_uw_side",
    "copy_vw_side",
    "copy_uv_side",
    // Copies weighted by the unit's constant input, which the square of the activation turns into copies.
    "bent_copy_uw",
    "bent_copy_vw",
    "bent_copy_uv",
    // The square of the activation sends the wave to its double: `Re Σ u² w̄₂`, `Re Σ v² w̄₂`, `Re Σ u v w̄₂`.
    "doubling_u",
    "doubling_v",
    "doubling_uv",
    // The drive of units weighted by one over the power of all that they read and write.
    "fair_drive",
    // Crowding: the power of the overlaps of the wave, or of its quarter turn, with the 46 others, over its own; the same
    // for what the units read and write of it (`crowd_uw`: the copies of this wave that come out in the others).
    "crowd_rows",
    "crowd_turned",
    "crowd_uu",
    "crowd_uv",
    "crowd_uw",
    "crowd_vu",
    "crowd_vv",
    "crowd_vw",
    "crowd_wu",
    "crowd_wv",
    "crowd_ww",
    // `Σ |u|²` over the units, weighted by the power of all that they read as `a`, as `b` and write, and so on.
    "u_in_u",
    "u_in_v",
    "u_in_w",
    "v_in_u",
    "v_in_v",
    "v_in_w",
    "w_in_u",
    "w_in_v",
    "w_in_w",
    // The real parts, which mean something because one table serves `a`, `b` and `q`: `Re Σ u²` over `Σ |u|²`, and so on;
    // and the three sums that become the drive once a unit writes against what it reads, `w = −κ u`: then
    // `Re u v̄ w̄ = −κ |u|² Re v`.
    "real_u",
    "real_v",
    "real_w",
    "real_drive_u",
    "real_drive_w",
    "real_drive_uw",
    // The square of the activation mixes three waves of the numerator: `Σ_i mean_a u_k u w` and `Σ_i mean_a u² w_k`.
    "triple_u",
    "triple_w",
    // At the start alone (0 later): the pull of the loss of the whole table on the wave, `−Re ⟨e_k, ∂L⟩` through the rows,
    // through `Up` as `a`, as `b`, and through `Down`; then the same for the first update of AdamW, `−sign ∂L`.
    "pull_rows",
    "pull_u",
    "pull_v",
    "pull_w",
    "step_rows",
    "step_u",
    "step_v",
    "step_w",
    // Through the Gram matrix `G` of the rows without their mean, by which the first pushes on `Up` and `Down` go,
    // `−G Downᵀ` and `−Upᵀ G`: `Re ⟨u, Down G e⟩`, `Re ⟨w, Upᵀ G e⟩`, `Re ⟨v, Down G J e⟩`, the powers of these three
    // changes of `u`, `w` and `v`, and what they add to the drive.
    "gram_copy_uw",
    "gram_copy_wu",
    "gram_copy_vw",
    "gram_u",
    "gram_w",
    "gram_v",
    "gram_drive_u",
    "gram_drive_v",
    "gram_drive_w",
    // The units one by one: with `d_i = u v̄ w̄`, `|Σ d_i|²`, the sum of the positive `Re d_i`, that of their squares, of
    // `Re d_i |Re d_i|`, and of `Re d_i` times the unit's own pace.
    "drive_square",
    "aligned",
    "aligned_square",
    "drive_bent",
    "drive_pace",
    // Three waves at a time: the square of the activation writes `u_i(a)²` and pushes `w` along `−(u²)_k` and `u` along
    // `−(u w)_k`, products of the other waves with `j + l = k`; what this adds to the drive, `−Re Σ u v̄ (u²)_k*` and
    // `−Re Σ (u w)_k v̄ w̄`; the powers of the two pushes; how far they go along those through `G`.
    "triad_drive_w",
    "triad_drive_u",
    "triad_w",
    "triad_u",
    "triad_gram_w",
    "triad_gram_u",
];

/// The exponents of `Re u, Im u, Re v, Im v, Re w, Im w` in every monomial of degree 1 to 4 that `x → 1/x` leaves alone:
/// the imaginary parts come an even number of times.
pub fn monomials() -> Vec<[usize; 6]> {
    let mut found = Vec::new();
    for code in 1..5usize.pow(6) {
        let exponents: [usize; 6] = std::array::from_fn(|place| code / 5usize.pow(place as u32) % 5);
        if (1..=4).contains(&exponents.iter().sum::<usize>()) && (exponents[1] + exponents[3] + exponents[5]) % 2 == 0 {
            found.push(exponents);
        }
    }
    found.sort_by_key(|exponents| exponents.iter().sum::<usize>());
    found
}

/// `sum_` and the exponents: the column of a monomial summed over the units.
pub fn monomial_name(exponents: &[usize; 6]) -> String {
    let parts = ["ur", "ui", "vr", "vi", "wr", "wi"].iter().zip(exponents).filter(|(_, exponent)| **exponent > 0);
    format!("sum_{}", parts.map(|(part, exponent)| format!("{part}{exponent}")).collect::<Vec<_>>().join("_"))
}

/// The epochs at which the sums of monomials are written; elsewhere they are 0.
const SUMMED: [usize; 3] = [0, 3, 8];

fn times(first: Complex, second: Complex) -> Complex {
    (first.0 * second.0 - first.1 * second.1, first.0 * second.1 + first.1 * second.0)
}

/// `first` times the conjugate of `second`.
fn against(first: Complex, second: Complex) -> Complex {
    times(first, (second.0, -second.1))
}

fn total(values: impl Iterator<Item = Complex>) -> Complex {
    values.fold((0.0, 0.0), |sum, value| (sum.0 + value.0, sum.1 + value.1))
}

fn square(value: Complex) -> f64 {
    value.0 * value.0 + value.1 * value.1
}

/// The waves of the rows and of what the units read and write.
pub struct Waves {
    /// `e_k` for `k = 0..=48`, of 128 channels.
    rows: Vec<Vec<Complex>>,
    /// The normalized row of 0.
    zero: Vec<f64>,
    /// `u`, `v` and `w` at `k = 0..=48`, of 128 units.
    roles: [Vec<Vec<Complex>>; 3],
    /// `Σ_i u_i(t)² w_i`'s two factors on the wave: the waves of `u_i u_i` and of `u_i w_i` over the logarithms.
    squares: [Vec<Vec<Complex>>; 2],
    /// The changes `Down G e`, `Down G J e` and `Upᵀ G e` of `u`, `v` and `w`, but for a common factor.
    pushed: [Vec<Vec<Complex>>; 3],
    /// The columns from `pull_rows` to `step_w`, by frequency.
    pulls: Option<Vec<[f64; 8]>>,
}

/// `(J r)_c`: the pairs `(x, y)` of channels become `(−y, x)`.
fn turned(wave: &[Complex]) -> Vec<Complex> {
    wave.chunks_exact(2).flat_map(|pair| [(-pair[1].0, -pair[1].1), pair[0]]).collect()
}

impl Waves {
    pub fn of(weights: &[f32]) -> Self {
        let shape = shape();
        let row = |number: usize| {
            let row: Vec<f64> = weights[number * WIDTH..][..WIDTH].iter().map(|&value| f64::from(value)).collect();
            crate::model::rms_norm(&row)
        };
        let ordered: Vec<f64> = numbers_by_logarithm().into_iter().flat_map(row).collect();
        let rows = amplitudes(&ordered, WIDTH);
        let (up, down) = (&weights[shape.up(0)..shape.down(0)], &weights[shape.down(0)..]);
        let read = |wave: &[Complex]| {
            let mut out = vec![(0.0, 0.0); HIDDEN];
            for (value, line) in wave.iter().zip(up.chunks_exact(HIDDEN)) {
                for (sum, &weight) in out.iter_mut().zip(line) {
                    sum.0 += value.0 * f64::from(weight);
                    sum.1 += value.1 * f64::from(weight);
                }
            }
            out
        };
        let write = |wave: &[Complex]| {
            down.chunks_exact(WIDTH)
                .map(|line| {
                    total(wave.iter().zip(line).map(|(value, &weight)| {
                        let weight = f64::from(weight);
                        (value.0 * weight, value.1 * weight)
                    }))
                })
                .collect()
        };
        let roles = [
            rows.iter().map(|wave| read(wave)).collect(),
            rows.iter().map(|wave| read(&turned(wave))).collect(),
            rows.iter().map(|wave| write(wave)).collect(),
        ];
        let signals = |waves: &[Vec<Complex>]| -> Vec<f64> {
            let circle = circle();
            (0..ORDER)
                .flat_map(|time| {
                    let mut sums = vec![0.0; HIDDEN];
                    for (frequency, wave) in waves.iter().enumerate() {
                        let (cosine, sine) = circle[frequency * time % ORDER];
                        for (sum, value) in sums.iter_mut().zip(wave) {
                            *sum += value.0 * cosine - value.1 * sine;
                        }
                    }
                    sums
                })
                .collect()
        };
        let roles: [Vec<Vec<Complex>>; 3] = roles;
        let (reads, writes) = (signals(&roles[0]), signals(&roles[2]));
        let mixed = |other: &[f64]| {
            amplitudes(&reads.iter().zip(other).map(|(first, second)| first * second).collect::<Vec<_>>(), HIDDEN)
        };
        let squares = [mixed(&reads), mixed(&writes)];
        let centred = |values: &[f64], columns: usize| -> Vec<f64> {
            let mut mean = vec![0.0; columns];
            for line in values.chunks_exact(columns) {
                mean.iter_mut().zip(line).for_each(|(mean, value)| *mean += value / ORDER as f64);
            }
            values
                .chunks_exact(columns)
                .flat_map(|line| line.iter().zip(&mean).map(|(value, mean)| value - mean))
                .collect()
        };
        let flat = centred(&ordered, WIDTH);
        let through_gram = |wave: &[Complex], signal: &[f64]| {
            let mut out = vec![(0.0, 0.0); HIDDEN];
            for (row, signal) in flat.chunks_exact(WIDTH).zip(signal.chunks_exact(HIDDEN)) {
                let along = total(row.iter().zip(wave).map(|(row, value)| (row * value.0, row * value.1)));
                for (sum, value) in out.iter_mut().zip(signal) {
                    sum.0 += along.0 * value / ORDER as f64;
                    sum.1 += along.1 * value / ORDER as f64;
                }
            }
            out
        };
        let (flat_reads, flat_writes) = (centred(&reads, HIDDEN), centred(&writes, HIDDEN));
        let pushed = [
            rows.iter().map(|wave| through_gram(wave, &flat_writes)).collect(),
            rows.iter().map(|wave| through_gram(&turned(wave), &flat_writes)).collect(),
            rows.iter().map(|wave| through_gram(wave, &flat_reads)).collect(),
        ];
        Self { rows, zero: row(0), roles, squares, pushed, pulls: None }
    }

    /// `e_k`, and `u` at `k` over the units.
    pub fn row(&self, frequency: usize) -> &[Complex] {
        &self.rows[frequency]
    }

    pub fn read_as_first(&self, frequency: usize) -> &[Complex] {
        &self.roles[0][frequency]
    }

    fn triples(&self, frequency: usize) -> [f64; 2] {
        let along = |own: &[Complex], other: &[Complex]| {
            total(own.iter().zip(other).map(|(&own, &other)| against(own, other))).0
        };
        [
            along(&self.roles[0][frequency], &self.squares[1][frequency]),
            along(&self.roles[2][frequency], &self.squares[0][frequency]),
        ]
    }

    /// Adds the pull of the loss of the whole table on every wave.
    pub fn with_pulls(mut self, weights: &[f32]) -> Self {
        let shape = shape();
        let split = Split::new(1);
        let cells: Vec<Row> = split.train.into_iter().chain(split.heldout).collect();
        let slope = Host::new(shape, weights.to_vec()).gradient(&cells);
        let sign: Vec<f32> = slope.iter().map(|value| value.signum()).collect();
        let numbers = numbers_by_logarithm();
        let by_change = |change: &[f32]| -> Vec<[f64; 4]> {
            // The change of the normalized rows; what is along a row is lost to its norm, and the pull on the raw row is
            // already across it for the gradient but not for its signs.
            let rows: Vec<f64> = numbers
                .iter()
                .flat_map(|&number| {
                    let raw: Vec<f64> =
                        weights[number * WIDTH..][..WIDTH].iter().map(|&value| f64::from(value)).collect();
                    let scale = (raw.iter().map(|value| value * value).sum::<f64>() / WIDTH as f64).sqrt();
                    let turn: Vec<f64> =
                        change[number * WIDTH..][..WIDTH].iter().map(|&value| f64::from(value) / scale).collect();
                    let along = raw.iter().zip(&turn).map(|(raw, turn)| raw * turn).sum::<f64>()
                        / (WIDTH as f64 * scale * scale);
                    raw.iter().zip(turn).map(|(raw, turn)| turn - along * raw).collect::<Vec<_>>()
                })
                .collect();
            let moved = amplitudes(&rows, WIDTH);
            let (up, down) = (&change[shape.up(0)..shape.down(0)], &change[shape.down(0)..]);
            let through = |wave: &[Complex], own: &[Complex], writes: bool| {
                (0..HIDDEN)
                    .map(|unit| {
                        let moved = total(wave.iter().enumerate().map(|(channel, value)| {
                            let place = if writes { unit * WIDTH + channel } else { channel * HIDDEN + unit };
                            let weight = f64::from(if writes { down[place] } else { up[place] });
                            (value.0 * weight, value.1 * weight)
                        }));
                        against(moved, own[unit]).0
                    })
                    .sum::<f64>()
            };
            (0..=FREQUENCIES)
                .map(|frequency| {
                    let wave = &self.rows[frequency];
                    let own = total(moved[frequency].iter().zip(wave).map(|(&moved, &wave)| against(moved, wave))).0;
                    let turned = turned(wave);
                    [
                        -own,
                        -through(wave, &self.roles[0][frequency], false),
                        -through(&turned, &self.roles[1][frequency], false),
                        -through(wave, &self.roles[2][frequency], true),
                    ]
                })
                .collect()
        };
        let pulls = by_change(&slope)
            .into_iter()
            .zip(by_change(&sign))
            .map(|(pull, step)| std::array::from_fn(|place| if place < 4 { pull[place] } else { step[place - 4] }));
        self.pulls = Some(pulls.collect());
        self
    }

    /// The wave `frequency` of `waves`, folded back into `0..=48` by conjugation.
    fn folded(waves: &[Vec<Complex>], frequency: usize) -> Vec<Complex> {
        let frequency = frequency % ORDER;
        if frequency <= FREQUENCIES {
            return waves[frequency].clone();
        }
        waves[ORDER - frequency].iter().map(|value| (value.0, -value.1)).collect()
    }

    /// The power of the two parts of `first` in the plane of `second`, both of length one.
    fn shared_plane(first: &[Complex], second: &[Complex]) -> f64 {
        let along = total(first.iter().zip(second).map(|(&first, &second)| against(first, second)));
        let across = total(first.iter().zip(second).map(|(&first, &second)| times(first, second)));
        (square(along) + square(across)) / (power(first) * power(second))
    }

    /// Every monomial of low degree in the readings of a unit, summed over the units.
    pub fn sums(&self, frequency: usize, monomials: &[[usize; 6]]) -> Vec<f64> {
        let mut out = vec![0.0; monomials.len()];
        for unit in 0..HIDDEN {
            let [u, v, w] = [0, 1, 2].map(|role| self.roles[role][frequency][unit]);
            let powers =
                [u.0, u.1, v.0, v.1, w.0, w.1].map(|value| [1.0, value, value.powi(2), value.powi(3), value.powi(4)]);
            for (sum, exponents) in out.iter_mut().zip(monomials) {
                *sum += powers.iter().zip(exponents).map(|(powers, &exponent)| powers[exponent]).product::<f64>();
            }
        }
        out
    }

    /// The columns `NAMES` of one frequency.
    pub fn quantities(&self, frequency: usize) -> Vec<f64> {
        let wave = &self.rows[frequency];
        let length = power(wave);
        let own = total(wave.iter().map(|&value| times(value, value)));
        let turn = total(turned(wave).iter().zip(wave).map(|(&turned, &value)| against(turned, value)));
        let along = |row: &[Complex], wave: &[Complex]| {
            total(row.iter().zip(wave).map(|(row, value)| (row.0 * value.0, row.0 * value.1)))
        };
        let constant = &self.rows[0];
        let (straight, across) = (along(constant, wave), along(constant, &turned(wave)));
        let zero: Vec<Complex> = self.zero.iter().map(|&value| (value, 0.0)).collect();
        let [u, v, w] = [0, 1, 2].map(|role| &self.roles[role][frequency]);
        let [u_rest, v_rest, _] = [0, 1, 2].map(|role| &self.roles[role][0]);
        let w_rest = &self.roles[2][0];
        let double = Self::folded(&self.roles[2], 2 * frequency);
        let units = 0..HIDDEN;
        let sum = |value: &dyn Fn(usize) -> f64| units.clone().map(value).sum::<f64>();
        let size = |unit: usize| (square(u[unit]) * square(v[unit]) * square(w[unit])).sqrt() / 8.0;
        let drive = |unit: usize| against(u[unit], times(v[unit], w[unit])).0 / 8.0;
        let sizes = sum(&size);
        let copy = |first: &[Complex], second: &[Complex]| {
            total(first.iter().zip(second).map(|(&first, &second)| against(first, second)))
        };
        let twist = |first: &[Complex], second: &[Complex]| {
            total(first.iter().zip(second).map(|(&first, &second)| times(first, second)))
        };
        let bent = |unit: usize| u_rest[unit].0 + v_rest[unit].0;
        let content =
            |role: usize, unit: usize| self.roles[role][1..].iter().map(|wave| square(wave[unit])).sum::<f64>();
        let pairs = [
            sum(&|unit| square(u[unit]) * square(v[unit])),
            sum(&|unit| square(u[unit]) * square(w[unit])),
            sum(&|unit| square(v[unit]) * square(w[unit])),
        ];
        let crowd = |own: &[Complex], waves: &[Vec<Complex>]| {
            let power_of = |other: usize| {
                let other = &waves[other];
                square(copy(own, other)) + square(twist(own, other))
            };
            (1..FREQUENCIES).filter(|&other| other != frequency).map(power_of).sum::<f64>() / power(own)
        };
        let mut values = vec![
            length,
            sizes,
            sum(&drive),
            own.0 / length,
            square(own) / (length * length),
            turn.1 * turn.1 / (length * length),
            wave.iter().map(|&value| square(value).powi(2)).sum::<f64>() / (length * length),
            straight.0,
            across.0,
            square(straight),
            square(across),
            along(&zero, wave).0,
            Self::shared_plane(wave, &Self::folded(&self.rows, 2 * frequency)),
            Self::shared_plane(wave, &Self::folded(&self.rows, FREQUENCIES + ORDER - frequency)),
            power(u),
            power(v),
            power(w),
            sum(&|unit| square(u[unit]).powi(2)),
            sum(&|unit| square(v[unit]).powi(2)),
            sum(&|unit| square(w[unit]).powi(2)),
            pairs[0],
            pairs[1],
            pairs[2],
            pairs.iter().sum(),
            sum(&|unit| size(unit).powi(2)),
            sizes * sizes / sum(&|unit| size(unit).powi(2)),
            copy(u, w).0,
            copy(v, w).0,
            copy(u, v).0,
            twist(u, w).0,
            twist(v, w).0,
            twist(u, v).0,
            copy(u, w).1.powi(2),
            copy(v, w).1.powi(2),
            copy(u, v).1.powi(2),
            sum(&|unit| bent(unit) * against(u[unit], w[unit]).0),
            sum(&|unit| bent(unit) * against(v[unit], w[unit]).0),
            sum(&|unit| w_rest[unit].0 * against(u[unit], v[unit]).0),
            sum(&|unit| against(times(u[unit], u[unit]), double[unit]).0),
            sum(&|unit| against(times(v[unit], v[unit]), double[unit]).0),
            sum(&|unit| against(times(u[unit], v[unit]), double[unit]).0),
            sum(&|unit| drive(unit) / (content(0, unit) + content(1, unit)) / content(2, unit)),
        ];
        values.extend([crowd(wave, &self.rows), crowd(&turned(wave), &self.rows)]);
        for own in 0..3 {
            values.extend((0..3).map(|other| crowd(&self.roles[own][frequency], &self.roles[other])));
        }
        for own in 0..3 {
            let own = &self.roles[own][frequency];
            values.extend((0..3).map(|other| sum(&|unit| square(own[unit]) * content(other, unit))));
        }
        let real = |waves: &[Complex]| twist(waves, waves).0 / power(waves);
        values.extend([real(u), real(v), real(w)]);
        values.extend([
            sum(&|unit| square(u[unit]) * v[unit].0),
            sum(&|unit| square(w[unit]) * v[unit].0),
            sum(&|unit| against(u[unit], w[unit]).0 * v[unit].0),
        ]);
        values.extend(self.triples(frequency));
        values.extend(self.pulls.as_ref().map_or([0.0; 8], |pulls| pulls[frequency]));
        let [u_push, v_push, w_push] = [0, 1, 2].map(|role| &self.pushed[role][frequency]);
        values.extend([copy(u, u_push).0, copy(w, w_push).0, copy(v, v_push).0]);
        values.extend([power(u_push), power(w_push), power(v_push)]);
        let product = |unit: usize| against(u[unit], times(v[unit], w[unit]));
        values.extend([
            sum(&|unit| against(u_push[unit], times(v[unit], w[unit])).0),
            sum(&|unit| against(u[unit], times(v_push[unit], w[unit])).0),
            sum(&|unit| against(u[unit], times(v[unit], w_push[unit])).0),
        ]);
        let (uu, uw) = (&self.squares[0][frequency], &self.squares[1][frequency]);
        let triads = [
            -sum(&|unit| against(u[unit], times(v[unit], uu[unit])).0),
            -sum(&|unit| against(uw[unit], times(v[unit], w[unit])).0),
            power(uu),
            power(uw),
            copy(uu, w_push).0,
            copy(uw, u_push).0,
        ];
        let pace = |unit: usize| {
            let [u, v, w] = [u, v, w].map(|role| square(role[unit]));
            u * v + u * w + v * w
        };
        values.extend([
            square(total(units.clone().map(product))),
            sum(&|unit| product(unit).0.max(0.0)),
            sum(&|unit| product(unit).0.max(0.0).powi(2)),
            sum(&|unit| product(unit).0 * product(unit).0.abs()),
            sum(&|unit| product(unit).0 * pace(unit)),
        ]);
        values.extend(triads);
        assert_eq!(values.len(), NAMES.len());
        values
    }
}

/// `fit read DIR OUT.csv FROM COUNT`: the quantities of the 48 waves in every checkpoint there is of the starts.
pub fn read(directory: &Path, out: &Path, seeds: std::ops::Range<u32>) -> Result<()> {
    let mut jobs = Vec::new();
    for seed in seeds {
        for arm in ARMS {
            let start = match arm {
                Arm::First => seed > 2000,
                Arm::Natural => arm.file(directory, seed, 0).exists(),
                _ => false,
            };
            let saved = SAVED.into_iter().chain([300]);
            let there = saved.filter(|&epoch| arm.file(directory, seed, epoch).exists());
            jobs.extend(start.then_some(0).into_iter().chain(there).map(|epoch| (seed, arm, epoch)));
        }
    }
    let one = |&(seed, arm, epoch): &(u32, Arm, usize)| -> Result<String> {
        let weights = weights_at(directory, arm, seed, epoch)?;
        let waves = Waves::of(&weights);
        let monomials = monomials();
        let waves = if epoch == 0 { waves.with_pulls(&weights) } else { waves };
        let mut text = String::new();
        for frequency in 1..=FREQUENCIES {
            let mut values: Vec<String> =
                waves.quantities(frequency).iter().map(|value| format!("{value:.4e}")).collect();
            if SUMMED.contains(&epoch) {
                values.extend(waves.sums(frequency, &monomials).iter().map(|value| format!("{value:.4e}")));
            } else {
                values.resize(NAMES.len() + monomials.len(), "0".into());
            }
            text += &format!("{},{seed},{epoch},{frequency},{}\n", arm.name(), values.join(","));
        }
        Ok(text)
    };
    let mut output = std::io::BufWriter::new(std::fs::File::create(out)?);
    let sums: Vec<String> = monomials().iter().map(monomial_name).collect();
    writeln!(output, "arm,start,epoch,frequency,{},{}", NAMES.join(","), sums.join(","))?;
    for jobs in jobs.chunks(3) {
        let blocks: Vec<Result<String>> = std::thread::scope(|scope| {
            let workers: Vec<_> = jobs.iter().map(|job| scope.spawn(move || one(job))).collect();
            workers.into_iter().map(|worker| worker.join().expect("a worker reads its file")).collect()
        });
        for block in blocks {
            output.write_all(block?.as_bytes())?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(first: f64, second: f64) -> bool {
        (first - second).abs() <= 1e-6 * first.abs().max(second.abs()).max(1e-3)
    }

    /// The drive, the size and the roles are those of `waves.rs`.
    #[test]
    fn the_drive_is_that_of_the_first_round() {
        let weights = data::initial(3, WIDTH, 1, HIDDEN);
        let (waves, expected) = (Waves::of(&weights), crate::waves::strengths(&weights, shape()));
        for frequency in [1, 20, 47] {
            let (values, expected) = (waves.quantities(frequency), expected[frequency - 1]);
            assert!(close(values[1], expected.size) && close(values[2], expected.drive), "{frequency}");
            assert!(close(values[14], expected.roles[0].powi(2)) && close(values[16], expected.roles[2].powi(2)));
        }
    }

    /// The pulls are half the rates at which the powers grow down the gradient, one matrix moved at a time.
    #[test]
    fn the_pulls_are_the_first_growth_of_the_powers() {
        let weights = data::initial(6, WIDTH, 1, HIDDEN);
        let split = Split::new(1);
        let cells: Vec<Row> = split.train.into_iter().chain(split.heldout).collect();
        let slope = Host::new(shape(), weights.clone()).gradient(&cells);
        let before = Waves::of(&weights).with_pulls(&weights);
        let place = |name: &str| NAMES.iter().position(|known| *known == name).expect("a column");
        let shape = shape();
        for (part, power, pull) in [
            (0..shape.up(0), "row_power", "pull_rows"),
            (shape.up(0)..shape.down(0), "u_square", "pull_u"),
            (shape.up(0)..shape.down(0), "v_square", "pull_v"),
            (shape.down(0)..shape.parameters(), "w_square", "pull_w"),
        ] {
            let rate = 1e-4;
            let moved = |sign: f32| {
                let mut moved = weights.clone();
                part.clone().for_each(|place| moved[place] -= sign * rate * slope[place]);
                Waves::of(&moved)
            };
            let (plus, minus) = (moved(1.0), moved(-1.0));
            for frequency in [2, 31] {
                let [plus, minus] = [&plus, &minus].map(|waves| waves.quantities(frequency)[place(power)]);
                let (growth, expected) =
                    ((plus - minus) / (4.0 * f64::from(rate)), before.quantities(frequency)[place(pull)]);
                assert!(
                    (growth - expected).abs() < 0.02 * expected.abs().max(1.0),
                    "{pull} {frequency}: {growth} {expected}"
                );
            }
        }
    }

    /// The pushes are those of the Gram matrix of the rows less their mean, written out.
    #[test]
    fn the_pushes_go_through_the_gram_matrix() {
        let weights = data::initial(5, WIDTH, 1, HIDDEN);
        let (waves, shape) = (Waves::of(&weights), shape());
        let rows: Vec<Vec<f64>> = numbers_by_logarithm()
            .iter()
            .map(|&number| {
                crate::model::rms_norm(
                    &weights[number * WIDTH..][..WIDTH].iter().map(|&value| f64::from(value)).collect::<Vec<_>>(),
                )
            })
            .collect();
        let mean: Vec<f64> =
            (0..WIDTH).map(|place| rows.iter().map(|row| row[place]).sum::<f64>() / ORDER as f64).collect();
        let gram = |first: usize, second: usize| {
            rows.iter().map(|row| (row[first] - mean[first]) * (row[second] - mean[second])).sum::<f64>() / ORDER as f64
        };
        let (wave, unit) = (&waves.rows[11], 3);
        let image: Vec<Complex> = (0..WIDTH)
            .map(|first| {
                total(
                    (0..WIDTH)
                        .map(|second| (gram(first, second) * wave[second].0, gram(first, second) * wave[second].1)),
                )
            })
            .collect();
        let through =
            |weight: &dyn Fn(usize) -> f32| {
                total((0..WIDTH).map(|place| {
                    (f64::from(weight(place)) * image[place].0, f64::from(weight(place)) * image[place].1)
                }))
            };
        let write = through(&|place| weights[shape.down(0) + unit * WIDTH + place]);
        let read = through(&|place| weights[shape.up(0) + place * HIDDEN + unit]);
        for (found, expected) in [(waves.pushed[0][11][unit], write), (waves.pushed[2][11][unit], read)] {
            assert!(close(found.0, expected.0) && close(found.1, expected.1), "{found:?} {expected:?}");
        }
    }

    /// `x → x^m` moves the quantities from the frequency `mk` to `k`; `x → 1/x` changes nothing.
    #[test]
    fn a_power_map_moves_the_quantities() {
        let weights = data::initial(4, WIDTH, 1, HIDDEN);
        let numbers = numbers_by_logarithm();
        let before = Waves::of(&weights);
        for exponent in [5, ORDER - 1] {
            let mut moved = weights.clone();
            for (time, &number) in numbers.iter().enumerate() {
                let from = numbers[exponent * time % ORDER];
                moved[number * WIDTH..][..WIDTH].copy_from_slice(&weights[from * WIDTH..][..WIDTH]);
            }
            let after = Waves::of(&moved);
            for frequency in [1, 7, 30] {
                // The new row at t is the old one at 5t: the old wave k is the new wave 5k.
                let target = exponent * frequency % ORDER;
                let target = target.min(ORDER - target);
                let (first, second) = (before.quantities(frequency), after.quantities(target));
                for ((first, second), name) in first.iter().zip(&second).zip(NAMES) {
                    assert!(close(*first, *second), "{name} {frequency}: {first} {second}");
                }
                if exponent == ORDER - 1 {
                    let monomials = monomials();
                    let (first, second) = (before.sums(frequency, &monomials), after.sums(target, &monomials));
                    assert!(first.iter().zip(&second).all(|(first, second)| close(*first, *second)));
                    let square =
                        monomials.iter().map(monomial_name).position(|name| name == "sum_ur2").expect("a square");
                    let expected = before.roles[0][frequency].iter().map(|value| value.0 * value.0).sum::<f64>();
                    assert!(close(first[square], expected));
                }
            }
        }
    }
}
