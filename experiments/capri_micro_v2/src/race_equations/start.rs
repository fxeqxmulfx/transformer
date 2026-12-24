//! What the first weights hold about the race: the first pace of every drive by layer, starts in which one
//! part of it is changed by hand, and how well two trainings of a start agree.
//!
//! The wave of 48 has half the degrees of freedom of the others and wins in half of all networks; it is left out of every
//! number here.

use super::*;
use crate::data::Random;
use std::collections::BTreeMap;

const KNOWN: usize = WAVES - 1;

/// `C_k = Re Σ_i û conj(ŵ)`: how far the units copy a wave of the dividend into its own answer. Through the odd half of
/// `f` it raises the logit of `a`, which the first gradient pushes down (`waves/prediction.md`).
fn copies(waves: &Waves) -> Vec<f64> {
    let mut out = vec![0.0; WAVES];
    let [reading, _, writing] = &waves.amplitudes;
    for part in 0..2 {
        for (place, (one, two)) in reading[part].iter().zip(&writing[part]).enumerate() {
            out[place % WAVES] += one * two;
        }
    }
    out
}

/// One line of `equations first`: what the equations read of a frequency at the start.
#[derive(Clone, Copy, Debug, Default)]
struct First {
    share: f64,
    drive: f64,
    copy: f64,
    /// `|∇S_k|²` in the table, `Up` and `Down`.
    squares: [f64; 3],
}

impl First {
    fn pace(&self, roots: [f64; 3]) -> f64 {
        self.squares.iter().zip(roots).map(|(square, root)| square * root).sum()
    }
}

pub const FIRST_HEADER: &str = "run,frequency,share,drive,copy,square_table,square_up,square_down";

fn firsts(weights: &Weights) -> Vec<First> {
    let clock = Clock::new();
    let waves = Waves::of(weights, &clock);
    let (shares, copies) = (waves.shares(weights.width), copies(&waves));
    (0..WAVES)
        .map(|place| {
            let mut alone = vec![0.0; WAVES];
            alone[place] = 1.0;
            let slope = waves.gradient(weights, &alone, &clock);
            let squares = slope.parts().map(|part| product(part, part));
            First { share: shares[place], drive: waves.drives[place], copy: copies[place], squares }
        })
        .collect()
}

pub(super) fn first_rows(run: &str, state: &State, shape: Shape) -> Vec<String> {
    let line = |(place, first): (usize, First)| {
        let First { share, drive, copy, squares: [table, up, down] } = first;
        format!("{run},{},{share:.8e},{drive:.6e},{copy:.6e},{table:.6e},{up:.6e},{down:.6e}", place + 1)
    };
    firsts(&Weights::of(&state.params, shape)).into_iter().enumerate().map(line).collect()
}

/// By seed.
fn read_firsts(file: &str) -> crate::Result<BTreeMap<u32, Vec<First>>> {
    let mut out: BTreeMap<u32, Vec<First>> = BTreeMap::new();
    for line in std::fs::read_to_string(file)?.lines().skip(1) {
        let (run, rest) = line.split_once(',').ok_or("run,...")?;
        let values: Vec<f64> = rest.split(',').map(str::parse).collect::<Result<_, _>>()?;
        let [_, share, drive, copy, table, up, down] = values[..] else {
            return Err("a line of `equations first`".into());
        };
        let first = First { share, drive, copy, squares: [table, up, down] };
        out.entry(seed_of(run).ok_or("a seed")?).or_default().push(first);
    }
    Ok(out)
}

/// Solves `matrix · x = right` by elimination with row exchanges; `matrix` by rows.
fn solve(mut matrix: Vec<Vec<f64>>, mut right: Vec<f64>) -> Vec<f64> {
    let count = right.len();
    for column in 0..count {
        let pivot =
            (column..count).max_by(|&one, &two| matrix[one][column].abs().total_cmp(&matrix[two][column].abs()));
        let pivot = pivot.expect("a row is left");
        matrix.swap(column, pivot);
        right.swap(column, pivot);
        let row = matrix[column].clone();
        for below in column + 1..count {
            let factor = matrix[below][column] / row[column];
            add(&mut matrix[below], -factor, &row);
            right[below] -= factor * right[column];
        }
    }
    for column in (0..count).rev() {
        let known = product(&matrix[column][column + 1..], &right[column + 1..]);
        right[column] = (right[column] - known) / matrix[column][column];
    }
    right
}

fn greatest_miss(shares: &[f64], wanted: &[f64]) -> f64 {
    shares.iter().zip(wanted).map(|(share, wanted)| (share / wanted - 1.0).abs()).fold(0.0, f64::max)
}

/// Scales the waves of the raw table, and the constant row under them, until the normalized rows have the powers `wanted`; the
/// constant takes what they leave. (Without it a common factor of all waves would die out by the constant's share only, 1% a step.)
pub(super) fn set_powers(weights: &mut Weights, wanted: &[f64], clock: &Clock) {
    let width = weights.width;
    for _ in 0..100 {
        let shares = Waves::of(weights, clock).shares(width);
        if greatest_miss(&shares, wanted) < 1e-9 {
            break;
        }
        let waves = waves_of(&weights.table, width, clock);
        let mut constant = vec![0.0; width];
        clock
            .numbers
            .iter()
            .for_each(|&number| add(&mut constant, 1.0 / ORDER as f64, &weights.table[number * width..][..width]));
        let left = |powers: &[f64]| 1.0 - powers.iter().sum::<f64>();
        let growth = (left(wanted) / left(&shares)).sqrt() - 1.0;
        for (time, &number) in clock.numbers.iter().enumerate() {
            let row = &mut weights.table[number * width..][..width];
            add(row, growth, &constant);
            for place in 0..WAVES {
                let factor = (wanted[place] / shares[place]).sqrt() - 1.0;
                let at = time * WAVES + place;
                add(row, factor * clock.circle[0][at], &waves[0][place * width..][..width]);
                add(row, -factor * clock.circle[1][at], &waves[1][place * width..][..width]);
            }
        }
    }
}

/// Moves `Down` as little as possible so that the copies become `wanted`: they are linear in it.
fn set_copies(weights: &mut Weights, wanted: &[f64], clock: &Clock) {
    let width = weights.width;
    let waves = Waves::of(weights, clock);
    let reading = &waves.amplitudes[0];
    let slopes: Vec<Vec<f64>> = (0..WAVES)
        .map(|place| {
            let mut slope = vec![0.0; weights.down.len()];
            for (unit, row) in slope.chunks_mut(width).enumerate() {
                for part in 0..2 {
                    add(row, reading[part][unit * WAVES + place], &waves.waves[part][place * width..][..width]);
                }
            }
            slope
        })
        .collect();
    let matrix = slopes.iter().map(|one| slopes.iter().map(|two| product(one, two)).collect()).collect();
    let missing = wanted.iter().zip(copies(&waves)).map(|(wanted, copy)| wanted - copy).collect();
    for (factor, slope) in solve(matrix, missing).into_iter().zip(&slopes) {
        add(&mut weights.down, factor, slope);
    }
}

/// The start `weights` changed by hand: the 47 row powers made `equal`, or `shuffled` among the frequencies; or made
/// equal and the 47 copies shuffled (`copies`).
fn changed(weights: &Weights, kind: &str, seed: u32) -> crate::Result<Weights> {
    let clock = Clock::new();
    let mut out = weights.clone();
    let mut random = Random(u64::from(seed) ^ 0x7374617274);
    let mut powers = Waves::of(weights, &clock).shares(weights.width);
    match kind {
        "shuffled" => random.shuffle(&mut powers[..KNOWN]),
        "equal" | "copies" => {
            let mean = powers[..KNOWN].iter().sum::<f64>() / KNOWN as f64;
            powers[..KNOWN].fill(mean);
        }
        _ => return Err("a start is equal, shuffled or copies".into()),
    }
    set_powers(&mut out, &powers, &clock);
    if kind == "copies" {
        let mut wanted = copies(&Waves::of(&out, &clock));
        random.shuffle(&mut wanted[..KNOWN]);
        set_copies(&mut out, &wanted, &clock);
    }
    Ok(out)
}

/// Writes the changed start of a checkpoint to `OUT/KIND-sSEED/e00000.bin`, with fresh moments; the line says how far the table
/// and `Down` moved, over their size, and the correlation of the new powers and copies with the old.
pub(super) fn write_start(run: &str, state: &State, shape: Shape, kind: &str, out: &str) -> crate::Result<String> {
    let seed = seed_of(run).ok_or("a seed")?;
    let old = Weights::of(&state.params, shape);
    let new = changed(&old, kind, seed)?;
    save_fresh(&new, &format!("{out}/{kind}-s{seed}"), 0)?;
    let moved = |old: &[f64], new: &[f64]| {
        (old.iter().zip(new).map(|(old, new)| (old - new).powi(2)).sum::<f64>() / product(old, old)).sqrt()
    };
    let clock = Clock::new();
    let (before, after) = (Waves::of(&old, &clock), Waves::of(&new, &clock));
    let relate = |old: Vec<f64>, new: Vec<f64>| rank_correlation(&old[..KNOWN], &new[..KNOWN]);
    Ok(format!(
        "{seed},{kind},{:.4},{:.4},{:.3},{:.3},{:.3}",
        moved(&old.table, &new.table),
        moved(&old.down, &new.down),
        relate(before.shares(shape.width), after.shares(shape.width)),
        relate(copies(&before), copies(&after)),
        relate(before.drives, after.drives)
    ))
}

pub const START_HEADER: &str = "seed,kind,table_moved,down_moved,rank_powers,rank_copies,rank_drives";

/// Saves weights as the start of a run: no step made, no moments.
pub(super) fn save_fresh(weights: &Weights, directory: &str, epoch: usize) -> crate::Result<()> {
    let params = weights.params();
    let empty = vec![0.0; params.len()];
    std::fs::create_dir_all(directory)?;
    let state = State { params, moments: empty.clone(), variances: empty, maxima: Vec::new(), step: 0 };
    state.save(&std::path::Path::new(directory).join(format!("e{epoch:05}.bin")))
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// `mean ± standard error; median [least, greatest]`.
pub(super) fn spread(mut values: Vec<f64>) -> String {
    let (middle, count) = (mean(&values), values.len() as f64);
    let error = (values.iter().map(|value| (value - middle).powi(2)).sum::<f64>() / (count - 1.0) / count).sqrt();
    values.sort_by(f64::total_cmp);
    format!(
        "{middle:.3} ± {error:.3}; {:.3} [{:.3}, {:.3}]",
        values[values.len() / 2],
        values[0],
        values[values.len() - 1]
    )
}

/// The slope of the least squares of `target` on `columns` and a constant, and the part of the variance they explain.
pub(super) fn plane(columns: &[Vec<f64>], target: &[f64]) -> (Vec<f64>, f64) {
    let centered = |values: &[f64]| -> Vec<f64> {
        let middle = mean(values);
        values.iter().map(|value| value - middle).collect()
    };
    let columns: Vec<Vec<f64>> = columns.iter().map(|column| centered(column)).collect();
    let target = centered(target);
    let matrix = columns.iter().map(|one| columns.iter().map(|two| product(one, two)).collect()).collect();
    let right: Vec<f64> = columns.iter().map(|column| product(column, &target)).collect();
    let slopes = solve(matrix, right.clone());
    let explained = product(&slopes, &right) / product(&target, &target);
    (slopes, explained)
}

/// Prints, over the networks of `equations first`, how the first pace `Σ_layer root · |∇S_k|²` is shared among the layers
/// and with what power of the row power each part rises: the slope of the one over its mean on the other over its mean.
pub(super) fn paces(file: &str, roots: [f64; 3]) -> crate::Result<Vec<String>> {
    let networks = read_firsts(file)?;
    let relative = |values: Vec<f64>| -> Vec<f64> {
        let middle = mean(&values);
        values.into_iter().map(|value| value / middle).collect()
    };
    let mut lines = Vec::new();
    let mut say = |name: &str, part: &dyn Fn(&First) -> f64, whole: &dyn Fn(&First) -> f64| {
        let (mut slopes, mut parts, mut explained) = (Vec::new(), Vec::new(), Vec::new());
        for firsts in networks.values() {
            let firsts = &firsts[..KNOWN];
            let power = relative(firsts.iter().map(|first| first.share).collect());
            let column: Vec<f64> = firsts.iter().map(part).collect();
            parts.push(mean(&column) / mean(&firsts.iter().map(whole).collect::<Vec<f64>>()));
            let (slope, square) = plane(&[power], &relative(column));
            slopes.push(slope[0]);
            explained.push(square);
        }
        lines.push(format!(
            "{name}, {} networks: elasticity {}; share of the pace {:.3}; variance explained by the row power {:.3}",
            slopes.len(),
            spread(slopes),
            mean(&parts),
            mean(&explained)
        ));
    };
    let adamw = |first: &First| first.pace(roots);
    say("table", &|first| roots[0] * first.squares[0], &adamw);
    say("Up", &|first| roots[1] * first.squares[1], &adamw);
    say("Down", &|first| roots[2] * first.squares[2], &adamw);
    say("whole, under AdamW's first roots", &adamw, &adamw);
    let flow = |first: &First| first.pace([1.0; 3]);
    say("whole, under gradient flow", &flow, &flow);
    Ok(lines)
}

/// The networks of one treatment of the start: by seed, the drives and the winners at 300, and the start's readings.
struct Arm {
    name: String,
    outcomes: BTreeMap<u32, (Vec<f64>, usize)>,
    firsts: BTreeMap<u32, Vec<First>>,
}

impl Arm {
    /// `NAME=WAVES.csv,FIRST.csv`.
    fn read(text: &str) -> crate::Result<Self> {
        let (name, files) = text.split_once('=').ok_or("NAME=WAVES.csv,FIRST.csv")?;
        let (waves, first) = files.split_once(',').ok_or("NAME=WAVES.csv,FIRST.csv")?;
        let mut outcomes: BTreeMap<u32, (Vec<f64>, usize)> = BTreeMap::new();
        for line in std::fs::read_to_string(waves)?.lines().skip(1) {
            let words: Vec<&str> = line.split(',').collect();
            if words[1] != "300" || words[2] == "48" {
                continue;
            }
            let entry = outcomes.entry(seed_in(words[0])?).or_default();
            entry.0.push(words[4].parse()?);
            entry.1 += words[9].parse::<usize>()?;
        }
        Ok(Self { name: name.to_string(), outcomes, firsts: read_firsts(first)? })
    }
}

/// What of the start is held against the outcome.
const READINGS: [(&str, fn(&First, [f64; 3]) -> f64); 4] = [
    ("row power", |first, _| first.share),
    ("copy, the lowest first", |first, _| -first.copy),
    ("first pace |∇S|²", |first, roots| first.pace(roots)),
    ("drive", |first, _| first.drive),
];

/// The places of the values in their order, from their mean and over their deviation.
fn places(values: &[f64]) -> Vec<f64> {
    let place = |value: &f64| values.iter().filter(|other| *other < value).count() as f64;
    let places: Vec<f64> = values.iter().map(place).collect();
    let middle = mean(&places);
    let deviation = (places.iter().map(|place| (place - middle).powi(2)).sum::<f64>() / places.len() as f64).sqrt();
    places.into_iter().map(|place| (place - middle) / deviation).collect()
}

/// `read` of the means of the columns over the starts, one row a start, and its error by leaving out each start in turn.
fn of_the_means(rows: &[Vec<f64>], read: &dyn Fn(&[f64]) -> f64) -> (f64, f64) {
    let value = |left_out: Option<usize>| {
        let kept = || rows.iter().enumerate().filter(|(place, _)| Some(*place) != left_out);
        let column = |at: usize| mean(&kept().map(|(_, row)| row[at]).collect::<Vec<f64>>());
        read(&(0..rows[0].len()).map(column).collect::<Vec<f64>>())
    };
    let values: Vec<f64> = (0..rows.len()).map(|place| value(Some(place))).collect();
    let (middle, count) = (mean(&values), rows.len() as f64);
    let error = (values.iter().map(|value| (value - middle).powi(2)).sum::<f64>() * (count - 1.0) / count).sqrt();
    (value(None), error)
}

/// The place of a frequency at 300 read as a sum of three parts that know nothing of one another: the row powers, the rest of
/// the start, and what the half and the batches add. `original` and `untouched`, two trainings of one start, give the parts:
/// the powers hold `r r'` of the variance (`r`, `r'`: their correlations with the two), the start `r₁₂`. The sum then foretells
/// how far the changed starts agree with the original, and says how much of the start's part each change takes away.
fn sum_of_parts(arms: &[Arm], seeds: &[u32]) -> Vec<String> {
    let find = |name: &str| arms.iter().find(|arm| arm.name == name);
    let (Some(original), Some(untouched)) = (find("original"), find("untouched")) else {
        return Vec::new();
    };
    let changed = ["equal", "shuffled", "copies"].map(find);
    let rows: Vec<Vec<f64>> = seeds
        .iter()
        .map(|seed| {
            let power: Vec<f64> = original.firsts[seed][..KNOWN].iter().map(|first| first.share).collect();
            let (one, two) = (&original.outcomes[seed].0, &untouched.outcomes[seed].0);
            let with = |drives: &Vec<f64>| {
                changed.map(|arm| arm.map_or(f64::NAN, |arm| rank_correlation(drives, &arm.outcomes[seed].0)))
            };
            let known = [rank_correlation(&power, one), rank_correlation(&power, two), rank_correlation(one, two)];
            [&known[..], &with(one), &with(two)].concat()
        })
        .collect();
    let powers = |row: &[f64]| row[0] * row[1];
    let left = |row: &[f64]| (1.0 - powers(row)).sqrt();
    let readings: [(&str, &dyn Fn(&[f64]) -> f64); 9] = [
        ("part of the start's say that the row powers hold", &|row| powers(row) / row[2]),
        ("original and equal, foretold", &|row| (row[2] - powers(row)) / left(row)),
        ("original and equal, measured less foretold", &|row| row[3] - (row[2] - powers(row)) / left(row)),
        ("original and shuffled, foretold", &|row| row[2] - powers(row)),
        ("original and shuffled, measured less foretold", &|row| row[4] - (row[2] - powers(row))),
        ("untouched and shuffled (one half), foretold", &|row| 1.0 - powers(row)),
        ("untouched and shuffled (one half), measured less foretold", &|row| row[7] - (1.0 - powers(row))),
        ("part of the start's say taken away with the copies", &|row| (row[3] - row[5]) * left(row) / row[2]),
        ("part of the start's say left with equal powers and shuffled copies", &|row| row[5] * left(row) / row[2]),
    ];
    let lines = readings.iter().map(|(name, read)| (name, of_the_means(&rows, *read)));
    lines
        .filter(|line| line.1.0.is_finite())
        .map(|(name, (value, error))| format!("{name}: {value:.3} ± {error:.3}"))
        .collect()
}

/// For each pair of arms, how well the strengths at 300 of the networks of one start agree (rank correlation over 47
/// frequencies; hits: the share of the first's winners among as many strongest of the second), with the next start's network
/// in place of the start's own as the control; and the same for the readings of the start against each arm. Then `sum_of_parts`.
pub(super) fn agreement(arms: &[String], roots: [f64; 3]) -> crate::Result<Vec<String>> {
    let arms: Vec<Arm> = arms.iter().map(|text| Arm::read(text)).collect::<Result<_, _>>()?;
    let seeds: Vec<u32> = arms[0]
        .outcomes
        .keys()
        .copied()
        .filter(|seed| arms.iter().all(|arm| arm.outcomes.contains_key(seed) && arm.firsts.contains_key(seed)))
        .collect();
    let next = |place: usize| seeds[(place + 1) % seeds.len()];
    let mut lines = vec![format!("{} starts, {} to {}", seeds.len(), seeds[0], seeds[seeds.len() - 1])];
    let compare = |score: &dyn Fn(u32) -> Vec<f64>, truth: &Arm| -> [f64; 5] {
        let mut columns = [const { Vec::new() }; 4];
        for (place, seed) in seeds.iter().enumerate() {
            let (drives, count) = &truth.outcomes[seed];
            let (own, other) = (score(*seed), score(next(place)));
            columns[0].push(rank_correlation(&own, drives));
            columns[1].push(shared(&own, drives, *count));
            columns[2].push(rank_correlation(&other, drives));
            columns[3].push(shared(&other, drives, *count));
        }
        let rank = columns[0].clone();
        let error = (rank.iter().map(|value| (value - mean(&rank)).powi(2)).sum::<f64>()
            / (rank.len() - 1) as f64
            / rank.len() as f64)
            .sqrt();
        [mean(&columns[0]), error, mean(&columns[1]), mean(&columns[2]), mean(&columns[3])]
    };
    let text = |[rank, error, hits, other_rank, other_hits]: [f64; 5]| {
        format!(
            "rank {rank:.3} ± {error:.3}, hits {hits:.3}; another start: rank {other_rank:.3}, hits {other_hits:.3}"
        )
    };
    for (index, arm) in arms.iter().enumerate() {
        for other in &arms[index + 1..] {
            let values = compare(&|seed| other.outcomes[&seed].0.clone(), arm);
            lines.push(format!("networks: {} and {}: {}", arm.name, other.name, text(values)));
        }
    }
    lines.extend(sum_of_parts(&arms, &seeds));
    for arm in &arms {
        for (index, source) in arms.iter().enumerate() {
            if index != 0 && source.name != arm.name {
                continue;
            }
            for (name, read) in READINGS {
                let score = |seed: u32| -> Vec<f64> {
                    source.firsts[&seed][..KNOWN].iter().map(|first| read(first, roots)).collect()
                };
                let sample = score(seeds[0]);
                let flat = sample.iter().all(|value| (value / sample[0] - 1.0).abs() < 1e-3);
                if !flat {
                    let values = compare(&score, arm);
                    lines.push(format!("start of {}, {name}, for {}: {}", source.name, arm.name, text(values)));
                }
            }
        }
        // All readings of the arm's own start together: the part of the variance of the places at 300.
        let mut columns: Vec<Vec<f64>> = Vec::new();
        for (_, read) in READINGS {
            let column =
                |seed: &u32| -> Vec<f64> { arm.firsts[seed][..KNOWN].iter().map(|first| read(first, roots)).collect() };
            let sample = column(&seeds[0]);
            if !sample.iter().all(|value| (value / sample[0] - 1.0).abs() < 1e-3) {
                columns.push(seeds.iter().flat_map(|seed| places(&column(seed))).collect());
            }
        }
        let target: Vec<f64> = seeds.iter().flat_map(|seed| places(&arm.outcomes[seed].0)).collect();
        let (slopes, explained) = plane(&columns, &target);
        let slopes: Vec<String> = slopes.iter().map(|slope| format!("{slope:.2}")).collect();
        lines.push(format!(
            "all readings of the start of {} together: slopes {}, variance of the places explained {explained:.3}",
            arm.name,
            slopes.join(" ")
        ));
    }
    Ok(lines)
}

/// The seed of a line of `waves`, whose first word is the run's name or the seed itself.
pub(super) fn seed_in(word: &str) -> crate::Result<u32> {
    word.parse().ok().or_else(|| seed_of(word)).ok_or_else(|| format!("{word}: no seed").into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data;

    /// The hand changes only what it says: powers and copies become what was asked, the rest of a start stays near.
    #[test]
    fn the_hand_sets_powers_and_copies() {
        let mut shape = Shape::new(64, 1, 64);
        shape.bound = Some(6.0);
        let weights = Weights::of(&data::initial(11, 64, 1, 64), shape);
        assert_eq!(weights.params(), data::initial(11, 64, 1, 64));
        let clock = Clock::new();
        let before = Waves::of(&weights, &clock);
        let equal = Waves::of(&changed(&weights, "equal", 11).unwrap(), &clock);
        let shares = equal.shares(64);
        assert!(shares[..KNOWN].iter().all(|share| (share / shares[0] - 1.0).abs() < 1e-6));
        let shuffled = Waves::of(&changed(&weights, "shuffled", 11).unwrap(), &clock);
        let sorted = |waves: &Waves| {
            let mut shares = waves.shares(64);
            shares.sort_by(f64::total_cmp);
            shares
        };
        assert!(sorted(&before).iter().zip(sorted(&shuffled)).all(|(one, two)| (one / two - 1.0).abs() < 1e-6));
        let moved = Waves::of(&changed(&weights, "copies", 11).unwrap(), &clock);
        let (mut old, mut new) = (copies(&equal), copies(&moved));
        assert!(old[..KNOWN] != new[..KNOWN] && (old[KNOWN] - new[KNOWN]).abs() < 1e-9);
        old.sort_by(f64::total_cmp);
        new.sort_by(f64::total_cmp);
        assert!(old.iter().zip(&new).all(|(one, two)| (one - two).abs() < 1e-9));
        assert!(shares.iter().zip(moved.shares(64)).all(|(one, two)| (one - two).abs() < 1e-12));
    }

    /// The first pace of a drive, summed over the layers, is that of `squares`, which leaves out the rows' norm.
    #[test]
    fn the_paces_add_up() {
        let mut shape = Shape::new(64, 1, 64);
        shape.bound = Some(6.0);
        let weights = Weights::of(&data::initial(11, 64, 1, 64), shape);
        let whole = Waves::of(&weights, &Clock::new()).squares(&weights);
        for (first, whole) in firsts(&weights).iter().zip(whole) {
            let ratio = whole / first.pace([1.0; 3]);
            assert!((0.99..1.3).contains(&ratio), "{ratio}");
        }
    }

    #[test]
    fn a_reading_of_the_means_and_its_error() {
        let read = |row: &[f64]| row[0] * row[1] / row[2];
        let (part, error) = of_the_means(&[const { [0.5, 0.6, 0.7] }; 5].map(Vec::from), &read);
        assert!((part - 0.3 / 0.7).abs() < 1e-12 && error < 1e-12);
        let (part, error) = of_the_means(&[vec![0.4, 0.6, 0.6], vec![0.6, 0.6, 0.6]], &read);
        assert!((part - 0.5).abs() < 1e-12 && (error - 0.1).abs() < 1e-12, "{part} {error}");
    }

    #[test]
    fn the_plane_is_found() {
        let columns = [vec![1.0, 2.0, 4.0, 7.0, 1.0], vec![0.0, 1.0, 0.0, 2.0, 5.0]];
        let target: Vec<f64> = (0..5).map(|place| 3.0 - 2.0 * columns[0][place] + 0.5 * columns[1][place]).collect();
        let (slopes, explained) = plane(&columns, &target);
        assert!((slopes[0] + 2.0).abs() < 1e-9 && (slopes[1] - 0.5).abs() < 1e-9 && (explained - 1.0).abs() < 1e-9);
    }
}
