//! The second round of S16, foretelling the winners (`waves/prediction.md`): what the units add to the length of a wave
//! (`compare`, `single`, `lengths`), which renamings of the rows are symmetries (`rename`), how the shares really move (`course`),
//! whether the first gradient on a half says what that half will change (`halves`), and until when a new half or a new order
//! changes the winners (`fork`).

use super::*;
use crate::data::{BATCH, Sampler};
use crate::engine::{AdamW, Engine};
use kernite_cuda::Cuda;

/// The recipe of every run of S16.
const ADAMW: AdamW = AdamW { rate: 0.001, decay: 0.01, beta1: 0.9, beta2: 0.98, epsilon: 1e-8 };
/// The epoch at which the winners are read.
const END: usize = 300;
/// Random signs drawn to see how often chance does as well.
const DRAWS: usize = 10_000;

/// The networks of a file without frequency 48.
fn without_the_sign(file: &str, seeds: &str, epoch: usize) -> Result<(Vec<String>, Vec<Network>)> {
    let (names, mut all) = networks(file, &range(seeds)?, epoch)?;
    for network in &mut all {
        network.won.truncate(FREQUENCIES - 1);
        network.columns.iter_mut().for_each(|column| column.truncate(FREQUENCIES - 1));
    }
    Ok((names, all))
}

fn column<'a>(names: &[String], network: &'a Network, wanted: &str) -> Result<&'a [f64]> {
    Ok(&network.columns[places(names, wanted)?[0]])
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn deviation(values: &[f64]) -> f64 {
    let middle = mean(values);
    (values.iter().map(|value| (value - middle).powi(2)).sum::<f64>() / values.len() as f64).sqrt()
}

/// `compare CHOOSING.csv FIRST-LAST TEST.csv FIRST-LAST EPOCH COLUMN,... ...`: a logistic of each list of columns
/// fitted on the first networks and read on the second, frequency 48 left out of both.
fn compare([file, seeds, test, test_seeds, epoch]: [&String; 5], lists: &[String]) -> Result<()> {
    let epoch = epoch.parse()?;
    let (names, chosen) = without_the_sign(file, seeds, epoch)?;
    let (test_names, tested) = without_the_sign(test, test_seeds, epoch)?;
    let mut first: Option<Vec<f64>> = None;
    for list in lists {
        let weights = logistic(&chosen.iter().collect::<Vec<_>>(), &places(&names, list)?);
        let (constant, slopes) = weights.split_last().expect("a constant");
        let places = places(&test_names, list)?;
        let scores: Vec<Vec<f64>> = tested.iter().map(|network| combined(network, &places, slopes)).collect();
        let areas: Vec<f64> =
            scores.iter().zip(&tested).filter_map(|(scores, network)| area(scores, &network.won)).collect();
        let chances: Vec<Vec<f64>> = scores
            .iter()
            .map(|scores| scores.iter().map(|score| 1.0 / (1.0 + (-score - constant).exp())).collect())
            .collect();
        let won: Vec<Vec<f64>> =
            tested.iter().map(|own| own.won.iter().map(|&won| f64::from(u8::from(won))).collect()).collect();
        let base = first.get_or_insert_with(|| areas.clone());
        let gain = Spread::of(areas.iter().zip(base.iter()).map(|(own, base)| own - base).collect());
        println!(
            "{list}\n  weights {weights:.3?}\n  AUC on {} networks {} | variance of winning caught {} | less the first list {:+.3} ± {:.3}",
            tested.len(),
            Spread::of(areas.clone()),
            shared_variance(&chances, &won, true),
            gain.mean,
            gain.error
        );
    }
    Ok(())
}

/// `lengths FILE.csv FIRST-LAST`: how much the length of a wave and the powers of `u`, `v`, `w` at equal length
/// spread over the frequencies 1 to 47 at epoch 0, and over the networks the correlation of the mean relative first
/// step of the shares with the constant's share.
fn lengths(file: &str, seeds: &str) -> Result<()> {
    let (names, all) = without_the_sign(file, seeds, 0)?;
    let logs = |network: &Network, name: &str, power: f64| -> Result<Vec<f64>> {
        Ok(column(&names, network, name)?.iter().map(|value| power * value.ln()).collect())
    };
    let mut spreads = vec![Vec::new(); 4];
    let (mut steps, mut constants) = (Vec::new(), Vec::new());
    for network in &all {
        let length = logs(network, "wave_share", 1.0)?;
        spreads[0].push(deviation(&length));
        for (place, role) in ["numerator", "divisor", "candidate"].into_iter().enumerate() {
            let power = logs(network, role, 2.0)?;
            spreads[place + 1].push(deviation(&power.iter().zip(&length).map(|(x, y)| x - y).collect::<Vec<_>>()));
        }
        let (step, share) = (column(&names, network, "flow_share_whole")?, column(&names, network, "wave_share")?);
        steps.push(mean(&step.iter().zip(share).map(|(step, share)| step / share).collect::<Vec<_>>()));
    }
    for network in networks(file, &range(seeds)?, 0)?.1 {
        constants.push(constant_share(&names, &network)?);
    }
    for (name, spread) in ["|e|^2", "|u|^2 / |e|^2", "|v|^2 / |e|^2", "|w|^2 / |e|^2"].into_iter().zip(spreads) {
        println!("deviation over the frequencies of ln {name}: {}", Spread::of(spread));
    }
    println!("the constant's share at the start {}", Spread::of(constants.clone()));
    let down = steps.iter().filter(|&&step| step < 0.0).count();
    println!("mean relative first step of the shares: negative in {down} of {} networks", steps.len());
    println!("its correlation with the constant's share over the networks {:.3}", correlation(&steps, &constants));
    // 1 if the mean step is proportional to that share, 0 if it does not depend on it.
    let (middle, step) = (mean(&constants), mean(&steps));
    let slope = correlation(&steps, &constants) * deviation(&steps) / deviation(&constants);
    println!("part of the mean step on the line through zero {:.2}", slope * middle / step);
    Ok(())
}

/// What the 48 waves leave of the rows' power (row 0 not counted): the share of the mean row.
fn constant_share(names: &[String], network: &Network) -> Result<f64> {
    Ok(1.0 - column(names, network, "table_share")?.iter().sum::<f64>())
}

/// `course FILE.csv FIRST-LAST COLUMN EPOCH,...`: the column at epoch 0 against the change of the share until each
/// epoch, frequencies 1 to 47; how many shares grow, their mean relative change, and the constant's share.
fn course(file: &str, seeds: &str, wanted: &str, epochs: &str) -> Result<()> {
    let (names, before) = without_the_sign(file, seeds, 0)?;
    for epoch in epochs.split(',') {
        let epoch: usize = epoch.parse()?;
        let after = without_the_sign(file, seeds, epoch)?.1;
        let whole = networks(file, &range(seeds)?, epoch)?.1;
        let mut found = vec![Vec::new(); 5];
        for ((before, after), whole) in before.iter().zip(&after).zip(&whole) {
            let own = column(&names, before, wanted)?;
            let (old, new) = (column(&names, before, "wave_share")?, column(&names, after, "wave_share")?);
            let change: Vec<f64> = new.iter().zip(old).map(|(new, old)| new - old).collect();
            let relative: Vec<f64> = change.iter().zip(old).map(|(change, old)| change / old).collect();
            found[0].push(correlation(own, &change));
            found[1].push(correlation(own, &relative));
            found[2].push(change.iter().filter(|&&change| change > 0.0).count() as f64 / change.len() as f64);
            found[3].push(mean(&relative));
            found[4].push(constant_share(&names, whole)?);
        }
        println!("epoch 0 to {epoch}");
        let labels = [
            "with the change",
            "with the relative change",
            "shares that grow",
            "mean relative change",
            "constant's share",
        ];
        for (label, values) in labels.into_iter().zip(found) {
            println!("  {label:26} {}", Spread::of(values));
        }
    }
    Ok(())
}

/// `halves WIDTH DEPTH HIDDEN START SEEDS HALF=FILE...`: networks trained from one start on different halves. `START` is
/// the file of the first weights, `HALF` the seed of a half and `FILE` a network trained on it; `{S}` in them stands for the seed of
/// the start, `{T}` for that plus 4000. What a score of the first weights says on each half against what that half makes win
/// (the mean over its files), both less their means over the halves of the start; by chance the halves of a start change places.
fn halves(shape: Shape, start: &str, seeds: &str, files: &[String]) -> Result<()> {
    const SCORES: [&str; 5] = ["flow_share", "flow_drive", "sign_share_change", "split_total", "trained_drive"];
    /// For each half of a start its scores and what won.
    type Halves = Vec<(Vec<Vec<f64>>, Vec<f64>)>;
    let read = |seed: &u32| -> Result<Halves> {
        let named = |text: &str| text.replace("{S}", &seed.to_string()).replace("{T}", &(seed + 4000).to_string());
        let start = State::load(Path::new(&named(start)))?.params;
        let weights: Vec<f64> = start.iter().copied().map(f64::from).collect();
        let mut by_half: std::collections::BTreeMap<u32, Vec<Vec<f64>>> = Default::default();
        for file in files {
            let (half, file) = file.split_once('=').ok_or("a network is HALF=FILE")?;
            let main = explain::main_frequencies(&State::load(Path::new(&named(file)))?.params, shape);
            let won = (1..=FREQUENCIES).map(|k| f64::from(u8::from(main.contains(&k)))).collect();
            by_half.entry(named(half).parse()?).or_default().push(won);
        }
        let side = |(half, won): (u32, Vec<Vec<f64>>)| {
            let rows = Split::new(half).train;
            let mut scores = scores_of_gradient(&weights, shape, &gradient(&weights, shape, &rows), "half");
            scores.extend(scores_of_split(&weights, shape, &rows));
            let find = |wanted: &str| {
                let full = format!("{wanted}_half");
                scores.iter().find(|(name, _)| *name == full || name == wanted).expect("a score of the half").1.clone()
            };
            let mean_won = (0..FREQUENCIES).map(|k| mean(&won.iter().map(|won| won[k]).collect::<Vec<_>>())).collect();
            (SCORES.iter().map(|name| find(name)).collect(), mean_won)
        };
        Ok(by_half.into_iter().map(side).collect())
    };
    let all = in_parallel(&range(seeds)?, read).into_iter().collect::<Result<Vec<_>>>()?;
    let mut random = crate::data::Random(1);
    for (place, name) in SCORES.into_iter().enumerate() {
        let scores: Vec<Vec<&[f64]>> =
            all.iter().map(|halves| halves.iter().map(|(scores, _)| &scores[place][..]).collect()).collect();
        let won: Vec<Vec<&[f64]>> = all.iter().map(|halves| halves.iter().map(|(_, won)| &won[..]).collect()).collect();
        let by_start: Vec<f64> = scores.iter().zip(&won).map(|(scores, won)| within(scores, won)).collect();
        let named = Spread::of(scores.iter().zip(&won).filter_map(|(scores, won)| right_halves(scores, won)).collect());
        let seen = mean(&by_start);
        let as_high = (0..DRAWS)
            .filter(|_| {
                let drawn = scores.iter().zip(&won).map(|(scores, won)| {
                    let mut mixed = scores.clone();
                    for last in (1..mixed.len()).rev() {
                        mixed.swap(last, (random.unit() * (last + 1) as f64) as usize);
                    }
                    within(&mixed, won)
                });
                mean(&drawn.collect::<Vec<_>>()) >= seen
            })
            .count();
        println!(
            "{name:18} correlation within a start {} | positive in {} of {} | halves exchanged at random: {as_high} of {DRAWS} as high \
             | names the half {:.3} ± {:.3}",
            Spread::of(by_start.clone()),
            by_start.iter().filter(|&&value| value > 0.0).count(),
            by_start.len(),
            named.mean,
            named.error
        );
        println!("  by start {by_start:.2?}");
    }
    Ok(())
}

/// The correlation of the scores and the winners of the halves of one start, over the halves and the frequencies, each
/// less its mean over the halves.
fn within(scores: &[&[f64]], won: &[&[f64]]) -> f64 {
    let centered = |values: &[&[f64]]| -> Vec<f64> {
        (0..FREQUENCIES)
            .flat_map(|k| {
                let middle = mean(&values.iter().map(|half| half[k]).collect::<Vec<_>>());
                values.iter().map(move |half| half[k] - middle).collect::<Vec<_>>()
            })
            .collect()
    };
    correlation(&centered(scores), &centered(won))
}

/// Over the pairs of halves and the frequencies that one of them makes win more often: how often its score is the higher one.
fn right_halves(scores: &[&[f64]], won: &[&[f64]]) -> Option<f64> {
    let mut right = Vec::new();
    for one in 0..won.len() {
        for other in 0..one {
            for k in 0..FREQUENCIES {
                let (gain, forecast) = (won[one][k] - won[other][k], scores[one][k] - scores[other][k]);
                if gain != 0.0 {
                    right.push(f64::from(u8::from(gain * forecast > 0.0)));
                }
            }
        }
    }
    (!right.is_empty()).then(|| mean(&right))
}

/// `single FILE.csv FIRST-LAST EPOCH COLUMN,...`: each column as a score, frequency 48 left out.
fn single(file: &str, seeds: &str, epoch: &str, wanted: &str) -> Result<()> {
    let (names, all) = without_the_sign(file, seeds, epoch.parse()?)?;
    for place in places(&names, wanted)? {
        report(&names[place], &all, |network| network.columns[place].clone());
    }
    Ok(())
}

/// The weights with row `x` of the table taken from row `source(x)`.
fn renamed(weights: &[f64], width: usize, source: impl Fn(usize) -> usize) -> Vec<f64> {
    let mut moved = weights.to_vec();
    for number in 0..P {
        let row = source(number) * width;
        moved[number * width..(number + 1) * width].copy_from_slice(&weights[row..row + width]);
    }
    moved
}

fn power(number: usize, exponent: usize) -> usize {
    (0..exponent).fold(1, |product, _| product * number % P)
}

/// `rename WIDTH DEPTH HIDDEN ROOT SEEDS`: the share of the whole table that trained networks answer right, and their loss there, as they are
/// and with the rows renamed by `x -> 5x`, a shift of the logarithm, by `x -> x^5` and by `x -> 1/x`.
fn rename(shape: Shape, [root, seeds]: [&String; 2]) -> Result<()> {
    let rows = whole_table();
    let read = |&seed: &u32| -> Result<Vec<[f64; 2]>> {
        let end = State::load(&checkpoint(Path::new(root), &seed.to_string(), END)?)?.params;
        let weights: Vec<f64> = end.into_iter().map(f64::from).collect();
        let answered = |weights: &[f64]| {
            let right = rows.iter().filter(|&&[a, b, answer]| {
                let logits = model::logits(weights, shape, a, b);
                logits
                    .iter()
                    .enumerate()
                    .all(|(place, value)| place == answer as usize || *value < logits[answer as usize])
            });
            [right.count() as f64 / rows.len() as f64, model::loss(weights, shape, &rows)]
        };
        Ok(vec![
            answered(&weights),
            answered(&renamed(&weights, shape.width, |number| 5 * number % P)),
            answered(&renamed(&weights, shape.width, |number| power(number, 5))),
            answered(&renamed(&weights, shape.width, |number| power(number, P - 2))),
        ])
    };
    let all = in_parallel(&range(seeds)?, read).into_iter().collect::<Result<Vec<_>>>()?;
    for (place, name) in ["as it is", "x -> 5x", "x -> x^5", "x -> 1/x"].into_iter().enumerate() {
        let [right, loss] = [0, 1].map(|part| Spread::of(all.iter().map(|network| network[place][part]).collect()));
        let moved = all.iter().map(|network| (network[place][1] - network[0][1]).abs()).fold(0.0, f64::max);
        println!("{name:9} right {right} | loss {loss} | the loss moves by at most {moved:.1e}");
    }
    Ok(())
}

/// The minibatches of the epoch after `epoch` in the order `seed`.
fn sampler_after(epoch: usize, seed: u32, rows: usize) -> Sampler {
    let mut sampler = Sampler::new(seed, rows);
    for _ in 0..epoch * rows.div_ceil(BATCH) {
        sampler.next();
    }
    sampler
}

/// `fork WIDTH DEPTH HIDDEN ROOT OUT SEEDS EPOCH,... half|order|same`: takes the run of each seed in `ROOT` at each epoch,
/// with Adam's memory, and trains it to epoch 300 on the half and in the order of the seed plus 4000, on its own half
/// in that order, or, to check the program, as it was. Writes `OUT/KIND-EPOCH/`, which `twins` reads.
fn fork(shape: Shape, [root, out, seeds, epochs, kind]: [&String; 5]) -> Result<()> {
    let seeds = range(seeds)?;
    let cuda = Cuda::new()?;
    for epoch in epochs.split(',') {
        let epoch: usize = epoch.parse()?;
        for &seed in &seeds {
            let other = seed + 4000;
            let (half, order) = match kind.as_str() {
                "half" => (other, other),
                "order" => (seed, other),
                "same" => (seed, seed),
                _ => return Err("a fork is half, order or same".into()),
            };
            let state = State::load(&checkpoint(Path::new(root), &seed.to_string(), epoch)?)?;
            let mut engine = Engine::new(&cuda, shape, &state.params)?;
            engine.restore(&state)?;
            let split = Split::new(half);
            let mut sampler = sampler_after(epoch, order, split.train.len());
            for _ in 0..(END - epoch) * split.train.len().div_ceil(BATCH) {
                let batch: Vec<Row> = sampler.next().iter().map(|&place| split.train[place]).collect();
                engine.forward(&batch)?;
                engine.backward(batch.len())?;
                engine.update(ADAMW)?;
            }
            let (trained, _) = engine.score(&split.train)?;
            let (heldout, _) = engine.score(&split.heldout)?;
            let folder = Path::new(out).join(format!("{kind}-{epoch:03}/fork-s{seed}-0.001_0.01_1e-8"));
            std::fs::create_dir_all(&folder)?;
            engine.state()?.save(&folder.join(format!("e{END:05}.bin")))?;
            println!("{kind} from {epoch}, seed {seed}: trained {trained}, held out {heldout}");
        }
    }
    Ok(())
}

pub const USAGE: &str = "compare CHOOSING.csv FIRST-LAST TEST.csv FIRST-LAST EPOCH COLUMN,...... | lengths FILE.csv FIRST-LAST \
| course FILE.csv FIRST-LAST COLUMN EPOCH,... | single FILE.csv FIRST-LAST EPOCH COLUMN,... | halves WIDTH DEPTH HIDDEN START SEEDS HALF=FILE... \
| rename WIDTH DEPTH HIDDEN ROOT SEEDS \
| fork WIDTH DEPTH HIDDEN ROOT OUT SEEDS EPOCH,... half|order|same";

pub fn command(args: &[String], variant: model::Variant) -> Result<()> {
    match args {
        [command, file, seeds, test, test_seeds, epoch, lists @ ..] if command == "compare" => {
            compare([file, seeds, test, test_seeds, epoch], lists)
        }
        [command, file, seeds] if command == "lengths" => lengths(file, seeds),
        [command, file, seeds, wanted, epochs] if command == "course" => course(file, seeds, wanted, epochs),
        [command, file, seeds, epoch, wanted] if command == "single" => single(file, seeds, epoch, wanted),
        [command, width, depth, hidden, start, seeds, files @ ..] if command == "halves" => {
            halves(Shape::parse(width, depth, hidden, variant)?, start, seeds, files)
        }
        [command, width, depth, hidden, root, seeds] if command == "rename" => {
            rename(Shape::parse(width, depth, hidden, variant)?, [root, seeds])
        }
        [command, width, depth, hidden, root, out, seeds, epochs, kind] if command == "fork" => {
            fork(Shape::parse(width, depth, hidden, variant)?, [root, out, seeds, epochs, kind])
        }
        _ => Err(format!("{} | {USAGE}", super::USAGE).into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data;

    /// The power maps `x -> x^m`, the inversion among them, leave the loss of the whole table as it is; the shift
    /// `x -> 5x` does not, because one table serves `a`, `b` and the quotient.
    #[test]
    fn the_power_maps_are_symmetries_and_the_shift_is_not() {
        let shape = Shape { bound: Some(6.0), ..Shape::new(12, 1, 16) };
        let weights: Vec<f64> = data::initial(11, 12, 1, 16).into_iter().map(f64::from).collect();
        let rows = whole_table();
        let loss = |weights: &[f64]| model::loss(weights, shape, &rows);
        let before = loss(&weights);
        for exponent in [5, 95] {
            let after = loss(&renamed(&weights, 12, |number| power(number, exponent)));
            assert!((after - before).abs() < 1e-10 * before, "{exponent}: {before} {after}");
        }
        let shifted = loss(&renamed(&weights, 12, |number| 5 * number % P));
        // Small before training, but a hundred thousand times the rounding above.
        assert!((shifted - before).abs() > 1e-6 * before, "{before} {shifted}");
    }

    /// The share that the waves leave is that of the mean row.
    #[test]
    fn the_waves_leave_the_mean_row() {
        let shape = Shape { bound: Some(6.0), ..Shape::new(12, 1, 16) };
        let mut weights: Vec<f64> = data::initial(11, 12, 1, 16).into_iter().map(f64::from).collect();
        // A mean that is not small.
        (1..P).for_each(|number| weights[number * 12] += 0.3);
        let rows = &normalized_rows(&weights, shape)[1..];
        let mut middle = vec![0.0; 12];
        rows.iter().for_each(|row| add(&mut middle, 1.0 / rows.len() as f64, row));
        let (names, columns): (Vec<String>, _) = scores_of_weights(&weights, shape).into_iter().unzip();
        let network = Network { seed: 11, won: vec![false; FREQUENCIES], columns };
        let share = constant_share(&names, &network).unwrap();
        let power = rows.iter().map(|row| dot(row, row)).sum::<f64>() / rows.len() as f64;
        let expected = dot(&middle, &middle) / power;
        assert!((share - expected).abs() < 1e-9 && share > 0.05, "{share} {expected}");
    }

    /// `even_part` is `Re(e·e) / |e|²`: 1 for a pure cosine, and the inversion leaves it as it is.
    #[test]
    fn the_even_part_does_not_see_the_inversion() {
        let shape = Shape { bound: Some(6.0), ..Shape::new(12, 1, 16) };
        let weights: Vec<f64> = data::initial(11, 12, 1, 16).into_iter().map(f64::from).collect();
        let (_, log) = discrete_log();
        let read = |weights: &[f64]| {
            let scores = scores_of_weights(weights, shape);
            scores.into_iter().find(|(name, _)| name == "even_part").expect("a score").1
        };
        let inverse = |number: usize| (0..P).find(|other| number * other % P == 1).unwrap_or(0);
        let (own, other) = (read(&weights), read(&renamed(&weights, 12, inverse)));
        assert!(own.iter().zip(&other).all(|(x, y)| (x - y).abs() < 1e-9 && x.abs() <= 1.0 + 1e-9));
        assert!(own[..FREQUENCIES - 1].iter().any(|value| *value < -0.1));
        // A cosine of frequency 3 on top of everything.
        let mut cosine = weights.clone();
        for number in 1..P {
            let wave = 1e6 * (TAU * (3 * log[number]) as f64 / ORDER as f64).cos();
            // Rows of equal length, so that the norm does not bend the wave.
            cosine[number * 12] = wave;
            cosine[number * 12 + 1] = (2e12 - wave * wave).sqrt();
        }
        assert!(read(&cosine)[2] > 0.999, "{}", read(&cosine)[2]);
    }

    /// A score that says which half makes a frequency win is found, whatever it says of the start itself.
    #[test]
    fn the_halves_of_a_start_are_compared_with_each_other() {
        let mut random = data::Random(3);
        let mut draw = |scale: f64| -> Vec<f64> { (0..FREQUENCIES).map(|_| scale * random.unit()).collect() };
        let start = draw(100.0);
        let (one, other) = (draw(1.0), draw(1.0));
        let score = |own: &[f64]| own.iter().zip(&start).map(|(own, start)| start + own).collect::<Vec<f64>>();
        let (first, second) = (score(&one), score(&other));
        assert!((within(&[&first, &second], &[&one, &other]) - 1.0).abs() < 1e-9);
        assert!((within(&[&second, &first], &[&one, &other]) + 1.0).abs() < 1e-9);
        assert_eq!(right_halves(&[&first, &second], &[&one, &other]), Some(1.0));
        assert_eq!(right_halves(&[&first, &second], &[&one, &one]), None);
    }

    /// Skipping ahead gives the batches that a run from the start would see.
    #[test]
    fn a_fork_sees_the_batches_of_the_run() {
        let mut whole = Sampler::new(7, 1000);
        for _ in 0..3 * 2 {
            whole.next();
        }
        let mut later = sampler_after(3, 7, 1000);
        assert!((0..4).all(|_| whole.next() == later.next()));
    }
}
