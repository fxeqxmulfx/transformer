//! `why division-first train ARM SEED,SEED... [--cap N] [--tail N] [--first N] [--around SPAN:EVERY] [--table T] [--keep K] [--label L]`: the
//! plain recipe of `capri_milli_convergence` (4 blocks, 2,048 windows an update, rate and decay 0.01, 500 pairs `(x, c)` hidden,
//! the schedule of 441,047 updates) with other windows. The first weights, the halves and the triples drawn for each
//! update are those of `recipe --seed SEED`, and the arm `plain` is that run bit for bit.
//!
//! A run stops `--tail` updates (2,000) after it left the standstill, the first report with a held-out loss below
//! [`LEFT`], or at `--cap` (40,000). `--first` is the length of the first phase of the arms that have one (5,000). The last weights
//! are saved, and with `--around` those of every `EVERY` updates from `SPAN` before the exit on. `--table characters`, `shuffled` or
//! `waves` starts from a table with those in its rows, see `letters.rs`.
//! `--keep all`, `table` or `rest` is what of the first phase the second one starts from, the other weights being the first ones
//! again and the moments 0.

use super::letters::Letters;
use super::reading::quotient;
use crate::data::{Divide, Random, Row, initial, inverses};
use crate::model::{P, Shape};
use crate::recipe::{NONE, Recipe, Trainer};
use crate::{EVERY, Result, Run, SAMPLE, SCORE_WINDOWS, Then, rated};
use kernite_cuda::Cuda;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

const BATCH: usize = 2048;
const HIDDEN: usize = 500;
/// 2,000 epochs of 451,632 triples.
const UPDATES: usize = 441_047;
/// The held-out loss below which a run has left the standstill. Knowing that `q = c` for `a = 0` and
/// nothing else gives `96 / 97 · ln 96 = 4.517`, and learning triples by rote only raises it.
pub(super) const LEFT: f64 = 4.45;

/// A window and what it is asked at each position.
type Window = ([u32; 3], [u32; 3]);

/// What the windows are made with.
pub(super) struct Tables {
    inverse: Vec<u32>,
    /// A number for each pair `(a, b)`, each number 96 times, without any rule.
    random: Vec<u32>,
}

impl Tables {
    pub(super) fn new() -> Self {
        let mut random: Vec<u32> = (0..P * (P - 1)).map(|at| (at % P) as u32).collect();
        Random(0x72616e646f6d0001).shuffle(&mut random);
        Tables { inverse: inverses(), random }
    }

    fn quotient(&self, [a, b, ..]: Row) -> u32 {
        quotient(&self.inverse, a, b)
    }

    fn random(&self, [a, b, ..]: Row) -> u32 {
        self.random[a as usize * (P - 1) + b as usize - 1]
    }
}

fn product([a, b, ..]: Row) -> u32 {
    a * b % P as u32
}

/// `a / b²`, a wrong quotient: a function `χ(a) χ̄(b²)` of it is one of `a / b` for no character but the trivial one.
/// The product is not so good a control, as `a b` is a square whenever `a / b` is.
fn wrong(tables: &Tables, row: Row) -> u32 {
    quotient(&tables.inverse, tables.quotient(row), row[1])
}

/// Makes a window of the triple at an index of the half trained on.
type Make = fn(&Tables, Row, usize) -> Window;

/// How a run's windows differ from the plain ones.
pub(super) struct Arm {
    pub(super) name: &'static str,
    /// The windows of the first phase.
    first: Option<Make>,
    /// The windows trained on, after the first phase.
    then: Make,
    /// The windows of the reports, asked at the last position alone.
    scored: Make,
    /// What is asked at `b` in the reports.
    beside: Option<Make>,
}

const fn arm(name: &'static str, first: Option<Make>, then: Make, scored: Make, beside: Option<Make>) -> Arm {
    Arm { name, first, then, scored, beside }
}

const PLAIN: Make = |_, [a, b, c, q], _| ([a, b, c], [NONE, NONE, q]);
/// Asked at `b` alone.
const QUOTIENT: Make = |tables, row, _| ([row[0], row[1], row[2]], [NONE, tables.quotient(row), NONE]);
const PRODUCT: Make = |_, row, _| ([row[0], row[1], row[2]], [NONE, product(row), NONE]);
const WRONG: Make = |tables, row, _| ([row[0], row[1], row[2]], [NONE, wrong(tables, row), NONE]);
const RANDOM: Make = |tables, row, _| ([row[0], row[1], row[2]], [NONE, tables.random(row), NONE]);
/// The quotient in the clear, in the place of `a` or of `b`, and the product in the place of `a`.
const CLEAR_FIRST: Make = |tables, row, _| ([tables.quotient(row), row[1], row[2]], [NONE, NONE, row[3]]);
const CLEAR_SECOND: Make = |tables, row, _| ([row[0], tables.quotient(row), row[2]], [NONE, NONE, row[3]]);
const PRODUCT_FIRST: Make = |_, row, _| ([product(row), row[1], row[2]], [NONE, NONE, row[3]]);
const WRONG_FIRST: Make = |tables, row, _| ([wrong(tables, row), row[1], row[2]], [NONE, NONE, row[3]]);
/// Asked at `b` beside the answer at `c`.
const WITH_QUOTIENT: Make = |tables, row, _| ([row[0], row[1], row[2]], [NONE, tables.quotient(row), row[3]]);
const WITH_PRODUCT: Make = |_, row, _| ([row[0], row[1], row[2]], [NONE, product(row), row[3]]);
const WITH_WRONG: Make = |tables, row, _| ([row[0], row[1], row[2]], [NONE, wrong(tables, row), row[3]]);
const WITH_RANDOM: Make = |tables, row, _| ([row[0], row[1], row[2]], [NONE, tables.random(row), row[3]]);
/// The same for one in 64 of the triples trained on.
const WITH_SOME: Make =
    |tables, row, at| if at.is_multiple_of(64) { WITH_QUOTIENT(tables, row, at) } else { PLAIN(tables, row, at) };
/// The quotient asked at `c`, and nothing else.
const ALONE: Make = |tables, row, _| ([row[0], row[1], row[2]], [NONE, NONE, tables.quotient(row)]);
/// Other orders of the window, in which no position before the last has both `a` and `b`.
const SHIFT_SECOND: Make = |_, [a, b, c, q], _| ([a, c, b], [NONE, NONE, q]);
const SHIFT_FIRST: Make = |_, [a, b, c, q], _| ([c, a, b], [NONE, NONE, q]);
/// The random table in the place of the quotient.
const NO_RULE: Make =
    |tables, row, _| ([row[0], row[1], row[2]], [NONE, NONE, (tables.random(row) + row[2]) % P as u32]);

pub(super) const ARMS: [Arm; 19] = [
    arm("plain", None, PLAIN, PLAIN, None),
    arm("clear-first", None, CLEAR_FIRST, CLEAR_FIRST, None),
    arm("clear-second", None, CLEAR_SECOND, CLEAR_SECOND, None),
    arm("product-first", None, PRODUCT_FIRST, PRODUCT_FIRST, None),
    arm("wrong-first", None, WRONG_FIRST, WRONG_FIRST, None),
    arm("beside-quotient", None, WITH_QUOTIENT, PLAIN, Some(QUOTIENT)),
    arm("beside-some", None, WITH_SOME, PLAIN, Some(QUOTIENT)),
    arm("beside-product", None, WITH_PRODUCT, PLAIN, Some(PRODUCT)),
    arm("beside-wrong", None, WITH_WRONG, PLAIN, Some(WRONG)),
    arm("beside-random", None, WITH_RANDOM, PLAIN, Some(RANDOM)),
    arm("then-quotient", Some(QUOTIENT), PLAIN, PLAIN, Some(QUOTIENT)),
    arm("then-product", Some(PRODUCT), PLAIN, PLAIN, Some(PRODUCT)),
    arm("then-wrong", Some(WRONG), PLAIN, PLAIN, Some(WRONG)),
    arm("then-random", Some(RANDOM), PLAIN, PLAIN, Some(RANDOM)),
    arm("then-sum", Some(CLEAR_SECOND), PLAIN, PLAIN, Some(CLEAR_SECOND)),
    arm("alone", None, ALONE, ALONE, None),
    arm("order-shift-second", None, SHIFT_SECOND, SHIFT_SECOND, None),
    arm("order-shift-first", None, SHIFT_FIRST, SHIFT_FIRST, None),
    arm("no-rule", None, NO_RULE, NO_RULE, None),
];

/// What of the first phase's weights the second one starts from; the others go back to the run's first ones, and AdamW's
/// moments to 0.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Keep {
    All,
    Table,
    Rest,
}

impl Keep {
    fn named(name: &str) -> Result<Self> {
        match name {
            "all" => Ok(Keep::All),
            "table" => Ok(Keep::Table),
            "rest" => Ok(Keep::Rest),
            other => Err(format!("--keep takes all, table or rest, not {other}").into()),
        }
    }

    /// `learned` with what is not kept from `first`; the table is the first `table` weights.
    fn weights(self, learned: &[f32], first: &[f32], table: usize) -> Vec<f32> {
        let (rows, rest) = match self {
            Keep::All => (learned, learned),
            Keep::Table => (learned, first),
            Keep::Rest => (first, learned),
        };
        [&rows[..table], &rest[table..]].concat()
    }
}

struct Options {
    cap: usize,
    tail: usize,
    first: usize,
    around: Option<[usize; 2]>,
    label: Option<String>,
    letters: Option<Letters>,
    keep: Option<Keep>,
}

fn save(directory: &Path, update: usize, weights: &[f32]) -> Result<()> {
    let bytes: Vec<u8> = weights.iter().flat_map(|weight| weight.to_le_bytes()).collect();
    Ok(std::fs::write(directory.join(format!("weights-{update}.f32")), bytes)?)
}

fn train(cuda: &Cuda, arm: &Arm, seed: u64, options: &Options, directory: &Path) -> Result<String> {
    let shape = Shape::new(128, 4, 128, 4).check()?;
    std::fs::create_dir_all(directory)?;
    let commit = std::process::Command::new("git").args(["rev-parse", "HEAD"]).output()?.stdout;
    std::fs::write(directory.join("commit.txt"), commit)?;
    let command: Vec<String> = std::env::args().collect();
    std::fs::write(directory.join("command.txt"), format!("{}\n", command.join(" ")))?;
    let name = shape.activation.name();
    std::fs::write(
        directory.join("shape.txt"),
        format!(
            "width 128 heads 4 ffn 128 layers 4 tokens 97 positions 3 activation {name} seed {seed} hide {HIDDEN}\n"
        ),
    )?;
    let (data, tables) = (Divide::hiding(seed, HIDDEN), Tables::new());
    let mut run = Run {
        seed,
        batch: BATCH,
        updates: UPDATES,
        longer: 0,
        warmup: None,
        rate: 1e-2,
        decay: 1e-2,
        decay_until: usize::MAX,
        then: Then::Nothing,
        fewer: None,
        order: seed,
        from: 0,
        trainer: Trainer::Fused,
    };
    let mut weights = initial(seed as u32, shape);
    if let Some(letters) = options.letters {
        letters.write(&mut weights, shape, seed);
    }
    let mut model = Recipe::new(cuda, shape, &weights, BATCH, SCORE_WINDOWS, EVERY)?.with_trainer(Trainer::Fused);
    let others = data.held.len() - data.hidden.len();
    let windows = |rows: &[Row], make: Make| -> Vec<Window> {
        rows.iter().take(SAMPLE).enumerate().map(|(at, &row)| make(&tables, row, at)).collect()
    };
    let samples = [&data.seen[..], &data.held[..others], &data.hidden[..]].map(|rows| windows(rows, arm.scored));
    // The pairs `(a, b)` for a question at `b`, held-out triples for one at `c`.
    let at_shift = |make: Make| make(&tables, data.seen[0], 0).1[2] != NONE;
    let beside = arm.beside.map(|make| windows(if at_shift(make) { &data.held[..others] } else { &data.pairs }, make));
    let first = if arm.first.is_some() { options.first } else { 0 };
    let mut log = format!("# arm {}, seed {seed}, first phase {first} updates, cap {}\n", arm.name, options.cap);
    let (mut left, mut passed, mut half) = (None::<usize>, None::<usize>, None::<usize>);
    let (start, mut update) = (Instant::now(), 0);
    // The models of the last `SPAN` updates before the exit, and of all after it.
    let mut kept: Vec<(usize, Vec<f32>)> = Vec::new();
    while update < options.cap && left.is_none_or(|left| update < left + options.tail) {
        if let Some(keep) = options.keep.filter(|_| first > 0 && update == first) {
            let mixed = keep.weights(&model.weights()?, &weights, shape.q(0));
            model = Recipe::new(cuda, shape, &mixed, BATCH, SCORE_WINDOWS, EVERY)?.with_trainer(Trainer::Fused);
            run.from = first;
        }
        let make = arm.first.filter(|_| update < first).unwrap_or(arm.then);
        let (tokens, targets, hyper) =
            run.windows(data.seen.len(), |index| make(&tables, data.seen[index], index), update, EVERY);
        model.load(&tokens, &targets, &hyper)?;
        for slot in 0..EVERY {
            model.update(slot)?;
            update += 1;
            if options.around.is_some_and(|[_, every]| update.is_multiple_of(every)) {
                kept.push((update, model.weights()?));
            }
        }
        let train = model.train_loss()? / (EVERY * BATCH) as f64;
        let [seen, held, hidden] = [0, 1, 2].map(|at| rated(&mut model, &samples[at]));
        let ((seen_loss, seen), (held_loss, held), (hidden_loss, hidden)) = (seen?, held?, hidden?);
        write!(
            log,
            "{update:6}  train {train:.4}  seen {seen_loss:.4} acc {seen:.4}  held-out {held_loss:.4} acc {held:.4}  pairs {hidden_loss:.4} acc {hidden:.4}"
        )?;
        if let Some(beside) = &beside {
            let (loss, share) = rated(&mut model, beside)?;
            write!(log, "  beside {loss:.4} acc {share:.4}")?;
        }
        writeln!(log, "  {:6.1} s", start.elapsed().as_secs_f64())?;
        if update > first {
            left = left.or((held_loss < LEFT).then_some(update));
            passed = passed.or((held >= 0.04).then_some(update));
            half = half.or((held >= 0.5).then_some(update));
        }
        if let (Some([span, _]), None) = (options.around, left) {
            kept.retain(|(at, _)| at + span >= update);
        }
    }
    let told = |at: Option<usize>| at.map_or("never".to_string(), |at| at.to_string());
    kept.retain(|(at, _)| *at != update);
    kept.push((update, model.weights()?));
    kept.iter().try_for_each(|(at, weights)| save(directory, *at, weights))?;
    let line = format!(
        "{} seed {seed} first {first} left {} passed {} half {} ran {update}",
        arm.name,
        told(left),
        told(passed),
        told(half)
    );
    writeln!(log, "{line}")?;
    std::fs::write(directory.join("train.log"), log)?;
    Ok(line)
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let [name, seeds, rest @ ..] = args else {
        return Err("usage: why division-first train ARM SEED,SEED... [--cap N] [--tail N] [--first N] [--around SPAN:EVERY] [--table T] [--keep K] [--label L]".into());
    };
    let known = || ARMS.map(|arm| arm.name).join(", ");
    let arm = ARMS.iter().find(|arm| arm.name == name).ok_or_else(|| format!("no arm {name}: {}", known()))?;
    let mut options =
        Options { cap: 40_000, tail: 2_000, first: 5_000, around: None, label: None, letters: None, keep: None };
    for pair in rest.chunks(2) {
        let [option, value] = pair else { return Err(format!("{} needs a value", pair[0]).into()) };
        match option.as_str() {
            "--cap" => options.cap = value.parse()?,
            "--tail" => options.tail = value.parse()?,
            "--first" => options.first = value.parse()?,
            "--label" => options.label = Some(value.clone()),
            "--table" => options.letters = Some(Letters::named(value)?),
            "--keep" => options.keep = Some(Keep::named(value)?),
            "--around" => {
                let numbers: Vec<usize> = value.split(':').map(str::parse).collect::<std::result::Result<_, _>>()?;
                options.around = Some(numbers.try_into().map_err(|_| "--around takes SPAN:EVERY")?);
            }
            other => return Err(format!("unknown option {other}").into()),
        }
    }
    if options.first % EVERY != 0 || options.cap % EVERY != 0 {
        return Err(format!("--first and --cap take multiples of {EVERY}").into());
    }
    let cuda = Cuda::new()?;
    let root = PathBuf::from("runs/why/division-first").join(options.label.as_deref().unwrap_or(arm.name));
    for seed in seeds.split(',') {
        let seed: u64 = seed.parse()?;
        println!("{}", train(&cuda, arm, seed, &options, &root.join(format!("s{seed}")))?);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What is kept is the first phase's, and the rest is the start's.
    #[test]
    fn keeping_takes_the_parts_it_names() {
        let (learned, first) = ([1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]);
        assert_eq!(Keep::All.weights(&learned, &first, 1), learned);
        assert_eq!(Keep::Table.weights(&learned, &first, 1), [1.0, -2.0, -3.0]);
        assert_eq!(Keep::Rest.weights(&learned, &first, 1), [-1.0, 2.0, 3.0]);
    }

    /// Every arm shows and asks what its name says, on one triple: 6 / 3 + 5 = 7.
    #[test]
    fn the_arms_change_what_they_say() {
        let (tables, row) = (Tables::new(), [6, 3, 5, 7]);
        let of = |name: &str| ARMS.iter().find(|arm| arm.name == name).unwrap();
        let table = tables.random(row);
        let expected: [(&str, Window); 14] = [
            ("plain", ([6, 3, 5], [NONE, NONE, 7])),
            ("clear-first", ([2, 3, 5], [NONE, NONE, 7])),
            ("clear-second", ([6, 2, 5], [NONE, NONE, 7])),
            ("product-first", ([18, 3, 5], [NONE, NONE, 7])),
            ("beside-quotient", ([6, 3, 5], [NONE, 2, 7])),
            ("beside-product", ([6, 3, 5], [NONE, 18, 7])),
            // 6 / 9 = 33, as 9 · 33 = 297 = 6 + 3 · 97.
            ("wrong-first", ([33, 3, 5], [NONE, NONE, 7])),
            ("beside-wrong", ([6, 3, 5], [NONE, 33, 7])),
            ("beside-random", ([6, 3, 5], [NONE, table, 7])),
            ("then-quotient", ([6, 3, 5], [NONE, NONE, 7])),
            ("alone", ([6, 3, 5], [NONE, NONE, 2])),
            ("order-shift-second", ([6, 5, 3], [NONE, NONE, 7])),
            ("order-shift-first", ([5, 6, 3], [NONE, NONE, 7])),
            ("no-rule", ([6, 3, 5], [NONE, NONE, (table + 5) % 97])),
        ];
        for (name, window) in expected {
            assert_eq!((of(name).then)(&tables, row, 1), window, "{name}");
        }
        let first = |name: &str| (of(name).first.unwrap())(&tables, row, 1);
        assert_eq!(first("then-quotient"), ([6, 3, 5], [NONE, 2, NONE]));
        assert_eq!(first("then-product"), ([6, 3, 5], [NONE, 18, NONE]));
        assert_eq!(first("then-wrong"), ([6, 3, 5], [NONE, 33, NONE]));
        assert_eq!(first("then-random"), ([6, 3, 5], [NONE, table, NONE]));
        assert_eq!(first("then-sum"), ([6, 2, 5], [NONE, NONE, 7]));
        // One in 64 is asked the quotient.
        let some = |at: usize| (of("beside-some").then)(&tables, row, at).1[1];
        assert_eq!((some(0), some(1), some(64)), (2, NONE, 2));
        // The table without a rule has each number 96 times.
        let mut counts = [0; P];
        tables.random.iter().for_each(|&number| counts[number as usize] += 1);
        assert_eq!(counts, [P - 1; P]);
    }
}
