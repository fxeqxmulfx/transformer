//! `why division-first train ARM SEED,SEED... [--cap N] [--tail N] [--first N] [--around SPAN:EVERY] [--table T] [--keep K] [--rest DIR]
//! [--from DIR:UPDATE] [--freeze table] [--cap-characters SHARE] [--label L]`: the
//! plain recipe of `capri_milli_convergence` (4 blocks, 2,048 windows an update, rate and decay 0.01, 500 pairs `(x, c)` hidden,
//! the schedule of 441,047 updates) with other windows, see `arms.rs`. The first weights, the halves and the triples drawn for each
//! update are those of `recipe --seed SEED`, and the arm `plain` is that run bit for bit.
//!
//! A run stops `--tail` updates (2,000) after it left the standstill, the first report with a held-out loss below
//! [`LEFT`], or at `--cap` (40,000). `--first` is the length of the first phase of the arms that have one (5,000). The weights at its end and the last ones
//! are saved, and with `--around` those of every `EVERY` updates from `SPAN` before the exit on. `--table characters`, `shuffled` or
//! `waves` starts from a table with those in its rows, see `letters.rs`.
//!
//! `--keep all`, `table` or `rest` is what of the first phase the second one starts from, the other weights being the first ones
//! again, or those of `DIR/sSEED` at that update with `--rest DIR`, and the moments 0; `dealt` and `powered` keep the table with its rows at other numbers, see [`Keep`].
//! `--from DIR:UPDATE` starts at that update from the weights of `DIR/sSEED`, the moments 0; an arm with a first phase starts so at its end.
//! `--freeze table` holds the table at its start.
//!
//! `--cap-characters SHARE` takes from the table's rows, every [`CAPPED`] updates, what a character of the nonzero numbers has of their power beyond that share, see
//! `letters.rs`. Then the seed is trained once more, into `LABEL-control`, and the very same parts are taken at the same updates, each from the row of another number.

use super::arms::{ARMS, Arm, Make, Tables, Window, names};
use super::letters::{Letters, beyond, spectra, take};
use crate::data::{Divide, Random, Row, initial};
use crate::drift::saved;
use crate::model::{P, Shape};
use crate::recipe::{NONE, Recipe, Trainer};
use crate::spectral::ORDER;
use crate::{EVERY, Result, Run, SAMPLE, SCORE_WINDOWS, Then, rated};
use kernite_cuda::Cuda;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

const BATCH: usize = 2048;
pub(super) const HIDDEN: usize = 500;
/// 2,000 epochs of 451,632 triples.
const UPDATES: usize = 441_047;
/// The updates between two looks at the table of a run with capped characters.
const CAPPED: usize = 50;
/// The held-out loss below which a run has left the standstill. Knowing that `q = c` for `a = 0` and which pairs `(x, c)` are hidden, 500 of
/// 9,409, and nothing of `x` gives `96 / 97 · ln 90.8 = 4.463`; learning triples by rote only raises it. A run at 4.45 may still have
/// learned next to nothing of `x`, and `tables.rs` has a stricter mark beside it.
pub(super) const LEFT: f64 = 4.45;

/// What of the first phase's weights the second one starts from; the others are taken from elsewhere, and AdamW's
/// moments go back to 0.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Keep {
    All,
    Table,
    Rest,
    /// The table, its rows dealt to the nonzero numbers in another order.
    Dealt,
    /// The table, the row of `n` given to `n⁵`, which takes characters to characters.
    Powered,
}

impl Keep {
    fn named(name: &str) -> Result<Self> {
        match name {
            "all" => Ok(Keep::All),
            "table" => Ok(Keep::Table),
            "rest" => Ok(Keep::Rest),
            "dealt" => Ok(Keep::Dealt),
            "powered" => Ok(Keep::Powered),
            other => Err(format!("--keep takes all, table, rest, dealt or powered, not {other}").into()),
        }
    }

    /// `learned` with what is not kept from `other`; the table is the first `table` weights, a row for each number.
    fn weights(self, learned: &[f32], other: &[f32], table: usize) -> Vec<f32> {
        let (rows, rest) = match self {
            Keep::All => (learned, learned),
            Keep::Table | Keep::Dealt | Keep::Powered => (learned, other),
            Keep::Rest => (other, learned),
        };
        let mut out = [&rows[..table], &rest[table..]].concat();
        let to: Vec<usize> = match self {
            Keep::Dealt => names().into_iter().map(|name| name as usize).collect(),
            Keep::Powered => (0..P).map(|number| number.pow(5) % P).collect(),
            _ => return out,
        };
        let width = table / P;
        (0..P).for_each(|number| out[to[number] * width..][..width].copy_from_slice(&rows[number * width..][..width]));
        out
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
    rest: Option<PathBuf>,
    from: Option<(PathBuf, usize)>,
    freeze: bool,
    most: Option<f64>,
}

/// The parts taken from the table's rows at an update, a row for each logarithm.
type Taken = Vec<(usize, Vec<Vec<f64>>)>;

/// What is done to the table's rows during a run.
enum Hand<'a> {
    Off,
    /// The characters are held at this share, and what was taken is written down.
    Cap(f64, &'a mut Taken),
    /// What another run lost is taken here, each part from the row of another number.
    Deal(&'a Taken),
}

impl Hand<'_> {
    /// Takes the parts due at `update`, and says what share of the rows' centered power they were.
    fn touch(&mut self, model: &mut Recipe, shape: Shape, update: usize, seed: u64) -> Result<f64> {
        let mut order: Vec<usize> = (0..ORDER).collect();
        let mut weights = match self {
            Hand::Off => return Ok(0.0),
            _ => model.weights()?,
        };
        let share = match self {
            Hand::Off => return Ok(0.0),
            Hand::Cap(most, taken) => {
                let (parts, share) = beyond(&weights, shape, *most);
                take(&mut weights, shape, &parts, &order);
                taken.push((update, parts));
                share
            }
            Hand::Deal(taken) => {
                let Some((_, parts)) = taken.iter().find(|(at, _)| *at == update) else { return Ok(0.0) };
                Random(seed ^ 0x6465616c74000001).shuffle(&mut order);
                take(&mut weights, shape, parts, &order);
                0.0
            }
        };
        let (first, second) = model.moments()?;
        model.resume(&weights, &first, &second)?;
        Ok(share)
    }
}

fn save(directory: &Path, update: usize, weights: &[f32]) -> Result<()> {
    let bytes: Vec<u8> = weights.iter().flat_map(|weight| weight.to_le_bytes()).collect();
    Ok(std::fs::write(directory.join(format!("weights-{update}.f32")), bytes)?)
}

fn train(cuda: &Cuda, arm: &Arm, seed: u64, options: &Options, directory: &Path, mut hand: Hand) -> Result<String> {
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
    let start = |weights: &[f32]| -> Result<Recipe> {
        let mut model = Recipe::new(cuda, shape, weights, BATCH, SCORE_WINDOWS, EVERY)?.with_trainer(Trainer::Fused);
        if options.freeze {
            model.freeze(0..shape.q(0));
        }
        Ok(model)
    };
    let of_seed = |root: &Path, update: usize| saved(&root.join(format!("s{seed}")), shape, update);
    let mut weights = initial(seed as u32, shape);
    if let Some(letters) = options.letters {
        letters.write(&mut weights, shape, seed);
    }
    let mut update = 0;
    let mut model = match &options.from {
        Some((root, at)) => {
            (run.from, update) = (*at, *at);
            start(&of_seed(root, *at)?)?
        }
        None => start(&weights)?,
    };
    let others = data.held.len() - data.hidden.len();
    // The first windows that are asked anything.
    let windows = |rows: &[Row], make: Make| -> Vec<Window> {
        let all = rows.iter().enumerate().map(|(at, &row)| make(&tables, row, at));
        all.filter(|(_, asked)| asked.iter().any(|&one| one != NONE)).take(SAMPLE).collect()
    };
    let samples = [&data.seen[..], &data.held[..others], &data.hidden[..]].map(|rows| windows(rows, arm.scored));
    // The pairs `(a, b)` for a question at `b`, held-out triples for one at `c`.
    let at_shift = |make: Make| make(&tables, data.seen[0], 0).1[2] != NONE;
    let beside = arm.beside.map(|make| windows(if at_shift(make) { &data.held[..others] } else { &data.pairs }, make));
    let first = if arm.first.is_some() { options.first } else { 0 };
    let mut log =
        format!("# arm {}, seed {seed}, first phase {first} updates, cap {}, from {update}\n", arm.name, options.cap);
    let (mut left, mut passed, mut half) = (None::<usize>, None::<usize>, None::<usize>);
    let started = Instant::now();
    // The models of the last `SPAN` updates before the exit, and of all after it.
    let mut kept: Vec<(usize, Vec<f32>)> = Vec::new();
    while update < options.cap && left.is_none_or(|left| update < left + options.tail) {
        if first > 0 && update == first {
            let learned = model.weights()?;
            save(directory, update, &learned)?;
            if let Some(keep) = options.keep {
                let rest = options.rest.as_ref().map(|root| of_seed(root, first)).transpose()?;
                model = start(&keep.weights(&learned, rest.as_ref().unwrap_or(&weights), shape.q(0)))?;
                run.from = first;
            }
        }
        let make = arm.first.filter(|_| update < first).unwrap_or(arm.then);
        let (tokens, targets, hyper) =
            run.windows(data.seen.len(), |index| make(&tables, data.seen[index], index), update, EVERY);
        model.load(&tokens, &targets, &hyper)?;
        let mut gone = 0.0;
        for slot in 0..EVERY {
            model.update(slot)?;
            update += 1;
            if update.is_multiple_of(CAPPED) {
                gone += hand.touch(&mut model, shape, update, seed)?;
            }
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
        if !matches!(hand, Hand::Off) {
            let characters = &spectra(&model.weights()?, shape)[0];
            let (at, share) = characters.iter().enumerate().max_by(|one, other| one.1.total_cmp(other.1)).unwrap();
            write!(log, "  character {} {share:.4} taken {gone:.5}", at + 1)?;
        }
        writeln!(log, "  {:6.1} s", started.elapsed().as_secs_f64())?;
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
        return Err("usage: why division-first train ARM SEED,SEED... [--cap N] [--tail N] [--first N] [--around SPAN:EVERY] [--table T] [--keep K] [--rest DIR] [--from DIR:UPDATE] [--freeze table] [--cap-characters SHARE] [--label L]".into());
    };
    let known = || ARMS.map(|arm| arm.name).join(", ");
    let arm = ARMS.iter().find(|arm| arm.name == name).ok_or_else(|| format!("no arm {name}: {}", known()))?;
    let mut options = Options {
        cap: 40_000,
        tail: 2_000,
        first: 5_000,
        around: None,
        label: None,
        letters: None,
        keep: None,
        rest: None,
        from: None,
        freeze: false,
        most: None,
    };
    for pair in rest.chunks(2) {
        let [option, value] = pair else { return Err(format!("{} needs a value", pair[0]).into()) };
        match option.as_str() {
            "--cap" => options.cap = value.parse()?,
            "--tail" => options.tail = value.parse()?,
            "--first" => options.first = value.parse()?,
            "--label" => options.label = Some(value.clone()),
            "--table" => options.letters = Some(Letters::named(value)?),
            "--keep" => options.keep = Some(Keep::named(value)?),
            "--rest" => options.rest = Some(PathBuf::from(value)),
            "--from" => {
                let (root, update) = value.split_once(':').ok_or("--from takes DIR:UPDATE")?;
                options.from = Some((PathBuf::from(root), update.parse()?));
            }
            "--freeze" if value == "table" => options.freeze = true,
            "--cap-characters" => options.most = Some(value.parse()?),
            "--around" => {
                let numbers: Vec<usize> = value.split(':').map(str::parse).collect::<std::result::Result<_, _>>()?;
                options.around = Some(numbers.try_into().map_err(|_| "--around takes SPAN:EVERY")?);
            }
            _ => return Err(format!("unknown option {option} {value}").into()),
        }
    }
    if options.first % EVERY != 0 || options.cap % EVERY != 0 {
        return Err(format!("--first and --cap take multiples of {EVERY}").into());
    }
    let from = options.from.as_ref().map(|&(_, update)| update);
    if from.is_some_and(|update| update % EVERY != 0 || arm.first.is_some() && update != options.first) {
        return Err("--from takes a report's update, that of the end of the first phase if there is one".into());
    }
    if options.keep.is_none() && options.rest.is_some() || options.keep.is_some() && arm.first.is_none() {
        return Err("--rest is for --keep, and --keep for an arm with a first phase".into());
    }
    let cuda = Cuda::new()?;
    let label = options.label.as_deref().unwrap_or(arm.name);
    let root = PathBuf::from("runs/why/division-first");
    for seed in seeds.split(',') {
        let seed: u64 = seed.parse()?;
        let directory = |label: &str| root.join(label).join(format!("s{seed}"));
        let Some(most) = options.most else {
            println!("{}", train(&cuda, arm, seed, &options, &directory(label), Hand::Off)?);
            continue;
        };
        let mut taken = Taken::new();
        println!("{}", train(&cuda, arm, seed, &options, &directory(label), Hand::Cap(most, &mut taken))?);
        let control = directory(&format!("{label}-control"));
        println!("control {}", train(&cuda, arm, seed, &options, &control, Hand::Deal(&taken))?);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::readout::powers;
    use super::*;

    /// What is kept is the first phase's, and the rest is the start's.
    #[test]
    fn keeping_takes_the_parts_it_names() {
        let row = |first: f32| -> Vec<f32> { (0..=2 * P).map(|at| first * (1 + at) as f32).collect() };
        let (learned, first, table) = (row(1.0), row(-1.0), 2 * P);
        assert_eq!(Keep::All.weights(&learned, &first, table), learned);
        assert_eq!(Keep::Table.weights(&learned, &first, table), [&learned[..table], &first[table..]].concat());
        assert_eq!(Keep::Rest.weights(&learned, &first, table), [&first[..table], &learned[table..]].concat());
        let powered = Keep::Powered.weights(&learned, &first, table);
        // 2⁵ = 32, and 0 and 1 stay.
        assert_eq!((&powered[..4], &powered[64..66], powered[table]), (&learned[..4], &learned[4..6], first[table]));
        let mut dealt = Keep::Dealt.weights(&learned, &first, table);
        assert_ne!(dealt[..table], learned[..table]);
        dealt[..table].sort_by(f32::total_cmp);
        assert_eq!(dealt[..table], learned[..table]);
    }

    /// The logarithms run through all numbers but 0, so a part of the rows is taken from every one of them once.
    #[test]
    fn the_powers_are_the_nonzero_numbers() {
        let mut powers = powers();
        powers.sort_unstable();
        assert!(powers.into_iter().eq(1..P));
    }
}
