//! The track `feedback-loop` of `experiments/capri_milli_convergence`: is the ripening of the table a loop between it and
//! the clock? The loop has two arms: a larger clock leaves the table less to do, and a table that does less leaves
//! the clock more room. This cuts the first one, by a loss in which the clock is pushed as always and
//! everything else sees a clock of the experimenter's choice; see `feedback_loop/cut.rs`.
//!
//! `why feedback-loop cut DIR UPDATE OUT.jsonl ORDER LIMIT CONDITION...`: from the model that `recipe --save DIR` wrote
//! at `UPDATE`, one run for each condition, on the batches of `ORDER`, with the moments at 0 at the start, at the peak rate and the decay of the
//! recipe. A condition `KIND:SIZE:LENGTH` is `LENGTH` updates under the cut, a multiple of 250, and then plain training until a
//! report has half of the hidden pairs right, or until `LIMIT` updates after `UPDATE`. The kinds, with `reference` the
//! clock of the model at `UPDATE`:
//!
//! - `own`: nothing is changed. `own:0:0` is plain training, and `own:0:N` runs `N` updates through this file's loss, a check.
//! - `clock`: all but the clock sees a clock of `SIZE` times the reference; 0 takes the clock out of its loss.
//! - `shuffled`: the scores that it sees are changed by the same numbers, on shuffled candidates.
//! - `beside`: it sees the clock as it is and `SIZE` times the reference beside it, on shuffled candidates, whatever the clock does.
//! - `burden`: the same for the clock's own push too.
//! - `held`: a spring in the loss holds the network's clock itself, at all 48 frequencies, at `SIZE` times the reference.
//! - `heldbeside`: such a spring puts the reference's numbers, `SIZE` times, into the scores on shuffled candidates and holds them.
//! - `lent`: the spring holds the network's clock at 0, and the loss sees `SIZE` times the reference added from outside.
//! - `unseen`: the spring holds the network's clock at `SIZE` times the reference, and the loss sees the scores without any clock.
//! - `lead`: all but the clock sees the answer's score higher by `SIZE`.
//!
//! `KIND:SIZE:LENGTH:SPRING` gives the spring's strength.
//!
//! A line of `OUT.jsonl` for each run has the reports, every 250 updates, and the updates at which the hidden pairs pass 10% and
//! 50%, on a line between two reports. `wait` counts the first from the end of the cut. The model at the end of the cut goes to a
//! directory beside `OUT.jsonl` if it is named by `save=NAME` before the conditions. `until=SHARE` before them ends a run at that share
//! of the hidden pairs in place of half: with 0.1 the wait is the same and the run shorter.
//!
//! `why feedback-loop speed DIR UPDATE`: updates a second of the plain trainer and under the cut.
//!
//! `why feedback-loop outcome OUT.jsonl...`: the ripening rates of the cuts; see `feedback_loop/outcome.rs`.
//!
//! `why feedback-loop waves DIR:UPDATE...`: every frequency of the clock of saved models; see `feedback_loop/waves.rs`.
//!
//! `why feedback-loop parts NAME=DIR:UPDATE...`: the scores of saved models by classes of waves; see `feedback_loop/parts.rs`.
//!
//! `why feedback-loop pace OUT.jsonl...`: with which power of the clock the ripening goes; see `feedback_loop/pace.rs`.

mod cut;
mod outcome;
mod pace;
mod parts;
mod waves;

use crate::Result;
use crate::Run;
use crate::data::{Divide, Row};
use crate::drift::{CHUNK, Readings, Training, WINDOWS, opened, saved};
use crate::model::P;
use crate::recipe::{Recipe, Trainer};
use cut::{Profile, Shown, Waves};
use kernite_cuda::Cuda;
use serde_json::{Value, json};
use std::io::Write;
use std::path::Path;
use std::time::Instant;

/// The rate and the decay of the recipe.
const RATE: f64 = 1e-2;
const DECAY: f64 = 1e-2;
/// Triples of each set that a report scores, and those that the reference clock is read off.
const SAMPLE: usize = 8192;
const REFERENCE: usize = 65_536;
/// Windows of one pass that scores.
const SCORED: usize = 4096;
/// The clock's frequencies that are followed.
const FOLLOWED: usize = 8;
/// The strength of the springs unless a condition gives one.
const SPRING: f64 = 0.05;

const KINDS: [&str; 10] =
    ["own", "clock", "shuffled", "beside", "burden", "held", "heldbeside", "lent", "unseen", "lead"];

#[derive(Clone, PartialEq, Debug)]
struct Condition {
    kind: String,
    size: f64,
    length: usize,
    /// The strength of the spring of `held`, `heldbeside`, `lent` and `unseen`.
    spring: f64,
}

impl Condition {
    fn read(text: &str) -> Result<Self> {
        let (kind, size, length, spring) = match text.split(':').collect::<Vec<_>>()[..] {
            [kind, size, length] => (kind, size, length, SPRING),
            [kind, size, length, spring] => (kind, size, length, spring.parse()?),
            _ => return Err(format!("why feedback-loop: {text} is not KIND:SIZE:LENGTH[:SPRING]").into()),
        };
        let condition = Self { kind: kind.into(), size: size.parse()?, length: length.parse()?, spring };
        if !KINDS.contains(&kind)
            || !condition.length.is_multiple_of(CHUNK)
        {
            return Err(format!("why feedback-loop: no condition {text}").into());
        }
        Ok(condition)
    }

    fn springs(&self) -> bool {
        ["held", "heldbeside", "lent", "unseen"].contains(&self.kind.as_str())
    }

    /// How many times the reference the spring holds the network's clock to, if it does.
    fn held(&self) -> Option<f64> {
        match self.kind.as_str() {
            "held" | "unseen" => Some(self.size),
            "lent" => Some(0.0),
            _ => None,
        }
    }

    fn shown(&self, reference: &Profile) -> Shown {
        let clock = reference.map(|value| self.size * value);
        match self.kind.as_str() {
            "clock" => Shown::Clock(clock),
            "shuffled" => Shown::Shuffled(clock),
            "beside" => Shown::Beside(clock),
            "burden" => Shown::Burden(clock),
            "held" => Shown::Held(clock, self.spring),
            "heldbeside" => Shown::HeldBeside(clock, self.spring),
            "lent" => Shown::Lent(clock, self.spring),
            "unseen" => Shown::Unseen(clock, self.spring),
            "lead" => Shown::Lead(self.size),
            _ => Shown::Own,
        }
    }
}

/// The rows of scores of `rows`, from their answers on.
fn turned_scores(model: &mut Recipe, rows: &[Row]) -> Result<Vec<f32>> {
    let windows: Vec<[u32; 3]> = rows.iter().map(|&[a, b, c, _]| [a, b, c]).collect();
    let answers: Vec<u32> = rows.iter().map(|row| row[3]).collect();
    Ok(cut::turned(&model.last_logits(&windows)?, &answers))
}

/// The share of the rows whose answer has the highest score.
fn right(rows: &[f32]) -> f64 {
    let one = |row: &&[f32]| row[1..].iter().all(|&other| other < row[0]);
    rows.chunks(P).filter(one).count() as f64 / (rows.len() / P) as f64
}

/// What a report reads of the model.
struct Report {
    seen: f64,
    hidden: f64,
    /// The root mean square of the clock at the frequencies followed and at all, and the amplitudes of all.
    clock: f64,
    whole: f64,
    amplitudes: Vec<f64>,
    /// The spike of the seen triples, `97 / 2` times the background.
    spike: f64,
    /// The root mean square of what the seen rows have beside their mean row, nearly all of it the table.
    rest: f64,
    /// The mean score of the answer of the seen and of the hidden triples.
    leads: [f64; 2],
}

fn report(model: &mut Recipe, waves: &Waves, data: &Divide) -> Result<Report> {
    let seen = turned_scores(model, &data.seen[..SAMPLE])?;
    let hidden = turned_scores(model, &data.hidden[..SAMPLE.min(data.hidden.len())])?;
    let mean = cut::profile(&seen);
    let square = |rows: &[f32]| rows.iter().map(|&value| f64::from(value).powi(2)).sum::<f64>() / rows.len() as f64;
    let amplitudes = cut::amplitudes(&mean);
    let (all, background) = (Waves::all(), waves.background(&mean));
    let middle = all.background(&mean);
    Ok(Report {
        seen: right(&seen),
        hidden: right(&hidden),
        clock: cut::size(&waves.clock(&mean)),
        whole: cut::size(&all.clock(&mean)),
        amplitudes: amplitudes.iter().map(|both| both[0] - middle).collect(),
        spike: background * P as f64 / 2.0,
        rest: (square(&seen) - cut::size(&mean).powi(2)).max(0.0).sqrt(),
        leads: [mean[0], cut::profile(&hidden)[0]],
    })
}

impl Report {
    fn line(&self) -> String {
        format!(
            "seen {:.4}  hidden {:.4}  clock {:.3} of {:.3}  spike {:.2}  rest {:.3}  leads {:.2} {:.2}",
            self.seen, self.hidden, self.clock, self.whole, self.spike, self.rest, self.leads[0], self.leads[1]
        )
    }

    fn json(&self, update: usize, losses: [f64; 3]) -> Value {
        let short = |value: f64| (value * 1e4).round() / 1e4;
        json!([
            update,
            short(self.seen),
            short(self.hidden),
            short(self.clock),
            short(self.spike),
            short(self.rest),
            short(self.leads[0]),
            short(self.leads[1]),
            short(losses[0]),
            short(losses[1]),
            short(losses[2]),
            short(self.whole),
            self.amplitudes.iter().map(|&value| short(value)).collect::<Vec<_>>()
        ])
    }
}

/// Where the hidden pairs pass `level` first, on a line between two reports `[update, right]`.
fn crossing(reports: &[[f64; 2]], level: f64) -> Option<f64> {
    if reports.first()?[1] >= level {
        return Some(reports[0][0]);
    }
    let pair = reports.windows(2).find(|pair| pair[0][1] < level && pair[1][1] >= level)?;
    let part = (level - pair[0][1]) / (pair[1][1] - pair[0][1]);
    Some(pair[0][0] + part * (pair[1][0] - pair[0][0]))
}

/// What the runs from one model share.
struct Runs<'a> {
    on: &'a Readings<'a>,
    with: &'a Training,
    data: &'a Divide,
    waves: Waves,
    reference: Profile,
    /// The clock at all frequencies, for the springs.
    whole: Profile,
    weights: Vec<f32>,
    update: usize,
    order: u64,
}

impl Runs<'_> {
    fn model(&self) -> Result<Recipe> {
        let model = Recipe::new(self.on.cuda, self.on.shape, &self.weights, WINDOWS, SCORED, CHUNK)?;
        Ok(model.with_trainer(Trainer::Fused))
    }

    /// The updates `done + 1` to `done + CHUNK` after the model at the start, under `shown` if given: the losses of the scores
    /// as they are and as shown, and under a cut the size of the clock in the batches.
    fn train(
        &self,
        model: &mut Recipe,
        done: usize,
        shown: Option<&Shown>,
        shuffles: &[usize],
        springs: bool,
    ) -> Result<[f64; 3]> {
        let run = Run { order: self.order, ..self.with.run };
        self.with.load(model, &run, self.update, done, CHUNK)?;
        let Some(shown) = shown else {
            (0..CHUNK).try_for_each(|slot| model.update(slot))?;
            let loss = model.train_loss()? / (CHUNK * WINDOWS) as f64;
            return Ok([loss, loss, 0.0]);
        };
        let all = Waves::all();
        let waves = if springs { &all } else { &self.waves };
        let mut means = [0.0; 3];
        for slot in 0..CHUNK {
            let step = (self.update + done + slot) as u64;
            let drawn = |window| crate::data::drawn(self.order, step, WINDOWS, window, self.data.seen.len());
            let answers: Vec<u32> = (0..WINDOWS).map(|window| self.data.seen[drawn(window)][3]).collect();
            model.update_by(slot, |scores| {
                let one = cut::cut(waves, shown, shuffles, scores, &answers);
                let values = [one.losses[0], one.losses[1], cut::size(&one.clock)];
                means.iter_mut().zip(values).for_each(|(sum, value)| *sum += value / CHUNK as f64);
                one.cotangents
            })?;
        }
        Ok(means)
    }

    /// One run; its line of `OUT.jsonl`.
    fn run(&self, condition: &Condition, limit: usize, until: f64, save: Option<&Path>) -> Result<Value> {
        let start = Instant::now();
        let mut model = self.model()?;
        let reference = if condition.springs() { &self.whole } else { &self.reference };
        let (shown, shuffles) = (condition.shown(reference), cut::shuffles(self.order));
        let (mut reports, mut lines) = (Vec::new(), Vec::new());
        let mut losses = [0.0; 3];
        let mut done = 0;
        loop {
            let one = report(&mut model, &self.waves, self.data)?;
            if done % 1000 == 0 {
                println!("{done:6}  {}  losses {:.4} {:.4}", one.line(), losses[0], losses[1]);
            }
            reports.push([done as f64, one.hidden]);
            lines.push(one.json(done, losses));
            if done == condition.length
                && let Some(size) = condition.held()
            {
                let wanted = cut::amplitudes(&reference.map(|value| size * value));
                let off = |(one, wanted): (&f64, &[f64; 2])| (one - wanted[0]).abs();
                let off = one.amplitudes.iter().zip(&wanted).map(off).fold(0.0, f64::max);
                println!(
                    "the clock's amplitudes are off by at most {off:.3} at the end of the spring {}",
                    condition.spring
                );
            }
            if done == condition.length
                && let Some(out) = save
            {
                std::fs::create_dir_all(out)?;
                std::fs::copy(self.on.dir.join("shape.txt"), out.join("shape.txt"))?;
                let bytes: Vec<u8> = model.weights()?.iter().flat_map(|weight| weight.to_le_bytes()).collect();
                std::fs::write(out.join(format!("weights-{}.f32", self.update + done)), bytes)?;
            }
            if done >= limit || (done >= condition.length && one.hidden >= until) {
                break;
            }
            losses = self.train(
                &mut model,
                done,
                (done < condition.length).then_some(&shown),
                &shuffles,
                condition.springs(),
            )?;
            done += CHUNK;
        }
        let [tenth, half] = [0.1, 0.5].map(|level| crossing(&reports, level));
        let wait = tenth.map(|at| at - condition.length as f64);
        println!(
            "{}:{}:{}  hidden pairs 10% at {tenth:.0?}, 50% at {half:.0?}, wait {wait:.0?}, {:.1} s",
            condition.kind,
            condition.size,
            condition.length,
            start.elapsed().as_secs_f64()
        );
        Ok(json!({"model": self.on.dir, "update": self.update, "order": self.order, "kind": condition.kind,
            "size": condition.size, "spring": condition.spring, "length": condition.length, "limit": limit, "tenth": tenth, "half": half, "wait": wait,
            "frequencies": self.waves.frequencies, "reference": cut::size(&self.reference), "updates": done, "reports": lines}))
    }
}

/// The run's data, its clock at `update` and the frequencies of that.
fn runs<'a>(on: &'a Readings<'a>, with: &'a Training, data: &'a Divide, update: usize, order: u64) -> Result<Runs<'a>> {
    let weights = saved(on.dir, on.shape, update)?;
    let mut model = Recipe::new(on.cuda, on.shape, &weights, WINDOWS, SCORED, CHUNK)?;
    let mean = cut::profile(&turned_scores(&mut model, &data.seen[..REFERENCE])?);
    let waves = Waves::of(&mean, FOLLOWED);
    let (reference, amplitudes, background) = (waves.clock(&mean), cut::amplitudes(&mean), waves.background(&mean));
    println!(
        "{} at {update}: clock {:.3}, background {background:.4}, its amplitudes above it",
        on.dir.display(),
        cut::size(&reference)
    );
    let mut order_of: Vec<usize> = (1..=cut::FREQUENCIES).collect();
    order_of.sort_by(|a, b| amplitudes[b - 1][0].total_cmp(&amplitudes[a - 1][0]));
    let shown = |&frequency: &usize| {
        let [cosine, sine] = amplitudes[frequency - 1];
        format!("{frequency}: {:.3} {sine:.3}  ", cosine - background)
    };
    println!("{}", order_of[..12].iter().map(shown).collect::<String>());
    println!("the last {}", order_of[45..].iter().map(shown).collect::<String>());
    let whole = Waves::all().clock(&mean);
    Ok(Runs { on, with, data, waves, reference, whole, weights, update, order })
}

fn speed(runs: &Runs) -> Result<()> {
    let mut model = runs.model()?;
    let shown = Shown::Clock([0.0; P]);
    for (name, shown) in [("plain", None), ("cut", Some(&shown)), ("plain", None), ("cut", Some(&shown))] {
        let start = Instant::now();
        (0..4).try_for_each(|chunk| runs.train(&mut model, chunk * CHUNK, shown, &[], false).map(|_| ()))?;
        println!("{name}: {:.0} updates a second", (4 * CHUNK) as f64 / start.elapsed().as_secs_f64());
    }
    Ok(())
}

pub fn run(args: &[String]) -> Result<()> {
    if let [mode, files @ ..] = args {
        match mode.as_str() {
            "outcome" => return outcome::outcome(files),
            "waves" => return waves::waves(files),
            "parts" => return parts::parts(files),
            "pace" => return pace::pace(files),
            _ => {}
        }
    }
    let usage = "usage: why feedback-loop cut DIR UPDATE OUT.jsonl ORDER LIMIT [save=NAME] [until=SHARE] KIND:SIZE:LENGTH... | speed DIR UPDATE | outcome OUT.jsonl... | waves DIR:UPDATE... | parts NAME=DIR:UPDATE... | pace OUT.jsonl...";
    let [mode, dir, update, rest @ ..] = args else { return Err(usage.into()) };
    let cuda = Cuda::new()?;
    let (on, with) = opened(&cuda, Path::new(dir), RATE, DECAY)?;
    let seed = crate::analysis::shape_of(on.dir)?.1;
    let data = Divide::hiding(seed, crate::analysis::hidden_of(on.dir)?);
    let update = update.parse()?;
    match (mode.as_str(), rest) {
        ("cut", [out, order, limit, conditions @ ..]) => {
            let save = conditions.first().and_then(|text| text.strip_prefix("save="));
            let conditions = &conditions[usize::from(save.is_some())..];
            let until = conditions.first().and_then(|text| text.strip_prefix("until="));
            let conditions = &conditions[usize::from(until.is_some())..];
            let until = until.map_or(Ok(0.5), str::parse)?;
            let conditions = conditions.iter().map(|text| Condition::read(text)).collect::<Result<Vec<_>>>()?;
            let (order, limit) = (order.parse()?, limit.parse()?);
            let runs = runs(&on, &with, &data, update, order)?;
            let out = Path::new(out);
            for one in &conditions {
                let name = |name| format!("{name}-{}-{}-{}", one.kind, one.size, one.length);
                let save = save.map(|text| out.with_file_name(name(text)));
                let line = runs.run(one, limit, until, save.as_deref())?;
                writeln!(std::fs::OpenOptions::new().create(true).append(true).open(out)?, "{line}")?;
            }
            Ok(())
        }
        ("speed", []) => speed(&runs(&on, &with, &data, update, seed)?),
        _ => Err(usage.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_crossing_is_on_the_line_between_two_reports() {
        let reports = [[0.0, 0.01], [250.0, 0.05], [500.0, 0.25], [750.0, 0.2], [1000.0, 0.8]];
        assert_eq!(crossing(&reports, 0.1), Some(312.5));
        assert_eq!(crossing(&reports, 0.5), Some(875.0));
        assert_eq!(crossing(&reports, 0.9), None);
    }

    #[test]
    fn the_right_rows_are_those_with_the_answer_first() {
        let mut rows = vec![0.0; 3 * P];
        (rows[0], rows[P + 5], rows[2 * P]) = (1.0, 1.0, 2.0);
        assert!((right(&rows) - 2.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn a_condition_is_read() {
        let condition = Condition { kind: "clock".into(), size: 0.5, length: 1000, spring: SPRING };
        assert_eq!(Condition::read("clock:0.5:1000").unwrap(), condition);
        assert!(Condition::read("clock:0.5:100").is_err() && Condition::read("clocks:1:250").is_err());
    }
}
