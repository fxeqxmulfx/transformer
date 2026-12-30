//! AdamW for capri-micro, the capri-norm stack of mask 675 (v2: mask 643 with SiLU, in FP32), at
//! any residual and FFN width of the layer-by-layer engine. A trial is a setting of AdamW and a budget of epochs. Each of its seeds
//! trains from its own weights and minibatches, on its own division split or on the fixed split of
//! a task, scores all the held-out equations after every epoch, and stops at the first epoch
//! without a mistake.
use crate::adamw_plan::AdamWPlan;
use crate::data::{BATCH, HALF, P, Sampler, Split};
use crate::engine::{Engine, projected_initial_in, projected_parameters_in};
use crate::random::Random;
use crate::{AdamW, Arm, Placement, Result};
pub(crate) use initializations::{SEEDS, run_initializations};
use std::collections::{HashMap, HashSet};
use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::num::NonZeroU16;
use std::path::Path;
use std::time::Instant;
pub(crate) use task::Task;

/// The updates of a division epoch: nine batches of 512 and one of 48.
pub(crate) const UPDATES: u32 = HALF.div_ceil(BATCH) as u32;
/// The model that step 12 of the normalization order selects.
pub(crate) const CAPRI_NORM: Placement = Placement(675);
/// Capri-Micro v2: mask 675 without the RMSNorm after the activation, so that one norm, after
/// Down, remains in each block: `x + g · RMSNorm(Down · SiLU(Up · x))`.
pub(crate) const CAPRI_MICRO_V2: Placement = Placement(643);
const HEADER: &str = "schedule,epochs,lr,wd,embedding_wd,beta1,beta2,epsilon,seed,first99,first100,best_epoch,best_correct,last_epoch,seconds,curve";

/// AdamW and its schedule, over a budget of epochs.
#[derive(Clone, PartialEq)]
pub(crate) struct Trial {
    schedule: String,
    epochs: u32,
    lr: f64,
    wd: f32,
    embedding_wd: f32,
    beta1: f64,
    beta2: f64,
    epsilon: f32,
}

impl Trial {
    /// `SCHEDULE,EPOCHS,LR,WD,EMBEDDING_WD,BETA1,BETA2,EPSILON`, as a row of the table starts.
    pub fn parse(text: &str) -> Result<Self> {
        let fields: Vec<_> = text.split(',').collect();
        let [
            schedule,
            epochs,
            lr,
            wd,
            embedding_wd,
            beta1,
            beta2,
            epsilon,
        ] = fields[..]
        else {
            return Err(format!(
                "expected SCHEDULE,EPOCHS,LR,WD,EMBEDDING_WD,BETA1,BETA2,EPSILON, not {text}"
            )
            .into());
        };
        let trial = Self {
            schedule: schedule.to_owned(),
            epochs: epochs.parse()?,
            lr: lr.parse()?,
            wd: wd.parse()?,
            embedding_wd: embedding_wd.parse()?,
            beta1: beta1.parse()?,
            beta2: beta2.parse()?,
            epsilon: epsilon.parse()?,
        };
        if !(1..=100_000).contains(&trial.epochs) {
            return Err("expected 1 to 100000 epochs".into());
        }
        if ![trial.lr as f32, trial.wd, trial.embedding_wd]
            .iter()
            .all(|value| value.is_finite() && *value >= 0.0)
        {
            return Err("LR and both decays must be finite and nonnegative".into());
        }
        let (plan, budget) = (trial.plan()?, trial.epochs * UPDATES);
        if plan.warmup(budget) > plan.cooldown_start(budget) {
            return Err("the warmup must end before the cooldown starts".into());
        }
        Ok(trial)
    }

    fn plan(&self) -> Result<AdamWPlan> {
        AdamWPlan::trial(&self.schedule, self.beta1, self.beta2, self.epsilon)
    }

    fn optimizer(&self) -> AdamW {
        AdamW {
            learning_rate: self.lr,
            weight_decay: self.wd,
            embedding_decay: self.embedding_wd,
        }
    }

    fn fields(&self) -> String {
        let Self {
            schedule,
            epochs,
            lr,
            wd,
            embedding_wd,
            beta1,
            beta2,
            epsilon,
        } = self;
        format!("{schedule},{epochs},{lr},{wd},{embedding_wd},{beta1},{beta2},{epsilon:e}")
    }
}

/// Log-uniform ranges of a random search. Values are rounded to two digits, so that a row of the
/// table states the whole trial.
pub(crate) fn random_trials(seed: u64, count: usize, epochs: u32) -> Result<Vec<Trial>> {
    let mut rng = Random(seed);
    let mut between = |low: f64, high: f64| {
        let value = (low.ln() + rng.unit() * (high / low).ln()).exp();
        format!("{value:.1e}").parse::<f64>().unwrap()
    };
    (0..count)
        .map(|_| {
            let lr = between(1e-3, 3e-1);
            let wd = between(1e-4, 1e1);
            let warmup = between(1.0, 60.0) as u32;
            let beta1 = 1.0 - between(0.02, 0.5);
            let beta2 = 1.0 - between(0.002, 0.2);
            let epsilon = between(1e-10, 1e-3);
            let schedule = if between(1.0, 4.0) < 2.0 {
                "hold"
            } else {
                "anneal"
            };
            Trial::parse(&format!(
                "{schedule}:{warmup},{epochs},{lr},{wd},{wd},{beta1:.4},{beta2:.4},{epsilon:e}"
            ))
        })
        .collect()
}

#[derive(Debug)]
pub(crate) struct Outcome {
    /// Correct held-out equations before the first update and after each epoch.
    pub curve: Vec<usize>,
    /// All the held-out equations.
    pub heldout: usize,
    pub seconds: f64,
    first_full: Option<usize>,
    train_at_first100: Option<usize>,
    initial_loss: f64,
    nonfinite_at: Option<usize>,
}

impl Outcome {
    fn first(&self, correct: usize) -> Option<usize> {
        self.curve.iter().position(|&right| right >= correct)
    }
    /// The 100% of the held-out equations that the search is for.
    pub fn first100(&self) -> Option<usize> {
        self.first(self.heldout)
    }
    /// The first epoch with the most correct equations.
    fn best(&self) -> (usize, usize) {
        let correct = *self
            .curve
            .iter()
            .max()
            .expect("the curve starts at update 0");
        (self.first(correct).expect("one of the curve"), correct)
    }

    fn fields(&self) -> String {
        let epoch = |first: Option<usize>| first.map_or(String::new(), |epoch| epoch.to_string());
        let (best_epoch, best) = self.best();
        let curve: Vec<_> = self.curve.iter().map(usize::to_string).collect();
        format!(
            "{},{},{best_epoch},{best},{},{:.2},{}",
            epoch(self.first((self.heldout * 99).div_ceil(100))),
            epoch(self.first100()),
            self.curve.len() - 1,
            self.seconds,
            curve.join(" "),
        )
    }
}

/// Independent normal coordinates in the tied table, Up and Down, in native order.
pub(crate) fn initial_v1(
    vocabulary: usize,
    seed: u32,
    width: usize,
    depth: usize,
    hidden: usize,
) -> Vec<f32> {
    let mut rng = Random(u64::from(seed) ^ 0x73696d706c650004);
    let residual_std = (1.0 / width as f64).sqrt();
    let inner_std = (1.0 / hidden as f64).sqrt();
    let mut weights = rng.normals(vocabulary * width, residual_std);
    for _ in 0..depth {
        weights.extend(rng.normals(width * hidden, residual_std));
        weights.extend(rng.normals(width * hidden, inner_std));
    }
    weights
}

/// One model on the GPU, for all the trials of a search.
pub(crate) struct Lab {
    pub gpu: Engine,
    width: usize,
    depth: usize,
    hidden: usize,
    vocabulary: usize,
    pub full_table: bool,
    /// CSV path used to locate the independent correction bits for this run.
    pub replay_table: Option<std::path::PathBuf>,
    v1: bool,
    starts: HashMap<u32, Vec<f32>>,
}

impl Lab {
    /// A model with `vocabulary` tokens and classes: 97 for division, or that of its task.
    pub fn new(width: usize, depth: NonZeroU16, hidden: usize, vocabulary: usize) -> Result<Self> {
        Self::with_mask(width, depth, hidden, vocabulary, CAPRI_NORM)
    }

    /// The same with the RMSNorm sites of `mask` in place of those of mask 675.
    pub fn with_mask(
        width: usize,
        depth: NonZeroU16,
        hidden: usize,
        vocabulary: usize,
        mask: Placement,
    ) -> Result<Self> {
        if !matches!(width, 8 | 16 | 24 | 32 | 64 | 128)
            || !matches!(hidden, 8 | 16 | 24 | 32 | 64 | 128 | 256 | 512)
        {
            return Err(
                "expected width 8, 16, 24, 32, 64 or 128 and FFN width 8, 16, 24, \
                 32, 64, 128, 256 or 512"
                    .into(),
            );
        }
        let arm = Arm::CapriProjectedStack {
            depth,
            width,
            hidden,
            mask,
        };
        Ok(Self {
            gpu: Engine::with_vocabulary(arm, 0, vocabulary)?,
            width,
            depth: usize::from(depth.get()),
            hidden,
            vocabulary,
            full_table: false,
            replay_table: None,
            v1: false,
            starts: HashMap::new(),
        })
    }

    /// The v1 control changes only the fan-in initialization and chosen scalar gate.
    pub fn configure_v1(&mut self, silu: bool) {
        self.v1 = true;
        self.starts.clear();
        self.gpu.micro_silu = silu;
    }

    /// Train with `seed` on `task`, or on the division split of `seed`, to the first epoch without a
    /// held-out mistake or to the end of the budget. `whole` goes on after that epoch.
    pub fn train(
        &mut self,
        trial: &Trial,
        seed: u32,
        whole: bool,
        task: Option<&Task>,
    ) -> Result<Outcome> {
        let (width, depth, hidden, vocabulary) =
            (self.width, self.depth, self.hidden, self.vocabulary);
        if task.map_or(P, |task| task.vocabulary) != vocabulary {
            return Err(format!("the model has {vocabulary} tokens, not those of the task").into());
        }
        let weights = self.starts.entry(seed).or_insert_with(|| {
            if self.v1 {
                initial_v1(vocabulary, seed, width, depth, hidden)
            } else {
                projected_initial_in(vocabulary, seed, width, depth, hidden, 1)
            }
        });
        self.gpu.restart(weights)?;
        self.gpu.reset_rounding(seed);
        self.train_restarted(trial, seed, whole, task)
    }

    fn train_restarted(
        &mut self,
        trial: &Trial,
        seed: u32,
        whole: bool,
        task: Option<&Task>,
    ) -> Result<Outcome> {
        let (plan, optimizer) = (trial.plan()?, trial.optimizer());
        let division;
        let (train, heldout) = match task {
            Some(task) => (&task.train, &task.heldout),
            None => {
                division = Split::new(seed);
                (&division.train, &division.heldout)
            }
        };
        let updates = train.len().div_ceil(BATCH) as u32;
        let budget = trial.epochs * updates;
        if plan.warmup(budget) > plan.cooldown_start(budget) {
            return Err("the warmup must end before the cooldown starts".into());
        }
        let mut replay = self
            .replay_table
            .as_ref()
            .map(|table| crate::engine::GradientReplay::new(&self.gpu, table, seed, budget))
            .transpose()?;
        let mut sampler = Sampler::with_rows(seed, train.len());
        let start = Instant::now();
        let (initial_correct, initial_loss) = self.gpu.batch_score(heldout)?;
        let mut curve = vec![initial_correct];
        let mut nonfinite_at = (!initial_loss.is_finite()).then_some(0);
        let mut first_full = None;
        let mut train_at_first100 = None;
        if self.full_table && initial_correct == heldout.len() {
            let hits = self.gpu.batch_score(train)?.0;
            train_at_first100 = Some(hits);
            if hits == train.len() {
                first_full = Some(0);
            }
        }
        let solved_initially = if self.full_table {
            first_full.is_some()
        } else {
            initial_correct == heldout.len()
        };
        let epochs = if solved_initially && !whole {
            0
        } else {
            trial.epochs
        };
        for epoch in 0..epochs {
            for step in epoch * updates + 1..=(epoch + 1) * updates {
                let batch: Vec<_> = sampler.next().iter().map(|&i| train[i]).collect();
                self.gpu.forward(&batch)?;
                self.gpu.backward(batch.len())?;
                if let Some(correction) = &mut replay {
                    correction.apply(&mut self.gpu, batch.len(), step - 1)?;
                }
                self.gpu.update_with_plan(step, budget, optimizer, plan)?;
            }
            let (correct, loss) = self.gpu.batch_score(heldout)?;
            curve.push(correct);
            if !loss.is_finite() {
                nonfinite_at = Some(curve.len() - 1);
                break;
            }
            if correct == heldout.len() {
                if self.full_table {
                    let hits = self.gpu.batch_score(train)?.0;
                    train_at_first100.get_or_insert(hits);
                    if hits == train.len() {
                        first_full.get_or_insert(curve.len() - 1);
                    }
                }
                if !whole && (!self.full_table || first_full.is_some()) {
                    break;
                }
            }
        }
        if whole && self.full_table {
            let train_hits = self.gpu.batch_score(train)?.0;
            println!(
                "endpoint {} seed {seed} epoch {}: train {train_hits}/{}, heldout {}/{}",
                trial.fields(), curve.len() - 1, train.len(), curve.last().unwrap(), heldout.len()
            );
        }
        Ok(Outcome {
            curve,
            heldout: heldout.len(),
            seconds: start.elapsed().as_secs_f64(),
            first_full,
            train_at_first100,
            initial_loss,
            nonfinite_at,
        })
    }
}

/// `trial` and `seed` of the finished rows of a table.
fn finished(table: &Path, header: &str) -> Result<HashSet<(String, u32)>> {
    let Ok(text) = std::fs::read_to_string(table) else {
        return Ok(HashSet::new());
    };
    if text.is_empty() {
        return Ok(HashSet::new());
    }
    let mut lines = text.lines();
    if lines.next() != Some(header) {
        return Err(format!("{} has another header", table.display()).into());
    }
    lines
        .map(|line| {
            let fields: Vec<_> = line.split(',').collect();
            if fields.len() != header.split(',').count() {
                return Err(format!("{} has a broken row: {line}", table.display()).into());
            }
            Ok((fields[..8].join(","), fields[8].parse()?))
        })
        .collect()
}

/// Append a row for each trial and seed that the table does not have, trained on `task` or on
/// division. `race` leaves a trial at its first seed without a perfect epoch.
pub(crate) fn run(
    lab: &mut Lab,
    table: &Path,
    seeds: &[u32],
    trials: &[Trial],
    flags: (bool, bool),
    task: Option<&Task>,
) -> Result<()> {
    let (race, whole) = flags;
    let header = if lab.full_table {
        format!("{HEADER},train_at_first100,first_full")
    } else {
        HEADER.to_owned()
    };
    let done = finished(table, &header)?;
    if let Some(directory) = table.parent() {
        std::fs::create_dir_all(directory)?;
    }
    let file = OpenOptions::new().create(true).append(true).open(table)?;
    let new = file.metadata()?.len() == 0;
    let mut out = BufWriter::new(file);
    if new {
        writeln!(out, "{header}")?;
        out.flush()?;
    }
    println!(
        "W{} D{} FFN{}, {} tokens, {} parameters, on {}",
        lab.width,
        lab.depth,
        lab.hidden,
        lab.vocabulary,
        projected_parameters_in(lab.vocabulary, lab.width, lab.depth, lab.hidden),
        lab.gpu.cuda.name()
    );
    for trial in trials {
        for &seed in seeds {
            let key = (trial.fields(), seed);
            if done.contains(&key) {
                continue;
            }
            let outcome = lab.train(trial, seed, whole, task)?;
            write!(out, "{},{seed},{}", key.0, outcome.fields())?;
            if lab.full_table {
                let field = |n: Option<usize>| n.map_or_else(String::new, |v| v.to_string());
                write!(
                    out,
                    ",{},{}",
                    field(outcome.train_at_first100),
                    field(outcome.first_full)
                )?;
            }
            writeln!(out)?;
            out.flush()?;
            let (best_epoch, best) = outcome.best();
            println!(
                "{} seed {seed}: 100% at {:?}, best {best} at {best_epoch}, {:.1}s",
                key.0,
                outcome.first100(),
                outcome.seconds
            );
            if lab.full_table {
                println!("first complete table: {:?}", outcome.first_full);
            }
            let solve = if lab.full_table {
                outcome.first_full
            } else {
                outcome.first100()
            };
            if race && solve.is_none() {
                break;
            }
        }
    }
    Ok(())
}

mod initializations;
mod task;
#[cfg(all(test, feature = "micro-checkpoints"))]
mod checkpoints;
#[cfg(test)]
mod tests;
