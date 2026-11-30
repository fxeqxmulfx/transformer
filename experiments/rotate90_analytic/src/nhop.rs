//! Train and score the point-read capri-mini N-Hop model on fresh permutations.

use crate::{
    Result, adamw_plan::AdamWPlan, data::P, initialization::Initialization, random::Random,
};
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
    str::FromStr,
};

mod model;
use model::{Model, WIDTH};

const TRAIN_HOPS: usize = 5;
const BATCH: usize = 64;
const TEST_CASES: usize = 512;
const VALIDATION_CASES: usize = 256;
const VALIDATE_EVERY: u32 = 200;
const TEST_HOPS: [usize; 10] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
const PASS_BUDGETS: [usize; 10] = TEST_HOPS;
const TEST_STREAM: u64 = 0x6e686f705f746573;
const VALIDATION_STREAM: u64 = 0x6e686f705f76616c;
const TRAIN_STREAM: u64 = 0x6e686f705f74726e;
const ATTENTION_STREAM: u64 = 0x6e686f705f617474;
const PEAK: f64 = 0.01;
const DECAY: f64 = 1e-4;
const OPTIMIZER: AdamWPlan = AdamWPlan::WSD;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum BlockKind {
    #[default]
    Mini,
    Capri,
}

impl BlockKind {
    fn protocol(self) -> &'static str {
        match self {
            Self::Mini => "capri-mini-nhop-square-fp64-v1",
            Self::Capri => "capri-nhop-single-position-square-fp64-v1",
        }
    }

    fn attention_parameters(self, depth: usize) -> usize {
        match self {
            Self::Mini => 0,
            Self::Capri => 2 * depth * WIDTH * WIDTH,
        }
    }
}

impl FromStr for BlockKind {
    type Err = &'static str;

    fn from_str(name: &str) -> std::result::Result<Self, Self::Err> {
        match name {
            "mini" => Ok(Self::Mini),
            "capri" => Ok(Self::Capri),
            _ => Err("expected N-Hop block mini or capri"),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) enum ScaleDepth {
    #[default]
    Stored,
    Executed,
    ExecutedWrites,
}

#[derive(Clone, Copy)]
struct Gains {
    ffn: f64,
    injection: f64,
}

impl ScaleDepth {
    fn name(self) -> &'static str {
        match self {
            Self::Stored => "stored",
            Self::Executed => "executed",
            Self::ExecutedWrites => "executed-writes",
        }
    }

    fn gains(self, depth: usize, passes: usize) -> Gains {
        let stored = (2.0 * depth as f64).sqrt().recip();
        let ffn = match self {
            Self::Stored => stored,
            Self::Executed | Self::ExecutedWrites => {
                let applications = 2 + passes * (depth - 2);
                (2.0 * applications as f64).sqrt().recip()
            }
        };
        let injection = match self {
            Self::Executed => ffn,
            Self::Stored | Self::ExecutedWrites => stored,
        };
        Gains { ffn, injection }
    }
}

impl FromStr for ScaleDepth {
    type Err = &'static str;

    fn from_str(name: &str) -> std::result::Result<Self, Self::Err> {
        match name {
            "stored" => Ok(Self::Stored),
            "executed" => Ok(Self::Executed),
            "executed-writes" => Ok(Self::ExecutedWrites),
            _ => Err("expected scale depth stored, executed or executed-writes"),
        }
    }
}

struct Question {
    start: usize,
    tables: Vec<[u8; P]>,
}

fn below(rng: &mut Random, bound: usize) -> usize {
    let bound = bound as u64;
    let threshold = bound.wrapping_neg() % bound;
    loop {
        let value = rng.next();
        if value >= threshold {
            return (value % bound) as usize;
        }
    }
}

impl Question {
    /// The exact sequence of draws in CapriMini.Lookup.generate.
    fn generate(seed: u64, hops: usize) -> Self {
        let mut rng = Random(seed);
        let start = below(&mut rng, P);
        let tables = (0..hops)
            .map(|_| {
                let mut table = std::array::from_fn(|i| i as u8);
                rng.shuffle(&mut table);
                table
            })
            .collect();
        Self { start, tables }
    }

    fn read(&self, pass: usize, key: usize) -> usize {
        self.tables
            .get(pass)
            .map_or(key, |table| table[key] as usize)
    }

    fn follow(&self, count: usize) -> usize {
        (0..count).fold(self.start, |key, pass| self.read(pass, key))
    }
}

struct Optimizer {
    weights: Vec<f64>,
    moment: Vec<f64>,
    variance: Vec<f64>,
}

impl Optimizer {
    fn new(seed: u32, depth: usize, block: BlockKind) -> Result<Self> {
        let mut weights: Vec<_> = Initialization::EMBEDDING_HE
            .weights(seed, WIDTH, depth)?
            .into_iter()
            .map(f64::from)
            .collect();
        // Keep the shared table and FFNs identical between the two arms.
        // Capri's value and output matrices use standard deviation 0.02.
        if block == BlockKind::Capri {
            let mut rng = Random(ATTENTION_STREAM ^ u64::from(seed));
            weights.extend(
                rng.normals(block.attention_parameters(depth), 0.02)
                    .into_iter()
                    .map(f64::from),
            );
        }
        let count = weights.len();
        Ok(Self {
            weights,
            moment: vec![0.0; count],
            variance: vec![0.0; count],
        })
    }

    fn update(&mut self, gradient: &[f64], step: u32, budget: u32) {
        let beta1 = OPTIMIZER.beta1;
        let beta2 = OPTIMIZER.beta2;
        let correction1 = 1.0 - beta1.powi(step as i32);
        let correction2 = (1.0 - beta2.powi(step as i32)).sqrt();
        let rate = OPTIMIZER.rate(PEAK, step, budget);
        let decay = 1.0 - rate * DECAY;
        for (i, &g) in gradient.iter().enumerate() {
            let g = g / BATCH as f64;
            self.moment[i] = beta1 * self.moment[i] + (1.0 - beta1) * g;
            self.variance[i] = beta2 * self.variance[i] + (1.0 - beta2) * g * g;
            let direction = (self.moment[i] / correction1)
                / (self.variance[i].sqrt() / correction2 + f64::from(OPTIMIZER.epsilon));
            self.weights[i] = decay * self.weights[i] - rate * direction;
        }
    }
}

type Cohort = [Vec<Question>; TEST_HOPS.len()];

fn sample_cohort(stream: u64, cases: usize) -> Cohort {
    let mut rng = Random(stream);
    std::array::from_fn(|i| {
        (0..cases)
            .map(|_| Question::generate(rng.next(), TEST_HOPS[i]))
            .collect()
    })
}

fn model_correct(model: &Model<'_>, questions: &[Question], hops: usize, passes: usize) -> usize {
    questions
        .iter()
        .filter(|question| model.predict(question, passes) == question.follow(hops))
        .count()
}

fn validate(model: &Model<'_>, cohort: &Cohort, step: u32, mut output: impl Write) -> Result<()> {
    for (&hops, questions) in TEST_HOPS.iter().zip(cohort) {
        let correct = model_correct(model, questions, hops, hops);
        writeln!(output, "{step},{hops},{},{correct}", questions.len())?;
    }
    output.flush()?;
    Ok(())
}

fn evaluate(model: &Model<'_>, cohort: &Cohort, phase: &str, mut output: impl Write) -> Result<()> {
    for (&hops, questions) in TEST_HOPS.iter().zip(cohort) {
        for passes in PASS_BUDGETS {
            let correct = model_correct(model, questions, hops, passes);
            let control = questions
                .iter()
                .filter(|q| q.follow(passes) == q.follow(hops))
                .count();
            writeln!(
                output,
                "{phase},{hops},{passes},{},{correct},{control}",
                questions.len()
            )?;
            if passes == hops {
                println!(
                    "{phase} {hops:2} hops and passes: {correct}/{} correct",
                    questions.len()
                );
            }
        }
    }
    Ok(())
}

pub(crate) fn run(
    seed: u32,
    updates: u32,
    directory: &Path,
    depth: usize,
    scale_depth: ScaleDepth,
    block: BlockKind,
) -> Result<()> {
    if depth < 3 {
        return Err("N-Hop Lookup needs at least three stored layers".into());
    }
    if !(1..=i32::MAX as u32).contains(&updates) {
        return Err("expected a positive update budget within the AdamW exponent range".into());
    }
    fs::create_dir(directory)?;
    fs::write(
        directory.join("settings.txt"),
        format!(
            "{protocol}\nseed={seed}\ndepth={depth}\nwidth={WIDTH}\nupdates={updates}\n\
         batch={BATCH}\ntrain_hops=1..={TRAIN_HOPS}\ntest_hops={TEST_HOPS:?}\npasses={PASS_BUDGETS:?}\n\
         test_cases_per_hop={TEST_CASES}\nvalidation_cases_per_hop={VALIDATION_CASES}\n\
         validate_every={VALIDATE_EVERY}\ntrain_stream={TRAIN_STREAM:#x}\n\
         validation_stream={VALIDATION_STREAM:#x}\ntest_stream={TEST_STREAM:#x}\n\
         scale_depth={}\noptimizer=wsd\npeak={PEAK}\nwd={DECAY}\nbeta1={}\nbeta2={}\nepsilon={}\n",
            scale_depth.name(),
            OPTIMIZER.beta1,
            OPTIMIZER.beta2,
            OPTIMIZER.epsilon,
            protocol = block.protocol(),
        ),
    )?;
    let mut optimizer = Optimizer::new(seed, depth, block)?;
    let cohort = sample_cohort(TEST_STREAM, TEST_CASES);
    let validation = sample_cohort(VALIDATION_STREAM, VALIDATION_CASES);
    let mut validation_log = BufWriter::new(File::create(directory.join("validation.csv"))?);
    writeln!(validation_log, "step,hops,questions,model_correct")?;
    validate(
        &Model::new(&optimizer.weights, depth, scale_depth, block),
        &validation,
        0,
        &mut validation_log,
    )?;
    let mut out = BufWriter::new(File::create(directory.join("scores.csv"))?);
    writeln!(
        out,
        "phase,hops,passes,questions,model_correct,control_correct"
    )?;
    evaluate(
        &Model::new(&optimizer.weights, depth, scale_depth, block),
        &cohort,
        "initial",
        &mut out,
    )?;
    out.flush()?;

    let mut training = Random(TRAIN_STREAM ^ u64::from(seed));
    let mut curve = BufWriter::new(File::create(directory.join("training.csv"))?);
    writeln!(curve, "step,teacher_forced_loss")?;
    let mut gradient = vec![0.0; optimizer.weights.len()];
    for step in 1..=updates {
        gradient.fill(0.0);
        let model = Model::new(&optimizer.weights, depth, scale_depth, block);
        let mut loss = 0.0;
        for _ in 0..BATCH {
            let hops = 1 + below(&mut training, TRAIN_HOPS);
            let question = Question::generate(training.next(), hops);
            loss += model.accumulate(&question, &mut gradient);
        }
        let loss = loss / BATCH as f64;
        if !loss.is_finite() {
            return Err(format!("nonfinite N-Hop training loss on update {step}").into());
        }
        optimizer.update(&gradient, step, updates);
        writeln!(curve, "{step},{loss:.12}")?;
        if step.is_multiple_of(VALIDATE_EVERY) || step == updates {
            validate(
                &Model::new(&optimizer.weights, depth, scale_depth, block),
                &validation,
                step,
                &mut validation_log,
            )?;
        }
        if step.is_multiple_of(250) || step == updates {
            println!("step {step}/{updates}, teacher-forced loss {loss:.6}");
            curve.flush()?;
        }
    }
    if optimizer.weights.iter().any(|w| !w.is_finite()) {
        return Err("nonfinite final N-Hop weights".into());
    }
    evaluate(
        &Model::new(&optimizer.weights, depth, scale_depth, block),
        &cohort,
        "trained",
        &mut out,
    )?;
    out.flush()?;
    let mut checkpoint = BufWriter::new(File::create(directory.join("weights.f64"))?);
    for weight in optimizer.weights {
        checkpoint.write_all(&weight.to_le_bytes())?;
    }
    checkpoint.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeds_reproduce_the_lean_three_hop_examples() {
        for (seed, start, answer) in [(11, 30, 59), (23, 41, 31)] {
            let question = Question::generate(seed, 3);
            assert_eq!(question.start, start);
            assert_eq!(question.follow(3), answer);
            assert_eq!(question.follow(5), answer);
        }
    }

    #[test]
    fn executed_depth_counts_both_boundaries_once() {
        assert_eq!(
            ScaleDepth::Stored.gains(3, 1).ffn,
            ScaleDepth::Executed.gains(3, 1).ffn
        );
        let stored = ScaleDepth::Stored.gains(4, 3);
        let executed = ScaleDepth::Executed.gains(4, 3);
        let writes_only = ScaleDepth::ExecutedWrites.gains(4, 3);
        assert_eq!(stored.ffn, ScaleDepth::Stored.gains(4, 1).ffn);
        assert_eq!(executed.ffn, 0.25);
        assert_eq!(executed.injection, executed.ffn);
        assert_eq!(writes_only.ffn, executed.ffn);
        assert_eq!(writes_only.injection, stored.ffn);
    }

    #[test]
    fn capri_arm_keeps_the_same_seeded_embeddings_and_ffns() -> Result<()> {
        let mini = Optimizer::new(11, 3, BlockKind::Mini)?.weights;
        let capri = Optimizer::new(11, 3, BlockKind::Capri)?.weights;
        assert_eq!(capri[..mini.len()], mini);
        let mut rng = Random(ATTENTION_STREAM ^ 11);
        let attention: Vec<_> = rng
            .normals(6 * WIDTH * WIDTH, 0.02)
            .into_iter()
            .map(f64::from)
            .collect();
        assert_eq!(capri[mini.len()..], attention);
        Ok(())
    }

    #[test]
    fn shared_replay_gradients_match_a_finite_difference() -> Result<()> {
        for block in [BlockKind::Mini, BlockKind::Capri] {
            check_replay_gradients(block)?;
        }
        Ok(())
    }

    fn check_replay_gradients(block: BlockKind) -> Result<()> {
        let depth = 4;
        let weights = Optimizer::new(11, depth, block)?.weights;
        let question = Question::generate(23, 3);
        let direction: Vec<_> = (0..weights.len())
            .map(|i| ((17 * i + 5) % 23) as f64 / 11.0 - 1.0)
            .collect();
        let epsilon = 1e-6;
        for scale_depth in [
            ScaleDepth::Stored,
            ScaleDepth::Executed,
            ScaleDepth::ExecutedWrites,
        ] {
            let mut gradient = vec![0.0; weights.len()];
            Model::new(&weights, depth, scale_depth, block).accumulate(&question, &mut gradient);
            let loss_in_direction = |scale: f64| {
                let shifted: Vec<_> = weights
                    .iter()
                    .zip(&direction)
                    .map(|(weight, d)| weight + scale * d)
                    .collect();
                Model::new(&shifted, depth, scale_depth, block)
                    .accumulate(&question, &mut vec![0.0; weights.len()])
            };
            let difference =
                (loss_in_direction(epsilon) - loss_in_direction(-epsilon)) / (2.0 * epsilon);
            let backward: f64 = gradient.iter().zip(&direction).map(|(g, d)| g * d).sum();
            assert!(
                (difference - backward).abs() < 1e-6,
                "{block:?}, {scale_depth:?}: {difference} versus {backward}"
            );
        }
        Ok(())
    }
}
