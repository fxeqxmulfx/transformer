//! Paired first-hit experiment for the dense baselines in FirstHit.lean and its README.
use data::{HALF, Sampler, Split};
use engine::Engine;
use std::{
    env,
    fs::OpenOptions,
    io::{BufWriter, Write},
    num::NonZeroU16,
    path::Path,
    time::Instant,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
include!(concat!(env!("OUT_DIR"), "/upstream.rs"));
mod activations;
mod adamw_plan;
mod batch;
mod check;
mod cohort;
mod data;
mod deep;
mod dense;
mod engine;
mod initialization;
mod lookup;
mod micro;
mod nhop;
#[cfg(test)]
mod ops_stress;
mod stacks;
#[cfg(test)]
mod stress;
mod sweep;
use sweep::Placement;

/// Where RMSNorm acts in h = r + ReLU(r A) when the input and class rows are raw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidualNorm {
    Sum,
    BranchAndSum,
    Branch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arm {
    Grid(Placement),
    Original,
    Peri,
    PeriGain,
    /// Width-32 dense SiLU with a raw residual and tied, unnormalized readout.
    Plain32,
    /// Width-32 dense SiLU with RMSNorm immediately before and after the FFN only.
    FfnNorm32,
    /// The published grokking_abmod W32 Fast model, with ReLU and a final RMSNorm.
    Abmod32,
    /// Independent pre-norm W32 blocks with a fixed 1/√(2L) write scale.
    Abmod32Stack(NonZeroU16),
    /// The nine RMSNorm switches with the block sites shared across the stack.
    GridStack(NonZeroU16, Placement),
    /// The capri-mini architecture at width 64, using the layer-by-layer engine.
    Capri64Stack(NonZeroU16),
    /// A capri-mini or capri-micro stack with a projected ReLU branch.
    CapriProjectedStack {
        depth: NonZeroU16,
        width: usize,
        hidden: usize,
        mask: Placement,
    },
    /// The Argand FFN with mask 28 or, with the final hidden norm, mask 92.
    ArgandStack {
        depth: NonZeroU16,
        normalize_hidden: bool,
    },
    /// The capri-mini stack with a two-factor real GLU and a final projection.
    GatedStack(NonZeroU16, activations::Activation),
    /// W32 Fast with an additional parameter-free RMSNorm on the ReLU output before the skip.
    Abmod32FfnNorm,
    /// W32 Fast with normalized residual-sum inputs and optional operand and class-row RMSNorm.
    Abmod32SumNorm {
        norm_operands: bool,
        norm_readout: bool,
    },
    /// W32 with raw inputs to ReLU's dense layer and a raw tied classifier.
    Abmod32RawInput(ResidualNorm),
    /// Equation (3) with optional norms on the operand rows and on their rotated sum.
    Input {
        rows: bool,
        sum: bool,
    },
}

impl Arm {
    fn depth(self) -> usize {
        match self {
            Self::Abmod32Stack(depth)
            | Self::GridStack(depth, _)
            | Self::Capri64Stack(depth)
            | Self::CapriProjectedStack { depth, .. }
            | Self::ArgandStack { depth, .. }
            | Self::GatedStack(depth, _) => usize::from(depth.get()),
            _ => 1,
        }
    }

    fn is_stack(self) -> bool {
        matches!(
            self,
            Self::Abmod32Stack(..)
                | Self::GridStack(..)
                | Self::Capri64Stack(..)
                | Self::CapriProjectedStack { .. }
                | Self::ArgandStack { .. }
                | Self::GatedStack(..)
        )
    }

    fn stack_scale(self) -> f32 {
        (2.0 * self.depth() as f32).sqrt().recip()
    }

    fn grid_mask(self) -> Option<Placement> {
        match self {
            Self::Grid(mask)
            | Self::GridStack(_, mask)
            | Self::CapriProjectedStack { mask, .. } => Some(mask),
            Self::Capri64Stack(..) | Self::GatedStack(..) => {
                Some(Placement::ROTATE90_W32_HIDDEN_NORM)
            }
            Self::ArgandStack {
                normalize_hidden, ..
            } => Some(if normalize_hidden {
                Placement::ROTATE90_W32_HIDDEN_NORM
            } else {
                Placement::ROTATE90_W32
            }),
            _ => None,
        }
    }

    fn grid_site(self, site: u16) -> bool {
        self.grid_mask().is_some_and(|mask| mask.has(site))
    }
    fn width(self) -> usize {
        if let Self::CapriProjectedStack { width, .. } = self {
            width
        } else if matches!(self, Self::Capri64Stack(..)) {
            stacks::Width::W64.get()
        } else if self.is_abmod32() || matches!(self, Self::Plain32 | Self::FfnNorm32) {
            32
        } else {
            data::W
        }
    }

    fn normalizes_readout(self) -> bool {
        self.grid_site(Placement::CLASS)
            || matches!(
                self,
                Self::Peri
                    | Self::PeriGain
                    | Self::Input { .. }
                    | Self::Abmod32SumNorm {
                        norm_readout: true,
                        ..
                    }
            )
    }

    fn is_abmod32(self) -> bool {
        matches!(
            self,
            Self::Abmod32
                | Self::Abmod32Stack(..)
                | Self::Abmod32FfnNorm
                | Self::Abmod32SumNorm { .. }
                | Self::Abmod32RawInput(_)
                | Self::Grid(_)
                | Self::GridStack(..)
                | Self::Capri64Stack(..)
                | Self::CapriProjectedStack { .. }
                | Self::ArgandStack { .. }
                | Self::GatedStack(..)
        )
    }

    fn has_final_norm(self) -> bool {
        if let Some(mask) = self.grid_mask() {
            return mask.has(Placement::HIDDEN);
        }
        !matches!(
            self,
            Self::Plain32 | Self::FfnNorm32 | Self::Abmod32RawInput(ResidualNorm::Branch)
        )
    }

    fn uses_raw_ffn_input(self) -> bool {
        if let Some(mask) = self.grid_mask() {
            return !mask.has(Placement::FFN_INPUT);
        }
        matches!(self, Self::Plain32 | Self::Abmod32RawInput(_))
    }

    fn normalizes_ffn_output(self) -> bool {
        self.grid_site(Placement::BRANCH)
            || matches!(
                self,
                Self::Peri
                    | Self::PeriGain
                    | Self::FfnNorm32
                    | Self::Abmod32FfnNorm
                    | Self::Abmod32SumNorm { .. }
                    | Self::Input { .. }
                    | Self::Abmod32RawInput(ResidualNorm::BranchAndSum | ResidualNorm::Branch)
            )
    }

    fn operand_norms(self) -> (bool, bool) {
        if let Some(mask) = self.grid_mask() {
            return (
                mask.has(Placement::NUMERATOR),
                mask.has(Placement::DENOMINATOR),
            );
        }
        let both = matches!(
            self,
            Self::Peri
                | Self::PeriGain
                | Self::Abmod32SumNorm {
                    norm_operands: true,
                    ..
                }
                | Self::Input { rows: true, .. }
        );
        (both, both)
    }

    fn normalizes_sum(self) -> bool {
        self.grid_site(Placement::SKIP)
            || matches!(
                self,
                Self::Peri
                    | Self::PeriGain
                    | Self::Abmod32SumNorm { .. }
                    | Self::Input { sum: true, .. }
            )
    }

    fn has_second_input_norm(self) -> bool {
        matches!(self, Self::Input { sum: true, .. })
    }
}

#[derive(Clone, Copy, Debug)]
struct AdamW {
    learning_rate: f64,
    weight_decay: f32,
    embedding_decay: f32,
}

impl AdamW {
    const ORIGINAL: Self = Self {
        learning_rate: 0.01,
        weight_decay: 1.0,
        embedding_decay: 1.0,
    };

    const ABMOD32_FAST: Self = Self {
        learning_rate: 0.1,
        weight_decay: 0.0001,
        embedding_decay: 0.0001,
    };

    fn from_args(args: &[String], arm: Arm) -> Result<Self> {
        let default = if arm.is_abmod32() {
            Self::ABMOD32_FAST
        } else {
            Self::ORIGINAL
        };
        default.with_overrides(args)
    }

    fn with_overrides(self, args: &[String]) -> Result<Self> {
        let [learning_rate, weight_decay, embedding_override @ ..] = args else {
            return if args.is_empty() {
                Ok(self)
            } else {
                Err("pass both LR and WEIGHT_DECAY".into())
            };
        };
        let learning_rate: f64 = learning_rate.parse()?;
        let weight_decay: f32 = weight_decay.parse()?;
        let embedding_decay: f32 = match embedding_override {
            [] => weight_decay,
            [value] => value.parse()?,
            _ => return Err("expected LR WEIGHT_DECAY [EMBEDDING_DECAY]".into()),
        };
        if !((learning_rate as f32).is_finite()
            && learning_rate >= 0.0
            && weight_decay.is_finite()
            && weight_decay >= 0.0
            && embedding_decay.is_finite()
            && embedding_decay >= 0.0)
        {
            return Err("LR and all decay values must be finite and nonnegative".into());
        }
        Ok(Self {
            learning_rate,
            weight_decay,
            embedding_decay,
        })
    }
}

fn run(
    arm: Arm,
    seed: u32,
    cap: u32,
    eval_every: u32,
    path: &Path,
    optimizer: AdamW,
) -> Result<()> {
    if matches!(arm, Arm::Abmod32Stack(_)) {
        return deep::run(arm, seed, cap, path, optimizer);
    }
    let split = Split::new(seed);
    let mut sampler = Sampler::new(seed);
    let mut gpu = Engine::new(arm, seed)?;
    // Warm all forward/backward kernels before timing, without an optimizer update.
    gpu.forward(&split.train[..512])?;
    gpu.backward(512)?;
    let (initial, loss) = gpu.score(&split.heldout)?;
    gpu.cuda.sync()?;
    let file = OpenOptions::new().write(true).create_new(true).open(path)?;
    let mut log = BufWriter::new(file);
    let (extra_column, initial_gain) = if arm == Arm::PeriGain {
        (",branch_gain", ",1")
    } else {
        ("", "")
    };
    writeln!(
        log,
        "step,heldout_correct,heldout_total,heldout_loss,elapsed_seconds{extra_column}"
    )?;
    writeln!(log, "0,{initial},{HALF},{loss:.9},0{initial_gain}")?;
    log.flush()?;
    println!(
        "{arm:?} seed {seed} on {}, lr {}, embedding decay {}, other weight decay {}: step 0 {initial}/{HALF}, loss {loss:.5}",
        gpu.cuda.name(),
        optimizer.learning_rate,
        optimizer.embedding_decay,
        optimizer.weight_decay
    );
    let start = Instant::now();
    let mut stats = sweep::Stats::default();
    stats.observe(0, initial);
    for step in 1..=cap {
        let batch: Vec<_> = sampler.next().iter().map(|&i| split.train[i]).collect();
        gpu.forward(&batch)?;
        gpu.backward(batch.len())?;
        gpu.update(step, optimizer)?;
        if step.is_multiple_of(eval_every) || step == cap {
            let (correct, loss) = if matches!(arm, Arm::GatedStack(..)) {
                gpu.batch_score(&split.heldout)?
            } else {
                gpu.score(&split.heldout)?
            };
            let secs = start.elapsed().as_secs_f64();
            write!(log, "{step},{correct},{HALF},{loss:.9},{secs:.6}")?;
            if arm == Arm::PeriGain {
                write!(log, ",{:.9}", gpu.branch_gain()?)?;
            }
            writeln!(log)?;
            log.flush()?;
            if !loss.is_finite() {
                println!("{arm:?} seed {seed}: nonfinite held-out loss at step {step}");
                break;
            }
            stats.observe(step, correct);
            if correct == HALF || step % 500 == 0 || step == cap {
                println!(
                    "{arm:?} seed {seed} step {step}: {correct}/{HALF}, loss {loss:.5}, first99 {:?}, best {:?}, {secs:.3}s",
                    stats.first99,
                    (stats.best_step, stats.best_correct)
                );
            }
            if correct == HALF || step == cap {
                let (train, train_loss) = gpu.score(&split.train)?;
                println!("Training half at step {step}: {train}/{HALF}, loss {train_loss:.7}");
                if arm.is_abmod32() && (arm != Arm::Abmod32 || correct == HALF) {
                    // Little-endian FP32: E followed by each layer's independent FFN weights.
                    let checkpoint = path.with_extension("f32");
                    let weights: Vec<u8> = gpu
                        .params
                        .read()?
                        .into_iter()
                        .flat_map(f32::to_le_bytes)
                        .collect();
                    OpenOptions::new()
                        .create_new(true)
                        .write(true)
                        .open(checkpoint)?
                        .write_all(&weights)?;
                }
                break;
            }
        }
    }
    Ok(())
}

/// Print all W32 weights in source order with decimals that round-trip to FP32.
fn dump_w32(path: &Path) -> Result<()> {
    const ROW_BYTES: usize = 32 * size_of::<f32>();
    let bytes = std::fs::read(path)?;
    if bytes.len() != (data::P + 32) * ROW_BYTES {
        return Err("expected a W32 checkpoint with 4128 little-endian FP32 weights".into());
    }
    let mut out = BufWriter::new(std::io::stdout().lock());
    let (rows, _) = bytes.as_chunks::<ROW_BYTES>();
    for (row, bytes) in rows.iter().enumerate() {
        let (name, index) = if row < data::P {
            ("E", row)
        } else {
            ("A", row - data::P)
        };
        write!(out, "{name}[{index:02}]")?;
        let (values, _) = bytes.as_chunks::<{ size_of::<f32>() }>();
        for &value in values {
            write!(out, " {}", f32::from_le_bytes(value))?;
        }
        writeln!(out)?;
    }
    out.flush()?;
    Ok(())
}

fn rotate90_mask(args: &[String], default: Placement) -> Result<Placement> {
    match args {
        [] => Ok(default),
        [value] if value == "28" => Ok(Placement::ROTATE90_W32),
        [value] if value == "92" => Ok(Placement::ROTATE90_W32_HIDDEN_NORM),
        _ => Err("expected Rotate90 mask 28 or 92".into()),
    }
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [cmd, seed, updates, directory, options @ ..] if cmd == "capri-nhop" => {
            if options.len() > 3 {
                return Err(
                    "expected capri-nhop SEED UPDATES NEW_DIRECTORY [LAYERS [SCALE_DEPTH [mini|capri]]]".into(),
                );
            }
            let depth = options
                .first()
                .map(|value| value.parse::<u16>())
                .transpose()?
                .unwrap_or(3);
            let scale_depth = options
                .get(1)
                .map(|value| value.parse())
                .transpose()?
                .unwrap_or_default();
            let block = options
                .get(2)
                .map(|value| value.parse())
                .transpose()?
                .unwrap_or_default();
            nhop::run(
                seed.parse()?,
                updates.parse()?,
                Path::new(directory),
                usize::from(depth),
                scale_depth,
                block,
            )
        }
        [cmd, depth, seed, cap, output, mask @ ..]
            if cmd == "rotate90-argand" || (cmd == "stack" && mask.is_empty()) =>
        {
            let depth = depth.parse()?;
            let (arm, score_every) = if cmd == "rotate90-argand" {
                let normalize_hidden =
                    rotate90_mask(mask, Placement::ROTATE90_W32)?.has(Placement::HIDDEN);
                (Arm::ArgandStack { depth, normalize_hidden }, 10)
            } else {
                (Arm::Abmod32Stack(depth), 1)
            };
            let cap: u32 = cap.parse()?;
            if cap == 0 || cap > i32::MAX as u32 {
                return Err("expected a positive update budget within the AdamW exponent range".into());
            }
            run(arm, seed.parse()?, cap, score_every, Path::new(output), AdamW::ABMOD32_FAST)
        }
        [cmd, seed, cap, directory] if cmd == "sweep" => sweep::run_all(seed.parse()?, cap.parse()?, Path::new(directory)),
        [cmd, depth, seed, cap, directory] if cmd == "sweep-depth" => {
            sweep::run_depth(depth.parse()?, seed.parse()?, cap.parse()?, Path::new(directory))
        }
        [cmd, activation, seed, cap, directory] if cmd == "capri-activation" => {
            let directory = Path::new(directory);
            let seed = seed.parse()?;
            let cap = cap.parse::<u32>()?;
            if !(1..=i32::MAX as u32).contains(&cap) {
                return Err("expected a positive update budget within the AdamW exponent range".into());
            }
            if let Some((_, gate)) = activations::GATES.iter().find(|(name, _)| name == activation) {
                std::fs::create_dir_all(directory)?;
                let arm = Arm::GatedStack(NonZeroU16::new(256).unwrap(), *gate);
                run(arm, seed, cap, 10, &directory.join("curve.csv"), AdamW::ABMOD32_FAST)
            } else {
                sweep::run_activation(activations::Activation::parse(activation)?, seed, cap, directory)
            }
        }
        [cmd] if cmd == "capri-activation-list" => {
            for name in activations::Activation::NAMES {
                println!("{name}");
            }
            for (name, _) in activations::GATES {
                println!("{name}");
            }
            Ok(())
        }
        [cmd, name, seed, cap, directory, depths @ ..] if cmd == "capri-init" => {
            let depth = match depths {
                [] => NonZeroU16::new(256).unwrap(),
                [value] => value.parse()?,
                _ => return Err("expected at most one capri-init depth".into()),
            };
            sweep::run_initialization(
                initialization::Initialization::parse(name)?,
                depth,
                seed.parse()?,
                cap.parse()?,
                Path::new(directory),
            )
        }
        [cmd] if cmd == "capri-init-list" => {
            for init in initialization::Initialization::DEFAULTS {
                println!("{}", init.0);
            }
            Ok(())
        }
        [cmd, depth, seed, cap, directory, rate, width @ ..] if cmd == "capri-sgd" => {
            let width = match width {
                [] => stacks::Width::FULL.get(),
                [width] => width.parse()?,
                _ => return Err("expected at most one capri-sgd width".into()),
            };
            sweep::run_sgd(
                depth.parse()?,
                seed.parse()?,
                cap.parse()?,
                Path::new(directory),
                rate.parse()?,
                width,
            )
        }
        [cmd, depth, seed, cap, directory, optimizer @ ..] if cmd == "capri-wsd" => {
            let (width, optimizer) = match optimizer {
                [] | [_, _] => (stacks::Width::FULL, optimizer),
                [_, _, width] => (stacks::Width::new(width.parse()?)?, &optimizer[..2]),
                _ => return Err("expected PEAK_LR WEIGHT_DECAY [WIDTH]".into()),
            };
            sweep::run_adamw(
                depth.parse()?,
                width,
                seed.parse()?,
                cap.parse()?,
                Path::new(directory),
                AdamW::ABMOD32_FAST.with_overrides(optimizer)?,
                adamw_plan::AdamWPlan::WSD,
                stacks::TrainingOptions::default(),
            )
        }
        [cmd, width, depth, seed, cap, directory, schedule, beta1, beta2, epsilon, optimizer @ ..]
            if cmd == "capri-adamw" =>
        {
            let option_start = optimizer.iter().position(|arg| arg.starts_with("--")).unwrap_or(optimizer.len());
            let (optimizer, options) = optimizer.split_at(option_start);
            if !matches!(optimizer.len(), 2 | 3) || !options.len().is_multiple_of(2) {
                return Err("expected PEAK_LR WEIGHT_DECAY [EMBEDDING_DECAY] [--training-seed SEED] [--train-rows ROWS]".into());
            }
            let mut training = stacks::TrainingOptions::default();
            for pair in options.chunks_exact(2) {
                match pair[0].as_str() {
                    "--training-seed" if training.seed.is_none() => training.seed = Some(pair[1].parse()?),
                    "--train-rows" if training.rows.is_none() => training.rows = Some(pair[1].parse()?),
                    flag => return Err(format!("unknown or repeated training option {flag}").into()),
                }
            }
            let plan = adamw_plan::AdamWPlan::trial(
                schedule, beta1.parse()?, beta2.parse()?, epsilon.parse()?,
            )?;
            sweep::run_adamw(
                depth.parse()?,
                stacks::Width::new(width.parse()?)?,
                seed.parse()?,
                cap.parse()?,
                Path::new(directory),
                AdamW::ABMOD32_FAST.with_overrides(optimizer)?,
                plan,
                training,
            )
        }
        [cmd, depth, seed, cap, directory, width @ ..] if cmd == "capri-mini" => {
            let width = match width {
                [] => 32,
                [width] => width.parse()?,
                _ => return Err("expected at most one capri-mini FFN width".into()),
            };
            sweep::run_capri_mini(depth.parse()?, seed.parse()?, cap.parse()?, Path::new(directory), width)
        }
        [cmd, width, depth, table, trial, rest @ ..] if cmd == "capri-micro-inits" => {
            let (seeds, names) = match rest {
                [first, names @ ..] if first.starts_with("--seeds=") => {
                    let seeds = first["--seeds=".len()..]
                        .split(',')
                        .map(|seed| seed.parse())
                        .collect::<std::result::Result<Vec<u32>, _>>()?;
                    (seeds, names)
                }
                names => (micro::SEEDS.to_vec(), names),
            };
            micro::run_initializations(
                width.parse()?,
                depth.parse()?,
                Path::new(table),
                &micro::Trial::parse(trial)?,
                &seeds,
                names,
            )
        }
        [cmd, width, depth, hidden, table, seeds, rest @ ..]
            if matches!(
                cmd.as_str(),
                "capri-micro" | "capri-micro-v1-silu" | "capri-micro-v1-relu" | "capri-micro-v2"
            ) =>
        {
            let seeds = seeds
                .split(',')
                .map(|seed| seed.parse())
                .collect::<std::result::Result<Vec<u32>, _>>()?;
            let (flags, trials): (Vec<_>, Vec<_>) =
                rest.iter().partition(|value| value.starts_with("--"));
            let (mut race, mut whole, mut random, mut task) = (false, false, None, None);
            let mut narrow = false;
            let mut encoder = None;
            let mut tf32 = None;
            let mut mma_forward = None;
            let mut rms_epsilon = None;
            let mut forward46 = false;
            let mut full_table = false;
            let mut backward_rotation = None;
            let mut coverage = None;
            let mut native = false;
            let mut native_convert = false;
            let mut decoded = false;
            let mut coins = None;
            for flag in flags {
                if let Some(value) = flag.strip_prefix("--rms-eps=") {
                    let epsilon: f64 = value.parse()?;
                    let rounded = epsilon as f32;
                    if cmd == "capri-micro" || rms_epsilon.replace(epsilon).is_some() {
                        return Err("select one --rms-eps for the v1 model".into());
                    }
                    if epsilon < 0.0 || !rounded.is_finite() || (epsilon > 0.0 && rounded == 0.0) {
                        return Err("RMS epsilon must be zero or positive and representable in FP32 range".into());
                    }
                    continue;
                }
                if let Some(value) = flag
                    .strip_prefix("--four-bit-coverage=")
                    .or_else(|| flag.strip_prefix("--nvfp4-coverage="))
                {
                    let policy = match value {
                        "all-projections" => engine::Coverage::AllProjections,
                        "all-weights" => engine::Coverage::AllWeights,
                        _ => return Err("select --four-bit-coverage=all-projections|all-weights".into()),
                    };
                    if coverage.replace((value, policy)).is_some() {
                        return Err("select one four-bit coverage".into());
                    }
                    continue;
                }
                if let Some(value) = flag.strip_prefix("--rounding-coins=") {
                    let policy = match value {
                        "24" => engine::Coins::Word24,
                        "24-stratified" => engine::Coins::Stratified24,
                        "24-fitted" => engine::Coins::Fitted24,
                        "24-head" => engine::Coins::Head24,
                        "4x8" => engine::Coins::Word4x8,
                        "4x8-fit" => engine::Coins::Fitted4x8,
                        "4" => engine::Coins::Eager4,
                        "3+1" => engine::Coins::ThreePlusOne,
                        "2+2" => engine::Coins::TwoPlusTwo,
                        "3" => engine::Coins::Fixed3,
                        _ => return Err("select --rounding-coins=4x8|4x8-fit|24|24-stratified|24-fitted|24-head|4|3+1|2+2|3".into()),
                    };
                    if coins.replace(policy).is_some() {
                        return Err("select one rounding coin policy".into());
                    }
                    continue;
                }
                if let Some(rotation) = flag.strip_prefix("--backward-rotation=") {
                    if !matches!(rotation, "rht" | "identity") || backward_rotation.replace(rotation).is_some() {
                        return Err("select one --backward-rotation=rht|identity".into());
                    }
                    continue;
                }
                if let Some(name) = flag.strip_prefix("--recipe=") {
                    if cmd == "capri-micro" || encoder.is_some() || tf32.is_some() {
                        return Err("--recipe requires a v1 model with one precision policy".into());
                    }
                    let mode = match name {
                        "mosaic" => engine::Rounding::Mosaic,
                        "capri-nvfp4" | "capri-nvfp4-v1" | "capri-nvfp4-backward" => {
                            engine::Rounding::CapriNvfp4
                        }
                        "capri-mxfp4" => engine::Rounding::CapriBlock {
                            grid: engine::BlockGrid::Mxfp4,
                            identity: false,
                        },
                        "capri-int4" => engine::Rounding::CapriBlock {
                            grid: engine::BlockGrid::Int4,
                            identity: false,
                        },
                        "nvidia" => engine::Rounding::Nvidia,
                        "four-over-six-nvidia" => engine::Rounding::FourOverSixNvidia,
                        "quartet-mixed" => engine::Rounding::EdenMixed,
                        _ => return Err(format!("unknown recipe {name}").into()),
                    };
                    encoder = Some((name, mode));
                    continue;
                }
                if let Some(name) = flag.strip_prefix("--backward=") {
                    if encoder.is_some() || tf32.is_some() {
                        return Err("select one precision policy".into());
                    }
                    if cmd == "capri-micro" {
                        return Err("--backward requires the v1 command".into());
                    }
                    if matches!(name, "tf32" | "tf32-ffn") {
                        tf32 = Some(name);
                    } else {
                        encoder = Some((name, engine::Rounding::parse(name)?));
                    }
                    continue;
                }
                if let Some(path) = flag.strip_prefix("--task=") {
                    task = Some(micro::Task::read(Path::new(path))?);
                    continue;
                }
                match flag.strip_prefix("--random=") {
                    Some(search) => random = Some(search),
                    None if flag == "--native-nvfp4" => native = true,
                    None if flag == "--decoded-nvfp4" => decoded = true,
                    None if flag == "--native-convert" => { native = true; native_convert = true; }
                    None if flag == "--forward46" => forward46 = true,
                    None if matches!(flag.as_str(), "--forward=tf32" | "--forward=bf16-mma") => {
                        let factors = if flag == "--forward=tf32" {
                            engine::MmaFactors::Tf32
                        } else {
                            engine::MmaFactors::Bf16
                        };
                        if mma_forward.replace(factors).is_some() {
                            return Err("select one forward precision".into());
                        }
                    }
                    None if flag == "--full-table" => full_table = true,
                    None if flag == "--narrow" => narrow = true,
                    None if flag == "--race" => race = true,
                    None if flag == "--whole" => whole = true,
                    None => return Err(format!("unknown option {flag}").into()),
                }
            }
            let v2 = cmd == "capri-micro-v2";
            if v2
                && (narrow
                    || encoder.is_some()
                    || tf32.is_some()
                    || mma_forward.is_some()
                    || rms_epsilon.is_some()
                    || forward46
                    || backward_rotation.is_some()
                    || coverage.is_some()
                    || native
                    || decoded
                    || coins.is_some())
            {
                return Err("capri-micro-v2 multiplies in FP32 and takes no precision option".into());
            }
            if mma_forward.is_some() && (cmd == "capri-micro" || forward46 || encoder.is_some()) {
                return Err("the MMA forward modes require dense Micro v1 projections".into());
            }
            if decoded && native {
                return Err("choose either decoded or native NVFP4 products".into());
            }
            if native_convert && !encoder.is_some_and(|(_, mode)| mode == engine::Rounding::CapriNvfp4) {
                return Err("--native-convert requires --recipe=capri-nvfp4".into());
            }
            if coins.is_some() && !encoder.is_some_and(|(_, m)| m == engine::Rounding::CapriNvfp4) {
                return Err("--rounding-coins requires --recipe=capri-nvfp4".into());
            }
            if (native || decoded) && !encoder.is_some_and(|(_, m)| matches!(m, engine::Rounding::Mosaic | engine::Rounding::CapriNvfp4)) {
                return Err("NVFP4 backend selection requires --recipe=capri-nvfp4 or --recipe=mosaic".into());
            }
            if let Some(rotation) = backward_rotation {
                let (name, mode) =
                    encoder.ok_or("--backward-rotation requires a Capri four-bit recipe")?;
                encoder = Some((name, mode.with_rotation(rotation == "identity")?));
            }
            if coverage.is_some() && !encoder.is_some_and(|(_, mode)| mode.is_capri()) {
                return Err("--four-bit-coverage requires a Capri four-bit recipe".into());
            }
            let backward_only = encoder.is_some_and(|(name, _)| name == "capri-nvfp4-backward");
            if backward_only && coverage.is_some() {
                return Err("capri-nvfp4-backward already covers every backward projection and fixes evaluation at mixed precision".into());
            }
            let trials = match random {
                Some(search) if trials.is_empty() => {
                    let fields: Vec<u64> = search
                        .split(',')
                        .map(|value| value.parse())
                        .collect::<std::result::Result<_, _>>()?;
                    let [seed, count, epochs] = fields[..] else {
                        return Err("expected --random=SEARCH_SEED,COUNT,EPOCHS".into());
                    };
                    micro::random_trials(seed, count.try_into()?, epochs.try_into()?)?
                }
                Some(_) => return Err("pass either --random or trials".into()),
                None => trials
                    .into_iter()
                    .map(|trial| micro::Trial::parse(trial))
                    .collect::<Result<_>>()?,
            };
            let vocabulary = task.as_ref().map_or(data::P, |task: &micro::Task| task.vocabulary);
            let mask = if v2 { micro::CAPRI_MICRO_V2 } else { micro::CAPRI_NORM };
            let mut lab = micro::Lab::with_mask(
                width.parse()?,
                depth.parse()?,
                hidden.parse()?,
                vocabulary,
                mask,
            )?;
            let flags = (race, whole);
            if forward46 && encoder.is_some_and(|(_, mode)| mode.mixed_precision()) {
                return Err("--recipe specifies its own forward path".into());
            }
            if forward46 && encoder.is_none() {
                return Err("--forward46 requires --backward".into());
            }
            lab.gpu.narrow_products = narrow;
            lab.full_table = full_table;
            let mut output = Path::new(table).to_owned();
            if v2 {
                lab.configure_v1(true);
                lab.gpu.fp32_products();
                let criterion = if full_table { "-full" } else { "" };
                output = output.join(format!("{cmd}-w{width}-d{depth}-h{hidden}{criterion}.csv"));
            } else if cmd != "capri-micro" {
                lab.configure_v1(cmd.ends_with("silu"));
                let kernel = if narrow { "-narrow" } else { "" };
                let mut suffix = String::new();
                if mma_forward.is_some() || tf32.is_some() {
                    let gradients = match tf32 {
                        Some("tf32") => engine::Tf32Gradients::All,
                        Some(_) => engine::Tf32Gradients::Ffn,
                        None => engine::Tf32Gradients::Off,
                    };
                    lab.gpu.enable_tf32(mma_forward, gradients)?;
                    if let Some(factors) = mma_forward {
                        suffix.push_str(match factors {
                            engine::MmaFactors::Tf32 => "-fwd-tf32",
                            engine::MmaFactors::Bf16 => "-fwd-bf16-mma",
                        });
                    }
                    if let Some(name) = tf32 {
                        suffix.push('-');
                        suffix.push_str(name);
                    }
                }
                if let Some((name, mode)) = encoder {
                    let (default_convert, default_coins) = mode.default_nvfp4(lab.gpu.cuda.sm());
                    let native_convert = native_convert || (default_convert && !native && !decoded);
                    let native = native || native_convert;
                    let (scope, draws) = if backward_only {
                        (engine::Coverage::BackwardOnly, engine::Coins::Word24)
                    } else {
                        (coverage.map_or(engine::Coverage::Recipe, |(_, policy)| policy), default_coins)
                    };
                    let coins = coins.unwrap_or(draws);
                    lab.gpu.set_rounding_backend(
                        mode,
                        forward46,
                        scope,
                        native,
                        coins,
                    )?;
                    let forward = if forward46 { "-46" } else { "" };
                    let rotation = if backward_rotation == Some("identity") {
                        "-identity"
                    } else {
                        ""
                    };
                    // Keep v1 filenames stable for historical sweeps. Corrected
                    // runs must never resume from an uncorrected CSV.
                    let recipe = match name {
                        "capri-nvfp4" => "capri-nvfp4-replay",
                        "capri-nvfp4-v1" => "capri-nvfp4",
                        _ => name,
                    };
                    suffix = format!("-{recipe}{rotation}{forward}");
                    if native { suffix.push_str("-native"); }
                    if native_convert {
                        lab.gpu.enable_native_conversion()?;
                        suffix.push_str("-cvt");
                    }
                    // Runs before the 4x8 default carry no suffix: keep 24 unmarked.
                    if coins != engine::Coins::Word24 {
                        suffix.push_str("-coins-");
                        suffix.push_str(coins.label());
                    }
                    if let Some((scope, _)) = coverage {
                        suffix.push('-');
                        suffix.push_str(scope);
                    }
                }
                if let Some(epsilon) = rms_epsilon {
                    lab.gpu.rms_epsilon = epsilon;
                    if epsilon != engine::DEFAULT_RMS_EPSILON {
                        suffix.push_str(&format!("-rms{epsilon:e}"));
                    }
                }
                let criterion = if full_table { "-full" } else { "" };
                output = output.join(format!(
                    "{cmd}-w{width}-d{depth}-h{hidden}{kernel}{suffix}{criterion}.csv"
                ));
            }
            if backward_only {
                println!("Capri uses FP32 training forward products, NVFP4 backward products, and mixed NVFP4 evaluation. No gradient replay.");
            }
            if encoder.is_some_and(|(name, _)| name == "capri-nvfp4") {
                println!("Capri NVFP4 corrects the full gradient with a fair FP32 replay. Keep the .bits files beside the CSV to repeat the run. Use --recipe=capri-nvfp4-v1 for the original local rule.");
                lab.replay_table = Some(output.clone());
            }
            micro::run(&mut lab, &output, &seeds, &trials, flags, task.as_ref())
        }
        [cmd, seed, directory, rest @ ..] if cmd == "capri-projected-norms-grid" => {
            let (cap, options) = match rest {
                [cap, options @ ..] if !cap.starts_with("--") => (cap.parse()?, options),
                options => (1000, options),
            };
            let grid = sweep::ProjectedGrid::from_args(options)?;
            sweep::run_projected_norms_grid(seed.parse()?, cap, Path::new(directory), &grid)
        }
        [cmd, directory] if cmd == "capri-embedding-report" => {
            print!("{}", sweep::embedding_report(Path::new(directory))?);
            Ok(())
        }
        [cmd, depth, seed, cap, directory, width, rest @ ..] if cmd == "capri-projected-norms" => {
            let (logit_scale, masks) = match rest {
                [first, masks @ ..] if first == "--logit-scale" => (true, masks),
                masks => (false, masks),
            };
            let masks = masks
                .iter()
                .map(|mask| mask.parse())
                .collect::<std::result::Result<_, _>>()?;
            sweep::run_projected_norms(
                depth.parse()?,
                seed.parse()?,
                cap.parse()?,
                Path::new(directory),
                width.parse()?,
                masks,
                logit_scale,
            )
        }
        [cmd, depth, seed, cap, directory, mask @ ..] if cmd == "rotate90" => {
            let depth = depth.parse()?;
            let mask = rotate90_mask(mask, Placement::ROTATE90_W32_HIDDEN_NORM)?;
            sweep::run_depth_masks(
                depth,
                seed.parse()?,
                cap.parse()?,
                Path::new(directory),
                depth,
                vec![mask.0],
            )
        }
        [cmd, depth, seed, cap, directory, scale_depth, masks @ ..]
            if cmd == "sweep-depth-masks" =>
        {
            let masks = masks
                .iter()
                .map(|mask| mask.parse())
                .collect::<std::result::Result<_, _>>()?;
            sweep::run_depth_masks(
                depth.parse()?,
                seed.parse()?,
                cap.parse()?,
                Path::new(directory),
                scale_depth.parse()?,
                masks,
            )
        }
        [cmd, seed, cap, directory] if cmd == "sweep-reset" => sweep::reset(seed.parse()?, cap.parse()?, Path::new(directory)),
        [cmd] if cmd == "check" => check::check(),
        [cmd, seed] if cmd == "initial-readout" => check::initial_readout(seed.parse()?),
        [cmd, checkpoint] if cmd == "dump-w32" => dump_w32(Path::new(checkpoint)),
        [arm, seed, cap, eval_every, output, optimizer @ ..] => {
            let arm = match arm.as_str() {
                "original" => Arm::Original,
                "peri" => Arm::Peri,
                "peri-gain" => Arm::PeriGain,
                "plain32" => Arm::Plain32,
                "ffn-norm32" => Arm::FfnNorm32,
                "abmod32" => Arm::Abmod32,
                "abmod32-ffn-norm" => Arm::Abmod32FfnNorm,
                "abmod32-sum-norm" => Arm::Abmod32SumNorm { norm_operands: true, norm_readout: true },
                "abmod32-sum-raw-readout" => Arm::Abmod32SumNorm { norm_operands: true, norm_readout: false },
                "abmod32-sum-raw-rows" => Arm::Abmod32SumNorm { norm_operands: false, norm_readout: false },
                "abmod32-raw-norm-sum" => Arm::Abmod32RawInput(ResidualNorm::Sum),
                "abmod32-raw-norm-branch-and-sum" => Arm::Abmod32RawInput(ResidualNorm::BranchAndSum),
                "abmod32-raw-norm-branch" => Arm::Abmod32RawInput(ResidualNorm::Branch),
                "input-both" => Arm::Input { rows: true, sum: true },
                "input-rows" => Arm::Input { rows: true, sum: false },
                "input-sum" => Arm::Input { rows: false, sum: true },
                "input-none" => Arm::Input { rows: false, sum: false },
                _ => return Err("unknown arm; use original, peri, peri-gain, plain32, ffn-norm32, abmod32, abmod32-ffn-norm, abmod32-sum-norm, abmod32-sum-raw-readout, abmod32-sum-raw-rows, abmod32-raw-norm-sum, abmod32-raw-norm-branch-and-sum, abmod32-raw-norm-branch, input-both, input-rows, input-sum or input-none".into()),
            };
            let cap: u32 = cap.parse()?;
            let eval_every: u32 = eval_every.parse()?;
            if !(1..=10000).contains(&cap) || !(1..=cap).contains(&eval_every) {
                return Err("require 1 <= evaluation interval <= cap <= 10000".into());
            }
            run(arm, seed.parse()?, cap, eval_every, Path::new(output), AdamW::from_args(optimizer, arm)?)
        }
        _ => Err(
            "usage: rotate90-analytic check | capri-nhop SEED UPDATES NEW_DIRECTORY [LAYERS [SCALE_DEPTH [mini|capri]]] | capri-mini DEPTH SEED CAP DIRECTORY [FFN_WIDTH] | capri-micro-inits WIDTH DEPTH NEW_CSV TRIAL [--seeds=SEED,...] [INITIALIZATION ...] | capri-micro-v1-{silu,relu} WIDTH DEPTH FFN_WIDTH OUT_DIR SEEDS TRIAL... [--narrow] [--full-table] [--rms-eps=VALUE] [--forward=tf32|bf16-mma] [--backward=tf32|tf32-ffn | --backward=pivot|lane|variance|stratified|eden [--forward46] | --recipe=nvidia|quartet-mixed|four-over-six-nvidia|mosaic|capri-nvfp4|capri-nvfp4-v1|capri-nvfp4-backward|capri-mxfp4|capri-int4 [--decoded-nvfp4|--native-nvfp4|--native-convert] [--rounding-coins=4x8|4x8-fit|24|24-stratified|24-fitted|24-head|4|3+1|2+2|3] [--backward-rotation=rht|identity] [--four-bit-coverage=all-projections|all-weights]] | capri-micro WIDTH DEPTH FFN_WIDTH TABLE SEED[,SEED] (--random=SEARCH_SEED,COUNT,EPOCHS | TRIAL ...) [--race] [--whole] [--task=ROWS] | capri-projected-norms-grid SEED DIRECTORY [CAP] [--depths D,D] [--activations relu,silu,swiglu] [--ffn-width WIDTH] [--reuse DIRECTORY] | capri-embedding-report DIRECTORY | capri-projected-norms DEPTH SEED CAP DIRECTORY FFN_WIDTH [--logit-scale] [MASK ...] (FFN_WIDTH 32, 64, 128 or 256, or 96 for the SwiGLU masks; --logit-scale multiplies the scores by 1/sqrt(32)) | capri-sgd DEPTH SEED CAP DIRECTORY LR [WIDTH] | capri-adamw WIDTH DEPTH SEED CAP DIRECTORY SCHEDULE BETA1 BETA2 EPSILON PEAK_LR WEIGHT_DECAY [EMBEDDING_DECAY] [--training-seed SEED] [--train-rows ROWS] | capri-wsd DEPTH SEED CAP DIRECTORY [PEAK_LR WEIGHT_DECAY [WIDTH]] | rotate90 DEPTH SEED CAP DIRECTORY [MASK] | stack DEPTH SEED CAP NEW_CSV | rotate90-argand DEPTH SEED CAP NEW_CSV [MASK] | sweep SEED CAP DIRECTORY | sweep-depth DEPTH SEED CAP DIRECTORY | sweep-depth-masks DEPTH SEED CAP DIRECTORY SCALE_DEPTH MASK [MASK ...] | sweep-reset SEED CAP DIRECTORY | initial-readout SEED | dump-w32 CHECKPOINT | ARM SEED CAP EVAL_EVERY NEW_CSV [LR WEIGHT_DECAY [EMBEDDING_DECAY]]"
                .into(),
        ),
    }
}
