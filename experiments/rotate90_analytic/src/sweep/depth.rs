//! Restartable queue of all nine-bit masks for a W32 residual stack. Many masks train together on
//! the GPU (see `stacks`), and each is written as a case of the queue when it stops.
use super::{
    OPTIMIZER, Placement, Stats, atomic_write, embeddings, load_queue,
    progress::{Cell, Progress},
    report, reuse, wave, writer_lock,
};
use crate::{
    AdamW, Arm, Result,
    activations::Activation,
    adamw_plan::AdamWPlan,
    data::{BATCH, HALF, P, Sampler, Split},
    engine::Engine,
    initialization::Initialization,
    stacks::{self, Cases, TrainingOptions, Update, Width},
};
use std::{
    collections::BTreeMap,
    fmt::Write as _,
    fs,
    io::ErrorKind,
    num::NonZeroU16,
    path::{Path, PathBuf},
    time::Instant,
};

/// Masks that may train together, if the GPU has the memory.
const TOGETHER: usize = 128;

struct Selection<'a> {
    shape: stacks::Shape,
    scale_record: String,
    masks: &'a [u16],
}

pub fn run_depth(depth: NonZeroU16, seed: u32, cap: u32, directory: &Path) -> Result<()> {
    run_queue(depth, seed, cap, directory, 0..Placement::COUNT)
}

fn validate_masks(masks: &mut [u16], count: u32) -> Result<()> {
    masks.sort_unstable();
    if masks.is_empty()
        || masks.last().is_some_and(|&mask| u32::from(mask) >= count)
        || masks.windows(2).any(|pair| pair[0] == pair[1])
    {
        return Err(format!("expected distinct mask IDs in 0..{count}").into());
    }
    Ok(())
}

/// Train a fixed selection with a multiplier that can be varied independently of layer count.
pub fn run_depth_masks(
    depth: NonZeroU16,
    seed: u32,
    cap: u32,
    directory: &Path,
    scale_depth: NonZeroU16,
    mut masks: Vec<u16>,
) -> Result<()> {
    validate_masks(&mut masks, Placement::COUNT.into())?;
    run(
        depth,
        seed,
        cap,
        directory,
        OPTIMIZER,
        masks.iter().copied(),
        Some(Selection {
            shape: stacks::Shape::at_scale_depth(
                usize::from(depth.get()),
                usize::from(scale_depth.get()),
            ),
            scale_record: format!("scale_depth={scale_depth}"),
            masks: &masks,
        }),
    )
}

pub(crate) fn run_activation(
    activation: Activation,
    seed: u32,
    cap: u32,
    directory: &Path,
) -> Result<()> {
    let depth = NonZeroU16::new(256).unwrap();
    let mask = Placement::ROTATE90_W32_HIDDEN_NORM.0;
    run(
        depth,
        seed,
        cap,
        directory,
        OPTIMIZER,
        [mask],
        Some(Selection {
            shape: stacks::Shape {
                activation,
                ..stacks::Shape::at_depth(usize::from(depth.get()))
            },
            scale_record: format!("scale_depth={depth}\nactivation={}", activation.name()),
            masks: &[mask],
        }),
    )
}

pub(crate) fn run_initialization(
    initialization: Initialization,
    depth: NonZeroU16,
    seed: u32,
    cap: u32,
    directory: &Path,
) -> Result<()> {
    let mask = Placement::ROTATE90_W32_HIDDEN_NORM.0;
    run(
        depth,
        seed,
        cap,
        directory,
        OPTIMIZER,
        [mask],
        Some(Selection {
            shape: stacks::Shape {
                initialization,
                ..stacks::Shape::at_depth(usize::from(depth.get()))
            },
            scale_record: format!("scale_depth={depth}\ninitialization={}", initialization.0),
            masks: &[mask],
        }),
    )
}

pub(crate) fn run_capri_mini(
    depth: NonZeroU16,
    seed: u32,
    cap: u32,
    directory: &Path,
    ffn_width: usize,
) -> Result<()> {
    if ffn_width == 32 {
        return run_initialization(Initialization::EMBEDDING_HE, depth, seed, cap, directory);
    }
    run_projected(
        depth,
        seed,
        cap,
        directory,
        ffn_width,
        &[Placement::ROTATE90_W32_HIDDEN_NORM.0],
        false,
        true,
        None,
        None,
        false,
    )
}

pub(crate) fn run_projected_norms(
    depth: NonZeroU16,
    seed: u32,
    cap: u32,
    directory: &Path,
    ffn_width: usize,
    mut masks: Vec<u16>,
    logit_scale: bool,
) -> Result<()> {
    let layout = stacks::Layout::projected(ffn_width);
    if masks.is_empty() {
        let activation = match layout {
            Some(stacks::Layout::SwiGlu96) => Placement::SWIGLU,
            _ => 0,
        };
        masks.extend((0..Placement::PROJECTED_COUNT).map(|mask| mask | activation));
    }
    validate_masks(&mut masks, match layout {
        Some(_) => 1 << 16,
        None => Placement::PROJECTED_COUNT.into(),
    })?;
    run_projected(
        depth,
        seed,
        cap,
        directory,
        ffn_width,
        &masks,
        layout.is_some(),
        true,
        None,
        None,
        logit_scale,
    )
}

/// The inner columns of the pointwise activations, four times the width, and of SwiGLU, whose gate
/// and value make it as large with three.
const GRID: [(&str, u16, usize); 3] = [
    ("relu", 0, 128),
    ("silu", Placement::SILU, 128),
    ("swiglu", Placement::SWIGLU, 96),
];

/// The depths of the grid and, for each activation, its name, its bit and its FFN width.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ProjectedGrid {
    depths: Vec<NonZeroU16>,
    cells: Vec<(&'static str, u16, usize)>,
    /// The directory of another grid, whose finished cases this one takes.
    reuse: Option<PathBuf>,
}

impl ProjectedGrid {
    /// The whole grid, or the part of it that the options choose: `--depths D,D`,
    /// `--activations NAME,NAME` and `--ffn-width WIDTH`. `--reuse DIRECTORY` takes the finished
    /// cases of another grid with the same settings.
    pub(crate) fn from_args(args: &[String]) -> Result<Self> {
        let mut depths = [128, 256, 512].map(|depth| NonZeroU16::new(depth).unwrap()).to_vec();
        let mut cells = GRID.to_vec();
        let mut width = None;
        let mut reuse = None;
        for pair in args.chunks(2) {
            let [option, value] = pair else {
                return Err("expected a value after the last option of the grid".into());
            };
            match option.as_str() {
                "--depths" => {
                    depths = value.split(',').map(str::parse).collect::<std::result::Result<_, _>>()?;
                }
                "--activations" => {
                    cells = value
                        .split(',')
                        .map(|name| {
                            let cell = GRID.into_iter().find(|cell| cell.0 == name);
                            cell.ok_or_else(|| "expected the activations relu, silu or swiglu".into())
                        })
                        .collect::<Result<_>>()?;
                }
                "--ffn-width" => width = Some(value.parse()?),
                "--reuse" => reuse = Some(PathBuf::from(value)),
                _ => return Err("expected --depths, --activations, --ffn-width or --reuse".into()),
            }
        }
        for (_, activation, ffn_width) in &mut cells {
            *ffn_width = width.unwrap_or(*ffn_width);
            let layout = stacks::Layout::projected(*ffn_width);
            if !layout.is_some_and(|layout| layout.has(*activation)) {
                return Err("expected FFN width 32, 64 or 128 of relu and silu, or 96 of swiglu".into());
            }
        }
        Ok(Self { depths, cells, reuse })
    }
}

pub(crate) fn run_projected_norms_grid(
    seed: u32,
    cap: u32,
    directory: &Path,
    grid: &ProjectedGrid,
) -> Result<()> {
    if let Some(source) = &grid.reuse
        && !source.try_exists()?
    {
        return Err(format!("{} does not exist", source.display()).into());
    }
    // Another grid may not have this cell.
    let source = |cell: &str| {
        let source = grid.reuse.as_ref()?.join(cell);
        source.join("protocol.txt").exists().then_some(source)
    };
    let mut runs = Vec::new();
    let mut cells = Vec::new();
    for &depth in &grid.depths {
        for &(name, activation, ffn_width) in &grid.cells {
            let cell = if GRID.contains(&(name, activation, ffn_width)) {
                format!("d{depth}-{name}")
            } else {
                format!("d{depth}-{name}-h{ffn_width}")
            };
            let layout = stacks::Layout::projected(ffn_width).ok_or("expected a projected FFN width")?;
            let masks = projected_grid_masks(activation);
            let (own, reused) = (directory.join(&cell), source(&cell));
            let finished = masks.iter().filter(|mask| {
                let case = format!("case-{mask:03}");
                own.join(&case).exists() || reused.as_ref().is_some_and(|from| from.join(&case).exists())
            });
            cells.push(Cell {
                name: cell,
                // The time of an update is about proportional to the weights.
                cost: layout.parameters(usize::from(depth.get())) as f64,
                finished: finished.count(),
                masks: masks.len(),
            });
            runs.push((depth, ffn_width, masks));
        }
    }
    let names: Vec<_> = cells.iter().map(|cell| cell.name.clone()).collect();
    let mut progress = Progress::new(cells, cap);
    for (at, ((depth, ffn_width, masks), cell)) in runs.into_iter().zip(names).enumerate() {
        progress.enter(at);
        run_projected(
            depth,
            seed,
            cap,
            &directory.join(&cell),
            ffn_width,
            &masks,
            true,
            false,
            source(&cell).as_deref(),
            Some(&mut progress),
            false,
        )?;
    }
    println!("{}", embeddings::report(directory)?);
    Ok(())
}

/// The masks of the grid that have the activation: the embedding rows normalized in all three places
/// or in none, the joint norm of the operands, every other site, and the gain.
pub(crate) fn projected_grid_masks(activation: u16) -> Vec<u16> {
    (0..=u16::MAX)
        .filter(|&mask| mask & (Placement::SILU | Placement::SWIGLU) == activation)
        .filter(|&mask| matches!(mask & Placement::EMBEDDINGS, 0 | Placement::EMBEDDINGS))
        .collect()
}

pub(super) fn run_projected(
    depth: NonZeroU16,
    seed: u32,
    cap: u32,
    directory: &Path,
    ffn_width: usize,
    masks: &[u16],
    fused: bool,
    save_checkpoints: bool,
    reuse: Option<&Path>,
    progress: Option<&mut Progress>,
    logit_scale: bool,
) -> Result<()> {
    if !matches!(ffn_width, 32 | 64 | 96 | 128 | 256) {
        return Err("expected a projected FFN width of 32, 64, 128 or 256, or 96 for SwiGLU".into());
    }
    if !(1..=i32::MAX as u32).contains(&cap) {
        return Err("expected a positive update budget within the AdamW exponent range".into());
    }
    let columns = report::projected_columns(masks);
    let layout = stacks::Layout::projected(ffn_width);
    if fused && !masks.iter().all(|&mask| layout.is_some_and(|layout| layout.has(mask))) {
        return Err(
            "FFN width 96 is of the SwiGLU masks, which have no SiLU bit, and the other widths of the rest".into(),
        );
    }
    let layout = layout.filter(|_| fused);
    if logit_scale && layout.is_none() {
        return Err("the scores are scaled by the fused kernels only".into());
    }
    let (version, score_every, forward) = if let Some(layout) = layout {
        (
            match columns.len() {
                1 => "rotate90-capri-projected-fused-v3",
                4 => "rotate90-capri-projected-fused-v4",
                5 => "rotate90-capri-projected-fused-v5",
                6 => "rotate90-capri-projected-fused-v6",
                _ => "rotate90-capri-projected-fused-v7",
            },
            layout.score_every(),
            "tensor-core-bf16",
        )
    } else {
        ("rotate90-capri-projected-v2", 10, "bf16-operands-fp32-gemm")
    };
    let mut protocol = format!(
        "{version}\ndepth={depth}\nseed={seed}\ncap={cap}\nscore_every={score_every}\n{optimizer}forward={forward}\nbackward=fp32\nffn_width={ffn_width}\nscale_depth={depth}\ninitialization={}\n{checkpoints}masks={masks:?}\n",
        Initialization::EMBEDDING_HE.0,
        optimizer = optimizer_record(OPTIMIZER),
        checkpoints = if save_checkpoints { "" } else { "save_checkpoints=false\n" },
    );
    if logit_scale {
        protocol.push_str("logit_scale=1/sqrt(32)\n");
    }
    if let Some(source) = reuse {
        take_cases(source, directory, &protocol, masks)?;
    }
    run_selected(
        wave::Output {
            directory,
            seed,
            cap,
            score_every,
            depth: Some(depth),
            width: Width::FULL,
            projected_width: Some(ffn_width),
            projected_columns: columns,
            save_checkpoints,
            total: masks.len().try_into()?,
            optimizer: report::adamw_description(OPTIMIZER),
            completed: Vec::new(),
        },
        true,
        &protocol,
        masks.iter().copied(),
        progress,
        |pending, cases| {
            if let Some(layout) = layout {
                let shape = stacks::Shape {
                    layout,
                    initialization: Initialization::EMBEDDING_HE,
                    logit_scale,
                    ..stacks::Shape::at_depth(usize::from(depth.get()))
                };
                return stacks::run(shape, seed, cap, OPTIMIZER, pending.into(), TOGETHER, cases);
            }
            for mask in pending {
                let arm = Arm::CapriProjectedStack {
                    depth,
                    width: 32,
                    hidden: ffn_width,
                    mask,
                };
                train_dense(arm, seed, cap, score_every, mask, cases, |gpu, step| {
                    gpu.update(step, OPTIMIZER)
                })?;
            }
            Ok(())
        },
    )
}

pub(crate) fn run_adamw(
    depth: NonZeroU16,
    width: Width,
    seed: u32,
    cap: u32,
    directory: &Path,
    optimizer: AdamW,
    adamw: AdamWPlan,
    training: TrainingOptions,
) -> Result<()> {
    let mask = Placement::ROTATE90_W32_HIDDEN_NORM.0;
    let initialization = Initialization::EMBEDDING_HE;
    if training
        .rows
        .is_some_and(|rows| !(4..=HALF).contains(&rows) || !rows.is_multiple_of(4))
    {
        return Err(format!("training rows must be a multiple of four in 4..={HALF}").into());
    }
    let polish = adamw.polish();
    if polish.is_some_and(|(prefix, _)| prefix >= cap) {
        return Err("the WSD prefix must end before the training budget".into());
    }
    let min_lr = if adamw.name() == "wsd" || polish.is_some() {
        0.0
    } else {
        let peak = optimizer.learning_rate;
        adamw.rate(peak, 1, cap).min(adamw.rate(peak, cap, cap))
    };
    let mut scale_record = format!(
        "scale_depth={depth}\ninitialization={}\nadamw={}\nbeta1={}\nbeta2={}\nwarmup={}\ncooldown_start={}\nmin_lr={min_lr}\nstop=budget",
        initialization.0,
        adamw.name(),
        adamw.beta1,
        adamw.beta2,
        adamw.warmup(cap),
        adamw.cooldown_start(cap),
    );
    if let Some((prefix, ratio)) = polish {
        let tail_rate = optimizer.learning_rate * ratio;
        write!(
            scale_record,
            "\npolish_start={prefix}\npolish_ratio={ratio}\npolish_lr={tail_rate}"
        )?;
    }
    if adamw.epsilon != AdamWPlan::WSD.epsilon {
        write!(scale_record, "\nepsilon={}", adamw.epsilon)?;
    }
    if let Some(training_seed) = training.seed {
        write!(scale_record, "\ntraining_seed={training_seed}")?;
    }
    if let Some(rows) = training.rows.filter(|&rows| rows != HALF) {
        write!(scale_record, "\ntrain_rows={rows}")?;
    }
    if width != Width::FULL {
        write!(
            scale_record,
            "\nwidth={}\nlayout=compact-with-w32-tiles",
            width.get()
        )?;
    }
    run(
        depth,
        seed,
        cap,
        directory,
        optimizer,
        [mask],
        Some(Selection {
            shape: stacks::Shape {
                initialization,
                update: Update::AdamW(adamw),
                width,
                training,
                ..stacks::Shape::at_depth(usize::from(depth.get()))
            },
            scale_record,
            masks: &[mask],
        }),
    )
}

pub(crate) fn run_sgd(
    depth: NonZeroU16,
    seed: u32,
    cap: u32,
    directory: &Path,
    learning_rate: f64,
    width: usize,
) -> Result<()> {
    let rate = learning_rate as f32;
    if !rate.is_finite() || rate <= 0.0 {
        return Err("SGD requires a finite positive FP32 learning rate".into());
    }
    let mask = Placement::ROTATE90_W32_HIDDEN_NORM.0;
    let initialization = Initialization::EMBEDDING_HE;
    if width == Width::W64.get() {
        const SCORE_EVERY: u32 = 100;
        if cap == 0 {
            return Err("expected a positive update budget".into());
        }
        let protocol = format!(
            "rotate90-capri-sgd-dense-v2\ndepth={depth}\nwidth={width}\nseed={seed}\ncap={cap}\nscore_every={SCORE_EVERY}\nlr={learning_rate}\nwd_e=0\nwd_a=0\nforward=bf16-operands-fp32-gemm\nbackward=fp32\nscale_depth={depth}\ninitialization={}\noptimizer=sgd\nschedule=none\nmodulus={P}\nbatch_size={BATCH}\nstop=perfect-or-budget\nmasks=[{mask}]\n",
            initialization.0
        );
        return run_selected(
            wave::Output {
                directory,
                seed,
                cap,
                score_every: SCORE_EVERY,
                depth: Some(depth),
                width: Width::W64,
                projected_width: None,
                projected_columns: &[],
                save_checkpoints: true,
                total: 1,
                optimizer: sgd_description(learning_rate),
                completed: Vec::new(),
            },
            true,
            &protocol,
            [mask],
            None,
            |pending, recorder| {
                if let Some(&mask) = pending.first() {
                    train_dense(
                        Arm::Capri64Stack(depth),
                        seed,
                        cap,
                        SCORE_EVERY,
                        mask,
                        recorder,
                        |gpu, _| gpu.update_sgd(rate),
                    )?;
                }
                Ok(())
            },
        );
    }
    if width != Width::FULL.get() {
        return Err("capri-sgd supports widths 32 and 64".into());
    }
    run(
        depth,
        seed,
        cap,
        directory,
        AdamW {
            learning_rate,
            embedding_decay: 0.0,
            weight_decay: 0.0,
        },
        [mask],
        Some(Selection {
            shape: stacks::Shape {
                initialization,
                update: Update::Sgd,
                ..stacks::Shape::at_depth(usize::from(depth.get()))
            },
            scale_record: format!(
                "scale_depth={depth}\ninitialization={}\noptimizer=sgd\nschedule=none\nmodulus={P}\nbatch_size={BATCH}\nstop=perfect-or-budget",
                initialization.0
            ),
            masks: &[mask],
        }),
    )
}

fn sgd_description(learning_rate: f64) -> String {
    format!("Minibatch SGD (up to {BATCH} rows), constant lr={learning_rate}.")
}

fn train_dense(
    arm: Arm,
    seed: u32,
    cap: u32,
    score_every: u32,
    mask: Placement,
    cases: &mut impl Cases,
    update: impl Fn(&Engine, u32) -> Result<()>,
) -> Result<()> {
    let mut gpu = Engine::new(arm, seed)?;
    println!(
        "{arm:?}, {} weights on {}",
        gpu.params.len(),
        gpu.cuda.name()
    );
    let split = Split::new(seed);
    let mut sampler = Sampler::new(seed);
    let mut stats = Stats::default();
    let mut best = None;
    let start = Instant::now();
    for step in 0..=cap {
        if step != 0 {
            let batch: Vec<_> = sampler.next().iter().map(|&i| split.train[i]).collect();
            gpu.forward(&batch)?;
            gpu.backward(batch.len())?;
            update(&gpu, step)?;
        }
        if !step.is_multiple_of(score_every) && step != cap {
            continue;
        }
        let (correct, loss) = gpu.batch_score(&split.heldout)?;
        if !loss.is_finite() {
            cases.nonfinite(mask, step)?;
            break;
        }
        if stats.observe(step, correct) {
            best = Some(gpu.params.read()?);
        }
        let seconds = if step == 0 {
            0.0
        } else {
            start.elapsed().as_secs_f64()
        };
        cases.observe(mask, step, correct, loss, seconds)?;
        if correct == HALF || step == cap {
            break;
        }
        if step.is_multiple_of(100) {
            cases.chunk(step.min(100))?;
        }
    }
    cases.finished(mask, best)
}

/// A calibration coefficient is measured directly and need not correspond to an integer depth.
#[cfg(test)]
pub(crate) fn run_depth_mask_at_scale(
    depth: NonZeroU16,
    seed: u32,
    cap: u32,
    directory: &Path,
    mask: Placement,
    scale: f32,
) -> Result<()> {
    if !scale.is_finite() || scale <= 0.0 || mask.0 >= Placement::COUNT {
        return Err("expected a finite positive multiplier and a mask ID in 0..512".into());
    }
    run(
        depth,
        seed,
        cap,
        directory,
        OPTIMIZER,
        std::iter::once(mask.0),
        Some(Selection {
            shape: stacks::Shape {
                scale,
                ..stacks::Shape::at_depth(usize::from(depth.get()))
            },
            scale_record: format!("alpha={scale}"),
            masks: &[mask.0],
        }),
    )
}

pub(super) fn run_queue(
    depth: NonZeroU16,
    seed: u32,
    cap: u32,
    directory: &Path,
    queue: std::ops::Range<u16>,
) -> Result<()> {
    run(depth, seed, cap, directory, OPTIMIZER, queue, None)
}

fn run(
    depth: NonZeroU16,
    seed: u32,
    cap: u32,
    directory: &Path,
    optimizer: AdamW,
    queue: impl IntoIterator<Item = u16>,
    selection: Option<Selection<'_>>,
) -> Result<()> {
    if !(1..=i32::MAX as u32).contains(&cap) {
        return Err("expected a positive update budget within the AdamW exponent range".into());
    }
    let mut protocol = protocol(depth, seed, cap, optimizer);
    let (shape, total) = if let Some(Selection {
        shape,
        scale_record,
        masks,
    }) = selection
    {
        writeln!(protocol, "{scale_record}\nmasks={masks:?}")?;
        (shape, masks.len() as u16)
    } else {
        (
            stacks::Shape::at_depth(usize::from(depth.get())),
            Placement::COUNT,
        )
    };
    run_selected(
        wave::Output {
            directory,
            seed,
            cap,
            score_every: 1,
            depth: Some(depth),
            width: shape.width,
            projected_width: None,
            projected_columns: &[],
            save_checkpoints: true,
            total,
            optimizer: match shape.update {
                Update::AdamW(_) => report::adamw_description(optimizer),
                Update::Sgd => sgd_description(optimizer.learning_rate),
            },
            completed: Vec::new(),
        },
        shape.update.stop_at_perfect(),
        &protocol,
        queue,
        None,
        |pending, recorder| {
            stacks::run(
                shape,
                seed,
                cap,
                optimizer,
                pending.into(),
                TOGETHER,
                recorder,
            )
        },
    )
}

/// Lock the directory of a sweep, whose protocol has to be this one.
fn open(directory: &Path, protocol: &str) -> Result<fs::File> {
    fs::create_dir_all(directory)?;
    let lock = writer_lock(directory)?;
    let manifest = directory.join("protocol.txt");
    if manifest.try_exists()? {
        if fs::read_to_string(&manifest)? != protocol {
            return Err(format!("{} has a different sweep protocol. Choose a fresh output directory to keep its results.", directory.display()).into());
        }
    } else {
        atomic_write(&manifest, protocol.as_bytes())?;
    }
    Ok(lock)
}

/// Take the finished cases of another grid before the directory is read.
fn take_cases(source: &Path, directory: &Path, protocol: &str, masks: &[u16]) -> Result<()> {
    let _lock = open(directory, protocol)?;
    let count = reuse::take(source, directory, protocol, masks)?;
    println!("{count} finished cases of {} reused", source.display());
    Ok(())
}

fn run_selected(
    output: wave::Output<'_>,
    stop_at_perfect: bool,
    protocol: &str,
    queue: impl IntoIterator<Item = u16>,
    progress: Option<&mut Progress>,
    train: impl FnOnce(Vec<Placement>, &mut Recorder<'_, '_>) -> Result<()>,
) -> Result<()> {
    let directory = output.directory;
    let _lock = open(directory, protocol)?;
    let (pending, mut output) = load_queue(queue, stop_at_perfect, output)?;
    let mut single;
    let progress = match progress {
        Some(progress) => progress,
        None => {
            single = Progress::single(output.total.into(), output.cap);
            &mut single
        }
    };
    progress.begin(output.completed.len());
    let idle = pending.is_empty();
    let mut recorder = Recorder {
        active: directory.join("active"),
        output: &mut output,
        cases: BTreeMap::new(),
        progress,
    };
    train(pending, &mut recorder)?;
    recorder.output.report(None)?;
    if !idle {
        recorder.show(0);
    }
    Ok(())
}

/// What a directory of results of this sweep was trained with. The forward pass is in BF16 on the
/// tensor cores and the backward pass is in FP32 (see `stacks`).
fn protocol(depth: NonZeroU16, seed: u32, cap: u32, optimizer: AdamW) -> String {
    format!(
        "rotate90-w32-stack-rms-v3\ndepth={depth}\nseed={seed}\ncap={cap}\nscore_every=1\n{}forward=bf16\nbackward=fp32\n",
        optimizer_record(optimizer)
    )
}

fn optimizer_record(optimizer: AdamW) -> String {
    format!(
        "lr={}\nwd_e={}\nwd_a={}\n",
        optimizer.learning_rate, optimizer.embedding_decay, optimizer.weight_decay
    )
}

/// A mask that trains.
struct Running {
    mask: Placement,
    curve: String,
    stats: Stats,
}

impl Running {
    fn new(mask: Placement) -> Self {
        Self {
            mask,
            curve: format!("{}\n", report::CURVE_HEADER),
            stats: Stats::default(),
        }
    }
}

/// Writes the cases of a directory as their masks stop.
struct Recorder<'o, 'd> {
    output: &'o mut wave::Output<'d>,
    /// Where a case is written before it is named as finished.
    active: PathBuf,
    cases: BTreeMap<u16, Running>,
    progress: &'o mut Progress,
}

impl Recorder<'_, '_> {
    fn case(&mut self, mask: Placement) -> &mut Running {
        self.cases
            .entry(mask.0)
            .or_insert_with(|| Running::new(mask))
    }

    /// Show the progress, where the running masks have taken `updates` since the last time.
    fn show(&mut self, updates: u32) {
        let steps = self.cases.values().map(|case| case.stats.step);
        self.progress.chunk(updates, self.output.completed.len(), steps);
    }

    /// Write a case, and name it as finished.
    fn write(&mut self, case: &Running, best: Option<Vec<f32>>) -> Result<()> {
        fs::create_dir_all(&self.active)?;
        // Only the queue writer owns these files, which an interrupted run may have left.
        for name in ["curve.csv", "best.f32", "nonfinite.txt", "result.csv"] {
            match fs::remove_file(self.active.join(name)) {
                Ok(()) => {}
                Err(error) if error.kind() == ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
        }
        fs::write(self.active.join("curve.csv"), &case.curve)?;
        if let Some(best) = best {
            let bytes: Vec<_> = best.into_iter().flat_map(f32::to_le_bytes).collect();
            fs::write(self.active.join("best.f32"), bytes)?;
        }
        if let Some(step) = case.stats.nonfinite_at {
            fs::write(self.active.join("nonfinite.txt"), format!("{step}\n"))?;
        }
        self.output.publish(&self.active, case.mask, case.stats)
    }
}

impl Cases for Recorder<'_, '_> {
    fn save_checkpoints(&self) -> bool {
        self.output.save_checkpoints
    }

    fn observe(
        &mut self,
        mask: Placement,
        step: u32,
        correct: usize,
        loss: f64,
        seconds: f64,
    ) -> Result<()> {
        let case = self.case(mask);
        writeln!(case.curve, "{step},{correct},{HALF},{loss:.9},{seconds:.6}")?;
        case.stats.observe(step, correct);
        Ok(())
    }

    fn nonfinite(&mut self, mask: Placement, step: u32) -> Result<()> {
        self.progress.clear();
        println!("Mask {} stopped at nonfinite loss on update {step}", mask.0);
        self.case(mask).stats.nonfinite_at = Some(step);
        Ok(())
    }

    fn finished(&mut self, mask: Placement, best: Option<Vec<f32>>) -> Result<()> {
        let case = self
            .cases
            .remove(&mask.0)
            .unwrap_or_else(|| Running::new(mask));
        let stats = case.stats;
        self.progress.clear();
        println!(
            "Mask {} finished at update {}: peak {}/{HALF} on update {}, first 99% {:?}, first 100% {:?}",
            mask.0, stats.step, stats.best_correct, stats.best_step, stats.first99, stats.first100
        );
        self.write(&case, best)
    }

    fn chunk(&mut self, updates: u32) -> Result<()> {
        let running: Vec<_> = self
            .cases
            .values()
            .map(|case| (case.mask, case.stats))
            .collect();
        self.output.report(Some(&running))?;
        self.show(updates);
        Ok(())
    }
}
