//! Replays a mask of the projected sweep and looks at it around the update where its loss is not
//! finite. A diagnosis: `MASK`, `FROM` and `TO` are read from the environment.
use super::{Record, *};
use crate::data::Split;
use crate::stacks::plain_projected::Projected;

fn env(name: &str, default: u32) -> u32 {
    std::env::var(name).map_or(default, |v| v.parse().unwrap())
}

fn top(values: &[f32]) -> f32 {
    values.iter().fold(
        0.0,
        |m, v| if v.is_nan() { f32::NAN } else { m.max(v.abs()) },
    )
}

#[test]
#[ignore = "diagnosis; requires NVIDIA CUDA"]
fn gpu_trace_of_a_mask() -> Result<()> {
    const DEPTH: usize = 256;
    const CAP: u32 = 10000;
    let mask = env("MASK", 138) as u16;
    let (from, to) = (env("FROM", 700), env("TO", 735));
    let cuda = Cuda::new()?;
    let split = Split::new(11);
    let mut sampler = Sampler::new(11);
    let batches: Vec<Vec<Row>> = (0..CAP)
        .map(|_| sampler.next().iter().map(|&i| split.train[i]).collect())
        .collect();
    let scale = (2.0 * DEPTH as f32).sqrt().recip();
    let mut stacks = Stacks::new(cuda, 1, DEPTH, scale, Layout::Projected64)?;
    let schedule = Schedule::new(
        &stacks.cuda,
        &batches,
        &split.heldout,
        AdamW::ABMOD32_FAST,
        Update::AdamW(AdamWPlan::FAST),
    )?;
    let weights = Layout::Projected64.pack(&crate::engine::projected_initial(11, 32, DEPTH, 64, 1));
    stacks.restart(0, &weights)?;
    stacks.begin(&[u32::from(mask)], &[0], &[1])?;
    stacks.refresh()?;
    stacks.score(&schedule, 0, true)?;
    stacks.finish(0, &schedule, true)?;
    let mut base = 0;
    'chunks: while base < to {
        stacks.begin(&[u32::from(mask)], &[base], &[0])?;
        for column in 0..CHUNK {
            let step = base + column + 1;
            let watch = step > from;
            let before = if watch {
                Some(stacks.params.read()?)
            } else {
                None
            };
            stacks.step::<true>(&schedule, column)?;
            let scored = Layout::Projected64.scores(step, CAP);
            if scored {
                stacks.score(&schedule, column, false)?;
                stacks.finish(column, &schedule, false)?;
            }
            if let Some(before) = before {
                let gradients = Layout::Projected64.unpack(stacks.gradients.read()?);
                let after = Layout::Projected64.unpack(stacks.params.read()?);
                let (e, matrices) = (P * W, DEPTH * 4 * W * W);
                assert_eq!(after.len(), e + matrices);
                let before = Layout::Projected64.unpack(before);
                let plain = Projected::new(Placement(mask), &before, DEPTH);
                let batch = &batches[step as usize - 1];
                let traces: Vec<_> = batch
                    .iter()
                    .take(64)
                    .map(|&row| plain.trace(row, f64::from(scale)))
                    .collect();
                let last = traces.iter().map(|t| t.0[DEPTH]).fold(0.0, f64::max);
                let widest = traces.iter().map(|t| t.1).fold(0.0, f64::max);
                let peak = traces
                    .iter()
                    .map(|t| t.0.iter().copied().fold(0.0, f64::max))
                    .fold(0.0, f64::max);
                let loss = traces.iter().map(|t| t.2).sum::<f64>() / traces.len() as f64;
                let bad_before = before.iter().filter(|v| !v.is_finite()).count();
                let bad_grad = gradients.iter().filter(|v| !v.is_finite()).count();
                let bad_after = after.iter().filter(|v| !v.is_finite()).count();
                println!(
                    "update {step}: weights |E| {:.3} |UD| {:.3} bad {bad_before} | FP64 forward before the update: |x| peak {peak:.3e}, last {last:.3e}, widest {widest:.3e}, loss {loss:.4} | kernel gradient |E| {:.3e} |UD| {:.3e} bad {bad_grad} | weights after bad {bad_after}",
                    top(&before[..e]),
                    top(&before[e..]),
                    top(&gradients[..e]),
                    top(&gradients[e..]),
                );
                if top(&gradients[e..]) == 0.0 && step % 4 == 0 {
                    let reference = plain.gradient(&batch[..4], f64::from(scale));
                    let size = reference
                        .matrices
                        .iter()
                        .fold(0.0f64, |m, v| m.max(v.abs()));
                    let keys = reference.keys.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                    println!(
                        "  kernel gradient is exactly 0; FP64 of four rows: |matrices| {size:.3e}, |keys| {keys:.3e}, loss {:.4}",
                        reference.loss
                    );
                }
                let first = gradients[e..]
                    .chunks(4 * W * W)
                    .position(|layer| layer.iter().any(|v| !v.is_finite()));
                if let Some(layer) = first {
                    println!("  first layer whose gradient is not finite: {layer}");
                }
            }
            if scored {
                let log = stacks.read_log(1)?;
                let (correct, loss) = log.get(0, column as usize);
                if watch || step % 100 == 0 || !loss.is_finite() {
                    println!("score {step}: {correct} right, loss {loss:.9}");
                }
                if !loss.is_finite() {
                    break 'chunks;
                }
            }
            if step >= to {
                break 'chunks;
            }
        }
        base += CHUNK;
    }
    Ok(())
}

/// How often do other masks of the sweep train with a gradient that the kernel made zero? The first
/// masks of the queue, as many as fit, for `STEPS` updates; looks at every tenth update.
#[test]
#[ignore = "diagnosis; requires NVIDIA CUDA"]
fn gpu_silent_zero_gradients() -> Result<()> {
    const DEPTH: usize = 256;
    const CAP: u32 = 10000;
    let steps = env("STEPS", 400);
    let first = env("FIRST", 0) as u16;
    let count = env("COUNT", 64) as usize;
    let cuda = Cuda::new()?;
    let split = Split::new(11);
    let mut sampler = Sampler::new(11);
    let batches: Vec<Vec<Row>> = (0..CAP)
        .map(|_| sampler.next().iter().map(|&i| split.train[i]).collect())
        .collect();
    let scale = (2.0 * DEPTH as f32).sqrt().recip();
    let mut stacks = Stacks::new(cuda, count, DEPTH, scale, Layout::Projected64)?;
    let schedule = Schedule::new(
        &stacks.cuda,
        &batches,
        &split.heldout,
        AdamW::ABMOD32_FAST,
        Update::AdamW(AdamWPlan::FAST),
    )?;
    let weights = Layout::Projected64.pack(&crate::engine::projected_initial(11, 32, DEPTH, 64, 1));
    let masks: Vec<u32> = (0..count).map(|i| u32::from(first) + i as u32).collect();
    for slot in 0..count {
        stacks.restart(slot, &weights)?;
    }
    stacks.begin(&masks, &vec![0; count], &vec![1; count])?;
    stacks.refresh()?;
    let mut zeros = vec![0u32; count];
    let mut nonfinite = vec![0u32; count];
    let mut seen = 0;
    let mut base = 0;
    while base < steps {
        stacks.begin(&masks, &vec![base; count], &vec![0; count])?;
        for column in 0..CHUNK {
            let step = base + column + 1;
            if step > steps {
                break;
            }
            if step % 10 == 0 {
                stacks.step::<true>(&schedule, column)?;
                let gradients = stacks.gradients.read()?;
                seen += 1;
                for slot in 0..count {
                    let own = &gradients[slot * stacks.length..][..stacks.length];
                    let matrices = &own[P * W..];
                    if matrices.iter().any(|v| !v.is_finite()) {
                        nonfinite[slot] += 1;
                    } else if matrices.iter().all(|v| *v == 0.0) {
                        zeros[slot] += 1;
                    }
                }
            } else {
                stacks.step::<false>(&schedule, column)?;
            }
        }
        base += CHUNK;
    }
    for slot in 0..count {
        if zeros[slot] > 0 || nonfinite[slot] > 0 {
            println!(
                "mask {}: of {seen} looked at, {} all-zero matrix gradients, {} not finite",
                masks[slot], zeros[slot], nonfinite[slot]
            );
        }
    }
    println!(
        "{} of {count} masks have an all-zero gradient at least once",
        zeros.iter().filter(|z| **z > 0).count()
    );
    Ok(())
}

/// The masks that the sweep recorded as stuck at ln 97 or not finite, with this engine: where is
/// their loss not finite, and how often is it exactly that of an output of zero?
#[test]
#[ignore = "diagnosis; requires NVIDIA CUDA"]
fn gpu_rerun_of_collapsed_masks() -> Result<()> {
    const CAP: u32 = 1200;
    let shape = Shape {
        layout: Layout::Projected64,
        ..Shape::at_depth(256)
    };
    let masks = [8, 9, 10, 11, 64, 65, 66, 67, 72, 73, 138];
    let mut record = Record::default();
    run(
        shape,
        11,
        CAP,
        AdamW::ABMOD32_FAST,
        masks.iter().map(|&m| Placement(m)).collect(),
        masks.len(),
        &mut record,
    )?;
    for mask in masks {
        let empty = Vec::new();
        let steps = record.steps.get(&mask).unwrap_or(&empty);
        let dead = steps
            .iter()
            .filter(|s| (f64::from_bits(s.2) - 97f64.ln()).abs() < 2e-6)
            .count();
        let last = steps.last().map(|s| (s.0, s.1, f64::from_bits(s.2)));
        println!(
            "mask {mask}: {} points, {dead} at ln 97; last {last:?}; nonfinite at {:?}",
            steps.len(),
            record.finished[&mask].1
        );
    }
    Ok(())
}

/// The state of the engine after `FROM` updates, continued on the CPU entirely in FP64.
#[test]
#[ignore = "diagnosis; requires NVIDIA CUDA"]
fn fp64_continuation() -> Result<()> {
    const DEPTH: usize = 256;
    const CAP: u32 = 10000;
    let mask = env("MASK", 138) as u16;
    let (from, updates) = (env("FROM", 711), env("UPDATES", 25));
    let cuda = Cuda::new()?;
    let split = Split::new(11);
    let mut sampler = Sampler::new(11);
    let batches: Vec<Vec<Row>> = (0..CAP)
        .map(|_| sampler.next().iter().map(|&i| split.train[i]).collect())
        .collect();
    let scale = (2.0 * DEPTH as f32).sqrt().recip();
    let mut stacks = Stacks::new(cuda, 1, DEPTH, scale, Layout::Projected64)?;
    let schedule = Schedule::new(
        &stacks.cuda,
        &batches,
        &split.heldout,
        AdamW::ABMOD32_FAST,
        Update::AdamW(AdamWPlan::FAST),
    )?;
    stacks.restart(
        0,
        &Layout::Projected64.pack(&crate::engine::projected_initial(11, 32, DEPTH, 64, 1)),
    )?;
    stacks.begin(&[u32::from(mask)], &[0], &[1])?;
    stacks.refresh()?;
    let mut base = 0;
    while base < from {
        stacks.begin(&[u32::from(mask)], &[base], &[0])?;
        for column in 0..CHUNK.min(from - base) {
            stacks.step::<false>(&schedule, column)?;
        }
        base += CHUNK.min(from - base);
    }
    let read = |buffer: &kernite_cuda::Buffer<f32>| -> Result<Vec<f32>> {
        Ok(Layout::Projected64.unpack(buffer.read()?))
    };
    let mut weights: Vec<f64> = read(&stacks.params)?.into_iter().map(f64::from).collect();
    let mut m: Vec<f64> = read(&stacks.moments)?.into_iter().map(f64::from).collect();
    let mut v: Vec<f64> = read(&stacks.variances)?
        .into_iter()
        .map(f64::from)
        .collect();
    let optimizer = AdamW::ABMOD32_FAST;
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
    for step in from + 1..=from + updates {
        let single: Vec<f32> = weights.iter().map(|&w| w as f32).collect();
        // Projected keeps FP32 weights; a weight of this size is exact in FP32 to 6e-8, which does not
        // change the growth of the rows.
        let plain = Projected::new(Placement(mask), &single, DEPTH).exact();
        let batch = &batches[step as usize - 1];
        let peak = batch
            .iter()
            .take(64)
            .map(|&row| plain.peak(row, f64::from(scale)))
            .fold(0.0, f64::max);
        let (gradient, e) = plain.gradient_on_threads(batch, f64::from(scale), threads);
        let size = |v: &[f64]| {
            v.iter().fold(
                0.0f64,
                |m, v| if v.is_nan() { f64::NAN } else { m.max(v.abs()) },
            )
        };
        println!(
            "FP64 update {step}: |x| peak {peak:.3e}, loss {:.4}, |UD gradient| {:.3e}, |E gradient| {:.3e}",
            gradient.loss,
            size(&gradient.matrices),
            size(&e)
        );
        if !peak.is_finite() || !gradient.loss.is_finite() {
            println!("not finite in FP64");
            break;
        }
        let g: Vec<f64> = e.into_iter().chain(gradient.matrices).collect();
        let (words, rest) = weights.split_at_mut(P * W);
        let e_rate = Adam {
            rate: f64::from(optimizer.learning_rate),
            decay: f64::from(optimizer.embedding_decay),
            step,
        };
        let a_rate = Adam {
            rate: f64::from(optimizer.learning_rate),
            decay: f64::from(optimizer.weight_decay),
            step,
        };
        for (i, w) in words.iter_mut().chain(rest.iter_mut()).enumerate() {
            let adam = if i < P * W { &e_rate } else { &a_rate };
            let (nw, nm, nv) = adam.step(*w, m[i], v[i], g[i]);
            *w = nw;
            m[i] = nm;
            v[i] = nv;
        }
    }
    Ok(())
}

/// At updates `FROM`..=`TO` of `MASK`, the kernel's gradient of every layer against FP64 on the same
/// weights (BF16 factors in both) and against the gradient of exact factors.
#[test]
#[ignore = "diagnosis; requires NVIDIA CUDA"]
fn gpu_layer_gradients_against_fp64() -> Result<()> {
    const DEPTH: usize = 256;
    const CAP: u32 = 10000;
    let mask = env("MASK", 138) as u16;
    let (from, to) = (env("FROM", 711), env("TO", 713));
    let cuda = Cuda::new()?;
    let split = Split::new(11);
    let mut sampler = Sampler::new(11);
    let batches: Vec<Vec<Row>> = (0..CAP)
        .map(|_| sampler.next().iter().map(|&i| split.train[i]).collect())
        .collect();
    let scale = (2.0 * DEPTH as f32).sqrt().recip();
    let mut stacks = Stacks::new(cuda, 1, DEPTH, scale, Layout::Projected64)?;
    let schedule = Schedule::new(
        &stacks.cuda,
        &batches,
        &split.heldout,
        AdamW::ABMOD32_FAST,
        Update::AdamW(AdamWPlan::FAST),
    )?;
    stacks.restart(
        0,
        &Layout::Projected64.pack(&crate::engine::projected_initial(11, 32, DEPTH, 64, 1)),
    )?;
    stacks.begin(&[u32::from(mask)], &[0], &[1])?;
    stacks.refresh()?;
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
    let (e, per_layer) = (P * W, 4 * W * W);
    let mut base = 0;
    'all: loop {
        stacks.begin(&[u32::from(mask)], &[base], &[0])?;
        for column in 0..CHUNK {
            let step = base + column + 1;
            if step >= from {
                let before = Layout::Projected64.unpack(stacks.params.read()?);
                stacks.step::<true>(&schedule, column)?;
                let got = Layout::Projected64.unpack(stacks.gradients.read()?);
                let batch = &batches[step as usize - 1];
                for (name, plain) in [
                    (
                        "BF16 factors",
                        Projected::new(Placement(mask), &before, DEPTH),
                    ),
                    (
                        "exact factors",
                        Projected::new(Placement(mask), &before, DEPTH).exact(),
                    ),
                ] {
                    let (want, want_e) =
                        plain.gradient_on_threads(batch, f64::from(scale), threads);
                    let mut rows: Vec<(f64, usize)> = (0..DEPTH)
                        .map(|l| {
                            (
                                super::relative(
                                    &got[e + l * per_layer..][..per_layer],
                                    &want.matrices[l * per_layer..][..per_layer],
                                ),
                                l,
                            )
                        })
                        .collect();
                    let e_error = super::relative(&got[..e], &want_e);
                    let all = super::relative(&got[e..], &want.matrices);
                    rows.sort_by(|a, b| b.0.total_cmp(&a.0));
                    let over = rows.iter().filter(|r| r.0 > 1e-2).count();
                    println!(
                        "update {step} against {name}: all matrices {all:.2e}, E {e_error:.2e}, layers off by over 1%: {over}; worst {:?}",
                        rows.iter()
                            .take(6)
                            .map(|r| format!("{}:{:.1e}", r.1, r.0))
                            .collect::<Vec<_>>()
                    );
                }
            } else {
                stacks.step::<false>(&schedule, column)?;
            }
            if step >= to {
                break 'all;
            }
        }
        base += CHUNK;
    }
    Ok(())
}

/// How many rows of a batch have a loss that the softmax of FP32 cannot tell from zero, and what the
/// kernel's gradient at the operands of each row is off by, through a healthy mask's training.
/// `DEPTH` is read from the environment, and the updates that are looked at are `AT`.
#[test]
#[ignore = "diagnosis; requires NVIDIA CUDA"]
fn gpu_rows_of_small_loss() -> Result<()> {
    const CAP: u32 = 10000;
    let depth = env("DEPTH", 256) as usize;
    let mask = env("MASK", 92) as u16;
    let at: Vec<u32> = std::env::var("AT")
        .unwrap_or("100,1000".into())
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect();
    let cuda = Cuda::new()?;
    let split = Split::new(11);
    let mut sampler = Sampler::new(11);
    let batches: Vec<Vec<Row>> = (0..CAP)
        .map(|_| sampler.next().iter().map(|&i| split.train[i]).collect())
        .collect();
    let scale = (2.0 * depth as f32).sqrt().recip();
    let mut stacks = Stacks::new(cuda, 1, depth, scale, Layout::Projected64)?;
    let schedule = Schedule::new(
        &stacks.cuda,
        &batches,
        &split.heldout,
        AdamW::ABMOD32_FAST,
        Update::AdamW(AdamWPlan::FAST),
    )?;
    let initial = Layout::Projected64.pack(&crate::engine::projected_initial(11, 32, depth, 64, 1));
    stacks.restart(0, &initial)?;
    stacks.begin(&[u32::from(mask)], &[0], &[1])?;
    stacks.refresh()?;
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
    let e = P * W;
    let last = at.iter().copied().max().unwrap();
    let mut base = 0;
    while base < last {
        stacks.begin(&[u32::from(mask)], &[base], &[0])?;
        for column in 0..CHUNK {
            let step = base + column + 1;
            if !at.contains(&step) {
                stacks.step::<false>(&schedule, column)?;
                continue;
            }
            let before = Layout::Projected64.unpack(stacks.params.read()?);
            stacks.step::<true>(&schedule, column)?;
            let got = Layout::Projected64.unpack(stacks.gradients.read()?);
            let batch = &batches[step as usize - 1];
            let plain = Projected::new(Placement(mask), &before, depth);
            let (want, want_e) = plain.gradient_on_threads(batch, f64::from(scale), threads);
            let draws = stacks.draws.read()?;
            let per_row = |r: usize| {
                let size: f64 = want.draws[r * W..][..W].iter().map(|v| v * v).sum();
                (
                    relative(&draws[r * W..][..W], &want.draws[r * W..][..W]),
                    size.sqrt(),
                )
            };
            let chunk = batch.len().div_ceil(threads);
            let mut losses: Vec<f64> = std::thread::scope(|scope| {
                let tasks: Vec<_> = batch
                    .chunks(chunk)
                    .map(|rows| {
                        let plain = &plain;
                        scope.spawn(move || {
                            rows.iter()
                                .map(|&row| plain.score(row, f64::from(scale)).0)
                                .collect::<Vec<_>>()
                        })
                    })
                    .collect();
                tasks.into_iter().flat_map(|t| t.join().unwrap()).collect()
            });
            let bands = [1e-12, 1e-9, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e9];
            let mut line = String::new();
            let mut low = 0.0;
            for band in bands {
                let rows: Vec<usize> = (0..batch.len())
                    .filter(|&r| losses[r] >= low && losses[r] < band)
                    .collect();
                if !rows.is_empty() {
                    let mut errors: Vec<f64> = rows.iter().map(|&r| per_row(r).0).collect();
                    errors.sort_by(f64::total_cmp);
                    let size: f64 = rows.iter().map(|&r| per_row(r).1).sum();
                    line += &format!(
                        " [<{band:.0e}: {} rows, median error {:.1e}, share of gradient {:.1e}]",
                        rows.len(),
                        errors[errors.len() / 2],
                        size / (0..batch.len()).map(|r| per_row(r).1).sum::<f64>(),
                    );
                }
                low = band;
            }
            losses.sort_by(f64::total_cmp);
            println!(
                "mask {mask} update {step}: mean loss {:.2e}, least {:.1e}, median {:.1e}; matrices {:.1e} off, E {:.1e};{line}",
                losses.iter().sum::<f64>() / losses.len() as f64,
                losses[0],
                losses[losses.len() / 2],
                relative(&got[e..], &want.matrices),
                relative(&got[..e], &want_e),
            );
        }
        base += CHUNK;
    }
    Ok(())
}
