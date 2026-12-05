//! Train and evaluate Capri on native stress and retrieval tasks.
use arithmetic::{hash, reference as arithmetic_data};
use data::Task;
use engine::{DEFAULT_MIDDLE_PASSES, Engine, MODEL, SQUARE_FFN_BUILD, Shape};
use random::Random;
use serde_json::{Value, json};
use std::{env, fs, num::NonZeroUsize, path::Path};

include!(concat!(env!("OUT_DIR"), "/upstream.rs"));
mod audio;
mod av_5d;
mod axial_retrieval;
mod axial_video;
mod choice;
mod engine;
mod forecast_grid;
mod nd_input;
mod niah;
mod position_read;
mod training;
mod yarn_retrieval;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn load_case(case: &str, override_layers: Option<usize>) -> Result<(Task, Shape)> {
    let suite: Value = serde_json::from_str(arithmetic::ORIGINAL35)?;
    let row = suite["tasks"]
        .as_array()
        .ok_or("missing suite tasks")?
        .iter()
        .find(|row| row["name"] == case)
        .ok_or("unknown GPT stress case")?;
    let config = |key: &str| {
        row["case"][key]
            .as_u64()
            .and_then(|value| usize::try_from(value).ok())
            .ok_or_else(|| format!("missing case field {key}"))
    };
    let task = data::build(row)?;
    let max_length = task
        .splits
        .values()
        .flatten()
        .map(|example| {
            example
                .tokens
                .len()
                .max(example.prompt.len() + example.limit.saturating_sub(1))
        })
        .max()
        .ok_or("no examples")?;
    let width = config("width")?;
    let shape = Shape {
        vocab: task.vocab,
        width,
        heads: config("heads")?,
        layers: override_layers.unwrap_or(config("layers")?),
        max_batch: config("batch")?,
        max_length,
        ffn_width: None,
        middle_passes: DEFAULT_MIDDLE_PASSES,
    };
    Ok((task, shape))
}

fn score(engine: &mut Engine, task: &Task) -> Result<Value> {
    let mut splits = serde_json::Map::new();
    for (name, examples) in &task.splits {
        let report = metrics::evaluate(engine, examples, name != "train" && name != "train_clean")?;
        splits.insert(name.clone(), report);
    }
    Ok(Value::Object(splits))
}

fn train(
    case: &str,
    seed: u32,
    steps: u32,
    out: &Path,
    layers: Option<usize>,
    ffn_width: Option<NonZeroUsize>,
    middle_passes: usize,
) -> Result<()> {
    if steps == 0 {
        return Err("expected at least one training update".into());
    }
    let (task, mut shape) = load_case(case, layers)?;
    shape.ffn_width = ffn_width;
    shape.middle_passes = middle_passes;
    let train = task
        .splits
        .get("train")
        .filter(|split| !split.is_empty())
        .ok_or("missing training split")?;
    let mut engine = Engine::new(shape, seed)?;
    fs::create_dir(out)?;
    let mut random = Random::words(&[seed, 1]);
    let mut indices: Vec<_> = (0..train.len() as u32).collect();
    let mut offset = indices.len();
    let mut packed = metrics::Packed::default();
    for step in 1..=steps {
        if offset == indices.len() {
            random.shuffle(&mut indices);
            offset = 0;
        }
        let end = (offset + shape.max_batch).min(indices.len());
        packed.fill(train, &indices[offset..end]);
        let loss = engine.update(
            &packed.tokens,
            &packed.labels,
            end - offset,
            packed.length,
            step,
            steps,
        )?;
        if step == 1 || step.is_multiple_of(100) || step == steps {
            eprintln!(
                "{}",
                json!({"step": step, "train_batch_loss": loss, "lr": training::rate(step, steps)})
            );
        }
        offset = end;
    }
    let splits = score(&mut engine, &task)?;
    let weights: Vec<u8> = engine
        .weights()?
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let record = json!({
        "model": MODEL, "suite_sha256": hash(arithmetic::ORIGINAL35.as_bytes()),
        "case": case, "seed": seed, "steps": steps, "layers": shape.layers, "gpu": engine.gpu(),
        "ffn_width": shape.inner_width(), "middle_passes": shape.middle_passes,
        "executed_layers": shape.depth(),
        "optimizer": "adamw-wsd", "peak_lr": training::PEAK_RATE,
        "weights_sha256": hash(&weights), "primary": task.selection, "splits": splits,
    });
    fs::write(out.join("weights.f32"), weights)?;
    fs::write(
        out.join("result.pending"),
        serde_json::to_vec_pretty(&record)?,
    )?;
    fs::rename(out.join("result.pending"), out.join("result.json"))?;
    println!("{record}");
    Ok(())
}

fn replay(out: &Path) -> Result<()> {
    let record: Value = serde_json::from_slice(&fs::read(out.join("result.json"))?)?;
    let case = record["case"].as_str().ok_or("missing case")?;
    let layers = record["layers"]
        .as_u64()
        .and_then(|x| usize::try_from(x).ok())
        .ok_or("invalid layer count")?;
    let (task, mut shape) = load_case(case, Some(layers))?;
    let model = record["model"].as_str().ok_or("missing Capri model")?;
    if let Some(build) = shape.checkpoint_build(model) {
        return Err(format!("replay this Capri checkpoint with build {build}").into());
    }
    if model != MODEL || record["suite_sha256"] != hash(arithmetic::ORIGINAL35.as_bytes()) {
        return Err("checkpoint belongs to another model or suite".into());
    }
    let width = record.get("ffn_width").ok_or("missing Capri FFN width")?;
    if width.is_null() {
        return Err(format!("replay this Capri checkpoint with build {SQUARE_FFN_BUILD}").into());
    }
    shape.ffn_width = Some(serde_json::from_value(width.clone())?);
    shape.middle_passes = serde_json::from_value(record["middle_passes"].clone())?;
    let bytes = fs::read(out.join("weights.f32"))?;
    let (words, tail) = bytes.as_chunks::<4>();
    if !tail.is_empty() || record["weights_sha256"] != hash(&bytes) {
        return Err("invalid checkpoint weights".into());
    }
    let mut engine = Engine::new(shape, 0)?;
    engine.restore(
        &words
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect::<Vec<_>>(),
    )?;
    let splits = score(&mut engine, &task)?;
    if record["splits"] != splits {
        return Err("replayed scores differ from the saved scores".into());
    }
    println!(
        "{}",
        json!({"model": MODEL, "case": case, "steps": record["steps"], "layers": layers,
            "ffn_width": shape.inner_width(), "middle_passes": shape.middle_passes,
            "executed_layers": shape.depth(), "splits": splits})
    );
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [command, rest @ ..] if command == "audio" => audio::command(rest),
        [command, case, seed, steps, out, rest @ ..] if command == "train" && rest.len() <= 3 => {
            train(
                case,
                seed.parse()?,
                steps.parse()?,
                Path::new(out),
                rest.first().map(|n| n.parse()).transpose()?,
                rest.get(1).map(|width| width.parse()).transpose()?,
                rest.get(2).map(|n| n.parse()).transpose()?.unwrap_or(DEFAULT_MIDDLE_PASSES),
            )
        }
        [command, dir] if command == "replay" => replay(Path::new(dir)),
        [command, seed, steps, context, out] if command == "lerope-test" => {
            niah::run(seed.parse()?, steps.parse()?, context.parse()?, Path::new(out))
        }
        [command, seed, steps, context, out] if command == "niah-lerope" => {
            niah::run_lerope_pair(seed.parse()?, steps.parse()?, context.parse()?, Path::new(out))
        }
        [command, seed, steps, context, out] if command == "yarn-retrieval" => {
            yarn_retrieval::run(seed.parse()?, steps.parse()?, context.parse()?, Path::new(out))
        }
        [command, seed, steps, context, out, arm, layers] if command == "milli-retrieval" => {
            yarn_retrieval::run_milli(
                seed.parse()?, steps.parse()?, context.parse()?, Path::new(out), arm, layers.parse()?,
            )
        }
        [command, seed, steps, out] if command == "milli-relay" => {
            position_read::run_milli_relay(seed.parse()?, steps.parse()?, Path::new(out))
        }
        [command, seed, steps, out, lag] if command == "milli-position" => {
            position_read::run_milli_position(seed.parse()?, steps.parse()?, Path::new(out), lag.parse()?)
        }
        [command, mask, depth, seed, steps, rate, out, device @ ..]
            if command == "milli-division-norms" && matches!(device, [] | [_]) =>
        {
            let (cpu, silu) = match device {
                [] => (false, false),
                [flag] if flag == "--cpu" => (true, false),
                [flag] if flag == "--silu" => (false, true),
                _ => return Err("expected --cpu, --silu or nothing after the directory".into()),
            };
            engine::milli_division::run(
                (mask.parse()?, depth.parse()?, seed.parse()?), steps.parse()?, rate.parse()?, Path::new(out), cpu, silu,
            )
        }
        [command, out, steps, rate, streams, options @ ..] if command == "milli-division-grid" => {
            let (mut cores, mut reuse, mut silu) = (None, None, false);
            let mut options = options.iter();
            while let Some(flag) = options.next() {
                let value = options.next().ok_or("expected a value after each option")?;
                match flag.as_str() {
                    "--cores" => cores = Some(value.parse()?),
                    "--reuse" => reuse = Some(Path::new(value)),
                    "--activation" => {
                        silu = match value.as_str() {
                            "silu" => true,
                            "relu" => false,
                            _ => return Err("expected --activation silu or relu".into()),
                        }
                    }
                    _ => return Err(format!("unknown option {flag}").into()),
                }
            }
            engine::milli_division::run_grid(
                Path::new(out), (steps.parse()?, rate.parse()?), streams.parse()?, cores, reuse, silu,
            )
        }
        [command, out] if command == "milli-division-collect" => {
            engine::milli_division::collect(Path::new(out)).map(|_| ())
        }
        [command, seed, out] if command == "milli-probes" => {
            engine::milli_probe::run(seed.parse()?, Path::new(out))
        }
        [command, seed, steps, out] if command == "axial-retrieval" => {
            axial_retrieval::run(seed.parse()?, steps.parse()?, Path::new(out))
        }
        [command, seed, steps, out] if command == "axial-yarn" => {
            axial_retrieval::run_yarn(seed.parse()?, steps.parse()?, Path::new(out))
        }
        [command, seed, steps, out] if command == "av-5d" => {
            av_5d::run(seed.parse()?, steps.parse()?, Path::new(out))
        }
        [command, seed, steps, out] if command == "volume-choice" => {
            engine::volume_choice::run(seed.parse()?, steps.parse()?, Path::new(out))
        }
        [command, axes, seed, steps, out] if command == "axial-video" => {
            let (seed, steps, out) = (seed.parse()?, steps.parse()?, Path::new(out));
            match axes.as_str() {
                "3" => axial_video::run::<3>(seed, steps, out),
                "4" => axial_video::run::<4>(seed, steps, out),
                _ => Err("expected 3 or 4 video axes".into()),
            }
        }
        [command, codec, seed, steps, out] if command == "forecast-grid" => {
            forecast_grid::run(codec, seed.parse()?, steps.parse()?, Path::new(out))
        }
        [command, codec, seed, steps, out] if command == "diffcapri" => {
            engine::diffcapri::run(codec, seed.parse()?, steps.parse()?, Path::new(out))
        }
        [command, seed, steps, out, layers, width] if command == "recursive-tiles" => {
            engine::image_tiles::run(seed.parse()?, steps.parse()?, Path::new(out), layers.parse()?, width.parse()?)
        }
        [command, seed, steps, out, args @ ..] if command == "position-read" && args.len() <= 3 => {
            position_read::run(
                seed.parse()?,
                steps.parse()?,
                Path::new(out),
                args.first().map(|value| value.parse()).transpose()?.unwrap_or(6),
                args.get(1).map(|value| value.parse()).transpose()?.unwrap_or(32),
                args.get(2).map(|value| value.parse()).transpose()?,
            )
        }
        [command, seed, steps, out, layers, passes, task @ ..] if command == "position-relay" => {
            let binary = match task {
                [] => false,
                [name] if name == "copy" => false,
                [name] if name == "bit" => true,
                _ => return Err("expected position-relay task copy or bit".into()),
            };
            position_read::run_relay(seed.parse()?, steps.parse()?, Path::new(out), layers.parse()?, passes.parse()?, binary)
        }
        [command, seed, steps, context, out] if command == "niah-queries" => {
            niah::run_query_ablation(seed.parse()?, steps.parse()?, context.parse()?, Path::new(out))
        }
        [command, dir] if command == "niah-query-swap" => niah::query_swap(Path::new(dir)),
        [command, seed, steps, context, out] if command == "niah-position" => {
            niah::run_position_comparison(seed.parse()?, steps.parse()?, context.parse()?, Path::new(out))
        }
        _ => Err("usage: capri milli-division-norms MASK DEPTH SEED UPDATES PEAK_RATE NEW_DIR [--cpu|--silu] | capri milli-division-grid DIR UPDATES PEAK_RATE GPU_STREAMS [--cores N] [--reuse LEGACY_DIR] [--activation silu|relu] | capri milli-division-collect DIR | capri milli-retrieval SEED STEPS CONTEXT NEW_DIR ARM LAYERS | capri milli-relay SEED STEPS NEW_DIR | capri milli-position SEED STEPS NEW_DIR LAG | capri milli-probes SEED NEW_DIR | capri train CASE SEED STEPS NEW_DIR [LAYERS [FFN_WIDTH [MIDDLE_PASSES]]] | capri replay DIR | capri lerope-test SEED STEPS CONTEXT NEW_DIR | capri niah-lerope SEED STEPS CONTEXT NEW_DIR | capri yarn-retrieval SEED STEPS TRAIN_CONTEXT NEW_DIR | capri axial-retrieval SEED STEPS NEW_DIR | capri axial-yarn SEED STEPS NEW_DIR | capri axial-video 3|4 SEED STEPS NEW_DIR | capri forecast-grid lgt|mash|mash-half SEED STEPS_PER_GRID NEW_DIR | capri recursive-tiles SEED STEPS NEW_DIR LAYERS WIDTH | capri position-read SEED STEPS NEW_DIR [TARGET_LAG [CONTEXT [DISTRACTOR_LAG]]] | capri position-relay SEED STEPS NEW_DIR LAYERS PASSES [copy|bit] | capri niah-queries SEED STEPS CONTEXT NEW_DIR | capri niah-query-swap DIR | capri niah-position SEED STEPS CONTEXT NEW_DIR | capri audio COMMAND | capri av-5d SEED STEPS NEW_DIR | capri diffcapri CODEC SEED STEPS NEW_DIR | capri volume-choice SEED STEPS NEW_DIR".into()),
    }
}
