use capri_milli_mixed::Result;
use capri_milli_v7::{self as model, CapriMilliV7, TEST_QUESTIONS, UPDATES};
use std::{
    ffi::OsString,
    path::{Path, PathBuf},
};

const USAGE: &str = "Capri-Milli v7 · N-Hop Lookup
  capri-milli-v7 train [--seed 100] [--save DIRECTORY] [--updates 30000] [--stop-at UPDATE] [--kl0]
                       [--original | --normalize-values | --normalize-projections]
                       [--nvfp4 POLICY]
  capri-milli-v7 evaluate CHECKPOINT [--passes COUNT]
  capri-milli-v7 predict CHECKPOINT --tokens 5,0,6,1,7,2,8,3,9,4,66,7 [--passes COUNT]
  capri-milli-v7 study DIRECTORY [STUDY OPTIONS]
  capri-milli-v7 curriculum DIRECTORY SEED [--kl0]
  capri-milli-v7 kl0 CHECKPOINT [--passes COUNT]

Training defaults to Norm-E, saves to runs/v7-norm-e-seed-SEED and resumes a matching run.
CHECKPOINT accepts a v7 or B3 run directory or a weights file.
Training draws 1–5 passes. Inference defaults to 5 for Norm-E and 7 for older weights.
--original reproduces historical B3. The curriculum command retains its original B3 study.
--normalize-values selects B3 with only value RMSNorm. Keep model.txt with those weights.
--normalize-projections explicitly selects the default Norm-E architecture.
--nvfp4 quantizes Norm-E projection adjoints. Choose a policy from
  cover, weights, fit, conditional, integer, hybrid, residual, triple, expanded,
  three-levels, four-levels, aligned, tight, tapered, tight-three, tight-four,
  matched, matched-five, smooth, smooth-tapered.
Integer uses constrained NVFP4 for GW.
Conditional fits weight scales to the rounded incoming derivative in GW.
Residual corrects W in GW. Triple and expanded correct both operands in both adjoints.
Three-levels and four-levels use six and ten products per adjoint respectively.
Aligned uses four levels and matches the BF16 forward operands in both adjoints.
Tight, tight-three and tight-four use nearest peak scales at depths 2, 3 and 4.
Tapered uses depth 3 in GW and 2 in the parameter adjoint.
Matched and matched-five also round the incoming derivative to BF16 at depths 4 and 5.
Smooth uses a continuous transition at depth 4. Smooth-tapered uses depths 5 and 4.
Hybrid uses 8-wide four-bit weights and INT8 incoming derivatives for GW.
Both integer modes execute GW on INT8 Tensor Cores.
--kl0 checks 64 questions before each update and uses fixed gradient reductions.
kl0 audits both training paths on 640 questions at each requested pass count (default 1–10).";

type TrainingFunction = fn(&Path, u32, usize, usize, bool) -> Result<()>;

fn train(arguments: &[OsString]) -> Result<()> {
    let mut seed = 100;
    let mut directory = None;
    let mut updates = UPDATES;
    let mut stop_at = None;
    let mut checked = false;
    let mut projection_mode = None;
    let mut rounding = None;
    let mut options = arguments.iter();
    while let Some(flag) = options.next() {
        if flag == "--kl0" {
            checked = true;
            continue;
        }
        if flag == "--original" || flag == "--normalize-values" || flag == "--normalize-projections" {
            if projection_mode.replace(flag).is_some() {
                return Err("choose one normalization mode".into());
            }
            continue;
        }
        let value = options.next().ok_or("missing training option value")?;
        match flag.to_str() {
            Some("--nvfp4") => {
                let policy = match value.to_str() {
                    Some("cover") => model::Nvfp4::Cover,
                    Some("weights") => model::Nvfp4::Weights,
                    Some("fit") => model::Nvfp4::Fit,
                    Some("conditional") => model::Nvfp4::Conditional,
                    Some("residual") => model::Nvfp4::Residual,
                    Some("triple") => model::Nvfp4::Triple,
                    Some("expanded") => model::Nvfp4::Expanded,
                    Some("three-levels") => model::Nvfp4::ThreeLevels,
                    Some("four-levels") => model::Nvfp4::FourLevels,
                    Some("aligned") => model::Nvfp4::Aligned,
                    Some("tight") => model::Nvfp4::Tight,
                    Some("tapered") => model::Nvfp4::Tapered,
                    Some("tight-three") => model::Nvfp4::TightThree,
                    Some("tight-four") => model::Nvfp4::TightFour,
                    Some("matched") => model::Nvfp4::Matched,
                    Some("matched-five") => model::Nvfp4::MatchedFive,
                    Some("smooth") => model::Nvfp4::Smooth,
                    Some("smooth-tapered") => model::Nvfp4::SmoothTapered,
                    Some("integer") => model::Nvfp4::Integer,
                    Some("hybrid") => model::Nvfp4::Hybrid,
                    _ => return Err("unsupported --nvfp4 policy, run capri-milli-v7 for the list".into()),
                };
                if rounding.replace(policy).is_some() {
                    return Err("choose one NVFP4 scale policy".into());
                }
            }
            Some("--seed") => seed = value.to_string_lossy().parse()?,
            Some("--save") => directory = Some(PathBuf::from(value)),
            Some("--updates") => updates = value.to_string_lossy().parse()?,
            Some("--stop-at") => stop_at = Some(value.to_string_lossy().parse()?),
            _ => return Err(format!("unknown training option {flag:?}").into()),
        }
    }
    let (prefix, train): (&str, TrainingFunction) = match projection_mode {
        Some(mode) if mode == "--original" => ("v7", model::train_original),
        Some(mode) if mode == "--normalize-values" => ("v7-normalized-values", model::train_with_normalized_values),
        _ => ("v7-norm-e", model::train_with_checks),
    };
    let suffix = if checked { "-kl0" } else { "" };
    let precision = rounding.map_or_else(String::new, |policy| format!("-nvfp4-{}", policy.name()));
    let directory = directory.unwrap_or_else(|| PathBuf::from(format!("runs/{prefix}{precision}{suffix}-seed-{seed}")));
    let stop_at = stop_at.unwrap_or(updates);
    if let Some(policy) = rounding {
        if prefix != "v7-norm-e" {
            return Err("--nvfp4 requires Norm-E".into());
        }
        model::train_nvfp4(&directory, seed, updates, stop_at, checked, policy)?;
    } else {
        train(&directory, seed, updates, stop_at, checked)?;
    }
    let checkpoint = if stop_at == updates { "final.bin" } else { "resume.bin" };
    println!("{prefix}{precision} seed {seed} update {stop_at} checkpoint {}", directory.join(checkpoint).display());
    Ok(())
}

fn inference(arguments: &[OsString], predict: bool) -> Result<()> {
    let (checkpoint, options) = arguments.split_first().ok_or("supply a checkpoint")?;
    let mut passes = None;
    let mut tokens = None;
    for pair in options.chunks(2) {
        let [flag, value] = pair else { return Err("missing inference option value".into()) };
        match flag.to_str() {
            Some("--passes") => passes = Some(value.to_string_lossy().parse()?),
            Some("--tokens") if predict => {
                let values = value.to_string_lossy();
                tokens = Some(
                    values
                        .split(',')
                        .map(|value| value.trim().parse::<u32>())
                        .collect::<std::result::Result<Vec<_>, _>>()?,
                );
            }
            _ => return Err(format!("unknown inference option {flag:?}").into()),
        }
    }
    if predict && tokens.is_none() {
        return Err("predict requires --tokens with comma-separated token IDs".into());
    }
    let mut network = match passes {
        Some(count) => CapriMilliV7::with_passes(Path::new(checkpoint), count)?,
        None => CapriMilliV7::load(Path::new(checkpoint))?,
    };
    let passes = network.passes();
    if let Some(tokens) = tokens {
        println!("{}", network.predict(&tokens)?);
    } else {
        let counts = network.evaluate();
        let correct = counts.iter().sum::<usize>();
        println!(
            "model,update,passes,correct,questions,accuracy_percent,hop1,hop2,hop3,hop4,hop5,hop6,hop7,hop8,hop9,hop10"
        );
        let cells = counts.map(|value| value.to_string()).join(",");
        println!(
            "{},{},{passes},{correct},{TEST_QUESTIONS},{:.4},{cells}",
            network.name(),
            network.update(),
            100. * correct as f64 / TEST_QUESTIONS as f64
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut arguments = std::env::args_os().skip(1);
    let Some(command) = arguments.next() else {
        println!("{USAGE}");
        return Ok(());
    };
    let arguments: Vec<_> = arguments.collect();
    if arguments == ["--help"] {
        println!("{USAGE}");
        return Ok(());
    }
    match command.to_str() {
        Some("--help" | "help") => println!("{USAGE}"),
        Some("train") => return train(&arguments),
        Some("evaluate") => return inference(&arguments, false),
        Some("predict") => return inference(&arguments, true),
        Some("kl0") => {
            let (checkpoint, options) = arguments.split_first().ok_or("supply a checkpoint")?;
            let range = match options {
                [] => 1..=model::MAXIMUM_PASSES,
                [flag, value] if flag == "--passes" => {
                    let passes = value.to_string_lossy().parse::<usize>()?;
                    passes..=passes
                }
                _ => return Err(USAGE.into()),
            };
            for passes in range {
                let mut network = CapriMilliV7::with_passes(Path::new(checkpoint), passes)?;
                network.verify_zero_mismatch()?;
                println!("KL0 passed at depth {passes} on 640 questions with both training paths");
            }
        }
        Some("curriculum") => {
            let [directory, seed, options @ ..] = arguments.as_slice() else { return Err(USAGE.into()) };
            let checked = match options {
                [] => false,
                [flag] if flag == "--kl0" => true,
                _ => return Err(USAGE.into()),
            };
            return model::compare_curricula(Path::new(directory), seed.to_string_lossy().parse()?, checked);
        }
        Some("study") => {
            let (root, options) = arguments.split_first().ok_or("supply a study directory")?;
            model::study(Path::new(&root), options.to_owned());
        }
        // Retain the historical directory-first study commands.
        _ if Path::new(&command).is_dir() || Path::new(&command).components().count() > 1 => {
            model::study(Path::new(&command), arguments);
        }
        _ => return Err(USAGE.into()),
    }
    Ok(())
}
