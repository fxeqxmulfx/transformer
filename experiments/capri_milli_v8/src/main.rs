use capri_milli_mixed::Result;
use capri_milli_v8::{self as model, CapriMilliV8, MAXIMUM_PASSES, Nvfp4, TEST_QUESTIONS, UPDATES};
use std::{ffi::OsString, path::PathBuf};

const USAGE: &str = "Capri-Milli v8 · N-Hop Lookup
  capri-milli-v8 train [--seed 100] [--save DIRECTORY] [--updates 30000] [--stop-at UPDATE] [--kl0] [--nvfp4 POLICY]
  capri-milli-v8 evaluate CHECKPOINT [--passes COUNT]
  capri-milli-v8 predict CHECKPOINT --tokens 5,0,6,1,7,2,8,3,9,4,66,7 [--passes COUNT]
  capri-milli-v8 kl0 CHECKPOINT [--passes COUNT]

Training bounds the read queries and gains and uses epsilon 0.00001 for projection columns.
Keep model.txt beside final.bin. Inference also accepts the original v8-norm-e checkpoints.
Inference defaults to five passes. The KL0 audit defaults to all ten pass counts.";

fn train(arguments: &[OsString]) -> Result<()> {
    let mut seed = 100;
    let mut directory = None;
    let mut updates = UPDATES;
    let mut stop_at = None;
    let mut checked = false;
    let mut rounding = None;
    let mut options = arguments.iter();
    while let Some(flag) = options.next() {
        if flag == "--kl0" {
            checked = true;
            continue;
        }
        let value = options.next().ok_or("missing training option value")?;
        match flag.to_str() {
            Some("--seed") => seed = value.to_string_lossy().parse()?,
            Some("--save") => directory = Some(PathBuf::from(value)),
            Some("--updates") => updates = value.to_string_lossy().parse()?,
            Some("--stop-at") => stop_at = Some(value.to_string_lossy().parse()?),
            Some("--nvfp4") if rounding.is_none() => rounding = Some(value.to_string_lossy().parse::<Nvfp4>()?),
            _ => return Err(format!("unexpected training option {flag:?}").into()),
        }
    }
    let precision = rounding.map_or_else(String::new, |policy| format!("-nvfp4-{}", policy.name()));
    let suffix = if checked { "-kl0" } else { "" };
    let architecture = model::BOUNDED_ARCHITECTURE;
    let directory =
        directory.unwrap_or_else(|| PathBuf::from(format!("runs/{architecture}{precision}{suffix}-seed-{seed}")));
    let stop_at = stop_at.unwrap_or(updates);
    if let Some(policy) = rounding {
        model::train_nvfp4(&directory, seed, updates, stop_at, checked, policy)?;
    } else {
        model::train_with_checks(&directory, seed, updates, stop_at, checked)?;
    }
    let checkpoint = if stop_at == updates { "final.bin" } else { "resume.bin" };
    println!(
        "{architecture}{precision} seed {seed} update {stop_at} checkpoint {}",
        directory.join(checkpoint).display()
    );
    Ok(())
}

fn main() -> Result<()> {
    let mut arguments = std::env::args_os().skip(1);
    let command = arguments.next().unwrap_or_else(|| "--help".into());
    let arguments: Vec<_> = arguments.collect();
    if command == "--help" || command == "help" || arguments == ["--help"] {
        println!("{USAGE}");
        return Ok(());
    }
    if command == "train" {
        return train(&arguments);
    }
    let (checkpoint, options) = arguments.split_first().ok_or(USAGE)?;
    let checkpoint = PathBuf::from(checkpoint);
    let mut passes = None;
    let mut tokens = None;
    for pair in options.chunks(2) {
        let [flag, value] = pair else { return Err(USAGE.into()) };
        let value = value.to_string_lossy();
        match flag.to_str() {
            Some("--passes") => passes = Some(value.parse::<usize>()?),
            Some("--tokens") if command == "predict" => {
                tokens = Some(
                    value.split(',').map(|token| token.trim().parse()).collect::<std::result::Result<Vec<_>, _>>()?,
                );
            }
            _ => return Err(USAGE.into()),
        }
    }
    if command == "kl0" {
        for count in passes.map_or(1..=MAXIMUM_PASSES, |count| count..=count) {
            CapriMilliV8::with_passes(&checkpoint, count)?.verify_zero_mismatch()?;
            println!("KL0 passed at depth {count} on 640 questions with both training paths");
        }
        return Ok(());
    }
    if command != "evaluate" && (command != "predict" || tokens.is_none()) {
        return Err(USAGE.into());
    }
    let mut network = CapriMilliV8::with_passes(&checkpoint, passes.unwrap_or(model::DEFAULT_PASSES))?;
    if let Some(tokens) = tokens {
        println!("{}", network.predict(&tokens)?);
    } else {
        let counts = network.evaluate();
        let correct = counts.iter().sum::<usize>();
        println!(
            "model,update,passes,correct,questions,accuracy_percent,hop1,hop2,hop3,hop4,hop5,hop6,hop7,hop8,hop9,hop10"
        );
        println!(
            "{},{},{},{correct},{TEST_QUESTIONS},{:.4},{}",
            network.name(),
            network.update(),
            network.passes(),
            100. * correct as f64 / TEST_QUESTIONS as f64,
            counts.map(|value| value.to_string()).join(",")
        );
    }
    Ok(())
}
