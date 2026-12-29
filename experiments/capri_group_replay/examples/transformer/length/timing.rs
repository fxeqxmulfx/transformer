//! Run each length and method in a separate process for Linux peak resident memory.
use super::{Batch, Cache, Method, PASSES, PROMPTS, RATE, Stream, Weights, target, train};
use std::fs::{File, create_dir_all, read_to_string};
use std::hint::black_box;
use std::io::{Error, Result, Write};
use std::ops::Range;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

fn peak_resident_kibibytes() -> Result<usize> {
    read_to_string("/proc/self/status")?
        .lines()
        .find_map(|line| {
            line.strip_prefix("VmHWM:")?
                .split_whitespace()
                .next()?
                .parse()
                .ok()
        })
        .ok_or_else(|| Error::other("missing Linux high water mark"))
}

fn measure<const LENGTH: usize>(method: Method, seeds: Range<u64>) -> Result<()>
where
    [f64; LENGTH]: Default,
{
    let prefixes = if method == Method::Exact {
        (1 << LENGTH) - 1
    } else {
        LENGTH
    };
    let repetitions = (8192 / (PASSES * prefixes)).max(1);
    let mut workspace = Cache::new();
    let mut records = Vec::new();
    for seed in seeds.clone() {
        let mut initial = Weights::<LENGTH>::new(seed);
        initial.readout = [0.8, -0.7, 0.6, -0.5, 0.4, -0.3, 0.2, -0.1];
        let mut sampling = Cache::new();
        let mut stream = Stream(seed);
        let mut auxiliary = Stream(seed ^ 0xe67c_8ad2_bf94_5213);
        let group = loop {
            let group = Batch::draw(
                &initial,
                &mut sampling,
                0,
                target(0, LENGTH),
                &mut stream,
                &mut auxiliary,
            );
            if group.successes == 0 {
                break group;
            }
        };
        let replay = |cache: &mut Cache<LENGTH>| {
            let mut parameters = initial.clone();
            for pass in 0..PASSES {
                let mut gradient = Weights::default();
                group.accumulate(&parameters, &mut gradient, cache, method, pass, 1.0);
                parameters.ascend(&mut gradient, RATE / PROMPTS as f64);
            }
            black_box(parameters);
        };
        if seed == seeds.start {
            replay(&mut workspace);
        }
        let start = Instant::now();
        for _ in 0..repetitions {
            replay(&mut workspace);
        }
        records.push(start.elapsed().as_secs_f64() * 1e6 / repetitions as f64);
    }
    let peak = peak_resident_kibibytes()?;
    for (seed, microseconds) in seeds.zip(records) {
        let training = if LENGTH <= 8 {
            let start = Instant::now();
            black_box(train::<LENGTH>(seed, method, LENGTH));
            format!("{:.6}", start.elapsed().as_secs_f64() * 1000.0)
        } else {
            String::new()
        };
        println!(
            "{LENGTH},{method:?},{seed},{repetitions},{microseconds:.6},{},{peak},{training}",
            workspace.bytes()
        );
    }
    Ok(())
}

pub fn worker(mut arguments: impl Iterator<Item = String>) -> Result<()> {
    let length: usize = arguments.next().unwrap().parse().unwrap();
    let method = match arguments.next().as_deref() {
        Some("Exact") => Method::Exact,
        Some("ObservedFresh") => Method::ObservedFresh,
        _ => panic!("unknown timing method"),
    };
    let first = arguments.next().unwrap().parse().unwrap();
    let end = arguments.next().unwrap().parse().unwrap();
    assert!(arguments.next().is_none() && first < end);
    let seeds = first..end;
    match length {
        4 => measure::<4>(method, seeds),
        6 => measure::<6>(method, seeds),
        8 => measure::<8>(method, seeds),
        12 => measure::<12>(method, seeds),
        16 => measure::<16>(method, seeds),
        _ => panic!("unsupported timing length"),
    }
}

pub fn run(directory: PathBuf, seeds: Range<u64>) -> Result<()> {
    create_dir_all(&directory)?;
    let mut file = File::create(directory.join("timing.csv"))?;
    writeln!(
        file,
        "length,method,seed,repetitions,replay_microseconds,workspace_bytes,peak_resident_kibibytes,training_milliseconds"
    )?;
    for length in [4, 6, 8, 12, 16] {
        for method in ["ObservedFresh", "Exact"] {
            let child = Command::new(std::env::current_exe()?)
                .arg("--time-penalty")
                .arg(length.to_string())
                .arg(method)
                .arg(seeds.start.to_string())
                .arg(seeds.end.to_string())
                .output()?;
            if !child.status.success() {
                return Err(Error::other(
                    String::from_utf8_lossy(&child.stderr).into_owned(),
                ));
            }
            file.write_all(&child.stdout)?;
            eprintln!("Timed {length},{method}");
        }
    }
    Ok(())
}
