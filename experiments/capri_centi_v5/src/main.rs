//! `capri-centi-v5 train | eval`: Capri-Centi v5 on NIST SD19 digits, as `centi-v5` of `capri_centi_image_recognize`
//! trains and evaluates it, on the GPU of kernite's kernels.

use capri_centi_v5::data::{self, Example, Pixels};
use capri_centi_v5::gpu::network::Network;
use capri_centi_v5::model::{Config, rate};
use kernite_cuda::Cuda;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

type Failure = Box<dyn std::error::Error>;

struct Options {
    data: PathBuf,
    run: PathBuf,
    config: Config,
    batch: usize,
    updates: u64,
    steps: Option<u64>,
    log_every: u64,
    save_every: u64,
    limit: usize,
    rate: f64,
    /// The share of the updates, in percent, over which the rate rises to its peak.
    warmup_percent: u64,
    seed: u32,
    resume: bool,
}

fn parse(arguments: &[String]) -> Result<Options, Failure> {
    let mut options = Options {
        data: PathBuf::new(),
        run: PathBuf::new(),
        config: Config::digits(1024, 64, 4, 2048),
        batch: 256,
        updates: 0,
        steps: None,
        log_every: 10,
        save_every: 50,
        limit: 0,
        rate: 0.003,
        warmup_percent: 1,
        seed: 17,
        resume: false,
    };
    let mut index = 0;
    while index < arguments.len() {
        let key = arguments[index].as_str();
        if key == "--resume" {
            options.resume = true;
            index += 1;
            continue;
        }
        let value = arguments.get(index + 1).ok_or_else(|| format!("missing value for {key}"))?;
        let number = || value.parse::<u64>().map_err(|cause| format!("{key} {value}: {cause}"));
        match key {
            "--data" => options.data = PathBuf::from(value),
            "--run" => options.run = PathBuf::from(value),
            "--lr" => options.rate = value.parse()?,
            "--width" => options.config.width = number()? as usize,
            "--heads" => options.config.heads = number()? as usize,
            "--depth" => options.config.depth = number()? as usize,
            "--ffn" => options.config.inner = number()? as usize,
            "--batch" => options.batch = number()? as usize,
            "--updates" => options.updates = number()?,
            "--steps" => options.steps = Some(number()?),
            "--log-every" => options.log_every = number()?.max(1),
            "--save-every" => options.save_every = number()?.max(1),
            "--limit" => options.limit = number()? as usize,
            "--seed" => options.seed = u32::try_from(number()?)?,
            "--warmup-percent" => options.warmup_percent = number()?,
            other => return Err(format!("unknown option {other}").into()),
        }
        index += 2;
    }
    options.config.check()?;
    if options.batch == 0 {
        return Err("--batch must be positive".into());
    }
    Ok(options)
}

/// The settings a checkpoint must agree with: `config_of` of `centi-v5`, without its middle loops and modality
/// normalization, which model 5 does not take.
fn settings(options: &Options) -> [u64; 9] {
    let config = &options.config;
    [
        config.width as u64,
        config.heads as u64,
        config.depth as u64,
        config.inner as u64,
        options.batch as u64,
        options.updates,
        u64::from(options.seed),
        (options.rate * 1e6).round() as u64,
        options.warmup_percent,
    ]
}

/// A checkpoint: the settings, AdamW's steps, the updates done, the loss scale and its clean updates.
const MAGIC: &[u8; 4] = b"CV5M";
/// The checkpoints before the warmup was a setting, of 1%.
const MAGIC_WITHOUT_WARMUP: &[u8; 4] = b"CV5L";
/// The checkpoints before the loss scale's clean updates were kept, which `load` reads as none.
const MAGIC_WITHOUT_CLEAN: &[u8; 4] = b"CV5K";

/// Writes the parameters, AdamW's moments and the counts of updates, through a file renamed into place.
fn save(network: &Network, path: &Path, options: &Options, updates: u64) -> Result<(), Failure> {
    let [parameters, first, second] = network.state()?;
    let temporary = path.with_extension("bin.partial");
    let mut file = std::io::BufWriter::new(std::fs::File::create(&temporary)?);
    file.write_all(MAGIC)?;
    for value in settings(options).into_iter().chain([
        network.steps,
        updates,
        u64::from(network.loss_scale.to_bits()),
        network.clean,
    ]) {
        file.write_all(&value.to_le_bytes())?;
    }
    for values in [&parameters, &first, &second] {
        for value in values.iter() {
            file.write_all(&value.to_le_bytes())?;
        }
    }
    file.into_inner().map_err(|error| error.into_error())?.sync_all()?;
    std::fs::rename(&temporary, path)?;
    Ok(())
}

/// Reads a checkpoint of the same settings into the network, its moments too if `moments`; the updates done.
fn load(network: &mut Network, path: &Path, options: &Options, moments: bool) -> Result<u64, Failure> {
    let mut bytes = Vec::new();
    std::fs::File::open(path)?.read_to_end(&mut bytes)?;
    // Words of the header, and how many of them are settings.
    let (count, kept) = match bytes.get(..4).unwrap_or_default() {
        magic if magic == MAGIC => (13, 9),
        magic if magic == MAGIC_WITHOUT_WARMUP => (12, 8),
        magic if magic == MAGIC_WITHOUT_CLEAN => (11, 8),
        _ => return Err(format!("{} is no checkpoint of this program", path.display()).into()),
    };
    let header = 4 + 8 * count;
    if bytes.len() < header {
        return Err(format!("{} ends inside its header", path.display()).into());
    }
    let words: Vec<u64> = bytes[4..header].chunks_exact(8).map(|b| u64::from_le_bytes(b.try_into().unwrap())).collect();
    let mut stored = words[..kept].to_vec();
    stored.resize(9, 1);
    let counts = &words[kept..];
    let expected = settings(options);
    // `eval` reads any checkpoint of the same shape.
    let compared = if moments { 9 } else { 4 };
    if stored[..compared] != expected[..compared] {
        return Err(format!("{} was written with settings {stored:?}, not {expected:?}", path.display()).into());
    }
    let total = network.layout.total;
    let floats: Vec<f32> = bytes[header..].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    if floats.len() != 3 * total {
        return Err(format!("{} holds {} values, not {}", path.display(), floats.len(), 3 * total).into());
    }
    let state = [floats[..total].to_vec(), floats[total..2 * total].to_vec(), floats[2 * total..].to_vec()];
    if moments {
        network.restore(&state, counts[0])?;
        network.loss_scale = f32::from_bits(counts[2] as u32);
        network.clean = counts.get(3).copied().unwrap_or(0);
    } else {
        network.set_parameters(&state[0])?;
    }
    Ok(counts[1])
}

/// The training examples of epoch `epoch`: sorted by file and shuffled by `std::mt19937(seed + epoch)`, which
/// depends on the epoch alone, as `centi-v5` has it.
struct Epochs {
    order: Vec<Example>,
    seed: u32,
    epoch: Option<u64>,
}

impl Epochs {
    fn example(&mut self, index: u64) -> &Example {
        let count = self.order.len() as u64;
        let epoch = index / count;
        if self.epoch != Some(epoch) {
            data::shuffle_examples(&mut self.order, self.seed.wrapping_add(epoch as u32));
            self.epoch = Some(epoch);
        }
        &self.order[(index % count) as usize]
    }
}

/// Recognition accuracy and the cross-entropy of the digit on a split.
fn evaluate(
    network: &mut Network,
    rows: &[Example],
    pixels: &Pixels,
    limit: usize,
    split: &str,
) -> Result<(), Failure> {
    let start = Instant::now();
    let total = if limit > 0 { limit.min(rows.len()) } else { rows.len() };
    let (mut correct, mut cross_entropy) = (0usize, 0.0f64);
    for chunk in rows[..total].chunks(1024) {
        let images: Vec<&[u8]> = chunk.iter().map(|example| pixels.image(example.slot)).collect();
        let digits = network.recognize(&images)?;
        for (example, log_probabilities) in chunk.iter().zip(&digits) {
            let best = (0..10).max_by(|&a, &b| log_probabilities[a].total_cmp(&log_probabilities[b])).unwrap_or(0);
            correct += usize::from(best == example.label as usize);
            cross_entropy -= log_probabilities[example.label as usize];
        }
    }
    let count = total as f64;
    println!(
        "split={split} examples={total} correct={correct} accuracy={} digit_ce={} seconds={:.1}",
        correct as f64 / count,
        cross_entropy / count,
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Which parameters' gradients are not finite, and the largest finite entry of each.
fn report_nonfinite(network: &Network) -> Result<(), Failure> {
    let gradient = network.gradient_values()?;
    let mut offset = 0;
    let mut words = Vec::new();
    for (name, size) in network.layout.sizes(&network.config) {
        let part = &gradient[offset..offset + size];
        let bad = part.iter().filter(|value| !value.is_finite()).count();
        let largest = part.iter().filter(|value| value.is_finite()).fold(0.0f32, |most, value| most.max(value.abs()));
        words.push(format!("{name}:{bad}/{largest:.3e}"));
        offset += size;
    }
    println!("nonfinite_gradient {}", words.join(" "));
    Ok(())
}

fn run(mode: &str, options: &Options) -> Result<(), Failure> {
    if options.run.as_os_str().is_empty() || options.data.as_os_str().is_empty() {
        return Err("supply --run DIR and --data pointing to the extracted SD19 directory".into());
    }
    std::fs::create_dir_all(&options.run)?;
    let checkpoint = options.run.join("model.bin");
    let cuda = Cuda::new()?;
    println!("gpu={}", cuda.name());
    let mut network = Network::new(cuda, options.config, options.seed)?;
    let loading = Instant::now();
    let mut holdout = data::holdout(&options.data, options.seed)?;
    let mut test = data::test_split(&options.data)?;
    let pixels = data::decode(&mut [&mut holdout.train, &mut holdout.validation, &mut test])?;
    println!(
        "train={} validation={} hsf_4={} canvas={}x{} tiles={} rows={} parameters={} decode_seconds={:.1}",
        holdout.train.len(),
        holdout.validation.len(),
        test.len(),
        network.canvas.canvas_height,
        network.canvas.canvas_width,
        network.canvas.tiles,
        network.orders[0].rows(),
        network.layout.total,
        loading.elapsed().as_secs_f64()
    );
    if mode == "eval" {
        load(&mut network, &checkpoint, options, false)?;
        evaluate(&mut network, &holdout.validation, &pixels, options.limit, "validation")?;
        evaluate(&mut network, &test, &pixels, options.limit, "hsf_4")?;
        return Ok(());
    }
    if options.updates == 0 {
        return Err("--updates must be positive".into());
    }
    let mut done = 0;
    if options.resume {
        done = load(&mut network, &checkpoint, options, true)?;
    } else if checkpoint.exists() {
        return Err("checkpoint exists: pass --resume".into());
    }
    let total = options.updates;
    let last = options.steps.map_or(total, |steps| total.min(done + steps));
    let batch = options.batch;
    println!(
        "model=5 updates={total} start={done} stop={last} batch={batch} peak_lr={} warmup_percent={} seed={} precision=fp16",
        options.rate, options.warmup_percent, options.seed
    );
    let count = holdout.train.len() as f64;
    let mut epochs = Epochs { order: holdout.train.clone(), seed: options.seed, epoch: None };
    let (orders_recognizing, orders_drawing) = (network.orders[0].image_targets, network.orders[1].image_targets);
    let start = Instant::now();
    let mut seen = 0usize;
    // Examples and chunks worked out again at a smaller loss scale since the last line of the log.
    let mut retries = 0usize;
    while done < last {
        let examples: Vec<Example> =
            (done * batch as u64..(done + 1) * batch as u64).map(|index| epochs.example(index).clone()).collect();
        let images: Vec<&[u8]> = examples.iter().map(|example| pixels.image(example.slot)).collect();
        let labels: Vec<u32> = examples.iter().map(|example| example.label).collect();
        let update = network.gradient(&images, &labels)?;
        if !update.finite {
            report_nonfinite(&network)?;
            return Err(format!("the gradient of update {} is not finite", done + 1).into());
        }
        retries += update.retries;
        let step_rate = rate(options.rate, total, options.warmup_percent, done + 1);
        network.adamw(step_rate, batch)?;
        done += 1;
        seen += batch;
        if done == 1 || done % options.log_every == 0 || done == last {
            let sums = update.sums;
            let (recognizing, drawing) = (batch.div_ceil(2) as f64, (batch / 2) as f64);
            let elapsed = start.elapsed().as_secs_f64();
            println!(
                "step={done} epoch={} L_text={} L_img={} digit_ce={} image_ce={} prior_digit_ce={} given_image_ce={} \
                 grad_norm={} distinct_tiles={} lr={step_rate} loss_scale={} retries={retries} seconds={elapsed:.1} images_per_second={:.3}",
                (done as f64 * batch as f64) / count,
                (sums[0] + sums[2]) / batch as f64,
                (sums[1] + sums[3]) / batch as f64,
                sums[0] / recognizing,
                sums[1] / recognizing / orders_recognizing as f64,
                sums[2] / drawing,
                sums[3] / drawing / orders_drawing as f64,
                update.norm,
                update.distinct,
                network.loss_scale,
                seen as f64 / elapsed
            );
            std::io::stdout().flush()?;
            retries = 0;
            if !(sums[0].is_finite() && sums[1].is_finite()) {
                return Err("nonfinite loss".into());
            }
        }
        if done % options.save_every == 0 || done == last {
            save(&network, &checkpoint, options, done)?;
        }
    }
    println!("training_complete={}", u8::from(done == total));
    if done == total {
        evaluate(&mut network, &holdout.validation, &pixels, options.limit, "validation")?;
        evaluate(&mut network, &test, &pixels, options.limit, "hsf_4")?;
    }
    Ok(())
}

fn main() {
    let arguments: Vec<String> = std::env::args().collect();
    let result = match arguments.get(1).map(String::as_str) {
        Some(mode @ ("train" | "eval")) => parse(&arguments[2..]).and_then(|options| run(mode, &options)),
        _ => Err("usage: capri-centi-v5 train | eval [options]".into()),
    };
    if let Err(error) = result {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}
