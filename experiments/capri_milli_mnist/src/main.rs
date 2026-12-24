//! `capri-milli-mnist train | eval | draw`: Capri-Milli MNIST trained, evaluated, and drawing ten of each digit.

use capri_centi_v5::model::{Config, rate};
use capri_centi_v5::random::{MersenneTwister, shuffle};
use capri_milli_mnist::data::{self, Digits};
use capri_milli_mnist::layout::{PIXELS, SIDE, VOCABULARY};
use capri_milli_mnist::network::Network;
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
    /// AdamW's decoupled weight decay: the decayed weights are multiplied by `1 − weight_decay rate` each update.
    weight_decay: f64,
    seed: u32,
    /// Drawings of each digit.
    samples: usize,
    resume: bool,
}

fn parse(arguments: &[String]) -> Result<Options, Failure> {
    let mut options = Options {
        data: PathBuf::from("data"),
        run: PathBuf::new(),
        config: Config {
            width: 128,
            heads: 8,
            depth: 4,
            inner: 512,
            image_height: SIDE,
            image_width: SIDE,
            vocabulary: VOCABULARY,
        },
        batch: 256,
        updates: 0,
        steps: None,
        log_every: 10,
        save_every: 100,
        limit: 0,
        rate: 0.003,
        warmup_percent: 2,
        weight_decay: 0.1,
        seed: 17,
        samples: 10,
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
            "--weight-decay" => options.weight_decay = value.parse()?,
            "--samples" => options.samples = number()? as usize,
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

/// The settings a checkpoint must agree with.
fn settings(options: &Options) -> [u64; SETTINGS] {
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
        (options.weight_decay * 1e6).round() as u64,
    ]
}

/// A checkpoint: the settings, AdamW's steps, the updates done, the loss scale and its clean updates.
const MAGIC: &[u8; 4] = b"CMM2";
/// The checkpoints before the weight decay was a setting, of 0.1.
const MAGIC_WITHOUT_DECAY: &[u8; 4] = b"CMM1";
const SETTINGS: usize = 10;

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
    // Settings in the header, before the 4 counts.
    let kept = match bytes.get(..4).unwrap_or_default() {
        magic if magic == MAGIC => SETTINGS,
        magic if magic == MAGIC_WITHOUT_DECAY => SETTINGS - 1,
        _ => return Err(format!("{} is no checkpoint of this program", path.display()).into()),
    };
    let header = 4 + 8 * (kept + 4);
    if bytes.len() < header {
        return Err(format!("{} ends inside its header", path.display()).into());
    }
    let words: Vec<u64> = bytes[4..header].chunks_exact(8).map(|b| u64::from_le_bytes(b.try_into().unwrap())).collect();
    let mut stored = words[..kept].to_vec();
    // A checkpoint without the weight decay was written with 0.1 of it.
    stored.resize(SETTINGS, 100_000);
    let counts = &words[kept..];
    let expected = settings(options);
    // `eval` and `draw` read any checkpoint of the same shape.
    let compared = if moments { SETTINGS } else { 4 };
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
        network.clean = counts[3];
    } else {
        network.set_parameters(&state[0])?;
    }
    Ok(counts[1])
}

/// The training digits of epoch `epoch`, shuffled by `std::mt19937(seed + epoch)`, which depends on the epoch alone.
struct Epochs {
    order: Vec<usize>,
    seed: u32,
    epoch: Option<u64>,
}

impl Epochs {
    fn example(&mut self, index: u64) -> usize {
        let count = self.order.len() as u64;
        let epoch = index / count;
        if self.epoch != Some(epoch) {
            self.order.sort_unstable();
            shuffle(&mut self.order, &mut MersenneTwister::new(self.seed.wrapping_add(epoch as u32)));
            self.epoch = Some(epoch);
        }
        self.order[(index % count) as usize]
    }
}

/// Recognition accuracy and the digit's cross-entropy on a split, and the image's cross-entropy per digit in either
/// order: after the image alone, and after its digit.
fn evaluate(network: &mut Network, digits: &Digits, limit: usize, split: &str) -> Result<(), Failure> {
    let start = Instant::now();
    let total = if limit > 0 { limit.min(digits.len()) } else { digits.len() };
    let (mut correct, mut cross_entropy) = (0usize, 0.0f64);
    let mut sums = [0.0f64; 4];
    for first in (0..total).step_by(1024) {
        let last = (first + 1024).min(total);
        let images: Vec<&[u8]> = (first..last).map(|index| digits.image(index)).collect();
        let labels = &digits.labels[first..last];
        for (log_probabilities, &label) in network.recognize(&images)?.iter().zip(labels) {
            let best = (0..10).max_by(|&a, &b| log_probabilities[a].total_cmp(&log_probabilities[b])).unwrap_or(0);
            correct += usize::from(best == label as usize);
            cross_entropy -= log_probabilities[label as usize];
        }
        for (sum, value) in sums.iter_mut().zip(network.losses(&images, labels)?) {
            *sum += value;
        }
    }
    let count = total as f64;
    println!(
        "split={split} examples={total} correct={correct} accuracy={} digit_ce={} image_nats={} given_image_nats={} \
         prior_digit_ce={} seconds={:.1}",
        correct as f64 / count,
        cross_entropy / count,
        sums[1] / count,
        sums[3] / count,
        sums[2] / count,
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Draws `samples` of each digit at `seed`, writes them as a sheet, a column a digit from 0 to 9 and a row a sample,
/// and reads each drawing back: how many the model takes for the digit it was asked.
fn draw(network: &mut Network, options: &Options, path: &Path) -> Result<(), Failure> {
    let start = Instant::now();
    let samples = options.samples;
    let digits: Vec<u32> = (0..samples).flat_map(|_| 0..10u32).collect();
    let drawings = network.draw(&digits, &mut MersenneTwister::new(options.seed))?;
    let images: Vec<&[u8]> = drawings.iter().map(|(image, _)| image.as_slice()).collect();
    let read = network.recognize(&images)?;
    let mut matches = [0usize; 10];
    for ((digit, log_probabilities), _) in digits.iter().zip(&read).zip(&drawings) {
        let best = (0..10).max_by(|&a, &b| log_probabilities[a].total_cmp(&log_probabilities[b])).unwrap_or(0);
        matches[*digit as usize] += usize::from(best == *digit as usize);
    }
    let mean_log_probability = drawings.iter().map(|(_, value)| value).sum::<f64>() / drawings.len() as f64;
    // Cells of 3 by 3 screen pixels a pixel, 4 apart, on gray.
    let (scale, gap) = (3, 4);
    let cell = SIDE * scale + gap;
    let (width, height) = (10 * cell + gap, samples * cell + gap);
    let mut sheet = vec![96u8; width * height];
    for (index, (image, _)) in drawings.iter().enumerate() {
        let (row, column) = (index / 10, index % 10);
        for pixel in 0..PIXELS {
            for down in 0..scale {
                for across in 0..scale {
                    let y = gap + row * cell + (pixel / SIDE) * scale + down;
                    let x = gap + column * cell + (pixel % SIDE) * scale + across;
                    sheet[y * width + x] = image[pixel];
                }
            }
        }
    }
    let mut encoder =
        png::Encoder::new(std::io::BufWriter::new(std::fs::File::create(path)?), width as u32, height as u32);
    encoder.set_color(png::ColorType::Grayscale);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.write_header()?.write_image_data(&sheet)?;
    let read_as_asked: usize = matches.iter().sum();
    println!(
        "drawings={} seed={} read_as_asked={read_as_asked} per_digit={matches:?} mean_log_probability={mean_log_probability:.2} \
         sheet={} seconds={:.1}",
        drawings.len(),
        options.seed,
        path.display(),
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

fn run(mode: &str, options: &Options) -> Result<(), Failure> {
    if options.run.as_os_str().is_empty() {
        return Err("supply --run DIR".into());
    }
    std::fs::create_dir_all(&options.run)?;
    let checkpoint = options.run.join("model.bin");
    let cuda = Cuda::new()?;
    println!("gpu={}", cuda.name());
    let mut network = Network::new(cuda, options.config, options.seed)?;
    let splits = data::splits(&options.data)?;
    println!(
        "train={} validation={} test={} rows={} parameters={}",
        splits.train.len(),
        splits.validation.len(),
        splits.test.len(),
        network.orders[0].rows(),
        network.layout.total
    );
    let sheet = options.run.join(format!("drawings-seed{}.png", options.seed));
    match mode {
        "eval" => {
            load(&mut network, &checkpoint, options, false)?;
            evaluate(&mut network, &splits.validation, options.limit, "validation")?;
            return evaluate(&mut network, &splits.test, options.limit, "test");
        }
        "draw" => {
            load(&mut network, &checkpoint, options, false)?;
            return draw(&mut network, options, &sheet);
        }
        _ => {}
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
        "updates={total} start={done} stop={last} batch={batch} peak_lr={} warmup_percent={} weight_decay={} seed={} \
         precision=fp16",
        options.rate, options.warmup_percent, options.weight_decay, options.seed
    );
    let train = &splits.train;
    let count = train.len() as f64;
    let mut epochs = Epochs { order: (0..train.len()).collect(), seed: options.seed, epoch: None };
    let targets = (network.orders[0].rows() - 1) as f64;
    let start = Instant::now();
    let mut seen = 0usize;
    // Chunks worked out again at a smaller loss scale since the last line of the log.
    let mut retries = 0usize;
    while done < last {
        let examples: Vec<usize> =
            (done * batch as u64..(done + 1) * batch as u64).map(|index| epochs.example(index)).collect();
        let images: Vec<&[u8]> = examples.iter().map(|&example| train.image(example)).collect();
        let labels: Vec<u32> = examples.iter().map(|&example| train.labels[example]).collect();
        let update = network.gradient(&images, &labels)?;
        if !update.finite {
            return Err(format!("the gradient of update {} is not finite", done + 1).into());
        }
        retries += update.retries;
        let step_rate = rate(options.rate, total, options.warmup_percent, done + 1);
        network.adamw(step_rate, batch, options.weight_decay)?;
        done += 1;
        seen += batch;
        if done == 1 || done % options.log_every == 0 || done == last {
            let sums = update.sums;
            let (recognizing, drawing) = (batch.div_ceil(2) as f64, (batch / 2) as f64);
            let elapsed = start.elapsed().as_secs_f64();
            println!(
                "step={done} epoch={:.3} L_text={} L_img={} digit_ce={} image_ce={} prior_digit_ce={} given_image_ce={} \
                 grad_norm={} lr={step_rate} loss_scale={} retries={retries} seconds={elapsed:.1} images_per_second={:.1}",
                (done as f64 * batch as f64) / count,
                (sums[0] + sums[2]) / batch as f64,
                (sums[1] + sums[3]) / batch as f64,
                sums[0] / recognizing,
                sums[1] / recognizing / targets,
                sums[2] / drawing,
                sums[3] / drawing / targets,
                update.norm,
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
        evaluate(&mut network, &splits.validation, options.limit, "validation")?;
        evaluate(&mut network, &splits.test, options.limit, "test")?;
        draw(&mut network, options, &sheet)?;
    }
    Ok(())
}

fn main() {
    let arguments: Vec<String> = std::env::args().collect();
    let result = match arguments.get(1).map(String::as_str) {
        Some(mode @ ("train" | "eval" | "draw")) => parse(&arguments[2..]).and_then(|options| run(mode, &options)),
        _ => Err("usage: capri-milli-mnist train | eval | draw [options]".into()),
    };
    if let Err(error) = result {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}
