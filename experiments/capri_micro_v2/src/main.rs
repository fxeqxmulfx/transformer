//! Capri-Micro v2 on division modulo 97: mask 643 with SiLU, every weight and product in FP32,
//! AdamW at a constant rate. See `README.md`.
#![forbid(unsafe_code)]

mod data;
mod engine;
mod gpu;
mod model;

use data::{HALF, Sampler, Split};
use engine::{AdamW, Engine};
use kernite_cuda::Cuda;
use model::Shape;
use std::io::Write;
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// What a run did: the first epoch at which both halves are answered, and how it held after.
struct Summary {
    first_full: Option<usize>,
    /// Epochs after `first_full` at which some equation was missed.
    lapses: usize,
    /// The last epoch with a miss, 0 if there was none after the start.
    last_miss: usize,
    final_train: usize,
    final_heldout: usize,
}

const CURVE: &str = "width,depth,hidden,seed,lr,wd,eps,epoch,train_correct,train_loss,heldout_correct,heldout_loss";
const SUMMARY: &str =
    "width,depth,hidden,seed,lr,wd,eps,epochs,first_full,lapses_after,last_miss,final_train,final_heldout,seconds";

/// Train `seed` for `epochs` epochs of ten updates at a constant `adamw.rate`, scoring both halves
/// after each epoch, and append each epoch's row to `curve`.
fn run(
    cuda: &Cuda,
    shape: Shape,
    seed: u32,
    adamw: AdamW,
    epochs: usize,
    curve: &mut impl Write,
) -> Result<Summary> {
    let split = Split::new(seed);
    let mut engine = Engine::new(cuda, shape, &data::initial(seed, shape.width, shape.depth, shape.hidden))?;
    let mut sampler = Sampler::new(seed, split.train.len());
    let updates = split.train.len().div_ceil(data::BATCH);
    let mut summary = Summary { first_full: None, lapses: 0, last_miss: 0, final_train: 0, final_heldout: 0 };
    let Shape { width, depth, hidden } = shape;
    for epoch in 1..=epochs {
        for _ in 0..updates {
            let batch: Vec<_> = sampler.next().iter().map(|&i| split.train[i]).collect();
            engine.forward(&batch)?;
            engine.backward(batch.len())?;
            engine.update(adamw)?;
        }
        let (train, train_loss) = engine.score(&split.train)?;
        let (heldout, heldout_loss) = engine.score(&split.heldout)?;
        writeln!(
            curve,
            "{width},{depth},{hidden},{seed},{},{},{},{epoch},{train},{train_loss:.6e},{heldout},{heldout_loss:.6e}",
            adamw.rate, adamw.decay, adamw.epsilon
        )?;
        let full = train == HALF && heldout == HALF;
        if full {
            summary.first_full.get_or_insert(epoch);
        } else {
            summary.last_miss = epoch;
            if summary.first_full.is_some() {
                summary.lapses += 1;
            }
        }
        (summary.final_train, summary.final_heldout) = (train, heldout);
        if !train_loss.is_finite() {
            break;
        }
    }
    Ok(summary)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [cmd, width, depth, hidden, out, seeds, epochs, trials @ ..] = &args[..] else {
        return Err("usage: train WIDTH DEPTH HIDDEN OUT SEEDS EPOCHS LR:WD[:EPS]...".into());
    };
    if cmd != "train" || trials.is_empty() {
        return Err("usage: train WIDTH DEPTH HIDDEN OUT SEEDS EPOCHS LR:WD[:EPS]...".into());
    }
    let shape = Shape { width: width.parse()?, depth: depth.parse()?, hidden: hidden.parse()? };
    let epochs: usize = epochs.parse()?;
    let seeds: Vec<u32> = seeds.split(',').map(str::parse).collect::<std::result::Result<_, _>>()?;
    let out = std::path::Path::new(out);
    std::fs::create_dir_all(out)?;
    let name = format!("w{}-d{}-h{}", shape.width, shape.depth, shape.hidden);
    let open = |file: String, header: &str| -> Result<std::fs::File> {
        let path = out.join(file);
        let fresh = !path.exists();
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
        if fresh {
            writeln!(f, "{header}")?;
        }
        Ok(f)
    };
    let mut curve = std::io::BufWriter::new(open(format!("{name}-curves.csv"), CURVE)?);
    let mut summary = open(format!("{name}-summary.csv"), SUMMARY)?;
    let cuda = Cuda::new()?;
    println!("Capri-Micro v2 {name}, {} weights, on {}", shape.parameters(), cuda.name());
    for trial in trials {
        let fields: Vec<&str> = trial.split(':').collect();
        let (rate, decay, epsilon) = match fields[..] {
            [rate, decay] => (rate, decay, "1e-8"),
            [rate, decay, epsilon] => (rate, decay, epsilon),
            _ => return Err("a trial is LR:WD or LR:WD:EPS".into()),
        };
        let adamw =
            AdamW { rate: rate.parse()?, decay: decay.parse()?, beta1: 0.9, beta2: 0.98, epsilon: epsilon.parse()? };
        for &seed in &seeds {
            let start = Instant::now();
            let s = run(&cuda, shape, seed, adamw, epochs, &mut curve)?;
            curve.flush()?;
            let seconds = start.elapsed().as_secs_f64();
            let first = s.first_full.map_or("".into(), |e| e.to_string());
            writeln!(
                summary,
                "{},{},{},{seed},{rate},{decay},{epsilon},{epochs},{first},{},{},{},{},{seconds:.1}",
                shape.width, shape.depth, shape.hidden, s.lapses, s.last_miss, s.final_train, s.final_heldout
            )?;
            println!(
                "lr {rate} wd {decay} eps {epsilon} seed {seed}: first full {first:>4}, lapses after {:>4}, last miss {:>4}, \
                 final {}/{} train, {}/{} held out, {seconds:.1}s",
                s.lapses, s.last_miss, s.final_train, HALF, s.final_heldout, HALF
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The GPU's logits match the binary64 reference to FP32 accuracy, and its gradient matches
    /// central differences of the binary64 loss in the table and in each matrix.
    #[test]
    #[ignore = "requires NVIDIA CUDA"]
    fn gpu_matches_the_binary64_reference() -> Result<()> {
        for shape in [Shape { width: 16, depth: 4, hidden: 16 }, Shape { width: 24, depth: 2, hidden: 32 }] {
            let weights = data::initial(11, shape.width, shape.depth, shape.hidden);
            let mut engine = Engine::new(&Cuda::new()?, shape, &weights)?;
            let rows = [[7, 7, 1], [0, 9, 0], [6, 3, 2], [96, 95, 50], [5, 1, 5]];
            engine.forward(&rows)?;
            let w: Vec<f64> = weights.iter().map(|&x| f64::from(x)).collect();
            let expected = rows.iter().flat_map(|&[a, b, _]| model::logits(&w, shape, a, b));
            for (actual, expected) in engine.read_logits(rows.len())?.into_iter().zip(expected) {
                let error = (f64::from(actual) - expected).abs();
                assert!(error < 1e-4 * expected.abs().max(1.0), "{shape:?}: {actual} versus {expected}");
            }
            engine.backward(rows.len())?;
            let grad = engine.gradient()?;
            let mut groups = vec![0..data::P * shape.width];
            for l in 0..shape.depth {
                groups.push(shape.up(l)..shape.down(l));
                groups.push(shape.down(l)..shape.down(l) + shape.width * shape.hidden);
            }
            for group in groups {
                let (mut plus, mut minus, mut analytic) = (w.clone(), w.clone(), 0.0);
                let h = 1e-6;
                for i in group.clone() {
                    let direction = (((i * 17 + 5) % 23) as f64 - 11.0) / 11.0;
                    plus[i] += h * direction;
                    minus[i] -= h * direction;
                    analytic += f64::from(grad[i]) * direction;
                }
                let numerical = (model::loss(&plus, shape, &rows) - model::loss(&minus, shape, &rows)) / (2.0 * h);
                assert!(
                    (analytic - numerical).abs() < 1e-3 * numerical.abs().max(1.0),
                    "{shape:?}, weights {group:?}: GPU {analytic}, binary64 {numerical}"
                );
            }
        }
        Ok(())
    }

    /// One update of AdamW moves each weight by the rate, less the decay, in the direction against
    /// its gradient's sign, to FP32 accuracy: at the first step `m̂ = g` and `√v̂ = |g|`.
    #[test]
    #[ignore = "requires NVIDIA CUDA"]
    fn first_update_is_a_signed_step() -> Result<()> {
        let shape = Shape { width: 16, depth: 1, hidden: 16 };
        let weights = data::initial(17, 16, 1, 16);
        let mut engine = Engine::new(&Cuda::new()?, shape, &weights)?;
        engine.forward(&Split::new(17).train[..512])?;
        engine.backward(512)?;
        let grad = engine.gradient()?;
        let adamw = AdamW { rate: 0.01, decay: 0.1, beta1: 0.9, beta2: 0.98, epsilon: 1e-8 };
        engine.update(adamw)?;
        for ((&before, &after), &g) in weights.iter().zip(&engine.weights()?).zip(&grad) {
            let expected = f64::from(before) * (1.0 - 0.001) - 0.01 * f64::from(g) / (f64::from(g).abs() + 1e-8);
            assert!((f64::from(after) - expected).abs() < 1e-6, "{before} → {after}, expected {expected}");
        }
        Ok(())
    }
}
