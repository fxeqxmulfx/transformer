//! Binary64 replays of W16/D4/FFN16 division trajectories: the seeded minibatch AdamW run of
//! `src/Transformer/Rotate90/CapriMicro/DivisionAdamW.lean`, the seed-17 run it first named, and
//! full-batch gradient descent, with the three endpoint quantities they bound. See `README.md`.

mod certify;
mod data;
mod jacobian;
mod model;
mod radius;
mod search;
mod spectral;
mod tight;

use data::{Row, Sampler};
use model::{SHAPE, VOCAB};
use spectral::{C, COLS, Mat, ROWS};
use std::io::Write;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// The seed of the GPU result at epoch 152, of the gradient-descent runs and of `excess` by default.
const SEED: u32 = 17;

fn threads() -> usize {
    std::env::var("THREADS").ok().and_then(|t| t.parse().ok()).unwrap_or(16)
}

/// AdamW's `ε`, `10⁻⁸` as in `divisionAdamWSeed11Step`; `EPS` overrides it to compare other runs.
fn adam_eps() -> f64 {
    std::env::var("EPS").ok().and_then(|e| e.parse().ok()).unwrap_or(1e-8)
}

/// The rate of `divisionAdamWSeed11Rate` at the one-based update `step`, which the tests compare with
/// the `anneal:40,400,0.02,0.03` trial.
#[cfg(test)]
fn adamw_rate(step: usize) -> f64 {
    if step <= 40 {
        step as f64 / 2000.0
    } else {
        (1.0 + (std::f64::consts::PI * (step - 40) as f64 / 3960.0).cos()) / 100.0
    }
}

fn triples(rows: &[Row]) -> Vec<(usize, usize, usize)> {
    rows.iter().map(|&[a, b, y]| (a, b, y)).collect()
}

/// What the endpoint statements bound, at one set of weights.
struct Metrics {
    train_correct: usize,
    heldout_correct: usize,
    heldout_margin: f64,
    code_error: f64,
    feature: Mat,
}

fn softmax(z: &[f64]) -> Vec<f64> {
    let m = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = z.iter().map(|v| (v - m).exp()).collect();
    let s: f64 = e.iter().sum();
    e.iter().map(|v| v / s).collect()
}

fn gap(z: &[f64], y: usize) -> f64 {
    z[y] - (0..VOCAB).filter(|&q| q != y).map(|q| z[q]).fold(f64::NEG_INFINITY, f64::max)
}

fn measure(w: &[f64], train: &[Row], heldout: &[Row]) -> Metrics {
    let chi = spectral::character();
    let r = model::rows(SHAPE, w);
    let mut feature = vec![C::ZERO; ROWS * COLS];
    let mut logits = vec![vec![]; ROWS * COLS];
    for a in 0..VOCAB {
        for b in 1..VOCAB {
            let z = model::logits(SHAPE, w, &r, a, b);
            let p = softmax(&z);
            feature[a * COLS + b - 1] = (0..VOCAB).fold(C::ZERO, |acc, q| acc + chi[q].scale(p[q]));
            logits[a * COLS + b - 1] = z;
        }
    }
    let mut m =
        Metrics { train_correct: 0, heldout_correct: 0, heldout_margin: f64::INFINITY, code_error: 0.0, feature };
    for &[a, b, y] in train {
        let k = a * COLS + b - 1;
        m.code_error += (m.feature[k] - chi[y]).norm2();
        if gap(&logits[k], y) > 0.0 {
            m.train_correct += 1;
        }
    }
    for &[a, b, y] in heldout {
        let g = gap(&logits[a * COLS + b - 1], y);
        m.heldout_margin = m.heldout_margin.min(g);
        if g > 0.0 {
            m.heldout_correct += 1;
        }
    }
    m
}

fn observed(train: &[Row]) -> Vec<bool> {
    let mut o = vec![false; ROWS * COLS];
    for &[a, b, _] in train {
        o[a * COLS + b - 1] = true;
    }
    o
}

fn save(path: &str, w: &[f64]) -> Result<()> {
    let text: String = w.iter().map(|x| format!("{:016x}\n", x.to_bits())).collect();
    Ok(std::fs::write(path, text)?)
}

fn load(path: &str) -> Result<Vec<f64>> {
    let text = std::fs::read_to_string(path)?;
    let w: Vec<f64> = text
        .lines()
        .map(|l| u64::from_str_radix(l.trim(), 16).map(f64::from_bits))
        .collect::<std::result::Result<_, _>>()?;
    if w.len() != SHAPE.len() {
        return Err(format!("expected {} weights, found {}", SHAPE.len(), w.len()).into());
    }
    Ok(w)
}

const HEADER: &str = "loss,train_correct,heldout_correct,heldout_margin,code_error,nuclear";

fn report(log: &mut impl Write, prefix: String, loss: f64, w: &[f64], train: &[Row], heldout: &[Row]) -> Result<()> {
    let m = measure(w, train, heldout);
    let nuclear = spectral::nuclear(&m.feature);
    let line = format!(
        "{prefix},{loss:.6},{},{},{:.6},{:.6},{:.6}",
        m.train_correct, m.heldout_correct, m.heldout_margin, m.code_error, nuclear
    );
    println!("{line}");
    writeln!(log, "{line}")?;
    Ok(())
}

/// Seeded minibatch AdamW for `10 · EPOCHS` updates of the `anneal` trial; save each epoch from 140
/// on. Seed 11 with `anneal:40,400,0.02,0.03` is `divisionAdamWSeed11Run`.
fn adamw(out: &str, seed: u32, trial: &search::Trial) -> Result<()> {
    let (train, heldout) = data::split(seed);
    let rows = triples(&train);
    let mut sampler = Sampler::new(seed, train.len());
    let mut w = start(seed);
    let (mut m, mut v) = (vec![0.0; w.len()], vec![0.0; w.len()]);
    let (b1, b2, eps, decay) = (0.9f64, 0.98f64, adam_eps(), trial.wd);
    // `STORE=f32` keeps the weights and both moments in binary32, as the GPU trainer does.
    let store32 = std::env::var("STORE").as_deref() == Ok("f32");
    std::fs::create_dir_all(out)?;
    let mut log = std::fs::File::create(format!("{out}/log.csv"))?;
    writeln!(log, "epoch,{HEADER}")?;
    let mut epoch_loss = 0.0;
    for step in 1..=10 * trial.epochs {
        let batch: Vec<_> = sampler.next().iter().map(|&i| rows[i]).collect();
        let (loss, g) = model::gradient(&w, &batch, threads(), bf16_forward());
        epoch_loss += loss * batch.len() as f64;
        let rate = trial.rate(step);
        let (f1, f2) = (1.0 - b1.powi(step as i32), 1.0 - b2.powi(step as i32));
        for k in 0..w.len() {
            m[k] = b1 * m[k] + (1.0 - b1) * g[k];
            v[k] = b2 * v[k] + (1.0 - b2) * g[k] * g[k];
            w[k] = (1.0 - rate * decay) * w[k] - rate * (m[k] / f1) / ((v[k] / f2).sqrt() + eps);
            if store32 {
                (w[k], m[k], v[k]) = (w[k] as f32 as f64, m[k] as f32 as f64, v[k] as f32 as f64);
            }
        }
        if step % 10 == 0 {
            let epoch = step / 10;
            report(&mut log, epoch.to_string(), epoch_loss / train.len() as f64, &w, &train, &heldout)?;
            epoch_loss = 0.0;
            if epoch >= 140 {
                save(&format!("{out}/epoch-{epoch:03}.txt"), &w)?;
            }
        }
    }
    Ok(())
}

/// Two runs of a seed and trial, the second with every weight moved by `±delta` in turn; print the
/// largest coordinate distance of the weights every `every` updates.
fn growth(seed: u32, trial: &search::Trial, delta: f64, every: usize) -> Result<()> {
    let (train, _) = data::split(seed);
    let rows = triples(&train);
    let mut sampler = Sampler::new(seed, train.len());
    let first = data::initial(seed);
    let second: Vec<f64> =
        first.iter().enumerate().map(|(k, x)| if k % 2 == 0 { x + delta } else { x - delta }).collect();
    let mut runs = [
        (first.clone(), vec![0.0; first.len()], vec![0.0; first.len()]),
        (second, vec![0.0; first.len()], vec![0.0; first.len()]),
    ];
    let (b1, b2, eps, decay) = (0.9f64, 0.98f64, adam_eps(), trial.wd);
    println!("update,distance,log2_growth");
    for step in 1..=10 * trial.epochs {
        let batch: Vec<_> = sampler.next().iter().map(|&i| rows[i]).collect();
        let rate = trial.rate(step);
        let (f1, f2) = (1.0 - b1.powi(step as i32), 1.0 - b2.powi(step as i32));
        for (w, m, v) in runs.iter_mut() {
            let (_, g) = model::gradient(w, &batch, threads(), false);
            for k in 0..w.len() {
                m[k] = b1 * m[k] + (1.0 - b1) * g[k];
                v[k] = b2 * v[k] + (1.0 - b2) * g[k] * g[k];
                w[k] = (1.0 - rate * decay) * w[k] - rate * (m[k] / f1) / ((v[k] / f2).sqrt() + eps);
            }
        }
        if step % every == 0 {
            let d = runs[0].0.iter().zip(&runs[1].0).fold(0f64, |a, (x, y)| a.max((x - y).abs()));
            println!("{step},{d:.3e},{:.2}", (d / delta).log2());
        }
    }
    Ok(())
}

/// The first-order growth of the provable radius of `radius.rs` along a seed's AdamW run:
/// bits per update every `every` updates, and the total at `until`.
fn radius_growth(seed: u32, trial: &search::Trial, every: usize, until: usize) -> Result<()> {
    let (train, _) = data::split(seed);
    let rows = triples(&train);
    let mut sampler = Sampler::new(seed, train.len());
    let mut w = start(seed);
    let (mut m, mut v) = (vec![0.0; w.len()], vec![0.0; w.len()]);
    let (b1, b2, eps, decay) = (0.9f64, 0.98f64, adam_eps(), trial.wd);
    let n = radius::groups();
    let (mut rw, mut rm, mut rs) = (vec![1.0; n], vec![0.0; n], vec![0.0; n]);
    // `TIGHT` lists updates at which to compare the bound with the per-row floor of `tight.rs`.
    let exact = std::env::var("JACOBIAN").is_ok();
    // `EXPORT=t:rows:path` writes the bound's data of the first rows of update `t` (`jacobian::export`)
    // and stops.
    let export_at: Option<(usize, usize, String)> = std::env::var("EXPORT").ok().map(|s| {
        let mut it = s.splitn(3, ':');
        let mut next = || it.next().expect("EXPORT=t:rows:path").to_string();
        (next().parse().expect("update"), next().parse().expect("rows"), next())
    });
    let tight_at: Vec<usize> =
        std::env::var("TIGHT").map(|s| s.split(',').filter_map(|v| v.parse().ok()).collect()).unwrap_or_default();
    let mut total = 0.0;
    println!("update,rate,log2_growth,total,least_denominator,forward,log2_gradient_radius");
    for step in 1..=until {
        let batch: Vec<_> = sampler.next().iter().map(|&i| rows[i]).collect();
        let (bound, forward) = radius::gradient_radii(&w, &rw, &batch);
        // `JACOBIAN` replaces the products of norms by the exact per-row block Jacobians; the
        // `forward` column stays the products of norms' amplification.
        let bound = if exact { jacobian::gradient_radii(&w, &rw, &batch) } else { bound };
        if let Some((t, count, path)) = &export_at
            && step == *t
        {
            if std::env::var("CERTIFIED_EXPORT").is_ok() {
                jacobian::export_certified(&w, &rw, &batch, *count, path)?;
            } else {
                jacobian::export(&w, &rw, &batch, *count, path)?;
            }
            return Ok(());
        }
        if std::env::var("SCALES").is_ok() && step % every == 0 {
            for (l, (t, tau, up, down, x)) in radius::scales(&w, &batch).into_iter().enumerate() {
                eprintln!(
                    "{step} layer {l}: max 1/t={t:.1} max 1/tau={tau:.1} op up={up:.2} op down={down:.2} max x={x:.2}"
                );
            }
        }
        let w0 = w.clone();
        let (_, g) = model::gradient(&w, &batch, threads(), false);
        let rate = trial.rate(step);
        let (f1, f2) = (1.0 - b1.powi(step as i32), 1.0 - b2.powi(step as i32));
        for k in 0..w.len() {
            m[k] = b1 * m[k] + (1.0 - b1) * g[k];
            v[k] = b2 * v[k] + (1.0 - b2) * g[k] * g[k];
            w[k] = (1.0 - rate * decay) * w[k] - rate * (m[k] / f1) / ((v[k] / f2).sqrt() + eps);
        }
        let (mut least, mut dir) = (vec![f64::MAX; n], vec![0f64; n]);
        for k in 0..w.len() {
            let den = (v[k] / f2).sqrt() + eps;
            let b = radius::group(k);
            least[b] = least[b].min(den);
            dir[b] = dir[b].max((m[k] / f1).abs() / den);
        }
        let probe = tight_at.contains(&step).then(|| {
            // The one-update growth of the radii from gradient radii `gr`, with the moments' radii
            // at the steady state of a growth `γ` per update, solved for `γ`.
            let factor = |gamma: f64, k: usize| {
                (1.0 - b1) / (1.0 - b1 / gamma) / f1
                    + dir[k] * ((1.0 - b2) / (1.0 - b2 / (gamma * gamma))).sqrt() / f2.sqrt()
            };
            let top = rw.iter().cloned().fold(0f64, f64::max);
            let size = batch.len() as f64;
            let one = |gr: &[f64]| -> (f64, usize) {
                let (mut gamma, mut arg) = (f64::INFINITY, 0);
                for _ in 0..30 {
                    let next: Vec<f64> = (0..n)
                        .map(|k| (1.0 - rate * decay) * rw[k] + rate * factor(gamma, k) * gr[k] / size / least[k])
                        .collect();
                    arg = (0..n).fold(0, |i, j| if next[j] > next[i] { j } else { i });
                    gamma = (next[arg] / top).max(1.0);
                }
                (gamma.log2(), arg)
            };
            let (t, asymmetry) = tight::blocks(&w0, &batch, 1e-6);
            let rows_bound: Vec<f64> = (0..n).map(|k| (0..n).map(|k2| t[k][k2] * rw[k2]).sum()).collect();
            let low: Vec<f64> = bound.iter().zip(&rows_bound).map(|(a, c)| a.min(*c)).collect();
            // The Perron root of the linear radius map of the per-row bound, solved the same way.
            let mut gamma = f64::INFINITY;
            for _ in 0..20 {
                let mut x = rw.clone();
                let mut root = 1.0;
                for _ in 0..200 {
                    let y: Vec<f64> = (0..n)
                        .map(|k| {
                            (1.0 - rate * decay) * x[k]
                                + rate * factor(gamma, k) / size / least[k]
                                    * (0..n).map(|k2| t[k][k2] * x[k2]).sum::<f64>()
                        })
                        .collect();
                    root = y.iter().cloned().fold(0f64, f64::max) / x.iter().cloned().fold(0f64, f64::max);
                    let s = y.iter().cloned().fold(0f64, f64::max);
                    x = y.iter().map(|v| v / s).collect();
                }
                gamma = root.max(1.0);
            }
            let name = |k: usize| {
                if k < VOCAB {
                    format!("row {k}")
                } else {
                    format!("{} {}", if (k - VOCAB).is_multiple_of(2) { "up" } else { "down" }, (k - VOCAB) / 2)
                }
            };
            let (cur, rows_one, low_one) = (one(&bound), one(&rows_bound), one(&low));
            format!(
                "{:.2},{:.2},{:.2},{:.2},{},{},{:.1e}",
                cur.0,
                rows_one.0,
                low_one.0,
                gamma.log2(),
                name(cur.1),
                name(rows_one.1),
                asymmetry
            )
        });
        let before = rw.iter().cloned().fold(0f64, f64::max);
        for b in 0..n {
            let gb = bound[b] / batch.len() as f64;
            rm[b] = b1 * rm[b] + (1.0 - b1) * gb;
            rs[b] = (b2 * rs[b] * rs[b] + (1.0 - b2) * gb * gb).sqrt();
            rw[b] = (1.0 - rate * decay) * rw[b] + rate * (rm[b] / f1 + dir[b] * rs[b] / f2.sqrt()) / least[b];
        }
        let after = rw.iter().cloned().fold(0f64, f64::max);
        if std::env::var("BINDING").is_ok() && step % every == 0 {
            let top = (0..n).fold(0, |i, j| if rw[j] > rw[i] { j } else { i });
            let name = if top < VOCAB {
                format!("row {top}")
            } else {
                format!("{} {}", if (top - VOCAB).is_multiple_of(2) { "up" } else { "down" }, (top - VOCAB) / 2)
            };
            eprintln!(
                "{step} binding={name} denominator={:.2e} gradient_radius=2^{:.1} least_overall={:.2e}",
                least[top],
                (bound[top] / batch.len() as f64).log2(),
                least.iter().cloned().fold(f64::MAX, f64::min)
            );
        }
        rw.iter_mut().chain(&mut rm).chain(&mut rs).for_each(|x| *x /= after);
        let growth = (after / before).log2();
        total += growth;
        if let Some(line) = probe {
            println!("tight,{step},{growth:.2},{line}");
        }
        if step % every == 0 || step == until {
            let low = least.iter().cloned().fold(f64::MAX, f64::min);
            let radius = bound.iter().fold(0f64, |a, &b| a.max(b)) / batch.len() as f64;
            println!("{step},{rate:.5},{growth:.2},{total:.1},{low:.2e},{forward:.1},{:.2}", radius.log2());
        }
    }
    println!("total bits={total:.1} per update={:.2}", total / until as f64);
    if exact {
        let c: Vec<f64> = jacobian::COUNT.iter().map(|c| c.load(std::sync::atomic::Ordering::Relaxed) as f64).collect();
        println!("multiply-adds per row: products={:.3e} norm bounds={:.3e}", c[1] / c[0], c[2] / c[0]);
    }
    Ok(())
}

/// Full-batch gradient descent from the seed-17 draw: constant-rate steps on the mean loss of the
/// observed half plus decay, as `DivisionNuclearGap.lean` stated it until 2026-12-02.
fn gd(out: &str, eta: f64, decay: f64, steps: usize, every: usize) -> Result<()> {
    let (train, heldout) = data::split(SEED);
    let rows = triples(&train);
    let mut w = start(SEED);
    std::fs::create_dir_all(out)?;
    let mut log = std::fs::File::create(format!("{out}/log.csv"))?;
    writeln!(log, "step,{HEADER}")?;
    for step in 1..=steps {
        let (loss, g) = model::gradient(&w, &rows, threads(), false);
        for k in 0..w.len() {
            w[k] -= eta * (g[k] + decay * w[k]);
        }
        if !loss.is_finite() {
            return Err(format!("loss diverged at step {step}").into());
        }
        if step % every == 0 {
            report(&mut log, step.to_string(), loss, &w, &train, &heldout)?;
            save(&format!("{out}/weights.txt"), &w)?;
        }
    }
    Ok(())
}

/// Bound the nuclear-norm excess of each checkpoint's feature table.
fn excess(paths: &[String], iterations: usize, rho: f64) -> Result<()> {
    // `SPLIT=SEED` scores weights trained on another seed's split.
    let seed = std::env::var("SPLIT").ok().and_then(|s| s.parse().ok()).unwrap_or(SEED);
    let (train, heldout) = data::split(seed);
    let o = observed(&train);
    let results: Vec<Result<String>> = std::thread::scope(|s| {
        let handles: Vec<_> = paths
            .iter()
            .map(|path| {
                let (train, heldout, o) = (&train, &heldout, &o);
                s.spawn(move || -> Result<String> {
                    let w = load(path)?;
                    let m = measure(&w, train, heldout);
                    let e = spectral::excess(&m.feature, o, iterations, rho);
                    Ok(format!(
                        "{path},{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.9}",
                        m.train_correct,
                        m.heldout_correct,
                        m.heldout_margin,
                        m.code_error,
                        e.nuclear,
                        e.upper,
                        e.lower,
                        e.nuclear - e.lower,
                        spectral::operator(&e.certificate)
                    ))
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    println!(
        "checkpoint,train_correct,heldout_correct,heldout_margin,code_error,nuclear,completion_upper,completion_lower,excess_bound,certificate_operator_norm"
    );
    for r in results {
        println!("{}", r?);
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |i: usize| args.get(i).ok_or("missing argument");
    match args.first().map(String::as_str) {
        Some("adamw") => {
            let seed = arg(2)?.parse()?;
            let trial = search::Trial::parse(arg(3)?)?;
            adamw(arg(1)?, seed, &trial)
        }
        Some("growth") => {
            let trial = search::Trial::parse(arg(2)?)?;
            growth(arg(1)?.parse()?, &trial, arg(3)?.parse()?, arg(4)?.parse()?)
        }
        Some("radius") => {
            let trial = search::Trial::parse(arg(2)?)?;
            radius_growth(arg(1)?.parse()?, &trial, arg(3)?.parse()?, arg(4)?.parse()?)
        }
        Some("gd") => gd(arg(1)?, arg(2)?.parse()?, arg(3)?.parse()?, arg(4)?.parse()?, arg(5)?.parse()?),
        Some("excess") => {
            let iterations = arg(1)?.parse()?;
            let rho = arg(2)?.parse()?;
            excess(&args[3..], iterations, rho)
        }
        Some("search") => {
            let seeds: Vec<u32> = arg(2)?.split(',').map(str::parse).collect::<std::result::Result<_, _>>()?;
            let trials: Vec<search::Trial> = args[3..].iter().map(|t| search::Trial::parse(t)).collect::<Result<_>>()?;
            let workers = std::env::var("WORKERS").ok().and_then(|t| t.parse().ok()).unwrap_or(20);
            search::search(arg(1)?, &seeds, &trials, workers)
        }
        _ => Err("usage: adamw OUT SEED TRIAL | growth SEED TRIAL DELTA EVERY | radius SEED TRIAL EVERY UNTIL | gd OUT ETA DECAY STEPS EVERY | excess ITERATIONS RHO WEIGHTS... | search TABLE SEEDS TRIAL...".into()),
    }
}

/// The draw of `seed`. `START=f32` rounds it to binary32, as the GPU trainer stores it;
/// `START=jitter:K` multiplies entry `K` by `1 + 2^-40`.
fn start(seed: u32) -> Vec<f64> {
    let mut w = data::initial(seed);
    match std::env::var("START").as_deref() {
        Ok("f32") => w.iter_mut().for_each(|x| *x = *x as f32 as f64),
        Ok(other) if other.starts_with("jitter:") => {
            let k: usize = other["jitter:".len()..].parse().expect("an entry");
            w[k] *= 1.0 + 2f64.powi(-40);
        }
        _ => {}
    }
    w
}

/// `FORWARD=bf16` rounds every factor of a matrix product to bfloat16 in the training passes,
/// as the GPU trainer does by default. Measurements always use the exact forward pass.
fn bf16_forward() -> bool {
    std::env::var("FORWARD").as_deref() == Ok("bf16")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_and_sampler_cover_the_table() {
        let (train, heldout) = data::split(SEED);
        assert_eq!((train.len(), heldout.len()), (4656, 4656));
        let o = observed(&train);
        assert_eq!(o.iter().filter(|&&x| x).count(), 4656);
        let mut sampler = Sampler::new(SEED, train.len());
        let sizes: Vec<usize> = (0..10).map(|_| sampler.next().len()).collect();
        assert_eq!(sizes, [512, 512, 512, 512, 512, 512, 512, 512, 512, 48]);
    }

    #[test]
    fn rate_matches_the_lean_schedule() {
        assert_eq!(adamw_rate(40), 0.02);
        assert!(adamw_rate(4000).abs() < 1e-15);
        assert!((adamw_rate(2020) - 0.01).abs() < 1e-15);
    }

    #[test]
    fn gradient_matches_central_differences() {
        let w = data::initial(SEED);
        let batch = [(5, 3, model::label(5, 3)), (0, 7, 0), (4, 4, 1)];
        let (_, g) = model::gradient(&w, &batch, 2, false);
        let h = 1e-6;
        for k in (0..w.len()).step_by(37) {
            let (mut wp, mut wm) = (w.clone(), w.clone());
            wp[k] += h;
            wm[k] -= h;
            let fd = (model::gradient(&wp, &batch, 1, false).0 - model::gradient(&wm, &batch, 1, false).0) / (2.0 * h);
            assert!((fd - g[k]).abs() < 1e-6 * (1.0 + fd.abs()), "coordinate {k}: {fd} vs {}", g[k]);
        }
    }

    #[test]
    fn bfloat16_rounds_to_nearest_even() {
        assert_eq!(model::bf16(1.0), 1.0);
        assert_eq!(model::bf16(1.0 + 2f64.powi(-8)), 1.0);
        assert_eq!(model::bf16(1.0 + 2f64.powi(-9)), 1.0);
        assert_eq!(model::bf16(1.0 + 3.0 * 2f64.powi(-8)), 1.0 + 2f64.powi(-6));
        assert_eq!(model::bf16(-0.3), -0.30078125);
    }
}
