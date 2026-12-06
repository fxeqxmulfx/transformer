//! Fit W16/D4/FFN16 mask-675 capri-norm weights to the whole division table modulo 97 and
//! report the smallest decision margin. See `README.md`.

mod export;
mod model;
mod sum7;

use model::{Shape, VOCAB};
use std::io::Write;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub mod random {
    /// SplitMix64.
    pub fn next(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn unit(state: &mut u64) -> f64 {
        ((next(state) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    /// A standard normal draw by Box–Muller.
    pub fn normal(state: &mut u64) -> f64 {
        let (u, v) = (unit(state), unit(state));
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

const SHAPE: Shape = Shape { vocab: VOCAB, width: 16, hidden: 16, depth: 4 };

fn initial(shape: Shape, seed: u64) -> Vec<f64> {
    let mut state = seed;
    let mut w = vec![0.0; shape.len()];
    for (k, v) in w.iter_mut().enumerate() {
        let scale = if k < shape.vocab * shape.width { 1.0 } else { 1.0 / (shape.width as f64).sqrt() };
        *v = scale * random::normal(&mut state);
    }
    w
}

/// Operand tokens and their supervised output class.
type Example = (usize, usize, usize);

/// Mean loss and gradient over `pairs`, split across threads.
fn gradient(shape: Shape, w: &[f64], pairs: &[Example], threads: usize) -> (f64, Vec<f64>) {
    let r = model::rows(shape, w);
    let chunk = pairs.len().div_ceil(threads);
    let parts: Vec<(f64, Vec<f64>, Vec<f64>)> = std::thread::scope(|s| {
        let handles: Vec<_> = pairs
            .chunks(chunk)
            .map(|part| {
                let r = &r;
                s.spawn(move || {
                    let (mut gw, mut gr) = (vec![0.0; w.len()], vec![0.0; r.len()]);
                    let loss = part.iter().map(|&ex| model::backward(shape, w, r, ex, &mut gw, &mut gr)).sum();
                    (loss, gw, gr)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let (mut loss, mut gw, mut gr) = (0.0, vec![0.0; w.len()], vec![0.0; r.len()]);
    for (l, pw, pr) in parts {
        loss += l;
        gw.iter_mut().zip(pw).for_each(|(a, b)| *a += b);
        gr.iter_mut().zip(pr).for_each(|(a, b)| *a += b);
    }
    model::rows_back(shape, w, &gr, &mut gw);
    let n = pairs.len() as f64;
    gw.iter_mut().for_each(|g| *g /= n);
    (loss / n, gw)
}

struct AdamW {
    m: Vec<f64>,
    v: Vec<f64>,
    step: usize,
}
impl AdamW {
    fn new(len: usize) -> Self {
        Self { m: vec![0.0; len], v: vec![0.0; len], step: 0 }
    }
    fn update(&mut self, w: &mut [f64], g: &[f64], rate: f64, decay: f64) {
        self.step += 1;
        let (beta1, beta2) = (0.9_f64, 0.98_f64);
        let (c1, c2) = (1.0 - beta1.powi(self.step as i32), 1.0 - beta2.powi(self.step as i32));
        for k in 0..w.len() {
            self.m[k] = beta1 * self.m[k] + (1.0 - beta1) * g[k];
            self.v[k] = beta2 * self.v[k] + (1.0 - beta2) * g[k] * g[k];
            let mh = self.m[k] / c1;
            let vh = self.v[k] / c2;
            w[k] -= rate * (mh / (vh.sqrt() + 1e-8) + decay * w[k]);
        }
    }
}

fn learning_rate(step: usize, warm: usize, total: usize, lr: f64) -> f64 {
    if step <= warm {
        lr * step as f64 / warm as f64
    } else {
        let t = (step - warm) as f64 / (total - warm) as f64;
        lr * 0.5 * (1.0 + (std::f64::consts::PI * t).cos())
    }
}

fn train(out: &str, seed: u64, epochs: usize, lr: f64, batch: usize, decay: f64, warmup: usize) -> Result<()> {
    let threads = std::env::var("THREADS").ok().and_then(|t| t.parse().ok()).unwrap_or(4);
    let mut pairs: Vec<Example> =
        (0..VOCAB).flat_map(|a| (1..VOCAB).map(move |b| (a, b, model::label(a, b)))).collect();
    let mut w = initial(SHAPE, seed);
    let mut adam = AdamW::new(w.len());
    let steps_per_epoch = pairs.len().div_ceil(batch);
    let total = epochs * steps_per_epoch;
    let warm = warmup * steps_per_epoch;
    let mut state = seed ^ 0x5eed;
    let mut step = 0;
    std::fs::create_dir_all(out)?;
    let mut log = std::fs::File::create(format!("{out}/log.csv"))?;
    writeln!(log, "epoch,loss,least_margin,correct")?;
    for epoch in 1..=epochs {
        for i in (1..pairs.len()).rev() {
            pairs.swap(i, (random::next(&mut state) % (i as u64 + 1)) as usize);
        }
        let mut loss = 0.0;
        for part in pairs.chunks(batch) {
            step += 1;
            let rate = learning_rate(step, warm, total, lr);
            let (l, g) = gradient(SHAPE, &w, part, threads);
            loss += l * part.len() as f64;
            adam.update(&mut w, &g, rate, decay);
        }
        if epoch % 25 == 0 || epoch == epochs {
            let (least, correct) = model::margin(SHAPE, &w);
            let mean = loss / pairs.len() as f64;
            writeln!(log, "{epoch},{mean:.6},{least:.6},{correct}")?;
            println!("epoch {epoch}: loss {mean:.5}, least margin {least:.5}, {correct}/9312");
        }
    }
    save(&format!("{out}/weights.txt"), &w)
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

/// Round every weight to a multiple of `2^-bits`.
fn round(w: &[f64], bits: i32) -> Vec<f64> {
    let scale = 2f64.powi(bits);
    w.iter().map(|x| (x * scale).round() / scale).collect()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |i: usize| args.get(i).ok_or("missing argument");
    match args.first().map(String::as_str) {
        Some("train") => train(
            arg(1)?,
            arg(2)?.parse()?,
            arg(3)?.parse()?,
            arg(4)?.parse()?,
            arg(5)?.parse()?,
            arg(6)?.parse()?,
            arg(7)?.parse()?,
        ),
        Some("sum7") => sum7::run(std::path::Path::new(arg(1)?)),
        Some("margin") => {
            let w = load(arg(1)?)?;
            let w = match args.get(2) {
                Some(bits) => round(&w, bits.parse()?),
                None => w,
            };
            let (least, correct) = model::margin(SHAPE, &w);
            println!("least margin {least:.6}, {correct}/9312 positive");
            if let Some(bits) = args.get(2) {
                let rows = round(&model::rows(SHAPE, &load(arg(1)?)?), bits.parse()?);
                let (least, correct) = model::margin_with_rows(SHAPE, &w, &rows);
                let ms = (0..VOCAB)
                    .map(|q| rows[q * SHAPE.width..(q + 1) * SHAPE.width].iter().map(|x| x * x).sum::<f64>() / SHAPE.width as f64)
                    .fold(0.0, f64::max);
                println!("rounded rows: least margin {least:.6}, {correct}/9312 positive, largest mean square {ms:.9}");
            }
            Ok(())
        }
        Some("export") => {
            let w = load(arg(1)?)?;
            let m = export::round(SHAPE, &w);
            let (values, rows) = export::values(SHAPE, &m);
            let (least, correct) = model::margin_with_rows(SHAPE, &values, &rows);
            let ups: Vec<u64> = m.ups.iter().map(|a| export::frobenius(a)).collect();
            let downs: Vec<u64> = m.downs.iter().map(|a| export::frobenius(a)).collect();
            let rho = export::radius(&ups, &downs);
            println!("rounded model: least margin {least:.6}, {correct}/9312 positive");
            println!("Frobenius bounds: up {ups:?}, down {downs:?}");
            println!("radius {rho:.3e} grid units = 2^{:.1}", rho.log2());
            let depth = arg(3).ok().and_then(|s| s.parse().ok()).unwrap_or(1024);
            let [rows, layers] = export::lean(&m, &ups, &downs, arg(1)?, depth);
            let dir = std::path::Path::new(arg(2)?);
            std::fs::write(dir.join("TrainedRows.lean"), rows)?;
            std::fs::write(dir.join("Trained.lean"), layers)?;
            Ok(())
        }
        _ => Err("usage: sum7 NEW_DIR | train OUT SEED EPOCHS LR BATCH DECAY WARMUP | margin WEIGHTS [BITS] | export WEIGHTS LEAN_DIR [DEPTH]".into()),
    }
}
