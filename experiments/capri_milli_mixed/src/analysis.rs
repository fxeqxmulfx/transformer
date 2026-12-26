//! `analyze DIR STEP [OUT.json]` reads the model that `recipe --save DIR` saved at update `STEP`,
//! in binary64, on every one of the 903,264 triples of `(a / b + c) mod 97`, in two bases of the
//! functions of a number: the additive waves `exp(2πi · k · v / 97)` of `v` from 0 to 96, and the
//! Dirichlet characters `exp(2πi · k · log v / 96)` of `v` from 1 to 96, `log` to the base 5.
//!
//! Write `x = a / b` for the quotient and `s = x + c` for the answer. The output, JSON, has
//!
//! - `accuracy`: of both whole halves, the share answered, the mean loss, the smallest margin;
//! - `table`: the share of the 97 normalized rows' centered power at each frequency 1 to 48 of
//!   either basis (`k` with its mirror, `97 − k` or `96 − k`);
//! - `states`: at position 1 (token `b`) and 2 (token `c`), after the table and after each write
//!   of each block, the share of the state's variance that is a function of each of `a`, `b`, `c`,
//!   `x` and `s` (at position 1, of `a`, `b` and `x`), and the spectra in both bases of those
//!   functions that explain more than 10⁻⁶ of it;
//! - `units`: the same of each SiLU unit of each block at position 2;
//! - `clock`: `F(t)`, the mean over the triples of the centered score of the candidate `s + t`,
//!   its margin `F(0) − max F(t ≠ 0)`, its additive weights and phases, `F(t) = Σₖ wₖ
//!   cos(2πkt/97 + φₖ)`, and its share of the scores' mean square, with and without `t = 0`;
//! - `dirichlet`: the Dirichlet clock `M(n)`, the mean centered score at the notch
//!   `n = log(q − c) − log x` (notch 0 for the answer of every triple, a last notch where exactly
//!   one of `x` and `q − c` is 0), its margin over the notches 1 to 95, its weights and phases
//!   over the characters, and its share likewise;
//! - `quotientZero`: the share answered of the triples with `a = 0` in each half;
//! - `profiles`: the shares of the scores' mean square that are a function of `x` and `q − c`, of
//!   `c` and `q − x`, and of `x`, `c` and `q`;
//! - `scaled`: the share of the scores' mean square that is unchanged when `x`, `c` and `q` are all
//!   multiplied by one `λ ≠ 0`;
//! - `parts`: the scores split into the clock, a Dirichlet part `D(n)` of what the clock leaves,
//!   a bias `h(q)`, parts `A(a, q)`, `B(b, q)`, `C(c, q)`, `X(x, q)` and `S(s, q)`, each a mean
//!   less the bias (`S` less the clock too), and the rest; each part's share of the scores' mean
//!   square and its mean lift of the answer on each half; and the hidden triple with the
//!   smallest margin, its rival and its margin split into the parts.

use crate::Result;
use crate::data::{Divide, inverses};
use crate::model::{self, Activation, P, Shape};
use std::f64::consts::TAU;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// The frequencies of either basis read, 1 to 48.
const FREQUENCIES: usize = 48;
/// The order of the multiplicative group, `P − 1`.
const N: usize = P - 1;
/// The variables of position 2, `a`, `b`, `c`, `x` and `s`; position 1 has the first two and `x`.
const NAMES: [&str; 5] = ["a", "b", "c", "x", "s"];
/// The parts of the scores: clock, Dirichlet part, bias, those of `a`, `b`, `c`, `x` and `s`, and
/// the rest.
pub(crate) const PARTS: usize = 9;
/// The notch of the Dirichlet clock where exactly one of `x` and `q − c` is 0.
const NONE: usize = N;
/// The least share of a state's variance that a variable must explain for its spectra to be read.
const MEANINGFUL: f64 = 1e-6;

/// `log[v]`, the discrete logarithm of `v` to the base 5 modulo 97, for `v` from 1 to 96.
pub fn logs() -> Vec<usize> {
    let mut log = vec![0; P];
    let mut v = 1;
    for n in 0..N {
        log[v] = n;
        v = v * 5 % P;
    }
    log
}

/// The mean of the vectors `g[v]` for `v` in `values`.
fn mean_of(g: &[Vec<f64>], values: impl Iterator<Item = usize> + Clone) -> Vec<f64> {
    let count = values.clone().count() as f64;
    let mut mean = vec![0.0; g[0].len()];
    for v in values {
        mean.iter_mut().zip(&g[v]).for_each(|(m, x)| *m += x / count);
    }
    mean
}

/// The shares of the centered power of `g`, of `v` along `angle(v)` turns of `period`, at the
/// frequencies 1 to 48, each with its mirror `period − k` when that is another frequency.
fn spectrum(g: &[Vec<f64>], values: &[usize], angle: impl Fn(usize) -> usize, period: usize) -> Vec<f64> {
    let mean = mean_of(g, values.iter().copied());
    let centered: f64 = values.iter().map(|&v| g[v].iter().zip(&mean).map(|(x, m)| (x - m).powi(2)).sum::<f64>()).sum();
    let total = centered * period as f64;
    (1..=FREQUENCIES)
        .map(|k| {
            let (mut re, mut im) = (vec![0.0; mean.len()], vec![0.0; mean.len()]);
            for &v in values {
                let theta = TAU * (k * angle(v) % period) as f64 / period as f64;
                let (cos, sin) = (theta.cos(), theta.sin());
                for (j, x) in g[v].iter().enumerate() {
                    re[j] += x * cos;
                    im[j] += x * sin;
                }
            }
            let power: f64 = re.iter().zip(&im).map(|(r, i)| r * r + i * i).sum();
            let mirrors = if 2 * k == period { 1.0 } else { 2.0 };
            if total > 0.0 { mirrors * power / total } else { 0.0 }
        })
        .collect()
}

/// The additive spectrum of `g` over `v` from 0 to 96.
fn additive(g: &[Vec<f64>]) -> Vec<f64> {
    let values: Vec<usize> = (0..P).collect();
    spectrum(g, &values, |v| v, P)
}

/// The multiplicative spectrum of `g` over `v` from 1 to 96, placed by `log v`.
fn multiplicative(g: &[Vec<f64>], log: &[usize]) -> Vec<f64> {
    let values: Vec<usize> = (1..P).collect();
    spectrum(g, &values, |v| log[v], N)
}

/// Sums of a state of `d` entries, over the samples and over the samples of each value of
/// `vars` variables.
#[derive(Clone)]
struct Groups {
    d: usize,
    n: f64,
    sum: Vec<f64>,
    square: Vec<f64>,
    by: Vec<f64>,
    count: Vec<f64>,
}

impl Groups {
    fn new(vars: usize, d: usize) -> Self {
        Groups { d, n: 0.0, sum: vec![0.0; d], square: vec![0.0; d], by: vec![0.0; vars * P * d], count: vec![0.0; vars * P] }
    }

    fn add(&mut self, x: &[f64], values: &[usize]) {
        self.n += 1.0;
        for (j, &v) in x.iter().enumerate() {
            self.sum[j] += v;
            self.square[j] += v * v;
        }
        for (i, &value) in values.iter().enumerate() {
            let at = (i * P + value) * self.d;
            self.by[at..at + self.d].iter_mut().zip(x).for_each(|(s, v)| *s += v);
            self.count[i * P + value] += 1.0;
        }
    }

    fn merge(&mut self, other: &Groups) {
        self.n += other.n;
        let add = |a: &mut Vec<f64>, b: &Vec<f64>| a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
        add(&mut self.sum, &other.sum);
        add(&mut self.square, &other.square);
        add(&mut self.by, &other.by);
        add(&mut self.count, &other.count);
    }

    /// The mean of the state over the samples of each value of variable `var`, the overall mean
    /// for a value without samples.
    fn means(&self, var: usize) -> Vec<Vec<f64>> {
        (0..P)
            .map(|v| {
                let count = self.count[var * P + v];
                let at = (var * P + v) * self.d;
                (0..self.d).map(|j| if count > 0.0 { self.by[at + j] / count } else { self.sum[j] / self.n }).collect()
            })
            .collect()
    }

    /// The share of the variance of entry `j`, or of all entries for `None`, that is a function
    /// of variable `var`.
    fn explained(&self, var: usize, j: Option<usize>) -> f64 {
        let entries: Vec<usize> = j.map_or((0..self.d).collect(), |j| vec![j]);
        let (mut between, mut total) = (0.0, 0.0);
        for &j in &entries {
            let mean = self.sum[j] / self.n;
            total += self.square[j] - self.n * mean * mean;
            for v in 0..P {
                let count = self.count[var * P + v];
                if count > 0.0 {
                    between += count * (self.by[(var * P + v) * self.d + j] / count - mean).powi(2);
                }
            }
        }
        if total > 0.0 { between / total } else { 0.0 }
    }

    /// The standard deviation of entry `j`.
    fn deviation(&self, j: usize) -> f64 {
        let mean = self.sum[j] / self.n;
        (self.square[j] / self.n - mean * mean).max(0.0).sqrt()
    }
}

/// The accumulated states of one worker: at positions 1 and 2, after the table and each write;
/// the units of each block at position 2; and the centered scores of the triples of the values of
/// `a` it took.
pub(crate) struct Work {
    first: Vec<Groups>,
    second: Vec<Groups>,
    units: Vec<Groups>,
}

impl Work {
    fn new(shape: Shape) -> Self {
        let checkpoints = 2 * shape.layers + 1;
        Work {
            first: vec![Groups::new(3, shape.width); checkpoints],
            second: vec![Groups::new(5, shape.width); checkpoints],
            units: vec![Groups::new(5, shape.ffn); shape.layers],
        }
    }

    fn merge(&mut self, other: &Work) {
        let all = |a: &mut Vec<Groups>, b: &Vec<Groups>| a.iter_mut().zip(b).for_each(|(a, b)| a.merge(b));
        all(&mut self.first, &other.first);
        all(&mut self.second, &other.second);
        all(&mut self.units, &other.units);
    }
}

/// The index of triple `(a, b, c)`, `b` from 1.
pub(crate) fn index(a: usize, b: usize, c: usize) -> usize {
    (a * N + b - 1) * P + c
}

/// A number for JSON.
fn num(x: f64) -> String {
    if x == 0.0 || (1e-3..1e6).contains(&x.abs()) { format!("{x:.6}") } else { format!("{x:.6e}") }
}

fn list(values: &[f64]) -> String {
    format!("[{}]", values.iter().map(|&x| num(x)).collect::<Vec<_>>().join(","))
}

/// `"name":{"additive":[…],"multiplicative":[…]}` of `g`.
fn spectra(name: &str, g: &[Vec<f64>], log: &[usize]) -> String {
    format!("\"{name}\":{{\"additive\":{},\"multiplicative\":{}}}", list(&additive(g)), list(&multiplicative(g, log)))
}

/// Reads the shape and seed that `recipe --save` wrote to `dir/shape.txt`.
pub(crate) fn shape_of(dir: &Path) -> Result<(Shape, u64)> {
    let text = std::fs::read_to_string(dir.join("shape.txt"))?;
    let words: Vec<&str> = text.split_whitespace().collect();
    let field = |name: &str| -> Result<usize> {
        let at = words.iter().position(|w| *w == name).ok_or_else(|| format!("shape.txt has no {name}"))?;
        Ok(words.get(at + 1).ok_or("shape.txt ends early")?.parse()?)
    };
    let shape = Shape::new(field("width")?, field("heads")?, field("ffn")?, field("layers")?).window(field("tokens")?, field("positions")?);
    // Of the runs before the activation was a choice, SiLU.
    let activation = match words.iter().position(|w| *w == "activation") {
        Some(at) => Activation::named(words.get(at + 1).ok_or("shape.txt ends early")?)?,
        None => Activation::Silu,
    };
    let shape = shape.with_activation(activation);
    Ok((shape.check()?, field("seed")? as u64))
}

/// How many pairs `(x, c)` the run of `dir` held out whole, `hide` of its `shape.txt`: 0 if
/// it has none. A run of `--hide-by` hid other pairs and is refused.
pub(crate) fn hidden_of(dir: &Path) -> Result<usize> {
    let text = std::fs::read_to_string(dir.join("shape.txt"))?;
    let words: Vec<&str> = text.split_whitespace().collect();
    match words.iter().position(|w| *w == "hide") {
        Some(at) if words.get(at + 2) == Some(&"by") => Err(format!("{} hid other pairs than (x, c)", dir.display()).into()),
        Some(at) => Ok(words.get(at + 1).ok_or("shape.txt ends early")?.parse()?),
        None => Ok(0),
    }
}

/// The weights `recipe --save` wrote at update `step`, in binary64.
pub(crate) fn weights_of(dir: &Path, step: usize, shape: Shape) -> Result<Vec<f64>> {
    let bytes = std::fs::read(dir.join(format!("weights-{step}.f32")))?;
    if bytes.len() != 4 * shape.parameters() {
        return Err(format!("weights-{step}.f32 has {} bytes, not {}", bytes.len(), 4 * shape.parameters()).into());
    }
    Ok(bytes.as_chunks::<4>().0.iter().map(|&b| f64::from(f32::from_le_bytes(b))).collect())
}

/// Runs the model on every triple, on every core: the merged sums and the centered scores.
pub(crate) fn run(w: &[f64], shape: Shape) -> (Work, Vec<f32>) {
    let (inverse, rows) = (inverses(), model::rows(w, shape));
    let next = AtomicUsize::new(0);
    let scores = Mutex::new(vec![0f32; P * N * P * P]);
    let total = Mutex::new(Work::new(shape));
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let mut work = Work::new(shape);
                loop {
                    let a = next.fetch_add(1, Ordering::Relaxed);
                    if a >= P {
                        break;
                    }
                    let mut block = vec![0f32; N * P * P];
                    for (b, &inv) in inverse.iter().enumerate().skip(1) {
                        let x = a * inv as usize % P;
                        let pair = model::trace(w, shape, &[a as u32, b as u32]);
                        for (i, state) in pair.states.iter().enumerate() {
                            work.first[i].add(&state[1], &[a, b, x]);
                        }
                        for c in 0..P {
                            let s = (x + c) % P;
                            let t = model::trace(w, shape, &[a as u32, b as u32, c as u32]);
                            let values = [a, b, c, x, s];
                            for (i, state) in t.states.iter().enumerate() {
                                work.second[i].add(&state[2], &values);
                            }
                            for (l, units) in t.units.iter().enumerate() {
                                work.units[l].add(&units[2], &values);
                            }
                            let z = model::scores(&rows, &t.states[2 * shape.layers][2]);
                            let mean = z.iter().sum::<f64>() / P as f64;
                            let at = ((b - 1) * P + c) * P;
                            block[at..at + P].iter_mut().zip(&z).for_each(|(o, z)| *o = (z - mean) as f32);
                        }
                    }
                    let at = index(a, 1, 0) * P;
                    scores.lock().unwrap()[at..at + N * P * P].copy_from_slice(&block);
                }
                total.lock().unwrap().merge(&work);
            });
        }
    });
    (total.into_inner().unwrap(), scores.into_inner().unwrap())
}

/// The notch of candidate `q` against quotient `x` and shift `c` in the Dirichlet clock:
/// `log(q − c) − log x` modulo 96 when both are nonzero, 0 when both are 0 (the answer, as at
/// notch 0), and [`NONE`] when exactly one is 0.
fn notch(x: usize, q: usize, c: usize, log: &[usize]) -> usize {
    let y = (q + P - c) % P;
    match (x, y) {
        (0, 0) => 0,
        (0, _) | (_, 0) => NONE,
        _ => (log[y] + N - log[x]) % N,
    }
}

/// The parts of the scores, means over the triples: the clock `F(t)`, the Dirichlet part `D(n)`
/// of what the clock leaves, the bias `h(q)`, and `A(a, q)`, `B(b, q)`, `C(c, q)`, `X(x, q)` and
/// `S(s, q)` less the bias, `S` less the clock too; and, as a reading, the Dirichlet clock `M(n)`
/// of the scores themselves.
pub(crate) struct Parts {
    clock: Vec<f64>,
    dirichlet: Vec<f64>,
    bias: Vec<f64>,
    inputs: [Vec<f64>; 5],
    reading: Vec<f64>,
}

impl Parts {
    pub(crate) fn new(scores: &[f32], inverse: &[u32], log: &[usize]) -> Self {
        let (mut clock, mut bias) = (vec![0.0; P], vec![0.0; P]);
        let (mut reading, mut dirichlet, mut at) = (vec![0.0; N + 1], vec![0.0; N + 1], vec![0.0; N + 1]);
        let mut inputs: [Vec<f64>; 5] = std::array::from_fn(|_| vec![0.0; P * P]);
        let mut counts: [Vec<f64>; 5] = std::array::from_fn(|_| vec![0.0; P]);
        for a in 0..P {
            for b in 1..P {
                let x = a * inverse[b] as usize % P;
                for c in 0..P {
                    let (s, z) = ((x + c) % P, &scores[index(a, b, c) * P..][..P]);
                    for (i, &v) in [a, b, c, x, s].iter().enumerate() {
                        counts[i][v] += 1.0;
                        inputs[i][v * P..(v + 1) * P].iter_mut().zip(z).for_each(|(o, &z)| *o += f64::from(z));
                    }
                    for (q, &z) in z.iter().enumerate() {
                        bias[q] += f64::from(z);
                        clock[(q + P - s) % P] += f64::from(z);
                        let n = notch(x, q, c, log);
                        reading[n] += f64::from(z);
                        at[n] += 1.0;
                    }
                }
            }
        }
        let n = (P * N * P) as f64;
        clock.iter_mut().chain(bias.iter_mut()).for_each(|v| *v /= n);
        reading.iter_mut().zip(&at).for_each(|(v, n)| *v /= n);
        for (i, part) in inputs.iter_mut().enumerate() {
            for v in 0..P {
                for q in 0..P {
                    // The answer's part is what is left of its mean once the clock is taken.
                    let clock = if i == 4 { clock[(q + P - v) % P] } else { 0.0 };
                    part[v * P + q] = if counts[i][v] > 0.0 { part[v * P + q] / counts[i][v] - bias[q] - clock } else { 0.0 };
                }
            }
        }
        // What the clock leaves, by notch: 0 at notch 0, which is the answer of every triple.
        for a in 0..P {
            for b in 1..P {
                let x = a * inverse[b] as usize % P;
                for c in 0..P {
                    let (s, z) = ((x + c) % P, &scores[index(a, b, c) * P..][..P]);
                    for (q, &z) in z.iter().enumerate() {
                        dirichlet[notch(x, q, c, log)] += f64::from(z) - clock[(q + P - s) % P];
                    }
                }
            }
        }
        dirichlet.iter_mut().zip(&at).for_each(|(v, n)| *v /= n);
        Parts { clock, dirichlet, bias, inputs, reading }
    }

    /// The parts of the score of candidate `q` on triple `(a, b, c)` of quotient `x` and answer
    /// `s`: clock, Dirichlet part, bias, `A`, `B`, `C`, `X`, `S`, and the rest of `z`.
    pub(crate) fn of(&self, values: [usize; 5], q: usize, z: f64, log: &[usize]) -> [f64; PARTS] {
        let mut parts = [0.0; PARTS];
        parts[0] = self.clock[(q + P - values[4]) % P];
        parts[1] = self.dirichlet[notch(values[3], q, values[2], log)];
        parts[2] = self.bias[q];
        for (i, &v) in values.iter().enumerate() {
            parts[3 + i] = self.inputs[i][v * P + q];
        }
        parts[PARTS - 1] = z - parts[..PARTS - 1].iter().sum::<f64>();
        parts
    }
}

/// How the scores' function `G(x, c, q)` of the quotient, the shift and the candidate, given by
/// its sums `sums` over the 96 pairs `(a, b)` of each quotient, depends on `x`: the shares of the
/// scores' mean square `total` carried by each character `k` of `x` from 1 to 48, over `x ≠ 0`,
/// with its mirror, and by each additive wave of `x`; and for each character the share of its
/// table `Tₖ(c, q) = (1/96) Σₓ G(x, c, q) χ̄ₖ(x)` that is a function of `q − c`.
fn through(sums: &[f64], total: f64, log: &[usize]) -> String {
    let g = |x: usize, c: usize, q: usize| sums[(x * P + c) * P + q] / N as f64;
    let (mut characters, mut shifted, mut waves) = (Vec::new(), Vec::new(), Vec::new());
    for k in 1..=FREQUENCIES {
        let mirrors = if k == FREQUENCIES { 1.0 } else { 2.0 };
        let (mut table_re, mut table_im) = (vec![0.0; P * P], vec![0.0; P * P]);
        for (x, &place) in log.iter().enumerate().skip(1) {
            let theta = TAU * (k * place % N) as f64 / N as f64;
            let (cos, sin) = (theta.cos() / N as f64, theta.sin() / N as f64);
            for c in 0..P {
                for q in 0..P {
                    table_re[c * P + q] += g(x, c, q) * cos;
                    table_im[c * P + q] -= g(x, c, q) * sin;
                }
            }
        }
        let power: f64 = table_re.iter().zip(&table_im).map(|(r, i)| r * r + i * i).sum();
        // 96 samples of each cell, 96 nonzero quotients: Σₓ |G|² = 96 Σₖ |Tₖ|².
        characters.push(mirrors * (N * N) as f64 * power / total);
        let (mut by_re, mut by_im) = (vec![0.0; P], vec![0.0; P]);
        for c in 0..P {
            for q in 0..P {
                by_re[(q + P - c) % P] += table_re[c * P + q] / P as f64;
                by_im[(q + P - c) % P] += table_im[c * P + q] / P as f64;
            }
        }
        let circulant: f64 = P as f64 * by_re.iter().zip(&by_im).map(|(r, i)| r * r + i * i).sum::<f64>();
        shifted.push(if power > 0.0 { circulant / power } else { 0.0 });
    }
    for m in 1..=FREQUENCIES {
        let mut power = 0.0;
        for c in 0..P {
            for q in 0..P {
                let (mut re, mut im) = (0.0, 0.0);
                for x in 0..P {
                    let theta = TAU * (m * x % P) as f64 / P as f64;
                    re += g(x, c, q) * theta.cos() / P as f64;
                    im -= g(x, c, q) * theta.sin() / P as f64;
                }
                power += re * re + im * im;
            }
        }
        // 96 samples of each cell, 97 quotients: Σₓ |G|² = 97 Σₘ |Uₘ|².
        waves.push(2.0 * (N * P) as f64 * power / total);
    }
    format!("{{\"characters\":{},\"shifted\":{},\"waves\":{}}}", list(&characters), list(&shifted), list(&waves))
}

/// `analyze DIR STEP [OUT.json]`; see the module documentation.
pub fn analyze(args: &[String]) -> Result<()> {
    let [dir, step, rest @ ..] = args else {
        return Err("usage: analyze DIR STEP [OUT.json]".into());
    };
    let (dir, step): (&Path, usize) = (Path::new(dir), step.parse()?);
    let (shape, seed) = shape_of(dir)?;
    let w = weights_of(dir, step, shape)?;
    let (log, inverse) = (logs(), inverses());
    let started = std::time::Instant::now();
    let (work, scores) = run(&w, shape);
    eprintln!("{} triples in {:.1} s", P * N * P, started.elapsed().as_secs_f64());
    let mut json = vec![format!("\"seed\":{seed}"), format!("\"step\":{step}"), format!("\"layers\":{}", shape.layers)];

    // Both halves.
    let data = Divide::hiding(seed, hidden_of(dir)?);
    let mut seen = vec![false; P * N * P];
    for &[a, b, c, _] in &data.seen {
        seen[index(a as usize, b as usize, c as usize)] = true;
    }
    let parts = Parts::new(&scores, &inverse, &log);
    // Per half: right, loss, smallest margin, lifts of the parts; and the hidden triple of the
    // smallest margin with its parts.
    let mut right = [0usize; 2];
    let (mut loss, mut least) = ([0.0f64; 2], [f64::INFINITY; 2]);
    let mut lifts = [[0.0f64; PARTS]; 2];
    let mut counts = [0usize; 2];
    // Per half, the triples with `a = 0`, whose quotient is 0 and answer `c`: right, and all.
    let mut zero = [[0usize; 2]; 2];
    let mut weakest = (f64::INFINITY, [0usize; 5], [0.0f64; PARTS]);
    let mut squares = [0.0f64; PARTS + 1];
    for a in 0..P {
        for (b, &inv) in inverse.iter().enumerate().skip(1) {
            let x = a * inv as usize % P;
            for c in 0..P {
                let i = index(a, b, c);
                let (s, z) = ((x + c) % P, &scores[i * P..][..P]);
                let half = usize::from(!seen[i]);
                counts[half] += 1;
                let rival = (0..P).filter(|&q| q != s).max_by(|&p, &q| z[p].total_cmp(&z[q])).unwrap_or(0);
                let margin = f64::from(z[s]) - f64::from(z[rival]);
                right[half] += usize::from(margin > 0.0);
                if a == 0 {
                    zero[half][0] += usize::from(margin > 0.0);
                    zero[half][1] += 1;
                }
                least[half] = least[half].min(margin);
                let top = z.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let sum: f64 = z.iter().map(|&v| (f64::from(v) - top).exp()).sum();
                loss[half] += top + sum.ln() - f64::from(z[s]);
                let at = parts.of([a, b, c, x, s], s, f64::from(z[s]), &log);
                lifts[half].iter_mut().zip(at).for_each(|(l, v)| *l += v);
                for (q, &zq) in z.iter().enumerate() {
                    let p = parts.of([a, b, c, x, s], q, f64::from(zq), &log);
                    squares[0] += f64::from(zq).powi(2);
                    squares[1..].iter_mut().zip(p).for_each(|(sq, v)| *sq += v * v);
                }
                if half == 1 && margin < weakest.0 {
                    let r = parts.of([a, b, c, x, s], rival, f64::from(z[rival]), &log);
                    let split: Vec<f64> = at.iter().zip(r).map(|(a, r)| a - r).collect();
                    weakest = (margin, [a, b, c, s, rival], split.try_into().unwrap());
                }
            }
        }
    }
    let half = |h: usize| {
        let n = counts[h] as f64;
        let lift: Vec<f64> = lifts[h].iter().map(|l| l / n).collect();
        format!(
            "{{\"triples\":{},\"right\":{},\"accuracy\":{},\"loss\":{},\"leastMargin\":{},\"lift\":{}}}",
            counts[h],
            right[h],
            num(right[h] as f64 / n),
            num(loss[h] / n),
            num(least[h]),
            list(&lift)
        )
    };
    json.push(format!("\"seen\":{}", half(0)));
    json.push(format!("\"held\":{}", half(1)));
    let share = |h: usize| num(zero[h][0] as f64 / zero[h][1] as f64);
    json.push(format!("\"quotientZero\":{{\"seen\":{},\"held\":{}}}", share(0), share(1)));
    let (margin, [a, b, c, s, rival], split) = weakest;
    json.push(format!(
        "\"weakest\":{{\"a\":{a},\"b\":{b},\"c\":{c},\"answer\":{s},\"rival\":{rival},\"margin\":{},\"parts\":{}}}",
        num(margin),
        list(&split)
    ));
    let shares: Vec<f64> = squares[1..].iter().map(|v| v / squares[0]).collect();
    // The share of the scores' mean square that is a function of `x` and `q − c`, and of `c`
    // and `q − x`: a profile in `q` for each quotient, shifted by `c`, and its mirror.
    let (mut by_x, mut by_c) = (vec![0.0f64; P * P], vec![0.0f64; P * P]);
    let mut by_xcq = vec![0.0f64; P * P * P];
    for a in 0..P {
        for b in 1..P {
            let x = a * inverse[b] as usize % P;
            for c in 0..P {
                let z = &scores[index(a, b, c) * P..][..P];
                for q in 0..P {
                    by_x[x * P + (q + P - c) % P] += f64::from(z[q]);
                    by_c[c * P + (q + P - x) % P] += f64::from(z[q]);
                    by_xcq[(x * P + c) * P + q] += f64::from(z[q]);
                }
            }
        }
    }
    let profile = |sums: &[f64], per: f64| sums.iter().map(|s| (s / per).powi(2) * per).sum::<f64>() / squares[0];
    let (each_x, each_c) = ((N * P) as f64, (N * P) as f64);
    json.push(format!(
        "\"profiles\":{{\"quotientShift\":{},\"shiftQuotient\":{},\"quotient\":{}}}",
        num(profile(&by_x, each_x)),
        num(profile(&by_c, each_c)),
        num(profile(&by_xcq, N as f64))
    ));
    // The share that stays when `x`, `c` and `q` are multiplied by one `λ`: the mean of `z` over the
    // 96 multiples of each triple `(x, c, q)`.
    let mut scaled = 0.0;
    for x in 0..P {
        for c in 0..P {
            for q in 0..P {
                let orbit: f64 = (1..P).map(|l| by_xcq[((l * x % P) * P + l * c % P) * P + l * q % P]).sum::<f64>() / N as f64;
                scaled += (orbit / N as f64).powi(2) * N as f64;
            }
        }
    }
    json.push(format!("\"scaled\":{}", num(scaled / squares[0])));
    json.push(format!("\"through\":{}", through(&by_xcq, squares[0], &log)));
    json.push(format!("\"partNames\":[\"clock\",\"dirichlet\",\"bias\",\"a\",\"b\",\"c\",\"x\",\"s\",\"rest\"],\"partShares\":{}", list(&shares)));

    // The clock.
    let f = &parts.clock;
    let clock_margin = f[0] - f[1..].iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let (mut weights, mut phases) = (Vec::new(), Vec::new());
    for k in 1..=FREQUENCIES {
        let (mut re, mut im) = (0.0, 0.0);
        for (t, v) in f.iter().enumerate() {
            let theta = TAU * (k * t % P) as f64 / P as f64;
            re += v * theta.cos();
            im -= v * theta.sin();
        }
        weights.push(2.0 * (re * re + im * im).sqrt() / P as f64);
        phases.push(im.atan2(re));
    }
    // Each triple has one candidate at each `t`: the clock's share of the scores' mean square, and
    // without `t = 0`, the answer, the share of its shape.
    let triples = (P * N * P) as f64;
    let clock_share = triples * f.iter().map(|v| v * v).sum::<f64>() / squares[0];
    let clock_shape = triples * f[1..].iter().map(|v| v * v).sum::<f64>() / squares[0];
    json.push(format!(
        "\"clock\":{{\"values\":{},\"margin\":{},\"weights\":{},\"phases\":{},\"share\":{},\"shapeShare\":{},\"bias\":{}}}",
        list(f),
        num(clock_margin),
        list(&weights),
        list(&phases),
        num(clock_share),
        num(clock_shape),
        list(&parts.bias)
    ));

    // The Dirichlet clock `M(n)`, read off the scores themselves: notch 0 holds the answer of
    // every triple, notches 1 to 95 one candidate of each triple with `x ≠ 0`, and the last the
    // candidate `q = c` of those triples and the 96 candidates `q ≠ c` of those with `x = 0`.
    let m = &parts.reading;
    let dirichlet_margin = m[0] - m[1..N].iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let (mut weights, mut phases) = (Vec::new(), Vec::new());
    for k in 1..=FREQUENCIES {
        let (mut re, mut im) = (0.0, 0.0);
        for (t, v) in m[..N].iter().enumerate() {
            let theta = TAU * (k * t % N) as f64 / N as f64;
            re += v * theta.cos();
            im -= v * theta.sin();
        }
        weights.push(if k == FREQUENCIES { 1.0 } else { 2.0 } * (re * re + im * im).sqrt() / N as f64);
        phases.push(im.atan2(re));
    }
    let (each, none) = ((N * N * P) as f64, (2 * N * N * P) as f64);
    let dirichlet_shape = (each * m[1..N].iter().map(|v| v * v).sum::<f64>() + none * m[NONE] * m[NONE]) / squares[0];
    json.push(format!(
        "\"dirichlet\":{{\"values\":{},\"margin\":{},\"weights\":{},\"phases\":{},\"share\":{},\"shapeShare\":{}}}",
        list(m),
        num(dirichlet_margin),
        list(&weights),
        list(&phases),
        num(dirichlet_shape + triples * m[0] * m[0] / squares[0]),
        num(dirichlet_shape)
    ));

    // The table.
    json.push(format!("\"table\":{{{}}}", spectra("rows", &model::rows(&w, shape), &log)));

    // The states.
    let checkpoint = |i: usize| match i {
        0 => "table".to_string(),
        i if i % 2 == 1 => format!("attention {}", i / 2 + 1),
        i => format!("FFN {}", i / 2),
    };
    let states = |groups: &[Groups], names: &[&str]| -> String {
        let items: Vec<String> = groups
            .iter()
            .enumerate()
            .map(|(i, g)| {
                let explained: Vec<String> = names.iter().enumerate().map(|(v, n)| format!("\"{n}\":{}", num(g.explained(v, None)))).collect();
                // A variable that explains next to nothing has the spectrum of rounding: left out.
                let spec: Vec<String> = names
                    .iter()
                    .enumerate()
                    .filter(|&(v, _)| g.explained(v, None) > MEANINGFUL)
                    .map(|(v, n)| spectra(n, &g.means(v), &log))
                    .collect();
                format!("{{\"at\":\"{}\",\"explained\":{{{}}},\"spectra\":{{{}}}}}", checkpoint(i), explained.join(","), spec.join(","))
            })
            .collect();
        format!("[{}]", items.join(","))
    };
    json.push(format!("\"first\":{}", states(&work.first, &["a", "b", "x"])));
    json.push(format!("\"second\":{}", states(&work.second, &NAMES)));

    // The units at position 2: deviation, shares explained, and the dominant frequency of the
    // functions of `x` and `s` in either basis.
    let dominant = |spectrum: Vec<f64>| -> (usize, f64) {
        spectrum.iter().enumerate().fold((0, 0.0), |(k, m), (i, &v)| if v > m { (i + 1, v) } else { (k, m) })
    };
    let mut units = Vec::new();
    for (l, g) in work.units.iter().enumerate() {
        let (mx, ms) = (g.means(3), g.means(4));
        for j in 0..shape.ffn {
            let column = |m: &[Vec<f64>]| -> Vec<Vec<f64>> { m.iter().map(|row| vec![row[j]]).collect() };
            let (xm, sm) = (column(&mx), column(&ms));
            let (xa, xd) = (dominant(additive(&xm)), dominant(multiplicative(&xm, &log)));
            let (sa, sd) = (dominant(additive(&sm)), dominant(multiplicative(&sm, &log)));
            let explained: Vec<f64> = (0..5).map(|v| g.explained(v, Some(j))).collect();
            units.push(format!(
                "{{\"block\":{},\"unit\":{j},\"deviation\":{},\"explained\":{},\"x\":[{},{},{},{}],\"s\":[{},{},{},{}]}}",
                l + 1,
                num(g.deviation(j)),
                list(&explained),
                xa.0,
                num(xa.1),
                xd.0,
                num(xd.1),
                sa.0,
                num(sa.1),
                sd.0,
                num(sd.1)
            ));
        }
    }
    json.push(format!("\"units\":[{}]", units.join(",")));

    let out = format!("{{{}}}\n", json.join(","));
    match rest.first() {
        Some(path) => std::fs::write(path, out)?,
        None => print!("{out}"),
    }
    eprintln!("analysis of {} at update {step} done in {:.1} s", dir.display(), started.elapsed().as_secs_f64());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 5 is a primitive root: its logarithms are 96 different numbers, and the logarithm of a
    /// product is the sum of the logarithms modulo 96.
    #[test]
    fn logarithms_add() {
        let log = logs();
        let mut seen = [false; N];
        (1..P).for_each(|v| seen[log[v]] = true);
        assert!(seen.iter().all(|&s| s));
        for a in 1..P {
            for b in 1..P {
                assert_eq!(log[a * b % P], (log[a] + log[b]) % N);
            }
        }
    }

    /// A pure additive wave has all its power at its frequency, and a cosine wave's power is spread
    /// evenly over the 47 even nontrivial Dirichlet characters, since the Gauss sums all have size
    /// √97 and the odd characters cancel between `v` and `−v`; a character's is at its frequency.
    #[test]
    fn a_wave_in_both_bases() {
        let log = logs();
        let wave: Vec<Vec<f64>> = (0..P).map(|v| vec![(TAU * 5.0 * v as f64 / P as f64).cos()]).collect();
        let add = additive(&wave);
        assert!((add[4] - 1.0).abs() < 1e-12, "{add:?}");
        let mul = multiplicative(&wave, &log);
        for (i, share) in mul.iter().enumerate() {
            let k = i + 1;
            let even = if k == 48 { 1.0 / 47.0 } else if k % 2 == 0 { 2.0 / 47.0 } else { 0.0 };
            assert!((share - even).abs() < 1e-12, "{k}: {share}");
        }
        let character: Vec<Vec<f64>> = (0..P).map(|v| vec![if v == 0 { 0.0 } else { (TAU * 7.0 * log[v] as f64 / N as f64).cos() }]).collect();
        let mul = multiplicative(&character, &log);
        assert!((mul[6] - 1.0).abs() < 1e-12, "{mul:?}");
    }
}
