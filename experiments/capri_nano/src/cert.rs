//! The certificate of a run: digits and radii of the states and of the chunks' gradients, for the checks of
//! `src/Transformer/Rotate90/CapriNano`.

use crate::big::*;
use crate::data::*;
use crate::grid::*;
use crate::model::Model;
use crate::on_engine;
use crate::rows::*;
use std::error::Error;
use std::io::Write;
use std::sync::{Arc, Mutex};

type Fail = Box<dyn Error + Send + Sync>;

pub const DEPTH: usize = 4;
/// The radii of a state are near this many bits of ulps.
const ROOM: f64 = 64.0;

/// `f(0), ..., f(n - 1)` on the engine's threads.
fn par<T: Send + 'static>(n: usize, f: impl Fn(usize) -> T + Send + Sync + 'static) -> Result<Vec<T>, Fail> {
    let out: Arc<Vec<Mutex<Option<T>>>> = Arc::new((0..n).map(|_| Mutex::new(None)).collect());
    let slots = out.clone();
    on_engine(n as u64, move |i| {
        let v = f(i as usize);
        *slots[i as usize].lock().unwrap() = Some(v);
        true
    })?;
    Ok(out.iter().map(|s| s.lock().unwrap().take().expect("a task has not run")).collect())
}

/// A group of coordinates with common radii: a row of the table, or a matrix.
#[derive(Clone)]
pub struct Group {
    pub w: Mat,
    pub m: Mat,
    pub x: Mat,
    pub rw: u128,
    pub rm: u128,
    pub rs: u128,
}

#[derive(Clone)]
pub struct State {
    pub p: usize,
    pub t: usize,
    pub groups: Vec<Group>,
}

/// Naturals in a file, each with its length in bytes.
pub struct Out(std::io::BufWriter<std::fs::File>);

impl Out {
    pub fn new(path: &str) -> std::io::Result<Self> {
        Ok(Out(std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(path)?)))
    }
    pub fn big(&mut self, x: &Big) -> std::io::Result<()> {
        let n = x.bits().div_ceil(8);
        self.0.write_all(&(n as u32).to_le_bytes())?;
        self.0.write_all(&x.bytes(n))
    }
    pub fn num(&mut self, x: u128) -> std::io::Result<()> {
        self.big(&Big::from(x))
    }
    pub fn mat(&mut self, m: &Mat) -> std::io::Result<()> {
        (0..m.rows()).try_for_each(|r| (0..m.cols).try_for_each(|c| self.big(&m.big(r, c))))
    }
}

pub struct In(Vec<u8>, usize);

impl In {
    pub fn new(path: &str) -> std::io::Result<Self> {
        Ok(In(std::fs::read(path)?, 0))
    }
    pub fn big(&mut self) -> Big {
        let n = u32::from_le_bytes(self.0[self.1..self.1 + 4].try_into().unwrap()) as usize;
        self.1 += 4 + n;
        Big::from_bytes(&self.0[self.1 - n..self.1])
    }
    pub fn num(&mut self) -> u128 {
        self.big().u128()
    }
    pub fn mat(&mut self, rows: usize, cols: usize, n: usize) -> Mat {
        let mut m = Mat::zeros(rows, cols, n);
        for r in 0..rows {
            for c in 0..cols {
                m.set(r, c, &self.big());
            }
        }
        m
    }
}

/// The eighth root, rounded up, of the sum of the squares of `(A^T A)^2`, for the integers `⌊2^16 A⌋`.
fn gram_bound(g: &Grid, a: &Mat) -> u128 {
    let z: Vec<i64> = (0..D * D)
        .map(|k| {
            let s = a.big(k / D, k % D);
            s.shr(g.p - 16).u128() as i64 - (1 << 26)
        })
        .collect();
    let gram = |m: &[i128]| -> Vec<i128> {
        (0..D * D).map(|k| (0..D).map(|r| m[r * D + k / D] * m[r * D + k % D]).sum()).collect()
    };
    let n = gram(&gram(&z.iter().map(|v| i128::from(*v)).collect::<Vec<_>>()));
    let sum = n.iter().fold(Big::default(), |s, v| {
        let v = Big::from(v.unsigned_abs());
        s.add(&v.mul(&v))
    });
    let c = sum.sqrt_up().sqrt_up().sqrt_up();
    c.u128()
}

/// The packed constants of a state for the row program, with the bounds that its scalar checks need.
fn net(g: &Grid, s: &State) -> Net {
    forward_net(g, &s.groups.iter().map(|group| (&group.w, group.rw)).collect::<Vec<_>>())
}

pub(crate) fn forward_net(g: &Grid, groups: &[(&Mat, u128)]) -> Net {
    let mut table = g.mat(P, D);
    for (q, (row, _)) in groups[..P].iter().enumerate() {
        for i in 0..D {
            table.digits_mut(q, i).copy_from_slice(row.digits(0, i));
        }
    }
    let radii: Vec<u128> = groups[..P].iter().map(|&(_, r)| r).collect();
    let radius = *radii.iter().max().unwrap();
    let mut acc = Acc::new();
    let size = (0..P)
        .map(|q| {
            let r = g.sum_sq(&mut acc, &table, q).sqrt_up().add(&Big::from(radii[q]));
            r.shr(g.p - 32).u128() + 1
        })
        .max()
        .unwrap();
    let layers = groups[P..]
        .iter()
        .map(|&(mat, radius)| Layer {
            mat: mat.clone(),
            radius,
            op: (gram_bound(g, mat) + 33) << 16,
            col_sums: mat.sums(),
            row_sums: (0..D).map(|r| mat.row_sum(r)).collect(),
        })
        .collect();
    Net {
        col_sums: table.sums(),
        row_sums: (0..P).map(|q| table.row_sum(q)).collect(),
        table,
        radii,
        radius,
        size,
        layers,
    }
}

/// The constants of an update.
pub struct Update {
    pub q: usize,
    pub s: usize,
    pub a: u64,
    pub batch: u64,
    pub chunks: u64,
    pub k1: Big,
    pub k2: Big,
    pub eps: Big,
}

pub struct Hint {
    pub dmin: Big,
    pub qmax: Big,
    pub dlow: Big,
    pub j1: Big,
    pub j2: Big,
}

fn to_f64(p: usize, x: &Big) -> f64 {
    let half = Big::pow2(p + 10);
    let v = x.abs_diff(&half);
    let r = 2f64.powf(v.log2().max(-1e5) - p as f64);
    if v.0.is_empty() {
        0.0
    } else if *x >= half {
        r
    } else {
        -r
    }
}

pub(crate) fn rate(t: usize) -> u64 {
    (t as u64 + 1).min(10)
}

/// The digits of one coordinate after the update, with its denominator and step.
fn coordinate(u: &Update, w: &Big, m: &Big, x: &Big, g: &Big) -> (Big, Big, Big, Big, Big) {
    let p = u.q + u.s;
    let m1 = m
        .small(9 * u.batch)
        .add(g)
        .add(&Big::from(u128::from(u.batch - u.chunks)).shl(p + 10))
        .div(&Big::from(u128::from(10 * u.batch)).shl(u.s));
    let gamma = g.abs_diff(&Big::from(u128::from(u.chunks)).shl(p + 10));
    let b2 = u.batch * u.batch;
    let l = x.mul(x).small(49 * b2).add(&gamma.mul(&gamma));
    let x1 = l.div(&Big::from(u128::from(50 * b2)).shl(2 * u.s)).sqrt();
    let den = u.k2.mul(&x1).add(&u.eps);
    let half = Big::pow2(u.q + 10);
    let step = u.k1.mul(&m1.abs_diff(&half)).small(u.a).shl(u.q).div(&den.small(100));
    let base =
        w.small(1000000 - u.a).add(&Big::from(u128::from(u.a)).shl(p + 10)).div(&Big::from(1000000u128).shl(u.s));
    let w1 = if m1 >= half { base.sub(&step) } else { base.add(&step) };
    (w1, m1, x1, den, step)
}

fn hundredth(k: u64, n: usize) -> Big {
    (0..n).fold(Big(vec![1]), |x, _| x.small(k))
}

pub struct Chunk {
    pub slots: Vec<usize>,
    pub answers: Vec<usize>,
    pub table: Vec<Mat>,
    pub table_radii: Vec<u128>,
    /// Rows of the layers' gradients.
    pub layers: Vec<Vec<Mat>>,
    pub layer_radii: Vec<u128>,
}

fn chunk_rows(p: usize) -> usize {
    if let Some(rows) = std::env::var("CHUNK_ROWS").ok().and_then(|v| v.parse().ok()) {
        return rows;
    }
    (90000 / p).clamp(4, 32)
}

/// The gradients of the chunks of a batch.
fn gradients(g: &Arc<Grid>, net: &Arc<Net>, batch: &[Row]) -> Result<Vec<Chunk>, Fail> {
    let rows: Vec<Row> = batch.to_vec();
    let outs = {
        let (g, net, rows) = (g.clone(), net.clone(), rows.clone());
        Arc::new(par(rows.len(), move |i| {
            let [a, b, t] = rows[i].map(|v| v as usize);
            row(&g, &net, &mut Acc::new(), a, b, t)
        })?)
    };
    let size = chunk_rows(g.p);
    let count = rows.len().div_ceil(size);
    let part = move |c: usize, n: usize| c * size..((c + 1) * size).min(n);
    // A task is a row of the table or of a layer.
    let blocks = P + DEPTH * D;
    let done = {
        let (g, outs) = (g.clone(), outs.clone());
        par(count * blocks, move |k| {
            let rows: Vec<&RowOut> = outs[part(k / blocks, outs.len())].iter().collect();
            let (mut acc, mut out, b) = (Acc::new(), g.mat(1, D), k % blocks);
            if b < P {
                table_row(&g, &mut acc, &rows, b, &mut out);
            } else {
                layer_row(&g, &mut acc, &rows, (b - P) / D, (b - P) % D, &mut out);
            }
            out
        })?
    };
    let mut done = done.into_iter();
    Ok((0..count)
        .map(|c| {
            let range = part(c, rows.len());
            let kept: Vec<&RowOut> = outs[range.clone()].iter().collect();
            Chunk {
                slots: rows[range.clone()].iter().map(|r| (96 * r[0] + r[1] - 1) as usize).collect(),
                answers: rows[range].iter().map(|r| r[2] as usize).collect(),
                table: done.by_ref().take(P).collect(),
                table_radii: (0..P).map(|q| table_radius(&kept, q)).collect(),
                layers: (0..DEPTH).map(|_| done.by_ref().take(D).collect()).collect(),
                layer_radii: (0..DEPTH).map(|l| layer_radius(&kept, l)).collect(),
            }
        })
        .collect())
}

/// The sum over the chunks of a group's gradient digits.
fn group_sum(chunks: &[Chunk], k: usize) -> (Vec<Vec<Big>>, u128) {
    let rows = if k < P { 1 } else { D };
    let of = |c: &Chunk, r: usize, i: usize| if k < P { c.table[k].big(0, i) } else { c.layers[k - P][r].big(0, i) };
    let sum = (0..rows)
        .map(|r| (0..D).map(|i| chunks.iter().fold(Big::default(), |s, c| s.add(&of(c, r, i)))).collect())
        .collect();
    let radius = chunks.iter().map(|c| if k < P { c.table_radii[k] } else { c.layer_radii[k - P] }).sum();
    (sum, radius)
}

/// The bits by which the radii of the weights exceed their room after the update, in binary64.
fn drop(s: &State, u: &Update, sums: &[(Vec<Vec<Big>>, u128)]) -> usize {
    let (b, a) = (u.batch as f64, u.a as f64 / 100.0);
    let (t, p) = (s.t as i32 + 1, s.p);
    let (k1, k2) = (1.0 / (1.0 - 0.9f64.powi(t)), 1.0 / (1.0 - 0.98f64.powi(t)).sqrt());
    let top = Big::from(u.chunks as u128).shl(p + 10);
    let worst = s.groups.iter().zip(sums).fold(0f64, |worst, (g, (sum, rg))| {
        let rg = *rg as f64;
        let rm = (9.0 * b * g.rm as f64 + rg) / (10.0 * b);
        let rs = ((0.98 * (g.rs as f64).powi(2)) + 0.02 * (rg / b).powi(2)).sqrt();
        let (mut dmin, mut qmax) = (f64::MAX, 0f64);
        for (r, row) in sum.iter().enumerate() {
            for (i, v) in row.iter().enumerate() {
                let d = v.abs_diff(&top);
                let mut grad = if d.0.is_empty() { 0.0 } else { 2f64.powf(d.log2() - p as f64) / b };
                if *v < top {
                    grad = -grad;
                }
                let m = 0.9 * to_f64(p, &g.m.big(r, i)) + 0.1 * grad;
                let x = g.x.big(r, i);
                let x = if x.0.is_empty() { 0.0 } else { 2f64.powf(x.log2() - p as f64) };
                let den = k2 * (0.98 * x * x + 0.02 * grad * grad).sqrt() + 1e-8;
                dmin = dmin.min(den);
                qmax = qmax.max(a * k1 * m.abs() / den);
            }
        }
        worst.max(g.rw as f64 + (a * k1 * rm + qmax * k2 * rs) / dmin)
    });
    (worst.log2() - ROOM).max(0.0) as usize
}

/// The update from the gradients.
fn update(
    s: &Arc<State>,
    u: Update,
    sums: Arc<Vec<(Vec<Vec<Big>>, u128)>>,
) -> Result<(Update, State, Vec<Hint>), Fail> {
    let g = Grid::new(u.q);
    let (n, u) = (g.n, Arc::new(u));
    let rows = P + DEPTH * D;
    let place = |k: usize| if k < P { (k, 0) } else { (P + (k - P) / D, (k - P) % D) };
    let done = {
        let (s, u, sums) = (s.clone(), u.clone(), sums.clone());
        par(rows, move |k| {
            let (gr, r) = place(k);
            let old = &s.groups[gr];
            (0..D)
                .map(|i| coordinate(&u, &old.w.big(r, i), &old.m.big(r, i), &old.x.big(r, i), &sums[gr].0[r][i]))
                .collect::<Vec<_>>()
        })?
    };
    let mut groups = vec![];
    let mut hints = vec![];
    let (b, p2) = (u128::from(u.batch), Big::pow2(u.q));
    for (k, old) in s.groups.iter().enumerate() {
        let count = if k < P { 1 } else { D };
        let first = if k < P { k } else { P + (k - P) * D };
        let part = &done[first..first + count];
        let (mut w, mut m, mut x) = (Mat::zeros(count, D, n), Mat::zeros(count, D, n), Mat::zeros(count, D, n));
        let (mut dmin, mut qmax) = (part[0][0].3.clone(), Big::default());
        for (r, row) in part.iter().enumerate() {
            for (i, (w1, m1, x1, den, step)) in row.iter().enumerate() {
                let top = Big::pow2(u.q + 11);
                assert!(*w1 < top && *m1 < top && *x1 <= Big::pow2(u.q + 10), "the range of the state");
                w.set(r, i, w1);
                m.set(r, i, m1);
                x.set(r, i, x1);
                dmin = dmin.min(den.clone());
                qmax = qmax.max(step.clone());
            }
        }
        let c: u128 = if k < P { 6 } else { 32 };
        let (big, rg) = (|x: u128| Big::from(x), sums[k].1);
        let rm = big(9 * b * old.rm + rg).div_up(&big(10 * b).shl(u.s)).u128() + c;
        let sq = |x: u128| big(x).mul(&big(x));
        let rs0 = sq(old.rs).mul(&big(49 * b * b)).add(&sq(rg)).div_up(&big(50 * b * b).shl(2 * u.s)).sqrt_up().u128();
        let rs = rs0 + c;
        let dlow = dmin.sub(&big(8 * rs + 2048).mul(&p2));
        assert!(!dlow.0.is_empty(), "the denominators");
        let j1 = u.k1.succ().small(u.a).shl(u.q + 32).div_up(&dlow.small(100));
        let j2 = qmax.succ().mul(&u.k2.succ()).shl(32).div_up(&dlow);
        let up = |a: u128, j: &Big| big(a).mul(j).shr(32).succ();
        let grown = up(rm + 1024 * c, &j1).add(&up(rs + 1025 * c, &j2)).add(&big(2 * c));
        let unit = big(1000000).shl(u.s);
        let rw = big(1000000 - u128::from(u.a)).mul(&big(old.rw)).div_up(&unit).add(&grown).u128();
        groups.push(Group { w, m, x, rw, rm, rs });
        hints.push(Hint { dmin, qmax, dlow, j1, j2 });
    }
    let new = State { p: u.q, t: s.t + 1, groups };
    Ok((Arc::try_unwrap(u).ok().expect("the update is shared"), new, hints))
}

/// The state's digits, radii and bounds: the digits only if `full`.
fn write_head(o: &mut Out, g: &Grid, s: &State, net: &Net, full: bool) -> std::io::Result<()> {
    o.num(s.p as u128)?;
    o.big(&g.gain)?;
    o.num(g.gain_up)?;
    o.num(g.degree as u128)?;
    o.num(g.scale as u128)?;
    o.num(net.radius)?;
    o.num(net.size)?;
    for (k, x) in s.groups.iter().enumerate() {
        o.num(x.rw)?;
        o.num(x.rm)?;
        o.num(x.rs)?;
        if k >= P {
            o.num(net.layers[k - P].op)?;
        }
        if full {
            o.mat(&x.w)?;
            o.mat(&x.m)?;
            o.mat(&x.x)?;
        }
    }
    Ok(())
}

/// The state's digits, radii and bounds.
fn write_state(path: &str, g: &Grid, s: &State, net: &Net) -> std::io::Result<()> {
    let mut o = Out::new(path)?;
    write_head(&mut o, g, s, net, true)?;
    o.0.flush()
}

/// The state without its digits, which the kernel computes from the state before it, and its
/// weights in binary64 for `wrong`.
fn write_skel(path: &str, g: &Grid, s: &State, net: &Net) -> std::io::Result<()> {
    let mut o = Out::new(path)?;
    write_head(&mut o, g, s, net, false)?;
    weights(s).iter().try_for_each(|w| o.num(w.to_bits().into()))?;
    o.0.flush()
}

/// The binary64 weights of the state after `t` updates in `dir`.
fn read_weights(dir: &str, t: usize) -> std::io::Result<Vec<f64>> {
    let path = format!("{dir}/skel_{t}.bin");
    if !std::path::Path::new(&path).exists() {
        return Ok(weights(&read_state(&format!("{dir}/state_{t}.bin"), t)?));
    }
    let mut i = In::new(&path)?;
    (0..7).for_each(|_| {
        i.big();
    });
    (0..P + DEPTH).for_each(|k| (0..if k < P { 3 } else { 4 }).for_each(|_| _ = i.num()));
    Ok((0..P * D + DEPTH * D * D).map(|_| f64::from_bits(i.num() as u64)).collect())
}

pub fn read_state(path: &str, t: usize) -> std::io::Result<State> {
    let mut i = In::new(path)?;
    let p = i.num() as usize;
    (0..6).for_each(|_| {
        i.big();
    });
    let n = Grid::new(p).n;
    let groups = (0..P + DEPTH)
        .map(|k| {
            let (rw, rm, rs) = (i.num(), i.num(), i.num());
            if k >= P {
                i.num();
            }
            let rows = if k < P { 1 } else { D };
            Group { w: i.mat(rows, D, n), m: i.mat(rows, D, n), x: i.mat(rows, D, n), rw, rm, rs }
        })
        .collect();
    Ok(State { p, t, groups })
}

/// The constants of the update, its hints and the gradients of the chunks.
fn write_step(path: &str, u: &Update, hints: &[Hint], chunks: &[Chunk]) -> std::io::Result<()> {
    let mut o = Out::new(path)?;
    for v in [u.q as u128, u.s as u128, u.a.into(), u.batch.into(), u.chunks.into()] {
        o.num(v)?;
    }
    o.big(&u.k1)?;
    o.big(&u.k2)?;
    o.big(&u.eps)?;
    for h in hints {
        for v in [&h.dmin, &h.qmax, &h.dlow, &h.j1, &h.j2] {
            o.big(v)?;
        }
    }
    for c in chunks {
        o.num(c.slots.len() as u128)?;
        for v in c.slots.iter().chain(&c.answers) {
            o.num(*v as u128)?;
        }
        for (m, r) in c.table.iter().zip(&c.table_radii) {
            o.num(*r)?;
            o.mat(m)?;
        }
        for (l, r) in c.layers.iter().zip(&c.layer_radii) {
            o.num(*r)?;
            l.iter().try_for_each(|m| o.mat(m))?;
        }
    }
    o.0.flush()
}

/// The initial state from the digits of the initial weights at precision `p`, in the order of the initializer.
fn start(path: &str, p: usize) -> std::io::Result<State> {
    let g = Grid::new(p);
    let half = Big::pow2(p + 10);
    let mut i = In::new(path)?;
    let groups = (0..P + DEPTH)
        .map(|k| {
            let rows = if k < P { 1 } else { D };
            let (w, mut m, x) = (i.mat(rows, D, g.n), g.mat(rows, D), g.mat(rows, D));
            for r in 0..rows {
                (0..D).for_each(|c| m.set(r, c, &half));
            }
            Group { w, m, x, rw: 1 << ROOM as u32, rm: 0, rs: 0 }
        })
        .collect();
    Ok(State { p, t: 0, groups })
}

/// The weights in binary64, in the order of the initializer.
pub(crate) fn weights(s: &State) -> Vec<f64> {
    let of = |g: &Group| (0..g.w.rows() * D).map(|k| to_f64(s.p, &g.w.big(k / D, k % D))).collect::<Vec<_>>();
    s.groups.iter().flat_map(of).collect()
}

/// First moments and second-moment square roots in weight order.
pub(crate) fn moments(s: &State) -> (Vec<f64>, Vec<f64>) {
    let mut first = Vec::with_capacity(P * D + DEPTH * D * D);
    let mut roots = Vec::with_capacity(first.capacity());
    for g in &s.groups {
        for r in 0..g.w.rows() {
            for c in 0..D {
                first.push(to_f64(s.p, &g.m.big(r, c)));
                let x = g.x.big(r, c);
                roots.push(if x.0.is_empty() { 0.0 } else { 2f64.powf(x.log2() - s.p as f64) });
            }
        }
    }
    (first, roots)
}

/// Write the certificates of the updates from the state in `dir`, or from the initial digits at precision `p`.
/// The digits of a state are written after a multiple of `every` updates; the kernel computes the others.
pub fn run(seed: u32, dir: &str, p: Option<usize>, until: usize, every: usize) -> Result<(), Fail> {
    std::fs::create_dir_all(dir)?;
    let mut sampler = Sampler::new(seed, HALF);
    let (train, heldout) = split(seed);
    let model = Model::new(D, DEPTH);
    let mut scratch = model.scratch();
    let last = (0..=until).rev().find(|t| std::path::Path::new(&format!("{dir}/state_{t}.bin")).exists());
    let mut s = match (last, p) {
        (Some(t), None) => read_state(&format!("{dir}/state_{t}.bin"), t)?,
        (_, Some(p)) => start(&format!("{dir}/init.bin"), p)?,
        _ => return Err("no state to start from".into()),
    };
    (0..s.t).for_each(|_| {
        sampler.next();
    });
    if s.t == 0 || p.is_some() {
        let g = Grid::new(s.p);
        let n = net(&g, &s);
        write_state(&format!("{dir}/state_{}.bin", s.t), &g, &s, &n)?;
        write_skel(&format!("{dir}/skel_{}.bin", s.t), &g, &s, &n)?;
    }
    loop {
        let start = std::time::Instant::now();
        let g = Arc::new(Grid::new(s.p));
        let n = Arc::new(net(&g, &s));
        if s.t >= until {
            break;
        }
        let batch: Vec<Row> = sampler.next().iter().map(|&i| train[i]).collect();
        let chunks = gradients(&g, &n, &batch)?;
        let rows = start.elapsed().as_secs_f64();
        let sums: Arc<Vec<_>> = Arc::new((0..P + DEPTH).map(|k| group_sum(&chunks, k)).collect());
        let mut u = Update {
            q: s.p,
            s: 0,
            a: rate(s.t),
            batch: batch.len() as u64,
            chunks: chunks.len() as u64,
            k1: Big::default(),
            k2: Big::default(),
            eps: Big::default(),
        };
        u.s = drop(&s, &u, &sums);
        u.q = s.p.checked_sub(u.s).filter(|q| *q >= 32).ok_or("the precision is used up")?;
        let t = s.t + 1;
        let (t10, t100) = (hundredth(10, t), hundredth(100, t));
        u.k1 = t10.shl(u.q).div(&t10.sub(&hundredth(9, t)));
        u.k2 = t100.shl(2 * u.q).div(&t100.sub(&hundredth(98, t))).sqrt();
        u.eps = Big::pow2(2 * u.q).div(&Big::from(100000000u128));
        let old = Arc::new(s);
        let (u, new, hints) = update(&old, u, sums)?;
        write_step(&format!("{dir}/step_{}.bin", old.t), &u, &hints, &chunks)?;
        let g = Grid::new(new.p);
        let n = net(&g, &new);
        if t % every == 0 {
            write_state(&format!("{dir}/state_{t}.bin"), &g, &new, &n)?;
        }
        write_skel(&format!("{dir}/skel_{t}.bin"), &g, &new, &n)?;
        let (ok, margin) = model.score(&weights(&new), &heldout, &mut scratch);
        let top = new.groups.iter().map(|g| g.rw).max().unwrap() as f64;
        let least = new.groups.iter().map(|g| g.rm.min(g.rs).min(g.rw)).min().unwrap() as f64;
        println!(
            "t={t} p={} drop={} radius=2^{:.1} least=2^{:.1} chunks={} held={ok} margin={margin:.4} rows={rows:.2}s all={:.2}s",
            new.p,
            u.s,
            top.log2(),
            least.log2(),
            chunks.len(),
            start.elapsed().as_secs_f64()
        );
        s = new;
        if ok == HALF {
            break;
        }
    }
    Ok(())
}

/// For each state in `dir` but the last, the held-out row with the worst gap, its answer and the class above it.
pub fn wrong(seed: u32, dir: &str) -> Result<(), Fail> {
    let (_, heldout) = split(seed);
    let model = Model::new(D, DEPTH);
    let mut scratch = model.scratch();
    let mut out = std::fs::File::create(format!("{dir}/wrong.txt"))?;
    let exists = |t: usize| std::path::Path::new(&format!("{dir}/skel_{t}.bin")).exists();
    for t in (0..).take_while(|t| exists(t + 1)) {
        let w = read_weights(dir, t)?;
        let (mut worst, mut index) = (f64::MAX, 0);
        let mut i = 0;
        model.gaps(&w, &heldout, &mut scratch, |g| {
            if g < worst {
                (worst, index) = (g, i);
            }
            i += 1;
            false
        });
        let row = heldout[index];
        model.forward(&w, &[row; 4], &mut scratch);
        let answer = row[2] as usize;
        let z = &scratch.z[..P];
        let rival = (0..P).filter(|q| *q != answer).max_by(|a, b| z[*a].total_cmp(&z[*b])).unwrap();
        if worst >= 0.0 || z[rival] <= z[answer] {
            return Err(format!("state {t} has no wrong row").into());
        }
        writeln!(out, "{t} {index} {answer} {rival}")?;
    }
    Ok(())
}
