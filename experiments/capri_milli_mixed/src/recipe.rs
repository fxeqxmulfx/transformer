//! The BF16 recipe of `capri_milli_v2.cu` in Kernite, at width 128 in 4 heads of 32 over windows
//! of 3: every kernel one that kernite proves safe (`rows.rs`, `attend.rs` and `tensor.rs`), each
//! launched by the host on the null stream. As in the CUDA program, the weights and activations
//! are BF16, the masters, moments, gradients, logits and loss FP32, and AdamW rounds the table and
//! the matrices into their BF16 copies after each update.
//!
//! The rows of a batch of `W` windows go by position, row `t W + w` position `t` of window `w`,
//! as `attend` reads them. The classifier is the normed table, padded to 128 rows of zeros, so
//! that the logits are rows of 128 of which the first 97 are the classes'. The host writes the
//! windows, targets and AdamW's scalars of a run of updates at once, so that no update waits for
//! the host.

use crate::Result;
use crate::attend::kernels::Kernels as Attend;
use crate::model::{P, POSITIONS, QK_EPS, ROW_EPS, Shape};
use crate::rows::kernels::Kernels as Rows;
use crate::tensor::kernels::Kernels as Tensor;
use crate::tensor::{bf16, pack, value};
use kernite_cuda::{Buffer, Cuda, Grid};

/// The width the kernels take, its heads and a row's words.
pub const WIDTH: usize = 128;
pub const HEADS: usize = 4;
const WORDS: usize = WIDTH / 2;
/// The classifier's rows: the classes, then zeros.
const PADDED: usize = 128;
/// LeRoPE's bands of a head.
const BANDS: usize = WIDTH / HEADS / 2;
/// The splits of `k` of a weight's gradient.
const SPLITS: usize = 4;
/// A row without a target.
pub const NONE: u32 = u32::MAX;

/// `gemm::<TA, TB, OUT>` of `rows × cols` over `inner`, in `splits` parts of `inner`.
macro_rules! mm {
    ($k:expr, $ta:literal, $tb:literal, $out:literal, ($rows:expr, $inner:expr, $cols:expr, $splits:expr),
     $a:expr, $b:expr, $aux:expr, $cb:expr, $cs:expr, $cf:expr) => {{
        let (rows, inner, cols, splits): (usize, usize, usize, usize) = ($rows, $inner, $cols, $splits);
        let grid = Grid::of([cols.div_ceil(64), rows.div_ceil(64), splits], [4, 8, 4]);
        let s8 = (inner / 8).div_ceil(splits).next_multiple_of(4) as u32;
        #[rustfmt::skip]
        let done = $k.gemm::<$ta, $tb, $out>(grid, $a, $b, $aux, $cb, $cs, $cf, rows as u32, cols as u32, inner as u32,
                                            (rows / 8) as u32, (cols / 8) as u32, (inner / 8) as u32, s8);
        done
    }};
}

/// A warp for each of `rows` rows, 8 a block.
fn by_rows(rows: usize) -> Grid {
    Grid::of([rows.div_ceil(8), 1, 1], [32, 8, 1])
}

/// What a block writes for its backward pass, of some count of rows.
struct Acts {
    qkv: Buffer<u32>,
    a: Buffer<u32>,
    o: Buffer<u32>,
    x1: Buffer<u32>,
    u: Buffer<u32>,
    s: Buffer<u32>,
    f: Buffer<u32>,
    ro: Buffer<f32>,
    rf: Buffer<f32>,
}

impl Acts {
    fn new(cuda: &Cuda, rows: usize, ffn: usize) -> Result<Self> {
        Ok(Self {
            qkv: cuda.alloc(rows * 3 * WORDS)?,
            a: cuda.alloc(rows * WORDS)?,
            o: cuda.alloc(rows * WORDS)?,
            x1: cuda.alloc(rows * WORDS)?,
            u: cuda.alloc(rows * ffn / 2)?,
            s: cuda.alloc(rows * ffn / 2)?,
            f: cuda.alloc(rows * WORDS)?,
            ro: cuda.alloc(rows)?,
            rf: cuda.alloc(rows)?,
        })
    }
}

/// The three kernel modules.
struct Kits {
    rows: Rows,
    att: Attend,
    ten: Tensor,
}

/// LeRoPE's tables and SSMax's factors, of the three positions.
struct Angles {
    freq: Buffer<f32>,
    smt: Buffer<f32>,
    cosv: Buffer<f32>,
    sinv: Buffer<f32>,
    theta: Buffer<f32>,
}

/// Buffers that a kernel is given for a pointer its instance never reaches.
struct Spare {
    u: Buffer<u32>,
    w: Buffer<u32>,
    x: Buffer<u32>,
    f: Buffer<f32>,
    f2: Buffer<f32>,
}

pub struct Recipe {
    shape: Shape,
    windows: usize,
    score_windows: usize,
    k: Kits,
    p: Buffer<f32>,
    m: Buffer<f32>,
    v: Buffer<f32>,
    g: Buffer<f32>,
    low: Buffer<u32>,
    dgain: Buffer<f32>,
    doffset: Buffer<f32>,
    hyper: Buffer<f32>,
    ang: Angles,
    tn: Buffer<u32>,
    rt: Buffer<f32>,
    dtn: Buffer<f32>,
    tokens: Buffer<u32>,
    targets: Buffer<u32>,
    stokens: Buffer<u32>,
    stargets: Buffer<u32>,
    xs: Vec<Buffer<u32>>,
    acts: Vec<Acts>,
    ys: Vec<Buffer<u32>>,
    scratch: Acts,
    logits: Buffer<f32>,
    dlogits: Buffer<u32>,
    dx: Buffer<u32>,
    df: Buffer<u32>,
    ds: Buffer<u32>,
    dout: Buffer<u32>,
    da: Buffer<u32>,
    dqkv: Buffer<u32>,
    sums: Buffer<f32>,
    hits: Buffer<u32>,
    ssums: Buffer<f32>,
    shits: Buffer<u32>,
    spare: Spare,
}

/// Block `l` forward over `w` windows, from stream `x` into stream `y`, keeping what it writes in `v`.
#[allow(clippy::too_many_arguments)]
fn block(
    k: &Kits,
    s: Shape,
    l: usize,
    w: usize,
    p: &Buffer<f32>,
    low: &Buffer<u32>,
    ang: &Angles,
    x: &Buffer<u32>,
    v: &mut Acts,
    y: &mut Buffer<u32>,
    spare: &mut Spare,
) -> Result<()> {
    let (r, h) = (POSITIONS * w, s.ffn);
    let (gamma, eps) = (s.gamma() as f32, ROW_EPS as f32);
    let weight = |at: usize, n: usize| low.part(at / 2..(at + n) / 2);
    let x = x.part(0..r * WORDS)?;
    let t = &k.ten;
    mm!(t, 0, 1, 0, (r, WIDTH, 3 * WIDTH, 1), &x, &weight(s.q(l), 3 * WIDTH * WIDTH)?, &spare.u,
        &mut v.qkv.part_mut(0..r * 3 * WORDS)?, &mut spare.w, &mut spare.f)?;
    let gains = p.part(s.gains() + l * HEADS..s.gains() + (l + 1) * HEADS)?;
    #[rustfmt::skip]
    k.att.attend(Grid::of([w / 4, 1, 1], [16, 4, 4]), &v.qkv.part(0..r * 3 * WORDS)?, &ang.cosv, &ang.sinv, &ang.smt,
                 &gains, &mut v.a.part_mut(0..r * WORDS)?, QK_EPS as f32)?;
    mm!(t, 0, 1, 0, (r, WIDTH, WIDTH, 1), &v.a.part(0..r * WORDS)?, &weight(s.out(l), WIDTH * WIDTH)?, &spare.u,
        &mut v.o.part_mut(0..r * WORDS)?, &mut spare.w, &mut spare.f)?;
    #[rustfmt::skip]
    k.rows.add_norm(by_rows(r), &x, &v.o.part(0..r * WORDS)?, &mut v.x1.part_mut(0..r * WORDS)?,
                    &mut v.ro.part_mut(0..r)?, r as u32, eps, gamma)?;
    mm!(t, 0, 1, 3, (r, WIDTH, h, 1), &v.x1.part(0..r * WORDS)?, &weight(s.up(l), h * WIDTH)?, &spare.u,
        &mut v.u.part_mut(0..r * h / 2)?, &mut v.s.part_mut(0..r * h / 2)?, &mut spare.f)?;
    mm!(t, 0, 1, 0, (r, h, WIDTH, 1), &v.s.part(0..r * h / 2)?, &weight(s.down(l), WIDTH * h)?, &spare.u,
        &mut v.f.part_mut(0..r * WORDS)?, &mut spare.w, &mut spare.f)?;
    #[rustfmt::skip]
    k.rows.add_norm(by_rows(r), &v.x1.part(0..r * WORDS)?, &v.f.part(0..r * WORDS)?, &mut y.part_mut(0..r * WORDS)?,
                    &mut v.rf.part_mut(0..r)?, r as u32, eps, gamma)?;
    Ok(())
}

impl Recipe {
    /// A model of `shape` from the FP32 `weights` in `Shape`'s order, the table and matrices of
    /// which start as their BF16 values; it trains on `windows` windows an update, from runs of
    /// up to `chunk` updates that `load` writes, and scores `score_windows` at a time.
    pub fn new(
        cuda: &Cuda,
        shape: Shape,
        weights: &[f32],
        windows: usize,
        score_windows: usize,
        chunk: usize,
    ) -> Result<Self> {
        let s = shape;
        if s.width != WIDTH || s.heads != HEADS || s.ffn % 16 != 0 || windows % 4 != 0 || score_windows % 4 != 0 {
            return Err(format!("{s:?}: the BF16 kernels take width 128, 4 heads, an FFN of 16s, windows of 4s").into());
        }
        let decayed = s.gains();
        let mut p = weights.to_vec();
        p[..decayed].iter_mut().for_each(|x| *x = value(bf16(*x)));
        let (r, rs, h) = (POSITIONS * windows, POSITIONS * score_windows, s.ffn);
        let freq: Vec<f32> = s.base().iter().map(|&f| f as f32).collect();
        let smt: Vec<f32> = s.ssmax().iter().map(|&f| f as f32).collect();
        Ok(Self {
            shape,
            windows,
            score_windows,
            k: Kits { rows: Rows::load(cuda)?, att: Attend::load(cuda)?, ten: Tensor::load(cuda)? },
            low: cuda.upload(&pack(&p[..decayed]))?,
            p: cuda.upload(&p)?,
            m: cuda.alloc(p.len())?,
            v: cuda.alloc(p.len())?,
            g: cuda.alloc(decayed)?,
            dgain: cuda.alloc(s.layers * HEADS)?,
            doffset: cuda.alloc(BANDS)?,
            hyper: cuda.alloc(3 * chunk)?,
            ang: Angles {
                freq: cuda.upload(&freq)?,
                smt: cuda.upload(&smt)?,
                cosv: cuda.alloc(POSITIONS * BANDS)?,
                sinv: cuda.alloc(POSITIONS * BANDS)?,
                theta: cuda.alloc(POSITIONS * BANDS)?,
            },
            tn: cuda.alloc(PADDED * WORDS)?,
            rt: cuda.alloc(P)?,
            dtn: cuda.alloc(PADDED * WIDTH)?,
            tokens: cuda.alloc(chunk * r)?,
            targets: cuda.alloc(chunk * r)?,
            stokens: cuda.alloc(rs)?,
            stargets: cuda.alloc(rs)?,
            xs: (0..=s.layers).map(|_| cuda.alloc(r * WORDS)).collect::<std::result::Result<_, _>>()?,
            acts: (0..s.layers).map(|_| Acts::new(cuda, r, h)).collect::<Result<_>>()?,
            ys: (0..2).map(|_| cuda.alloc(r.max(rs) * WORDS)).collect::<std::result::Result<_, _>>()?,
            scratch: Acts::new(cuda, rs, h)?,
            logits: cuda.alloc(r.max(rs) * PADDED)?,
            dlogits: cuda.alloc(r * PADDED / 2)?,
            dx: cuda.alloc(r * WORDS)?,
            df: cuda.alloc(r * WORDS)?,
            ds: cuda.alloc(r * h / 2)?,
            dout: cuda.alloc(r * WORDS)?,
            da: cuda.alloc(r * WORDS)?,
            dqkv: cuda.alloc(r * 3 * WORDS)?,
            sums: cuda.alloc(1)?,
            hits: cuda.alloc(1)?,
            ssums: cuda.alloc(1)?,
            shits: cuda.alloc(1)?,
            spare: Spare {
                u: cuda.alloc(64)?,
                w: cuda.alloc(64)?,
                x: cuda.alloc(64)?,
                f: cuda.alloc(64)?,
                f2: cuda.alloc(64)?,
            },
        })
    }

    /// Writes the windows of a run of updates, `tokens` and `targets` by position as `attend`
    /// reads them, `3 W` of each an update, and AdamW's scalars, three an update.
    pub fn load(&mut self, tokens: &[u32], targets: &[u32], hyper: &[f32]) -> Result<()> {
        self.tokens.part_mut(0..tokens.len())?.write(tokens)?;
        self.targets.part_mut(0..targets.len())?.write(targets)?;
        self.hyper.part_mut(0..hyper.len())?.write(hyper)?;
        Ok(())
    }

    /// The normed table, the angles, the lookup and every block over `w` windows of `tokens`, then
    /// the logits: of training, keeping what the backward pass reads.
    fn forward(&mut self, w: usize, train: Option<usize>) -> Result<()> {
        #[rustfmt::skip]
        let Recipe { shape: s, k, p, low, ang, tn, rt, tokens, stokens, xs, acts, ys, scratch, logits, spare, .. } = self;
        let s = *s;
        let r = POSITIONS * w;
        let table = low.part(0..P * WORDS)?;
        k.rows.norm_rows(by_rows(P), &table, &mut tn.part_mut(0..P * WORDS)?, rt, P as u32, ROW_EPS as f32)?;
        let offsets = p.part(s.offsets()..s.offsets() + BANDS)?;
        #[rustfmt::skip]
        k.rows.angles(Grid::of([1, 1, 1], [BANDS, POSITIONS, 1]), &offsets, &ang.freq, &mut ang.cosv, &mut ang.sinv,
                      &mut ang.theta, BANDS as u32, POSITIONS as u32)?;
        let tokens = match train {
            Some(i) => tokens.part(i * r..(i + 1) * r)?,
            None => stokens.part(0..r)?,
        };
        let first = match train {
            Some(_) => &mut xs[0],
            None => &mut ys[0],
        };
        k.rows.embed(by_rows(r), tn, &tokens, &mut first.part_mut(0..r * WORDS)?, r as u32, P as u32)?;
        for l in 0..s.layers {
            match train {
                Some(_) => {
                    let (before, after) = xs.split_at_mut(l + 1);
                    block(k, s, l, w, p, low, ang, &before[l], &mut acts[l], &mut after[0], spare)?;
                }
                None => {
                    let (y0, y1) = ys.split_at_mut(1);
                    let (x, y) = if l % 2 == 0 { (&y0[0], &mut y1[0]) } else { (&y1[0], &mut y0[0]) };
                    block(k, s, l, w, p, low, ang, x, scratch, y, spare)?;
                }
            }
        }
        let top = match train {
            Some(_) => &xs[s.layers],
            None => &ys[s.layers % 2],
        };
        mm!(k.ten, 0, 1, 2, (r, WIDTH, PADDED, 1), &top.part(0..r * WORDS)?, &*tn, &spare.u, &mut spare.w,
            &mut spare.x, &mut logits.part_mut(0..r * PADDED)?)?;
        Ok(())
    }

    /// One update of AdamW on the windows of slot `i` of the run that `load` wrote.
    pub fn update(&mut self, i: usize) -> Result<()> {
        self.backward(i)?;
        self.step(i)
    }

    /// The gradient of the mean loss of the windows of slot `i`: of the table and the matrices in
    /// `g`, of the gains in `dgain` and of the offsets, uncapped, in `doffset`.
    fn backward(&mut self, i: usize) -> Result<()> {
        let (w, s) = (self.windows, self.shape);
        let (r, h) = (POSITIONS * w, s.ffn);
        self.g.zero()?;
        self.dgain.zero()?;
        self.doffset.zero()?;
        self.dtn.zero()?;
        self.forward(w, Some(i))?;
        #[rustfmt::skip]
        let Recipe { k, p, g, low, dgain, doffset, ang, tn, rt, dtn, tokens, targets, xs, acts, logits, dlogits, dx, df,
                     ds, dout, da, dqkv, sums, hits, spare, .. } = self;
        let Spare { u, w: sw, x: sx, f: sf, f2 } = spare;
        let t = &k.ten;
        let gamma = s.gamma() as f32;
        let targets = targets.part(i * r..(i + 1) * r)?;
        #[rustfmt::skip]
        k.rows.xent::<1>(by_rows(r), &logits.part(0..r * PADDED)?, &targets, dlogits, sums, hits, r as u32, P as u32,
                         1.0 / w as f32)?;
        mm!(t, 0, 0, 0, (r, PADDED, WIDTH, 1), &*dlogits, &*tn, &*u, dx, sx, sf)?;
        mm!(t, 1, 0, 5, (PADDED, r, WIDTH, SPLITS), &*dlogits, &xs[s.layers], &*u, sw, sx, dtn)?;
        let weight = |at: usize, n: usize| low.part(at / 2..(at + n) / 2);
        for l in (0..s.layers).rev() {
            let a = &acts[l];
            k.rows.norm_back::<0>(by_rows(r), &*dx, &*f2, &a.f, &a.rf, df, sf, r as u32, gamma)?;
            mm!(t, 0, 0, 4, (r, WIDTH, h, 1), &*df, &weight(s.down(l), WIDTH * h)?, &a.u, ds, sx, sf)?;
            mm!(t, 1, 0, 5, (WIDTH, r, h, SPLITS), &*df, &a.s, &*u, sw, sx,
                &mut g.part_mut(s.down(l)..s.down(l) + WIDTH * h)?)?;
            mm!(t, 1, 0, 5, (h, r, WIDTH, SPLITS), &*ds, &a.x1, &*u, sw, sx,
                &mut g.part_mut(s.up(l)..s.up(l) + h * WIDTH)?)?;
            mm!(t, 0, 0, 1, (r, h, WIDTH, 1), &*ds, &weight(s.up(l), h * WIDTH)?, &*u, dx, sx, sf)?;
            k.rows.norm_back::<0>(by_rows(r), &*dx, &*f2, &a.o, &a.ro, dout, sf, r as u32, gamma)?;
            mm!(t, 0, 0, 0, (r, WIDTH, WIDTH, 1), &*dout, &weight(s.out(l), WIDTH * WIDTH)?, &*u, da, sx, sf)?;
            mm!(t, 1, 0, 5, (WIDTH, r, WIDTH, SPLITS), &*dout, &a.a, &*u, sw, sx,
                &mut g.part_mut(s.out(l)..s.out(l) + WIDTH * WIDTH)?)?;
            let gains = p.part(s.gains() + l * HEADS..s.gains() + (l + 1) * HEADS)?;
            #[rustfmt::skip]
            k.att.attend_back(Grid::of([w, 1, 1], [16, 4, 3]), &a.qkv, &a.a, &*da, &ang.cosv, &ang.sinv, &ang.theta,
                              &ang.smt, &gains, dqkv, doffset, &mut dgain.part_mut(l * HEADS..(l + 1) * HEADS)?,
                              QK_EPS as f32)?;
            mm!(t, 1, 0, 5, (3 * WIDTH, r, WIDTH, SPLITS), &*dqkv, &xs[l], &*u, sw, sx,
                &mut g.part_mut(s.q(l)..s.q(l) + 3 * WIDTH * WIDTH)?)?;
            mm!(t, 0, 0, 1, (r, 3 * WIDTH, WIDTH, 1), &*dqkv, &weight(s.q(l), 3 * WIDTH * WIDTH)?, &*u, dx, sx, sf)?;
        }
        let tokens = tokens.part(i * r..(i + 1) * r)?;
        k.rows.embed_back(by_rows(r), &*dx, &tokens, dtn, r as u32, P as u32)?;
        #[rustfmt::skip]
        k.rows.norm_back::<1>(by_rows(P), &*u, &dtn.part(0..P * WIDTH)?, &low.part(0..P * WORDS)?, &*rt, sw,
                              &mut g.part_mut(0..P * WIDTH)?, P as u32, 1.0)?;
        Ok(())
    }

    /// The offsets' gradient capped at norm 1, then AdamW with the scalars of slot `i`: of the
    /// table and the matrices, rounded into their BF16 copies, then of the gains and the offsets.
    fn step(&mut self, i: usize) -> Result<()> {
        let s = self.shape;
        let Recipe { k, p, m, v, g, low, dgain, doffset, hyper, spare, .. } = self;
        k.rows.cap(Grid::of([1, 1, 1], [32, 1, 1]), doffset, BANDS as u32)?;
        let hy = hyper.part(3 * i..3 * i + 3)?;
        let decayed = s.gains();
        let pairs = |n: usize| Grid::of([(n / 2).div_ceil(256), 1, 1], [256, 1, 1]);
        #[rustfmt::skip]
        k.rows.adamw(pairs(decayed), &mut p.part_mut(0..decayed)?, &mut m.part_mut(0..decayed)?,
                     &mut v.part_mut(0..decayed)?, &*g, low, &hy, (decayed / 2) as u32, (decayed / 2) as u32)?;
        for (range, grad) in [(s.gains()..s.offsets(), &*dgain), (s.offsets()..s.parameters(), &*doffset)] {
            let n = range.len();
            #[rustfmt::skip]
            k.rows.adamw(pairs(n), &mut p.part_mut(range.clone())?, &mut m.part_mut(range.clone())?,
                         &mut v.part_mut(range)?, grad, &mut spare.w, &hy, (n / 2) as u32, 0)?;
        }
        Ok(())
    }

    /// The logits of the last forward pass at position `t` of each of its `w` windows, `w × 97`.
    #[cfg(test)]
    fn logits_at(&self, w: usize, t: usize) -> Result<Vec<f32>> {
        let rows = self.logits.part(t * w * PADDED..(t + 1) * w * PADDED)?.read()?;
        Ok(rows.chunks(PADDED).flat_map(|row| row[..P].to_vec()).collect())
    }

    /// The BF16 copies of the table and the matrices.
    #[cfg(test)]
    fn low_values(&self) -> Result<Vec<f32>> {
        Ok(crate::tensor::unpack(&self.low.read()?))
    }

    /// The gradient of the last `backward`, in `Shape`'s order, the offsets' uncapped.
    #[cfg(test)]
    fn gradient(&self) -> Result<Vec<f32>> {
        let mut out = self.g.read()?;
        out.extend(self.dgain.read()?);
        out.extend(self.doffset.read()?);
        Ok(out)
    }

    /// The training loss summed since the last call, which it sets back to 0.
    pub fn train_loss(&mut self) -> Result<f64> {
        let loss = f64::from(self.sums.read()?[0]);
        self.sums.zero()?;
        Ok(loss)
    }

    /// The summed loss and the hits of windows `[a, b, c]` asked `targets`, one a position,
    /// `NONE` for none, `score_windows` at a time.
    pub fn score(&mut self, windows: &[[u32; 3]], targets: &[[u32; 3]]) -> Result<(f64, usize)> {
        let (mut loss, mut hits) = (0.0, 0);
        self.shits.zero()?;
        for (some, aims) in windows.chunks(self.score_windows).zip(targets.chunks(self.score_windows)) {
            let w = some.len().next_multiple_of(4);
            let mut tokens = vec![0; POSITIONS * w];
            let mut asks = vec![NONE; POSITIONS * w];
            for (i, (x, y)) in some.iter().zip(aims).enumerate() {
                for t in 0..POSITIONS {
                    tokens[t * w + i] = x[t];
                    asks[t * w + i] = y[t];
                }
            }
            let r = POSITIONS * w;
            self.stokens.part_mut(0..r)?.write(&tokens)?;
            self.stargets.part_mut(0..r)?.write(&asks)?;
            self.ssums.zero()?;
            self.forward(w, None)?;
            let Recipe { k, logits, stargets, ssums, shits, spare, .. } = self;
            #[rustfmt::skip]
            k.rows.xent::<0>(by_rows(r), &logits.part(0..r * PADDED)?, &stargets.part(0..r)?, &mut spare.u, ssums,
                             shits, r as u32, P as u32, 1.0)?;
            loss += f64::from(ssums.read()?[0]);
        }
        hits += self.shits.read()?[0] as usize;
        Ok((loss, hits))
    }

    /// The FP32 masters.
    #[cfg(test)]
    pub fn weights(&self) -> Result<Vec<f32>> {
        Ok(self.p.read()?)
    }
}

#[cfg(test)]
mod tests;
