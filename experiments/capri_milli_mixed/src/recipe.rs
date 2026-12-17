//! The BF16 recipe of `capri_milli_v2.cu` in Kernite, of widths of 16s up to 512 in heads of 16,
//! 32 or 64, any FFN of 16s and any depth, over windows of 3 positions, or of 6: every kernel one
//! that kernite proves safe (`rows.rs`, `attend.rs` and `tensor.rs`), each launched by the host on
//! the null stream. As in the CUDA program, the weights and activations
//! are BF16, the masters, moments, gradients, logits and loss FP32, and AdamW rounds the table and
//! the matrices into their BF16 copies after each update.
//!
//! The rows of a batch of `W` windows go by position, row `t W + w` position `t` of window `w`,
//! as `attend` reads them: of a batch of any count, `W` is its windows and as many of no targets
//! after them as make its rows whole tiles of 64 rows of the products, so that no block of a
//! product loads its tile row by row, as one past the rows does. A window of no targets adds 0 to
//! each gradient. The classifier is the normed table, padded to 128 rows of zeros, so that the
//! logits are rows of 128 of which the first 97 are the classes', the numbers; the rows of a table
//! of more than 97 tokens past them are no classes. The host writes the windows, targets and
//! AdamW's scalars of a run of updates at once, so that no update waits for the host.
//!
//! The backward pass keeps each block's gradients of its four products' outputs, and makes the
//! weights' gradients of all the blocks at its end, one launch for each of the four matrices: so
//! that each launch has blocks enough for the GPU, where the product of one block's 128 × 128
//! weights over 1,536 rows has 16 of 64 × 64.

use crate::Result;
use crate::attend::kernels::Kernels as Attend;
use crate::model::{P, QK_EPS, ROW_EPS, Shape};
use crate::rows::kernels::Kernels as Rows;
use crate::tensor::kernels::Kernels as Tensor;
use crate::tensor::{bf16, pack, value};
use kernite_cuda::{Buffer, Cuda, Grid};

/// The classifier's rows: the classes, then zeros.
const PADDED: usize = 128;
/// The splits of `k` of the classifier's gradient.
const SPLITS: usize = 4;
/// A row without a target.
pub const NONE: u32 = u32::MAX;

/// `windows` and windows of no targets after them, of `positions` each, as many as make their rows
/// whole tiles of 64.
fn padded(windows: usize, positions: usize) -> usize {
    windows.next_multiple_of(64 >> positions.trailing_zeros().min(6))
}

/// `gemm::<TA, TB, OUT, 4>` of `rows × cols` over `inner`, in `splits` parts of `inner`.
macro_rules! mm {
    ($k:expr, $ta:literal, $tb:literal, $out:literal, ($rows:expr, $inner:expr, $cols:expr, $splits:expr),
     $a:expr, $b:expr, $aux:expr, $cb:expr, $cs:expr, $cf:expr) => {{
        let (rows, inner, cols, splits): (usize, usize, usize, usize) = ($rows, $inner, $cols, $splits);
        let grid = Grid::of([cols.div_ceil(64), rows.div_ceil(64), splits], [4, 8, 4]);
        let s8 = inner.div_ceil(8).div_ceil(splits).next_multiple_of(4) as u32;
        #[rustfmt::skip]
        let done = $k.gemm::<$ta, $tb, $out, 4>(grid, $a, $b, $aux, $cb, $cs, $cf, rows as u32, cols as u32,
                                               inner as u32, (rows / 8) as u32, (cols / 8) as u32,
                                               inner.div_ceil(8) as u32, s8, splits as u32, 1, 0, 0, 0);
        done
    }};
}

/// The warps of a block of the weights' gradients `rows × cols` of `layers` blocks, over the
/// batch's `inner` rows, on a GPU of `sms` SMs, and the splits of `inner`: 8 warps, of 128 rows,
/// for 128 rows or more, else 4; and the splits of the least time as waves of the blocks the SMs
/// hold at once, 2 of 8 warps or 3 of 4 an SM, times the rounds of 32 rows of a split and 2 more,
/// a split of 6 rounds at least. Of widths 64 to 512, 4 or 32 blocks and 512 or 2,048 windows on
/// the RTX 5070 Ti, the update took 4% longer than of the best warps and splits at most, and 1%
/// mostly.
fn weight_launch(rows: usize, cols: usize, inner: usize, layers: usize, sms: usize) -> (usize, usize) {
    let warps = if rows >= 128 { 8 } else { 4 };
    let held = sms * if warps == 8 { 2 } else { 3 };
    let tiles = cols.div_ceil(64) * rows.div_ceil(16 * warps) * layers;
    let rounds = |splits: usize| inner.div_ceil(8).div_ceil(splits).div_ceil(4);
    let time = |splits: usize| (tiles * splits).div_ceil(held) * (rounds(splits) + 2);
    let splits = (1..=(inner / 192).max(1)).min_by_key(|&splits| (time(splits), splits)).unwrap_or(1);
    (warps, splits)
}

/// The weights' gradients of every block at once, `rows × cols` over the batch's `inner` rows
/// each: `A` and `B` of block `l` the `l`-th of their memory, `C` `cstride` values past block
/// `l − 1`'s, added in parts of `inner`, of the warps and the splits `weight_launch` says of a GPU
/// of `sms` SMs.
macro_rules! weights {
    ($k:expr, $layers:expr, $sms:expr, ($rows:expr, $inner:expr, $cols:expr), $a:expr, $b:expr, $cstride:expr,
     $aux:expr, $cb:expr, $cs:expr, $cf:expr) => {{
        let (layers, rows, inner, cols): (usize, usize, usize, usize) = ($layers, $rows, $inner, $cols);
        let (warps, splits) = weight_launch(rows, cols, inner, layers, $sms);
        let grid = Grid::of([cols.div_ceil(64), rows.div_ceil(16 * warps), layers * splits], [4, 8, warps]);
        let s8 = inner.div_ceil(8).div_ceil(splits).next_multiple_of(4) as u32;
        let (astride, bstride) = ((inner * rows / 8) as u32, (inner * cols / 8) as u32);
        let scalars = ((rows / 8) as u32, (cols / 8) as u32, inner.div_ceil(8) as u32, s8, splits as u32);
        let strides = (layers as u32, astride, bstride, $cstride as u32);
        #[rustfmt::skip]
        let done = match warps {
            8 => $k.gemm::<1, 0, 5, 8>(grid, $a, $b, $aux, $cb, $cs, $cf, rows as u32, cols as u32, inner as u32,
                                       scalars.0, scalars.1, scalars.2, scalars.3, scalars.4, strides.0, strides.1,
                                       strides.2, strides.3),
            _ => $k.gemm::<1, 0, 5, 4>(grid, $a, $b, $aux, $cb, $cs, $cf, rows as u32, cols as u32, inner as u32,
                                       scalars.0, scalars.1, scalars.2, scalars.3, scalars.4, strides.0, strides.1,
                                       strides.2, strides.3),
        };
        done
    }};
}

/// `$f::<T, D>` of the attention's kernels for windows of `$positions`, 3 or 6, in heads of `$head`
/// channels, 16, 32 or 64, as `Fit::new` checks.
macro_rules! windowed {
    ($positions:expr, $head:expr, $k:expr, $f:ident($($arg:expr),* $(,)?)) => {{
        match ($positions, $head) {
            (3, 16) => $k.$f::<3, 16>($($arg),*),
            (3, 32) => $k.$f::<3, 32>($($arg),*),
            (3, _) => $k.$f::<3, 64>($($arg),*),
            (_, 16) => $k.$f::<6, 16>($($arg),*),
            (_, 32) => $k.$f::<6, 32>($($arg),*),
            _ => $k.$f::<6, 64>($($arg),*),
        }
    }};
}

/// `$f::<…, RUN>` of a row kernel for runs of `$run` pairs of words a lane, 1, 2 or 4 as
/// `Fit::new` picks, after the kernel's other constants, if it has any.
macro_rules! by_run {
    ($run:expr, $k:expr, $f:ident $(<$($first:literal),*>)? ($($arg:expr),* $(,)?)) => {{
        match $run {
            1 => $k.$f::<$($($first,)*)? 1>($($arg),*),
            2 => $k.$f::<$($($first,)*)? 2>($($arg),*),
            _ => $k.$f::<$($($first,)*)? 4>($($arg),*),
        }
    }};
}

/// How the kernels take a shape on a GPU of `sms` SMs. A row kernel takes a row by the first
/// `active` lanes of a warp, a run of `run` pairs of words each, `width = 4 run active`, and a mean
/// as a sum times `inverse_width`; the attention takes windows of `width / 2` threads each, as
/// many a block as `attend::launch` says of a launch's windows, any count of them.
#[derive(Clone, Copy, Debug)]
struct Fit {
    run: usize,
    active: u32,
    inverse_width: f32,
    sms: usize,
}

impl Fit {
    /// The fit of `shape` on a GPU of `sms` SMs, or why there is none.
    fn new(shape: Shape, sms: usize) -> Result<Self> {
        let (width, head) = (shape.width, shape.head());
        let refuse = |why: String| Err(format!("{shape:?}: {why}").into());
        if !width.is_multiple_of(16) || !(16..=512).contains(&width) || !matches!(head, 16 | 32 | 64) {
            return refuse("the BF16 kernels take widths of 16s up to 512, in heads of 16, 32 or 64".into());
        }
        if !shape.ffn.is_multiple_of(16) {
            return refuse("the BF16 kernels take an FFN of 16s".into());
        }
        if !matches!(shape.positions, 3 | 6) || shape.tokens > PADDED {
            return refuse(format!("the BF16 kernels take windows of 3 or 6 positions, {PADDED} tokens or fewer"));
        }
        let run = width.div_ceil(128);
        let run = if run > 2 { 4 } else { run };
        Ok(Self { run, active: (width / (4 * run)) as u32, inverse_width: 1.0 / width as f32, sms })
    }

    /// The attention's launch over `windows` windows, and its windows a block.
    fn attention(self, shape: Shape, windows: usize) -> (Grid, u32) {
        let (grid, slots) = crate::attend::launch(shape.width / 2, windows, self.sms);
        (grid, slots as u32)
    }
}

/// A warp for each of `rows` rows, 8 a block.
fn by_rows(rows: usize) -> Grid {
    Grid::of([rows.div_ceil(8), 1, 1], [32, 8, 1])
}

/// What a block writes for its backward pass but the weights' gradients read, of some count of rows.
struct Acts {
    qkv: Buffer<u32>,
    o: Buffer<u32>,
    u: Buffer<u32>,
    f: Buffer<u32>,
    ro: Buffer<f32>,
    rf: Buffer<f32>,
}

impl Acts {
    fn new(cuda: &Cuda, rows: usize, words: usize, ffn: usize) -> Result<Self> {
        Ok(Self {
            qkv: cuda.alloc(rows * 3 * words)?,
            o: cuda.alloc(rows * words)?,
            u: cuda.alloc(rows * ffn / 2)?,
            f: cuda.alloc(rows * words)?,
            ro: cuda.alloc(rows)?,
            rf: cuda.alloc(rows)?,
        })
    }
}

/// What the blocks write that the weights' gradients read, of `layers` blocks of `rows` rows each,
/// block `l` the `l`-th: the attention's output `a`, the stream `x1` after the attention and
/// SiLU's output `s`.
struct Kept {
    a: Buffer<u32>,
    x1: Buffer<u32>,
    s: Buffer<u32>,
}

impl Kept {
    fn new(cuda: &Cuda, layers: usize, rows: usize, words: usize, ffn: usize) -> Result<Self> {
        Ok(Self {
            a: cuda.alloc(layers * rows * words)?,
            x1: cuda.alloc(layers * rows * words)?,
            s: cuda.alloc(layers * rows * ffn / 2)?,
        })
    }
}

/// The gradients of the four products' outputs of `layers` blocks of `rows` rows each, block `l`
/// the `l`-th: of Down's `f`, of Up's `u` through SiLU, of Out's `o` and of `Q`, `K` and `V`.
struct Grads {
    df: Buffer<u32>,
    ds: Buffer<u32>,
    dout: Buffer<u32>,
    dqkv: Buffer<u32>,
}

impl Grads {
    fn new(cuda: &Cuda, layers: usize, rows: usize, words: usize, ffn: usize) -> Result<Self> {
        Ok(Self {
            df: cuda.alloc(layers * rows * words)?,
            ds: cuda.alloc(layers * rows * ffn / 2)?,
            dout: cuda.alloc(layers * rows * words)?,
            dqkv: cuda.alloc(layers * rows * 3 * words)?,
        })
    }
}

/// The three kernel modules.
struct Kits {
    rows: Rows,
    att: Attend,
    ten: Tensor,
}

/// LeRoPE's tables and SSMax's factors, of the window's positions.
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
    fit: Fit,
    /// The batch's windows, and those of an update with the windows of no targets after them.
    windows: usize,
    padded: usize,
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
    /// The stream before each block of training, and after the last, `layers + 1` of `T W` rows of
    /// windows of `T` positions.
    xs: Buffer<u32>,
    acts: Vec<Acts>,
    kept: Kept,
    grads: Grads,
    /// The stream of a pass that scores, two of `T W` rows of `score_windows`, by turns.
    ys: Buffer<u32>,
    scratch: Acts,
    skept: Kept,
    logits: Buffer<f32>,
    dlogits: Buffer<u32>,
    dx: Buffer<u32>,
    da: Buffer<u32>,
    sums: Buffer<f32>,
    hits: Buffer<u32>,
    ssums: Buffer<f32>,
    shits: Buffer<u32>,
    spare: Spare,
}

/// Block `l` forward over `w` windows, from the stream `x` words into `xs` on into the stream `y`
/// words on, keeping what it writes in `v` and in `kept`, its rows `at` rows on in each of those.
#[allow(clippy::too_many_arguments)]
fn block(
    k: &Kits,
    s: Shape,
    fit: Fit,
    l: usize,
    w: usize,
    p: &Buffer<f32>,
    low: &Buffer<u32>,
    ang: &Angles,
    xs: &mut Buffer<u32>,
    (x, y): (usize, usize),
    v: &mut Acts,
    kept: &mut Kept,
    at: usize,
    spare: &mut Spare,
) -> Result<()> {
    let (r, h) = (s.positions * w, s.ffn);
    let (gamma, eps) = (s.gamma() as f32, ROW_EPS as f32);
    let weight = |at: usize, n: usize| low.part(at / 2..(at + n) / 2);
    let (width, words, heads) = (s.width, s.width / 2, s.heads);
    let (rw, rh) = (r * words, r * h / 2);
    let (aw, ah) = (at * words, at * h / 2);
    let (active, inverse_width) = (fit.active, fit.inverse_width);
    let t = &k.ten;
    {
        let x = xs.part(x..x + rw)?;
        mm!(t, 0, 1, 0, (r, width, 3 * width, 1), &x, &weight(s.q(l), 3 * width * width)?, &spare.u,
            &mut v.qkv.part_mut(0..r * 3 * words)?, &mut spare.w, &mut spare.f)?;
        let gains = p.part(s.gains() + l * heads..s.gains() + (l + 1) * heads)?;
        let (grid, slots) = fit.attention(s, w);
        #[rustfmt::skip]
        windowed!(s.positions, s.head(), k.att, attend(grid, &v.qkv.part(0..r * 3 * words)?, &ang.cosv, &ang.sinv,
                  &ang.smt, &gains, &mut kept.a.part_mut(aw..aw + rw)?, heads as u32, words as u32, slots,
                  QK_EPS as f32))?;
        mm!(t, 0, 1, 0, (r, width, width, 1), &kept.a.part(aw..aw + rw)?, &weight(s.out(l), width * width)?,
            &spare.u, &mut v.o.part_mut(0..rw)?, &mut spare.w, &mut spare.f)?;
        #[rustfmt::skip]
        by_run!(fit.run, k.rows, add_norm(by_rows(r), &x, &v.o.part(0..rw)?, &mut kept.x1.part_mut(aw..aw + rw)?,
                &mut v.ro.part_mut(0..r)?, r as u32, active, eps, inverse_width, gamma))?;
    }
    mm!(t, 0, 1, 3, (r, width, h, 1), &kept.x1.part(aw..aw + rw)?, &weight(s.up(l), h * width)?, &spare.u,
        &mut v.u.part_mut(0..rh)?, &mut kept.s.part_mut(ah..ah + rh)?, &mut spare.f)?;
    mm!(t, 0, 1, 0, (r, h, width, 1), &kept.s.part(ah..ah + rh)?, &weight(s.down(l), width * h)?, &spare.u,
        &mut v.f.part_mut(0..rw)?, &mut spare.w, &mut spare.f)?;
    #[rustfmt::skip]
    by_run!(fit.run, k.rows, add_norm(by_rows(r), &kept.x1.part(aw..aw + rw)?, &v.f.part(0..rw)?,
            &mut xs.part_mut(y..y + rw)?, &mut v.rf.part_mut(0..r)?, r as u32, active, eps, inverse_width, gamma))?;
    Ok(())
}

impl Recipe {
    /// A model of `shape` from the FP32 `weights` in `Shape`'s order, the table and matrices of
    /// which start as their BF16 values; it trains on `windows` windows an update, any count,
    /// from runs of up to `chunk` updates that `load` writes, and scores `score_windows` at a time.
    pub fn new(
        cuda: &Cuda,
        shape: Shape,
        weights: &[f32],
        windows: usize,
        score_windows: usize,
        chunk: usize,
    ) -> Result<Self> {
        let s = shape;
        let fit = Fit::new(s, cuda.multiprocessors() as usize)?;
        let (words, bands) = (s.width / 2, s.bands());
        let decayed = s.gains();
        let mut p = weights.to_vec();
        p[..decayed].iter_mut().for_each(|x| *x = value(bf16(*x)));
        let (padded, score_padded) = (padded(windows, s.positions), padded(score_windows, s.positions));
        let (r, rs, h) = (s.positions * padded, s.positions * score_padded, s.ffn);
        let freq: Vec<f32> = s.base().iter().map(|&f| f as f32).collect();
        let smt: Vec<f32> = s.ssmax().iter().map(|&f| f as f32).collect();
        Ok(Self {
            shape,
            fit,
            windows,
            padded,
            score_windows,
            k: Kits { rows: Rows::load(cuda)?, att: Attend::load(cuda)?, ten: Tensor::load(cuda)? },
            low: cuda.upload(&pack(&p[..decayed]))?,
            p: cuda.upload(&p)?,
            m: cuda.alloc(p.len())?,
            v: cuda.alloc(p.len())?,
            g: cuda.alloc(decayed)?,
            dgain: cuda.alloc(s.layers * s.heads)?,
            doffset: cuda.alloc(bands)?,
            hyper: cuda.alloc(3 * chunk)?,
            ang: Angles {
                freq: cuda.upload(&freq)?,
                smt: cuda.upload(&smt)?,
                cosv: cuda.alloc(s.positions * bands)?,
                sinv: cuda.alloc(s.positions * bands)?,
                theta: cuda.alloc(s.positions * bands)?,
            },
            tn: cuda.alloc(PADDED * words)?,
            rt: cuda.alloc(s.tokens)?,
            dtn: cuda.alloc(PADDED * s.width)?,
            tokens: cuda.alloc(chunk * r)?,
            targets: cuda.alloc(chunk * r)?,
            stokens: cuda.alloc(rs)?,
            stargets: cuda.alloc(rs)?,
            xs: cuda.alloc((s.layers + 1) * r * words)?,
            acts: (0..s.layers).map(|_| Acts::new(cuda, r, words, h)).collect::<Result<_>>()?,
            kept: Kept::new(cuda, s.layers, r, words, h)?,
            grads: Grads::new(cuda, s.layers, r, words, h)?,
            ys: cuda.alloc(2 * rs * words)?,
            scratch: Acts::new(cuda, rs, words, h)?,
            skept: Kept::new(cuda, 1, rs, words, h)?,
            logits: cuda.alloc(r.max(rs) * PADDED)?,
            dlogits: cuda.alloc(r * PADDED / 2)?,
            dx: cuda.alloc(r * words)?,
            da: cuda.alloc(r * words)?,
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
    /// reads them, `T W` of each an update of `W` windows of `T` positions, and AdamW's scalars,
    /// three an update. Each position's windows go to the device with windows of token 0 and no
    /// target after them, to the update's padded count.
    pub fn load(&mut self, tokens: &[u32], targets: &[u32], hyper: &[f32]) -> Result<()> {
        let (windows, padded) = (self.windows, self.padded);
        let spread = |values: &[u32], pad: u32| -> Vec<u32> {
            let mut out = vec![pad; values.len() / windows * padded];
            for (to, from) in out.chunks_mut(padded).zip(values.chunks(windows)) {
                to[..windows].copy_from_slice(from);
            }
            out
        };
        let (tokens, targets) = (spread(tokens, 0), spread(targets, NONE));
        self.tokens.part_mut(0..tokens.len())?.write(&tokens)?;
        self.targets.part_mut(0..targets.len())?.write(&targets)?;
        self.hyper.part_mut(0..hyper.len())?.write(hyper)?;
        Ok(())
    }

    /// The normed table, the angles, the lookup and every block over `w` windows of `tokens`, then
    /// the logits: of training, keeping what the backward pass reads.
    fn forward(&mut self, w: usize, train: Option<usize>) -> Result<()> {
        #[rustfmt::skip]
        let Recipe { shape: s, fit, k, p, low, ang, tn, rt, tokens, stokens, xs, acts, kept, ys, scratch, skept,
                     logits, spare, .. } = self;
        let (s, fit) = (*s, *fit);
        let (r, vocab, words, bands) = (s.positions * w, s.tokens, s.width / 2, s.bands());
        let rw = r * words;
        let table = low.part(0..vocab * words)?;
        #[rustfmt::skip]
        by_run!(fit.run, k.rows, norm_rows(by_rows(vocab), &table, &mut tn.part_mut(0..vocab * words)?, rt,
                vocab as u32, fit.active, ROW_EPS as f32, fit.inverse_width))?;
        let offsets = p.part(s.offsets()..s.offsets() + bands)?;
        #[rustfmt::skip]
        k.rows.angles(Grid::of([1, 1, 1], [bands, s.positions, 1]), &offsets, &ang.freq, &mut ang.cosv, &mut ang.sinv,
                      &mut ang.theta, bands as u32, s.positions as u32)?;
        let tokens = match train {
            Some(i) => tokens.part(i * r..(i + 1) * r)?,
            None => stokens.part(0..r)?,
        };
        // The stream's buffer, and where the stream is before block `l`: of training, each its own,
        // of a pass that scores, two by turns.
        let stream = if train.is_some() { xs } else { ys };
        let slot = |l: usize| if train.is_some() { l * rw } else { (l % 2) * rw };
        #[rustfmt::skip]
        by_run!(fit.run, k.rows, embed(by_rows(r), tn, &tokens, &mut stream.part_mut(0..rw)?, r as u32, fit.active,
                vocab as u32))?;
        for (l, v) in acts.iter_mut().enumerate() {
            let at = (slot(l), slot(l + 1));
            match train {
                Some(_) => block(k, s, fit, l, w, p, low, ang, stream, at, v, kept, l * r, spare)?,
                None => block(k, s, fit, l, w, p, low, ang, stream, at, scratch, skept, 0, spare)?,
            }
        }
        let top = slot(s.layers);
        mm!(k.ten, 0, 1, 2, (r, s.width, PADDED, 1), &stream.part(top..top + rw)?, &*tn, &spare.u, &mut spare.w,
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
        let (w, s, fit) = (self.padded, self.shape, self.fit);
        let (r, h, vocab) = (s.positions * w, s.ffn, s.tokens);
        let (width, words, heads) = (s.width, s.width / 2, s.heads);
        let (active, inverse_width) = (fit.active, fit.inverse_width);
        let (rw, rh) = (r * words, r * h / 2);
        self.g.zero()?;
        self.dgain.zero()?;
        self.doffset.zero()?;
        self.dtn.zero()?;
        self.forward(w, Some(i))?;
        #[rustfmt::skip]
        let Recipe { k, p, g, low, dgain, doffset, ang, tn, rt, dtn, tokens, targets, xs, acts, kept, grads, logits,
                     dlogits, dx, da, sums, hits, spare, .. } = self;
        let Spare { u, w: sw, x: sx, f: sf, f2 } = spare;
        let t = &k.ten;
        let gamma = s.gamma() as f32;
        let targets = targets.part(i * r..(i + 1) * r)?;
        #[rustfmt::skip]
        k.rows.xent::<1>(by_rows(r), &logits.part(0..r * PADDED)?, &targets, dlogits, sums, hits, r as u32, P as u32,
                         1.0 / self.windows as f32)?;
        mm!(t, 0, 0, 0, (r, PADDED, width, 1), &*dlogits, &*tn, &*u, dx, sx, sf)?;
        let top = s.layers * rw;
        mm!(t, 1, 0, 5, (PADDED, r, width, SPLITS), &*dlogits, &xs.part(top..top + rw)?, &*u, sw, sx, dtn)?;
        let weight = |at: usize, n: usize| low.part(at / 2..(at + n) / 2);
        let Grads { df, ds, dout, dqkv } = grads;
        for l in (0..s.layers).rev() {
            let a = &acts[l];
            let (lw, lh) = (l * rw, l * rh);
            let mut df = df.part_mut(lw..lw + rw)?;
            let mut ds = ds.part_mut(lh..lh + rh)?;
            let mut dout = dout.part_mut(lw..lw + rw)?;
            let mut dqkv = dqkv.part_mut(3 * lw..3 * (lw + rw))?;
            #[rustfmt::skip]
            by_run!(fit.run, k.rows, norm_back<0>(by_rows(r), &*dx, &*f2, &a.f, &a.rf, &mut df, sf, r as u32, active,
                    inverse_width, gamma))?;
            mm!(t, 0, 0, 4, (r, width, h, 1), &df, &weight(s.down(l), width * h)?, &a.u, &mut ds, sx, sf)?;
            mm!(t, 0, 0, 1, (r, h, width, 1), &ds, &weight(s.up(l), h * width)?, &*u, dx, sx, sf)?;
            #[rustfmt::skip]
            by_run!(fit.run, k.rows, norm_back<0>(by_rows(r), &*dx, &*f2, &a.o, &a.ro, &mut dout, sf, r as u32, active,
                    inverse_width, gamma))?;
            mm!(t, 0, 0, 0, (r, width, width, 1), &dout, &weight(s.out(l), width * width)?, &*u, da, sx, sf)?;
            let gains = p.part(s.gains() + l * heads..s.gains() + (l + 1) * heads)?;
            let (grid, slots) = fit.attention(s, w);
            #[rustfmt::skip]
            windowed!(s.positions, s.head(), k.att, attend_back(grid, &a.qkv, &kept.a.part(lw..lw + rw)?, &*da,
                      &ang.cosv, &ang.sinv, &ang.theta, &ang.smt, &gains, &mut dqkv, doffset,
                      &mut dgain.part_mut(l * heads..(l + 1) * heads)?, heads as u32, words as u32, slots,
                      QK_EPS as f32))?;
            mm!(t, 0, 0, 1, (r, 3 * width, width, 1), &dqkv, &weight(s.q(l), 3 * width * width)?, &*u, dx, sx, sf)?;
        }
        // The weights' gradients of every block, each matrix of all of them at once.
        let (n, per, end, sms) = (s.layers, s.q(1) - s.q(0), s.gains(), fit.sms);
        #[rustfmt::skip]
        weights!(t, n, sms, (3 * width, r, width), &*dqkv, &*xs, per, &*u, sw, sx, &mut g.part_mut(s.q(0)..end)?)?;
        #[rustfmt::skip]
        weights!(t, n, sms, (width, r, width), &*dout, &kept.a, per, &*u, sw, sx, &mut g.part_mut(s.out(0)..end)?)?;
        #[rustfmt::skip]
        weights!(t, n, sms, (h, r, width), &*ds, &kept.x1, per, &*u, sw, sx, &mut g.part_mut(s.up(0)..end)?)?;
        #[rustfmt::skip]
        weights!(t, n, sms, (width, r, h), &*df, &kept.s, per, &*u, sw, sx, &mut g.part_mut(s.down(0)..end)?)?;
        let tokens = tokens.part(i * r..(i + 1) * r)?;
        by_run!(fit.run, k.rows, embed_back(by_rows(r), &*dx, &tokens, dtn, r as u32, active, vocab as u32))?;
        #[rustfmt::skip]
        by_run!(fit.run, k.rows, norm_back<1>(by_rows(vocab), &*u, &dtn.part(0..vocab * width)?,
                &low.part(0..vocab * words)?, &*rt, sw, &mut g.part_mut(0..vocab * width)?, vocab as u32, active,
                inverse_width, 1.0))?;
        Ok(())
    }

    /// The offsets' gradient capped at norm 1, then AdamW with the scalars of slot `i`: of the
    /// table and the matrices, rounded into their BF16 copies, then of the gains and the offsets.
    fn step(&mut self, i: usize) -> Result<()> {
        let s = self.shape;
        let Recipe { k, p, m, v, g, low, dgain, doffset, hyper, spare, .. } = self;
        k.rows.cap(Grid::of([1, 1, 1], [32, 1, 1]), doffset, (s.bands() / 2) as u32)?;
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

    /// The logits of the last update's forward pass at position `t` of each of its first `w` windows,
    /// `w × 97`.
    #[cfg(test)]
    fn logits_at(&self, w: usize, t: usize) -> Result<Vec<f32>> {
        let at = t * self.padded * PADDED;
        let rows = self.logits.part(at..at + w * PADDED)?.read()?;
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

    /// The summed loss and the hits of `windows` of `N` positions, those of the model's, asked
    /// `targets`, one a position, `NONE` for none, `score_windows` at a time.
    pub fn score<const N: usize>(&mut self, windows: &[[u32; N]], targets: &[[u32; N]]) -> Result<(f64, usize)> {
        if N != self.shape.positions {
            return Err(format!("windows of {N} positions to a model of {}", self.shape.positions).into());
        }
        let (mut loss, mut hits) = (0.0, 0);
        self.shits.zero()?;
        for (some, aims) in windows.chunks(self.score_windows).zip(targets.chunks(self.score_windows)) {
            let w = padded(some.len(), N);
            let mut tokens = vec![0; N * w];
            let mut asks = vec![NONE; N * w];
            for (i, (x, y)) in some.iter().zip(aims).enumerate() {
                for t in 0..N {
                    tokens[t * w + i] = x[t];
                    asks[t * w + i] = y[t];
                }
            }
            let r = N * w;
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
    pub fn weights(&self) -> Result<Vec<f32>> {
        Ok(self.p.read()?)
    }
}

#[cfg(test)]
mod tests;
