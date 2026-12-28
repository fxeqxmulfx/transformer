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
use crate::model::{Activation, P, QK_EPS, ROW_EPS, Shape};
use crate::rows::kernels::Kernels as Rows;
use crate::tensor::kernels::Kernels as Tensor;
use crate::tensor::{bf16, pack, value};
use kernite_cuda::{Buffer, Cuda, Event, Grid, Stream};

/// The classifier's rows: the classes, then zeros.
const PADDED: usize = 128;
/// A row without a target.
pub const NONE: u32 = u32::MAX;

/// The kernels and the orders of sums of an update.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trainer {
    /// The recipe's, of the bits it gave before the fused trainer.
    Recipe,
    /// The fused trainer, for runs of width 128 and 4 blocks: the attention's blocks' sums of the
    /// gains' and the offsets' gradients summed in a tree of two levels, `fan` chunks of a layer's
    /// blocks each in their order, then the chunks in theirs; and the weights' gradients made block
    /// by block on a stream apart, beside the input gradients, each as soon as its input is
    /// written, of the splits of one block alone. Its gradients are not the recipe's bits.
    Fused,
}

impl Trainer {
    /// The trainer of `name`, as `--trainer` writes it.
    pub fn named(name: &str) -> Result<Self> {
        match name {
            "recipe" => Ok(Trainer::Recipe),
            "fused" => Ok(Trainer::Fused),
            other => Err(format!("unknown trainer {other}: recipe or fused").into()),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Trainer::Recipe => "recipe",
            Trainer::Fused => "fused",
        }
    }
}

/// The chunks of the first level of the fused trainer's tree over a layer's `blocks` blocks: the
/// greatest power of two up to 32 that divides `blocks`, so that each chunk is `blocks / fan` of
/// them; 1 is a tree of one level, the recipe's sum.
fn fan(blocks: usize) -> usize {
    1 << blocks.trailing_zeros().min(5)
}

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
/// for 128 rows or more, else 4; and the splits of the least time, in µs, as waves of the blocks
/// the SMs hold at once, 2 of 8 warps or 3 of 4 an SM, times the rounds of 32 rows of a split and
/// 2 more, a wave's round at 70 TFLOP/s, and of more than one split, `sum_parts` reading the
/// splits' parts and writing their sum at 800 GB/s; a split of 6 rounds at least. Of widths 64 to
/// 512, 4 or 32 blocks and 512 or 2,048 windows on the RTX 5070 Ti, the update took 4% longer
/// than of the best warps and splits at most, and 1% mostly.
fn weight_launch(rows: usize, cols: usize, inner: usize, layers: usize, sms: usize) -> (usize, usize) {
    let warps = if rows >= 128 { 8 } else { 4 };
    let held = sms * if warps == 8 { 2 } else { 3 };
    let tiles = cols.div_ceil(64) * rows.div_ceil(16 * warps) * layers;
    let round = (held * 16 * warps * 64 * 32 * 2) as f64 / 70e6;
    let rounds = |splits: usize| inner.div_ceil(8).div_ceil(splits).div_ceil(4);
    let sum = |splits: usize| if splits > 1 { ((splits + 1) * layers * rows * cols * 4) as f64 / 800e3 } else { 0.0 };
    let time = |splits: usize| ((tiles * splits).div_ceil(held) * (rounds(splits) + 2)) as f64 * round + sum(splits);
    let splits = (1..=(inner / 192).max(1)).min_by(|&a, &b| time(a).total_cmp(&time(b))).unwrap_or(1);
    (warps, splits)
}

/// `gemm::<1, 0, 5, W>` of `warps` warps on `grid`, its scalars and strides as `weights!` works
/// them out.
macro_rules! weight_gemm {
    ($k:expr, $warps:expr, $grid:expr, $a:expr, $b:expr, $aux:expr, $cb:expr, $cs:expr, $cf:expr, ($rows:expr,
     $cols:expr, $inner:expr), $sc:expr, $st:expr) => {{
        let (rows, cols, inner, sc, st) = ($rows as u32, $cols as u32, $inner as u32, $sc, $st);
        #[rustfmt::skip]
        let done = match $warps {
            8 => $k.gemm::<1, 0, 5, 8>($grid, $a, $b, $aux, $cb, $cs, $cf, rows, cols, inner, sc.0, sc.1, sc.2, sc.3,
                                       sc.4, st.0, st.1, st.2, st.3),
            _ => $k.gemm::<1, 0, 5, 4>($grid, $a, $b, $aux, $cb, $cs, $cf, rows, cols, inner, sc.0, sc.1, sc.2, sc.3,
                                       sc.4, st.0, st.1, st.2, st.3),
        };
        done
    }};
}

/// The weights' gradients of every block at once, `rows × cols` over the batch's `inner` rows
/// each, into `C`, or added to it of `ADD = 1`: `A` and `B` of block `l` the `l`-th of their
/// memory, `C` `cstride` values past block `l − 1`'s, of the warps and the splits `weight_launch`
/// says of a GPU of `sms` SMs. One split stores its products where they go; more, or `ADD = 1`,
/// each its part in `parts`, which `sum_parts` sums in their order: no atomics, so that two runs
/// of an update give the same gradient, bit for bit. Of `($layers, $priced)`, the splits are
/// those of `$priced` layers at once, so that a launch of each block's alone sums as the
/// launch of all of them does.
macro_rules! weights {
    ($k:expr, $add:literal, ($layers:expr, $priced:expr), $sms:expr, ($rows:expr, $inner:expr, $cols:expr), $a:expr,
     $b:expr, $cstride:expr, $aux:expr, $cb:expr, $cs:expr, $parts:expr, $cf:expr) => {{
        let (layers, rows, inner, cols): (usize, usize, usize, usize) = ($layers, $rows, $inner, $cols);
        let (warps, splits) = weight_launch(rows, cols, inner, $priced, $sms);
        let grid = Grid::of([cols.div_ceil(64), rows.div_ceil(16 * warps), layers * splits], [4, 8, warps]);
        let s8 = inner.div_ceil(8).div_ceil(splits).next_multiple_of(4) as u32;
        let (astride, bstride) = ((inner * rows / 8) as u32, (inner * cols / 8) as u32);
        let scalars = ((rows / 8) as u32, (cols / 8) as u32, inner.div_ceil(8) as u32, s8, splits as u32);
        // Of one block, any stride past its `rows · cols` values.
        let (per, cstride) = (rows * cols, ($cstride as usize).max(rows * cols));
        if splits > 1 || $add == 1 {
            let mut parts = $parts.part_mut(0..splits * layers * per)?;
            let strides = (layers as u32, astride, bstride, (per / 4) as u32);
            #[rustfmt::skip]
            let launched = weight_gemm!($k.ten, warps, grid, $a, $b, $aux, $cb, $cs, &mut parts, (rows, cols, inner),
                                        scalars, strides);
            launched?;
            let sums = Grid::of([per.div_ceil(256), layers, 1], [256, 1, 1]);
            let (per, layers, splits, cstride) = (per as u32, layers as u32, splits as u32, cstride as u32);
            $k.rows.sum_parts::<$add>(sums, $cf, &parts, per, layers, cstride, splits, per)
        } else {
            let strides = (layers as u32, astride, bstride, (cstride / 4) as u32);
            weight_gemm!($k.ten, warps, grid, $a, $b, $aux, $cb, $cs, $cf, (rows, cols, inner), scalars, strides)
        }
    }};
    ($k:expr, $add:literal, $layers:expr, $sms:expr, ($rows:expr, $inner:expr, $cols:expr), $a:expr, $b:expr,
     $cstride:expr, $aux:expr, $cb:expr, $cs:expr, $parts:expr, $cf:expr) => {{
        let layers: usize = $layers;
        weights!($k, $add, (layers, layers), $sms, ($rows, $inner, $cols), $a, $b, $cstride, $aux, $cb, $cs, $parts,
                 $cf)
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
        let (grid, slots) = crate::attend::launch(shape.width / 2, windows);
        (grid, slots as u32)
    }
}

/// A warp for each of `rows` rows, 8 a block.
fn by_rows(rows: usize) -> Grid {
    Grid::of([rows.div_ceil(8), 1, 1], [32, 8, 1])
}

/// Adds to `sum[0]` the losses of the first `rows` rows of `losses`, a multiple of 32: of each of
/// 32 columns of them in the rows' order, `columns` holding its sum, and then of the columns in
/// theirs, the same sum in any run.
fn add_losses(
    k: &Kits,
    losses: &Buffer<f32>,
    columns: &mut Buffer<f32>,
    sum: &mut Buffer<f32>,
    rows: usize,
) -> Result<()> {
    let one = Grid::of([1, 1, 1], [32, 32, 1]);
    k.rows.sum_blocks(one, &losses.part(0..rows)?, columns, 1, (rows / 32) as u32, 32, 32)?;
    Ok(k.rows.sum_parts::<1>(Grid::of([1, 1, 1], [256, 1, 1]), sum, &*columns, 1, 1, 1, 32, 1)?)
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

/// What the fused trainer's weights' gradients take on a stream apart, beside the input gradients
/// on the null stream: the stream, the events that order the two, parts of the splits of its own,
/// and its own buffers for the outputs that `gemm` of `OUT = 5` does not write.
struct Side {
    stream: Stream,
    /// Recorded on the null stream once a block's gradients of its four products' outputs are written.
    written: Event,
    /// Recorded on the side stream after the weights' gradients of the last block.
    weighed: Event,
    parts: Buffer<f32>,
    unwritten_products: Buffer<u32>,
    unwritten_activations: Buffer<u32>,
}

/// Which of the table and the matrices AdamW's decay shrinks.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Decayed {
    All,
    /// Those whose scale the scores do not depend on, as an RMSNorm follows: the table, Q, K, V, Out
    /// and Down. Their decay acts by the size of the steps against the weights alone.
    Unseen,
    /// Up, whose scale the SiLU sees.
    Up,
}

/// Given the tokens of a pass by position and the last position's rows of the stream before a block, two BF16 values a word, the rows to put
/// in their place, if any. The backward pass takes what it adds for a constant.
pub type Between = Box<dyn FnMut(&[u32], Vec<u32>) -> Option<Vec<u32>>>;

pub struct Recipe {
    shape: Shape,
    depth: Option<depth::Depth>,
    /// What stands before one block, from 0, in training and in scoring.
    pub between: Option<(usize, Between)>,
    trainer: Trainer,
    decayed: Decayed,
    /// The weights of the table and the matrices that updates leave alone.
    frozen: std::ops::Range<usize>,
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
    /// The attention's blocks' sums of the offsets' and the gains' gradients, 32 a block of each
    /// layer, and the layers' of the offsets, 32 a layer, for `sum_blocks` and `sum_parts`.
    offset_parts: Buffer<f32>,
    gain_parts: Buffer<f32>,
    layer_offsets: Buffer<f32>,
    /// The first level of the fused trainer's tree, `fan` runs of 32 of each layer.
    tree: Buffer<f32>,
    hyper: Buffer<f32>,
    /// The same without the decay: of the gains and the offsets, and of the weights that do not decay.
    still: Buffer<f32>,
    ang: Angles,
    tn: Buffer<u32>,
    rt: Buffer<f32>,
    dtn: Buffer<f32>,
    /// The splits' parts of the weights' gradients, of more than one split or of the lookup's.
    parts: Buffer<f32>,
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
    /// Each row's loss of the last `xent`, and the sums of 32 columns of them.
    row_losses: Buffer<f32>,
    loss_columns: Buffer<f32>,
    sums: Buffer<f32>,
    hits: Buffer<u32>,
    ssums: Buffer<f32>,
    shits: Buffer<u32>,
    spare: Spare,
    side: Side,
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
    mut depth: Option<&mut depth::Depth>,
    training: bool,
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
        let mut input = kept.x1.part_mut(aw..aw + rw)?;
        if let Some(history) = depth.as_deref_mut() {
            let start = (2 * l + 1) * rw;
            #[rustfmt::skip]
            by_run!(fit.run, k.rows, norm_rows(by_rows(r), &v.o.part(0..rw)?, &mut history.sources.part_mut(start..start + rw)?,
                    &mut v.ro.part_mut(0..r)?, r as u32, active, eps, inverse_width))?;
            history.mix::<0>(p, &mut input, 2 * l, r, training)?;
        } else {
            #[rustfmt::skip]
            by_run!(fit.run, k.rows, add_norm(by_rows(r), &x, &v.o.part(0..rw)?, &mut input,
                    &mut v.ro.part_mut(0..r)?, r as u32, active, eps, inverse_width, gamma))?;
        }
    }
    let (x1, up) = (kept.x1.part(aw..aw + rw)?, weight(s.up(l), h * width)?);
    let (mut u, mut silu) = (v.u.part_mut(0..rh)?, kept.s.part_mut(ah..ah + rh)?);
    match s.activation {
        Activation::Silu => mm!(t, 0, 1, 3, (r, width, h, 1), &x1, &up, &spare.u, &mut u, &mut silu, &mut spare.f)?,
        Activation::BoundedSilu => {
            mm!(t, 0, 1, 6, (r, width, h, 1), &x1, &up, &spare.u, &mut u, &mut silu, &mut spare.f)?
        }
    }
    mm!(t, 0, 1, 0, (r, h, width, 1), &kept.s.part(ah..ah + rh)?, &weight(s.down(l), width * h)?, &spare.u,
        &mut v.f.part_mut(0..rw)?, &mut spare.w, &mut spare.f)?;
    let mut output = xs.part_mut(y..y + rw)?;
    if let Some(history) = depth {
        let start = (2 * l + 2) * rw;
        #[rustfmt::skip]
        by_run!(fit.run, k.rows, norm_rows(by_rows(r), &v.f.part(0..rw)?, &mut history.sources.part_mut(start..start + rw)?,
                &mut v.rf.part_mut(0..r)?, r as u32, active, eps, inverse_width))?;
        history.mix::<0>(p, &mut output, 2 * l + 1, r, training)?;
    } else {
        #[rustfmt::skip]
        by_run!(fit.run, k.rows, add_norm(by_rows(r), &kept.x1.part(aw..aw + rw)?, &v.f.part(0..rw)?,
                &mut output, &mut v.rf.part_mut(0..r)?, r as u32, active, eps, inverse_width, gamma))?;
    }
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
        // The parts of the weights' gradients that the most splits take, more than one, or one
        // of the lookup's, which adds to the classifier's.
        let products = [
            (3 * s.width, s.width, s.layers),
            (s.width, s.width, s.layers),
            (h, s.width, s.layers),
            (s.width, h, s.layers),
            (PADDED, s.width, 1),
        ];
        let part = |&(rows, cols, layers): &(usize, usize, usize)| match weight_launch(rows, cols, r, layers, fit.sms) {
            (_, splits) if splits > 1 || rows == PADDED => splits * layers * rows * cols,
            _ => 0,
        };
        let parts_length = products.iter().map(part).max().unwrap_or(0).max(1);
        // Of the fused trainer's side stream, the parts of one block's splits, priced alone.
        let alone =
            |&(rows, cols, _): &(usize, usize, usize)| weight_launch(rows, cols, r, 1, fit.sms).1 * rows * cols;
        let side_length = products.iter().map(alone).max().unwrap_or(0).max(parts_length);
        let parts = cuda.alloc(parts_length)?;
        let blocks = padded / fit.attention(s, padded).1 as usize;
        Ok(Self {
            shape,
            depth: None,
            between: None,
            trainer: Trainer::Recipe,
            decayed: Decayed::All,
            frozen: 0..0,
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
            offset_parts: cuda.alloc(s.layers * blocks * 32)?,
            gain_parts: cuda.alloc(s.layers * blocks * 32)?,
            layer_offsets: cuda.alloc(s.layers * 32)?,
            tree: cuda.alloc(s.layers * 32 * 32)?,
            hyper: cuda.alloc(3 * chunk)?,
            still: cuda.alloc(3 * chunk)?,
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
            parts,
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
            row_losses: cuda.alloc(r.max(rs))?,
            loss_columns: cuda.alloc(32)?,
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
            side: Side {
                stream: cuda.stream_apart(false)?,
                written: cuda.event()?,
                weighed: cuda.event()?,
                parts: cuda.alloc(side_length)?,
                unwritten_products: cuda.alloc(64)?,
                unwritten_activations: cuda.alloc(64)?,
            },
        })
    }

    /// This model trained by `trainer`.
    pub fn with_trainer(self, trainer: Trainer) -> Self {
        Recipe { trainer, ..self }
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
        let still: Vec<f32> = hyper.chunks(3).flat_map(|scalars| [1.0, scalars[1], scalars[2]]).collect();
        self.still.part_mut(0..still.len())?.write(&still)?;
        Ok(())
    }

    /// Other scalars for the table and the matrices of the run that `load` wrote last.
    pub fn load_hyper_of_weights(&mut self, hyper: &[f32]) -> Result<()> {
        Ok(self.hyper.part_mut(0..hyper.len())?.write(hyper)?)
    }

    /// Which weights the decay of the updates to come shrinks: all of the table and the matrices
    /// until this is called.
    pub fn decay_only(&mut self, decayed: Decayed) {
        self.decayed = decayed;
    }

    /// Puts the FP32 masters and the two moments where a run left them, [`Recipe::weights`] and [`Recipe::moments`], so that
    /// it goes on bit for bit: [`Recipe::new`] starts from the BF16 values of its weights and moments of 0.
    pub fn resume(&mut self, weights: &[f32], first: &[f32], second: &[f32]) -> Result<()> {
        self.p.write(weights)?;
        self.m.write(first)?;
        self.v.write(second)?;
        Ok(self.low.write(&pack(&weights[..self.shape.gains()]))?)
    }

    /// Holds the weights of `range`, of the table and the matrices, through the updates to come. It
    /// starts and ends where a matrix does.
    pub fn freeze(&mut self, range: std::ops::Range<usize>) {
        self.frozen = range;
    }

    /// Sets the weights from `start` on, gains or offsets, whose masters the kernels read, to `values`.
    pub fn set(&mut self, start: usize, values: &[f32]) -> Result<()> {
        assert!(start >= self.shape.gains());
        Ok(self.p.part_mut(start..start + values.len())?.write(values)?)
    }

    /// The normed table, the angles, the lookup and every block over `w` windows of `tokens`, then
    /// the logits: of training, keeping what the backward pass reads.
    fn forward(&mut self, w: usize, train: Option<usize>) -> Result<()> {
        #[rustfmt::skip]
        let Recipe { shape: s, fit, k, p, low, ang, tn, rt, tokens, stokens, xs, acts, kept, ys, scratch, skept,
                     logits, spare, between, depth, .. } = self;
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
        if let Some(history) = depth {
            #[rustfmt::skip]
            by_run!(fit.run, k.rows, embed(by_rows(r), tn, &tokens, &mut history.sources.part_mut(0..rw)?,
                    r as u32, fit.active, vocab as u32))?;
        }
        for (l, v) in acts.iter_mut().enumerate() {
            let at = (slot(l), slot(l + 1));
            if let Some((_, change)) = between.as_mut().filter(|(block, _)| *block == l) {
                let mut last = stream.part_mut(at.0 + rw - w * words..at.0 + rw)?;
                if let Some(rows) = change(&tokens.read()?, last.read()?) {
                    last.write(&rows)?;
                }
            }
            match train {
                Some(_) => block(k, s, fit, l, w, p, low, ang, stream, at, v, kept, l * r, spare, depth.as_mut(), true)?,
                None => block(k, s, fit, l, w, p, low, ang, stream, at, scratch, skept, 0, spare, depth.as_mut(), false)?,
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
        let (w, r) = (self.padded, self.shape.positions * self.padded);
        self.forward(w, Some(i))?;
        let Recipe { k, targets, logits, dlogits, row_losses, loss_columns, sums, hits, .. } = self;
        let targets = targets.part(i * r..(i + 1) * r)?;
        #[rustfmt::skip]
        k.rows.xent::<1>(by_rows(r), &logits.part(0..r * PADDED)?, &targets, dlogits, row_losses, hits, r as u32,
                         P as u32, 1.0 / self.windows as f32)?;
        add_losses(k, row_losses, loss_columns, sums, r)?;
        self.pull_back(i)
    }

    /// The gradient that `update` steps along, of the windows of slot `i`, in `Shape`'s order, the offsets'
    /// uncapped.
    pub fn loss_gradient(&mut self, i: usize) -> Result<Vec<f32>> {
        self.backward(i)?;
        self.gradient()
    }

    /// Moves the weights that the next forward and backward pass see, and not the masters, by `moves`, one for
    /// each weight of the table and the matrices. The step after the pass takes the moves away.
    pub fn shake(&mut self, moves: &[f32]) -> Result<()> {
        let count = self.shape.gains();
        let masters = self.p.part(0..count)?.read()?;
        let shaken: Vec<f32> = masters.iter().zip(moves).map(|(master, one)| master + one).collect();
        Ok(self.low.write(&pack(&shaken))?)
    }

    /// One update of AdamW on the windows of slot `i` by a loss of the caller's: `cotangents` makes its
    /// gradient by the logits of the last position, `windows × 97`, out of those logits.
    pub fn update_by(&mut self, i: usize, cotangents: impl FnOnce(&[f32]) -> Vec<f32>) -> Result<()> {
        self.backward_by(i, cotangents)?;
        self.step(i)
    }

    /// The gradient that `update_by` steps along, in `Shape`'s order, the offsets' uncapped.
    pub fn gradient_by(&mut self, i: usize, cotangents: impl FnOnce(&[f32]) -> Vec<f32>) -> Result<Vec<f32>> {
        self.backward_by(i, cotangents)?;
        self.gradient()
    }

    fn backward_by(&mut self, i: usize, cotangents: impl FnOnce(&[f32]) -> Vec<f32>) -> Result<()> {
        let (w, last) = (self.padded, (self.shape.positions - 1) * self.padded * PADDED);
        self.forward(w, Some(i))?;
        let logits = self.logits.part(last..last + self.windows * PADDED)?.read()?;
        let logits: Vec<f32> = logits.chunks(PADDED).flat_map(|row| row[..P].to_vec()).collect();
        self.write_cotangents(&cotangents(&logits))?;
        self.pull_back(i)
    }

    /// Writes the logits' cotangents of the last position, `windows × 97`, and 0 at the others.
    fn write_cotangents(&mut self, cotangents: &[f32]) -> Result<()> {
        let (w, positions) = (self.padded, self.shape.positions);
        if cotangents.len() != self.windows * P {
            return Err(format!("{} cotangents for {} windows", cotangents.len(), self.windows).into());
        }
        let mut rows = vec![0f32; positions * w * PADDED];
        let last = rows[(positions - 1) * w * PADDED..].chunks_mut(PADDED);
        last.zip(cotangents.chunks(P)).for_each(|(row, values)| row[..P].copy_from_slice(values));
        Ok(self.dlogits.write(&pack(&rows))?)
    }

    /// The transposed Jacobian of the logits of the last position of the windows of slot 0, times
    /// `cotangents`, `windows × 97`, in BF16, in `Shape`'s order: the gradient of the sum of
    /// `cotangents · logits`, the offsets' uncapped.
    pub fn transposed_jacobian(&mut self, cotangents: &[f32]) -> Result<Vec<f32>> {
        self.forward(self.padded, Some(0))?;
        self.write_cotangents(cotangents)?;
        self.pull_back(0)?;
        self.gradient()
    }

    /// The backward pass of the windows of slot `i` from the logits' cotangents in `dlogits`, after
    /// their forward pass, into `g`, `dgain` and `doffset`.
    fn pull_back(&mut self, i: usize) -> Result<()> {
        let (w, s, fit, trainer) = (self.padded, self.shape, self.fit, self.trainer);
        let (r, h, vocab) = (s.positions * w, s.ffn, s.tokens);
        let (width, words, heads) = (s.width, s.width / 2, s.heads);
        let (active, inverse_width) = (fit.active, fit.inverse_width);
        let (rw, rh) = (r * words, r * h / 2);
        #[rustfmt::skip]
        let Recipe { k, p, g, low, dgain, doffset, ang, tn, rt, dtn, tokens, xs, acts, kept, grads, dlogits, dx, da,
                     parts, offset_parts, gain_parts, layer_offsets, tree, spare, side, depth, .. } = self;
        let Spare { u, w: sw, x: sx, f: sf, f2 } = spare;
        let t = &k.ten;
        // The depth read already accounts for the write's mass in its derivative.
        let gamma = if depth.is_some() { 1.0 } else { s.gamma() as f32 };
        mm!(t, 0, 0, 0, (r, PADDED, width, 1), &*dlogits, &*tn, &*u, dx, sx, sf)?;
        let top = s.layers * rw;
        let xt = xs.part(top..top + rw)?;
        weights!(k, 0, 1, fit.sms, (PADDED, r, width), &*dlogits, &xt, 0, &*u, sw, sx, parts, dtn)?;
        let weight = |at: usize, n: usize| low.part(at / 2..(at + n) / 2);
        let Grads { df, ds, dout, dqkv } = grads;
        let (grid, slots) = fit.attention(s, w);
        let runs = w / slots as usize * 32;
        let (n, per, end, sms) = (s.layers, s.q(1) - s.q(0), s.gains(), fit.sms);
        // Of the fused trainer, the weights' gradient of `$rows × $cols` of a block, of `$a`, the
        // gradient of a product's output, and `$b`, its input, into `g` from `$at` on: on the side
        // stream, once the null stream's work so far is done, beside the input gradients after it,
        // of the splits of one block alone. SAFETY of each: the side stream's work reads a gradient
        // that the null stream wrote before `written` and only reads after, and the stream and the
        // activations of the forward pass, which no work writes until the null stream waits for
        // `weighed`; it writes the block's weights' gradient in `g`, its own parts and its own
        // unwritten outputs, which the null stream's work does not reach: of `g` it writes the
        // table's alone.
        macro_rules! beside {
            (($rows:expr, $cols:expr), $a:expr, $b:expr, $at:expr) => {
                if trainer == Trainer::Fused {
                    side.written.record()?;
                    #[rustfmt::skip]
                    let Side { stream, written, parts: side_parts, unwritten_products: cb, unwritten_activations: cs,
                               .. } = &mut *side;
                    unsafe {
                        stream.run(|| -> Result<()> {
                            written.wait()?;
                            #[rustfmt::skip]
                            weights!(k, 0, (1, 1), sms, ($rows, r, $cols), $a, $b, per, &*u, cb, cs, side_parts,
                                     &mut g.part_mut($at..end)?)?;
                            Ok(())
                        })?;
                    }
                }
            };
        }
        for l in (0..s.layers).rev() {
            let a = &acts[l];
            let (lw, lh) = (l * rw, l * rh);
            let mut df = df.part_mut(lw..lw + rw)?;
            let mut ds = ds.part_mut(lh..lh + rh)?;
            let mut dout = dout.part_mut(lw..lw + rw)?;
            let mut dqkv = dqkv.part_mut(3 * lw..3 * (lw + rw))?;
            if let Some(history) = depth {
                history.backward(&k.rows, p, dx, 2 * l + 1, r)?;
            }
            #[rustfmt::skip]
            by_run!(fit.run, k.rows, norm_back<0>(by_rows(r), &*dx, &*f2, &a.f, &a.rf, &mut df, sf, r as u32, active,
                    inverse_width, gamma))?;
            beside!((width, h), &df, &kept.s.part(lh..lh + rh)?, s.down(l));
            let down = weight(s.down(l), width * h)?;
            match s.activation {
                Activation::Silu => mm!(t, 0, 0, 4, (r, width, h, 1), &df, &down, &a.u, &mut ds, sx, sf)?,
                Activation::BoundedSilu => mm!(t, 0, 0, 7, (r, width, h, 1), &df, &down, &a.u, &mut ds, sx, sf)?,
            }
            beside!((h, width), &ds, &kept.x1.part(lw..lw + rw)?, s.up(l));
            let up = weight(s.up(l), h * width)?;
            if let Some(history) = depth {
                mm!(t, 0, 0, 0, (r, h, width, 1), &ds, &up, &*u, dx, sx, sf)?;
                history.backward(&k.rows, p, dx, 2 * l, r)?;
            } else {
                mm!(t, 0, 0, 1, (r, h, width, 1), &ds, &up, &*u, dx, sx, sf)?;
            }
            #[rustfmt::skip]
            by_run!(fit.run, k.rows, norm_back<0>(by_rows(r), &*dx, &*f2, &a.o, &a.ro, &mut dout, sf, r as u32, active,
                    inverse_width, gamma))?;
            beside!((width, width), &dout, &kept.a.part(lw..lw + rw)?, s.out(l));
            mm!(t, 0, 0, 0, (r, width, width, 1), &dout, &weight(s.out(l), width * width)?, &*u, da, sx, sf)?;
            let gains = p.part(s.gains() + l * heads..s.gains() + (l + 1) * heads)?;
            #[rustfmt::skip]
            windowed!(s.positions, s.head(), k.att, attend_back(grid, &a.qkv, &kept.a.part(lw..lw + rw)?, &*da,
                      &ang.cosv, &ang.sinv, &ang.theta, &ang.smt, &gains, &mut dqkv,
                      &mut offset_parts.part_mut(l * runs..(l + 1) * runs)?,
                      &mut gain_parts.part_mut(l * runs..(l + 1) * runs)?, heads as u32, words as u32, slots,
                      QK_EPS as f32))?;
            beside!((3 * width, width), &dqkv, &xs.part(lw..lw + rw)?, s.q(l));
            let projection = weight(s.q(l), 3 * width * width)?;
            if depth.is_some() {
                mm!(t, 0, 0, 0, (r, 3 * width, width, 1), &dqkv, &projection, &*u, dx, sx, sf)?;
            } else {
                mm!(t, 0, 0, 1, (r, 3 * width, width, 1), &dqkv, &projection, &*u, dx, sx, sf)?;
            }
        }
        if let Some(history) = depth {
            history.finish(dx)?;
        }
        if trainer == Trainer::Fused {
            // SAFETY: a record reaches no memory.
            unsafe { side.stream.run(|| side.weighed.record()) }?;
        }
        // The gains' and the offsets' gradients, of the blocks' sums in their order, the offsets' a
        // layer's after another's.
        let (layers, blocks, bands) = (s.layers as u32, (runs / 32) as u32, s.bands() as u32);
        let by_layer = Grid::of([s.layers, 1, 1], [32, 32, 1]);
        match trainer {
            Trainer::Recipe => {
                k.rows.sum_blocks(by_layer, &*gain_parts, dgain, layers, blocks, heads as u32, heads as u32)?;
                k.rows.sum_blocks(by_layer, &*offset_parts, layer_offsets, layers, blocks, bands, 32)?;
            }
            Trainer::Fused => {
                // Chunk `c` of layer `l` is layer `l fan + c` of `blocks / fan` blocks to the first
                // level, whose sums are a layer's `fan` blocks to the second.
                let fan = fan(blocks as usize) as u32;
                let chunks = Grid::of([s.layers * fan as usize, 1, 1], [32, 32, 1]);
                let (layer_chunks, chunk) = (layers * fan, blocks / fan);
                k.rows.sum_blocks(chunks, &*gain_parts, tree, layer_chunks, chunk, heads as u32, 32)?;
                k.rows.sum_blocks(by_layer, &*tree, dgain, layers, fan, heads as u32, heads as u32)?;
                k.rows.sum_blocks(chunks, &*offset_parts, tree, layer_chunks, chunk, bands, 32)?;
                k.rows.sum_blocks(by_layer, &*tree, layer_offsets, layers, fan, bands, 32)?;
            }
        }
        let one = Grid::of([1, 1, 1], [256, 1, 1]);
        k.rows.sum_parts::<0>(one, doffset, &*layer_offsets, bands, 1, bands, layers, 32)?;
        // The weights' gradients of every block, each matrix of all of them at once.
        if trainer == Trainer::Recipe {
            #[rustfmt::skip]
            weights!(k, 0, n, sms, (3 * width, r, width), &*dqkv, &*xs, per, &*u, sw, sx, parts,
                     &mut g.part_mut(s.q(0)..end)?)?;
            #[rustfmt::skip]
            weights!(k, 0, n, sms, (width, r, width), &*dout, &kept.a, per, &*u, sw, sx, parts,
                     &mut g.part_mut(s.out(0)..end)?)?;
            #[rustfmt::skip]
            weights!(k, 0, n, sms, (h, r, width), &*ds, &kept.x1, per, &*u, sw, sx, parts,
                     &mut g.part_mut(s.up(0)..end)?)?;
            #[rustfmt::skip]
            weights!(k, 0, n, sms, (width, r, h), &*df, &kept.s, per, &*u, sw, sx, parts,
                     &mut g.part_mut(s.down(0)..end)?)?;
        }
        let tokens = tokens.part(i * r..(i + 1) * r)?;
        // The lookup's backward, of the tokens as rows of ones at them, in `dlogits`, read no more.
        k.rows.onehot(Grid::of([r.div_ceil(8), 1, 1], [64, 8, 1]), &tokens, dlogits, r as u32)?;
        weights!(k, 1, 1, fit.sms, (PADDED, r, width), &*dlogits, &*dx, 0, &*u, sw, sx, parts, dtn)?;
        #[rustfmt::skip]
        by_run!(fit.run, k.rows, norm_back<1>(by_rows(vocab), &*u, &dtn.part(0..vocab * width)?,
                &low.part(0..vocab * words)?, &*rt, sw, &mut g.part_mut(0..vocab * width)?, vocab as u32, active,
                inverse_width, 1.0))?;
        if trainer == Trainer::Fused {
            // The null stream's work after, AdamW and the reads of the gradient, waits for the side stream's.
            side.weighed.wait()?;
        }
        Ok(())
    }

    /// The offsets' gradient capped at norm 1, then AdamW with the scalars of slot `i`: of the
    /// table and the matrices, rounded into their BF16 copies, then of the gains and the offsets.
    fn step(&mut self, i: usize) -> Result<()> {
        let (s, which, frozen) = (self.shape, self.decayed, self.frozen.clone());
        let Recipe { k, p, m, v, g, low, dgain, doffset, hyper, still, spare, depth, .. } = self;
        k.rows.cap(Grid::of([1, 1, 1], [32, 1, 1]), doffset, (s.bands() / 2) as u32)?;
        let hy = hyper.part(3 * i..3 * i + 3)?;
        let without = still.part(3 * i..3 * i + 3)?;
        let pairs = |n: usize| Grid::of([(n / 2).div_ceil(256), 1, 1], [256, 1, 1]);
        // The runs of weights that decay alike.
        let mut runs = vec![(0..s.gains(), true)];
        if which != Decayed::All {
            runs = vec![(0..s.up(0), which == Decayed::Unseen)];
            for l in 0..s.layers {
                let next = if l + 1 < s.layers { s.up(l + 1) } else { s.gains() };
                runs.push((s.up(l)..s.down(l), which == Decayed::Up));
                runs.push((s.down(l)..next, which == Decayed::Unseen));
            }
        }
        // What is left of each run on the two sides of the weights held.
        let free = |(range, decays): (std::ops::Range<usize>, bool)| {
            let below = range.start..range.end.min(frozen.start.max(range.start));
            let above = range.start.max(frozen.end.min(range.end))..range.end;
            let parts = if frozen.is_empty() { [range, 0..0] } else { [below, above] };
            parts.into_iter().filter(|part| !part.is_empty()).map(move |part| (part, decays))
        };
        for (range, decays) in runs.into_iter().flat_map(free) {
            let n = (range.len() / 2) as u32;
            #[rustfmt::skip]
            k.rows.adamw(pairs(range.len()), &mut p.part_mut(range.clone())?, &mut m.part_mut(range.clone())?,
                         &mut v.part_mut(range.clone())?, &g.part(range.clone())?,
                         &mut low.part_mut(range.start / 2..range.end / 2)?, if decays { &hy } else { &without }, n, n)?;
        }
        let queries = depth.as_ref().map(|history| (s.parameters()..p.len(), &history.gradient));
        let controls = [(s.gains()..s.offsets(), &*dgain), (s.offsets()..s.parameters(), &*doffset)];
        for (range, grad) in controls.into_iter().chain(queries) {
            let n = range.len();
            if !range.start.is_multiple_of(2) || !n.is_multiple_of(2) {
                k.rows.update_controls(
                    Grid::of([n.div_ceil(256), 1, 1], [256, 1, 1]),
                    &mut p.part_mut(range.clone())?,
                    &mut m.part_mut(range.clone())?,
                    &mut v.part_mut(range)?,
                    grad,
                    &without,
                    n as u32,
                )?;
                continue;
            }
            #[rustfmt::skip]
            k.rows.adamw(pairs(n), &mut p.part_mut(range.clone())?, &mut m.part_mut(range.clone())?,
                         &mut v.part_mut(range)?, grad, &mut spare.w, &without, (n / 2) as u32, 0)?;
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
    fn gradient(&self) -> Result<Vec<f32>> {
        let mut out = self.g.read()?;
        out.extend(self.dgain.read()?);
        out.extend(self.doffset.read()?);
        if let Some(history) = &self.depth {
            out.extend(history.gradient.read()?);
        }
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
            let Recipe { k, logits, stargets, row_losses, loss_columns, ssums, shits, spare, .. } = self;
            #[rustfmt::skip]
            k.rows.xent::<0>(by_rows(r), &logits.part(0..r * PADDED)?, &stargets.part(0..r)?, &mut spare.u, row_losses,
                             shits, r as u32, P as u32, 1.0)?;
            add_losses(k, row_losses, loss_columns, ssums, r)?;
            loss += f64::from(ssums.read()?[0]);
        }
        hits += self.shits.read()?[0] as usize;
        Ok((loss, hits))
    }

    /// The logits of `windows` at their last position, `windows × 97`, bit for bit those of a training
    /// batch that holds them, `score_windows` at a time.
    pub fn last_logits<const N: usize>(&mut self, windows: &[[u32; N]]) -> Result<Vec<f32>> {
        if N != self.shape.positions {
            return Err(format!("windows of {N} positions to a model of {}", self.shape.positions).into());
        }
        let mut all = Vec::with_capacity(windows.len() * P);
        for some in windows.chunks(self.score_windows) {
            let count = padded(some.len(), N);
            let mut tokens = vec![0; N * count];
            for (i, window) in some.iter().enumerate() {
                window.iter().enumerate().for_each(|(t, &token)| tokens[t * count + i] = token);
            }
            self.stokens.part_mut(0..N * count)?.write(&tokens)?;
            self.forward(count, None)?;
            let at = (N - 1) * count * PADDED;
            let rows = self.logits.part(at..at + some.len() * PADDED)?.read()?;
            rows.chunks(PADDED).for_each(|row| all.extend_from_slice(&row[..P]));
        }
        Ok(all)
    }

    /// AdamW's first and second moments, not corrected for their start at 0.
    pub fn moments(&self) -> Result<(Vec<f32>, Vec<f32>)> {
        Ok((self.m.read()?, self.v.read()?))
    }

    /// The FP32 masters.
    pub fn weights(&self) -> Result<Vec<f32>> {
        Ok(self.p.read()?)
    }
}

pub mod accumulate;
pub mod depth;
#[cfg(test)]
mod tests;
