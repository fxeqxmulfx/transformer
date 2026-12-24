//! Capri-Milli v2 on the GPU: the forward pass, its gradient and AdamW, every number an FP32 one,
//! with no `unsafe`: each kernel is one kernite proves safe, and each launch checks what the proof
//! leaves to it.

use crate::Result;
use crate::data::Row;
use crate::gpu::kernels::Kernels;
use crate::model::{Activation, P, POSITIONS as T, QK_EPS, ROW_EPS, Shape};
use kernite_cuda::{Buffer, Cuda, Grid};

/// AdamW of `experiments/capri_milli_v2`: `β = (0.9, 0.98)`, `ε = 10⁻⁸`, decoupled decay of the
/// table and the matrices only. The rate of each update is the caller's.
#[derive(Clone, Copy, Debug)]
pub struct AdamW {
    pub decay: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub epsilon: f64,
}

/// What one block keeps for its gradient.
struct Layer {
    /// Q and K as projected, before their RMSNorm.
    qr: Buffer<f32>,
    kr: Buffer<f32>,
    v: Buffer<f32>,
    /// Q and K after RMSNorm and LeRoPE, and Q scaled by SSMax.
    qt: Buffer<f32>,
    kt: Buffer<f32>,
    qf: Buffer<f32>,
    p: Buffer<f32>,
    mixed: Buffer<f32>,
    /// The attention's write before its RMSNorm, and the state after it.
    o: Buffer<f32>,
    mid: Buffer<f32>,
    pre: Buffer<f32>,
    act: Buffer<f32>,
    /// The FFN's write before its RMSNorm.
    w: Buffer<f32>,
}

/// The weights, their moments and gradient, and the activations of up to `seqs` windows.
pub struct Engine {
    k: Kernels,
    shape: Shape,
    seqs: usize,
    params: Buffer<f32>,
    moments: Buffer<f32>,
    variances: Buffer<f32>,
    grads: Buffer<f32>,
    /// The raw gradient of the LeRoPE offsets of each block, their sum, and the sum capped at 1.
    layer_offsets: Buffer<f32>,
    offset_grad: Buffer<f32>,
    capped: Buffer<f32>,
    base: Buffer<f32>,
    ssmax: Buffer<f32>,
    theta: Buffer<f32>,
    cosines: Buffer<f32>,
    sines: Buffer<f32>,
    table: Buffer<f32>,
    tokens: Buffer<u32>,
    labels: Buffer<u32>,
    states: Vec<Buffer<f32>>,
    layers: Vec<Layer>,
    qn: Buffer<f32>,
    kn: Buffer<f32>,
    last: Buffer<f32>,
    logits: Buffer<f32>,
    dlogits: Buffer<f32>,
    dlast: Buffer<f32>,
    dclass: Buffer<f32>,
    dtable: Buffer<f32>,
    /// The gradient of the state below the block in hand, and scratch of rows × width.
    upstream: Buffer<f32>,
    dmid: Buffer<f32>,
    sum: Buffer<f32>,
    tmp: Buffer<f32>,
    dw: Buffer<f32>,
    dact: Buffer<f32>,
    dpre: Buffer<f32>,
    dmixed: Buffer<f32>,
    ds: Buffer<f32>,
    dv: Buffer<f32>,
    dqf: Buffer<f32>,
    dqt: Buffer<f32>,
    dkt: Buffer<f32>,
    dqn: Buffer<f32>,
    dkn: Buffer<f32>,
    dqr: Buffer<f32>,
    dkr: Buffer<f32>,
    /// Each pair's share in the gradient of the offsets, from Q, from K and both, and of the gains;
    /// and the sums of their chunks of `CHUNK` pairs.
    q_shares: Buffer<f32>,
    k_shares: Buffer<f32>,
    shares: Buffer<f32>,
    gain_shares: Buffer<f32>,
    partial: Buffer<f32>,
    losses: Buffer<f32>,
    hits: Buffer<u32>,
    step: u32,
}

/// Pairs summed by one thread of `column_sums` on the way to a gradient of the gains or offsets.
const CHUNK: usize = 64;

/// A thread for each element of a `rows × cols` matrix: columns along x, rows along y.
pub(crate) fn matrix(rows: usize, cols: usize) -> Grid {
    Grid::of([cols.div_ceil(16), rows.div_ceil(16), 1], [16, 16, 1])
}

/// A thread for each of `n` elements.
pub(crate) fn line(n: usize) -> Grid {
    Grid::of([n.div_ceil(256), 1, 1], [256, 1, 1])
}

impl Engine {
    pub fn new(cuda: &Cuda, shape: Shape, weights: &[f32], seqs: usize) -> Result<Self> {
        let shape = shape.check()?;
        if (shape.tokens, shape.positions) != (P, T) {
            return Err(format!("{shape:?}: the FP32 engine takes the window a, b, c of the {P} numbers").into());
        }
        if shape.activation != Activation::Silu {
            return Err(format!("{shape:?}: the FP32 engine has SiLU alone between Up and Down").into());
        }
        assert_eq!(weights.len(), shape.parameters());
        let (d, h, r) = (shape.width, shape.ffn, seqs * T);
        let n = shape.parameters();
        let alloc = |len: usize| cuda.alloc::<f32>(len);
        let attention = seqs * shape.heads * T * T;
        let layer = || -> Result<Layer> {
            Ok(Layer {
                qr: alloc(r * d)?,
                kr: alloc(r * d)?,
                v: alloc(r * d)?,
                qt: alloc(r * d)?,
                kt: alloc(r * d)?,
                qf: alloc(r * d)?,
                p: alloc(attention)?,
                mixed: alloc(r * d)?,
                o: alloc(r * d)?,
                mid: alloc(r * d)?,
                pre: alloc(r * h)?,
                act: alloc(r * h)?,
                w: alloc(r * d)?,
            })
        };
        let to_f32 = |v: Vec<f64>| v.into_iter().map(|x| x as f32).collect::<Vec<_>>();
        Ok(Self {
            params: cuda.upload(weights)?,
            moments: alloc(n)?,
            variances: alloc(n)?,
            grads: alloc(n)?,
            layer_offsets: alloc(shape.layers * shape.bands())?,
            offset_grad: alloc(shape.bands())?,
            capped: alloc(shape.bands())?,
            base: cuda.upload(&to_f32(shape.base()))?,
            ssmax: cuda.upload(&to_f32(shape.ssmax()))?,
            theta: alloc(T * shape.bands())?,
            cosines: alloc(T * shape.bands())?,
            sines: alloc(T * shape.bands())?,
            table: alloc(P * d)?,
            tokens: cuda.alloc(r)?,
            labels: cuda.alloc(seqs)?,
            states: (0..=shape.layers).map(|_| alloc(r * d)).collect::<std::result::Result<_, _>>()?,
            layers: (0..shape.layers).map(|_| layer()).collect::<Result<_>>()?,
            qn: alloc(r * d)?,
            kn: alloc(r * d)?,
            last: alloc(seqs * d)?,
            logits: alloc(seqs * P)?,
            dlogits: alloc(seqs * P)?,
            dlast: alloc(seqs * d)?,
            dclass: alloc(P * d)?,
            dtable: alloc(P * d)?,
            upstream: alloc(r * d)?,
            dmid: alloc(r * d)?,
            sum: alloc(r * d)?,
            tmp: alloc(r * d)?,
            dw: alloc(r * d)?,
            dact: alloc(r * h)?,
            dpre: alloc(r * h)?,
            dmixed: alloc(r * d)?,
            ds: alloc(attention)?,
            dv: alloc(r * d)?,
            dqf: alloc(r * d)?,
            dqt: alloc(r * d)?,
            dkt: alloc(r * d)?,
            dqn: alloc(r * d)?,
            dkn: alloc(r * d)?,
            dqr: alloc(r * d)?,
            dkr: alloc(r * d)?,
            q_shares: alloc(r * shape.heads * shape.bands())?,
            k_shares: alloc(r * shape.heads * shape.bands())?,
            shares: alloc(r * shape.heads * shape.bands())?,
            gain_shares: alloc(r * shape.heads)?,
            partial: alloc((r * shape.heads).div_ceil(CHUNK) * shape.bands().max(shape.heads))?,
            losses: alloc(seqs)?,
            hits: cuda.alloc(seqs)?,
            step: 0,
            k: Kernels::load(cuda)?,
            shape,
            seqs,
        })
    }

    pub fn weights(&self) -> Result<Vec<f32>> {
        Ok(self.params.read()?)
    }

    /// The gradient of the last backward pass, the LeRoPE offsets' before the cap.
    #[cfg(test)]
    pub fn gradient(&self) -> Result<Vec<f32>> {
        let mut grad = self.grads.read()?;
        grad[self.shape.offsets()..].copy_from_slice(&self.offset_grad.read()?);
        Ok(grad)
    }

    /// The stream at the last position of each of the `count` windows of the last forward pass, after
    /// the table and after each write, `count × width` each.
    pub fn read_last_states(&self, count: usize) -> Result<Vec<Vec<f32>>> {
        let width = self.shape.width;
        let last = |buffer: &Buffer<f32>| -> Result<Vec<f32>> {
            let rows = buffer.part(0..count * T * width)?.read()?;
            Ok(rows.chunks(T * width).flat_map(|window| window[(T - 1) * width..].to_vec()).collect())
        };
        let mut states = vec![last(&self.states[0])?];
        for (layer, after) in self.layers.iter().zip(&self.states[1..]) {
            states.push(last(&layer.mid)?);
            states.push(last(after)?);
        }
        Ok(states)
    }

    /// What the SiLU units of block `l` read at the last position of each of the `count` windows.
    pub fn read_last_inputs(&self, l: usize, count: usize) -> Result<Vec<f32>> {
        let units = self.shape.ffn;
        let rows = self.layers[l].pre.part(0..count * T * units)?.read()?;
        Ok(rows.chunks(T * units).flat_map(|window| window[(T - 1) * units..].to_vec()).collect())
    }

    /// The logits of the last forward pass, `rows × 97`.
    #[cfg(test)]
    pub fn read_logits(&self, rows: usize) -> Result<Vec<f32>> {
        Ok(self.logits.part(0..rows * P)?.read()?)
    }

    /// The logits of `rows`, at most `seqs` of them, at the last position of each window.
    pub fn forward(&mut self, rows: &[Row]) -> Result<()> {
        let n = rows.len();
        assert!(0 < n && n <= self.seqs);
        let tokens: Vec<u32> = rows.iter().flat_map(|row| [row[0], row[1], row[2]]).collect();
        self.tokens.part_mut(0..n * T)?.write(&tokens)?;
        self.labels.part_mut(0..n)?.write(&rows.iter().map(|row| row[3]).collect::<Vec<_>>())?;
        let s = self.shape;
        let (d, h, heads, dh, bands, r) = (s.width, s.ffn, s.heads, s.head(), s.bands(), n * T);
        let (k, gamma, row_eps, qk_eps) = (&self.k, s.gamma() as f32, ROW_EPS as f32, QK_EPS as f32);
        let pairs = r * heads;
        let p = &self.params;
        k.norm_rows(matrix(P, d), &p.part(0..P * d)?, &mut self.table, P, d, row_eps)?;
        let offsets = p.part(s.offsets()..s.parameters())?;
        let (theta, cosines, sines) = (&mut self.theta, &mut self.cosines, &mut self.sines);
        k.angles(matrix(T, bands), &offsets, &self.base, theta, cosines, sines, T, bands)?;
        k.embed(matrix(r, d), &self.tokens.part(0..r)?, &self.table, &mut self.states[0].part_mut(0..r * d)?, r, P, d)?;
        for l in 0..s.layers {
            let (before, after) = self.states.split_at_mut(l + 1);
            let (x, next, a) = (before[l].part(0..r * d)?, &mut after[0], &mut self.layers[l]);
            let weight = |at: usize, len: usize| p.part(at..at + len);
            k.mm_nt(matrix(r, d), &x, &weight(s.q(l), d * d)?, &mut a.qr.part_mut(0..r * d)?, r, d, d)?;
            k.mm_nt(matrix(r, d), &x, &weight(s.k(l), d * d)?, &mut a.kr.part_mut(0..r * d)?, r, d, d)?;
            k.mm_nt(matrix(r, d), &x, &weight(s.v(l), d * d)?, &mut a.v.part_mut(0..r * d)?, r, d, d)?;
            k.norm_rows(matrix(pairs, dh), &a.qr.part(0..r * d)?, &mut self.qn.part_mut(0..r * d)?, pairs, dh, qk_eps)?;
            k.norm_rows(matrix(pairs, dh), &a.kr.part(0..r * d)?, &mut self.kn.part_mut(0..r * d)?, pairs, dh, qk_eps)?;
            let (cos, sin) = (&self.cosines, &self.sines);
            let qn = self.qn.part(0..r * d)?;
            k.turn(matrix(pairs, dh), &qn, cos, sin, &mut a.qt.part_mut(0..r * d)?, pairs, T, heads, bands)?;
            let kn = self.kn.part(0..r * d)?;
            k.turn(matrix(pairs, dh), &kn, cos, sin, &mut a.kt.part_mut(0..r * d)?, pairs, T, heads, bands)?;
            let gains = weight(s.gains() + l * heads, heads)?;
            let qt = a.qt.part(0..r * d)?;
            k.scale_heads(
                matrix(pairs, dh),
                &qt,
                &gains,
                &self.ssmax,
                &mut a.qf.part_mut(0..r * d)?,
                pairs,
                T,
                heads,
                dh,
            )?;
            let (qf, kt) = (a.qf.part(0..r * d)?, a.kt.part(0..r * d)?);
            let attention = n * heads * T * T;
            k.weights(line(attention), &qf, &kt, &mut a.p.part_mut(0..attention)?, n, T, heads, dh)?;
            let (pw, v) = (a.p.part(0..attention)?, a.v.part(0..r * d)?);
            k.mix(matrix(pairs, dh), &pw, &v, &mut a.mixed.part_mut(0..r * d)?, n, T, heads, dh)?;
            k.mm_nt(
                matrix(r, d),
                &a.mixed.part(0..r * d)?,
                &weight(s.out(l), d * d)?,
                &mut a.o.part_mut(0..r * d)?,
                r,
                d,
                d,
            )?;
            let o = a.o.part(0..r * d)?;
            k.residual(matrix(r, d), &x, &o, &mut a.mid.part_mut(0..r * d)?, r, d, gamma, row_eps)?;
            let mid = a.mid.part(0..r * d)?;
            k.mm_nt(matrix(r, h), &mid, &weight(s.up(l), h * d)?, &mut a.pre.part_mut(0..r * h)?, r, d, h)?;
            k.silu(line(r * h), &a.pre.part(0..r * h)?, &mut a.act.part_mut(0..r * h)?, r * h)?;
            k.mm_nt(
                matrix(r, d),
                &a.act.part(0..r * h)?,
                &weight(s.down(l), d * h)?,
                &mut a.w.part_mut(0..r * d)?,
                r,
                h,
                d,
            )?;
            k.residual(matrix(r, d), &mid, &a.w.part(0..r * d)?, &mut next.part_mut(0..r * d)?, r, d, gamma, row_eps)?;
        }
        let top = self.states[s.layers].part(0..r * d)?;
        k.last_rows(matrix(n, d), &top, &mut self.last.part_mut(0..n * d)?, n, T, d)?;
        k.mm_nt(matrix(n, P), &self.last.part(0..n * d)?, &self.table, &mut self.logits.part_mut(0..n * P)?, n, d, P)?;
        Ok(())
    }

    /// The gradient of the mean cross-entropy of the `n` windows of the last forward pass.
    pub fn backward(&mut self, n: usize) -> Result<()> {
        let s = self.shape;
        let (d, h, heads, dh, bands, r) = (s.width, s.ffn, s.heads, s.head(), s.bands(), n * T);
        let (k, gamma, row_eps, qk_eps) = (&self.k, s.gamma() as f32, ROW_EPS as f32, QK_EPS as f32);
        let (pairs, attention) = (r * heads, n * heads * T * T);
        let p = &self.params;
        let rd = 0..r * d;
        k.xent(
            matrix(n, P),
            &self.logits.part(0..n * P)?,
            &self.labels.part(0..n)?,
            &mut self.dlogits.part_mut(0..n * P)?,
            n,
            P,
            (1.0 / n as f64) as f32,
        )?;
        let dlogits = self.dlogits.part(0..n * P)?;
        k.mm_nn(matrix(n, d), &dlogits, &self.table, &mut self.dlast.part_mut(0..n * d)?, n, P, d)?;
        k.mm_tn(matrix(P, d), &dlogits, &self.last.part(0..n * d)?, &mut self.dclass, P, n, d)?;
        k.place_last(matrix(r, d), &self.dlast.part(0..n * d)?, &mut self.upstream.part_mut(rd.clone())?, n, T, d)?;
        for l in (0..s.layers).rev() {
            let a = &self.layers[l];
            let x = self.states[l].part(rd.clone())?;
            let weight = |at: usize, len: usize| p.part(at..at + len);
            // The FFN.
            k.norm_back(
                matrix(r, d),
                &a.w.part(rd.clone())?,
                &self.upstream.part(rd.clone())?,
                &mut self.dw.part_mut(rd.clone())?,
                r,
                d,
                gamma,
                row_eps,
            )?;
            let dw = self.dw.part(rd.clone())?;
            k.mm_tn(
                matrix(d, h),
                &dw,
                &a.act.part(0..r * h)?,
                &mut self.grads.part_mut(s.down(l)..s.down(l) + d * h)?,
                d,
                r,
                h,
            )?;
            k.mm_nn(matrix(r, h), &dw, &weight(s.down(l), d * h)?, &mut self.dact.part_mut(0..r * h)?, r, d, h)?;
            k.silu_back(
                line(r * h),
                &a.pre.part(0..r * h)?,
                &self.dact.part(0..r * h)?,
                &mut self.dpre.part_mut(0..r * h)?,
                r * h,
            )?;
            let dpre = self.dpre.part(0..r * h)?;
            let mid = a.mid.part(rd.clone())?;
            k.mm_tn(matrix(h, d), &dpre, &mid, &mut self.grads.part_mut(s.up(l)..s.up(l) + h * d)?, h, r, d)?;
            k.mm_nn(matrix(r, d), &dpre, &weight(s.up(l), h * d)?, &mut self.tmp.part_mut(rd.clone())?, r, h, d)?;
            k.add(
                line(r * d),
                &self.upstream.part(rd.clone())?,
                &self.tmp.part(rd.clone())?,
                &mut self.dmid.part_mut(rd.clone())?,
                r * d,
            )?;
            // The attention's write.
            let dmid = self.dmid.part(rd.clone())?;
            k.norm_back(
                matrix(r, d),
                &a.o.part(rd.clone())?,
                &dmid,
                &mut self.dw.part_mut(rd.clone())?,
                r,
                d,
                gamma,
                row_eps,
            )?;
            let dw = self.dw.part(rd.clone())?;
            k.mm_tn(
                matrix(d, d),
                &dw,
                &a.mixed.part(rd.clone())?,
                &mut self.grads.part_mut(s.out(l)..s.out(l) + d * d)?,
                d,
                r,
                d,
            )?;
            k.mm_nn(matrix(r, d), &dw, &weight(s.out(l), d * d)?, &mut self.dmixed.part_mut(rd.clone())?, r, d, d)?;
            // The attention.
            let (pw, dmixed) = (a.p.part(0..attention)?, self.dmixed.part(rd.clone())?);
            k.weights_back(
                line(attention),
                &pw,
                &dmixed,
                &a.v.part(rd.clone())?,
                &mut self.ds.part_mut(0..attention)?,
                n,
                T,
                heads,
                dh,
            )?;
            k.mix_t(matrix(pairs, dh), &pw, &dmixed, &mut self.dv.part_mut(rd.clone())?, n, T, heads, dh)?;
            let ds = self.ds.part(0..attention)?;
            k.mix(
                matrix(pairs, dh),
                &ds,
                &a.kt.part(rd.clone())?,
                &mut self.dqf.part_mut(rd.clone())?,
                n,
                T,
                heads,
                dh,
            )?;
            k.mix_t(
                matrix(pairs, dh),
                &ds,
                &a.qf.part(rd.clone())?,
                &mut self.dkt.part_mut(rd.clone())?,
                n,
                T,
                heads,
                dh,
            )?;
            let (dqf, qt, kt) = (self.dqf.part(rd.clone())?, a.qt.part(rd.clone())?, a.kt.part(rd.clone())?);
            let chunks = pairs.div_ceil(CHUNK);
            k.gain_terms(
                line(pairs),
                &dqf,
                &qt,
                &self.ssmax,
                &mut self.gain_shares.part_mut(0..pairs)?,
                pairs,
                T,
                heads,
                dh,
            )?;
            let gain_shares = self.gain_shares.part(0..pairs)?;
            let row_chunks = r.div_ceil(CHUNK);
            k.column_sums(
                matrix(row_chunks, heads),
                &gain_shares,
                &mut self.partial.part_mut(0..row_chunks * heads)?,
                r,
                heads,
                CHUNK,
                row_chunks,
            )?;
            let mut gain_grad = self.grads.part_mut(s.gains() + l * heads..s.gains() + (l + 1) * heads)?;
            k.column_sums(
                matrix(1, heads),
                &self.partial.part(0..row_chunks * heads)?,
                &mut gain_grad,
                row_chunks,
                heads,
                row_chunks,
                1,
            )?;
            let gains = weight(s.gains() + l * heads, heads)?;
            k.scale_heads(
                matrix(pairs, dh),
                &dqf,
                &gains,
                &self.ssmax,
                &mut self.dqt.part_mut(rd.clone())?,
                pairs,
                T,
                heads,
                dh,
            )?;
            let (dqt, dkt) = (self.dqt.part(rd.clone())?, self.dkt.part(rd.clone())?);
            let (theta, terms) = (&self.theta, 0..pairs * bands);
            k.offset_terms(
                matrix(pairs, bands),
                &dqt,
                &qt,
                theta,
                &mut self.q_shares.part_mut(terms.clone())?,
                pairs,
                T,
                heads,
                bands,
            )?;
            k.offset_terms(
                matrix(pairs, bands),
                &dkt,
                &kt,
                theta,
                &mut self.k_shares.part_mut(terms.clone())?,
                pairs,
                T,
                heads,
                bands,
            )?;
            let (q_shares, k_shares) = (self.q_shares.part(terms.clone())?, self.k_shares.part(terms.clone())?);
            k.add(line(pairs * bands), &q_shares, &k_shares, &mut self.shares.part_mut(terms.clone())?, pairs * bands)?;
            let shares = self.shares.part(terms)?;
            k.column_sums(
                matrix(chunks, bands),
                &shares,
                &mut self.partial.part_mut(0..chunks * bands)?,
                pairs,
                bands,
                CHUNK,
                chunks,
            )?;
            let mut layer = self.layer_offsets.part_mut(l * bands..(l + 1) * bands)?;
            k.column_sums(
                matrix(1, bands),
                &self.partial.part(0..chunks * bands)?,
                &mut layer,
                chunks,
                bands,
                chunks,
                1,
            )?;
            let (cos, sin) = (&self.cosines, &self.sines);
            k.turn_back(
                matrix(pairs, dh),
                &dqt,
                cos,
                sin,
                &mut self.dqn.part_mut(rd.clone())?,
                pairs,
                T,
                heads,
                bands,
            )?;
            k.turn_back(
                matrix(pairs, dh),
                &dkt,
                cos,
                sin,
                &mut self.dkn.part_mut(rd.clone())?,
                pairs,
                T,
                heads,
                bands,
            )?;
            k.norm_back(
                matrix(pairs, dh),
                &a.qr.part(rd.clone())?,
                &self.dqn.part(rd.clone())?,
                &mut self.dqr.part_mut(rd.clone())?,
                pairs,
                dh,
                1.0,
                qk_eps,
            )?;
            k.norm_back(
                matrix(pairs, dh),
                &a.kr.part(rd.clone())?,
                &self.dkn.part(rd.clone())?,
                &mut self.dkr.part_mut(rd.clone())?,
                pairs,
                dh,
                1.0,
                qk_eps,
            )?;
            // The projections, and the gradient of the block's input.
            let (dqr, dkr, dv) = (self.dqr.part(rd.clone())?, self.dkr.part(rd.clone())?, self.dv.part(rd.clone())?);
            k.mm_tn(matrix(d, d), &dqr, &x, &mut self.grads.part_mut(s.q(l)..s.k(l))?, d, r, d)?;
            k.mm_tn(matrix(d, d), &dkr, &x, &mut self.grads.part_mut(s.k(l)..s.v(l))?, d, r, d)?;
            k.mm_tn(matrix(d, d), &dv, &x, &mut self.grads.part_mut(s.v(l)..s.out(l))?, d, r, d)?;
            k.mm_nn(matrix(r, d), &dqr, &weight(s.q(l), d * d)?, &mut self.tmp.part_mut(rd.clone())?, r, d, d)?;
            k.add(line(r * d), &dmid, &self.tmp.part(rd.clone())?, &mut self.sum.part_mut(rd.clone())?, r * d)?;
            k.mm_nn(matrix(r, d), &dkr, &weight(s.k(l), d * d)?, &mut self.tmp.part_mut(rd.clone())?, r, d, d)?;
            k.add(
                line(r * d),
                &self.sum.part(rd.clone())?,
                &self.tmp.part(rd.clone())?,
                &mut self.dw.part_mut(rd.clone())?,
                r * d,
            )?;
            k.mm_nn(matrix(r, d), &dv, &weight(s.v(l), d * d)?, &mut self.tmp.part_mut(rd.clone())?, r, d, d)?;
            k.add(
                line(r * d),
                &self.dw.part(rd.clone())?,
                &self.tmp.part(rd.clone())?,
                &mut self.upstream.part_mut(rd.clone())?,
                r * d,
            )?;
        }
        k.embed_grad(
            matrix(P, d),
            &self.tokens.part(0..r)?,
            &self.upstream.part(rd)?,
            &self.dclass,
            &mut self.dtable,
            r,
            P,
            d,
        )?;
        k.norm_back(
            matrix(P, d),
            &p.part(0..P * d)?,
            &self.dtable,
            &mut self.grads.part_mut(0..P * d)?,
            P,
            d,
            1.0,
            row_eps,
        )?;
        let layers = s.layers;
        k.column_sums(matrix(1, bands), &self.layer_offsets, &mut self.offset_grad, layers, bands, layers, 1)?;
        Ok(())
    }

    /// One AdamW update at `rate` by the gradient of the last backward pass, the LeRoPE offsets'
    /// capped at norm 1. The SSMax gains and the offsets do not decay.
    pub fn update(&mut self, adamw: AdamW, rate: f64) -> Result<()> {
        self.step += 1;
        let t = self.step as i32;
        let s = self.shape;
        let b = s.bands();
        self.k.cap(line(b), &self.offset_grad, &mut self.capped, b)?;
        let speed = (rate / (1.0 - adamw.beta1.powi(t))) as f32;
        let root = (1.0 - adamw.beta2.powi(t)).sqrt() as f32;
        let (first, beta2, second, eps) =
            ((1.0 - adamw.beta1) as f32, adamw.beta2 as f32, (1.0 - adamw.beta2) as f32, adamw.epsilon as f32);
        for (range, shrink) in [
            (0..s.gains(), 1.0 - rate * adamw.decay),
            (s.gains()..s.offsets(), 1.0),
            (s.offsets()..s.parameters(), 1.0),
        ] {
            let m = range.len();
            let grads =
                if range.start == s.offsets() { self.capped.part(0..b)? } else { self.grads.part(range.clone())? };
            self.k.adamw(
                line(m),
                &mut self.params.part_mut(range.clone())?,
                &mut self.moments.part_mut(range.clone())?,
                &mut self.variances.part_mut(range.clone())?,
                &grads,
                m,
                speed,
                shrink as f32,
                root,
                first,
                beta2,
                second,
                eps,
            )?;
        }
        Ok(())
    }

    /// How many of `rows` the model answers, its first highest logit at `q`, and the sum of their
    /// cross-entropies, in chunks of `seqs`.
    pub fn score(&mut self, rows: &[Row]) -> Result<(usize, f64)> {
        let (mut hits, mut loss) = (0, 0.0);
        for chunk in rows.chunks(self.seqs) {
            self.forward(chunk)?;
            let n = chunk.len();
            self.k.score(
                line(n),
                &self.logits.part(0..n * P)?,
                &self.labels.part(0..n)?,
                &mut self.losses.part_mut(0..n)?,
                &mut self.hits.part_mut(0..n)?,
                n,
                P,
            )?;
            hits += self.hits.part(0..n)?.read()?.iter().map(|&h| h as usize).sum::<usize>();
            loss += self.losses.part(0..n)?.read()?.iter().map(|&l| f64::from(l)).sum::<f64>();
        }
        Ok((hits, loss))
    }
}
