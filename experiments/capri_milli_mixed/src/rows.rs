//! The kernels of the BF16 recipe of `capri_milli_v2.cu` that work row by row, each one kernite
//! proves safe. A row of the stream has 128 BF16 values, 64 words; a warp takes a row, lane `l`
//! its words `2 l` and `2 l + 1`, values `4 l` to `4 l + 3`, and a block is `[32][n]`, `n` rows,
//! row `ctaid.x · ntid.y + tid.y`. Each sum, root and quotient is in FP32, as in the CUDA program.

#[kernite_macros::kernels]
pub mod kernels {
    /// `x[i] = 0` for each `i < n`, a thread each.
    pub extern "ptx-kernel" fn zero(x: *mut f32, n: u32) {
        let (i, e, k): (u32, u32, u32);
        mov.u32(e, ctaid.x);
        mov.u32(i, ntid.x);
        mov.u32(k, tid.x);
        mad.lo.u32(i, e, i, k);
        let past: pred;
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        let at: u64;
        mad.wide.u32(at, i, 4, x);
        st.global.f32([at], 0.0);
    }

    /// `y = x / rms(x)` and `rinv = 1 / rms(x)` of each of `rows` rows, `rms(x) = √(mean(x²) +
    /// eps)`, `y` rounded to BF16: the table normed for the lookup and the classifier.
    pub extern "ptx-kernel" fn norm_rows(x: *const u32, y: *mut u32, rinv: *mut f32, rows: u32, eps: f32) {
        let (lane, row, e): (u32, u32, u32);
        let past: pred;
        let at: u64;
        let w: [u32; 2];
        let v: [f32; 4];
        let (s, r): (f32, f32);
        let packed: [bf16x2; 2];
        lane_row(lane, row);
        mov.u32(w[0], 0);
        mov.u32(w[1], 0);
        setp.ge.u32(past, row, rows);
        if past {
            bra(loaded);
        }
        setp.ge.u32(past, lane, 32);
        if past {
            bra(loaded);
        }
        shl.b32(e, row, 6);
        mad.lo.u32(e, lane, 2, e);
        mad.wide.u32(at, e, 4, x);
        ld.global.nc.v2.b32((w[0], w[1]), [at]);
        label(loaded);
        unpack(v[0], v[1], w[0]);
        unpack(v[2], v[3], w[1]);
        mul.rn.f32(s, v[0], v[0]);
        for k in 1..4 {
            fma.rn.f32(s, v[k], v[k], s);
        }
        warp_sum(s);
        inverse_rms(r, s, eps);
        setp.ge.u32(past, row, rows);
        if past {
            bra(done);
        }
        setp.ge.u32(past, lane, 32);
        if past {
            bra(done);
        }
        for k in 0..4 {
            mul.rn.f32(v[k], v[k], r);
        }
        cvt.rn.bf16x2.f32(packed[0], v[1], v[0]);
        cvt.rn.bf16x2.f32(packed[1], v[3], v[2]);
        shl.b32(e, row, 6);
        mad.lo.u32(e, lane, 2, e);
        mad.wide.u32(at, e, 4, y);
        st.global.v2.b32([at], (packed[0], packed[1]));
        setp.gt.u32(past, lane, 0);
        if past {
            bra(done);
        }
        mad.wide.u32(at, row, 4, rinv);
        st.global.f32([at], r);
        label(done);
    }

    /// A write into the stream: `out = x + gamma · o / rms(o)`, rounded to BF16, and
    /// `rinv = 1 / rms(o)`, of each of `rows` rows.
    pub extern "ptx-kernel" fn add_norm(
        x: *const u32,
        o: *const u32,
        out: *mut u32,
        rinv: *mut f32,
        rows: u32,
        eps: f32,
        gamma: f32,
    ) {
        let (lane, row, e): (u32, u32, u32);
        let past: pred;
        let at: u64;
        let (wx, wo): ([u32; 2], [u32; 2]);
        let (vx, vo): ([f32; 4], [f32; 4]);
        let (s, r): (f32, f32);
        let packed: [bf16x2; 2];
        lane_row(lane, row);
        for k in 0..2 {
            mov.u32(wx[k], 0);
            mov.u32(wo[k], 0);
        }
        setp.ge.u32(past, row, rows);
        if past {
            bra(loaded);
        }
        setp.ge.u32(past, lane, 32);
        if past {
            bra(loaded);
        }
        shl.b32(e, row, 6);
        mad.lo.u32(e, lane, 2, e);
        mad.wide.u32(at, e, 4, x);
        ld.global.nc.v2.b32((wx[0], wx[1]), [at]);
        mad.wide.u32(at, e, 4, o);
        ld.global.nc.v2.b32((wo[0], wo[1]), [at]);
        label(loaded);
        for k in 0..2 {
            unpack(vx[2 * k], vx[2 * k + 1], wx[k]);
            unpack(vo[2 * k], vo[2 * k + 1], wo[k]);
        }
        mul.rn.f32(s, vo[0], vo[0]);
        for k in 1..4 {
            fma.rn.f32(s, vo[k], vo[k], s);
        }
        warp_sum(s);
        inverse_rms(r, s, eps);
        setp.ge.u32(past, row, rows);
        if past {
            bra(done);
        }
        setp.ge.u32(past, lane, 32);
        if past {
            bra(done);
        }
        for k in 0..4 {
            mul.rn.f32(vo[k], vo[k], r);
            fma.rn.f32(vx[k], gamma, vo[k], vx[k]);
        }
        cvt.rn.bf16x2.f32(packed[0], vx[1], vx[0]);
        cvt.rn.bf16x2.f32(packed[1], vx[3], vx[2]);
        shl.b32(e, row, 6);
        mad.lo.u32(e, lane, 2, e);
        mad.wide.u32(at, e, 4, out);
        st.global.v2.b32([at], (packed[0], packed[1]));
        setp.gt.u32(past, lane, 0);
        if past {
            bra(done);
        }
        mad.wide.u32(at, row, 4, rinv);
        st.global.f32([at], r);
        label(done);
    }

    /// The backward of `gamma · src / rms(src)` of each of `rows` rows, of `r = rinv[row]` and the
    /// gradient `g`: `out = gamma r (g − y mean(g y))`, `y = src r`. Of `F = 0`, `g` and `out` are
    /// BF16, `g` and `out`; of `F = 1`, FP32, `g32` and `out32`, of the table.
    #[instances(0, 1)]
    pub extern "ptx-kernel" fn norm_back<const F: usize>(
        g: *const u32,
        g32: *const f32,
        src: *const u32,
        rinv: *const f32,
        out: *mut u32,
        out32: *mut f32,
        rows: u32,
        gamma: f32,
    ) {
        let (lane, row, e): (u32, u32, u32);
        let past: pred;
        let at: u64;
        let (wg, ws): ([u32; 2], [u32; 2]);
        let (vg, vs): ([f32; 4], [f32; 4]);
        let (s, r, t, gr): (f32, f32, f32, f32);
        let packed: [bf16x2; 2];
        lane_row(lane, row);
        for k in 0..2 {
            mov.u32(wg[k], 0);
            mov.u32(ws[k], 0);
        }
        for k in 0..4 {
            mov.f32(vg[k], 0.0);
        }
        mov.f32(r, 0.0);
        setp.ge.u32(past, row, rows);
        if past {
            bra(loaded);
        }
        setp.ge.u32(past, lane, 32);
        if past {
            bra(loaded);
        }
        mad.wide.u32(at, row, 4, rinv);
        ld.global.nc.f32(r, [at]);
        shl.b32(e, row, 6);
        mad.lo.u32(e, lane, 2, e);
        mad.wide.u32(at, e, 4, src);
        ld.global.nc.v2.b32((ws[0], ws[1]), [at]);
        if F == 0 {
            mad.wide.u32(at, e, 4, g);
            ld.global.nc.v2.b32((wg[0], wg[1]), [at]);
        } else {
            mad.wide.u32(at, e, 8, g32);
            ld.global.nc.v4.f32((vg[0], vg[1], vg[2], vg[3]), [at]);
        }
        label(loaded);
        for k in 0..2 {
            if F == 0 {
                unpack(vg[2 * k], vg[2 * k + 1], wg[k]);
            }
            unpack(vs[2 * k], vs[2 * k + 1], ws[k]);
        }
        mov.f32(s, 0.0);
        for k in 0..4 {
            mul.rn.f32(t, vg[k], vs[k]);
            fma.rn.f32(s, t, r, s);
        }
        warp_sum(s);
        mul.rn.f32(s, s, 0.0078125);
        mul.rn.f32(gr, gamma, r);
        setp.ge.u32(past, row, rows);
        if past {
            bra(done);
        }
        setp.ge.u32(past, lane, 32);
        if past {
            bra(done);
        }
        for k in 0..4 {
            mul.rn.f32(t, vs[k], r);
            neg.f32(t, t);
            fma.rn.f32(t, t, s, vg[k]);
            mul.rn.f32(vg[k], gr, t);
        }
        shl.b32(e, row, 6);
        mad.lo.u32(e, lane, 2, e);
        if F == 0 {
            cvt.rn.bf16x2.f32(packed[0], vg[1], vg[0]);
            cvt.rn.bf16x2.f32(packed[1], vg[3], vg[2]);
            mad.wide.u32(at, e, 4, out);
            st.global.v2.b32([at], (packed[0], packed[1]));
        } else {
            mad.wide.u32(at, e, 8, out32);
            st.global.v4.f32([at], (vg[0], vg[1], vg[2], vg[3]));
        }
        label(done);
    }

    /// `x[row] = table[tokens[row]]` of each of `rows` rows, a token below `vocab`; another gives
    /// a row of zeros.
    pub extern "ptx-kernel" fn embed(table: *const u32, tokens: *const u32, x: *mut u32, rows: u32, vocab: u32) {
        let (lane, row, e, token): (u32, u32, u32, u32);
        let past: pred;
        let at: u64;
        let w: [u32; 2];
        lane_row(lane, row);
        mov.u32(w[0], 0);
        mov.u32(w[1], 0);
        setp.ge.u32(past, row, rows);
        if past {
            bra(done);
        }
        setp.ge.u32(past, lane, 32);
        if past {
            bra(done);
        }
        mad.wide.u32(at, row, 4, tokens);
        ld.global.nc.u32(token, [at]);
        setp.ge.u32(past, token, vocab);
        if past {
            bra(loaded);
        }
        shl.b32(e, token, 6);
        mad.lo.u32(e, lane, 2, e);
        mad.wide.u32(at, e, 4, table);
        ld.global.nc.v2.b32((w[0], w[1]), [at]);
        label(loaded);
        shl.b32(e, row, 6);
        mad.lo.u32(e, lane, 2, e);
        mad.wide.u32(at, e, 4, x);
        st.global.v2.b32([at], (w[0], w[1]));
        label(done);
    }

    /// The lookup's backward: `dtable[tokens[row]] += dx[row]` in FP32, by atomics, of each of
    /// `rows` rows whose token is below `vocab`.
    pub extern "ptx-kernel" fn embed_back(dx: *const u32, tokens: *const u32, dtable: *mut f32, rows: u32, vocab: u32) {
        let (lane, row, e, token): (u32, u32, u32, u32);
        let past: pred;
        let at: u64;
        let w: [u32; 2];
        let v: [f32; 4];
        lane_row(lane, row);
        setp.ge.u32(past, row, rows);
        if past {
            bra(done);
        }
        setp.ge.u32(past, lane, 32);
        if past {
            bra(done);
        }
        mad.wide.u32(at, row, 4, tokens);
        ld.global.nc.u32(token, [at]);
        setp.ge.u32(past, token, vocab);
        if past {
            bra(done);
        }
        shl.b32(e, row, 6);
        mad.lo.u32(e, lane, 2, e);
        mad.wide.u32(at, e, 4, dx);
        ld.global.nc.v2.b32((w[0], w[1]), [at]);
        unpack(v[0], v[1], w[0]);
        unpack(v[2], v[3], w[1]);
        shl.b32(e, token, 7);
        mad.lo.u32(e, lane, 4, e);
        mad.wide.u32(at, e, 4, dtable);
        for k in 0..4 {
            let o = (4 * k) as i64;
            red.global.add.f32([at + o], v[k]);
        }
        label(done);
    }

    /// Cross-entropy of each of `rows` rows of 128 FP32 logits, of which the first `classes` are
    /// the classes', at the row's target, below `classes` (another is none): the loss added to
    /// `sums[0]`, and 1 to `hits[0]` where the first greatest logit is the target. Of `TRAIN = 1`,
    /// also `dlogits = scale (softmax − onehot)` in BF16, 64 words a row, zero past the classes
    /// and in a row without a target.
    #[instances(0, 1)]
    pub extern "ptx-kernel" fn xent<const TRAIN: usize>(
        logits: *const f32,
        targets: *const u32,
        dlogits: *mut u32,
        sums: *mut f32,
        hits: *mut u32,
        rows: u32,
        classes: u32,
        scale: f32,
    ) {
        let (lane, row, e, target, j, arg, other): (u32, u32, u32, u32, u32, u32, u32);
        let (past, valid, aimed, better, tie): (pred, pred, pred, pred, pred);
        let at: u64;
        let z: [f32; 4];
        let (top, s, own, t, lse, best, b): (f32, f32, f32, f32, f32, f32, f32);
        let packed: [bf16x2; 2];
        lane_row(lane, row);
        for k in 0..4 {
            mov.f32(z[k], 0.0);
        }
        mov.u32(target, 0xffffffff);
        setp.ge.u32(past, row, rows);
        if past {
            bra(loaded);
        }
        setp.ge.u32(past, lane, 32);
        if past {
            bra(loaded);
        }
        mad.wide.u32(at, row, 4, targets);
        ld.global.nc.u32(target, [at]);
        shl.b32(e, row, 5);
        add.u32(e, e, lane);
        mad.wide.u32(at, e, 16, logits);
        ld.global.nc.v4.f32((z[0], z[1], z[2], z[3]), [at]);
        label(loaded);
        // Past the classes, a logit of no weight; the greatest, the first on ties.
        mov.f32(best, -1.0e30);
        mov.u32(arg, 0xffffffff);
        for k in 0..4 {
            mad.lo.u32(j, lane, 4, k as u32);
            setp.lt.u32(valid, j, classes);
            selp.f32(z[k], z[k], -1.0e30, valid);
            setp.gt.f32(better, z[k], best);
            selp.f32(best, z[k], best, better);
            selp.u32(arg, j, arg, better);
        }
        for k in 0..5 {
            let o = (16 >> k) as u32;
            shfl.sync.bfly.b32(b, best, o, 31, 0xffffffff);
            shfl.sync.bfly.b32(other, arg, o, 31, 0xffffffff);
            setp.gt.f32(better, b, best);
            setp.eq.f32(tie, b, best);
            setp.lt.u32(past, other, arg);
            and.pred(tie, tie, past);
            or.pred(better, better, tie);
            selp.f32(best, b, best, better);
            selp.u32(arg, other, arg, better);
        }
        mov.f32(top, best);
        mov.f32(s, 0.0);
        mov.f32(own, 0.0);
        for k in 0..4 {
            exp_below(t, z[k], top);
            add.rn.f32(s, s, t);
            mad.lo.u32(j, lane, 4, k as u32);
            setp.eq.u32(aimed, j, target);
            selp.f32(t, z[k], 0.0, aimed);
            add.rn.f32(own, own, t);
        }
        warp_sum(s);
        warp_sum(own);
        lg2.approx.f32(lse, s);
        fma.rn.f32(lse, lse, 0.6931471805599453, top);
        setp.ge.u32(past, row, rows);
        if past {
            bra(done);
        }
        setp.ge.u32(past, lane, 32);
        if past {
            bra(done);
        }
        setp.lt.u32(aimed, target, classes);
        if TRAIN == 1 {
            for k in 0..4 {
                exp_below(t, z[k], lse);
                mad.lo.u32(j, lane, 4, k as u32);
                setp.eq.u32(past, j, target);
                selp.f32(b, 1.0, 0.0, past);
                sub.rn.f32(t, t, b);
                mul.rn.f32(t, t, scale);
                setp.lt.u32(valid, j, classes);
                and.pred(valid, valid, aimed);
                selp.f32(z[k], t, 0.0, valid);
            }
            cvt.rn.bf16x2.f32(packed[0], z[1], z[0]);
            cvt.rn.bf16x2.f32(packed[1], z[3], z[2]);
            shl.b32(e, row, 6);
            mad.lo.u32(e, lane, 2, e);
            mad.wide.u32(at, e, 4, dlogits);
            st.global.v2.b32([at], (packed[0], packed[1]));
        }
        setp.gt.u32(past, lane, 0);
        if past {
            bra(done);
        }
        setp.ge.u32(past, target, classes);
        if past {
            bra(done);
        }
        sub.rn.f32(t, lse, own);
        red.global.add.f32([sums], t);
        setp.eq.u32(past, arg, target);
        selp.u32(e, 1, 0, past);
        red.global.add.u32([hits], e);
        label(done);
    }

    /// `g[i] /= max(‖g‖, 1)` for each `i < n`, `n` at most 32: one warp, the offsets' gradient
    /// capped at norm 1.
    pub extern "ptx-kernel" fn cap(g: *mut f32, n: u32) {
        let lane: u32;
        let past: pred;
        let at: u64;
        let (v, s): (f32, f32);
        mov.u32(lane, tid.x);
        mov.f32(v, 0.0);
        setp.ge.u32(past, lane, n);
        if past {
            bra(loaded);
        }
        mad.wide.u32(at, lane, 4, g);
        ld.global.f32(v, [at]);
        label(loaded);
        mul.rn.f32(s, v, v);
        warp_sum(s);
        sqrt.rn.f32(s, s);
        max.f32(s, s, 1.0);
        setp.ge.u32(past, lane, n);
        if past {
            bra(done);
        }
        setp.ge.u32(past, lane, 32);
        if past {
            bra(done);
        }
        div.rn.f32(v, v, s);
        mad.wide.u32(at, lane, 4, g);
        st.global.f32([at], v);
        label(done);
    }

    /// AdamW of `capri_milli_v2`, `β = (0.9, 0.98)`, `ε = 10⁻⁸`, on the FP32 masters `p`, moments
    /// `m` and `v` and gradient `g`, two parameters a thread, of `pairs` pairs: of `hyper`, the
    /// decay's shrink `1 − rate · decay`, of the first `decayed` pairs alone, the step `rate /
    /// (1 − β₁^t)` and `√(1 − β₂^t)`. The decayed pairs are then rounded into `low`, in BF16.
    pub extern "ptx-kernel" fn adamw(
        p: *mut f32,
        m: *mut f32,
        v: *mut f32,
        g: *const f32,
        low: *mut u32,
        hyper: *const f32,
        pairs: u32,
        decayed: u32,
    ) {
        let (i, e, k): (u32, u32, u32);
        let (past, shrinks): (pred, pred);
        let at: u64;
        let (x, mi, vi, gi): ([f32; 2], [f32; 2], [f32; 2], [f32; 2]);
        let (shrink, step, root, t, d): (f32, f32, f32, f32, f32);
        let packed: bf16x2;
        mov.u32(e, ctaid.x);
        mov.u32(i, ntid.x);
        mov.u32(k, tid.x);
        mad.lo.u32(i, e, i, k);
        setp.ge.u32(past, i, pairs);
        if past {
            ret();
        }
        ld.global.nc.f32(shrink, [hyper]);
        ld.global.nc.f32(step, [hyper + 4]);
        ld.global.nc.f32(root, [hyper + 8]);
        setp.lt.u32(shrinks, i, decayed);
        selp.f32(shrink, shrink, 1.0, shrinks);
        mad.wide.u32(at, i, 8, p);
        ld.global.v2.f32((x[0], x[1]), [at]);
        mad.wide.u32(at, i, 8, m);
        ld.global.v2.f32((mi[0], mi[1]), [at]);
        mad.wide.u32(at, i, 8, v);
        ld.global.v2.f32((vi[0], vi[1]), [at]);
        mad.wide.u32(at, i, 8, g);
        ld.global.nc.v2.f32((gi[0], gi[1]), [at]);
        for k in 0..2 {
            mul.rn.f32(x[k], x[k], shrink);
            sub.rn.f32(t, gi[k], mi[k]);
            fma.rn.f32(mi[k], t, 0.1, mi[k]);
            mul.rn.f32(t, gi[k], 0.02);
            mul.rn.f32(t, t, gi[k]);
            fma.rn.f32(vi[k], vi[k], 0.98, t);
            sqrt.rn.f32(d, vi[k]);
            div.rn.f32(d, d, root);
            add.rn.f32(d, d, 1.0e-8);
            mul.rn.f32(t, step, mi[k]);
            div.rn.f32(t, t, d);
            sub.rn.f32(x[k], x[k], t);
        }
        mad.wide.u32(at, i, 8, p);
        st.global.v2.f32([at], (x[0], x[1]));
        mad.wide.u32(at, i, 8, m);
        st.global.v2.f32([at], (mi[0], mi[1]));
        mad.wide.u32(at, i, 8, v);
        st.global.v2.f32([at], (vi[0], vi[1]));
        setp.ge.u32(past, i, decayed);
        if past {
            ret();
        }
        cvt.rn.bf16x2.f32(packed, x[1], x[0]);
        mad.wide.u32(at, i, 4, low);
        st.global.b32([at], packed);
    }

    /// LeRoPE's angles: of position `t = tid.y` below `positions` and band `b = tid.x` below
    /// `bands`, `θ = t · freq[b] · e^offset[b]`, with its cosine and sine, at `t · bands + b`.
    pub extern "ptx-kernel" fn angles(
        offset: *const f32,
        freq: *const f32,
        cosv: *mut f32,
        sinv: *mut f32,
        theta: *mut f32,
        bands: u32,
        positions: u32,
    ) {
        let (b, t, i): (u32, u32, u32);
        let past: pred;
        let at: u64;
        let (th, f, x, turns, c, s): (f32, f32, f32, f32, f32, f32);
        mov.u32(b, tid.x);
        mov.u32(t, tid.y);
        setp.ge.u32(past, b, bands);
        if past {
            ret();
        }
        setp.ge.u32(past, t, positions);
        if past {
            ret();
        }
        mad.wide.u32(at, b, 4, offset);
        ld.global.nc.f32(x, [at]);
        mad.wide.u32(at, b, 4, freq);
        ld.global.nc.f32(f, [at]);
        mul.rn.f32(x, x, 1.4426950408889634);
        ex2.approx.f32(x, x);
        mul.rn.f32(th, f, x);
        cvt.rn.f32.u32(x, t);
        mul.rn.f32(th, x, th);
        // The angle less whole turns, by two parts of 2π, for the special function units.
        mul.rn.f32(turns, th, 0.15915494309189535);
        cvt.rni.f32.f32(turns, turns);
        fma.rn.f32(x, turns, -6.28125, th);
        fma.rn.f32(x, turns, -0.0019353071795864769, x);
        cos.approx.f32(c, x);
        sin.approx.f32(s, x);
        mad.lo.u32(i, t, bands, b);
        mad.wide.u32(at, i, 4, cosv);
        st.global.f32([at], c);
        mad.wide.u32(at, i, 4, sinv);
        st.global.f32([at], s);
        mad.wide.u32(at, i, 4, theta);
        st.global.f32([at], th);
    }

    /// Lane `tid.x` and the row of warp `tid.y` of block `ctaid.x`.
    fn lane_row(lane: u32, row: u32) {
        let (block, size, y): (u32, u32, u32);
        mov.u32(lane, tid.x);
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.y);
        mov.u32(y, tid.y);
        mad.lo.u32(row, block, size, y);
    }

    /// The two BF16 values of word `w`, the first in its low half.
    fn unpack(lo: f32, hi: f32, w: u32) {
        let bits: u32;
        shl.b32(bits, w, 16);
        mov.b32(lo, bits);
        and.b32(bits, w, 0xffff0000);
        mov.b32(hi, bits);
    }

    /// `s` summed over the warp, in each lane.
    fn warp_sum(s: f32) {
        let t: f32;
        for k in 0..5 {
            let o = (16 >> k) as u32;
            shfl.sync.bfly.b32(t, s, o, 31, 0xffffffff);
            add.rn.f32(s, s, t);
        }
    }

    /// `r = 1 / √(s / 128 + eps)`, of a sum `s` of 128 squares.
    fn inverse_rms(r: f32, s: f32, eps: f32) {
        mul.rn.f32(r, s, 0.0078125);
        add.rn.f32(r, r, eps);
        sqrt.rn.f32(r, r);
        rcp.rn.f32(r, r);
    }

    /// `y = e^(z − top)`.
    fn exp_below(y: f32, z: f32, top: f32) {
        sub.rn.f32(y, z, top);
        mul.rn.f32(y, y, 1.4426950408889634);
        ex2.approx.f32(y, y);
    }
}

#[cfg(test)]
mod tests;
