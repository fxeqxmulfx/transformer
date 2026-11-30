//! Kernels that advance many W32 sweep masks at once. Every sum, product and rounding step
//! keeps the order of the single-model kernels in `dense`, `lookup` and upstream `gemm`/`ops`,
//! so a mask has the same bits in either engine.
//!
//! A warp owns 32 equations. Row-wise work has one equation per lane. Matrix products use a
//! tile per lane: lane `8 g + i` holds rows `8 g..8 g + 8` and the `i`-th group of columns.
//! The two layouts exchange data through a buffer of 32 channels by 32 rows in shared memory.
#[kernite_macros::kernels]
pub mod kernels {
    pub const P: usize = 97;
    pub const W: usize = 32;
    /// E, 97 rows of 32, then A, 32 rows of 32.
    pub const PARAMETERS: usize = P * W + W * W;

    const NUMERATOR: u32 = 1 << 0;
    const DENOMINATOR: u32 = 1 << 1;
    const FFN_INPUT: u32 = 1 << 2;
    const SKIP: u32 = 1 << 3;
    const PRE_RELU: u32 = 1 << 4;
    const BRANCH: u32 = 1 << 5;
    const HIDDEN: u32 = 1 << 6;
    const CLASS: u32 = 1 << 7;
    const LOGITS: u32 = 1 << 8;
    /// Set in the masks the kernels read once a slot has finished.
    pub const DONE: u32 = 1 << 31;

    /// Warps of a scoring block.
    pub const SCORE_WARPS: usize = 12;
    pub const SCORE_THREADS: usize = 32 * SCORE_WARPS;
    /// Floats from one channel of the staged class table to the next.
    const CLASS_STRIDE: usize = 100;
    /// Floats between the groups of four channels of an exchange buffer. The four floats past
    /// the 128 of a group spread the stores of a tile over all 32 banks.
    const GROUP: usize = 4 * 32 + 4;
    /// Bytes of a warp's exchange buffer.
    pub const EXCHANGE: usize = 8 * GROUP * 4;
    const ALL: u32 = 0xffffffff;

    /// Leave the kernel if the slot has finished.
    fn running(mask: u32) {
        let u: u32;
        let done: pred;
        and.b32(u, mask, DONE);
        setp.ne.u32(done, u, 0);
        if done {
            ret();
        }
    }

    /// Sum 32 values as the butterfly of a warp does: adjacent pairs, then pairs of pairs.
    fn tree32(sum: f32, x: [f32; 32]) {
        let s: [f32; 16];
        for j in 0..16 {
            add.rn.f32(s[j], x[2 * j], x[2 * j + 1]);
        }
        for j in 0..8 {
            add.rn.f32(s[j], s[2 * j], s[2 * j + 1]);
        }
        for j in 0..4 {
            add.rn.f32(s[j], s[2 * j], s[2 * j + 1]);
        }
        for j in 0..2 {
            add.rn.f32(s[j], s[2 * j], s[2 * j + 1]);
        }
        add.rn.f32(sum, s[0], s[1]);
    }

    /// The reciprocal RMS of a row of `x` as `rms_inverse` takes it, by a sum in FP64, where the
    /// squares of the row do not fit FP32 and `rms_inverse` gives 0. A finite row fits FP64.
    fn rescue_row(inv: f32, x: [f32; 32], mean: f32) {
        let lost: pred;
        setp.eq.f32(lost, inv, 0.0);
        if !lost {
            bra(row_fits);
        }
        if true {
            let (sum, wide): (f64, f64);
            mov.f64(sum, 0f64);
            for j in 0..32 {
                cvt.f64.f32(wide, x[j]);
                fma.rn.f64(sum, wide, wide, sum);
            }
            cvt.f64.f32(wide, mean);
            fma.rn.f64(sum, sum, wide, 0.00001f64);
            sqrt.rn.f64(sum, sum);
            div.rn.f64(sum, 1f64, sum);
            cvt.rn.f32.f64(inv, sum);
        }
        label(row_fits);
    }

    /// `1 / sqrt(mean(x^2) + 1e-5)` of one row.
    fn rms_inverse(inv: f32, x: [f32; 32]) {
        let s: [f32; 32];
        for j in 0..32 {
            mul.rn.f32(s[j], x[j], x[j]);
        }
        tree32(inv, s);
        fma.rn.f32(inv, inv, 1.0 / (W as f32), 0.00001);
        sqrt.rn.f32(inv, inv);
        div.rn.f32(inv, 1.0, inv);
        let mean: f32;
        mov.f32(mean, 1.0 / (W as f32));
        rescue_row(inv, x, mean);
    }

    /// Multiply a row by its reciprocal RMS where the mask has the site.
    fn normalize<const SITE: u32>(x: [f32; 32], mask: u32) {
        let u: u32;
        let off: pred;
        and.b32(u, mask, SITE);
        setp.eq.u32(off, u, 0);
        if off {
            bra.uni(done);
        }
        let inv: f32;
        rms_inverse(inv, x);
        for j in 0..32 {
            mul.rn.f32(x[j], x[j], inv);
        }
        label(done);
    }

    /// `unit` where the mask has the site, else `raw`.
    fn table<const SITE: u32>(p: u64, raw: u64, unit: u64, mask: u32) {
        let u: u32;
        let on: pred;
        and.b32(u, mask, SITE);
        setp.ne.u32(on, u, 0);
        selp.b64(p, unit, raw, on);
    }

    /// E[a] plus the rotated E[b] of one equation. The tables are staged four channels at a time.
    fn embed(raw: [f32; 32], numerator: u32, denominator: u32, token: u32) {
        let (a, b, pa, pb): (u32, u32, u32, u32);
        and.b32(a, token, 255);
        bfe.u32(b, token, 8, 8);
        mad.lo.u32(pa, a, 16, numerator);
        mad.lo.u32(pb, b, 16, denominator);
        for q in 0..8 {
            let (u, v): ([f32; 4], [f32; 4]);
            ld.shared
                .v4
                .f32((u[0], u[1], u[2], u[3]), [pa + 16 * P * q]);
            ld.shared
                .v4
                .f32((v[0], v[1], v[2], v[3]), [pb + 16 * P * q]);
            sub.rn.f32(raw[4 * q], u[0], v[1]);
            add.rn.f32(raw[4 * q + 1], u[1], v[0]);
            sub.rn.f32(raw[4 * q + 2], u[2], v[3]);
            add.rn.f32(raw[4 * q + 3], u[3], v[2]);
        }
    }

    /// Put one row per lane into the exchange buffer. `at` is the buffer plus the lane.
    fn put_row(at: u32, x: [f32; 32]) {
        for q in 0..8 {
            for e in 0..4 {
                st.shared.f32([at + 4 * (GROUP * q + 32 * e)], x[4 * q + e]);
            }
        }
        bar.warp.sync(ALL);
    }

    /// Take one row per lane from the exchange buffer.
    fn take_row(x: [f32; 32], at: u32) {
        for q in 0..8 {
            for e in 0..4 {
                ld.shared.f32(x[4 * q + e], [at + 4 * (GROUP * q + 32 * e)]);
            }
        }
        bar.warp.sync(ALL);
    }

    /// Put a tile of 8 rows by 4 channels per lane into the exchange buffer.
    fn put_tile(at: u32, tile: [f32; 32]) {
        for e in 0..4 {
            for h in 0..2 {
                let j = 8 * e + 4 * h;
                st.shared.v4.f32(
                    [at + 4 * (32 * e + 4 * h)],
                    (tile[j], tile[j + 1], tile[j + 2], tile[j + 3]),
                );
            }
        }
        bar.warp.sync(ALL);
    }

    /// `tile[8 e + r]` is row `r` of the lane's 8 times column `4 i + e` of a 32 by 32 matrix,
    /// added to `tile`, or to zero where `FIRST`. `rows` is the exchange buffer at the lane's
    /// rows. `columns` is the matrix at its columns, whose rows are `STEP` bytes apart.
    fn layer<const FIRST: bool, const STEP: usize>(tile: [f32; 32], rows: u32, columns: u32) {
        if FIRST {
            for j in 0..32 {
                mov.f32(tile[j], 0.0);
            }
        }
        for k in 0..32 {
            let (x, y): ([f32; 8], [f32; 4]);
            let at = 4 * (GROUP * (k / 4) + 32 * (k % 4));
            ld.shared.v4.f32((x[0], x[1], x[2], x[3]), [rows + at]);
            ld.shared.v4.f32((x[4], x[5], x[6], x[7]), [rows + at + 16]);
            ld.shared
                .v4
                .f32((y[0], y[1], y[2], y[3]), [columns + STEP * k]);
            for e in 0..4 {
                for r in 0..8 {
                    fma.rn.f32(tile[8 * e + r], x[r], y[e], tile[8 * e + r]);
                }
            }
        }
        bar.warp.sync(ALL);
    }

    /// `z[12 r + 4 j + e]` is the score of class `4 i + e + 32 j` for row `r` of the lane's 8.
    /// `classes` is the staged table, by channel and then class, at class `4 i`.
    fn scores(z: [f32; 96], rows: u32, classes: u32) {
        for j in 0..96 {
            mov.f32(z[j], 0.0);
        }
        let (xs, ys, left): (u32, u32, u32);
        let more: pred;
        mov.u32(xs, rows);
        mov.u32(ys, classes);
        mov.u32(left, 8);
        label(next);
        for u in 0..4 {
            let (x, y): ([f32; 8], [f32; 12]);
            ld.shared.v4.f32((x[0], x[1], x[2], x[3]), [xs + 128 * u]);
            ld.shared
                .v4
                .f32((x[4], x[5], x[6], x[7]), [xs + 128 * u + 16]);
            for j in 0..3 {
                ld.shared.v4.f32(
                    (y[4 * j], y[4 * j + 1], y[4 * j + 2], y[4 * j + 3]),
                    [ys + 4 * (CLASS_STRIDE * u + 32 * j)],
                );
            }
            for r in 0..8 {
                for c in 0..12 {
                    fma.rn.f32(z[12 * r + c], x[r], y[c], z[12 * r + c]);
                }
            }
        }
        add.u32(xs, xs, 4 * GROUP);
        add.u32(ys, ys, 16 * CLASS_STRIDE);
        sub.u32(left, left, 1);
        setp.ne.u32(more, left, 0);
        if more {
            bra.uni(next);
        }
        bar.warp.sync(ALL);
    }

    /// Copy one 97x32 table into shared memory, four channels of a word together. `THREADS` is
    /// the block size and `PASSES` how many of them cover the table.
    fn stage_operand<const THREADS: usize, const PASSES: usize>(
        table: u64,
        into: u32,
        thread: u32,
    ) {
        let (n, at, word, quad): (u32, u32, u32, u32);
        let p: u64;
        let inside: pred;
        for pass in 0..PASSES {
            add.u32(n, thread, pass * THREADS);
            setp.lt.u32(inside, n, P * 8);
            if inside {
                let v: [f32; 4];
                mad.wide.u32(p, n, 16, table);
                ld.global.v4.f32((v[0], v[1], v[2], v[3]), [p]);
                shr.u32(word, n, 3);
                and.b32(quad, n, 7);
                mad.lo.u32(at, quad, P, word);
                mad.lo.u32(at, at, 16, into);
                st.shared.v4.f32([at], (v[0], v[1], v[2], v[3]));
            }
        }
    }

    /// The score of one class for the lane's own row: the same chain as `scores` runs.
    fn score_of(y: f32, h: [f32; 32], row: u64) {
        mov.f32(y, 0.0);
        for q in 0..8 {
            let e: [f32; 4];
            ld.global.v4.f32((e[0], e[1], e[2], e[3]), [row + 16 * q]);
            for j in 0..4 {
                fma.rn.f32(y, h[4 * q + j], e[j], y);
            }
        }
    }

    /// The value for each of the group's 8 rows, from the lane that owns the row.
    fn spread(all: [f32; 8], own: f32, group: u32) {
        let lane: u32;
        for r in 0..8 {
            add.u32(lane, group, r);
            shfl.sync.idx.b32(all[r], own, lane, 31, ALL);
        }
    }

    /// The lane's own row of 8.
    fn own_row(own: f32, all: [f32; 8], i: u32) {
        let mine: pred;
        mov.f32(own, all[0]);
        for r in 1..8 {
            setp.eq.u32(mine, i, r);
            selp.f32(own, all[r], own, mine);
        }
    }

    /// Finish a sum over the 8 lanes of a group, for each of its rows.
    fn sum_group(s: [f32; 8]) {
        let peer: f32;
        for b in 0..3 {
            for r in 0..8 {
                shfl.sync.bfly.b32(peer, s[r], 1 << b, 31, ALL);
                add.rn.f32(s[r], s[r], peer);
            }
        }
    }

    /// Finish a sum in FP64 over the 8 lanes of a group, for each of its rows.
    fn sum_group64(s: [f64; 8]) {
        let (low, high, other_low, other_high): (u32, u32, u32, u32);
        let peer: f64;
        for b in 0..3 {
            for r in 0..8 {
                mov.b64((low, high), s[r]);
                shfl.sync.bfly.b32(other_low, low, 1 << b, 31, ALL);
                shfl.sync.bfly.b32(other_high, high, 1 << b, 31, ALL);
                mov.b64(peer, (other_low, other_high));
                add.rn.f64(s[r], s[r], peer);
            }
        }
    }

    /// The reciprocal RMS of the scores of the lane's own row in FP64 sums, for the rows whose
    /// squares do not fit FP32 and have an `inv` of 0.
    fn rescue_scores(inv: f32, z: [f32; 96], tails: [f32; 8], first: pred, i: u32) {
        let (lost, any): (pred, pred);
        setp.eq.f32(lost, inv, 0.0);
        vote.sync.any.pred(any, lost, ALL);
        if !any {
            bra.uni(scores_fit);
        }
        if true {
            let (s, wide): ([f64; 8], f64);
            let (own, kept): (f64, f32);
            let mine: pred;
            for r in 0..8 {
                mov.f64(s[r], 0f64);
                for c in 0..12 {
                    cvt.f64.f32(wide, z[12 * r + c]);
                    fma.rn.f64(s[r], wide, wide, s[r]);
                }
                let tail: f32;
                selp.f32(tail, tails[r], 0.0, first);
                cvt.f64.f32(wide, tail);
                fma.rn.f64(s[r], wide, wide, s[r]);
            }
            sum_group64(s);
            mov.f64(own, s[0]);
            for r in 1..8 {
                setp.eq.u32(mine, i, r);
                selp.f64(own, s[r], own, mine);
            }
            fma.rn.f64(own, own, 1f64 / (P as f64), 0.00001f64);
            sqrt.rn.f64(own, own);
            div.rn.f64(own, 1f64, own);
            cvt.rn.f32.f64(kept, own);
            selp.f32(inv, kept, inv, lost);
        }
        label(scores_fit);
    }

    /// RMSNorm of the 97 scores of each row. `last` is class 96 of the lane's own row. `inv` is
    /// the reciprocal RMS of the lane's own row, `inverses` those of the group's 8 rows.
    fn normalize_scores(
        z: [f32; 96],
        last: f32,
        chosen: f32,
        inv: f32,
        inverses: [f32; 8],
        group: u32,
        i: u32,
    ) {
        let (tails, s): ([f32; 8], [f32; 8]);
        let (own, tail): (f32, f32);
        let first: pred;
        setp.eq.u32(first, i, 0);
        spread(tails, last, group);
        for r in 0..8 {
            let t: [f32; 4];
            for e in 0..4 {
                mul.rn.f32(t[e], z[12 * r + e], z[12 * r + e]);
                for j in 1..3 {
                    fma.rn
                        .f32(t[e], z[12 * r + 4 * j + e], z[12 * r + 4 * j + e], t[e]);
                }
            }
            selp.f32(tail, tails[r], 0.0, first);
            fma.rn.f32(t[0], tail, tail, t[0]);
            add.rn.f32(t[0], t[0], t[1]);
            add.rn.f32(t[2], t[2], t[3]);
            add.rn.f32(s[r], t[0], t[2]);
        }
        sum_group(s);
        own_row(own, s, i);
        fma.rn.f32(inv, own, 1.0 / (P as f32), 0.00001);
        sqrt.rn.f32(inv, inv);
        div.rn.f32(inv, 1.0, inv);
        rescue_scores(inv, z, tails, first, i);
        mul.rn.f32(last, last, inv);
        mul.rn.f32(chosen, chosen, inv);
        spread(inverses, inv, group);
        for r in 0..8 {
            for c in 0..12 {
                mul.rn.f32(z[12 * r + c], z[12 * r + c], inverses[r]);
            }
        }
    }

    /// `x *= inv` where the mask has the site. `inv` is the reciprocal RMS, or 1.
    fn normalize_keep<const SITE: u32>(x: [f32; 32], inv: f32, mask: u32) {
        let u: u32;
        let off: pred;
        and.b32(u, mask, SITE);
        setp.eq.u32(off, u, 0);
        mov.f32(inv, 1.0);
        if off {
            bra.uni(done);
        }
        rms_inverse(inv, x);
        for j in 0..32 {
            mul.rn.f32(x[j], x[j], inv);
        }
        label(done);
    }

    /// The adjoint of RMSNorm: `y` is the normalized row, `inv` its reciprocal RMS, and `g` the
    /// gradient at `y` in, the gradient at the raw row out.
    fn norm_adjoint(g: [f32; 32], y: [f32; 32], inv: f32) {
        let s: [f32; 32];
        let (dot, v): (f32, f32);
        for j in 0..32 {
            fma.rn.f32(s[j], y[j], g[j], 0.0);
        }
        tree32(dot, s);
        mul.rn.f32(dot, dot, 1.0 / (W as f32));
        for j in 0..32 {
            mul.rn.f32(v, y[j], dot);
            sub.rn.f32(v, g[j], v);
            mul.rn.f32(g[j], v, inv);
        }
    }

    /// Copy a table of 97 rows of 32 into shared memory by channel and then class. `THREADS`
    /// is the block size and `PASSES` how many of them cover the table.
    fn stage_classes<const THREADS: usize, const PASSES: usize>(
        table: u64,
        into: u32,
        thread: u32,
    ) {
        let (n, at, word, quad): (u32, u32, u32, u32);
        let p: u64;
        let inside: pred;
        for pass in 0..PASSES {
            add.u32(n, thread, pass * THREADS);
            setp.lt.u32(inside, n, P * 8);
            if inside {
                let v: [f32; 4];
                mad.wide.u32(p, n, 16, table);
                ld.global.v4.f32((v[0], v[1], v[2], v[3]), [p]);
                shr.u32(word, n, 3);
                and.b32(quad, n, 7);
                mad.lo.u32(at, quad, 4 * CLASS_STRIDE, word);
                mad.lo.u32(at, at, 4, into);
                for j in 0..4 {
                    st.shared.f32([at + 4 * CLASS_STRIDE * j], v[j]);
                }
            }
        }
    }

    /// The gradient of the mean cross-entropy in a score: `exp(z - max) / total / n`, and `share / n`
    /// at the target, where `share` is minus the part of the other classes in `total`. It is the
    /// `exp(z - max) / total - 1` of the target without the cancellation.
    fn class_gradient(out: f32, z: f32, max: f32, total: f32, label: pred, share: f32, n: f32) {
        let q: f32;
        sub.rn.f32(q, z, max);
        mul.rn.f32(q, q, 1.4426950408889634);
        ex2.approx.f32(q, q);
        div.rn.f32(q, q, total);
        selp.f32(q, share, q, label);
        div.rn.f32(out, q, n);
    }

    /// U = RMSNorm(E) of each slot. One block per slot, one thread per word.
    #[reqntid(97)]
    pub unsafe extern "ptx-kernel" fn unit(unit: *mut f32, params: *const f32) {
        let (slot, word, at): (u32, u32, u32);
        let (src, dst): (u64, u64);
        mov.u32(slot, ctaid.x);
        mov.u32(word, tid.x);
        mad.lo.u32(at, slot, PARAMETERS / W, word);
        mad.wide.u32(src, at, 4 * W, params);
        mad.lo.u32(at, slot, P, word);
        mad.wide.u32(dst, at, 4 * W, unit);
        let x: [f32; 32];
        let inv: f32;
        for q in 0..8 {
            ld.global.v4.f32(
                (x[4 * q], x[4 * q + 1], x[4 * q + 2], x[4 * q + 3]),
                [src + 16 * q],
            );
        }
        rms_inverse(inv, x);
        for j in 0..32 {
            mul.rn.f32(x[j], x[j], inv);
        }
        for q in 0..8 {
            st.global.v4.f32(
                [dst + 16 * q],
                (x[4 * q], x[4 * q + 1], x[4 * q + 2], x[4 * q + 3]),
            );
        }
    }

    /// Score `count` equations for one slot per block. `losses` has `stride` rows per slot,
    /// and `tokens` packs `a | b << 8 | target << 16`, padded to a multiple of 32 equations.
    #[reqntid(SCORE_THREADS)]
    pub unsafe extern "ptx-kernel" fn score(
        losses: *mut f32,
        hits: *mut u32,
        params: *const f32,
        unit: *const f32,
        masks: *const u32,
        tokens: *const u32,
        count: u32,
        stride: u32,
    ) {
        let class_table: shared<[f32; W * CLASS_STRIDE], 16>;
        let matrix: shared<[f32; W * W], 16>;
        let operands: shared<[f32; 2 * P * W], 16>;
        let exchange: shared<[f32]>;
        let (slot, thread, lane, warp, group, i): (u32, u32, u32, u32, u32, u32);
        mov.u32(slot, ctaid.x);
        mov.u32(thread, tid.x);
        and.b32(lane, thread, 31);
        shr.u32(warp, thread, 5);
        and.b32(group, lane, 24);
        and.b32(i, lane, 7);
        let mask: u32;
        let p: u64;
        mad.wide.u32(p, slot, 4, masks);
        ld.global.u32(mask, [p]);
        running(mask);
        let (e, a, u, numerator, denominator, readout, out): (u64, u64, u64, u64, u64, u64, u64);
        mad.wide.u32(e, slot, 4 * PARAMETERS, params);
        add.u64(a, e, 4 * P * W);
        mad.wide.u32(u, slot, 4 * P * W, unit);
        mul.wide.u32(out, slot, stride);
        shl.b64(out, out, 2);
        add.u64(out, out, losses);
        table::<NUMERATOR>(numerator, e, u, mask);
        table::<DENOMINATOR>(denominator, e, u, mask);
        table::<CLASS>(readout, e, u, mask);

        note("stage the class rows by channel, and A");
        let (at, base): (u32, u32);
        let inside: pred;
        mov.u32(base, class_table);
        stage_classes::<SCORE_THREADS, 3>(readout, base, thread);
        setp.lt.u32(inside, thread, W * 8);
        mov.u32(base, matrix);
        if inside {
            let v: [f32; 4];
            mad.wide.u32(p, thread, 16, a);
            ld.global.v4.f32((v[0], v[1], v[2], v[3]), [p]);
            mad.lo.u32(at, thread, 16, base);
            st.shared.v4.f32([at], (v[0], v[1], v[2], v[3]));
        }
        mov.u32(base, operands);
        stage_operand::<SCORE_THREADS, 3>(numerator, base, thread);
        add.u32(base, base, 4 * P * W);
        stage_operand::<SCORE_THREADS, 3>(denominator, base, thread);
        bar.sync(0);

        note("where the lane's row, tile and columns are");
        let (buffer, row_at, rows_at, tile_at, columns, classes): (u32, u32, u32, u32, u32, u32);
        mov.u32(buffer, exchange);
        mad.lo.u32(buffer, warp, EXCHANGE, buffer);
        mad.lo.u32(row_at, lane, 4, buffer);
        mad.lo.u32(rows_at, group, 4, buffer);
        mad.lo.u32(tile_at, i, 4 * GROUP, rows_at);
        mov.u32(columns, matrix);
        mad.lo.u32(columns, i, 16, columns);
        mov.u32(classes, class_table);
        mad.lo.u32(classes, i, 16, classes);
        let (operand_a, operand_b): (u32, u32);
        mov.u32(operand_a, operands);
        add.u32(operand_b, operand_a, 4 * P * W);

        let (row, start, correct): (u32, u32, u32);
        let (stop, valid): (pred, pred);
        mov.u32(row, thread);
        mov.u32(correct, 0);
        label(chunk);
        sub.u32(start, row, lane);
        setp.ge.u32(stop, start, count);
        if stop {
            bra.uni(finished);
        }
        setp.lt.u32(valid, row, count);

        let token: u32;
        let (x, skip): ([f32; 32], [f32; 32]);
        mad.wide.u32(p, row, 4, tokens);
        ld.global.u32(token, [p]);
        embed(x, operand_a, operand_b, token);
        note("the skip and the FFN's input share one RMS");
        let (bits, inv, scale): (u32, f32, f32);
        let off: pred;
        and.b32(bits, mask, SKIP | FFN_INPUT);
        setp.eq.u32(off, bits, 0);
        mov.f32(inv, 1.0);
        if off {
            bra.uni(raw_input);
        }
        rms_inverse(inv, x);
        label(raw_input);
        let on: pred;
        and.b32(bits, mask, SKIP);
        setp.ne.u32(on, bits, 0);
        selp.f32(scale, inv, 1.0, on);
        for j in 0..32 {
            mul.rn.f32(skip[j], x[j], scale);
        }
        and.b32(bits, mask, FFN_INPUT);
        setp.ne.u32(on, bits, 0);
        selp.f32(scale, inv, 1.0, on);
        for j in 0..32 {
            mul.rn.f32(x[j], x[j], scale);
        }
        put_row(row_at, x);

        let tile: [f32; 32];
        layer::<true, 128>(tile, rows_at, columns);
        put_tile(tile_at, tile);
        take_row(x, row_at);

        normalize::<PRE_RELU>(x, mask);
        for j in 0..32 {
            max.f32(x[j], x[j], 0.0);
        }
        normalize::<BRANCH>(x, mask);
        for j in 0..32 {
            add.rn.f32(x[j], skip[j], x[j]);
        }
        normalize::<HIDDEN>(x, mask);
        let (last, chosen): (f32, f32);
        let target: u32;
        shr.u32(target, token, 16);
        mad.wide.u32(p, target, 4 * W, readout);
        score_of(chosen, x, p);
        add.u64(p, readout, 96 * 4 * W);
        score_of(last, x, p);
        put_row(row_at, x);

        let z: [f32; 96];
        scores(z, rows_at, classes);
        and.b32(bits, mask, LOGITS);
        setp.eq.u32(off, bits, 0);
        if off {
            bra.uni(raw_scores);
        }
        let own_inverse: f32;
        let inverses: [f32; 8];
        normalize_scores(z, last, chosen, own_inverse, inverses, group, i);
        label(raw_scores);

        note("cross-entropy");
        let (tails, m, total): ([f32; 8], [f32; 8], [f32; 8]);
        let peer: f32;
        spread(tails, last, group);
        for r in 0..8 {
            mov.f32(m[r], tails[r]);
            for c in 0..12 {
                max.f32(m[r], m[r], z[12 * r + c]);
            }
        }
        for b in 0..3 {
            for r in 0..8 {
                shfl.sync.bfly.b32(peer, m[r], 1 << b, 31, ALL);
                max.f32(m[r], m[r], peer);
            }
        }
        let first: pred;
        setp.eq.u32(first, i, 0);
        for r in 0..8 {
            let t: [f32; 4];
            let q: f32;
            for e in 0..4 {
                for j in 0..3 {
                    sub.rn.f32(q, z[12 * r + 4 * j + e], m[r]);
                    mul.rn.f32(q, q, 1.4426950408889634);
                    ex2.approx.f32(q, q);
                    if j == 0 {
                        mov.f32(t[e], q);
                    } else {
                        add.rn.f32(t[e], t[e], q);
                    }
                }
            }
            sub.rn.f32(q, tails[r], m[r]);
            mul.rn.f32(q, q, 1.4426950408889634);
            ex2.approx.f32(q, q);
            selp.f32(q, q, 0.0, first);
            add.rn.f32(t[0], t[0], q);
            add.rn.f32(t[0], t[0], t[1]);
            add.rn.f32(t[2], t[2], t[3]);
            add.rn.f32(total[r], t[0], t[2]);
        }
        sum_group(total);
        let (best, sum, loss): (f32, f32, f32);
        own_row(best, m, i);
        own_row(sum, total, i);
        add.rn.f32(chosen, chosen, 0.0);
        lg2.approx.f32(loss, sum);
        mul.rn.f32(loss, loss, 0.6931471805599453);
        sub.rn.f32(peer, best, chosen);
        add.rn.f32(loss, loss, peer);
        mad.wide.u32(p, row, 4, out);
        if valid {
            st.global.f32([p], loss);
        }

        note("A hit has the largest score and no earlier class with it. Two classes that share");
        note("the largest score each add 1 to the sum, so a sum below 2 needs no search.");
        let (beaten, votes): (u32, u32);
        let (hit, tied, search): (pred, pred, pred);
        mov.u32(beaten, 0);
        setp.eq.f32(hit, chosen, best);
        and.pred(hit, hit, valid);
        setp.ge.f32(tied, sum, 2.0);
        and.pred(tied, tied, hit);
        vote.sync.any.pred(search, tied, ALL);
        if !search {
            bra.uni(counted);
        }
        let targets: [u32; 8];
        add.u32(at, start, group);
        mad.wide.u32(p, at, 4, tokens);
        ld.global
            .v4
            .u32((targets[0], targets[1], targets[2], targets[3]), [p]);
        ld.global
            .v4
            .u32((targets[4], targets[5], targets[6], targets[7]), [p + 16]);
        for r in 0..8 {
            let class: u32;
            let mine: pred;
            mov.u32(class, 0xffff);
            for c in 0..12 {
                let d = 11 - c;
                setp.eq.f32(mine, z[12 * r + d], m[r]);
                if mine {
                    mov.u32(class, 32 * (d / 4) + d % 4);
                }
            }
            mad.lo.u32(class, i, 4, class);
            shr.u32(targets[r], targets[r], 16);
            setp.lt.u32(mine, class, targets[r]);
            vote.sync.ballot.b32(votes, mine, ALL);
            bfe.u32(votes, votes, group, 8);
            setp.eq.u32(mine, i, r);
            if mine {
                mov.u32(beaten, votes);
            }
        }
        label(counted);
        setp.eq.u32(tied, beaten, 0);
        and.pred(hit, hit, tied);
        vote.sync.ballot.b32(votes, hit, ALL);
        popc.b32(votes, votes);
        add.u32(correct, correct, votes);
        add.u32(row, row, SCORE_THREADS);
        bra.uni(chunk);

        label(finished);
        setp.eq.u32(first, lane, 0);
        mad.wide.u32(p, slot, 4, hits);
        if first {
            red.global.add.u32([p], correct);
        }
    }

    /// Rows of a training batch, and of its buffers.
    pub const TRAIN_ROWS: usize = 512;
    /// Warps of a training block.
    pub const TRAIN_WARPS: usize = 8;
    pub const TRAIN_THREADS: usize = 32 * TRAIN_WARPS;
    /// Bytes of shared memory of a training block past its warps' exchange buffers: the two
    /// operand tables.
    const TRAIN_TABLES: usize = 2 * 4 * P * W;
    /// Bytes of the launch-sized shared memory of a training block.
    pub const TRAIN_SHARED: usize = TRAIN_WARPS * EXCHANGE + TRAIN_TABLES;
    /// Floats from one row of the logit gradients to the next: 97 classes, padded.
    pub const CLASS_ROW: usize = 104;

    /// One round of the chain over the classes of the readout: the gradient of the classes
    /// `32 J .. 32 J + 32`, in the tile layout of `z`, through the exchange buffer.
    fn readout_round<const J: usize, const FIRST: bool>(
        dh: [f32; 32],
        z: [f32; 96],
        tile_at: u32,
        rows_at: u32,
        table: u32,
    ) {
        let t: [f32; 32];
        let columns: u32;
        for e in 0..4 {
            for r in 0..8 {
                mov.f32(t[8 * e + r], z[12 * r + 4 * J + e]);
            }
        }
        put_tile(tile_at, t);
        add.u32(columns, table, 512 * J);
        layer::<FIRST, 16>(dh, rows_at, columns);
    }

    /// One training batch of each slot, forward and backward, row by row. The rows go through
    /// warps of 32 in the layouts of `score`; what `accumulate` needs goes to global memory.
    #[reqntid(TRAIN_THREADS)]
    pub unsafe extern "ptx-kernel" fn train(
        inputs: *mut f32,
        hidden: *mut f32,
        dlogits: *mut f32,
        dpre: *mut f32,
        draw: *mut f32,
        spill: *mut f32,
        params: *const f32,
        unit: *const f32,
        masks: *const u32,
        tokens: *const u32,
        count: u32,
    ) {
        let class_table: shared<[f32; W * CLASS_STRIDE], 16>;
        let matrix: shared<[f32; W * W], 16>;
        let transposed: shared<[f32; W * W], 16>;
        let readout_rows: shared<[f32; P * W], 16>;
        let exchange: shared<[f32]>;
        let (slot, thread, lane, warp, group, i): (u32, u32, u32, u32, u32, u32);
        mov.u32(slot, ctaid.x);
        mov.u32(thread, tid.x);
        and.b32(lane, thread, 31);
        shr.u32(warp, thread, 5);
        and.b32(group, lane, 24);
        and.b32(i, lane, 7);
        let mask: u32;
        let p: u64;
        mad.wide.u32(p, slot, 4, masks);
        ld.global.u32(mask, [p]);
        running(mask);
        let (e, a, u, numerator, denominator, readout): (u64, u64, u64, u64, u64, u64);
        mad.wide.u32(e, slot, 4 * PARAMETERS, params);
        add.u64(a, e, 4 * P * W);
        mad.wide.u32(u, slot, 4 * P * W, unit);
        table::<NUMERATOR>(numerator, e, u, mask);
        table::<DENOMINATOR>(denominator, e, u, mask);
        table::<CLASS>(readout, e, u, mask);

        note("stage the readout by channel and by class, A and its transpose, the operands");
        let (at, base): (u32, u32);
        let inside: pred;
        mov.u32(base, class_table);
        stage_classes::<TRAIN_THREADS, 4>(readout, base, thread);
        mov.u32(base, readout_rows);
        stage_operand::<TRAIN_THREADS, 4>(readout, base, thread);
        setp.lt.u32(inside, thread, W * 8);
        mov.u32(base, matrix);
        if inside {
            let (v, k, q): ([f32; 4], u32, u32);
            mad.wide.u32(p, thread, 16, a);
            ld.global.v4.f32((v[0], v[1], v[2], v[3]), [p]);
            mad.lo.u32(at, thread, 16, base);
            st.shared.v4.f32([at], (v[0], v[1], v[2], v[3]));
            shr.u32(k, thread, 3);
            and.b32(q, thread, 7);
            mov.u32(base, transposed);
            mad.lo.u32(at, q, 512, base);
            mad.lo.u32(at, k, 4, at);
            for e in 0..4 {
                st.shared.f32([at + 128 * e], v[e]);
            }
        }
        let (operands, operand_a, operand_b): (u32, u32, u32);
        mov.u32(operands, exchange);
        add.u32(operands, operands, TRAIN_WARPS * EXCHANGE);
        stage_operand::<TRAIN_THREADS, 4>(numerator, operands, thread);
        add.u32(operand_b, operands, 4 * P * W);
        stage_operand::<TRAIN_THREADS, 4>(denominator, operand_b, thread);
        mov.u32(operand_a, operands);
        bar.sync(0);

        note("where the lane's row, tile and columns are");
        let (buffer, row_at, rows_at, tile_at): (u32, u32, u32, u32);
        let (columns, columns_t, classes, readout_at): (u32, u32, u32, u32);
        mov.u32(buffer, exchange);
        mad.lo.u32(buffer, warp, EXCHANGE, buffer);
        mad.lo.u32(row_at, lane, 4, buffer);
        mad.lo.u32(rows_at, group, 4, buffer);
        mad.lo.u32(tile_at, i, 4 * GROUP, rows_at);
        mov.u32(columns, matrix);
        mad.lo.u32(columns, i, 16, columns);
        mov.u32(columns_t, transposed);
        mad.lo.u32(columns_t, i, 16, columns_t);
        mov.u32(classes, class_table);
        mad.lo.u32(classes, i, 16, classes);
        mov.u32(readout_at, readout_rows);
        mad.lo.u32(readout_at, i, 16 * P, readout_at);

        let (row, start, n_rows): (u32, u32, u32);
        let stop: pred;
        mov.u32(row, thread);
        mov.u32(n_rows, TRAIN_ROWS);
        label(chunk);
        sub.u32(start, row, lane);
        setp.ge.u32(stop, start, count);
        if stop {
            bra.uni(finished);
        }

        note("forward: the input's norm, A, ReLU, the branch, the residual");
        let token: u32;
        let (x, skip): ([f32; 32], [f32; 32]);
        mad.wide.u32(p, row, 4, tokens);
        ld.global.u32(token, [p]);
        embed(x, operand_a, operand_b, token);
        let (bits, inv_in, scale): (u32, f32, f32);
        let off: pred;
        and.b32(bits, mask, SKIP | FFN_INPUT);
        setp.eq.u32(off, bits, 0);
        mov.f32(inv_in, 1.0);
        if off {
            bra.uni(raw_input);
        }
        rms_inverse(inv_in, x);
        label(raw_input);
        let on: pred;
        and.b32(bits, mask, SKIP);
        setp.ne.u32(on, bits, 0);
        selp.f32(scale, inv_in, 1.0, on);
        for j in 0..32 {
            mul.rn.f32(skip[j], x[j], scale);
        }
        and.b32(bits, mask, FFN_INPUT);
        setp.ne.u32(on, bits, 0);
        selp.f32(scale, inv_in, 1.0, on);
        for j in 0..32 {
            mul.rn.f32(x[j], x[j], scale);
        }
        let (slot_row, q_at): (u32, u64);
        mad.lo.u32(slot_row, slot, n_rows, row);
        mad.wide.u32(q_at, slot_row, 128, inputs);
        for q in 0..8 {
            st.global.v4.f32(
                [q_at + 16 * q],
                (x[4 * q], x[4 * q + 1], x[4 * q + 2], x[4 * q + 3]),
            );
        }
        put_row(row_at, x);

        let tile: [f32; 32];
        layer::<true, 128>(tile, rows_at, columns);
        put_tile(tile_at, tile);
        take_row(x, row_at);
        mad.wide.u32(q_at, slot_row, 128, spill);
        for q in 0..8 {
            st.global.v4.f32(
                [q_at + 16 * q],
                (x[4 * q], x[4 * q + 1], x[4 * q + 2], x[4 * q + 3]),
            );
        }
        let (inv_pre, inv_branch, inv_hidden): (f32, f32, f32);
        normalize_keep::<PRE_RELU>(x, inv_pre, mask);
        for j in 0..32 {
            max.f32(x[j], x[j], 0.0);
        }
        normalize_keep::<BRANCH>(x, inv_branch, mask);
        for j in 0..32 {
            add.rn.f32(x[j], skip[j], x[j]);
        }
        normalize_keep::<HIDDEN>(x, inv_hidden, mask);
        mad.wide.u32(q_at, slot_row, 128, hidden);
        for q in 0..8 {
            st.global.v4.f32(
                [q_at + 16 * q],
                (x[4 * q], x[4 * q + 1], x[4 * q + 2], x[4 * q + 3]),
            );
        }

        note("scores of the readout");
        let (last, chosen): (f32, f32);
        mov.f32(chosen, 0.0);
        add.u64(p, readout, 96 * 4 * W);
        score_of(last, x, p);
        put_row(row_at, x);
        let z: [f32; 96];
        scores(z, rows_at, classes);
        let (inv_logits, own_best, own_total): (f32, f32, f32);
        let inverses: [f32; 8];
        mov.f32(inv_logits, 1.0);
        for r in 0..8 {
            mov.f32(inverses[r], 1.0);
        }
        and.b32(bits, mask, LOGITS);
        setp.eq.u32(off, bits, 0);
        if off {
            bra.uni(raw_scores);
        }
        normalize_scores(z, last, chosen, inv_logits, inverses, group, i);
        label(raw_scores);

        note("softmax: the largest score and the sum of the exponentials of each row");
        let (tails, m, total): ([f32; 8], [f32; 8], [f32; 8]);
        let peer: f32;
        spread(tails, last, group);
        for r in 0..8 {
            mov.f32(m[r], tails[r]);
            for c in 0..12 {
                max.f32(m[r], m[r], z[12 * r + c]);
            }
        }
        for b in 0..3 {
            for r in 0..8 {
                shfl.sync.bfly.b32(peer, m[r], 1 << b, 31, ALL);
                max.f32(m[r], m[r], peer);
            }
        }
        let first: pred;
        setp.eq.u32(first, i, 0);
        note("the targets, for the sum of the exponentials of the other classes");
        let (four_i, at_group): (u32, u32);
        let (targets, share): ([u32; 8], [f32; 8]);
        let (lab96, label): (pred, pred);
        shl.b32(four_i, i, 2);
        add.u32(at_group, start, group);
        mad.wide.u32(p, at_group, 4, tokens);
        ld.global
            .v4
            .u32((targets[0], targets[1], targets[2], targets[3]), [p]);
        ld.global
            .v4
            .u32((targets[4], targets[5], targets[6], targets[7]), [p + 16]);
        for r in 0..8 {
            shr.u32(targets[r], targets[r], 16);
        }
        for r in 0..8 {
            let (t, s): ([f32; 4], [f32; 4]);
            let (q, rest, cls): (f32, f32, u32);
            for e in 0..4 {
                for j in 0..3 {
                    sub.rn.f32(q, z[12 * r + 4 * j + e], m[r]);
                    mul.rn.f32(q, q, 1.4426950408889634);
                    ex2.approx.f32(q, q);
                    add.u32(cls, four_i, e + 32 * j);
                    setp.eq.u32(label, cls, targets[r]);
                    selp.f32(rest, 0.0, q, label);
                    if j == 0 {
                        mov.f32(t[e], q);
                        mov.f32(s[e], rest);
                    } else {
                        add.rn.f32(t[e], t[e], q);
                        add.rn.f32(s[e], s[e], rest);
                    }
                }
            }
            sub.rn.f32(q, tails[r], m[r]);
            mul.rn.f32(q, q, 1.4426950408889634);
            ex2.approx.f32(q, q);
            selp.f32(q, q, 0.0, first);
            setp.eq.u32(lab96, targets[r], 96);
            selp.f32(rest, 0.0, q, lab96);
            add.rn.f32(t[0], t[0], q);
            add.rn.f32(s[0], s[0], rest);
            add.rn.f32(t[0], t[0], t[1]);
            add.rn.f32(s[0], s[0], s[1]);
            add.rn.f32(t[2], t[2], t[3]);
            add.rn.f32(s[2], s[2], s[3]);
            add.rn.f32(total[r], t[0], t[2]);
            add.rn.f32(share[r], s[0], s[2]);
        }
        sum_group(total);
        sum_group(share);
        for r in 0..8 {
            div.rn.f32(share[r], share[r], total[r]);
            neg.f32(share[r], share[r]);
        }
        let own_share: f32;
        own_row(own_best, m, i);
        own_row(own_total, total, i);
        own_row(own_share, share, i);

        note("the gradient of the scores, in place");
        let dlast: f32;
        let dots_own: f32;
        let (n_f, target): (f32, u32);
        cvt.rn.f32.u32(n_f, count);
        shr.u32(target, token, 16);
        setp.eq.u32(lab96, target, 96);
        class_gradient(dlast, last, own_best, own_total, lab96, own_share, n_f);
        let dl_tails: [f32; 8];
        if off {
            bra.uni(plain_scores);
        }
        note("RMSNorm of the scores: first its dot with the gradient");
        let (dots, d_tmp): ([f32; 8], f32);
        spread(dl_tails, dlast, group);
        for r in 0..8 {
            let (t, d): ([f32; 4], f32);
            for e in 0..4 {
                mov.f32(t[e], 0.0);
                for j in 0..3 {
                    let cls: u32;
                    add.u32(cls, four_i, e + 32 * j);
                    setp.eq.u32(label, cls, targets[r]);
                    class_gradient(
                        d,
                        z[12 * r + 4 * j + e],
                        m[r],
                        total[r],
                        label,
                        share[r],
                        n_f,
                    );
                    fma.rn.f32(t[e], z[12 * r + 4 * j + e], d, t[e]);
                }
            }
            selp.f32(d_tmp, tails[r], 0.0, first);
            selp.f32(peer, dl_tails[r], 0.0, first);
            fma.rn.f32(t[0], d_tmp, peer, t[0]);
            add.rn.f32(t[0], t[0], t[1]);
            add.rn.f32(t[2], t[2], t[3]);
            add.rn.f32(dots[r], t[0], t[2]);
        }
        sum_group(dots);
        for r in 0..8 {
            mul.rn.f32(dots[r], dots[r], 1.0 / (P as f32));
        }
        own_row(dots_own, dots, i);
        for r in 0..8 {
            let d: f32;
            for e in 0..4 {
                for j in 0..3 {
                    let (cls, idx): (u32, u32);
                    add.u32(cls, four_i, e + 32 * j);
                    setp.eq.u32(label, cls, targets[r]);
                    class_gradient(
                        d,
                        z[12 * r + 4 * j + e],
                        m[r],
                        total[r],
                        label,
                        share[r],
                        n_f,
                    );
                    mul.rn.f32(peer, z[12 * r + 4 * j + e], dots[r]);
                    sub.rn.f32(d, d, peer);
                    mul.rn.f32(z[12 * r + 4 * j + e], d, inverses[r]);
                }
            }
        }
        mul.rn.f32(peer, last, dots_own);
        sub.rn.f32(dlast, dlast, peer);
        mul.rn.f32(dlast, dlast, inv_logits);
        bra.uni(scores_done);

        label(plain_scores);
        for r in 0..8 {
            for e in 0..4 {
                for j in 0..3 {
                    let cls: u32;
                    add.u32(cls, four_i, e + 32 * j);
                    setp.eq.u32(label, cls, targets[r]);
                    class_gradient(
                        z[12 * r + 4 * j + e],
                        z[12 * r + 4 * j + e],
                        m[r],
                        total[r],
                        label,
                        share[r],
                        n_f,
                    );
                }
            }
        }
        label(scores_done);

        note("the gradient of the raw scores goes to global memory");
        let (dl_row, dl_at): (u64, u64);
        let first_row: u32;
        mad.lo.u32(first_row, slot, n_rows, at_group);
        mad.wide.u32(dl_row, first_row, 4 * CLASS_ROW, dlogits);
        mad.wide.u32(dl_at, i, 16, dl_row);
        for r in 0..8 {
            for j in 0..3 {
                let c = 12 * r + 4 * j;
                st.global.v4.f32(
                    [dl_at + 4 * CLASS_ROW * r + 128 * j],
                    (z[c], z[c + 1], z[c + 2], z[c + 3]),
                );
            }
        }
        mad.wide.u32(p, slot_row, 4 * CLASS_ROW, dlogits);
        st.global.f32([p + 384], dlast);

        note("back through the readout, the classes in order");
        let dh: [f32; 32];
        let e96: [f32; 4];
        spread(dl_tails, dlast, group);
        readout_round::<0, true>(dh, z, tile_at, rows_at, readout_at);
        readout_round::<1, false>(dh, z, tile_at, rows_at, readout_at);
        readout_round::<2, false>(dh, z, tile_at, rows_at, readout_at);
        ld.shared
            .v4
            .f32((e96[0], e96[1], e96[2], e96[3]), [readout_at + 16 * 96]);
        for e in 0..4 {
            for r in 0..8 {
                fma.rn
                    .f32(dh[8 * e + r], dl_tails[r], e96[e], dh[8 * e + r]);
            }
        }
        put_tile(tile_at, dh);
        let (dres, y): ([f32; 32], [f32; 32]);
        take_row(dres, row_at);
        and.b32(bits, mask, HIDDEN);
        setp.eq.u32(off, bits, 0);
        if off {
            bra.uni(hidden_done);
        }
        mad.wide.u32(q_at, slot_row, 128, hidden);
        for q in 0..8 {
            ld.global.v4.f32(
                (y[4 * q], y[4 * q + 1], y[4 * q + 2], y[4 * q + 3]),
                [q_at + 16 * q],
            );
        }
        norm_adjoint(dres, y, inv_hidden);
        label(hidden_done);

        note("back through the branch, the activation and A");
        let (np, dp): ([f32; 32], [f32; 32]);
        mad.wide.u32(q_at, slot_row, 128, spill);
        for q in 0..8 {
            ld.global.v4.f32(
                (np[4 * q], np[4 * q + 1], np[4 * q + 2], np[4 * q + 3]),
                [q_at + 16 * q],
            );
        }
        for j in 0..32 {
            mul.rn.f32(np[j], np[j], inv_pre);
            mov.f32(dp[j], dres[j]);
        }
        and.b32(bits, mask, BRANCH);
        setp.eq.u32(off, bits, 0);
        if off {
            bra.uni(branch_done);
        }
        for j in 0..32 {
            max.f32(y[j], np[j], 0.0);
            mul.rn.f32(y[j], y[j], inv_branch);
        }
        norm_adjoint(dp, y, inv_branch);
        label(branch_done);
        for j in 0..32 {
            let positive: pred;
            setp.gt.f32(positive, np[j], 0.0);
            selp.f32(dp[j], dp[j], 0.0, positive);
        }
        and.b32(bits, mask, PRE_RELU);
        setp.eq.u32(off, bits, 0);
        if off {
            bra.uni(pre_done);
        }
        norm_adjoint(dp, np, inv_pre);
        label(pre_done);
        mad.wide.u32(q_at, slot_row, 128, dpre);
        for q in 0..8 {
            st.global.v4.f32(
                [q_at + 16 * q],
                (dp[4 * q], dp[4 * q + 1], dp[4 * q + 2], dp[4 * q + 3]),
            );
        }
        put_row(row_at, dp);
        layer::<true, 128>(tile, rows_at, columns_t);
        put_tile(tile_at, tile);
        take_row(dp, row_at);

        note("the gradient of the raw sum of the operands: dp is now the FFN input's");
        let (skip_on, ffn_on): (pred, pred);
        and.b32(bits, mask, SKIP);
        setp.ne.u32(skip_on, bits, 0);
        and.b32(bits, mask, FFN_INPUT);
        setp.ne.u32(ffn_on, bits, 0);
        and.b32(bits, mask, SKIP | FFN_INPUT);
        setp.eq.u32(off, bits, 0);
        if off {
            bra.uni(raw_sum);
        }
        embed(y, operand_a, operand_b, token);
        for j in 0..32 {
            let sum: f32;
            mul.rn.f32(y[j], y[j], inv_in);
            add.rn.f32(sum, dp[j], dres[j]);
            selp.f32(sum, sum, dres[j], ffn_on);
            selp.f32(np[j], sum, dp[j], skip_on);
        }
        norm_adjoint(np, y, inv_in);
        for j in 0..32 {
            let (with_input, with_residual): (f32, f32);
            add.rn.f32(with_input, np[j], dp[j]);
            add.rn.f32(with_residual, np[j], dres[j]);
            selp.f32(with_input, np[j], with_input, ffn_on);
            selp.f32(np[j], with_input, with_residual, skip_on);
        }
        bra.uni(sum_done);
        label(raw_sum);
        for j in 0..32 {
            add.rn.f32(np[j], dp[j], dres[j]);
        }
        label(sum_done);
        mad.wide.u32(q_at, slot_row, 128, draw);
        for q in 0..8 {
            st.global.v4.f32(
                [q_at + 16 * q],
                (np[4 * q], np[4 * q + 1], np[4 * q + 2], np[4 * q + 3]),
            );
        }
        add.u32(row, row, TRAIN_THREADS);
        bra.uni(chunk);
        label(finished);
    }

    /// Rows of the table of sums: 97 words padded to whole eights, then the 32 rows of A.
    const SUM_ROWS: usize = 104 + W;
    /// Threads that hold a tile of sums: eight rows of the table by four columns each.
    const TILE_THREADS: usize = SUM_ROWS;
    pub const UPDATE_THREADS: usize = 160;

    /// Add to `acc` what the lookups of one word contribute, in row order. `offsets` bounds the
    /// word's `entries`, each of which is a row and whether the word is its denominator. Either
    /// the normalized operands or, where `RAW`, the others.
    fn lookups<const RAW: bool>(
        acc: [f32; 32],
        offsets: u64,
        entries: u64,
        draw: u64,
        word: u32,
        mask: u32,
    ) {
        let (at, end, numerator, denominator): (u32, u32, u32, u32);
        let p: u64;
        let more: pred;
        mad.wide.u32(p, word, 4, offsets);
        ld.global.u32(at, [p]);
        ld.global.u32(end, [p + 4]);
        and.b32(numerator, mask, NUMERATOR);
        and.b32(denominator, mask, DENOMINATOR);
        setp.lt.u32(more, at, end);
        if !more {
            bra(done);
        }
        label(next);
        let (entry, row, site): (u32, u32, u32);
        let (second, include): (pred, pred);
        let dx: [f32; 32];
        mad.wide.u32(p, at, 4, entries);
        ld.global.u32(entry, [p]);
        shr.u32(row, entry, 1);
        and.b32(entry, entry, 1);
        setp.ne.u32(second, entry, 0);
        selp.u32(site, denominator, numerator, second);
        if RAW {
            setp.eq.u32(include, site, 0);
        } else {
            setp.ne.u32(include, site, 0);
        }
        mad.wide.u32(p, row, 4 * W, draw);
        for q in 0..8 {
            ld.global.v4.f32(
                (dx[4 * q], dx[4 * q + 1], dx[4 * q + 2], dx[4 * q + 3]),
                [p + 16 * q],
            );
        }
        for k in 0..16 {
            let (even, odd, sum): (f32, f32, f32);
            neg.f32(odd, dx[2 * k]);
            selp.f32(even, dx[2 * k + 1], dx[2 * k], second);
            selp.f32(odd, odd, dx[2 * k + 1], second);
            add.rn.f32(sum, acc[2 * k], even);
            selp.f32(acc[2 * k], sum, acc[2 * k], include);
            add.rn.f32(sum, acc[2 * k + 1], odd);
            selp.f32(acc[2 * k + 1], sum, acc[2 * k + 1], include);
        }
        add.u32(at, at, 1);
        setp.lt.u32(more, at, end);
        if more {
            bra(next);
        }
        label(done);
    }

    /// Sum the batch, then move every parameter of a slot by one AdamW update and renormalize
    /// its words. The rows of the batch that `train` left are the factors of the sums, which
    /// are taken row by row. `PROBE` also writes the gradient.
    #[reqntid(UPDATE_THREADS)]
    #[instances(false, true)]
    pub unsafe extern "ptx-kernel" fn update<const PROBE: bool>(
        params: *mut f32,
        moments: *mut f32,
        variances: *mut f32,
        unit: *mut f32,
        gradients: *mut f32,
        inputs: *const f32,
        hidden: *const f32,
        dlogits: *const f32,
        dpre: *const f32,
        draw: *const f32,
        masks: *const u32,
        offsets: *const u32,
        entries: *const u32,
        count: u32,
        rate: f32,
        decay: f32,
        bc1: f32,
        bc2root: f32,
    ) {
        let table: shared<[f32; SUM_ROWS * W], 16>;
        let (slot, thread, mask, at): (u32, u32, u32, u32);
        let p: u64;
        mov.u32(slot, ctaid.x);
        mov.u32(thread, tid.x);
        mad.wide.u32(p, slot, 4, masks);
        ld.global.u32(mask, [p]);
        running(mask);

        note("tiles of the two sums, a row of the batch at a time");
        let (idle, more): (pred, pred);
        setp.ge.u32(idle, thread, TILE_THREADS);
        if idle {
            bra(summed);
        }
        let (oct, quad, kind, stride, row): (u32, u32, u32, u32, u32);
        let (left, right, dl, fi, hs, ps): (u64, u64, u64, u64, u64, u64);
        let word_tile: pred;
        shr.u32(oct, thread, 3);
        and.b32(quad, thread, 7);
        setp.lt.u32(word_tile, oct, 13);
        mad.wide.u32(dl, slot, 4 * TRAIN_ROWS * CLASS_ROW, dlogits);
        mad.wide.u32(fi, slot, 4 * TRAIN_ROWS * W, inputs);
        mad.wide.u32(hs, slot, 4 * TRAIN_ROWS * W, hidden);
        mad.wide.u32(ps, slot, 4 * TRAIN_ROWS * W, dpre);
        selp.b64(left, dl, fi, word_tile);
        selp.b64(right, hs, ps, word_tile);
        selp.u32(stride, 4 * CLASS_ROW, 4 * W, word_tile);
        sub.u32(kind, oct, 13);
        selp.u32(kind, oct, kind, word_tile);
        mad.wide.u32(left, kind, 32, left);
        mad.wide.u32(right, quad, 16, right);
        let acc: [f32; 32];
        for j in 0..32 {
            mov.f32(acc[j], 0.0);
        }
        mov.u32(row, 0);
        label(rows);
        let (x, y): ([f32; 32], [f32; 16]);
        for u in 0..4 {
            let (lp, rp): (u64, u64);
            let here: u32;
            add.u32(here, row, u);
            mad.wide.u32(lp, here, stride, left);
            mad.wide.u32(rp, here, 4 * W, right);
            let c = 8 * u;
            ld.global.v4.f32((x[c], x[c + 1], x[c + 2], x[c + 3]), [lp]);
            ld.global
                .v4
                .f32((x[c + 4], x[c + 5], x[c + 6], x[c + 7]), [lp + 16]);
            ld.global
                .v4
                .f32((y[4 * u], y[4 * u + 1], y[4 * u + 2], y[4 * u + 3]), [rp]);
        }
        for u in 0..4 {
            for e in 0..4 {
                for r in 0..8 {
                    fma.rn
                        .f32(acc[8 * e + r], x[8 * u + r], y[4 * u + e], acc[8 * e + r]);
                }
            }
        }
        add.u32(row, row, 4);
        setp.lt.u32(more, row, count);
        if more {
            bra.uni(rows);
        }
        mov.u32(at, table);
        mad.lo.u32(at, oct, 1024, at);
        mad.lo.u32(at, quad, 16, at);
        for r in 0..8 {
            st.shared.v4.f32(
                [at + 128 * r],
                (acc[r], acc[8 + r], acc[16 + r], acc[24 + r]),
            );
        }
        label(summed);
        bar.sync(0);

        note("one thread per row of the parameters");
        let (word, word_row): (pred, u32);
        setp.ge.u32(idle, thread, PARAMETERS / W);
        if idle {
            ret();
        }
        setp.lt.u32(word, thread, P);
        selp.u32(word_row, 0, 7, word);
        add.u32(word_row, word_row, thread);
        mov.u32(at, table);
        mad.lo.u32(at, word_row, 128, at);
        let (g, value, m, v): ([f32; 32], [f32; 32], [f32; 32], [f32; 32]);
        for q in 0..8 {
            ld.shared.v4.f32(
                (g[4 * q], g[4 * q + 1], g[4 * q + 2], g[4 * q + 3]),
                [at + 16 * q],
            );
        }
        let index: u32;
        let (pp, mp, vp, gp): (u64, u64, u64, u64);
        mad.lo.u32(index, slot, PARAMETERS / W, thread);
        mad.wide.u32(pp, index, 4 * W, params);
        mad.wide.u32(mp, index, 4 * W, moments);
        mad.wide.u32(vp, index, 4 * W, variances);
        mad.wide.u32(gp, index, 4 * W, gradients);
        for q in 0..8 {
            let c = 4 * q;
            ld.global.v4.f32(
                (value[c], value[c + 1], value[c + 2], value[c + 3]),
                [pp + 16 * q],
            );
            ld.global
                .v4
                .f32((m[c], m[c + 1], m[c + 2], m[c + 3]), [mp + 16 * q]);
            ld.global
                .v4
                .f32((v[c], v[c + 1], v[c + 2], v[c + 3]), [vp + 16 * q]);
        }

        note("the gradient of a word: its readout, then what its lookups add");
        let (bits, inv, off): (u32, f32, pred);
        if !word {
            bra(no_word);
        }
        let (y, eg, class_on, dx_slot): ([f32; 32], [f32; 32], pred, u64);
        rms_inverse(inv, value);
        for j in 0..32 {
            mul.rn.f32(y[j], value[j], inv);
        }
        mad.wide.u32(dx_slot, slot, 4 * TRAIN_ROWS * W, draw);
        and.b32(bits, mask, CLASS);
        setp.ne.u32(class_on, bits, 0);
        for j in 0..32 {
            selp.f32(eg[j], g[j], 0.0, class_on);
        }
        and.b32(bits, mask, NUMERATOR | DENOMINATOR);
        setp.eq.u32(off, bits, 0);
        if off {
            bra.uni(no_normalized);
        }
        lookups::<false>(eg, offsets, entries, dx_slot, thread, mask);
        label(no_normalized);
        and.b32(bits, mask, NUMERATOR | DENOMINATOR | CLASS);
        setp.eq.u32(off, bits, 0);
        if off {
            bra.uni(no_adjoint);
        }
        norm_adjoint(eg, y, inv);
        for j in 0..32 {
            let sum: f32;
            add.rn.f32(sum, g[j], eg[j]);
            selp.f32(g[j], eg[j], sum, class_on);
        }
        label(no_adjoint);
        and.b32(bits, mask, NUMERATOR | DENOMINATOR);
        setp.eq.u32(off, bits, NUMERATOR | DENOMINATOR);
        if off {
            bra.uni(no_raw);
        }
        lookups::<true>(g, offsets, entries, dx_slot, thread, mask);
        label(no_raw);
        label(no_word);

        note("AdamW");
        if PROBE {
            for q in 0..8 {
                st.global.v4.f32(
                    [gp + 16 * q],
                    (g[4 * q], g[4 * q + 1], g[4 * q + 2], g[4 * q + 3]),
                );
            }
        }
        let (speed, shrink): (f32, f32);
        div.rn.f32(speed, rate, bc1);
        mul.rn.f32(shrink, rate, decay);
        sub.rn.f32(shrink, 1.0, shrink);
        for j in 0..32 {
            let z: f32;
            sub.rn.f32(z, g[j], m[j]);
            fma.rn.f32(m[j], 0.1, z, m[j]);
            mul.rn.f32(z, g[j], g[j]);
            mul.rn.f32(v[j], v[j], 0.98);
            fma.rn.f32(v[j], 0.02, z, v[j]);
            sqrt.rn.f32(z, v[j]);
            div.rn.f32(z, z, bc2root);
            add.rn.f32(z, z, 1e-8);
            mul.rn.f32(g[j], m[j], speed);
            div.rn.f32(g[j], g[j], z);
            mul.rn.f32(value[j], value[j], shrink);
            sub.rn.f32(value[j], value[j], g[j]);
        }
        for q in 0..8 {
            let c = 4 * q;
            st.global.v4.f32(
                [pp + 16 * q],
                (value[c], value[c + 1], value[c + 2], value[c + 3]),
            );
            st.global
                .v4
                .f32([mp + 16 * q], (m[c], m[c + 1], m[c + 2], m[c + 3]));
            st.global
                .v4
                .f32([vp + 16 * q], (v[c], v[c + 1], v[c + 2], v[c + 3]));
        }
        if !word {
            ret();
        }
        rms_inverse(inv, value);
        mad.lo.u32(index, slot, P, thread);
        mad.wide.u32(pp, index, 4 * W, unit);
        for j in 0..32 {
            mul.rn.f32(value[j], value[j], inv);
        }
        for q in 0..8 {
            let c = 4 * q;
            st.global.v4.f32(
                [pp + 16 * q],
                (value[c], value[c + 1], value[c + 2], value[c + 3]),
            );
        }
    }

    /// Losses that one thread adds up in row order.
    const LOSS_BATCH: usize = 512;
    pub const FINISH_THREADS: usize = 160;

    /// Close an update of a slot. The log gets the sum of the losses that `score` left, batch
    /// by batch in row order, and how many equations were right. The weights are kept if no
    /// earlier update had as many. A slot is done when all are right or a loss is not finite.
    #[reqntid(FINISH_THREADS)]
    pub unsafe extern "ptx-kernel" fn finish(
        totals: *mut f64,
        counts: *mut u32,
        best: *mut f32,
        peaks: *mut u32,
        masks: *mut u32,
        hits: *mut u32,
        losses: *const f32,
        params: *const f32,
        count: u32,
        stride: u32,
        column: u32,
        columns: u32,
    ) {
        let partials: shared<[f64; 16], 16>;
        let (slot, thread, mask, correct, peak): (u32, u32, u32, u32, u32);
        let p: u64;
        mov.u32(slot, ctaid.x);
        mov.u32(thread, tid.x);
        mad.wide.u32(p, slot, 4, masks);
        ld.global.u32(mask, [p]);
        running(mask);
        mad.wide.u32(p, slot, 4, hits);
        ld.global.u32(correct, [p]);
        note("one more than the most equations any earlier update had right, or zero");
        mad.wide.u32(p, slot, 4, peaks);
        ld.global.u32(peak, [p]);

        let (row, end, at, index): (u32, u32, u32, u32);
        let (idle, more): (pred, pred);
        let (sum, x): (f64, f64);
        mov.f64(sum, 0f64);
        mov.u32(at, partials);
        mad.lo.u32(at, thread, 8, at);
        mul.lo.u32(row, thread, LOSS_BATCH);
        setp.ge.u32(idle, row, count);
        if idle {
            bra(summed);
        }
        add.u32(end, row, LOSS_BATCH);
        min.u32(end, end, count);
        mad.lo.u32(index, slot, stride, row);
        mad.wide.u32(p, index, 4, losses);
        label(next);
        let y: [f32; 4];
        ld.global.v4.f32((y[0], y[1], y[2], y[3]), [p]);
        for j in 0..4 {
            cvt.f64.f32(x, y[j]);
            add.rn.f64(sum, sum, x);
        }
        add.u64(p, p, 16);
        add.u32(row, row, 4);
        setp.lt.u32(more, row, end);
        if more {
            bra(next);
        }
        st.shared.f64([at], sum);
        label(summed);
        bar.sync(0);

        let (first, worse, infinite, all): (pred, pred, pred, pred);
        setp.ne.u32(first, thread, 0);
        if first {
            bra(keep);
        }
        mov.u32(at, partials);
        mov.f64(sum, 0f64);
        mov.u32(row, 0);
        label(batches);
        ld.shared.f64(x, [at]);
        add.rn.f64(sum, sum, x);
        add.u32(at, at, 8);
        add.u32(row, row, LOSS_BATCH);
        setp.lt.u32(more, row, count);
        if more {
            bra(batches);
        }
        mad.lo.u32(index, slot, columns, column);
        mad.wide.u32(p, index, 8, totals);
        st.global.f64([p], sum);
        mad.wide.u32(p, index, 4, counts);
        st.global.u32([p], correct);
        mad.wide.u32(p, slot, 4, hits);
        st.global.u32([p], 0);
        testp.finite.f64(infinite, sum);
        setp.eq.u32(all, correct, count);
        mad.wide.u32(p, slot, 4, masks);
        or.b32(mask, mask, DONE);
        if all {
            st.global.u32([p], mask);
        }
        if !infinite {
            st.global.u32([p], mask);
        }
        label(keep);
        setp.lt.u32(worse, correct, peak);
        if worse {
            ret();
        }
        setp.eq.u32(first, thread, 0);
        if first {
            add.u32(peak, correct, 1);
            mad.wide.u32(p, slot, 4, peaks);
            st.global.u32([p], peak);
        }
        setp.ge.u32(idle, thread, PARAMETERS / W);
        if idle {
            ret();
        }
        let (from, to): (u64, u64);
        mad.lo.u32(index, slot, PARAMETERS / W, thread);
        mad.wide.u32(from, index, 4 * W, params);
        mad.wide.u32(to, index, 4 * W, best);
        for q in 0..8 {
            let v: [f32; 4];
            ld.global.v4.f32((v[0], v[1], v[2], v[3]), [from + 16 * q]);
            st.global.v4.f32([to + 16 * q], (v[0], v[1], v[2], v[3]));
        }
    }
}
