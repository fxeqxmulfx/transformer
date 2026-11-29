//! Kernels that train one W32 residual stack of any depth, in a few launches per update. Every
//! sum, product and rounding step keeps the order of the single-model kernels in `dense`,
//! `lookup` and upstream `gemm`/`ops`, so a run has the same bits in either engine.
//!
//! A warp owns 32 equations. Row-wise work has one equation per lane. Matrix products use a
//! tile per lane: lane `8 g + i` holds rows `8 g..8 g + 8` and the `i`-th group of columns.
//! The two layouts exchange data through a buffer of 32 channels by 32 rows in shared memory.
//! The matrices stay in global memory, so a stack may be deeper than shared memory holds.
#[kernite_macros::kernels]
pub mod kernels {
    pub const P: usize = 97;
    pub const W: usize = 32;
    /// Floats of E, which the matrices of the layers follow, each 32 rows of 32.
    pub const E: usize = P * W;
    /// Floats from one channel of the class table to the next.
    pub const CLASS_STRIDE: usize = 100;
    /// Floats between the groups of four channels of an exchange buffer. The four floats past
    /// the 128 of a group spread the stores of a tile over all 32 banks.
    const GROUP: usize = 4 * 32 + 4;
    /// Floats of a warp's exchange buffer.
    const EXCHANGE: usize = 8 * GROUP;
    const ALL: u32 = 0xffffffff;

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
    }

    /// E[a] plus the rotated E[b] of one equation.
    fn embed(raw: [f32; 32], params: u64, token: u32) {
        let (a, b): (u32, u32);
        let (pa, pb): (u64, u64);
        and.b32(a, token, 255);
        bfe.u32(b, token, 8, 8);
        mad.wide.u32(pa, a, 4 * W, params);
        mad.wide.u32(pb, b, 4 * W, params);
        for q in 0..8 {
            let (u, v): ([f32; 4], [f32; 4]);
            ld.global.v4.f32((u[0], u[1], u[2], u[3]), [pa + 16 * q]);
            ld.global.v4.f32((v[0], v[1], v[2], v[3]), [pb + 16 * q]);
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

    /// `tile[8 e + r]` is row `r` of the lane's 8 times column `4 i + e` of a 32 by 32 matrix in
    /// global memory, from zero. `rows` is the exchange buffer at the lane's rows. `columns` is
    /// the matrix at its columns, whose rows are `STEP` bytes apart.
    fn layer<const STEP: usize>(tile: [f32; 32], rows: u32, columns: u64) {
        for j in 0..32 {
            mov.f32(tile[j], 0.0);
        }
        for k in 0..32 {
            let (x, y): ([f32; 8], [f32; 4]);
            let at = 4 * (GROUP * (k / 4) + 32 * (k % 4));
            ld.shared.v4.f32((x[0], x[1], x[2], x[3]), [rows + at]);
            ld.shared.v4.f32((x[4], x[5], x[6], x[7]), [rows + at + 16]);
            ld.global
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
    /// `classes` is the class table, by channel and then class, at class `4 i`.
    fn scores(z: [f32; 96], rows: u32, classes: u64) {
        for j in 0..96 {
            mov.f32(z[j], 0.0);
        }
        let (xs, left): (u32, u32);
        let ys: u64;
        let more: pred;
        mov.u32(xs, rows);
        mov.u64(ys, classes);
        mov.u32(left, 8);
        label(next);
        for u in 0..4 {
            let (x, y): ([f32; 8], [f32; 12]);
            ld.shared.v4.f32((x[0], x[1], x[2], x[3]), [xs + 128 * u]);
            ld.shared
                .v4
                .f32((x[4], x[5], x[6], x[7]), [xs + 128 * u + 16]);
            for j in 0..3 {
                ld.global.v4.f32(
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
        add.u64(ys, ys, 16 * CLASS_STRIDE);
        sub.u32(left, left, 1);
        setp.ne.u32(more, left, 0);
        if more {
            bra.uni(next);
        }
        bar.warp.sync(ALL);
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

    /// `E^T` by channel and then class, `CLASS_STRIDE` floats between channels. One block of 97
    /// threads, one per word.
    #[reqntid(97)]
    pub unsafe extern "ptx-kernel" fn class_table(classes: *mut f32, params: *const f32) {
        let (word, at): (u32, u32);
        let (src, dst): (u64, u64);
        mov.u32(word, tid.x);
        mad.wide.u32(src, word, 4 * W, params);
        mad.wide.u32(dst, word, 4, classes);
        for q in 0..8 {
            let v: [f32; 4];
            ld.global.v4.f32((v[0], v[1], v[2], v[3]), [src + 16 * q]);
            for j in 0..4 {
                st.global.f32([dst + 4 * CLASS_STRIDE * (4 * q + j)], v[j]);
            }
        }
    }

    /// Score `count` equations with an embedding and a stack of `depth` matrices. One warp per
    /// 32 rows of `tokens`, which pack `a | b << 8 | target << 16`, padded to a multiple of 32.
    /// `losses` has a float per row, `hits` one counter that is added to.
    #[reqntid(32)]
    pub unsafe extern "ptx-kernel" fn score(
        losses: *mut f32,
        hits: *mut u32,
        params: *const f32,
        classes: *const f32,
        tokens: *const u32,
        count: u32,
        depth: u32,
        scale: f32,
    ) {
        let exchange: shared<[f32; EXCHANGE], 16>;
        let (lane, group, i, row, start): (u32, u32, u32, u32, u32);
        let (valid, first): (pred, pred);
        mov.u32(lane, tid.x);
        and.b32(group, lane, 24);
        and.b32(i, lane, 7);
        mov.u32(start, ctaid.x);
        shl.b32(start, start, 5);
        add.u32(row, start, lane);
        setp.lt.u32(valid, row, count);
        setp.eq.u32(first, i, 0);

        note("where the lane's row, tile and columns are");
        let (buffer, row_at, rows_at, tile_at): (u32, u32, u32, u32);
        let (p, columns, class_columns): (u64, u64, u64);
        mov.u32(buffer, exchange);
        mad.lo.u32(row_at, lane, 4, buffer);
        mad.lo.u32(rows_at, group, 4, buffer);
        mad.lo.u32(tile_at, i, 4 * GROUP, rows_at);
        add.u64(columns, params, 4 * E);
        mad.wide.u32(columns, i, 16, columns);
        mad.wide.u32(class_columns, i, 16, classes);

        let token: u32;
        let x: [f32; 32];
        mad.wide.u32(p, row, 4, tokens);
        ld.global.u32(token, [p]);
        embed(x, params, token);

        note("the layers: RMSNorm, the matrix, ReLU, the residual");
        let (ell, at): (u32, u32);
        let more: pred;
        mov.u32(ell, 0);
        label(layers);
        let inv: f32;
        let (r, tile): ([f32; 32], [f32; 32]);
        rms_inverse(inv, x);
        for j in 0..32 {
            mul.rn.f32(r[j], x[j], inv);
        }
        put_row(row_at, r);
        layer::<128>(tile, rows_at, columns);
        put_tile(tile_at, tile);
        take_row(r, row_at);
        for j in 0..32 {
            max.f32(r[j], r[j], 0.0);
            fma.rn.f32(x[j], scale, r[j], x[j]);
        }
        add.u64(columns, columns, 4 * W * W);
        add.u32(ell, ell, 1);
        setp.lt.u32(more, ell, depth);
        if more {
            bra.uni(layers);
        }

        note("the final RMSNorm and the scores of the 97 classes");
        rms_inverse(inv, x);
        for j in 0..32 {
            mul.rn.f32(x[j], x[j], inv);
        }
        let (last, chosen): (f32, f32);
        let target: u32;
        shr.u32(target, token, 16);
        mad.wide.u32(p, target, 4 * W, params);
        score_of(chosen, x, p);
        add.u64(p, params, 96 * 4 * W);
        score_of(last, x, p);
        put_row(row_at, x);
        let z: [f32; 96];
        scores(z, rows_at, class_columns);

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
        mad.wide.u32(p, row, 4, losses);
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
        let hits_now: u32;
        setp.eq.u32(tied, beaten, 0);
        and.pred(hit, hit, tied);
        vote.sync.ballot.b32(votes, hit, ALL);
        popc.b32(hits_now, votes);
        setp.eq.u32(first, lane, 0);
        if first {
            red.global.add.u32([hits], hits_now);
        }
    }
}
