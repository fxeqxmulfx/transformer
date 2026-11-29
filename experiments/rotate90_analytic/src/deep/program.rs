//! Kernels that train one W32 residual stack of any depth, in a few launches per update. Every
//! sum, product and rounding step keeps the order of the single-model kernels in `dense`,
//! `lookup` and upstream `gemm`/`ops`, so a run has the same bits in either engine.
//!
//! A warp owns 32 equations. Row-wise work has one equation per lane. Matrix products use a
//! tile per lane: lane `8 g + i` holds rows `8 g..8 g + 8` and the `i`-th group of columns.
//! The two layouts exchange data through a buffer of 32 channels by 32 rows in shared memory.
//! The matrices stay in global memory, so a stack may be deeper than shared memory holds. The
//! training kernel reads them from shared memory, into which it copies one layer ahead. Its
//! readout reads E and the class table from there too.
//!
//! Instructions that a launch executes once cost a warp four to eight cycles each, because they
//! are not in the instruction cache, where one in a loop costs about one. What runs once per
//! launch is therefore kept in run-time loops.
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
    /// global memory, added to `tile`, or to zero where `FIRST`. `rows` is the exchange buffer at
    /// the lane's rows. `columns` is the matrix at its columns, whose rows are `STEP` bytes apart.
    fn layer<const FIRST: bool, const STEP: usize>(tile: [f32; 32], rows: u32, columns: u64) {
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

    /// `scores` with the class table in shared memory, at `classes`.
    fn scores_shared(z: [f32; 96], rows: u32, classes: u32) {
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

    /// `layer` with the matrix in shared memory, at `stage`, where the lane's columns begin.
    fn layer_shared<const FIRST: bool>(tile: [f32; 32], rows: u32, stage: u32) {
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
                .f32((y[0], y[1], y[2], y[3]), [stage + 128 * k]);
            for e in 0..4 {
                for r in 0..8 {
                    fma.rn.f32(tile[8 * e + r], x[r], y[e], tile[8 * e + r]);
                }
            }
        }
        bar.warp.sync(ALL);
    }

    /// Copy E below its last word into shared memory, three words for each lane.
    fn stage_words(words: u32, params: u64, lane: u32) {
        let (word, at): (u32, u32);
        let p: u64;
        let v: [f32; 96];
        for w in 0..3 {
            add.u32(word, lane, 32 * w);
            mad.wide.u32(p, word, 4 * W, params);
            for q in 0..8 {
                let j = 32 * w + 4 * q;
                ld.global
                    .v4
                    .f32((v[j], v[j + 1], v[j + 2], v[j + 3]), [p + 16 * q]);
            }
        }
        for w in 0..3 {
            add.u32(word, lane, 32 * w);
            mad.lo.u32(at, word, 4 * W, words);
            for q in 0..8 {
                let j = 32 * w + 4 * q;
                st.shared
                    .v4
                    .f32([at + 16 * q], (v[j], v[j + 1], v[j + 2], v[j + 3]));
            }
        }
    }

    /// Copy the class table into shared memory, the channel of the lane.
    fn stage_classes(table: u32, classes: u64, lane: u32) {
        let at: u32;
        let p: u64;
        let v: [f32; 100];
        mad.wide.u32(p, lane, 4 * CLASS_STRIDE, classes);
        mad.lo.u32(at, lane, 4 * CLASS_STRIDE, table);
        for q in 0..25 {
            let j = 4 * q;
            ld.global
                .v4
                .f32((v[j], v[j + 1], v[j + 2], v[j + 3]), [p + 16 * q]);
        }
        for q in 0..25 {
            let j = 4 * q;
            st.shared
                .v4
                .f32([at + 16 * q], (v[j], v[j + 1], v[j + 2], v[j + 3]));
        }
    }

    /// `layer_shared` with a run-time loop, which has an eighth of the code.
    fn layer_loop(tile: [f32; 32], rows: u32, stage: u32) {
        let (xs, ys, left): (u32, u32, u32);
        let more: pred;
        mov.u32(xs, rows);
        mov.u32(ys, stage);
        mov.u32(left, 8);
        label(next);
        for u in 0..4 {
            let (x, y): ([f32; 8], [f32; 4]);
            ld.shared.v4.f32((x[0], x[1], x[2], x[3]), [xs + 128 * u]);
            ld.shared
                .v4
                .f32((x[4], x[5], x[6], x[7]), [xs + 128 * u + 16]);
            ld.shared.v4.f32((y[0], y[1], y[2], y[3]), [ys + 128 * u]);
            for e in 0..4 {
                for r in 0..8 {
                    fma.rn.f32(tile[8 * e + r], x[r], y[e], tile[8 * e + r]);
                }
            }
        }
        add.u32(xs, xs, 4 * GROUP);
        add.u32(ys, ys, 512);
        sub.u32(left, left, 1);
        setp.ne.u32(more, left, 0);
        if more {
            bra.uni(next);
        }
        bar.warp.sync(ALL);
    }

    /// Load the lane's row of a 32 by 32 matrix in global memory.
    fn fetch_row(row: [f32; 32], matrix: u64, lane: u32) {
        let p: u64;
        mad.wide.u32(p, lane, 4 * W, matrix);
        for q in 0..8 {
            ld.global.v4.f32(
                (row[4 * q], row[4 * q + 1], row[4 * q + 2], row[4 * q + 3]),
                [p + 16 * q],
            );
        }
    }

    /// Store it as the lane's row of a matrix in shared memory.
    fn stash_row(stage: u32, row: [f32; 32], lane: u32) {
        let at: u32;
        mad.lo.u32(at, lane, 4 * W, stage);
        for q in 0..8 {
            st.shared.v4.f32(
                [at + 16 * q],
                (row[4 * q], row[4 * q + 1], row[4 * q + 2], row[4 * q + 3]),
            );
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
        layer::<true, 128>(tile, rows_at, columns);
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

    /// Rows of a training batch, and of its buffers.
    pub const TRAIN_ROWS: usize = 512;
    /// Floats from one row of the logit gradients to the next: 97 classes, padded.
    pub const CLASS_ROW: usize = 104;

    /// Load one row of 32 floats.
    fn load_row(x: [f32; 32], p: u64) {
        for q in 0..8 {
            ld.global.v4.f32(
                (x[4 * q], x[4 * q + 1], x[4 * q + 2], x[4 * q + 3]),
                [p + 16 * q],
            );
        }
    }

    /// Store one row of 32 floats.
    fn store_row(p: u64, x: [f32; 32]) {
        for q in 0..8 {
            st.global.v4.f32(
                [p + 16 * q],
                (x[4 * q], x[4 * q + 1], x[4 * q + 2], x[4 * q + 3]),
            );
        }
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

    /// `(exp(z - max) / total - label) / n`, the gradient of the mean cross-entropy in a score.
    fn class_gradient(out: f32, z: f32, max: f32, total: f32, label: pred, n: f32) {
        let (q, one): (f32, f32);
        sub.rn.f32(q, z, max);
        mul.rn.f32(q, q, 1.4426950408889634);
        ex2.approx.f32(q, q);
        div.rn.f32(q, q, total);
        selp.f32(one, 1.0, 0.0, label);
        sub.rn.f32(q, q, one);
        div.rn.f32(out, q, n);
    }

    /// `a / b`, rounded to nearest, as `div.rn` gives it, where `y` is `1 / b` rounded to nearest
    /// and `nb` is `-b`. `a` is zero, or from `2^-97` to 1 in size, and `b` is from 1 to 512.
    /// After the first correction of the quotient, `q` is within one ulp of it, so that the
    /// second one rounds it correctly. `div.rn` took about 80 cycles a division in the gradient of
    /// the scores, and this takes five instructions. `q` is none of the other values.
    fn quotient(q: f32, a: f32, nb: f32, y: f32) {
        let r: f32;
        mul.rn.f32(q, a, y);
        for k in 0..2 {
            fma.rn.f32(r, nb, q, a);
            fma.rn.f32(q, r, y, q);
        }
    }

    /// `class_gradient` where no class is so far below the largest that its exponential is tiny.
    /// `yt` and `yn` are the reciprocals of `total` and `n`, `nt` and `nn` the opposites.
    fn class_gradient_fast(
        out: f32,
        z: f32,
        max: f32,
        nt: f32,
        yt: f32,
        label: pred,
        nn: f32,
        yn: f32,
    ) {
        let (t, a, one, d): (f32, f32, f32, f32);
        sub.rn.f32(t, z, max);
        mul.rn.f32(t, t, 1.4426950408889634);
        ex2.approx.f32(a, t);
        quotient(d, a, nt, yt);
        selp.f32(one, 1.0, 0.0, label);
        sub.rn.f32(d, d, one);
        quotient(t, d, nn, yn);
        mov.f32(out, t);
    }

    /// Move the first of 8 values to the end, the others forward.
    fn rotate(x: [f32; 8]) {
        let first: f32;
        mov.f32(first, x[0]);
        for r in 0..7 {
            mov.f32(x[r], x[r + 1]);
        }
        mov.f32(x[7], first);
    }

    fn rotate_words(x: [u32; 8]) {
        let first: u32;
        mov.u32(first, x[0]);
        for r in 0..7 {
            mov.u32(x[r], x[r + 1]);
        }
        mov.u32(x[7], first);
    }

    /// One training batch, forward and backward. One warp per 32 rows of `tokens`, which are
    /// padded to whole warps. For each layer the rows `r` after its RMSNorm, a reciprocal RMS
    /// and the signs of the preactivations (bit `j` is `pre[j] > 0`), and the gradients of the
    /// preactivations go to global memory. `normals` and `dpres` have 512 rows of 32 for each
    /// layer, `marks` 512 pairs, `hidden` and `draw` 512 rows of 32. `transposed` has a
    /// transposed copy of each matrix.
    #[reqntid(32)]
    pub unsafe extern "ptx-kernel" fn train(
        normals: *mut f32,
        marks: *mut u32,
        dpres: *mut f32,
        hidden: *mut f32,
        dlogits: *mut f32,
        draw: *mut f32,
        params: *const f32,
        transposed: *const f32,
        classes: *const f32,
        tokens: *const u32,
        count: u32,
        depth: u32,
        scale: f32,
    ) {
        let exchange: shared<[f32; EXCHANGE], 16>;
        let stage: shared<[f32; 2 * W * W], 16>;
        let words: shared<[f32; 96 * W], 16>;
        let table: shared<[f32; W * CLASS_STRIDE], 16>;
        let (lane, group, i, row, start): (u32, u32, u32, u32, u32);
        mov.u32(lane, tid.x);
        and.b32(group, lane, 24);
        and.b32(i, lane, 7);
        mov.u32(start, ctaid.x);
        shl.b32(start, start, 5);
        add.u32(row, start, lane);

        note("where the lane's row, tile and columns are");
        let (buffer, row_at, rows_at, tile_at): (u32, u32, u32, u32);
        let p: u64;
        mov.u32(buffer, exchange);
        mad.lo.u32(row_at, lane, 4, buffer);
        mad.lo.u32(rows_at, group, 4, buffer);
        mad.lo.u32(tile_at, i, 4 * GROUP, rows_at);
        let (normal_at, mark_at, dpre_at): (u64, u64, u64);
        mad.wide.u32(normal_at, row, 4 * W, normals);
        mad.wide.u32(mark_at, row, 8, marks);
        mad.wide.u32(dpre_at, row, 4 * W, dpres);

        let token: u32;
        let x: [f32; 32];
        mad.wide.u32(p, row, 4, tokens);
        ld.global.u32(token, [p]);
        embed(x, params, token);

        note("The readout reads E and the class table from shared memory too.");
        let (words_at, table_at): (u32, u32);
        mov.u32(words_at, words);
        mov.u32(table_at, table);
        stage_words(words_at, params, lane);
        stage_classes(table_at, classes, lane);
        mad.lo.u32(words_at, i, 16, words_at);
        mad.lo.u32(table_at, i, 16, table_at);

        note("A matrix product reads the layer's matrix from shared memory. Meanwhile the next");
        note("layer's is read into registers, and then copied to the other half of the buffer.");
        let (stage_now, stage_other, stage_at, swap, sixteen_i): (u32, u32, u32, u32, u32);
        let (matrix, matrix_next): (u64, u64);
        let next: [f32; 32];
        let has_next: pred;
        mov.u32(stage_now, stage);
        add.u32(stage_other, stage_now, 4 * W * W);
        shl.b32(sixteen_i, i, 4);
        add.u64(matrix, params, 4 * E);
        fetch_row(next, matrix, lane);
        stash_row(stage_now, next, lane);
        bar.warp.sync(ALL);

        note("forward: RMSNorm, the matrix, ReLU, the residual");
        let (ell, ell_next, at): (u32, u32, u32);
        let more: pred;
        mov.u32(ell, 0);
        label(layers);
        add.u32(ell_next, ell, 1);
        setp.lt.u32(has_next, ell_next, depth);
        add.u64(matrix_next, matrix, 4 * W * W);
        if has_next {
            fetch_row(next, matrix_next, lane);
        }
        let inv: f32;
        let (r, tile): ([f32; 32], [f32; 32]);
        rms_inverse(inv, x);
        for j in 0..32 {
            mul.rn.f32(r[j], x[j], inv);
        }
        store_row(normal_at, r);
        put_row(row_at, r);
        add.u32(stage_at, stage_now, sixteen_i);
        layer_shared::<true>(tile, rows_at, stage_at);
        put_tile(tile_at, tile);
        take_row(r, row_at);
        let (bits, t): (u32, u32);
        mov.u32(bits, 0);
        for j in 0..32 {
            set.gt.u32.f32(t, r[j], 0.0);
            bfi.b32(bits, t, bits, j, 1);
            max.f32(r[j], r[j], 0.0);
            fma.rn.f32(x[j], scale, r[j], x[j]);
        }
        st.global.f32([mark_at], inv);
        st.global.u32([mark_at + 4], bits);
        if has_next {
            stash_row(stage_other, next, lane);
        }
        mov.u32(swap, stage_now);
        mov.u32(stage_now, stage_other);
        mov.u32(stage_other, swap);
        add.u64(matrix, matrix, 4 * W * W);
        add.u64(normal_at, normal_at, 4 * W * TRAIN_ROWS);
        add.u64(mark_at, mark_at, 8 * TRAIN_ROWS);
        add.u64(dpre_at, dpre_at, 4 * W * TRAIN_ROWS);
        add.u32(ell, ell, 1);
        setp.lt.u32(more, ell, depth);
        if more {
            bra.uni(layers);
        }

        note("the final RMSNorm, the scores of the 97 classes and the largest of each row");
        let inv_hidden: f32;
        rms_inverse(inv_hidden, x);
        for j in 0..32 {
            mul.rn.f32(x[j], x[j], inv_hidden);
        }
        mad.wide.u32(p, row, 4 * W, hidden);
        store_row(p, x);
        let last: f32;
        add.u64(p, params, 96 * 4 * W);
        score_of(last, x, p);
        put_row(row_at, x);
        let z: [f32; 96];
        scores_shared(z, rows_at, table_at);
        let (tails, m, total): ([f32; 8], [f32; 8], [f32; 8]);
        let peer: f32;
        let first: pred;
        setp.eq.u32(first, i, 0);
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
        let lowest: f32;
        mov.f32(lowest, 0.0);
        for r in 0..8 {
            let t: [f32; 4];
            let q: f32;
            for e in 0..4 {
                for j in 0..3 {
                    sub.rn.f32(q, z[12 * r + 4 * j + e], m[r]);
                    min.f32(lowest, lowest, q);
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
            min.f32(lowest, lowest, q);
            mul.rn.f32(q, q, 1.4426950408889634);
            ex2.approx.f32(q, q);
            selp.f32(q, q, 0.0, first);
            add.rn.f32(t[0], t[0], q);
            add.rn.f32(t[0], t[0], t[1]);
            add.rn.f32(t[2], t[2], t[3]);
            add.rn.f32(total[r], t[0], t[2]);
        }
        sum_group(total);
        let (best, sum): (f32, f32);
        own_row(best, m, i);
        own_row(sum, total, i);

        note("the gradient of the scores, to global memory");
        let n_f: f32;
        let (four_i, target, at_group): (u32, u32, u32);
        let targets: [u32; 8];
        cvt.rn.f32.u32(n_f, count);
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
        shr.u32(target, token, 16);
        let dlast: f32;
        let (lab96, label): (pred, pred);
        setp.eq.u32(lab96, target, 96);
        class_gradient(dlast, last, best, sum, lab96, n_f);
        note(
            "The rows are taken one at a time, each in turn at the front, so that the code is short.",
        );
        let (yt, nt): ([f32; 8], [f32; 8]);
        let (yn, nn): (f32, f32);
        for r in 0..8 {
            div.rn.f32(yt[r], 1.0, total[r]);
            neg.f32(nt[r], total[r]);
        }
        div.rn.f32(yn, 1.0, n_f);
        neg.f32(nn, n_f);
        let tiny: pred;
        let any_tiny: pred;
        setp.lt.f32(tiny, lowest, -62.0);
        vote.sync.any.pred(any_tiny, tiny, ALL);
        if any_tiny {
            bra.uni(careful);
        }
        let rows_left: u32;
        mov.u32(rows_left, 8);
        label(gradient_rows);
        for e in 0..4 {
            for j in 0..3 {
                let cls: u32;
                add.u32(cls, four_i, e + 32 * j);
                setp.eq.u32(label, cls, targets[0]);
                class_gradient_fast(
                    z[4 * j + e],
                    z[4 * j + e],
                    m[0],
                    nt[0],
                    yt[0],
                    label,
                    nn,
                    yn,
                );
            }
        }
        let front: [f32; 12];
        for c in 0..12 {
            mov.f32(front[c], z[c]);
        }
        for c in 0..84 {
            mov.f32(z[c], z[c + 12]);
        }
        for c in 0..12 {
            mov.f32(z[84 + c], front[c]);
        }
        rotate(m);
        rotate(nt);
        rotate(yt);
        rotate_words(targets);
        sub.u32(rows_left, rows_left, 1);
        setp.ne.u32(more, rows_left, 0);
        if more {
            bra.uni(gradient_rows);
        }
        bra.uni(graded);
        label(careful);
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
                        n_f,
                    );
                }
            }
        }
        label(graded);
        let (dl_row, dl_at): (u64, u64);
        let first_row: u32;
        mov.u32(first_row, at_group);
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
        mad.wide.u32(p, row, 4 * CLASS_ROW, dlogits);
        st.global.f32([p + 384], dlast);

        note("back through the readout, the classes in order, and the final RMSNorm");
        let (dh, dl_tails): ([f32; 32], [f32; 8]);
        let e96: [f32; 4];
        let readout: u64;
        mad.wide.u32(readout, i, 16, params);
        spread(dl_tails, dlast, group);
        for j in 0..32 {
            mov.f32(dh[j], 0.0);
        }
        let (columns, rounds_left): (u32, u32);
        let t: [f32; 32];
        mov.u32(columns, words_at);
        mov.u32(rounds_left, 3);
        label(rounds);
        for e in 0..4 {
            for r in 0..8 {
                mov.f32(t[8 * e + r], z[12 * r + e]);
            }
        }
        put_tile(tile_at, t);
        layer_loop(dh, rows_at, columns);
        for r in 0..8 {
            for c in 0..8 {
                mov.f32(z[12 * r + c], z[12 * r + c + 4]);
            }
        }
        add.u32(columns, columns, 128 * 32);
        sub.u32(rounds_left, rounds_left, 1);
        setp.ne.u32(more, rounds_left, 0);
        if more {
            bra.uni(rounds);
        }
        add.u64(p, readout, 96 * 4 * W);
        ld.global.v4.f32((e96[0], e96[1], e96[2], e96[3]), [p]);
        for e in 0..4 {
            for r in 0..8 {
                fma.rn
                    .f32(dh[8 * e + r], dl_tails[r], e96[e], dh[8 * e + r]);
            }
        }
        put_tile(tile_at, dh);
        let (u, y): ([f32; 32], [f32; 32]);
        take_row(u, row_at);
        mad.wide.u32(p, row, 4 * W, hidden);
        load_row(y, p);
        norm_adjoint(u, y, inv_hidden);

        note("backward: ReLU and the residual, the matrix, RMSNorm");
        let (down, behind): (u32, u32);
        sub.u32(down, depth, 1);
        mad.wide.u32(matrix, down, 4 * W * W, transposed);
        fetch_row(next, matrix, lane);
        stash_row(stage_now, next, lane);
        bar.warp.sync(ALL);
        mov.u32(behind, depth);
        sub.u64(normal_at, normal_at, 4 * W * TRAIN_ROWS);
        sub.u64(mark_at, mark_at, 8 * TRAIN_ROWS);
        sub.u64(dpre_at, dpre_at, 4 * W * TRAIN_ROWS);
        let (inv_next, signs_next): (f32, u32);
        ld.global.f32(inv_next, [mark_at]);
        ld.global.u32(signs_next, [mark_at + 4]);
        label(layers_back);
        note("The marks of the next layer, and the row of this one, arrive during the product.");
        setp.gt.u32(has_next, behind, 1);
        sub.u64(matrix_next, matrix, 4 * W * W);
        if has_next {
            fetch_row(next, matrix_next, lane);
        }
        let (dp, dinput): ([f32; 32], [f32; 32]);
        let (signs, bit): (u32, u32);
        let positive: pred;
        mov.f32(inv, inv_next);
        mov.u32(signs, signs_next);
        load_row(y, normal_at);
        if has_next {
            ld.global.f32(inv_next, [mark_at - 8 * TRAIN_ROWS]);
            ld.global.u32(signs_next, [mark_at + 4 - 8 * TRAIN_ROWS]);
        }
        for j in 0..32 {
            mul.rn.f32(dp[j], u[j], scale);
            and.b32(bit, signs, 1 << j);
            setp.ne.u32(positive, bit, 0);
            selp.f32(dp[j], dp[j], 0.0, positive);
        }
        store_row(dpre_at, dp);
        put_row(row_at, dp);
        add.u32(stage_at, stage_now, sixteen_i);
        layer_shared::<true>(tile, rows_at, stage_at);
        put_tile(tile_at, tile);
        take_row(dinput, row_at);
        norm_adjoint(dinput, y, inv);
        sub.u64(normal_at, normal_at, 4 * W * TRAIN_ROWS);
        sub.u64(mark_at, mark_at, 8 * TRAIN_ROWS);
        sub.u64(dpre_at, dpre_at, 4 * W * TRAIN_ROWS);
        for j in 0..32 {
            add.rn.f32(u[j], u[j], dinput[j]);
        }
        if has_next {
            stash_row(stage_other, next, lane);
        }
        mov.u32(swap, stage_now);
        mov.u32(stage_now, stage_other);
        mov.u32(stage_other, swap);
        sub.u64(matrix, matrix, 4 * W * W);
        sub.u32(behind, behind, 1);
        setp.ne.u32(more, behind, 0);
        if more {
            bra.uni(layers_back);
        }
        mad.wide.u32(p, row, 4 * W, draw);
        store_row(p, u);
    }

    /// Return if the run is done.
    fn unless_done(done: u64) {
        let flag: u32;
        let over: pred;
        ld.global.u32(flag, [done]);
        setp.ne.u32(over, flag, 0);
        if over {
            ret();
        }
    }

    /// One AdamW step of a value, its moment and its variance. `g` is the gradient in, scratch
    /// afterwards. `speed` is the rate over the bias correction of the moment, `shrink` what is
    /// left of a value after weight decay, `root` the square root of the variance's correction.
    fn adamw(p: f32, m: f32, v: f32, g: f32, speed: f32, shrink: f32, root: f32) {
        let z: f32;
        sub.rn.f32(z, g, m);
        fma.rn.f32(m, 0.1, z, m);
        mul.rn.f32(z, g, g);
        mul.rn.f32(v, v, 0.98);
        fma.rn.f32(v, 0.02, z, v);
        sqrt.rn.f32(z, v);
        div.rn.f32(z, z, root);
        add.rn.f32(z, z, 1e-8);
        mul.rn.f32(g, m, speed);
        div.rn.f32(g, g, z);
        mul.rn.f32(p, p, shrink);
        sub.rn.f32(p, p, g);
    }

    /// The constants of `adamw` from a step's scalars.
    fn adamw_constants(speed: f32, shrink: f32, rate: f32, decay: f32, bc1: f32) {
        div.rn.f32(speed, rate, bc1);
        mul.rn.f32(shrink, rate, decay);
        sub.rn.f32(shrink, 1.0, shrink);
    }

    /// Lookups that a step of `lookups` takes.
    const LOOKUP_STEP: usize = 8;

    /// Add to `acc`, four channels of one word, what the word's lookups contribute, in row order.
    /// `offsets` bounds the word's `entries`, each of which is a row and whether the word is its
    /// denominator. `draw` is the gradient of the raw rows at the four channels.
    fn lookups(acc: [f32; 4], offsets: u64, entries: u64, draw: u64, word: u32) {
        let (at, end): (u32, u32);
        let p: u64;
        let more: pred;
        mad.wide.u32(p, word, 4, offsets);
        ld.global.u32(at, [p]);
        ld.global.u32(end, [p + 4]);
        setp.lt.u32(more, at, end);
        if !more {
            bra(done);
        }
        label(next);
        note("a step's entries, then the rows of all of them, then their sums in order");
        let entry: [u32; LOOKUP_STEP];
        let dx: [f32; 4 * LOOKUP_STEP];
        for e in 0..LOOKUP_STEP {
            let slot: u32;
            let q: u64;
            let taken: pred;
            mov.u32(entry[e], 0);
            for j in 0..4 {
                mov.f32(dx[4 * e + j], 0.0);
            }
            add.u32(slot, at, e);
            setp.lt.u32(taken, slot, end);
            mad.wide.u32(q, slot, 4, entries);
            if taken {
                ld.global.u32(entry[e], [q]);
            }
        }
        for e in 0..LOOKUP_STEP {
            let (slot, row): (u32, u32);
            let q: u64;
            let taken: pred;
            add.u32(slot, at, e);
            setp.lt.u32(taken, slot, end);
            shr.u32(row, entry[e], 1);
            mad.wide.u32(q, row, 4 * W, draw);
            if taken {
                ld.global.v4.f32(
                    (dx[4 * e], dx[4 * e + 1], dx[4 * e + 2], dx[4 * e + 3]),
                    [q],
                );
            }
        }
        for e in 0..LOOKUP_STEP {
            let (slot, bit): (u32, u32);
            let (taken, second): (pred, pred);
            add.u32(slot, at, e);
            setp.lt.u32(taken, slot, end);
            and.b32(bit, entry[e], 1);
            setp.ne.u32(second, bit, 0);
            for k in 0..2 {
                let (even, odd): (f32, f32);
                neg.f32(odd, dx[4 * e + 2 * k]);
                selp.f32(even, dx[4 * e + 2 * k + 1], dx[4 * e + 2 * k], second);
                selp.f32(odd, odd, dx[4 * e + 2 * k + 1], second);
                if taken {
                    add.rn.f32(acc[2 * k], acc[2 * k], even);
                    add.rn.f32(acc[2 * k + 1], acc[2 * k + 1], odd);
                }
            }
        }
        add.u32(at, at, LOOKUP_STEP);
        setp.lt.u32(more, at, end);
        if more {
            bra(next);
        }
        label(done);
    }

    /// Words of one block of `update` that moves E, each of eight groups of four channels.
    const EMBEDDING_WORDS: usize = 16;
    /// Threads of a block of `update`.
    pub const UPDATE_THREADS: usize = 8 * EMBEDDING_WORDS;
    /// Blocks of `update` that move E. Each block after them moves a matrix.
    pub const EMBEDDING_BLOCKS: usize = 1 + (P - 1) / EMBEDDING_WORDS;
    /// Rows of the batch that a step of a summing loop takes.
    pub const ROW_STEP: usize = 16;

    /// Sum the batch's gradient of four channels of one word of E, which `train` left the factors
    /// of, then move them by one AdamW update and write the word's column of the class table. A
    /// thread needs nothing of any other thread. `PROBE` also writes the gradient.
    fn update_word<const PROBE: bool>(
        block: u32,
        thread: u32,
        params: u64,
        classes: u64,
        moments: u64,
        variances: u64,
        gradients: u64,
        hidden: u64,
        dlogits: u64,
        draw: u64,
        offsets: u64,
        entries: u64,
        count: u32,
        speed: f32,
        shrink: f32,
        root: f32,
    ) {
        let (word, quad, row): (u32, u32, u32);
        let (left, right, draw_at): (u64, u64, u64);
        let (more, idle): (pred, pred);
        shr.u32(quad, thread, 3);
        mad.lo.u32(word, block, EMBEDDING_WORDS, quad);
        and.b32(quad, thread, 7);
        setp.ge.u32(idle, word, P);
        if idle {
            ret();
        }
        mad.wide.u32(left, word, 4, dlogits);
        mad.wide.u32(right, quad, 16, hidden);
        mad.wide.u32(draw_at, quad, 16, draw);

        note("the products of the scores' gradients and the hidden rows, in row order");
        let acc: [f32; 4];
        for e in 0..4 {
            mov.f32(acc[e], 0.0);
        }
        mov.u32(row, 0);
        label(rows);
        let (x, y): ([f32; ROW_STEP], [f32; 4 * ROW_STEP]);
        for u in 0..ROW_STEP {
            ld.global.f32(x[u], [left + 4 * CLASS_ROW * u]);
            ld.global.v4.f32(
                (y[4 * u], y[4 * u + 1], y[4 * u + 2], y[4 * u + 3]),
                [right + 4 * W * u],
            );
        }
        for u in 0..ROW_STEP {
            for e in 0..4 {
                fma.rn.f32(acc[e], x[u], y[4 * u + e], acc[e]);
            }
        }
        add.u64(left, left, 4 * CLASS_ROW * ROW_STEP);
        add.u64(right, right, 4 * W * ROW_STEP);
        add.u32(row, row, ROW_STEP);
        setp.lt.u32(more, row, count);
        if more {
            bra.uni(rows);
        }
        lookups(acc, offsets, entries, draw_at, word);

        note("AdamW on the four weights");
        let (value, m, v): ([f32; 4], [f32; 4], [f32; 4]);
        let (pp, mp, vp, gp): (u64, u64, u64, u64);
        mad.wide.u32(pp, word, 4 * W, params);
        mad.wide.u32(pp, quad, 16, pp);
        mad.wide.u32(mp, word, 4 * W, moments);
        mad.wide.u32(mp, quad, 16, mp);
        mad.wide.u32(vp, word, 4 * W, variances);
        mad.wide.u32(vp, quad, 16, vp);
        mad.wide.u32(gp, word, 4 * W, gradients);
        mad.wide.u32(gp, quad, 16, gp);
        ld.global
            .v4
            .f32((value[0], value[1], value[2], value[3]), [pp]);
        ld.global.v4.f32((m[0], m[1], m[2], m[3]), [mp]);
        ld.global.v4.f32((v[0], v[1], v[2], v[3]), [vp]);
        if PROBE {
            st.global.v4.f32([gp], (acc[0], acc[1], acc[2], acc[3]));
        }
        for j in 0..4 {
            adamw(value[j], m[j], v[j], acc[j], speed, shrink, root);
        }
        st.global
            .v4
            .f32([pp], (value[0], value[1], value[2], value[3]));
        st.global.v4.f32([mp], (m[0], m[1], m[2], m[3]));
        st.global.v4.f32([vp], (v[0], v[1], v[2], v[3]));
        mad.wide.u32(pp, word, 4, classes);
        mad.wide.u32(pp, quad, 16 * CLASS_STRIDE, pp);
        for j in 0..4 {
            st.global.f32([pp + 4 * CLASS_STRIDE * j], value[j]);
        }
    }

    /// Sum the batch's gradient of one matrix, which `train` left the factors of, then move its
    /// 1,024 weights by one AdamW update. A thread has the sums of four rows by two columns.
    /// `transposed` gets a copy of the matrix after the update, its columns in consecutive rows.
    /// `PROBE` also writes the gradient.
    fn update_matrix<const PROBE: bool>(
        ell: u32,
        thread: u32,
        params: u64,
        transposed: u64,
        moments: u64,
        variances: u64,
        gradients: u64,
        normals: u64,
        dpres: u64,
        count: u32,
        speed: f32,
        shrink: f32,
        root: f32,
    ) {
        let (a, b, row, index): (u32, u32, u32, u32);
        let (left, right): (u64, u64);
        let more: pred;
        shr.u32(a, thread, 4);
        and.b32(b, thread, 15);
        mad.wide.u32(left, ell, 4 * W * TRAIN_ROWS, normals);
        mad.wide.u32(left, a, 16, left);
        mad.wide.u32(right, ell, 4 * W * TRAIN_ROWS, dpres);
        mad.wide.u32(right, b, 8, right);

        note("sums of the products of a normalized row and the gradients of a preactivation row");
        let acc: [f32; 8];
        for j in 0..8 {
            mov.f32(acc[j], 0.0);
        }
        mov.u32(row, 0);
        label(rows);
        let (x, y): ([f32; 4 * ROW_STEP], [f32; 2 * ROW_STEP]);
        for u in 0..ROW_STEP {
            ld.global.v4.f32(
                (x[4 * u], x[4 * u + 1], x[4 * u + 2], x[4 * u + 3]),
                [left + 4 * W * u],
            );
            ld.global
                .v2
                .f32((y[2 * u], y[2 * u + 1]), [right + 4 * W * u]);
        }
        for u in 0..ROW_STEP {
            for k in 0..4 {
                for j in 0..2 {
                    fma.rn
                        .f32(acc[2 * k + j], x[4 * u + k], y[2 * u + j], acc[2 * k + j]);
                }
            }
        }
        add.u64(left, left, 4 * W * ROW_STEP);
        add.u64(right, right, 4 * W * ROW_STEP);
        add.u32(row, row, ROW_STEP);
        setp.lt.u32(more, row, count);
        if more {
            bra.uni(rows);
        }

        note("AdamW on the eight weights");
        let (pp, mp, vp, gp, tp): (u64, u64, u64, u64, u64);
        let (weights, value, m, v): (u32, [f32; 8], [f32; 8], [f32; 8]);
        mul.lo.u32(index, ell, W * W);
        add.u32(index, index, E);
        mad.lo.u32(weights, a, 4 * W, b);
        add.u32(weights, weights, b);
        add.u32(index, index, weights);
        mad.wide.u32(pp, index, 4, params);
        mad.wide.u32(mp, index, 4, moments);
        mad.wide.u32(vp, index, 4, variances);
        mad.wide.u32(gp, index, 4, gradients);
        for k in 0..4 {
            ld.global
                .v2
                .f32((value[2 * k], value[2 * k + 1]), [pp + 4 * W * k]);
            ld.global.v2.f32((m[2 * k], m[2 * k + 1]), [mp + 4 * W * k]);
            ld.global.v2.f32((v[2 * k], v[2 * k + 1]), [vp + 4 * W * k]);
            if PROBE {
                st.global
                    .v2
                    .f32([gp + 4 * W * k], (acc[2 * k], acc[2 * k + 1]));
            }
        }
        for j in 0..8 {
            adamw(value[j], m[j], v[j], acc[j], speed, shrink, root);
        }
        for k in 0..4 {
            st.global
                .v2
                .f32([pp + 4 * W * k], (value[2 * k], value[2 * k + 1]));
            st.global.v2.f32([mp + 4 * W * k], (m[2 * k], m[2 * k + 1]));
            st.global.v2.f32([vp + 4 * W * k], (v[2 * k], v[2 * k + 1]));
        }
        let (corner, four_a): (u32, u32);
        shl.b32(four_a, a, 2);
        mul.lo.u32(corner, ell, W * W);
        mad.wide.u32(tp, corner, 4, transposed);
        for j in 0..2 {
            let q: u64;
            let place: u32;
            mad.lo.u32(place, b, 2, j);
            mad.lo.u32(place, place, W, four_a);
            mad.wide.u32(q, place, 4, tp);
            st.global
                .v4
                .f32([q], (value[j], value[2 + j], value[4 + j], value[6 + j]));
        }
    }

    /// Move every weight by one AdamW update, from the batch's factors that `train` left. A block
    /// moves the words of E or one matrix, and all of it reads the flag that stops updates. `PROBE`
    /// also writes the gradient.
    #[reqntid(UPDATE_THREADS)]
    #[instances(false, true)]
    pub unsafe extern "ptx-kernel" fn update<const PROBE: bool>(
        params: *mut f32,
        transposed: *mut f32,
        classes: *mut f32,
        moments: *mut f32,
        variances: *mut f32,
        gradients: *mut f32,
        normals: *const f32,
        dpres: *const f32,
        hidden: *const f32,
        dlogits: *const f32,
        draw: *const f32,
        offsets: *const u32,
        entries: *const u32,
        done: *const u32,
        count: u32,
        rate: f32,
        decay: f32,
        bc1: f32,
        bc2root: f32,
    ) {
        unless_done(done);
        let (block, thread, ell): (u32, u32, u32);
        let words: pred;
        let (speed, shrink): (f32, f32);
        mov.u32(thread, tid.x);
        mov.u32(block, ctaid.x);
        adamw_constants(speed, shrink, rate, decay, bc1);
        setp.lt.u32(words, block, EMBEDDING_BLOCKS);
        if !words {
            bra.uni(matrices);
        }
        update_word::<PROBE>(
            block, thread, params, classes, moments, variances, gradients, hidden, dlogits, draw,
            offsets, entries, count, speed, shrink, bc2root,
        );
        ret();
        label(matrices);
        sub.u32(ell, block, EMBEDDING_BLOCKS);
        update_matrix::<PROBE>(
            ell, thread, params, transposed, moments, variances, gradients, normals, dpres, count,
            speed, shrink, bc2root,
        );
    }

    /// Losses that one thread adds up in row order.
    const LOSS_BATCH: usize = 512;
    pub const FINISH_THREADS: usize = 16;

    /// Close an update. A column of the log gets the sum of the losses that `score` left, batch
    /// by batch in row order, and how many equations were right, and the counter is cleared. The
    /// run is done, which stops every later update, when all equations are right or a loss is
    /// not finite.
    #[reqntid(FINISH_THREADS)]
    pub unsafe extern "ptx-kernel" fn finish(
        totals: *mut f64,
        counts: *mut u32,
        done: *mut u32,
        hits: *mut u32,
        losses: *const f32,
        count: u32,
        column: u32,
    ) {
        let partials: shared<[f64; FINISH_THREADS], 16>;
        let (thread, correct): (u32, u32);
        let p: u64;
        mov.u32(thread, tid.x);

        let (row, end, at): (u32, u32, u32);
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
        mad.wide.u32(p, row, 4, losses);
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

        let (other, infinite, all): (pred, pred, pred);
        setp.ne.u32(other, thread, 0);
        if other {
            ret();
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
        ld.global.u32(correct, [hits]);
        mad.wide.u32(p, column, 8, totals);
        st.global.f64([p], sum);
        mad.wide.u32(p, column, 4, counts);
        st.global.u32([p], correct);
        st.global.u32([hits], 0);
        testp.finite.f64(infinite, sum);
        setp.eq.u32(all, correct, count);
        if all {
            st.global.u32([done], 1);
        }
        if !infinite {
            st.global.u32([done], 1);
        }
    }
}
