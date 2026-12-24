//! The model's kernels of whole rows: the table Ê = rms(Emb) and the rows it gives, the residual branches `X + γ
//! rms(B)` and their gradients, the projection of q, k and v with their rotation, the cross-entropy of the logits,
//! the scatter of row gradients to Ê and the tile rows, and AdamW.
//!
//! A warp takes a row of `width` values, a multiple of 64, two at a time; the stream and its gradient are f32, the
//! activations the products read FP16. Rows from `rows` to `padded`, the products' multiple of 128, are written zero
//! where a gradient sums over rows.
//!
//! `unsafe fn`s: rows and columns are numbers that `div` and `rem` work out.

#[kernite_macros::kernels]
pub mod kernels {
    /// ε of every RMS.
    pub const EPSILON: f32 = 1e-5;
    /// Threads of a block, and rows of a warp-per-row block.
    pub const THREADS: usize = 256;
    pub const ROWS: usize = THREADS / 32;
    /// Rows one thread of `scatter` adds up before it writes.
    pub const RUN: usize = 64;
    /// Bands of a head of 16 channels.
    pub const BANDS: usize = 8;
    /// Heads a warp of `project` and `project_back` takes, of 8 rows each.
    pub const HEAD_GROUP: usize = 4;

    /// Ê = rms(Emb), f32 and FP16, and the inverse RMS of each row.
    pub unsafe extern "ptx-kernel" fn table(
        embedding: *const f32,
        table: *mut f32,
        halves: *mut f16,
        inverse: *mut f32,
        rows: u32,
        width: u32,
    ) {
        let (lane, row): (u32, u32);
        warp_row(lane, row);
        let past: pred;
        setp.ge.u32(past, row, rows);
        if past {
            ret();
        }
        let inv: f32;
        squares_f32(inv, embedding, row, lane, width);
        store_inverse(inverse, row, lane, inv);
        let (column, e): (u32, u32);
        let (x, y): (f32, f32);
        let pair: f16x2;
        let at: u64;
        let more: pred;
        shl.b32(column, lane, 1);
        label(each);
        mad.lo.u32(e, row, width, column);
        mad.wide.u32(at, e, 4, embedding);
        ld.global.nc.v2.f32((x, y), [at]);
        mul.rn.f32(x, x, inv);
        mul.rn.f32(y, y, inv);
        mad.wide.u32(at, e, 4, table);
        st.global.v2.f32([at], (x, y));
        cvt.rn.f16x2.f32(pair, y, x);
        mad.wide.u32(at, e, 2, halves);
        st.global.b32([at], pair);
        add.u32(column, column, 64);
        setp.lt.u32(more, column, width);
        if more {
            bra(each);
        }
    }

    /// The first rows of a stack: `Ê[s]` of a source `s ≥ 0`, the row of distinct tile `-1 - s` of `tile_rows` else,
    /// f32 and FP16; rows from `rows` to `padded` zero.
    #[allow(clippy::too_many_arguments)]
    pub unsafe extern "ptx-kernel" fn gather(
        sources: *const i32,
        table: *const f32,
        tile_rows: *const f32,
        stream: *mut f32,
        halves: *mut f16,
        rows: u32,
        padded: u32,
        width: u32,
    ) {
        let (lane, row): (u32, u32);
        warp_row(lane, row);
        let (past, tile, inside): (pred, pred, pred);
        setp.ge.u32(past, row, padded);
        if past {
            ret();
        }
        setp.lt.u32(inside, row, rows);
        let (source, index): (s32, u32);
        let from: u64;
        let at: u64;
        mov.s32(source, 0);
        mad.wide.u32(at, row, 4, sources);
        if inside {
            ld.global.nc.s32(source, [at]);
        }
        setp.lt.s32(tile, source, 0);
        mov.b32(index, source);
        mov.u64(from, table);
        if tile {
            not.b32(index, index);
            mov.u64(from, tile_rows);
        }
        let (column, e, f): (u32, u32, u32);
        let (x, y): (f32, f32);
        let pair: f16x2;
        let more: pred;
        shl.b32(column, lane, 1);
        label(each);
        mov.f32(x, 0.0);
        mov.f32(y, 0.0);
        mad.lo.u32(f, index, width, column);
        mad.wide.u32(at, f, 4, from);
        if inside {
            ld.global.nc.v2.f32((x, y), [at]);
        }
        mad.lo.u32(e, row, width, column);
        mad.wide.u32(at, e, 4, stream);
        st.global.v2.f32([at], (x, y));
        cvt.rn.f16x2.f32(pair, y, x);
        mad.wide.u32(at, e, 2, halves);
        st.global.b32([at], pair);
        add.u32(column, column, 64);
        setp.lt.u32(more, column, width);
        if more {
            bra(each);
        }
    }

    /// `X += γ rms(B)` of the stream, its FP16 copy, and the inverse RMS of `B`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe extern "ptx-kernel" fn residual(
        branch: *const f16,
        stream: *mut f32,
        halves: *mut f16,
        inverse: *mut f32,
        gamma: f32,
        rows: u32,
        width: u32,
    ) {
        let (lane, row): (u32, u32);
        warp_row(lane, row);
        let past: pred;
        setp.ge.u32(past, row, rows);
        if past {
            ret();
        }
        let inv: f32;
        squares_f16(inv, branch, row, lane, width);
        store_inverse(inverse, row, lane, inv);
        let scale: f32;
        mul.rn.f32(scale, inv, gamma);
        let (column, e): (u32, u32);
        let (x, y, u, w): (f32, f32, f32, f32);
        let pair: f16x2;
        let at: u64;
        let more: pred;
        shl.b32(column, lane, 1);
        label(each);
        mad.lo.u32(e, row, width, column);
        mad.wide.u32(at, e, 2, branch);
        ld.global.nc.b32(pair, [at]);
        unpack(u, w, pair);
        mad.wide.u32(at, e, 4, stream);
        ld.global.v2.f32((x, y), [at]);
        fma.rn.f32(x, u, scale, x);
        fma.rn.f32(y, w, scale, y);
        st.global.v2.f32([at], (x, y));
        cvt.rn.f16x2.f32(pair, y, x);
        mad.wide.u32(at, e, 2, halves);
        st.global.b32([at], pair);
        add.u32(column, column, 64);
        setp.lt.u32(more, column, width);
        if more {
            bra(each);
        }
    }

    /// The gradient of `B` from that of `X + γ rms(B)`: `γ (inv G − B inv³ (G·B) / width)`, FP16; rows from `rows` to
    /// `padded` zero.
    #[allow(clippy::too_many_arguments)]
    pub unsafe extern "ptx-kernel" fn residual_back(
        branch: *const f16,
        inverse: *const f32,
        gradient: *const f32,
        out: *mut f16,
        gamma: f32,
        rows: u32,
        padded: u32,
        width: u32,
    ) {
        let (lane, row): (u32, u32);
        warp_row(lane, row);
        let (past, inside): (pred, pred);
        setp.ge.u32(past, row, padded);
        if past {
            ret();
        }
        setp.lt.u32(inside, row, rows);
        let (column, e): (u32, u32);
        let (x, y, u, w, dot, inv, correction, scale): (f32, f32, f32, f32, f32, f32, f32, f32);
        let pair: f16x2;
        let at: u64;
        let more: pred;
        mov.f32(dot, 0.0);
        mov.f32(inv, 0.0);
        mad.wide.u32(at, row, 4, inverse);
        if inside {
            ld.global.nc.f32(inv, [at]);
        }
        shl.b32(column, lane, 1);
        label(dots);
        mad.lo.u32(e, row, width, column);
        mov.b32(pair, 0);
        mad.wide.u32(at, e, 2, branch);
        if inside {
            ld.global.nc.b32(pair, [at]);
        }
        unpack(u, w, pair);
        mov.f32(x, 0.0);
        mov.f32(y, 0.0);
        mad.wide.u32(at, e, 4, gradient);
        if inside {
            ld.global.nc.v2.f32((x, y), [at]);
        }
        fma.rn.f32(dot, u, x, dot);
        fma.rn.f32(dot, w, y, dot);
        add.u32(column, column, 64);
        setp.lt.u32(more, column, width);
        if more {
            bra(dots);
        }
        warp_sum(dot);
        // correction = inv³ dot / width, then γ of both terms.
        let count: f32;
        cvt.rn.f32.u32(count, width);
        mul.rn.f32(correction, inv, inv);
        mul.rn.f32(correction, correction, inv);
        mul.rn.f32(correction, correction, dot);
        div.rn.f32(correction, correction, count);
        mul.rn.f32(correction, correction, gamma);
        mul.rn.f32(scale, inv, gamma);
        shl.b32(column, lane, 1);
        label(each);
        mad.lo.u32(e, row, width, column);
        mov.b32(pair, 0);
        mad.wide.u32(at, e, 2, branch);
        if inside {
            ld.global.nc.b32(pair, [at]);
        }
        unpack(u, w, pair);
        mov.f32(x, 0.0);
        mov.f32(y, 0.0);
        mad.wide.u32(at, e, 4, gradient);
        if inside {
            ld.global.nc.v2.f32((x, y), [at]);
        }
        mul.rn.f32(x, x, scale);
        mul.rn.f32(y, y, scale);
        neg.f32(u, u);
        neg.f32(w, w);
        fma.rn.f32(x, u, correction, x);
        fma.rn.f32(y, w, correction, y);
        cvt.rn.f16x2.f32(pair, y, x);
        mad.wide.u32(at, e, 2, out);
        st.global.b32([at], pair);
        add.u32(column, column, 64);
        setp.lt.u32(more, column, width);
        if more {
            bra(each);
        }
    }

    /// The row of each tile of pass 1, rms of its last row in the stream, f32, and the inverse RMS.
    pub unsafe extern "ptx-kernel" fn last_rows(
        stream: *const f32,
        tile_rows: *mut f32,
        inverse: *mut f32,
        tiles: u32,
        length: u32,
        width: u32,
    ) {
        let (lane, tile, row): (u32, u32, u32);
        warp_row(lane, tile);
        let past: pred;
        setp.ge.u32(past, tile, tiles);
        if past {
            ret();
        }
        mad.lo.u32(row, tile, length, length);
        sub.u32(row, row, 1);
        let inv: f32;
        squares_f32(inv, stream, row, lane, width);
        store_inverse(inverse, tile, lane, inv);
        let (column, e, f): (u32, u32, u32);
        let (x, y): (f32, f32);
        let at: u64;
        let more: pred;
        shl.b32(column, lane, 1);
        label(each);
        mad.lo.u32(e, row, width, column);
        mad.wide.u32(at, e, 4, stream);
        ld.global.nc.v2.f32((x, y), [at]);
        mul.rn.f32(x, x, inv);
        mul.rn.f32(y, y, inv);
        mad.lo.u32(f, tile, width, column);
        mad.wide.u32(at, f, 4, tile_rows);
        st.global.v2.f32([at], (x, y));
        add.u32(column, column, 64);
        setp.lt.u32(more, column, width);
        if more {
            bra(each);
        }
    }

    /// The gradient of the stream of pass 1 from those of the tile rows times `scale`: `scale (inv g − x inv³ (g·x) /
    /// width)` at each tile's last row, 0 at the others; rows from `tiles · length` to `padded` zero.
    #[allow(clippy::too_many_arguments)]
    pub unsafe extern "ptx-kernel" fn last_rows_back(
        stream: *const f32,
        inverse: *const f32,
        tile_gradient: *const f32,
        gradient: *mut f32,
        tiles: u32,
        length: u32,
        padded: u32,
        width: u32,
        scale: f32,
    ) {
        let (lane, row, tile, place): (u32, u32, u32, u32);
        warp_row(lane, row);
        let (past, last): (pred, pred);
        setp.ge.u32(past, row, padded);
        if past {
            ret();
        }
        div.u32(tile, row, length);
        rem.u32(place, row, length);
        add.u32(place, place, 1);
        setp.eq.u32(last, place, length);
        let tile_inside: pred;
        setp.lt.u32(tile_inside, tile, tiles);
        and.pred(last, last, tile_inside);
        let (column, e, f): (u32, u32, u32);
        let (x, y, u, w, dot, inv, correction): (f32, f32, f32, f32, f32, f32, f32);
        let at: u64;
        let more: pred;
        mov.f32(dot, 0.0);
        mov.f32(inv, 0.0);
        mad.wide.u32(at, tile, 4, inverse);
        if last {
            ld.global.nc.f32(inv, [at]);
        }
        shl.b32(column, lane, 1);
        label(dots);
        mad.lo.u32(e, row, width, column);
        mad.lo.u32(f, tile, width, column);
        mov.f32(x, 0.0);
        mov.f32(y, 0.0);
        mov.f32(u, 0.0);
        mov.f32(w, 0.0);
        mad.wide.u32(at, e, 4, stream);
        if last {
            ld.global.nc.v2.f32((u, w), [at]);
        }
        mad.wide.u32(at, f, 4, tile_gradient);
        if last {
            ld.global.nc.v2.f32((x, y), [at]);
        }
        fma.rn.f32(dot, u, x, dot);
        fma.rn.f32(dot, w, y, dot);
        add.u32(column, column, 64);
        setp.lt.u32(more, column, width);
        if more {
            bra(dots);
        }
        warp_sum(dot);
        let count: f32;
        cvt.rn.f32.u32(count, width);
        mul.rn.f32(correction, inv, inv);
        mul.rn.f32(correction, correction, inv);
        mul.rn.f32(correction, correction, dot);
        div.rn.f32(correction, correction, count);
        shl.b32(column, lane, 1);
        label(each);
        mad.lo.u32(e, row, width, column);
        mad.lo.u32(f, tile, width, column);
        mov.f32(x, 0.0);
        mov.f32(y, 0.0);
        mov.f32(u, 0.0);
        mov.f32(w, 0.0);
        mad.wide.u32(at, e, 4, stream);
        if last {
            ld.global.nc.v2.f32((u, w), [at]);
        }
        mad.wide.u32(at, f, 4, tile_gradient);
        if last {
            ld.global.nc.v2.f32((x, y), [at]);
        }
        mul.rn.f32(x, x, inv);
        mul.rn.f32(y, y, inv);
        neg.f32(u, u);
        neg.f32(w, w);
        fma.rn.f32(x, u, correction, x);
        fma.rn.f32(y, w, correction, y);
        mul.rn.f32(x, x, scale);
        mul.rn.f32(y, y, scale);
        mad.wide.u32(at, e, 4, gradient);
        st.global.v2.f32([at], (x, y));
        add.u32(column, column, 64);
        setp.lt.u32(more, column, width);
        if more {
            bra(each);
        }
    }

    /// The gradient of Emb from that of Ê, added: `inv g − e inv³ (g·e) / width`.
    pub unsafe extern "ptx-kernel" fn table_back(
        embedding: *const f32,
        inverse: *const f32,
        table_gradient: *const f32,
        gradient: *mut f32,
        rows: u32,
        width: u32,
    ) {
        let (lane, row): (u32, u32);
        warp_row(lane, row);
        let past: pred;
        setp.ge.u32(past, row, rows);
        if past {
            ret();
        }
        let (column, e): (u32, u32);
        let (x, y, u, w, dot, inv, correction, a, b): (f32, f32, f32, f32, f32, f32, f32, f32, f32);
        let at: u64;
        let more: pred;
        mov.f32(dot, 0.0);
        mad.wide.u32(at, row, 4, inverse);
        ld.global.nc.f32(inv, [at]);
        shl.b32(column, lane, 1);
        label(dots);
        mad.lo.u32(e, row, width, column);
        mad.wide.u32(at, e, 4, embedding);
        ld.global.nc.v2.f32((u, w), [at]);
        mad.wide.u32(at, e, 4, table_gradient);
        ld.global.nc.v2.f32((x, y), [at]);
        fma.rn.f32(dot, u, x, dot);
        fma.rn.f32(dot, w, y, dot);
        add.u32(column, column, 64);
        setp.lt.u32(more, column, width);
        if more {
            bra(dots);
        }
        warp_sum(dot);
        let count: f32;
        cvt.rn.f32.u32(count, width);
        mul.rn.f32(correction, inv, inv);
        mul.rn.f32(correction, correction, inv);
        mul.rn.f32(correction, correction, dot);
        div.rn.f32(correction, correction, count);
        shl.b32(column, lane, 1);
        label(each);
        mad.lo.u32(e, row, width, column);
        mad.wide.u32(at, e, 4, embedding);
        ld.global.nc.v2.f32((u, w), [at]);
        mad.wide.u32(at, e, 4, table_gradient);
        ld.global.nc.v2.f32((x, y), [at]);
        mul.rn.f32(x, x, inv);
        mul.rn.f32(y, y, inv);
        neg.f32(u, u);
        neg.f32(w, w);
        fma.rn.f32(x, u, correction, x);
        fma.rn.f32(y, w, correction, y);
        mad.wide.u32(at, e, 4, gradient);
        ld.global.v2.f32((a, b), [at]);
        add.rn.f32(x, x, a);
        add.rn.f32(y, y, b);
        st.global.v2.f32([at], (x, y));
        add.u32(column, column, 64);
        setp.lt.u32(more, column, width);
        if more {
            bra(each);
        }
    }

    /// The cross-entropy of each row of logits `[rows][columns]`, of which the first `vocabulary` count, against its
    /// target: the gradient `scale (softmax − onehot)`, FP16, 0 past the vocabulary, in rows without a target (−1) and from
    /// `rows` to `padded`; and the losses added to `sums[0]` for a digit and `sums[1]` for the rest.
    #[allow(clippy::too_many_arguments)]
    pub unsafe extern "ptx-kernel" fn cross_entropy(
        logits: *const f32,
        targets: *const i32,
        gradient: *mut f16,
        sums: *mut f64,
        rows: u32,
        padded: u32,
        vocabulary: u32,
        columns: u32,
        scale: f32,
    ) {
        let (lane, row): (u32, u32);
        warp_row(lane, row);
        let (past, inside, counted): (pred, pred, pred);
        setp.ge.u32(past, row, padded);
        if past {
            ret();
        }
        setp.lt.u32(inside, row, rows);
        let target: s32;
        let at: u64;
        mov.s32(target, -1);
        mad.wide.u32(at, row, 4, targets);
        if inside {
            ld.global.nc.s32(target, [at]);
        }
        setp.ge.s32(counted, target, 0);
        let (column, e): (u32, u32);
        let (z, most, total, lse, word): (f32, f32, f32, f32, f32);
        let (more, valid): (pred, pred);
        mov.f32(word, 0.0);
        mov.f32(most, f32::NEG_INFINITY);
        mov.u32(column, lane);
        label(maxima);
        setp.lt.u32(valid, column, vocabulary);
        and.pred(valid, valid, counted);
        mad.lo.u32(e, row, columns, column);
        mad.wide.u32(at, e, 4, logits);
        if valid {
            ld.global.nc.f32(z, [at]);
            max.f32(most, most, z);
        }
        add.u32(column, column, 32);
        setp.lt.u32(more, column, vocabulary);
        if more {
            bra(maxima);
        }
        warp_max(most);
        mov.f32(total, 0.0);
        mov.u32(column, lane);
        label(exponentials);
        setp.lt.u32(valid, column, vocabulary);
        and.pred(valid, valid, counted);
        mad.lo.u32(e, row, columns, column);
        mad.wide.u32(at, e, 4, logits);
        if valid {
            ld.global.nc.f32(z, [at]);
            sub.rn.f32(z, z, most);
            mul.rn.f32(z, z, core::f32::consts::LOG2_E);
            ex2.approx.ftz.f32(z, z);
            add.rn.f32(total, total, z);
        }
        add.u32(column, column, 32);
        setp.lt.u32(more, column, vocabulary);
        if more {
            bra(exponentials);
        }
        warp_sum(total);
        lg2.approx.f32(lse, total);
        mul.rn.f32(lse, lse, core::f32::consts::LN_2);
        add.rn.f32(lse, lse, most);
        // The gradient, two columns a lane at a time.
        let (x, y, one): (f32, f32, f32);
        let pair: f16x2;
        let (hit, in_vocabulary): (pred, pred);
        let index: u32;
        mov.b32(index, target);
        shl.b32(column, lane, 1);
        label(each);
        mov.f32(x, 0.0);
        mov.f32(y, 0.0);
        mad.lo.u32(e, row, columns, column);
        mad.wide.u32(at, e, 4, logits);
        setp.lt.u32(in_vocabulary, column, vocabulary);
        and.pred(in_vocabulary, in_vocabulary, counted);
        if in_vocabulary {
            ld.global.nc.v2.f32((x, y), [at]);
            sub.rn.f32(x, x, lse);
            sub.rn.f32(y, y, lse);
            mul.rn.f32(x, x, core::f32::consts::LOG2_E);
            mul.rn.f32(y, y, core::f32::consts::LOG2_E);
            ex2.approx.ftz.f32(x, x);
            ex2.approx.ftz.f32(y, y);
        }
        // The vocabulary is even, so a pair is in it or past it whole.
        mov.f32(one, 1.0);
        setp.eq.u32(hit, column, index);
        if hit {
            sub.rn.f32(x, x, one);
        }
        add.u32(e, column, 1);
        setp.eq.u32(hit, e, index);
        if hit {
            sub.rn.f32(y, y, one);
        }
        mul.rn.f32(x, x, scale);
        mul.rn.f32(y, y, scale);
        cvt.rn.f16x2.f32(pair, y, x);
        mad.lo.u32(e, row, columns, column);
        mad.wide.u32(at, e, 2, gradient);
        st.global.b32([at], pair);
        add.u32(column, column, 64);
        setp.lt.u32(more, column, columns);
        if more {
            bra(each);
        }
        // The loss, lse − z of the target, from lane 0.
        let (lane_zero, text, low, high): (pred, pred, pred, pred);
        setp.eq.u32(lane_zero, lane, 0);
        and.pred(lane_zero, lane_zero, counted);
        if lane_zero {
            mad.lo.u32(e, row, columns, index);
            mad.wide.u32(at, e, 4, logits);
            ld.global.nc.f32(z, [at]);
            sub.rn.f32(word, lse, z);
        }
        // A digit: TEXT < target < END_TEXT.
        setp.gt.s32(low, target, 0);
        setp.lt.s32(high, target, 11);
        and.pred(text, low, high);
        let loss: f64;
        cvt.f64.f32(loss, word);
        mov.u64(at, sums);
        let both: pred;
        and.pred(both, lane_zero, text);
        if both {
            red.global.add.f64([at], loss);
        }
        not.pred(text, text);
        and.pred(both, lane_zero, text);
        if both {
            red.global.add.f64([at + 8], loss);
        }
    }

    /// `table_gradient[s] += gradient[r]` for each row `r` of source `s ≥ 0`, `tile_gradient[-1 - s]` for `s < 0`: a
    /// thread per column of `RUN` rows, adding runs of one source before it writes.
    pub unsafe extern "ptx-kernel" fn scatter(
        sources: *const i32,
        gradient: *const f32,
        table_gradient: *mut f32,
        tile_gradient: *mut f32,
        rows: u32,
        width: u32,
    ) {
        let (column, row, end, e): (u32, u32, u32, u32);
        let (past, more, change, tile): (pred, pred, pred, pred);
        mov.u32(column, ctaid.x);
        mov.u32(e, tid.x);
        mad.lo.u32(column, column, THREADS as u32, e);
        setp.ge.u32(past, column, width);
        if past {
            ret();
        }
        mov.u32(row, ctaid.y);
        mul.lo.u32(row, row, RUN as u32);
        add.u32(end, row, RUN as u32);
        min.u32(end, end, rows);
        setp.ge.u32(past, row, end);
        if past {
            ret();
        }
        let (current, source, index): (s32, s32, u32);
        let (sum, x): (f32, f32);
        let at: u64;
        mad.wide.u32(at, row, 4, sources);
        ld.global.nc.s32(current, [at]);
        mov.f32(sum, 0.0);
        label(each);
        mad.wide.u32(at, row, 4, sources);
        ld.global.nc.s32(source, [at]);
        setp.ne.s32(change, source, current);
        if change {
            bra(flush);
        }
        label(added);
        mad.lo.u32(e, row, width, column);
        mad.wide.u32(at, e, 4, gradient);
        ld.global.nc.f32(x, [at]);
        add.rn.f32(sum, sum, x);
        add.u32(row, row, 1);
        setp.lt.u32(more, row, end);
        if more {
            bra(each);
        }
        // The last run, then the end.
        mov.s32(source, -2147483647);
        label(flush);
        setp.lt.s32(tile, current, 0);
        mov.b32(index, current);
        mov.u64(at, table_gradient);
        if tile {
            not.b32(index, index);
            mov.u64(at, tile_gradient);
        }
        mad.lo.u32(e, index, width, column);
        mad.wide.u32(at, e, 4, at);
        red.global.add.f32([at], sum);
        mov.f32(sum, 0.0);
        mov.s32(current, source);
        setp.lt.u32(more, row, end);
        if more {
            bra(added);
        }
    }

    /// q, k and v of each row of the projection `[rows][3 width]`, FP16 heads first: row `p` of sequence `s`, `s
    /// length + p` in rows, at `head hf_rows + s stride + p`. q and k are normalized by their RMS and rotated by θ_j =
    /// (y, x)[j mod 2] exp(δ_j + base_j) of the row's place, `positions[row mod period]`; their inverse RMS kept.
    #[allow(clippy::too_many_arguments)]
    pub unsafe extern "ptx-kernel" fn project(
        projected: *const f16,
        positions: *const u32,
        delta: *const f32,
        q: *mut f16,
        k: *mut f16,
        v: *mut f16,
        inverse_q: *mut f32,
        inverse_k: *mut f32,
        rows: u32,
        period: u32,
        length: u32,
        stride: u32,
        heads: u32,
        hf_rows: u32,
    ) {
        let (row, head, hf, width): (u32, u32, u32, u32);
        let inside: pred;
        thread_row(row, head, hf, width, inside, rows, length, stride, heads, hf_rows);
        if !inside {
            ret();
        }
        let (sines, cosines, angles): ([f32; BANDS], [f32; BANDS], [f32; BANDS]);
        rotation(sines, cosines, angles, positions, delta, row, period);
        let (e, out): (u32, u32);
        let at: u64;
        let words: [u32; 8];
        let values: [f32; 16];
        let inv: f32;
        for part in 0..2 {
            mad.lo.u32(e, row, 3, part as u32);
            mul.lo.u32(e, e, width);
            mad.lo.u32(e, head, 16, e);
            mad.wide.u32(at, e, 2, projected);
            ld.global.nc.v4.u32((words[0], words[1], words[2], words[3]), [at]);
            ld.global.nc.v4.u32((words[4], words[5], words[6], words[7]), [at + 16]);
            for i in 0..8 {
                let pair: f16x2;
                mov.b32(pair, words[i]);
                unpack(values[2 * i], values[2 * i + 1], pair);
            }
            rms16(inv, values);
            for i in 0..16 {
                mul.rn.f32(values[i], values[i], inv);
            }
            for j in 0..BANDS {
                let (low, high): (f32, f32);
                mov.f32(low, values[j]);
                mov.f32(high, values[j + BANDS]);
                // (c lo − s hi, s lo + c hi)
                mul.rn.f32(values[j], cosines[j], low);
                neg.f32(high, high);
                fma.rn.f32(values[j], sines[j], high, values[j]);
                neg.f32(high, high);
                mul.rn.f32(values[j + BANDS], cosines[j], high);
                fma.rn.f32(values[j + BANDS], sines[j], low, values[j + BANDS]);
            }
            for i in 0..8 {
                let pair: f16x2;
                cvt.rn.f16x2.f32(pair, values[2 * i + 1], values[2 * i]);
                mov.b32(words[i], pair);
            }
            mul.lo.u32(out, hf, 16);
            if part == 0 {
                mad.wide.u32(at, out, 2, q);
            } else {
                mad.wide.u32(at, out, 2, k);
            }
            st.global.v4.b32([at], (words[0], words[1], words[2], words[3]));
            st.global.v4.b32([at + 16], (words[4], words[5], words[6], words[7]));
            if part == 0 {
                mad.wide.u32(at, hf, 4, inverse_q);
            } else {
                mad.wide.u32(at, hf, 4, inverse_k);
            }
            st.global.f32([at], inv);
        }
        mad.lo.u32(e, row, 3, 2);
        mul.lo.u32(e, e, width);
        mad.lo.u32(e, head, 16, e);
        mad.wide.u32(at, e, 2, projected);
        ld.global.nc.v4.u32((words[0], words[1], words[2], words[3]), [at]);
        ld.global.nc.v4.u32((words[4], words[5], words[6], words[7]), [at + 16]);
        mul.lo.u32(out, hf, 16);
        mad.wide.u32(at, out, 2, v);
        st.global.v4.b32([at], (words[0], words[1], words[2], words[3]));
        st.global.v4.b32([at + 16], (words[4], words[5], words[6], words[7]));
    }

    /// The gradient of the projection from those of q, k and v, FP16 heads first, FP16 in rows, with rows from `rows`
    /// to `padded` zero; and that of δ, `Σ dθ_j θ_j`, added.
    #[allow(clippy::too_many_arguments)]
    pub unsafe extern "ptx-kernel" fn project_back(
        query_gradient: *const f16,
        key_gradient: *const f16,
        value_gradient: *const f16,
        q: *const f16,
        k: *const f16,
        inverse_q: *const f32,
        inverse_k: *const f32,
        positions: *const u32,
        delta: *const f32,
        out: *mut f16,
        delta_gradient: *mut f32,
        rows: u32,
        padded: u32,
        period: u32,
        length: u32,
        stride: u32,
        heads: u32,
        hf_rows: u32,
    ) {
        let (row, head, hf, width): (u32, u32, u32, u32);
        let inside: pred;
        thread_row(row, head, hf, width, inside, padded, length, stride, heads, hf_rows);
        let past: pred;
        setp.lt.u32(past, row, padded);
        if !past {
            ret();
        }
        setp.lt.u32(inside, row, rows);
        let (sines, cosines, angles): ([f32; BANDS], [f32; BANDS], [f32; BANDS]);
        rotation(sines, cosines, angles, positions, delta, row, period);
        let band_gradient: [f32; BANDS];
        for j in 0..BANDS {
            mov.f32(band_gradient[j], 0.0);
        }
        let (e, place): (u32, u32);
        let at: u64;
        let words: [u32; 8];
        let (values, gradients): ([f32; 16], [f32; 16]);
        let (inv, dot): (f32, f32);
        mul.lo.u32(place, hf, 16);
        for part in 0..3 {
            for i in 0..8 {
                mov.b32(words[i], 0);
            }
            if part == 0 {
                mad.wide.u32(at, place, 2, query_gradient);
            }
            if part == 1 {
                mad.wide.u32(at, place, 2, key_gradient);
            }
            if part == 2 {
                mad.wide.u32(at, place, 2, value_gradient);
            }
            if inside {
                ld.global.nc.v4.u32((words[0], words[1], words[2], words[3]), [at]);
                ld.global.nc.v4.u32((words[4], words[5], words[6], words[7]), [at + 16]);
            }
            for i in 0..8 {
                let pair: f16x2;
                mov.b32(pair, words[i]);
                unpack(gradients[2 * i], gradients[2 * i + 1], pair);
            }
            if part < 2 {
                for i in 0..8 {
                    mov.b32(words[i], 0);
                }
                mov.f32(inv, 0.0);
                if part == 0 {
                    mad.wide.u32(at, place, 2, q);
                } else {
                    mad.wide.u32(at, place, 2, k);
                }
                if inside {
                    ld.global.nc.v4.u32((words[0], words[1], words[2], words[3]), [at]);
                    ld.global.nc.v4.u32((words[4], words[5], words[6], words[7]), [at + 16]);
                }
                if part == 0 {
                    mad.wide.u32(at, hf, 4, inverse_q);
                } else {
                    mad.wide.u32(at, hf, 4, inverse_k);
                }
                if inside {
                    ld.global.nc.f32(inv, [at]);
                }
                for i in 0..8 {
                    let pair: f16x2;
                    mov.b32(pair, words[i]);
                    unpack(values[2 * i], values[2 * i + 1], pair);
                }
                // dθ_j = g_hi y_lo − g_lo y_hi of the rotated y; then both back by −θ.
                for j in 0..BANDS {
                    let (low, high, angle_gradient): (f32, f32, f32);
                    mul.rn.f32(angle_gradient, gradients[j + BANDS], values[j]);
                    neg.f32(low, gradients[j]);
                    fma.rn.f32(angle_gradient, low, values[j + BANDS], angle_gradient);
                    fma.rn.f32(band_gradient[j], angle_gradient, angles[j], band_gradient[j]);
                    // (c lo + s hi, c hi − s lo), of the gradient and of y.
                    mov.f32(low, gradients[j]);
                    mov.f32(high, gradients[j + BANDS]);
                    mul.rn.f32(gradients[j], cosines[j], low);
                    fma.rn.f32(gradients[j], sines[j], high, gradients[j]);
                    mul.rn.f32(gradients[j + BANDS], cosines[j], high);
                    neg.f32(low, low);
                    fma.rn.f32(gradients[j + BANDS], sines[j], low, gradients[j + BANDS]);
                    mov.f32(low, values[j]);
                    mov.f32(high, values[j + BANDS]);
                    mul.rn.f32(values[j], cosines[j], low);
                    fma.rn.f32(values[j], sines[j], high, values[j]);
                    mul.rn.f32(values[j + BANDS], cosines[j], high);
                    neg.f32(low, low);
                    fma.rn.f32(values[j + BANDS], sines[j], low, values[j + BANDS]);
                }
                // inv (g − n (g·n) / 16)
                mov.f32(dot, 0.0);
                for i in 0..16 {
                    fma.rn.f32(dot, gradients[i], values[i], dot);
                }
                mul.rn.f32(dot, dot, 1.0 / 16.0);
                neg.f32(dot, dot);
                for i in 0..16 {
                    fma.rn.f32(gradients[i], values[i], dot, gradients[i]);
                    mul.rn.f32(gradients[i], gradients[i], inv);
                }
            }
            for i in 0..8 {
                let pair: f16x2;
                cvt.rn.f16x2.f32(pair, gradients[2 * i + 1], gradients[2 * i]);
                mov.b32(words[i], pair);
            }
            mad.lo.u32(e, row, 3, part as u32);
            mul.lo.u32(e, e, width);
            mad.lo.u32(e, head, 16, e);
            mad.wide.u32(at, e, 2, out);
            st.global.v4.b32([at], (words[0], words[1], words[2], words[3]));
            st.global.v4.b32([at + 16], (words[4], words[5], words[6], words[7]));
        }
        // dδ: the warp's sums, from lane 0.
        let (lane, lane_zero): (u32, pred);
        mov.u32(lane, tid.x);
        and.b32(lane, lane, 31);
        setp.eq.u32(lane_zero, lane, 0);
        for j in 0..BANDS {
            warp_sum(band_gradient[j]);
        }
        mov.u64(at, delta_gradient);
        if lane_zero {
            for j in 0..BANDS {
                red.global.add.f32([at + (4 * j) as u32], band_gradient[j]);
            }
        }
    }

    /// `to[i] = from[i]` rounded to FP16.
    pub unsafe extern "ptx-kernel" fn halve(from: *const f32, to: *mut f16, count: u32) {
        let (i, e): (u32, u32);
        let past: pred;
        mov.u32(i, ctaid.x);
        mov.u32(e, tid.x);
        mad.lo.u32(i, i, THREADS as u32, e);
        setp.ge.u32(past, i, count);
        if past {
            ret();
        }
        let x: f32;
        let h: f16;
        let at: u64;
        mad.wide.u32(at, i, 4, from);
        ld.global.nc.f32(x, [at]);
        cvt.rn.f16.f32(h, x);
        mad.wide.u32(at, i, 2, to);
        st.global.b16([at], h);
    }

    /// `memory[i] = 0` of `count` words.
    pub unsafe extern "ptx-kernel" fn clear(memory: *mut u32, count: u32) {
        let (i, e, zero): (u32, u32, u32);
        let past: pred;
        mov.u32(i, ctaid.x);
        mov.u32(e, tid.x);
        mad.lo.u32(i, i, THREADS as u32, e);
        setp.ge.u32(past, i, count);
        if past {
            ret();
        }
        let at: u64;
        mad.wide.u32(at, i, 4, memory);
        mov.u32(zero, 0);
        st.global.u32([at], zero);
    }

    /// Adds to `flag` the count of the `count` values that are not finite, by a grid of threads that each take every
    /// `ntid.x nctaid.x`-th.
    pub unsafe extern "ptx-kernel" fn check(values: *const f32, count: u32, flag: *mut u32) {
        let (i, e, step): (u32, u32, u32);
        mov.u32(i, ctaid.x);
        mov.u32(e, tid.x);
        mad.lo.u32(i, i, THREADS as u32, e);
        mov.u32(step, nctaid.x);
        mul.lo.u32(step, step, THREADS as u32);
        let (bad, x, magnitude): (f32, f32, f32);
        let (more, finite): (pred, pred);
        let at: u64;
        mov.f32(bad, 0.0);
        setp.lt.u32(more, i, count);
        if !more {
            bra(reduce);
        }
        label(each);
        mad.wide.u32(at, i, 4, values);
        ld.global.nc.f32(x, [at]);
        abs.f32(magnitude, x);
        setp.le.f32(finite, magnitude, f32::MAX);
        if !finite {
            add.rn.f32(bad, bad, 1.0);
        }
        add.u32(i, i, step);
        setp.lt.u32(more, i, count);
        if more {
            bra(each);
        }
        label(reduce);
        warp_sum(bad);
        let (lane, counted): (u32, u32);
        let report: pred;
        and.b32(lane, e, 31);
        cvt.rni.u32.f32(counted, bad);
        setp.eq.u32(report, lane, 0);
        let (any, write): (pred, pred);
        setp.gt.f32(any, bad, 0.0);
        and.pred(write, report, any);
        mov.u64(at, flag);
        if write {
            red.global.add.u32([at], counted);
        }
    }

    /// Values of `combine` per thread, `THREADS` apart.
    pub const SPREAD: usize = 4;

    /// `to[i] += factor from[i]` if `flag` is 0, and `from[i] = 0` always: a thread per `SPREAD` values, every load
    /// issued before the flag is read.
    pub unsafe extern "ptx-kernel" fn combine(from: *mut f32, to: *mut f32, count: u32, flag: *const u32, factor: f32) {
        let (first, e, bad): (u32, u32, u32);
        mov.u32(first, ctaid.x);
        mov.u32(e, tid.x);
        mul.lo.u32(first, first, (SPREAD * THREADS) as u32);
        add.u32(first, first, e);
        let index: [u32; SPREAD];
        let inside: [pred; SPREAD];
        let keep_part: [pred; SPREAD];
        let (x, y): ([f32; SPREAD], [f32; SPREAD]);
        let (at_from, at_to): ([u64; SPREAD], [u64; SPREAD]);
        let (at, zero): (u64, f32);
        let keep: pred;
        mov.f32(zero, 0.0);
        for part in 0..SPREAD {
            add.u32(index[part], first, (part * THREADS) as u32);
            setp.lt.u32(inside[part], index[part], count);
            mad.wide.u32(at_from[part], index[part], 4, from);
            mad.wide.u32(at_to[part], index[part], 4, to);
            mov.f32(x[part], 0.0);
            mov.f32(y[part], 0.0);
        }
        for part in 0..SPREAD {
            if inside[part] {
                ld.global.f32(x[part], [at_from[part]]);
                ld.global.f32(y[part], [at_to[part]]);
            }
        }
        mov.u64(at, flag);
        ld.global.u32(bad, [at]);
        setp.eq.u32(keep, bad, 0);
        for part in 0..SPREAD {
            if inside[part] {
                st.global.f32([at_from[part]], zero);
            }
            and.pred(keep_part[part], keep, inside[part]);
            fma.rn.f32(y[part], x[part], factor, y[part]);
            if keep_part[part] {
                st.global.f32([at_to[part]], y[part]);
            }
        }
    }

    /// `to[index[r]] += factor from[r]` of rows of `width` if `flag` is 0, and `from[r] = 0` always: a thread per value.
    #[allow(clippy::too_many_arguments)]
    pub unsafe extern "ptx-kernel" fn combine_rows(
        from: *mut f32,
        to: *mut f32,
        index: *const u32,
        rows: u32,
        width: u32,
        flag: *const u32,
        factor: f32,
    ) {
        let (i, e, row, column, target_row, bad, count): (u32, u32, u32, u32, u32, u32, u32);
        mov.u32(i, ctaid.x);
        mov.u32(e, tid.x);
        mad.lo.u32(i, i, THREADS as u32, e);
        mul.lo.u32(count, rows, width);
        let (past, keep): (pred, pred);
        setp.ge.u32(past, i, count);
        if past {
            ret();
        }
        let (x, zero): (f32, f32);
        let at: u64;
        mov.u64(at, flag);
        ld.global.u32(bad, [at]);
        setp.eq.u32(keep, bad, 0);
        mad.wide.u32(at, i, 4, from);
        ld.global.f32(x, [at]);
        mov.f32(zero, 0.0);
        st.global.f32([at], zero);
        div.u32(row, i, width);
        rem.u32(column, i, width);
        mad.wide.u32(at, row, 4, index);
        ld.global.nc.u32(target_row, [at]);
        mad.lo.u32(e, target_row, width, column);
        mad.wide.u32(at, e, 4, to);
        mul.rn.f32(x, x, factor);
        if keep {
            red.global.add.f32([at], x);
        }
    }

    /// `Σ (scale g)²` of a gradient into `sums[0]`, and the count of entries that are not finite into `sums[1]`, by
    /// a grid of threads that each take every `ntid.x nctaid.x`-th.
    pub unsafe extern "ptx-kernel" fn squares(gradient: *const f32, sums: *mut f64, count: u32, scale: f32) {
        let (i, e, step): (u32, u32, u32);
        mov.u32(i, ctaid.x);
        mov.u32(e, tid.x);
        mad.lo.u32(i, i, THREADS as u32, e);
        mov.u32(step, nctaid.x);
        mul.lo.u32(step, step, THREADS as u32);
        let (sum, bad, x, magnitude): (f32, f32, f32, f32);
        let (more, finite): (pred, pred);
        let at: u64;
        mov.f32(sum, 0.0);
        mov.f32(bad, 0.0);
        setp.lt.u32(more, i, count);
        if !more {
            bra(reduce);
        }
        label(each);
        mad.wide.u32(at, i, 4, gradient);
        ld.global.nc.f32(x, [at]);
        mul.rn.f32(x, x, scale);
        abs.f32(magnitude, x);
        setp.le.f32(finite, magnitude, f32::MAX);
        if finite {
            fma.rn.f32(sum, x, x, sum);
        }
        if !finite {
            add.rn.f32(bad, bad, 1.0);
        }
        add.u32(i, i, step);
        setp.lt.u32(more, i, count);
        if more {
            bra(each);
        }
        label(reduce);
        warp_sum(sum);
        warp_sum(bad);
        let (lane, lane_zero): (u32, pred);
        and.b32(lane, e, 31);
        setp.eq.u32(lane_zero, lane, 0);
        let (wide, wide_bad): (f64, f64);
        cvt.f64.f32(wide, sum);
        cvt.f64.f32(wide_bad, bad);
        mov.u64(at, sums);
        if lane_zero {
            red.global.add.f64([at], wide);
            red.global.add.f64([at + 8], wide_bad);
        }
    }

    /// AdamW of `centi-v5` on the gradient times `scale`: `m = 0.9 m + 0.1 g`, `v = 0.98 v + 0.02 g²`, `p *= 1 −
    /// weight_decay rate` where `decays`, and `p −= rate / bias1 · m / (√v / bias2 + 1e-8)`; `centi-v5` decays by 0.1.
    #[allow(clippy::too_many_arguments)]
    pub unsafe extern "ptx-kernel" fn adamw(
        parameters: *mut f32,
        gradient: *const f32,
        first: *mut f32,
        second: *mut f32,
        decays: *const u8,
        count: u32,
        rate: f32,
        bias1: f32,
        bias2: f32,
        scale: f32,
        weight_decay: f32,
    ) {
        let (i, e): (u32, u32);
        let past: pred;
        mov.u32(i, ctaid.x);
        mov.u32(e, tid.x);
        mad.lo.u32(i, i, THREADS as u32, e);
        setp.ge.u32(past, i, count);
        if past {
            ret();
        }
        let (g, m, v, p, t, step): (f32, f32, f32, f32, f32, f32);
        let decay: u16;
        let decayed: pred;
        let at: u64;
        mad.wide.u32(at, i, 4, gradient);
        ld.global.nc.f32(g, [at]);
        mul.rn.f32(g, g, scale);
        mad.wide.u32(at, i, 4, first);
        ld.global.f32(m, [at]);
        mul.rn.f32(m, m, 0.9);
        fma.rn.f32(m, g, 0.1, m);
        st.global.f32([at], m);
        mad.wide.u32(at, i, 4, second);
        ld.global.f32(v, [at]);
        mul.rn.f32(v, v, 0.98);
        mul.rn.f32(t, g, 0.02);
        fma.rn.f32(v, t, g, v);
        st.global.f32([at], v);
        mad.wide.u32(at, i, 1, decays);
        ld.global.nc.u8(decay, [at]);
        setp.ne.u16(decayed, decay, 0);
        mad.wide.u32(at, i, 4, parameters);
        ld.global.f32(p, [at]);
        if decayed {
            mul.rn.f32(t, rate, weight_decay);
            sub.rn.f32(t, 1.0, t);
            mul.rn.f32(p, p, t);
        }
        div.rn.f32(step, rate, bias1);
        mul.rn.f32(step, step, m);
        sqrt.rn.f32(t, v);
        div.rn.f32(t, t, bias2);
        add.rn.f32(t, t, 1e-8);
        div.rn.f32(step, step, t);
        sub.rn.f32(p, p, step);
        st.global.f32([at], p);
    }

    /// The warp's row: warp `8 ctaid.x + tid.x / 32` of the grid, and its lane.
    fn warp_row(lane: u32, row: u32) {
        let t: u32;
        mov.u32(t, tid.x);
        and.b32(lane, t, 31);
        shr.u32(t, t, 5);
        mov.u32(row, ctaid.x);
        mad.lo.u32(row, row, ROWS as u32, t);
    }

    /// The thread's row and head, its place heads first, the width, and whether the row is below `rows`. A warp takes 8
    /// rows of 4 heads, `HEAD_GROUP`, so that it reads runs of 8 rows heads first and writes runs of 4 heads in rows.
    #[allow(clippy::too_many_arguments)]
    fn thread_row(
        row: u32,
        head: u32,
        hf: u32,
        width: u32,
        inside: pred,
        rows: u32,
        length: u32,
        stride: u32,
        heads: u32,
        hf_rows: u32,
    ) {
        let (i, e, sequence, p, warp, lane, groups): (u32, u32, u32, u32, u32, u32, u32);
        mov.u32(i, ctaid.x);
        mov.u32(e, tid.x);
        mad.lo.u32(i, i, THREADS as u32, e);
        shr.u32(warp, i, 5);
        and.b32(lane, i, 31);
        shr.u32(groups, heads, 2);
        div.u32(row, warp, groups);
        rem.u32(head, warp, groups);
        shl.b32(row, row, 3);
        and.b32(e, lane, 7);
        add.u32(row, row, e);
        shl.b32(head, head, 2);
        shr.u32(e, lane, 3);
        add.u32(head, head, e);
        setp.lt.u32(inside, row, rows);
        div.u32(sequence, row, length);
        rem.u32(p, row, length);
        mul.lo.u32(hf, head, hf_rows);
        mad.lo.u32(hf, sequence, stride, hf);
        add.u32(hf, hf, p);
        shl.b32(width, heads, 4);
    }

    /// sin θ_j, cos θ_j and θ_j of the row's place.
    fn rotation(
        sines: [f32; BANDS],
        cosines: [f32; BANDS],
        angles: [f32; BANDS],
        positions: u64,
        delta: u64,
        row: u32,
        period: u32,
    ) {
        let (index, y, x): (u32, u32, u32);
        let (frequency, coordinate, turns, reduced): (f32, f32, f32, f32);
        let at: u64;
        rem.u32(index, row, period);
        mad.wide.u32(at, index, 8, positions);
        ld.global.nc.v2.u32((y, x), [at]);
        for j in 0..BANDS {
            // exp(δ_j + base_j), base_j = f32(−(4/16) ln 10000) ⌊j/2⌋ in f32.
            mov.u64(at, delta);
            ld.global.nc.f32(frequency, [at + (4 * j) as u32]);
            add.rn.f32(frequency, frequency, -2.302_585_1_f32 * (j / 2) as f32);
            mul.rn.f32(frequency, frequency, core::f32::consts::LOG2_E);
            ex2.approx.f32(frequency, frequency);
            if j % 2 == 0 {
                cvt.rn.f32.u32(coordinate, y);
            } else {
                cvt.rn.f32.u32(coordinate, x);
            }
            mul.rn.f32(angles[j], coordinate, frequency);
            // θ − 2π round(θ / 2π), in two parts of 2π.
            mul.rn.f32(turns, angles[j], 1.0 / core::f32::consts::TAU);
            cvt.rni.f32.f32(turns, turns);
            neg.f32(turns, turns);
            fma.rn.f32(reduced, turns, 6.283_185_5, angles[j]);
            fma.rn.f32(reduced, turns, -1.748_455_5e-7, reduced);
            sin.approx.f32(sines[j], reduced);
            cos.approx.f32(cosines[j], reduced);
        }
    }

    /// `1 / √(mean(x²) + ε)` of 16 values.
    fn rms16(inv: f32, values: [f32; 16]) {
        mov.f32(inv, 0.0);
        for i in 0..16 {
            fma.rn.f32(inv, values[i], values[i], inv);
        }
        mul.rn.f32(inv, inv, 1.0 / 16.0);
        add.rn.f32(inv, inv, EPSILON);
        sqrt.rn.f32(inv, inv);
        rcp.rn.f32(inv, inv);
    }

    /// The inverse RMS of an f32 row, `1 / √(mean(x²) + ε)`, in every lane.
    fn squares_f32(inv: f32, pointer: u64, row: u32, lane: u32, width: u32) {
        let (column, e): (u32, u32);
        let (x, y): (f32, f32);
        let at: u64;
        let more: pred;
        mov.f32(inv, 0.0);
        shl.b32(column, lane, 1);
        label(each);
        mad.lo.u32(e, row, width, column);
        mad.wide.u32(at, e, 4, pointer);
        ld.global.nc.v2.f32((x, y), [at]);
        fma.rn.f32(inv, x, x, inv);
        fma.rn.f32(inv, y, y, inv);
        add.u32(column, column, 64);
        setp.lt.u32(more, column, width);
        if more {
            bra(each);
        }
        finish_rms(inv, width);
    }

    /// The inverse RMS of an FP16 row.
    fn squares_f16(inv: f32, pointer: u64, row: u32, lane: u32, width: u32) {
        let (column, e): (u32, u32);
        let (x, y): (f32, f32);
        let pair: f16x2;
        let at: u64;
        let more: pred;
        mov.f32(inv, 0.0);
        shl.b32(column, lane, 1);
        label(each);
        mad.lo.u32(e, row, width, column);
        mad.wide.u32(at, e, 2, pointer);
        ld.global.nc.b32(pair, [at]);
        unpack(x, y, pair);
        fma.rn.f32(inv, x, x, inv);
        fma.rn.f32(inv, y, y, inv);
        add.u32(column, column, 64);
        setp.lt.u32(more, column, width);
        if more {
            bra(each);
        }
        finish_rms(inv, width);
    }

    /// From the lane's sum of squares to the row's inverse RMS.
    fn finish_rms(inv: f32, width: u32) {
        let count: f32;
        warp_sum(inv);
        cvt.rn.f32.u32(count, width);
        div.rn.f32(inv, inv, count);
        add.rn.f32(inv, inv, EPSILON);
        sqrt.rn.f32(inv, inv);
        rcp.rn.f32(inv, inv);
    }

    /// `inverse[row] = inv` from lane 0.
    fn store_inverse(inverse: u64, row: u32, lane: u32, inv: f32) {
        let lane_zero: pred;
        let at: u64;
        setp.eq.u32(lane_zero, lane, 0);
        mad.wide.u32(at, row, 4, inverse);
        if lane_zero {
            st.global.f32([at], inv);
        }
    }

    /// The two values of a pair, as f32.
    fn unpack(x: f32, y: f32, pair: f16x2) {
        let (low, high): (f16, f16);
        mov.b32((low, high), pair);
        cvt.f32.f16(x, low);
        cvt.f32.f16(y, high);
    }

    /// The sum over the warp, in every lane.
    fn warp_sum(x: f32) {
        let y: f32;
        for step in 0..5 {
            shfl.sync.bfly.b32(y, x, (1 << step) as u32, 31, 0xffffffff);
            add.rn.f32(x, x, y);
        }
    }

    /// The greatest over the warp, in every lane.
    fn warp_max(x: f32) {
        let y: f32;
        for step in 0..5 {
            shfl.sync.bfly.b32(y, x, (1 << step) as u32, 31, 0xffffffff);
            max.f32(x, x, y);
        }
    }
}

#[cfg(test)]
mod listing {
    /// Writes the module's PTX to `$PTX_OUT`, for `ptxas -v`.
    #[test]
    #[ignore]
    fn write_ptx() {
        let path = std::env::var("PTX_OUT").expect("PTX_OUT");
        std::fs::write(path, super::kernels::PTX).expect("written");
    }
}
