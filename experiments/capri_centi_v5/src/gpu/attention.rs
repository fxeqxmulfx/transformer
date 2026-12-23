//! The attention of heads of 16 channels on tensor cores: §4 of `model_v5.md`. A row at causal index `t` scores key
//! `u` as `c (q·k_u)`, `c = κ ln(t + e) / 4`, over the keys of the prefix it sees, the main stream's at the same visit
//! for a fork, and then its own sequence's up to itself.
//!
//! q, k and v are FP16, heads first: `[heads][sequences · stride][16]`, a sequence of `length` rows at `stride` rows, a
//! multiple of 16, and the rows past its length zero. The attention's output and its gradient are in rows, as the
//! products have them: `[sequences · length][heads · 16]`. Scores, the softmax and every sum are f32; the softmax runs
//! in base 2, `lse` keeping `log2 Σ 2^z` of `z = c (q·k) log2 e`.
//!
//! A warp takes 16 rows, or 16 keys, of one head, and a block four heads. An `mma` of 16 by 8 by 16 scores 8 keys
//! against 16 rows, and the scores, as the first operand of the next product, weigh 16 rows of values.
//!
//! A sequence `s` with a prefix is the fork of tile `first + s mod group` of example `s / group`: it reads the
//! example's rows of the main stream, from `(s / group) prefix_stride` on, of which it sees `size_row + 1 + first + s
//! mod group`. Its row `p` has `t = visible + p`; without a prefix `t = p`.
//!
//! The backward pass works out the scores again in three kernels, as `centi-v5` does: one per tile of queries for dq,
//! one per tile of a sequence's own keys for their dk and dv, and one per tile of prefix keys and group of forks.
//!
//! `unsafe fn`s: the warps' rows are numbers that kernite does not follow, and gradients are added by atomics.

#[kernite_macros::kernels]
pub mod kernels {
    /// Forks whose gradients of one tile of prefix keys a warp sums before it adds them.
    pub const FORKS: usize = 8;
    /// Tiles of 16 prefix keys a warp of `prefix_backward` takes.
    pub const KEY_TILES: usize = 2;

    /// The forward pass of the query tile `ctaid.x` of sequence `ctaid.y` of head `4 ctaid.z + tid.y`: the output in
    /// rows, and `log2 Σ 2^z` of each row, heads first.
    #[allow(clippy::too_many_arguments)]
    pub unsafe extern "ptx-kernel" fn forward(
        q: *const f16,
        k: *const f16,
        v: *const f16,
        prefix_keys: *const f16,
        prefix_values: *const f16,
        gain: *const f32,
        attended: *mut f16,
        lse: *mut f32,
        length: u32,
        stride: u32,
        rows: u32,
        prefix: u32,
        prefix_rows: u32,
        prefix_stride: u32,
        group: u32,
        first: u32,
        size_row: u32,
        width: u32,
    ) {
        let (g, quad, tile, sequence, head, visible, own, other): (u32, u32, u32, u32, u32, u32, u32, u32);
        place(
            g,
            quad,
            tile,
            sequence,
            head,
            visible,
            own,
            other,
            rows,
            stride,
            prefix,
            prefix_rows,
            prefix_stride,
            group,
            first,
            size_row,
        );
        let (p, scales, valid): ([u32; 2], [f32; 2], [pred; 2]);
        rows_of(p, valid, tile, g, length);
        scale_of(scales, gain, head, visible, p);
        let query: [f16x2; 4];
        load_a(query, q, own, p, quad);
        let (most, total, acc): ([f32; 2], [f32; 2], [f32; 8]);
        for r in 0..2 {
            mov.f32(most[r], -1.0e30);
            mov.f32(total[r], 0.0);
        }
        for i in 0..8 {
            mov.f32(acc[i], 0.0);
        }
        let (key, limit, keys_at): (u32, u32, u32);
        let more: pred;
        // The prefix, 16 keys at a time, those from `visible` on masked.
        setp.eq.u32(more, prefix, 0);
        if more {
            bra(own_keys);
        }
        mov.u32(key, 0);
        label(prefix_tile);
        add.u32(keys_at, other, key);
        forward_tile::<1>(
            query,
            prefix_keys,
            prefix_values,
            keys_at,
            key,
            visible,
            p,
            quad,
            g,
            scales,
            most,
            total,
            acc,
        );
        add.u32(key, key, 16);
        setp.lt.u32(more, key, visible);
        if more {
            bra(prefix_tile);
        }
        // The sequence's own keys up to the tile's, the last masked past each row.
        label(own_keys);
        mov.u32(key, 0);
        shl.b32(limit, tile, 4);
        label(own_tile);
        add.u32(keys_at, own, key);
        setp.ge.u32(more, key, limit);
        if more {
            bra(diagonal_tile);
        }
        forward_tile::<0>(query, k, v, keys_at, key, visible, p, quad, g, scales, most, total, acc);
        add.u32(key, key, 16);
        bra(own_tile);
        label(diagonal_tile);
        forward_tile::<2>(query, k, v, keys_at, key, visible, p, quad, g, scales, most, total, acc);
        // The output, `acc / Σ`, and `log2 Σ 2^z`.
        let (inverse, word): (f32, f32);
        let (e, column): (u32, u32);
        let first_lane: pred;
        let at: u64;
        mad.lo.u32(column, head, 16, quad);
        setp.eq.u32(first_lane, quad, 0);
        for r in 0..2 {
            quad_sum(total[r]);
            rcp.rn.f32(inverse, total[r]);
            mad.lo.u32(e, sequence, length, p[r]);
            mad.lo.u32(e, e, width, column);
            mad.wide.u32(at, e, 2, attended);
            for n in 0..2 {
                let pair: f16x2;
                let (x, y): (f32, f32);
                mul.rn.f32(x, acc[4 * n + 2 * r], inverse);
                mul.rn.f32(y, acc[4 * n + 2 * r + 1], inverse);
                cvt.rn.f16x2.f32(pair, y, x);
                if valid[r] {
                    st.global.b32([at + (16 * n) as u32], pair);
                }
            }
            lg2.approx.f32(word, total[r]);
            add.rn.f32(word, word, most[r]);
            let both: pred;
            and.pred(both, first_lane, valid[r]);
            add.u32(e, own, p[r]);
            mad.wide.u32(at, e, 4, lse);
            if both {
                st.global.f32([at], word);
            }
        }
    }

    /// The gradient of the queries of tile `ctaid.x` of sequence `ctaid.y`, head `4 ctaid.z + tid.y`, from that of the
    /// output in rows: dq, FP16 heads first; `dO·O` of each row, heads first, which `keys_backward` and `prefix_backward`
    /// take; and the gradient of κ, added.
    #[allow(clippy::too_many_arguments)]
    pub unsafe extern "ptx-kernel" fn queries_backward(
        q: *const f16,
        k: *const f16,
        v: *const f16,
        prefix_keys: *const f16,
        prefix_values: *const f16,
        gain: *const f32,
        attended: *const f16,
        attended_gradient: *const f16,
        lse: *const f32,
        query_gradient: *mut f16,
        diagonal: *mut f32,
        gain_gradient: *mut f32,
        length: u32,
        stride: u32,
        rows: u32,
        prefix: u32,
        prefix_rows: u32,
        prefix_stride: u32,
        group: u32,
        first: u32,
        size_row: u32,
        width: u32,
    ) {
        let (g, quad, tile, sequence, head, visible, own, other): (u32, u32, u32, u32, u32, u32, u32, u32);
        place(
            g,
            quad,
            tile,
            sequence,
            head,
            visible,
            own,
            other,
            rows,
            stride,
            prefix,
            prefix_rows,
            prefix_stride,
            group,
            first,
            size_row,
        );
        let (p, scales, valid): ([u32; 2], [f32; 2], [pred; 2]);
        rows_of(p, valid, tile, g, length);
        scale_of(scales, gain, head, visible, p);
        let (query, output, output_gradient): ([f16x2; 4], [f16x2; 4], [f16x2; 4]);
        load_a(query, q, own, p, quad);
        let base: u32;
        mul.lo.u32(base, sequence, length);
        load_rows_a(output, attended, base, p, valid, head, quad, width);
        load_rows_a(output_gradient, attended_gradient, base, p, valid, head, quad, width);
        // dO·O of each row, and log2 Σ 2^z: 0 for a row past the sequence, whose q and dO are 0.
        let (dots, sums, acc): ([f32; 2], [f32; 2], [f32; 8]);
        let at_e: u32;
        let at: u64;
        let first_lane: pred;
        setp.eq.u32(first_lane, quad, 0);
        for r in 0..2 {
            mov.f32(dots[r], 0.0);
            for h in 0..2 {
                half_dot(dots[r], output[2 * h + r], output_gradient[2 * h + r]);
            }
            quad_sum(dots[r]);
            mov.f32(sums[r], 0.0);
            add.u32(at_e, own, p[r]);
            mad.wide.u32(at, at_e, 4, lse);
            if valid[r] {
                ld.global.nc.f32(sums[r], [at]);
            }
            mad.wide.u32(at, at_e, 4, diagonal);
            let both: pred;
            and.pred(both, first_lane, valid[r]);
            if both {
                st.global.f32([at], dots[r]);
            }
        }
        for i in 0..8 {
            mov.f32(acc[i], 0.0);
        }
        // Σ dS (q·k) of each row, for κ.
        let kappa: [f32; 2];
        mov.f32(kappa[0], 0.0);
        mov.f32(kappa[1], 0.0);
        let (key, limit, keys_at): (u32, u32, u32);
        let more: pred;
        setp.eq.u32(more, prefix, 0);
        if more {
            bra(own_keys);
        }
        mov.u32(key, 0);
        label(prefix_tile);
        add.u32(keys_at, other, key);
        query_tile::<1>(
            query,
            output_gradient,
            prefix_keys,
            prefix_values,
            keys_at,
            key,
            visible,
            p,
            quad,
            g,
            scales,
            sums,
            dots,
            acc,
            kappa,
        );
        add.u32(key, key, 16);
        setp.lt.u32(more, key, visible);
        if more {
            bra(prefix_tile);
        }
        label(own_keys);
        mov.u32(key, 0);
        shl.b32(limit, tile, 4);
        label(own_tile);
        add.u32(keys_at, own, key);
        setp.ge.u32(more, key, limit);
        if more {
            bra(diagonal_tile);
        }
        query_tile::<0>(
            query,
            output_gradient,
            k,
            v,
            keys_at,
            key,
            visible,
            p,
            quad,
            g,
            scales,
            sums,
            dots,
            acc,
            kappa,
        );
        add.u32(key, key, 16);
        bra(own_tile);
        label(diagonal_tile);
        query_tile::<2>(
            query,
            output_gradient,
            k,
            v,
            keys_at,
            key,
            visible,
            p,
            quad,
            g,
            scales,
            sums,
            dots,
            acc,
            kappa,
        );
        // dq = c Σ dS k, with c = scale ln 2; κ's gradient Σ dS (q·k) ln(t + e) / 4.
        let (natural, lambda, total): (f32, f32, f32);
        mov.f32(total, 0.0);
        for r in 0..2 {
            mul.rn.f32(natural, scales[r], core::f32::consts::LN_2);
            add.u32(at_e, own, p[r]);
            mad.lo.u32(at_e, at_e, 16, quad);
            mad.wide.u32(at, at_e, 2, query_gradient);
            for n in 0..2 {
                let (x, y): (f32, f32);
                let pair: f16x2;
                mul.rn.f32(x, acc[4 * n + 2 * r], natural);
                mul.rn.f32(y, acc[4 * n + 2 * r + 1], natural);
                cvt.rn.f16x2.f32(pair, y, x);
                if valid[r] {
                    st.global.b32([at + (16 * n) as u32], pair);
                }
            }
            causal_lambda(lambda, visible, p[r]);
            fma.rn.f32(total, kappa[r], lambda, total);
        }
        warp_sum(total);
        let (lane, lane_zero): (u32, pred);
        mov.u32(lane, tid.x);
        setp.eq.u32(lane_zero, lane, 0);
        mad.wide.u32(at, head, 4, gain_gradient);
        if lane_zero {
            red.global.add.f32([at], total);
        }
    }

    /// The gradient of the sequence's own keys and values of tile `ctaid.x` of sequence `ctaid.y`, head `4 ctaid.z +
    /// tid.y`, FP16 heads first, plus the gradients at `extra_keys` and `extra_values` if `EXTRA` is 1: what the forks
    /// gave the main stream's keys and values.
    #[instances((0), (1))]
    #[allow(clippy::too_many_arguments)]
    pub unsafe extern "ptx-kernel" fn keys_backward<const EXTRA: usize>(
        q: *const f16,
        k: *const f16,
        v: *const f16,
        gain: *const f32,
        attended_gradient: *const f16,
        lse: *const f32,
        diagonal: *const f32,
        extra_keys: *const f32,
        extra_values: *const f32,
        key_gradient: *mut f16,
        value_gradient: *mut f16,
        length: u32,
        stride: u32,
        rows: u32,
        prefix: u32,
        group: u32,
        first: u32,
        size_row: u32,
        width: u32,
    ) {
        let (g, quad, tile, sequence, head, visible, own, other): (u32, u32, u32, u32, u32, u32, u32, u32);
        let zero: u32;
        mov.u32(zero, 0);
        place(
            g, quad, tile, sequence, head, visible, own, other, rows, stride, prefix, zero, zero, group, first,
            size_row,
        );
        let (keys, key_valid): ([u32; 2], [pred; 2]);
        rows_of(keys, key_valid, tile, g, length);
        let (key_fragment, value_fragment): ([f16x2; 4], [f16x2; 4]);
        load_a(key_fragment, k, own, keys, quad);
        load_a(value_fragment, v, own, keys, quad);
        let (key_acc, value_acc): ([f32; 8], [f32; 8]);
        for i in 0..8 {
            mov.f32(key_acc[i], 0.0);
            mov.f32(value_acc[i], 0.0);
        }
        let (key, start, base): (u32, u32, u32);
        shl.b32(key, tile, 4);
        mov.u32(start, key);
        mul.lo.u32(base, sequence, length);
        let more: pred;
        keys_tile::<2>(
            key_fragment,
            value_fragment,
            q,
            gain,
            attended_gradient,
            lse,
            diagonal,
            own,
            base,
            start,
            key,
            visible,
            length,
            head,
            width,
            g,
            quad,
            key_acc,
            value_acc,
        );
        add.u32(start, start, 16);
        label(each_tile);
        setp.ge.u32(more, start, length);
        if more {
            bra(tiles_done);
        }
        keys_tile::<0>(
            key_fragment,
            value_fragment,
            q,
            gain,
            attended_gradient,
            lse,
            diagonal,
            own,
            base,
            start,
            key,
            visible,
            length,
            head,
            width,
            g,
            quad,
            key_acc,
            value_acc,
        );
        add.u32(start, start, 16);
        bra(each_tile);
        label(tiles_done);
        let (e, row): (u32, u32);
        let at: u64;
        for r in 0..2 {
            add.u32(row, own, keys[r]);
            mad.lo.u32(e, row, 16, quad);
            for n in 0..2 {
                let (x, y, w, z): (f32, f32, f32, f32);
                mov.f32(x, key_acc[4 * n + 2 * r]);
                mov.f32(y, key_acc[4 * n + 2 * r + 1]);
                mov.f32(w, value_acc[4 * n + 2 * r]);
                mov.f32(z, value_acc[4 * n + 2 * r + 1]);
                if EXTRA == 1 {
                    let (a, b): (f32, f32);
                    mad.wide.u32(at, e, 4, extra_keys);
                    ld.global.nc.v2.f32((a, b), [at + (32 * n) as u32]);
                    add.rn.f32(x, x, a);
                    add.rn.f32(y, y, b);
                    mad.wide.u32(at, e, 4, extra_values);
                    ld.global.nc.v2.f32((a, b), [at + (32 * n) as u32]);
                    add.rn.f32(w, w, a);
                    add.rn.f32(z, z, b);
                }
                let (key_pair, value_pair): (f16x2, f16x2);
                cvt.rn.f16x2.f32(key_pair, y, x);
                cvt.rn.f16x2.f32(value_pair, z, w);
                mad.wide.u32(at, e, 2, key_gradient);
                if key_valid[r] {
                    st.global.b32([at + (16 * n) as u32], key_pair);
                }
                mad.wide.u32(at, e, 2, value_gradient);
                if key_valid[r] {
                    st.global.b32([at + (16 * n) as u32], value_pair);
                }
            }
        }
    }

    /// The gradient that forks `FORKS ctaid.y` to `FORKS ctaid.y + FORKS - 1` of `sequences`, of one example, give its
    /// prefix keys and values of the `KEY_TILES` tiles from `KEY_TILES ctaid.x`, head `4 ctaid.z + tid.y`, added at
    /// `prefix_key_gradient` and `prefix_value_gradient`, f32 heads first as the main stream's keys. A warp reads each
    /// tile of its forks' queries once for all its key tiles: L2 bounded the kernel when it read them once per tile.
    #[allow(clippy::too_many_arguments)]
    pub unsafe extern "ptx-kernel" fn prefix_backward(
        q: *const f16,
        prefix_keys: *const f16,
        prefix_values: *const f16,
        gain: *const f32,
        attended_gradient: *const f16,
        lse: *const f32,
        diagonal: *const f32,
        prefix_key_gradient: *mut f32,
        prefix_value_gradient: *mut f32,
        sequences: u32,
        length: u32,
        stride: u32,
        rows: u32,
        prefix_rows: u32,
        prefix_stride: u32,
        group: u32,
        first: u32,
        size_row: u32,
        width: u32,
    ) {
        let (lane, g, quad, head, example, fork, last, e): (u32, u32, u32, u32, u32, u32, u32, u32);
        mov.u32(lane, tid.x);
        shr.u32(g, lane, 2);
        and.b32(quad, lane, 3);
        shl.b32(quad, quad, 1);
        mov.u32(head, ctaid.z);
        mov.u32(e, tid.y);
        mad.lo.u32(head, head, 4, e);
        mov.u32(fork, ctaid.y);
        mul.lo.u32(fork, fork, FORKS as u32);
        add.u32(last, fork, FORKS as u32);
        min.u32(last, last, sequences);
        div.u32(example, fork, group);
        // The first key of the warp's tiles; the group's last fork sees the most, and none sees them if it does not.
        let (key, head_at, most): (u32, u32, u32);
        mov.u32(key, ctaid.x);
        mul.lo.u32(key, key, (16 * KEY_TILES) as u32);
        mul.lo.u32(head_at, head, prefix_rows);
        mad.lo.u32(head_at, example, prefix_stride, head_at);
        sub.u32(most, last, 1);
        rem.u32(most, most, group);
        add.u32(most, most, size_row);
        add.u32(most, most, first);
        let none: pred;
        setp.gt.u32(none, key, most);
        if none {
            ret();
        }
        // Each tile's keys and values, named apart as arrays are one deep; a tile past the prefix's rows reads the
        // last tile instead, whose keys no fork sees there, and adds nothing.
        let keys: [u32; KEY_TILES];
        let (key_fragment0, key_fragment1, key_fragment2, key_fragment3): (
            [f16x2; 4],
            [f16x2; 4],
            [f16x2; 4],
            [f16x2; 4],
        );
        let (value_fragment0, value_fragment1, value_fragment2, value_fragment3): (
            [f16x2; 4],
            [f16x2; 4],
            [f16x2; 4],
            [f16x2; 4],
        );
        let (key_acc0, key_acc1, key_acc2, key_acc3): ([f32; 8], [f32; 8], [f32; 8], [f32; 8]);
        let (value_acc0, value_acc1, value_acc2, value_acc3): ([f32; 8], [f32; 8], [f32; 8], [f32; 8]);
        let (keys_at, highest): (u32, u32);
        sub.u32(highest, prefix_stride, 16);
        for tile in 0..KEY_TILES {
            add.u32(keys[tile], key, (16 * tile) as u32);
            min.u32(keys_at, keys[tile], highest);
            add.u32(keys_at, keys_at, head_at);
            if tile == 0 {
                load_a_rows(key_fragment0, prefix_keys, keys_at, g, quad);
                load_a_rows(value_fragment0, prefix_values, keys_at, g, quad);
            }
            if tile == 1 {
                load_a_rows(key_fragment1, prefix_keys, keys_at, g, quad);
                load_a_rows(value_fragment1, prefix_values, keys_at, g, quad);
            }
            if tile == 2 {
                load_a_rows(key_fragment2, prefix_keys, keys_at, g, quad);
                load_a_rows(value_fragment2, prefix_values, keys_at, g, quad);
            }
            if tile == 3 {
                load_a_rows(key_fragment3, prefix_keys, keys_at, g, quad);
                load_a_rows(value_fragment3, prefix_values, keys_at, g, quad);
            }
        }
        for i in 0..8 {
            mov.f32(key_acc0[i], 0.0);
            mov.f32(key_acc1[i], 0.0);
            mov.f32(key_acc2[i], 0.0);
            mov.f32(key_acc3[i], 0.0);
            mov.f32(value_acc0[i], 0.0);
            mov.f32(value_acc1[i], 0.0);
            mov.f32(value_acc2[i], 0.0);
            mov.f32(value_acc3[i], 0.0);
        }
        let (query_across, gradient_across): ([f16x2; 4], [f16x2; 4]);
        let (query_down, gradient_down): ([f16x2; 4], [f16x2; 4]);
        let (scale, sums, dots): ([f32; 4], [f32; 4], [f32; 4]);
        let inside: [pred; 4];
        let (local, visible, own, base, start): (u32, u32, u32, u32, u32);
        let more: pred;
        label(each_fork);
        rem.u32(local, fork, group);
        add.u32(visible, size_row, 1);
        add.u32(visible, visible, first);
        add.u32(visible, visible, local);
        setp.ge.u32(more, key, visible);
        if more {
            bra(next_fork);
        }
        mul.lo.u32(own, head, rows);
        mad.lo.u32(own, fork, stride, own);
        mul.lo.u32(base, fork, length);
        mov.u32(start, 0);
        label(each_tile);
        load_queries(
            query_across,
            query_down,
            gradient_across,
            gradient_down,
            scale,
            sums,
            dots,
            inside,
            q,
            gain,
            attended_gradient,
            lse,
            diagonal,
            own,
            base,
            start,
            visible,
            length,
            head,
            width,
            g,
            quad,
        );
        keys_against::<1>(
            key_fragment0,
            value_fragment0,
            keys[0],
            visible,
            start,
            query_across,
            query_down,
            gradient_across,
            gradient_down,
            scale,
            sums,
            dots,
            inside,
            g,
            quad,
            key_acc0,
            value_acc0,
        );
        keys_against::<1>(
            key_fragment1,
            value_fragment1,
            keys[1],
            visible,
            start,
            query_across,
            query_down,
            gradient_across,
            gradient_down,
            scale,
            sums,
            dots,
            inside,
            g,
            quad,
            key_acc1,
            value_acc1,
        );
        if KEY_TILES > 2 {
            keys_against::<1>(
                key_fragment2,
                value_fragment2,
                keys[2],
                visible,
                start,
                query_across,
                query_down,
                gradient_across,
                gradient_down,
                scale,
                sums,
                dots,
                inside,
                g,
                quad,
                key_acc2,
                value_acc2,
            );
            keys_against::<1>(
                key_fragment3,
                value_fragment3,
                keys[3],
                visible,
                start,
                query_across,
                query_down,
                gradient_across,
                gradient_down,
                scale,
                sums,
                dots,
                inside,
                g,
                quad,
                key_acc3,
                value_acc3,
            );
        }
        add.u32(start, start, 16);
        setp.lt.u32(more, start, length);
        if more {
            bra(each_tile);
        }
        label(next_fork);
        add.u32(fork, fork, 1);
        setp.lt.u32(more, fork, last);
        if more {
            bra(each_fork);
        }
        add_prefix(
            key_acc0,
            value_acc0,
            keys[0],
            head_at,
            prefix_stride,
            g,
            quad,
            prefix_key_gradient,
            prefix_value_gradient,
        );
        add_prefix(
            key_acc1,
            value_acc1,
            keys[1],
            head_at,
            prefix_stride,
            g,
            quad,
            prefix_key_gradient,
            prefix_value_gradient,
        );
        if KEY_TILES > 2 {
            add_prefix(
                key_acc2,
                value_acc2,
                keys[2],
                head_at,
                prefix_stride,
                g,
                quad,
                prefix_key_gradient,
                prefix_value_gradient,
            );
            add_prefix(
                key_acc3,
                value_acc3,
                keys[3],
                head_at,
                prefix_stride,
                g,
                quad,
                prefix_key_gradient,
                prefix_value_gradient,
            );
        }
    }

    /// Adds a warp's sums of the gradients of the 16 prefix keys and values from `key`, at `head_at` heads first, if
    /// they are inside the prefix's rows.
    #[allow(clippy::too_many_arguments)]
    fn add_prefix(
        key_acc: [f32; 8],
        value_acc: [f32; 8],
        key: u32,
        head_at: u32,
        prefix_stride: u32,
        g: u32,
        quad: u32,
        prefix_key_gradient: u64,
        prefix_value_gradient: u64,
    ) {
        let (row, at_e): (u32, u32);
        let at: u64;
        let kept: pred;
        setp.lt.u32(kept, key, prefix_stride);
        for r in 0..2 {
            add.u32(row, head_at, key);
            add.u32(row, row, g);
            add.u32(row, row, (8 * r) as u32);
            mul.lo.u32(at_e, row, 16);
            add.u32(at_e, at_e, quad);
            for n in 0..2 {
                for j in 0..2 {
                    mad.wide.u32(at, at_e, 4, prefix_key_gradient);
                    if kept {
                        red.global.add.f32([at + (32 * n + 4 * j) as u32], key_acc[4 * n + 2 * r + j]);
                    }
                    mad.wide.u32(at, at_e, 4, prefix_value_gradient);
                    if kept {
                        red.global.add.f32([at + (32 * n + 4 * j) as u32], value_acc[4 * n + 2 * r + j]);
                    }
                }
            }
        }
    }

    /// Where the warp is: `g = lane / 4`, `quad = 2 (lane mod 4)`, its tile, sequence and head; how many prefix rows
    /// the sequence sees, and its first row in q and in the prefix, heads first.
    #[allow(clippy::too_many_arguments)]
    fn place(
        g: u32,
        quad: u32,
        tile: u32,
        sequence: u32,
        head: u32,
        visible: u32,
        own: u32,
        other: u32,
        rows: u32,
        stride: u32,
        prefix: u32,
        prefix_rows: u32,
        prefix_stride: u32,
        group: u32,
        first: u32,
        size_row: u32,
    ) {
        let (lane, local, example, e): (u32, u32, u32, u32);
        mov.u32(lane, tid.x);
        shr.u32(g, lane, 2);
        and.b32(quad, lane, 3);
        shl.b32(quad, quad, 1);
        mov.u32(tile, ctaid.x);
        mov.u32(sequence, ctaid.y);
        mov.u32(head, ctaid.z);
        mov.u32(e, tid.y);
        mad.lo.u32(head, head, 4, e);
        div.u32(example, sequence, group);
        rem.u32(local, sequence, group);
        add.u32(visible, size_row, 1);
        add.u32(visible, visible, first);
        add.u32(visible, visible, local);
        mul.lo.u32(visible, visible, prefix);
        mul.lo.u32(own, head, rows);
        mad.lo.u32(own, sequence, stride, own);
        mul.lo.u32(other, head, prefix_rows);
        mad.lo.u32(other, example, prefix_stride, other);
    }

    /// Rows `16 tile + g` and 8 after of a sequence, and whether each is inside it.
    fn rows_of(p: [u32; 2], valid: [pred; 2], tile: u32, g: u32, length: u32) {
        shl.b32(p[0], tile, 4);
        add.u32(p[0], p[0], g);
        add.u32(p[1], p[0], 8);
        for r in 0..2 {
            setp.lt.u32(valid[r], p[r], length);
        }
    }

    /// `κ ln(t + e) / 4 · log2 e` of rows `p`, `t = visible + p`: `c log2 e`, the scale of scores in base 2.
    fn scale_of(scales: [f32; 2], gain: u64, head: u32, visible: u32, p: [u32; 2]) {
        let kappa: f32;
        let at: u64;
        mad.wide.u32(at, head, 4, gain);
        ld.global.nc.f32(kappa, [at]);
        for r in 0..2 {
            causal_lambda(scales[r], visible, p[r]);
            mul.rn.f32(scales[r], scales[r], kappa);
            mul.rn.f32(scales[r], scales[r], core::f32::consts::LOG2_E);
        }
    }

    /// `ln(t + e) / 4` of `t = visible + p`.
    fn causal_lambda(lambda: f32, visible: u32, p: u32) {
        let sum: u32;
        add.u32(sum, visible, p);
        cvt.rn.f32.u32(lambda, sum);
        add.rn.f32(lambda, lambda, core::f32::consts::E);
        lg2.approx.f32(lambda, lambda);
        mul.rn.f32(lambda, lambda, core::f32::consts::LN_2 / 4.0);
    }

    /// The first operand of an `mma` from rows `start + p[r]` of a heads-first `[rows][16]` FP16 array:
    /// `fragment[2 h + r]` is row `p[r]`, values `quad + 8 h` and the next.
    fn load_a(fragment: [f16x2; 4], pointer: u64, start: u32, p: [u32; 2], quad: u32) {
        let e: u32;
        let at: u64;
        for h in 0..2 {
            for r in 0..2 {
                add.u32(e, start, p[r]);
                mad.lo.u32(e, e, 16, quad);
                add.u32(e, e, (8 * h) as u32);
                mad.wide.u32(at, e, 2, pointer);
                ld.global.nc.b32(fragment[2 * h + r], [at]);
            }
        }
    }

    /// `load_a` of rows `start + g` and `start + g + 8`.
    fn load_a_rows(fragment: [f16x2; 4], pointer: u64, start: u32, g: u32, quad: u32) {
        let p: [u32; 2];
        mov.u32(p[0], g);
        add.u32(p[1], g, 8);
        load_a(fragment, pointer, start, p, quad);
    }

    /// The first operand of an `mma` from the rows layout `[rows][width]`: rows `base + p[r]`, values `16 head + quad +
    /// 8 h` and the next, zero for a row past the sequence.
    #[allow(clippy::too_many_arguments)]
    fn load_rows_a(
        fragment: [f16x2; 4],
        pointer: u64,
        base: u32,
        p: [u32; 2],
        valid: [pred; 2],
        head: u32,
        quad: u32,
        width: u32,
    ) {
        let e: u32;
        let at: u64;
        for h in 0..2 {
            for r in 0..2 {
                add.u32(e, base, p[r]);
                mul.lo.u32(e, e, width);
                mad.lo.u32(e, head, 16, e);
                add.u32(e, e, quad);
                add.u32(e, e, (8 * h) as u32);
                mad.wide.u32(at, e, 2, pointer);
                mov.b32(fragment[2 * h + r], 0);
                if valid[r] {
                    ld.global.nc.b32(fragment[2 * h + r], [at]);
                }
            }
        }
    }

    /// The second operand of an `mma` against 16 rows from `start` of a heads-first `[rows][16]` FP16 array, the rows
    /// across: `fragment[2 n + h]` is row `start + 8 n + g`, values `quad + 8 h` and the next.
    fn load_b_across(fragment: [f16x2; 4], pointer: u64, start: u32, g: u32, quad: u32) {
        let e: u32;
        let at: u64;
        for n in 0..2 {
            for h in 0..2 {
                add.u32(e, start, g);
                add.u32(e, e, (8 * n) as u32);
                mad.lo.u32(e, e, 16, quad);
                add.u32(e, e, (8 * h) as u32);
                mad.wide.u32(at, e, 2, pointer);
                ld.global.nc.b32(fragment[2 * n + h], [at]);
            }
        }
    }

    /// The second operand of an `mma` that sums over 16 rows from `start` of a heads-first `[rows][16]` FP16 array:
    /// `fragment[2 n + h]` is value `8 n + g` of rows `start + quad + 8 h` and the next.
    fn load_b_down(fragment: [f16x2; 4], pointer: u64, start: u32, g: u32, quad: u32) {
        let (e, f): (u32, u32);
        let at: u64;
        let (low, high): (f16, f16);
        for n in 0..2 {
            for h in 0..2 {
                add.u32(e, start, quad);
                add.u32(e, e, (8 * h) as u32);
                mad.lo.u32(f, e, 16, g);
                add.u32(f, f, (8 * n) as u32);
                mad.wide.u32(at, f, 2, pointer);
                ld.global.nc.b16(low, [at]);
                ld.global.nc.b16(high, [at + 32]);
                mov.b32(fragment[2 * n + h], (low, high));
            }
        }
    }

    /// `load_b_across` of the rows layout: row `base + start + 8 n + g`, values `16 head + quad + 8 h` and the next,
    /// zero past `length`.
    #[allow(clippy::too_many_arguments)]
    fn load_rows_b_across(
        fragment: [f16x2; 4],
        pointer: u64,
        base: u32,
        start: u32,
        length: u32,
        head: u32,
        g: u32,
        quad: u32,
        width: u32,
    ) {
        let (e, p): (u32, u32);
        let at: u64;
        let inside: pred;
        for n in 0..2 {
            add.u32(p, start, g);
            add.u32(p, p, (8 * n) as u32);
            setp.lt.u32(inside, p, length);
            add.u32(e, base, p);
            mul.lo.u32(e, e, width);
            mad.lo.u32(e, head, 16, e);
            add.u32(e, e, quad);
            mad.wide.u32(at, e, 2, pointer);
            for h in 0..2 {
                mov.b32(fragment[2 * n + h], 0);
                if inside {
                    ld.global.nc.b32(fragment[2 * n + h], [at + (16 * h) as u32]);
                }
            }
        }
    }

    /// `load_b_down` of the rows layout: value `16 head + 8 n + g` of rows `base + start + quad + 8 h` and the next,
    /// zero past `length`.
    #[allow(clippy::too_many_arguments)]
    fn load_rows_b_down(
        fragment: [f16x2; 4],
        pointer: u64,
        base: u32,
        start: u32,
        length: u32,
        head: u32,
        g: u32,
        quad: u32,
        width: u32,
    ) {
        let (e, p): (u32, u32);
        let at: u64;
        let inside: pred;
        let (low, high): (f16, f16);
        for n in 0..2 {
            for h in 0..2 {
                add.u32(p, start, quad);
                add.u32(p, p, (8 * h) as u32);
                add.u32(e, base, p);
                mul.lo.u32(e, e, width);
                mad.lo.u32(e, head, 16, e);
                add.u32(e, e, g);
                add.u32(e, e, (8 * n) as u32);
                mad.wide.u32(at, e, 2, pointer);
                mov.b16(low, 0);
                mov.b16(high, 0);
                setp.lt.u32(inside, p, length);
                if inside {
                    ld.global.nc.b16(low, [at]);
                }
                add.u32(p, p, 1);
                setp.lt.u32(inside, p, length);
                add.u32(e, e, width);
                mad.wide.u32(at, e, 2, pointer);
                if inside {
                    ld.global.nc.b16(high, [at]);
                }
                mov.b32(fragment[2 * n + h], (low, high));
            }
        }
    }

    /// `sum += a·b` of two pairs.
    fn half_dot(sum: f32, a: f16x2, b: f16x2) {
        let (a0, a1, b0, b1): (f16, f16, f16, f16);
        let (x, y): (f32, f32);
        mov.b32((a0, a1), a);
        mov.b32((b0, b1), b);
        cvt.f32.f16(x, a0);
        cvt.f32.f16(y, b0);
        fma.rn.f32(sum, x, y, sum);
        cvt.f32.f16(x, a1);
        cvt.f32.f16(y, b1);
        fma.rn.f32(sum, x, y, sum);
    }

    /// The sum over the four lanes of a row's quad.
    fn quad_sum(x: f32) {
        let y: f32;
        shfl.sync.bfly.b32(y, x, 1, 31, 0xffffffff);
        add.rn.f32(x, x, y);
        shfl.sync.bfly.b32(y, x, 2, 31, 0xffffffff);
        add.rn.f32(x, x, y);
    }

    /// The sum over the warp.
    fn warp_sum(x: f32) {
        let y: f32;
        for step in 0..5 {
            shfl.sync.bfly.b32(y, x, (1 << step) as u32, 31, 0xffffffff);
            add.rn.f32(x, x, y);
        }
    }

    /// The greatest over the four lanes of a row's quad.
    fn quad_max(x: f32) {
        let y: f32;
        shfl.sync.bfly.b32(y, x, 1, 31, 0xffffffff);
        max.f32(x, x, y);
        shfl.sync.bfly.b32(y, x, 2, 31, 0xffffffff);
        max.f32(x, x, y);
    }

    /// `z[4 n + 2 r + j]`, of row `g + 8 r` and column `8 n + quad + j`, of `a b`, 16 rows by 16 columns.
    fn product(z: [f32; 8], a: [f16x2; 4], b: [f16x2; 4]) {
        for n in 0..2 {
            for i in 0..4 {
                mov.f32(z[4 * n + i], 0.0);
            }
            mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32(
                (z[4 * n], z[4 * n + 1], z[4 * n + 2], z[4 * n + 3]),
                (a[0], a[1], a[2], a[3]),
                (b[2 * n], b[2 * n + 1]),
                (z[4 * n], z[4 * n + 1], z[4 * n + 2], z[4 * n + 3]),
            );
        }
    }

    /// `acc += a b` of `a` as the C layout of `product` gives it, rounded to FP16, by `b`.
    fn accumulate(acc: [f32; 8], z: [f32; 8], b: [f16x2; 4]) {
        let a: [f16x2; 4];
        for n in 0..2 {
            for r in 0..2 {
                cvt.rn.f16x2.f32(a[2 * n + r], z[4 * n + 2 * r + 1], z[4 * n + 2 * r]);
            }
        }
        for n in 0..2 {
            mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32(
                (acc[4 * n], acc[4 * n + 1], acc[4 * n + 2], acc[4 * n + 3]),
                (a[0], a[1], a[2], a[3]),
                (b[2 * n], b[2 * n + 1]),
                (acc[4 * n], acc[4 * n + 1], acc[4 * n + 2], acc[4 * n + 3]),
            );
        }
    }

    /// Masks the scores of rows `p` against keys `key + 8 n + quad + j` to −∞: `MASK` 1, keys from `limit` on; 2, keys
    /// past each row.
    fn mask_rows<const MASK: usize>(z: [f32; 8], key: u32, limit: u32, p: [u32; 2], quad: u32) {
        let u: u32;
        let past: pred;
        for n in 0..2 {
            for r in 0..2 {
                for j in 0..2 {
                    add.u32(u, key, quad);
                    add.u32(u, u, (8 * n + j) as u32);
                    if MASK == 1 {
                        setp.ge.u32(past, u, limit);
                    } else {
                        setp.gt.u32(past, u, p[r]);
                    }
                    if past {
                        mov.f32(z[4 * n + 2 * r + j], f32::NEG_INFINITY);
                    }
                }
            }
        }
    }

    /// One tile of 16 keys of the forward pass, from row `keys_at` of `keys` and `values` on: `MASK` 0 for none, 1 for
    /// a prefix of `visible` keys, 2 for the diagonal tile.
    #[allow(clippy::too_many_arguments)]
    fn forward_tile<const MASK: usize>(
        query: [f16x2; 4],
        keys: u64,
        values: u64,
        keys_at: u32,
        key: u32,
        visible: u32,
        p: [u32; 2],
        quad: u32,
        g: u32,
        scales: [f32; 2],
        most: [f32; 2],
        total: [f32; 2],
        acc: [f32; 8],
    ) {
        let (key_fragment, value_fragment): ([f16x2; 4], [f16x2; 4]);
        let z: [f32; 8];
        load_b_across(key_fragment, keys, keys_at, g, quad);
        load_b_down(value_fragment, values, keys_at, g, quad);
        product(z, query, key_fragment);
        for n in 0..2 {
            for r in 0..2 {
                for j in 0..2 {
                    mul.rn.f32(z[4 * n + 2 * r + j], z[4 * n + 2 * r + j], scales[r]);
                }
            }
        }
        if MASK != 0 {
            mask_rows::<MASK>(z, key, visible, p, quad);
        }
        let (top, factor): (f32, f32);
        for r in 0..2 {
            max.f32(top, z[2 * r], z[2 * r + 1]);
            max.f32(top, top, z[4 + 2 * r]);
            max.f32(top, top, z[4 + 2 * r + 1]);
            quad_max(top);
            max.f32(top, top, most[r]);
            sub.rn.f32(factor, most[r], top);
            ex2.approx.ftz.f32(factor, factor);
            mov.f32(most[r], top);
            mul.rn.f32(total[r], total[r], factor);
            for n in 0..2 {
                mul.rn.f32(acc[4 * n + 2 * r], acc[4 * n + 2 * r], factor);
                mul.rn.f32(acc[4 * n + 2 * r + 1], acc[4 * n + 2 * r + 1], factor);
                for j in 0..2 {
                    sub.rn.f32(z[4 * n + 2 * r + j], z[4 * n + 2 * r + j], top);
                    ex2.approx.ftz.f32(z[4 * n + 2 * r + j], z[4 * n + 2 * r + j]);
                    add.rn.f32(total[r], total[r], z[4 * n + 2 * r + j]);
                }
            }
        }
        accumulate(acc, z, value_fragment);
    }

    /// One tile of 16 keys of the queries' backward pass: `acc += dS k`, `kappa += Σ dS (q·k)` of each row, with `dS =
    /// P (dO·v − dO·O)`.
    #[allow(clippy::too_many_arguments)]
    fn query_tile<const MASK: usize>(
        query: [f16x2; 4],
        output_gradient: [f16x2; 4],
        keys: u64,
        values: u64,
        keys_at: u32,
        key: u32,
        visible: u32,
        p: [u32; 2],
        quad: u32,
        g: u32,
        scales: [f32; 2],
        sums: [f32; 2],
        dots: [f32; 2],
        acc: [f32; 8],
        kappa: [f32; 2],
    ) {
        let (key_across, value_across, key_down): ([f16x2; 4], [f16x2; 4], [f16x2; 4]);
        let (raw, z, back): ([f32; 8], [f32; 8], [f32; 8]);
        load_b_across(key_across, keys, keys_at, g, quad);
        load_b_across(value_across, values, keys_at, g, quad);
        load_b_down(key_down, keys, keys_at, g, quad);
        product(raw, query, key_across);
        product(back, output_gradient, value_across);
        for n in 0..2 {
            for r in 0..2 {
                for j in 0..2 {
                    mul.rn.f32(z[4 * n + 2 * r + j], raw[4 * n + 2 * r + j], scales[r]);
                }
            }
        }
        if MASK != 0 {
            mask_rows::<MASK>(z, key, visible, p, quad);
        }
        for n in 0..2 {
            for r in 0..2 {
                for j in 0..2 {
                    // P, then dS = P (dP − D), kept in z.
                    sub.rn.f32(z[4 * n + 2 * r + j], z[4 * n + 2 * r + j], sums[r]);
                    ex2.approx.ftz.f32(z[4 * n + 2 * r + j], z[4 * n + 2 * r + j]);
                    sub.rn.f32(back[4 * n + 2 * r + j], back[4 * n + 2 * r + j], dots[r]);
                    mul.rn.f32(z[4 * n + 2 * r + j], z[4 * n + 2 * r + j], back[4 * n + 2 * r + j]);
                    fma.rn.f32(kappa[r], z[4 * n + 2 * r + j], raw[4 * n + 2 * r + j], kappa[r]);
                }
            }
        }
        accumulate(acc, z, key_down);
    }

    /// One tile of 16 queries from row `start` of a sequence, at `own` heads first and `base` in rows, against the
    /// warp's 16 keys from `key`: `key_acc += c dSᵀ q`, `value_acc += Pᵀ dO`. `MASK` 1 masks keys from `visible` on, 2
    /// keys past each query; queries past `length` are masked always.
    #[allow(clippy::too_many_arguments)]
    fn keys_tile<const MASK: usize>(
        key_fragment: [f16x2; 4],
        value_fragment: [f16x2; 4],
        q: u64,
        gain: u64,
        attended_gradient: u64,
        lse: u64,
        diagonal: u64,
        own: u32,
        base: u32,
        start: u32,
        key: u32,
        visible: u32,
        length: u32,
        head: u32,
        width: u32,
        g: u32,
        quad: u32,
        key_acc: [f32; 8],
        value_acc: [f32; 8],
    ) {
        let (query_across, gradient_across): ([f16x2; 4], [f16x2; 4]);
        let (query_down, gradient_down): ([f16x2; 4], [f16x2; 4]);
        let (scale, sums, dots): ([f32; 4], [f32; 4], [f32; 4]);
        let inside: [pred; 4];
        load_queries(
            query_across,
            query_down,
            gradient_across,
            gradient_down,
            scale,
            sums,
            dots,
            inside,
            q,
            gain,
            attended_gradient,
            lse,
            diagonal,
            own,
            base,
            start,
            visible,
            length,
            head,
            width,
            g,
            quad,
        );
        keys_against::<MASK>(
            key_fragment,
            value_fragment,
            key,
            visible,
            start,
            query_across,
            query_down,
            gradient_across,
            gradient_down,
            scale,
            sums,
            dots,
            inside,
            g,
            quad,
            key_acc,
            value_acc,
        );
    }

    /// What `keys_against` reads of a tile of 16 queries from row `start` of a sequence, at `own` heads first and
    /// `base` in rows: q and dO as the second operand across and down, and each column's query's scale c, log2 Σ 2^z,
    /// dO·O and whether it is inside the sequence.
    #[allow(clippy::too_many_arguments)]
    fn load_queries(
        query_across: [f16x2; 4],
        query_down: [f16x2; 4],
        gradient_across: [f16x2; 4],
        gradient_down: [f16x2; 4],
        scale: [f32; 4],
        sums: [f32; 4],
        dots: [f32; 4],
        inside: [pred; 4],
        q: u64,
        gain: u64,
        attended_gradient: u64,
        lse: u64,
        diagonal: u64,
        own: u32,
        base: u32,
        start: u32,
        visible: u32,
        length: u32,
        head: u32,
        width: u32,
        g: u32,
        quad: u32,
    ) {
        let at_q: u32;
        add.u32(at_q, own, start);
        load_b_across(query_across, q, at_q, g, quad);
        load_b_down(query_down, q, at_q, g, quad);
        load_rows_b_across(gradient_across, attended_gradient, base, start, length, head, g, quad, width);
        load_rows_b_down(gradient_down, attended_gradient, base, start, length, head, g, quad, width);
        let (column, e): (u32, u32);
        let kappa: f32;
        let at: u64;
        mad.wide.u32(at, head, 4, gain);
        ld.global.nc.f32(kappa, [at]);
        for n in 0..2 {
            for j in 0..2 {
                add.u32(column, start, quad);
                add.u32(column, column, (8 * n + j) as u32);
                setp.lt.u32(inside[2 * n + j], column, length);
                causal_lambda(scale[2 * n + j], visible, column);
                mul.rn.f32(scale[2 * n + j], scale[2 * n + j], kappa);
                add.u32(e, own, column);
                mov.f32(sums[2 * n + j], 0.0);
                mov.f32(dots[2 * n + j], 0.0);
                mad.wide.u32(at, e, 4, lse);
                if inside[2 * n + j] {
                    ld.global.nc.f32(sums[2 * n + j], [at]);
                }
                mad.wide.u32(at, e, 4, diagonal);
                if inside[2 * n + j] {
                    ld.global.nc.f32(dots[2 * n + j], [at]);
                }
            }
        }
    }

    /// The tile of queries that `load_queries` read against the warp's 16 keys from `key`: `key_acc += c dSᵀ q`,
    /// `value_acc += Pᵀ dO`, with the masks of `keys_tile`.
    #[allow(clippy::too_many_arguments)]
    fn keys_against<const MASK: usize>(
        key_fragment: [f16x2; 4],
        value_fragment: [f16x2; 4],
        key: u32,
        visible: u32,
        start: u32,
        query_across: [f16x2; 4],
        query_down: [f16x2; 4],
        gradient_across: [f16x2; 4],
        gradient_down: [f16x2; 4],
        scale: [f32; 4],
        sums: [f32; 4],
        dots: [f32; 4],
        inside: [pred; 4],
        g: u32,
        quad: u32,
        key_acc: [f32; 8],
        value_acc: [f32; 8],
    ) {
        let (raw, back): ([f32; 8], [f32; 8]);
        product(raw, key_fragment, query_across);
        product(back, value_fragment, gradient_across);
        // zᵀ = c log2 e (k·q), Pᵀ masked to 0, and c dSᵀ = c Pᵀ (dPᵀ − D).
        let (z, weighted): ([f32; 8], [f32; 8]);
        let (u, query_index): (u32, u32);
        let (masked, beyond): (pred, pred);
        for n in 0..2 {
            for r in 0..2 {
                for j in 0..2 {
                    mul.rn.f32(z[4 * n + 2 * r + j], raw[4 * n + 2 * r + j], scale[2 * n + j]);
                    mul.rn.f32(z[4 * n + 2 * r + j], z[4 * n + 2 * r + j], core::f32::consts::LOG2_E);
                    sub.rn.f32(z[4 * n + 2 * r + j], z[4 * n + 2 * r + j], sums[2 * n + j]);
                    ex2.approx.ftz.f32(z[4 * n + 2 * r + j], z[4 * n + 2 * r + j]);
                    add.u32(u, key, g);
                    add.u32(u, u, (8 * r) as u32);
                    add.u32(query_index, start, quad);
                    add.u32(query_index, query_index, (8 * n + j) as u32);
                    not.pred(masked, inside[2 * n + j]);
                    if MASK == 1 {
                        setp.ge.u32(beyond, u, visible);
                        or.pred(masked, masked, beyond);
                    }
                    if MASK == 2 {
                        setp.gt.u32(beyond, u, query_index);
                        or.pred(masked, masked, beyond);
                    }
                    if masked {
                        mov.f32(z[4 * n + 2 * r + j], 0.0);
                    }
                    sub.rn.f32(back[4 * n + 2 * r + j], back[4 * n + 2 * r + j], dots[2 * n + j]);
                    mul.rn.f32(weighted[4 * n + 2 * r + j], z[4 * n + 2 * r + j], back[4 * n + 2 * r + j]);
                    mul.rn.f32(weighted[4 * n + 2 * r + j], weighted[4 * n + 2 * r + j], scale[2 * n + j]);
                }
            }
        }
        accumulate(value_acc, z, gradient_down);
        accumulate(key_acc, weighted, query_down);
    }
}

#[cfg(test)]
mod tests {
    use super::kernels::{FORKS, KEY_TILES, Kernels};
    use crate::random::{MersenneTwister, Normal};
    use kernite_cuda::{Cuda, Error, Grid, Ptr, f16};

    const HEADS: usize = 4;
    const WIDTH: usize = 16 * HEADS;

    /// Sequences of `length` rows at `stride`, heads first, and what they read first.
    struct Shape {
        sequences: usize,
        length: usize,
        stride: usize,
        /// Rows the sequence sees of the prefix, by sequence: none without one.
        visible: Vec<usize>,
        prefix_stride: usize,
        group: usize,
        first: usize,
        size_row: usize,
    }

    fn halves(count: usize, deviation: f32, generator: &mut MersenneTwister) -> Vec<f16> {
        let mut normal = Normal::new(deviation);
        (0..count).map(|_| f16::from_f32(normal.draw(generator))).collect()
    }

    /// Zero rows past each sequence's length.
    fn clear_padding(values: &mut [f16], heads: usize, sequences: usize, length: usize, stride: usize) {
        for head in 0..heads {
            for sequence in 0..sequences {
                for row in length..stride {
                    let at = ((head * sequences + sequence) * stride + row) * 16;
                    values[at..at + 16].fill(f16::from_f32(0.0));
                }
            }
        }
    }

    fn relative(got: &[f64], want: &[f64]) -> f64 {
        let error: f64 = got.iter().zip(want).map(|(a, b)| (a - b).powi(2)).sum::<f64>().sqrt();
        let norm: f64 = want.iter().map(|b| b * b).sum::<f64>().sqrt();
        error / norm.max(1e-30)
    }

    /// The attention in f64 of the same FP16 inputs: the output in rows, and from `output_gradient` the gradients of
    /// q, k, v heads first, of κ and of the prefix's keys and values.
    #[allow(clippy::type_complexity)]
    fn reference(
        shape: &Shape,
        q: &[f16],
        k: &[f16],
        v: &[f16],
        prefix_keys: &[f16],
        prefix_values: &[f16],
        gain: &[f32],
        output_gradient: &[f16],
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let value = |values: &[f16], index: usize| f64::from(values[index].to_f32());
        let (sequences, length, stride) = (shape.sequences, shape.length, shape.stride);
        let rows = sequences * stride;
        let prefix_rows = shape.prefix_stride * sequences.div_ceil(shape.group.max(1));
        let mut output = vec![0.0; sequences * length * WIDTH];
        let mut dq = vec![0.0; HEADS * rows * 16];
        let mut dk = vec![0.0; HEADS * rows * 16];
        let mut dv = vec![0.0; HEADS * rows * 16];
        let mut dgain = vec![0.0; HEADS];
        let mut dpk = vec![0.0; prefix_keys.len()];
        let mut dpv = vec![0.0; prefix_values.len()];
        for head in 0..HEADS {
            for sequence in 0..sequences {
                let visible = shape.visible[sequence];
                let example = sequence / shape.group.max(1);
                let own = head * rows + sequence * stride;
                let other = head * prefix_rows + example * shape.prefix_stride;
                // A key `index` below `visible` is the prefix's, else the sequence's own.
                let key_at =
                    |index: usize| if index < visible { (true, other + index) } else { (false, own + index - visible) };
                for row in 0..length {
                    let t = (visible + row) as f64;
                    let lambda = (t + std::f64::consts::E).ln() / 4.0;
                    let scale = f64::from(gain[head]) * lambda;
                    let count = visible + row + 1;
                    let query: Vec<f64> = (0..16).map(|c| value(q, (own + row) * 16 + c)).collect();
                    let read = |index: usize, of_keys: bool| -> Vec<f64> {
                        let (prefixed, at) = key_at(index);
                        let source = match (prefixed, of_keys) {
                            (true, true) => prefix_keys,
                            (true, false) => prefix_values,
                            (false, true) => k,
                            (false, false) => v,
                        };
                        (0..16).map(|c| value(source, at * 16 + c)).collect()
                    };
                    let dots: Vec<f64> = (0..count)
                        .map(|index| read(index, true).iter().zip(&query).map(|(a, b)| a * b).sum())
                        .collect();
                    let most = dots.iter().map(|dot| scale * dot).fold(f64::NEG_INFINITY, f64::max);
                    let weights: Vec<f64> = dots.iter().map(|dot| (scale * dot - most).exp()).collect();
                    let total: f64 = weights.iter().sum();
                    let weights: Vec<f64> = weights.iter().map(|w| w / total).collect();
                    let mut out = [0.0; 16];
                    for (index, weight) in weights.iter().enumerate() {
                        for (c, x) in read(index, false).iter().enumerate() {
                            out[c] += weight * x;
                        }
                    }
                    let at_row = (sequence * length + row) * WIDTH + head * 16;
                    output[at_row..at_row + 16].copy_from_slice(&out);
                    let gradient: Vec<f64> = (0..16).map(|c| value(output_gradient, at_row + c)).collect();
                    let diagonal: f64 = gradient.iter().zip(&out).map(|(a, b)| a * b).sum();
                    for (index, weight) in weights.iter().enumerate() {
                        let values_row = read(index, false);
                        let keys_row = read(index, true);
                        let back: f64 = gradient.iter().zip(&values_row).map(|(a, b)| a * b).sum();
                        let score = weight * (back - diagonal);
                        dgain[head] += score * dots[index] * lambda;
                        let (prefixed, at) = key_at(index);
                        let (key_target, value_target) =
                            if prefixed { (&mut dpk, &mut dpv) } else { (&mut dk, &mut dv) };
                        for c in 0..16 {
                            dq[(own + row) * 16 + c] += score * scale * keys_row[c];
                            key_target[at * 16 + c] += score * scale * query[c];
                            value_target[at * 16 + c] += weight * gradient[c];
                        }
                    }
                }
            }
        }
        (output, dq, dk, dv, dgain, dpk, dpv)
    }

    fn check(shape: Shape, seed: u32) -> Result<(), Error> {
        let cuda = Cuda::new()?;
        let kernels = Kernels::load(&cuda)?;
        let mut generator = MersenneTwister::new(seed);
        let (sequences, length, stride) = (shape.sequences, shape.length, shape.stride);
        let rows = sequences * stride;
        let has_prefix = shape.visible.iter().any(|&visible| visible > 0);
        let examples = sequences.div_ceil(shape.group.max(1));
        let prefix_rows = shape.prefix_stride * examples;
        let mut q = halves(HEADS * rows * 16, 1.0, &mut generator);
        let mut k = halves(HEADS * rows * 16, 1.0, &mut generator);
        let mut v = halves(HEADS * rows * 16, 1.0, &mut generator);
        for values in [&mut q, &mut k, &mut v] {
            clear_padding(values, HEADS, sequences, length, stride);
        }
        let prefix_keys = halves(HEADS * prefix_rows.max(16) * 16, 1.0, &mut generator);
        let prefix_values = halves(HEADS * prefix_rows.max(16) * 16, 1.0, &mut generator);
        let gain: Vec<f32> = (0..HEADS).map(|head| 0.5 + 0.4 * head as f32).collect();
        let output_gradient = halves(sequences * length * WIDTH, 0.5, &mut generator);
        let (want_output, want_dq, want_dk, want_dv, want_dgain, want_dpk, want_dpv) =
            reference(&shape, &q, &k, &v, &prefix_keys, &prefix_values, &gain, &output_gradient);

        let (q_buffer, k_buffer, v_buffer) = (cuda.upload(&q)?, cuda.upload(&k)?, cuda.upload(&v)?);
        let (pk_buffer, pv_buffer) = (cuda.upload(&prefix_keys)?, cuda.upload(&prefix_values)?);
        let gain_buffer = cuda.upload(&gain)?;
        let gradient_buffer = cuda.upload(&output_gradient)?;
        let attended = cuda.alloc::<f16>(sequences * length * WIDTH)?;
        let lse = cuda.alloc::<f32>(HEADS * rows)?;
        let dq = cuda.alloc::<f16>(HEADS * rows * 16)?;
        let dk = cuda.alloc::<f16>(HEADS * rows * 16)?;
        let dv = cuda.alloc::<f16>(HEADS * rows * 16)?;
        let diagonal = cuda.alloc::<f32>(HEADS * rows)?;
        let dgain = cuda.alloc::<f32>(HEADS)?;
        let dpk = cuda.alloc::<f32>(prefix_keys.len())?;
        let dpv = cuda.alloc::<f32>(prefix_values.len())?;
        let tiles = length.div_ceil(16);
        let grid = Grid::of([tiles, sequences, HEADS / 4], [32, 4, 1]);
        let prefix = u32::from(has_prefix);
        let as32 = |value: usize| value as u32;
        unsafe {
            kernels.forward(
                grid,
                q_buffer.ptr(),
                k_buffer.ptr(),
                v_buffer.ptr(),
                pk_buffer.ptr(),
                pv_buffer.ptr(),
                gain_buffer.ptr(),
                attended.ptr(),
                lse.ptr(),
                as32(length),
                as32(stride),
                as32(rows),
                prefix,
                as32(prefix_rows),
                as32(shape.prefix_stride),
                as32(shape.group),
                as32(shape.first),
                as32(shape.size_row),
                as32(WIDTH),
            )?;
            kernels.queries_backward(
                grid,
                q_buffer.ptr(),
                k_buffer.ptr(),
                v_buffer.ptr(),
                pk_buffer.ptr(),
                pv_buffer.ptr(),
                gain_buffer.ptr(),
                attended.ptr(),
                gradient_buffer.ptr(),
                lse.ptr(),
                dq.ptr(),
                diagonal.ptr(),
                dgain.ptr(),
                as32(length),
                as32(stride),
                as32(rows),
                prefix,
                as32(prefix_rows),
                as32(shape.prefix_stride),
                as32(shape.group),
                as32(shape.first),
                as32(shape.size_row),
                as32(WIDTH),
            )?;
            kernels.keys_backward::<0>(
                grid,
                q_buffer.ptr(),
                k_buffer.ptr(),
                v_buffer.ptr(),
                gain_buffer.ptr(),
                gradient_buffer.ptr(),
                lse.ptr(),
                diagonal.ptr(),
                Ptr::new(0),
                Ptr::new(0),
                dk.ptr(),
                dv.ptr(),
                as32(length),
                as32(stride),
                as32(rows),
                prefix,
                as32(shape.group),
                as32(shape.first),
                as32(shape.size_row),
                as32(WIDTH),
            )?;
            if has_prefix {
                let prefix_grid = Grid::of(
                    [shape.prefix_stride.div_ceil(16 * KEY_TILES), sequences.div_ceil(FORKS), HEADS / 4],
                    [32, 4, 1],
                );
                kernels.prefix_backward(
                    prefix_grid,
                    q_buffer.ptr(),
                    pk_buffer.ptr(),
                    pv_buffer.ptr(),
                    gain_buffer.ptr(),
                    gradient_buffer.ptr(),
                    lse.ptr(),
                    diagonal.ptr(),
                    dpk.ptr(),
                    dpv.ptr(),
                    as32(sequences),
                    as32(length),
                    as32(stride),
                    as32(rows),
                    as32(prefix_rows),
                    as32(shape.prefix_stride),
                    as32(shape.group),
                    as32(shape.first),
                    as32(shape.size_row),
                    as32(WIDTH),
                )?;
            }
        }
        cuda.sync()?;
        let widen = |values: Vec<f32>| values.into_iter().map(f64::from).collect::<Vec<f64>>();
        let widen_halves = |values: Vec<f16>| values.into_iter().map(|x| f64::from(x.to_f32())).collect::<Vec<f64>>();
        let got_output: Vec<f64> = attended.read()?.iter().map(|x| f64::from(x.to_f32())).collect();
        let report = [
            ("output", relative(&got_output, &want_output)),
            ("dq", relative(&widen_halves(dq.read()?), &want_dq)),
            ("dk", relative(&widen_halves(dk.read()?), &want_dk)),
            ("dv", relative(&widen_halves(dv.read()?), &want_dv)),
            ("dκ", relative(&widen(dgain.read()?), &want_dgain)),
            ("prefix dk", if has_prefix { relative(&widen(dpk.read()?), &want_dpk) } else { 0.0 }),
            ("prefix dv", if has_prefix { relative(&widen(dpv.read()?), &want_dpv) } else { 0.0 }),
        ];
        println!("{report:?}");
        for (name, error) in report {
            // κ's gradient, Σ dS (q·k) ln(t + e) / 4, sums terms that nearly cancel, as Σ dS = 0 over a row, and takes
            // dO·O of the output rounded to FP16: within 2%.
            let bound = if name == "dκ" { 2e-2 } else { 4e-3 };
            assert!(error < bound, "{name}: relative error {error}");
        }
        Ok(())
    }

    #[test]
    fn forks_match_f64() -> Result<(), Error> {
        let (group, first, size_row) = (11, 2, 3);
        let visible = (0..group).map(|local| size_row + 1 + first + local).collect();
        check(Shape { sequences: group, length: 20, stride: 32, visible, prefix_stride: 32, group, first, size_row }, 3)
    }

    #[test]
    fn sequences_match_f64() -> Result<(), Error> {
        check(
            Shape {
                sequences: 2,
                length: 37,
                stride: 48,
                visible: vec![0, 0],
                prefix_stride: 0,
                group: 1,
                first: 0,
                size_row: 0,
            },
            4,
        )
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
