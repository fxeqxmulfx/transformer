//! Decoded NVFP4 operands for backward GEMM. The contraction is split into
//! zero-padded 128-vectors with a shared orthogonal randomized Hadamard map.
#[kernite_macros::kernels]
pub mod kernels {
    fn index(i: u32) {
        let (block, lane, nt): (u32, u32, u32);
        mov.u32(block, ctaid.x);
        mov.u32(lane, tid.x);
        mov.u32(nt, ntid.x);
        mad.lo.u32(i, block, nt, lane);
    }
    fn get(x: f32, p: u64, i: u32) {
        let at: u64;
        mad.wide.u32(at, i, 4, p);
        ld.global.f32(x, [at]);
    }
    fn put(p: u64, i: u32, x: f32) {
        let at: u64;
        mad.wide.u32(at, i, 4, p);
        st.global.f32([at], x);
    }
    // Emit the chosen E2M1 code and exact E4M3 block factor. Each even lane
    // stores both nibbles of a byte. Callers always supply whole half warps.
    fn pack_codes(
        data: u64,
        scales: u64,
        tensor_out: u64,
        i: u32,
        y: f32,
        factor: f32,
        tensor: f32,
    ) {
        let (code, peer, mask, offset, raw): (u32, u32, u32, u32, u32);
        let mag: f32;
        let at: u64;
        let yes: pred;
        abs.f32(mag, y);
        add.rn.f32(mag, mag, mag);
        cvt.rni.u32.f32(code, mag);
        setp.gt.u32(yes, code, 4);
        selp.u32(raw, 5, code, yes);
        setp.gt.u32(yes, code, 6);
        selp.u32(raw, 6, raw, yes);
        setp.gt.u32(yes, code, 8);
        selp.u32(raw, 7, raw, yes);
        setp.lt.f32(yes, y, 0.0);
        or.b32(code, raw, 8);
        selp.u32(code, code, raw, yes);
        activemask.b32(mask);
        shfl.sync.bfly.b32(peer, code, 1, 31, mask);
        shl.b32(peer, peer, 4);
        or.b32(code, code, peer);
        and.b32(offset, i, 1);
        setp.eq.u32(yes, offset, 0);
        if yes {
            shr.u32(offset, i, 1);
            mad.wide.u32(at, offset, 1, data);
            st.global.u8([at], code);
        }
        pack_scale(scales, tensor_out, i, factor, tensor);
    }

    fn pack_scale(scales: u64, tensor_out: u64, i: u32, factor: f32, tensor: f32) {
        let (offset, raw, peer): (u32, u32, u32);
        let mag: f32;
        let at: u64;
        let (yes, subnormal): (pred, pred);
        and.b32(offset, i, 15);
        setp.eq.u32(yes, offset, 0);
        if yes {
            // A normal E4M3 exponent has bias 7 versus 127 for FP32.
            mov.b32(raw, factor);
            shr.u32(raw, raw, 20);
            sub.u32(raw, raw, 960);
            mul.rn.f32(mag, factor, 512.0);
            cvt.rni.u32.f32(peer, mag);
            setp.lt.f32(subnormal, factor, 0.015625);
            selp.u32(raw, peer, raw, subnormal);
            shr.u32(offset, i, 4);
            mad.wide.u32(at, offset, 1, scales);
            st.global.u8([at], raw);
        }
        setp.eq.u32(yes, i, 0);
        if yes {
            st.global.f32([tensor_out], tensor);
        }
    }

    // A separate keyed counter space for signs, left coins and right coins.
    fn random_word(x: u32, counter: u32, key: u32) {
        let t: u32;
        add.u32(x, counter, key);
        shr.u32(t, x, 16);
        xor.b32(x, x, t);
        mul.lo.u32(x, x, 0x7feb352d);
        shr.u32(t, x, 15);
        xor.b32(x, x, t);
        mul.lo.u32(x, x, 0x846ca68b);
        shr.u32(t, x, 16);
        xor.b32(x, x, t);
    }

    fn coin(u: f32, counter: u32, key: u32) {
        let x: u32;
        random_word(x, counter, key);
        shr.u32(x, x, 8);
        cvt.rn.f32.u32(u, x);
        mul.rn.f32(u, u, 0.000000059604644775390625);
    }

    /// Launched with one block and exactly one thread per scratch slot.
    pub unsafe extern "ptx-kernel" fn clear_peaks(peaks: *mut f32) {
        let lane: u32;
        let v: f32;
        mov.u32(lane, tid.x);
        mov.f32(v, 0.0);
        put(peaks, lane, v);
    }

    /// One block per operand row and 128-wide panel. Both sides use the same
    /// signs for a given contraction coordinate. Store rows in panel order.
    #[instances((false, true), (true, true), (false, false), (true, false))]
    pub unsafe extern "ptx-kernel" fn rotate<const RIGHT: bool, const APPLY: bool>(
        dst: *mut f32,
        peak: *mut f32,
        src: *const f32,
        rows: u32,
        k: u32,
        panels: u32,
        key: u32,
    ) {
        let tile: shared<[f32; 128], 16>;
        let (id, lane, row, panel, coord, at, base, own, other, peer, bits): (
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
        );
        let (x, y, u): (f32, f32, f32);
        let yes: pred;
        mov.u32(id, ctaid.x);
        mov.u32(lane, tid.x);
        div.u32(row, id, panels);
        rem.u32(panel, id, panels);
        mad.lo.u32(coord, panel, 128, lane);
        mov.f32(x, 0.0);
        setp.lt.u32(yes, coord, k);
        if yes {
            if RIGHT {
                mad.lo.u32(at, coord, rows, row);
            } else {
                mad.lo.u32(at, row, k, coord);
            }
            get(x, src, at);
        }
        if APPLY {
            coin(u, lane, key);
            setp.lt.f32(yes, u, 0.5);
            if yes {
                neg.f32(x, x);
            }
            mov.u32(base, tile);
            mad.lo.u32(own, lane, 4, base);
            for s in 0..7 {
                if s < 5 {
                    shfl.sync.bfly.b32(y, x, 1 << s, 31, 0xffffffff);
                } else {
                    st.shared.f32([own], x);
                    bar.sync(0);
                    xor.b32(peer, lane, 1 << s);
                    mad.lo.u32(other, peer, 4, base);
                    ld.shared.f32(y, [other]);
                    bar.sync(0);
                }
                and.b32(bits, lane, 1 << s);
                setp.ne.u32(yes, bits, 0);
                if yes {
                    neg.f32(x, x);
                }
                add.rn.f32(x, y, x);
            }
            mul.rn.f32(x, x, 0.08838834764831845);
        }
        mad.lo.u32(at, id, 128, lane);
        put(dst, at, x);
        abs.f32(x, x);
        for s in 0..5 {
            shfl.sync.bfly.b32(y, x, 1 << s, 31, 0xffffffff);
            max.f32(x, x, y);
        }
        and.b32(bits, lane, 31);
        setp.eq.u32(yes, bits, 0);
        if yes {
            mov.b32(bits, x);
            atom.global.max.u32(peer, [peak], bits);
        }
    }

    /// Peak of an unpadded operand, after clearing the scalar on this stream.
    pub unsafe extern "ptx-kernel" fn abspeak(dst: *mut f32, src: *const f32, len: u32) {
        let (i, lane, bits, prev): (u32, u32, u32, u32);
        let (x, y): (f32, f32);
        let yes: pred;
        index(i);
        mov.f32(x, 0.0);
        setp.lt.u32(yes, i, len);
        if yes {
            get(x, src, i);
            abs.f32(x, x);
        }
        for s in 0..5 {
            shfl.sync.bfly.b32(y, x, 1 << s, 31, 0xffffffff);
            max.f32(x, x, y);
        }
        and.b32(lane, i, 31);
        setp.eq.u32(yes, lane, 0);
        if yes {
            mov.b32(bits, x);
            atom.global.max.u32(prev, [dst], bits);
        }
    }

    // Adjacent nonnegative E4M3 codes including the subnormal range.
    fn fp8(lo: f32, hi: f32, x: f32) {
        let (bits, e): (u32, u32);
        let (v, unit, t): (f32, f32, f32);
        min.f32(v, x, 448.0);
        max.f32(v, v, 0.0);
        mov.b32(bits, v);
        shr.u32(e, bits, 23);
        max.u32(e, e, 121);
        sub.u32(e, e, 3);
        shl.b32(bits, e, 23);
        mov.b32(unit, bits);
        div.rn.f32(t, v, unit);
        cvt.rmi.f32.f32(t, t);
        mul.rn.f32(lo, t, unit);
        add.rn.f32(hi, lo, unit);
        min.f32(hi, hi, 448.0);
        let same: pred;
        setp.eq.f32(same, v, lo);
        selp.f32(hi, lo, hi, same);
    }
    fn fp4(lo: f32, hi: f32, x: f32) {
        let yes: pred;
        mov.f32(lo, 0.0);
        mov.f32(hi, 0.5);
        setp.gt.f32(yes, x, 0.5);
        if yes {
            mov.f32(lo, 0.5);
            mov.f32(hi, 1.0);
        }
        setp.gt.f32(yes, x, 1.0);
        if yes {
            mov.f32(lo, 1.0);
            mov.f32(hi, 1.5);
        }
        setp.gt.f32(yes, x, 1.5);
        if yes {
            mov.f32(lo, 1.5);
            mov.f32(hi, 2.0);
        }
        setp.gt.f32(yes, x, 2.0);
        if yes {
            mov.f32(lo, 2.0);
            mov.f32(hi, 3.0);
        }
        setp.gt.f32(yes, x, 3.0);
        if yes {
            mov.f32(lo, 3.0);
            mov.f32(hi, 4.0);
        }
        setp.gt.f32(yes, x, 4.0);
        if yes {
            mov.f32(lo, 4.0);
            mov.f32(hi, 6.0);
        }
    }
    fn nearest(y: f32, lo: f32, hi: f32, x: f32) {
        let (d, e): (f32, f32);
        let low: pred;
        sub.rn.f32(d, x, lo);
        sub.rn.f32(e, hi, x);
        setp.le.f32(low, d, e);
        selp.f32(y, lo, hi, low);
    }
    fn draw(y: f32, lo: f32, hi: f32, x: f32, u: f32) {
        let (d, t): (f32, f32);
        let high: pred;
        sub.rn.f32(d, hi, lo);
        mul.rn.f32(d, d, u);
        sub.rn.f32(t, x, lo);
        setp.lt.f32(high, d, t);
        selp.f32(y, hi, lo, high);
    }
    /// Compute either the repaired signed brackets or the paper's MS-EDEN
    /// output with RTN E2M1 and stochastic final E4M3 group scale.
    #[instances(false, true)]
    pub unsafe extern "ptx-kernel" fn encode<const EDEN: bool>(
        lo_out: *mut f32,
        hi_out: *mut f32,
        data: u64,
        scales: u64,
        tensor_out: u64,
        src: *const f32,
        maximum: *const f32,
        key: u32,
    ) {
        let (i, j): (u32, u32);
        index(i);
        let (x, ax, peak, mx, peer, t, scale, z, lo, hi, y, dot, energy, u): (
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
        );
        let yes: pred;
        get(x, src, i);
        abs.f32(ax, x);
        mov.f32(peak, ax);
        for s in 0..4 {
            shfl.sync.bfly.b32(peer, peak, 1 << s, 31, 0xffffffff);
            max.f32(peak, peak, peer);
        }
        let (mask, half): (u32, u32);
        and.b32(half, i, 16);
        setp.eq.u32(yes, half, 0);
        selp.u32(mask, 0x0000ffff, 0xffff0000, yes);
        ld.global.f32(mx, [maximum]);
        let packed: pred;
        setp.ne.u64(packed, data, 0);
        div.rn.f32(t, mx, 1554.4592030360532);
        setp.eq.f32(yes, peak, 0.0);
        mov.f32(y, 0.0);
        if yes {
            bra(zero_encode);
        }
        if EDEN {
            div.rn.f32(z, peak, mx);
            mul.rn.f32(z, z, 256.0);
            fp8(lo, hi, z);
            nearest(scale, lo, hi, z);
            setp.eq.f32(yes, scale, 0.0);
            if yes {
                bra(zero_encode);
            }
            mul.rn.f32(z, t, scale);
            div.rn.f32(z, ax, z);
            fp4(lo, hi, z);
            nearest(y, lo, hi, z);
            // At a negative midpoint the smaller signed code is farther from zero.
            setp.lt.f32(yes, x, 0.0);
            if yes {
                sub.rn.f32(peer, z, lo);
                sub.rn.f32(u, hi, z);
                let tie: pred;
                setp.eq.f32(tie, peer, u);
                selp.f32(y, hi, y, tie);
                neg.f32(y, y);
            }
            mul.rn.f32(dot, x, y);
            mul.rn.f32(energy, x, x);
            for s in 0..4 {
                shfl.sync.bfly.b32(peer, dot, 1 << s, 31, mask);
                add.rn.f32(dot, dot, peer);
                shfl.sync.bfly.b32(peer, energy, 1 << s, 31, mask);
                add.rn.f32(energy, energy, peer);
            }
            mul.rn.f32(dot, dot, t);
            setp.eq.f32(yes, dot, 0.0);
            if yes {
                mov.f32(z, 0.0);
            } else {
                div.rn.f32(z, energy, dot);
            }
            fp8(lo, hi, z);
            shr.u32(j, i, 4);
            coin(u, j, key);
            draw(scale, lo, hi, z, u);
            if packed {
                bra(pack_eden);
            }
            mul.rn.f32(y, y, t);
            mul.rn.f32(y, y, scale);
            put(lo_out, i, y);
        } else {
            div.rn.f32(t, mx, 768.0);
            mul.rn.f32(z, t, 6.0);
            div.rn.f32(z, peak, z);
            fp8(lo, scale, z);
            mul.rn.f32(scale, scale, t);
            div.rn.f32(z, ax, scale);
            fp4(lo, hi, z);
            mul.rn.f32(lo, lo, scale);
            mul.rn.f32(hi, hi, scale);
            setp.lt.f32(yes, x, 0.0);
            if yes {
                neg.f32(y, hi);
                neg.f32(hi, lo);
                mov.f32(lo, y);
            }
            put(lo_out, i, lo);
            put(hi_out, i, hi);
        }
        ret();
        label(zero_encode);
        mov.f32(scale, 0.0);
        if packed {
            bra(pack_eden);
        }
        put(lo_out, i, y);
        put(hi_out, i, y);
        ret();
        label(pack_eden);
        pack_codes(data, scales, tensor_out, i, y, scale, t);
    }

    // Successor on the positive E4M3 grid (uniform spacing below the normal range).
    fn next_scale(next: f32, current: f32) {
        let bits: u32;
        let unit: f32;
        mov.b32(bits, current);
        shr.u32(bits, bits, 23);
        max.u32(bits, bits, 121);
        sub.u32(bits, bits, 3);
        shl.b32(bits, bits, 23);
        mov.b32(unit, bits);
        add.rn.f32(next, current, unit);
        min.f32(next, next, 448.0);
    }

    /// First covering E4M3 scale, then stochastic E2M1 with separate
    /// coordinate and operand keys. Upward arithmetic protects endpoint
    /// coverage when an FP32 intermediate lies at a grid boundary.
    #[instances((false, false, false, false), (true, false, false, false), (true, true, false, false), (true, false, true, false), (true, true, true, false), (false, false, false, true))]
    pub unsafe extern "ptx-kernel" fn covering_sr<const SMALL: bool, const LAZY: bool, const SHORTER: bool, const NIBBLE: bool>(
        dst: *mut f32,
        data: u64,
        scales: u64,
        tensor_out: u64,
        src: *const f32,
        maximum: *const f32,
        key: u32,
    ) {
        let i: u32;
        let (x, ax, peak, peer, tensor, z, lo, hi, scale, u, y): (
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
        );
        let yes: pred;
        index(i);
        get(x, src, i);
        abs.f32(ax, x);
        mov.f32(peak, ax);
        for s in 0..4 {
            shfl.sync.bfly.b32(peer, peak, 1 << s, 31, 0xffffffff);
            max.f32(peak, peak, peer);
        }
        ld.global.f32(tensor, [maximum]);
        div.rp.f32(tensor, tensor, 2688.0);
        let packed: pred;
        setp.ne.u64(packed, data, 0);
        setp.eq.f32(yes, peak, 0.0);
        let (factor, code_lo, code_hi): (f32, f32, f32);
        if yes {
            bra(zero_cover);
        }
        div.rp.f32(z, peak, tensor);
        div.rp.f32(z, z, 6.0);
        fp8(lo, scale, z);
        mov.f32(factor, scale);
        mul.rp.f32(scale, scale, tensor);
        div.rn.f32(z, ax, scale);
        fp4(code_lo, code_hi, z);
        mul.rn.f32(lo, code_lo, scale);
        mul.rn.f32(hi, code_hi, scale);
        if SMALL {
            // Even counters provide eight three-bit prefixes per word. Odd
            // counters provide 32 suffix bits. Eager and lazy use identical
            // fields, independent of the path taken by any earlier lane.
            let (counter, word, shift, rank, bit): (u32, u32, u32, u32, u32);
            let (other, high_at_zero, high_at_one): (f32, f32, f32);
            shr.u32(counter, i, 3);
            shl.b32(counter, counter, 1);
            random_word(word, counter, key);
            and.b32(shift, i, 7);
            mad.lo.u32(shift, shift, 3, 8);
            shr.u32(rank, word, shift);
            and.b32(rank, rank, 7);
            cvt.rn.f32.u32(u, rank);
            mul.rn.f32(u, u, 0.125);
            if SHORTER {
                if !LAZY {
                    draw(y, lo, hi, ax, u);
                    bra(done_draw);
                }
            }
            if LAZY {
                // Both endpoints of the still-possible rank interval use the
                // same strict FP32 test as the full comparator.
                let first: f32;
                if SHORTER {
                    and.b32(word, rank, 6);
                    cvt.rn.f32.u32(first, word);
                    mul.rn.f32(first, first, 0.125);
                    add.rn.f32(other, first, 0.1875);
                } else {
                    mov.f32(first, u);
                    add.rn.f32(other, u, 0.0625);
                }
                draw(high_at_zero, lo, hi, ax, first);
                draw(high_at_one, lo, hi, ax, other);
                mov.f32(y, high_at_zero);
                setp.eq.f32(yes, high_at_zero, high_at_one);
                if yes { bra(done_draw); }
            }
            shr.u32(counter, i, 5);
            mad.lo.u32(counter, counter, 2, 1);
            random_word(word, counter, key);
            and.b32(shift, i, 31);
            shr.u32(bit, word, shift);
            and.b32(bit, bit, 1);
            if LAZY {
                if !SHORTER {
                    setp.eq.u32(yes, bit, 0);
                    selp.f32(y, high_at_zero, high_at_one, yes);
                    bra(done_draw);
                }
            }
            cvt.rn.f32.u32(other, bit);
            fma.rn.f32(u, other, 0.0625, u);
            draw(y, lo, hi, ax, u);
        } else {
            if NIBBLE {
                // The 4x8 policy of the native cover_pack8: one word per eight
                // coordinates, coordinate i taking nibble i mod 8 from the top.
                let (counter, word, shift): (u32, u32, u32);
                shr.u32(counter, i, 3);
                random_word(word, counter, key);
                and.b32(shift, i, 7);
                shl.b32(shift, shift, 2);
                shl.b32(word, word, shift);
                shr.u32(word, word, 28);
                cvt.rn.f32.u32(u, word);
                mul.rn.f32(u, u, 0.0625);
            } else {
                coin(u, i, key);
            }
            draw(y, lo, hi, ax, u);
        }
        label(done_draw);
        if packed {
            setp.eq.f32(yes, y, hi);
            selp.f32(y, code_hi, code_lo, yes);
            copysign.f32(y, x, y);
            bra(pack_cover);
        }
        copysign.f32(y, x, y);
        put(dst, i, y);
        ret();
        label(zero_cover);
        mov.f32(y, 0.0);
        mov.f32(factor, 0.0);
        if packed {
            bra(pack_cover);
        }
        put(dst, i, y);
        ret();
        label(pack_cover);
        pack_codes(data, scales, tensor_out, i, y, factor, tensor);
    }

    /// Fit each group of 16 before drawing any coins. Score eight covering E4M3
    /// factors by their expected squared coordinate error on the midpoint rank grid.
    /// Each octet gets eight four-bit ranks. Padded Walsh copies use equally spaced
    /// shifts of the original ranks, preserving each lane's marginal distribution.
    pub unsafe extern "ptx-kernel" fn fitted_4x8(
        dst: *mut f32, data: u64, scales: u64, tensor_out: u64, src: *const f32,
        maximum: *const f32, key: u32, panels: u32, tail_period: u32, convert: u32,
    ) {
        let (i, block, lane, panel, period, replica, counter, rank, shift, word): (
            u32, u32, u32, u32, u32, u32, u32, u32, u32, u32,
        );
        let (x, ax, peak, peer, tensor, safe_tensor, scale, factor, physical,
            z, level, lo, hi, low_error, high_error, q, cost, best, u, y): (
            f32, f32, f32, f32, f32, f32, f32, f32, f32, f32,
            f32, f32, f32, f32, f32, f32, f32, f32, f32, f32,
        );
        let yes: pred;
        index(i);
        get(x, src, i);
        abs.f32(ax, x);
        mov.f32(peak, ax);
        for s in 0..4 {
            shfl.sync.bfly.b32(peer, peak, 1 << s, 31, 0xffffffff);
            max.f32(peak, peak, peer);
        }
        ld.global.f32(tensor, [maximum]);
        // Leave headroom above the largest group's first covering factor (256).
        div.rp.f32(tensor, tensor, 1536.0);
        setp.eq.f32(yes, tensor, 0.0);
        selp.f32(safe_tensor, 1.0, tensor, yes);
        div.rp.f32(z, peak, safe_tensor);
        div.rp.f32(z, z, 6.0);
        fp8(lo, scale, z);
        max.f32(scale, scale, 0.001953125);
        div.rn.f32(z, ax, safe_tensor);
        mov.f32(best, 1.0e30);
        mov.f32(factor, scale);
        for candidate in 0..8 {
            div.rn.f32(level, z, scale);
            fp4(lo, hi, level);
            mul.rn.f32(low_error, lo, scale);
            sub.rn.f32(low_error, z, low_error);
            mul.rn.f32(high_error, hi, scale);
            sub.rn.f32(high_error, high_error, z);
            add.rn.f32(level, low_error, high_error);
            div.rn.f32(q, low_error, level);
            // Exactly count the r with (r + 1/2)/16 < p, up to FP32 arithmetic.
            fma.rn.f32(q, q, 16.0, -0.5);
            cvt.rpi.f32.f32(q, q);
            mul.rn.f32(q, q, 0.0625);
            mul.rn.f32(low_error, low_error, low_error);
            mul.rn.f32(high_error, high_error, high_error);
            sub.rn.f32(cost, 1.0, q);
            mul.rn.f32(cost, cost, low_error);
            fma.rn.f32(cost, q, high_error, cost);
            for s in 0..4 {
                shfl.sync.bfly.b32(peer, cost, 1 << s, 31, 0xffffffff);
                add.rn.f32(cost, cost, peer);
            }
            setp.lt.f32(yes, cost, best);
            selp.f32(factor, scale, factor, yes);
            min.f32(best, cost, best);
            next_scale(scale, scale);
        }
        mul.rp.f32(physical, factor, safe_tensor);
        div.rn.f32(z, ax, physical);
        fp4(lo, hi, z);

        mov.u32(block, ctaid.x);
        rem.u32(panel, block, panels);
        add.u32(panel, panel, 1);
        setp.eq.u32(yes, panel, panels);
        selp.u32(period, tail_period, 128, yes);
        and.b32(lane, i, 127);
        div.u32(replica, lane, period);
        mul.lo.u32(shift, replica, period);
        sub.u32(counter, i, shift);
        shr.u32(counter, counter, 3);
        and.b32(lane, i, 7);
        mov.u32(word, 0);
        setp.eq.u32(yes, lane, 0);
        if yes { random_word(word, counter, key); }
        shfl.sync.idx.b32(word, word, 0, 0x181f, 0xffffffff);
        shl.b32(lane, lane, 2);
        shl.b32(rank, word, lane);
        shr.u32(rank, rank, 28);
        shr.u32(shift, shift, 3);
        add.u32(rank, rank, shift);
        and.b32(rank, rank, 15);
        cvt.rn.f32.u32(u, rank);
        fma.rn.f32(u, u, 0.0625, 0.03125);
        mul.rn.f32(low_error, lo, physical);
        mul.rn.f32(high_error, hi, physical);
        sub.rn.f32(high_error, high_error, low_error);
        sub.rn.f32(low_error, ax, low_error);
        mul.rn.f32(high_error, high_error, u);
        setp.lt.f32(yes, high_error, low_error);
        selp.f32(y, hi, lo, yes);
        copysign.f32(y, x, y);
        setp.eq.f32(yes, peak, 0.0);
        selp.f32(factor, 0.0, factor, yes);
        setp.eq.u64(yes, data, 0);
        if yes {
            mul.rn.f32(y, y, physical);
            put(dst, i, y);
            ret();
        }
        setp.eq.u32(yes, convert, 0);
        if yes { bra(fitted_integer_pack); }
        // Once a warp has read its input, reuse that storage for its chosen codes.
        setp.eq.f32(yes, y, 0.0);
        selp.f32(y, 0.0, y, yes);
        put(dst, i, y);
        pack_scale(scales, tensor_out, i, factor, tensor);
        ret();
        label(fitted_integer_pack);
        pack_codes(data, scales, tensor_out, i, y, factor, tensor);
    }

    // A zero-padded RHT repeats its first power-of-two span. A common uniform
    // shifted cyclically by j/copies remains uniform at every replica j.
    fn replica_coin(u: f32, i: u32, period: u32, key: u32) {
        let (lane, replica, counter): (u32, u32, u32);
        let (offset, cut): (f32, f32);
        let wrap: pred;
        and.b32(lane, i, 127);
        div.u32(replica, lane, period);
        mul.lo.u32(replica, replica, period);
        sub.u32(counter, i, replica);
        coin(u, counter, key);
        cvt.rn.f32.u32(offset, replica);
        mul.rn.f32(offset, offset, 0.0078125);
        sub.rn.f32(cut, 1.0, offset);
        setp.ge.f32(wrap, u, cut);
        if wrap {
            sub.rn.f32(u, u, cut);
        } else {
            add.rn.f32(u, u, offset);
        }
    }

    /// A shared 24-bit rank per Walsh coordinate, shifted by one stratum
    /// per copy. Optionally fit the variance of the sum across copies.
    #[instances(false, true)]
    pub unsafe extern "ptx-kernel" fn stratified_cover<const FIT: bool>(
        destination: *mut f32, data: u64, scales: u64, tensor_output: u64, source: *const f32,
        maximum: *const f32, key: u32, panels: u32, tail_period: u32, convert: u32,
    ) {
        let (position, block, panel, period): (u32, u32, u32, u32);
        let (value, magnitude, peak, peer, tensor, safe_tensor, normalized,
            lower, upper, scale, factor, physical, uniform, chosen): (
            f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32,
        );
        let condition: pred;
        index(position);
        mov.u32(block, ctaid.x);
        rem.u32(panel, block, panels);
        add.u32(panel, panel, 1);
        setp.eq.u32(condition, panel, panels);
        selp.u32(period, tail_period, 128, condition);
        get(value, source, position);
        abs.f32(magnitude, value);
        mov.f32(peak, magnitude);
        for stage in 0..4 {
            shfl.sync.bfly.b32(peer, peak, 1 << stage, 31, 0xffffffff);
            max.f32(peak, peak, peer);
        }
        // Use the same tensor scale and initial covering factor as Word24.
        ld.global.f32(tensor, [maximum]);
        div.rp.f32(tensor, tensor, 2688.0);
        setp.eq.f32(condition, tensor, 0.0);
        selp.f32(safe_tensor, 1.0, tensor, condition);
        div.rp.f32(normalized, peak, safe_tensor);
        div.rp.f32(normalized, normalized, 6.0);
        fp8(lower, scale, normalized);
        max.f32(scale, scale, 0.001953125);
        mov.f32(factor, scale);
        if FIT {
            let (copies, distance, gap, quotient, cost, best): (f32, f32, f32, f32, f32, f32);
            cvt.rn.f32.u32(copies, period);
            div.rn.f32(copies, 128.0, copies);
            div.rn.f32(normalized, magnitude, safe_tensor);
            mov.f32(best, 1.0e30);
            for candidate in 0..8 {
                div.rn.f32(quotient, normalized, scale);
                fp4(lower, upper, quotient);
                sub.rn.f32(gap, upper, lower);
                mul.rn.f32(gap, gap, scale);
                mul.rn.f32(distance, lower, scale);
                sub.rn.f32(distance, normalized, distance);
                mul.rn.f32(distance, copies, distance);
                // The sum rounds between adjacent multiples of the gap.
                div.rn.f32(quotient, distance, gap);
                cvt.rmi.f32.f32(quotient, quotient);
                mul.rn.f32(quotient, quotient, gap);
                sub.rn.f32(distance, distance, quotient);
                sub.rn.f32(cost, gap, distance);
                mul.rn.f32(cost, cost, distance);
                max.f32(cost, cost, 0.0);
                for stage in 0..4 {
                    shfl.sync.bfly.b32(peer, cost, 1 << stage, 31, 0xffffffff);
                    add.rn.f32(cost, cost, peer);
                }
                setp.lt.f32(condition, cost, best);
                selp.f32(factor, scale, factor, condition);
                min.f32(best, best, cost);
                next_scale(scale, scale);
            }
        }
        mul.rp.f32(physical, factor, safe_tensor);
        div.rn.f32(normalized, magnitude, physical);
        fp4(lower, upper, normalized);
        replica_coin(uniform, position, period, key);
        let (bottom, top): (f32, f32);
        mul.rn.f32(bottom, lower, physical);
        mul.rn.f32(top, upper, physical);
        draw(chosen, bottom, top, magnitude, uniform);
        setp.eq.u64(condition, data, 0);
        if condition {
            copysign.f32(chosen, value, chosen);
            put(destination, position, chosen);
            ret();
        }
        setp.eq.f32(condition, chosen, top);
        selp.f32(chosen, upper, lower, condition);
        copysign.f32(chosen, value, chosen);
        setp.eq.f32(condition, peak, 0.0);
        selp.f32(factor, 0.0, factor, condition);
        setp.eq.u32(condition, convert, 0);
        if condition { bra(stratified_integer_pack); }
        setp.eq.f32(condition, chosen, 0.0);
        selp.f32(chosen, 0.0, chosen, condition);
        put(destination, position, chosen);
        pack_scale(scales, tensor_output, position, factor, tensor);
        ret();
        label(stratified_integer_pack);
        pack_codes(data, scales, tensor_output, position, chosen, factor, tensor);
    }

    /// Fit one covering scale per group before sampling. Among eight adjacent
    /// E4M3 scales minimize the sum of the exact two-point rounding variances.
    pub unsafe extern "ptx-kernel" fn variance_round(
        out: *mut f32,
        src: *const f32,
        maximum: *const f32,
        panels: u32,
        tail_period: u32,
        key: u32,
    ) {
        let (i, panel, period): (u32, u32, u32);
        let (x, ax, peak, peer, tensor, scale, physical, z, lo, hi,
            a, b, cost, best, chosen, u, y): (
            f32, f32, f32, f32, f32, f32, f32, f32, f32, f32,
            f32, f32, f32, f32, f32, f32, f32,
        );
        let yes: pred;
        index(i);
        get(x, src, i);
        abs.f32(ax, x);
        mov.f32(peak, ax);
        for s in 0..4 {
            shfl.sync.bfly.b32(peer, peak, 1 << s, 31, 0xffffffff);
            max.f32(peak, peak, peer);
        }
        // Complete all warp shuffles even when the other half warp is zero.
        ld.global.f32(tensor, [maximum]);
        div.rn.f32(tensor, tensor, 768.0);
        setp.eq.f32(yes, tensor, 0.0);
        if yes {
            mov.f32(y, 0.0);
            put(out, i, y);
            ret();
        }
        mul.rn.f32(z, tensor, 6.0);
        div.rn.f32(z, peak, z);
        fp8(lo, scale, z);
        max.f32(scale, scale, 0.001953125);
        mul.rn.f32(physical, scale, tensor);
        mul.rn.f32(z, physical, 6.0);
        setp.lt.f32(yes, z, peak);
        if yes {
            next_scale(scale, scale);
        }
        // Work in tensor-scale units to keep group costs comparable in FP32.
        div.rn.f32(z, ax, tensor);
        mov.f32(best, 1.0e30);
        mov.f32(chosen, scale);
        for candidate in 0..8 {
            div.rn.f32(a, z, scale);
            fp4(lo, hi, a);
            mul.rn.f32(a, lo, scale);
            mul.rn.f32(b, hi, scale);
            sub.rn.f32(a, z, a);
            sub.rn.f32(b, b, z);
            mul.rn.f32(cost, a, b);
            for s in 0..4 {
                shfl.sync.bfly.b32(peer, cost, 1 << s, 31, 0xffffffff);
                add.rn.f32(cost, cost, peer);
            }
            setp.lt.f32(yes, cost, best);
            selp.f32(chosen, scale, chosen, yes);
            min.f32(best, best, cost);
            next_scale(scale, scale);
        }
        mul.rn.f32(physical, chosen, tensor);
        div.rn.f32(z, ax, physical);
        fp4(lo, hi, z);
        mul.rn.f32(lo, lo, physical);
        mul.rn.f32(hi, hi, physical);
        mov.u32(panel, ctaid.x);
        rem.u32(panel, panel, panels);
        add.u32(panel, panel, 1);
        setp.eq.u32(yes, panel, panels);
        selp.u32(period, tail_period, 128, yes);
        replica_coin(u, i, period, key);
        setp.lt.f32(yes, x, 0.0);
        if yes {
            neg.f32(y, hi);
            neg.f32(hi, lo);
            mov.f32(lo, y);
        }
        draw(y, lo, hi, x, u);
        put(out, i, y);
    }

    pub unsafe extern "ptx-kernel" fn independent(
        out: *mut f32,
        src: *const f32,
        low: *const f32,
        high: *const f32,
        key: u32,
    ) {
        let i: u32;
        let (x, a, b, u, y): (f32, f32, f32, f32, f32);
        index(i);
        get(x, src, i);
        get(a, low, i);
        get(b, high, i);
        coin(u, i, key);
        draw(y, a, b, x, u);
        put(out, i, y);
    }

    fn scale_factor(scale: f32, peak: f32, tensor: f32, cap: f32) {
        let (z, a, b, y, magnitude): (f32, f32, f32, f32, f32);
        let (bits, odd): (u32, u32);
        let (tie, first): (pred, pred);
        mul.rn.f32(z, tensor, cap);
        div.rn.f32(z, peak, z);
        fp8(a, b, z);
        nearest(scale, a, b, z);
        // RTNE FP8 at the midpoint; the integer code parity is the parity
        // of a/(b-a), including at the exponent boundary and in subnormals.
        sub.rn.f32(magnitude, b, a);
        setp.gt.f32(first, magnitude, 0.0);
        if first {
            div.rn.f32(magnitude, a, magnitude);
            cvt.rni.u32.f32(bits, magnitude);
            and.b32(odd, bits, 1);
            setp.ne.u32(tie, odd, 0);
            sub.rn.f32(magnitude, z, a);
            sub.rn.f32(y, b, z);
            setp.eq.and.f32(tie, magnitude, y, tie);
            selp.f32(scale, b, scale, tie);
        }
    }

    fn nearest_code(y: f32, x: f32, scale: f32) {
        let (z, a, b, magnitude): (f32, f32, f32, f32);
        let (first, tie): (pred, pred);
        setp.eq.f32(first, scale, 0.0);
        mov.f32(y, 0.0);
        if first {
            bra(done_code);
        }
        abs.f32(magnitude, x);
        div.rn.f32(z, magnitude, scale);
        fp4(a, b, z);
        nearest(y, a, b, z);
        // E2M1 codes in order are 0,.5,1,1.5,2,3,4,6.
        setp.eq.f32(tie, a, 0.5);
        setp.eq.or.f32(tie, a, 1.5, tie);
        setp.eq.or.f32(tie, a, 3.0, tie);
        sub.rn.f32(magnitude, z, a);
        sub.rn.f32(z, b, z);
        setp.eq.and.f32(tie, magnitude, z, tie);
        selp.f32(y, b, y, tie);
        copysign.f32(y, x, y);
        label(done_code);
    }

    fn nearest_element(y: f32, x: f32, scale: f32) {
        nearest_code(y, x, scale);
        mul.rn.f32(y, y, scale);
    }

    // Stage an operand as padded contraction rows. Each half warp optionally
    // applies the same normalized signed Walsh map to a 16-value Wgrad block.
    #[instances((false, false), (true, false), (false, true), (true, true))]
    pub unsafe extern "ptx-kernel" fn nv_stage<const TRANSPOSE: bool, const ROTATE: bool>(
        dst: *mut f32,
        src: *const f32,
        rows: u32,
        cols: u32,
        padded: u32,
        sign_key: u32,
    ) {
        let (i, row, col, at, lane, bit): (u32, u32, u32, u32, u32, u32);
        let (x, peer): (f32, f32);
        let yes: pred;
        index(i);
        div.u32(row, i, padded);
        rem.u32(col, i, padded);
        setp.lt.u32(yes, row, rows);
        setp.lt.and.u32(yes, col, cols, yes);
        mov.f32(x, 0.0);
        if yes {
            if TRANSPOSE {
                mad.lo.u32(at, col, rows, row);
            } else {
                mad.lo.u32(at, row, cols, col);
            }
            get(x, src, at);
        }
        if ROTATE {
            and.b32(lane, col, 15);
            coin(peer, lane, sign_key);
            setp.lt.f32(yes, peer, 0.5);
            if yes {
                neg.f32(x, x);
            }
            for s in 0..4 {
                shfl.sync.bfly.b32(peer, x, 1 << s, 31, 0xffffffff);
                and.b32(bit, lane, 1 << s);
                setp.ne.u32(yes, bit, 0);
                if yes {
                    neg.f32(x, x);
                }
                add.rn.f32(x, peer, x);
            }
            mul.rn.f32(x, x, 0.25);
        }
        setp.lt.u32(yes, row, rows);
        if yes {
            put(dst, i, x);
        }
    }

    // Appendix B uses one global maximum and RTNE on the E4M3 scale.
    // The staged input has zeros in incomplete contraction tiles.
    #[instances((false, false), (true, false), (false, true))]
    pub unsafe extern "ptx-kernel" fn nv_quant<const TILE: bool, const SR: bool>(
        dst: *mut f32,
        src: *const f32,
        maximum: *const f32,
        rows: u32,
        padded: u32,
        out_cols: u32,
        key: u32,
    ) {
        let (i, row, col, base, rr, at): (u32, u32, u32, u32, u32, u32);
        let (x, peak, peer, tensor, cap, scale, z, lo, hi, u, y): (
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
        );
        let yes: pred;
        index(i);
        div.u32(row, i, padded);
        rem.u32(col, i, padded);
        mov.f32(x, 0.0);
        setp.lt.u32(yes, row, rows);
        if yes {
            get(x, src, i);
        }
        abs.f32(peak, x);
        if TILE {
            and.b32(base, row, 0xfffffff0);
            for s in 0..16 {
                add.u32(rr, base, s);
                setp.lt.u32(yes, rr, rows);
                if yes {
                    mad.lo.u32(at, rr, padded, col);
                    get(peer, src, at);
                    abs.f32(peer, peer);
                    max.f32(peak, peak, peer);
                }
            }
        }
        for s in 0..4 {
            shfl.sync.bfly.b32(peer, peak, 1 << s, 31, 0xffffffff);
            max.f32(peak, peak, peer);
        }
        ld.global.f32(tensor, [maximum]);
        div.rn.f32(tensor, tensor, 2688.0);
        setp.eq.f32(yes, tensor, 0.0);
        selp.f32(tensor, 1.0, tensor, yes);
        mov.f32(cap, 6.0);
        scale_factor(scale, peak, tensor, cap);
        mul.rn.f32(scale, scale, tensor);
        if SR {
            mov.f32(y, 0.0);
            setp.eq.f32(yes, scale, 0.0);
            if yes {
                bra(done_nv_sr);
            }
            abs.f32(z, x);
            div.rn.f32(z, z, scale);
            fp4(lo, hi, z);
            coin(u, i, key);
            draw(y, lo, hi, z, u);
            copysign.f32(y, x, y);
            mul.rn.f32(y, y, scale);
            label(done_nv_sr);
        } else {
            nearest_element(y, x, scale);
        }
        setp.lt.u32(yes, row, rows);
        setp.lt.and.u32(yes, col, out_cols, yes);
        if yes {
            mad.lo.u32(at, row, out_cols, col);
            put(dst, at, y);
        }
    }

    /// One physical 16-value group per half warp. Right contraction vectors
    /// are written contiguously for reuse as transposed weights in backward.
    #[instances(false, true)]
    pub unsafe extern "ptx-kernel" fn forward46<const RIGHT: bool>(
        dst: *mut f32,
        data: u64,
        scales: u64,
        tensor_out: u64,
        keep_decoded: u32,
        src: *const f32,
        maximum: *const f32,
        rows: u32,
        k: u32,
        padded: u32,
    ) {
        let (i, row, col, at): (u32, u32, u32, u32);
        let yes: pred;
        let (x, peak, t, y4, y6, e4, e6, v): (f32, f32, f32, f32, f32, f32, f32, f32);
        index(i);
        div.u32(row, i, padded);
        rem.u32(col, i, padded);
        mov.f32(x, 0.0);
        setp.lt.u32(yes, col, k);
        setp.lt.and.u32(yes, row, rows, yes);
        if yes {
            if RIGHT {
                mad.lo.u32(at, col, rows, row);
            } else {
                mad.lo.u32(at, row, k, col);
            }
            get(x, src, at);
        }
        abs.f32(peak, x);
        for s in 0..4 {
            shfl.sync.bfly.b32(v, peak, 1 << s, 31, 0xffffffff);
            max.f32(peak, peak, v);
        }
        ld.global.f32(t, [maximum]);
        div.rn.f32(t, t, 2688.0);
        setp.eq.f32(yes, t, 0.0);
        selp.f32(t, 1.0, t, yes);
        let (c4, c6): (f32, f32);
        mov.f32(c4, 4.0);
        mov.f32(c6, 6.0);
        let (s4, s6, f4, f6, code4, code6): (f32, f32, f32, f32, f32, f32);
        scale_factor(f4, peak, t, c4);
        scale_factor(f6, peak, t, c6);
        mul.rn.f32(s4, f4, t);
        mul.rn.f32(s6, f6, t);
        nearest_code(code4, x, s4);
        nearest_code(code6, x, s6);
        mul.rn.f32(y4, code4, s4);
        mul.rn.f32(y6, code6, s6);
        sub.rn.f32(e4, y4, x);
        mul.rn.f32(e4, e4, e4);
        sub.rn.f32(e6, y6, x);
        mul.rn.f32(e6, e6, e6);
        for s in 0..4 {
            shfl.sync.bfly.b32(v, e4, 1 << s, 31, 0xffffffff);
            add.rn.f32(e4, e4, v);
            shfl.sync.bfly.b32(v, e6, 1 << s, 31, 0xffffffff);
            add.rn.f32(e6, e6, v);
        }
        setp.le.f32(yes, e4, e6);
        selp.f32(x, y4, y6, yes);
        let packed: pred;
        setp.ne.u64(packed, data, 0);
        setp.lt.and.u32(packed, row, rows, packed);
        not.pred(packed, packed);
        if packed {
            bra(after_pack);
        }
        selp.f32(s4, f4, f6, yes);
        selp.f32(v, code4, code6, yes);
        pack_codes(data, scales, tensor_out, i, v, s4, t);
        label(after_pack);
        setp.eq.u32(yes, keep_decoded, 0);
        if yes {
            ret();
        }
        setp.lt.u32(yes, col, k);
        setp.lt.and.u32(yes, row, rows, yes);
        if yes {
            mad.lo.u32(at, row, k, col);
            put(dst, at, x);
        }
    }

    // Base = max(2^-127, 2^(floor(log2(peak)) - 2)). In units of base,
    // a normal group's peak lies in [4, 8). The minimum-scale clamp also
    // handles zero and all FP32 subnormals without taking a logarithm.
    fn block_base(base: f32, peak: f32) {
        let bits: u32;
        mov.b32(bits, peak);
        shr.u32(bits, bits, 23);
        max.u32(bits, bits, 2);
        sub.u32(bits, bits, 2);
        shl.b32(bits, bits, 23);
        max.u32(bits, bits, 0x00400000);
        mov.b32(base, bits);
    }

    // Nearest power of two to peak/cap, in base units. A midpoint rounds up.
    fn nearest_block_scale(ratio: f32, peak_units: f32, base: f32, cap: f32) {
        let cut: f32;
        let yes: pred;
        mul.rn.f32(cut, cap, 0.75);
        setp.lt.f32(yes, peak_units, cut);
        let bits: u32;
        mov.b32(bits, base);
        setp.gt.and.u32(yes, bits, 0x00400000, yes);
        selp.f32(ratio, 0.5, 1.0, yes);
        mul.rn.f32(cut, cap, 1.5);
        setp.ge.f32(yes, peak_units, cut);
        selp.f32(ratio, 2.0, ratio, yes);
    }

    fn block_candidate(y: f32, x: f32, ratio: f32, max_units: f32, integer: u32) {
        let (z, iy, unit): (f32, f32, f32);
        let yes: pred;
        div.rn.f32(z, x, ratio);
        mov.f32(unit, 1.0);
        nearest_element(y, z, unit);
        min.f32(iy, z, 7.0);
        cvt.rni.f32.f32(iy, iy);
        setp.ne.u32(yes, integer, 0);
        selp.f32(y, iy, y, yes);
        mul.rn.f32(y, y, ratio);
        min.f32(y, y, max_units);
    }

    /// One warp per 32-entry block, with no tensor scale. In forward the
    /// two nearest dyadic cap candidates compete on realized squared error.
    /// In backward the smallest covering E8M0 scale precedes independent SR.
    #[instances((false, false), (true, false), (false, true))]
    pub unsafe extern "ptx-kernel" fn capri_block<const RIGHT: bool, const SR: bool>(
        dst: *mut f32,
        src: *const f32,
        rows: u32,
        k: u32,
        padded: u32,
        integer: u32,
        key: u32,
    ) {
        let (i, row, col, at): (u32, u32, u32, u32);
        let (x, ax, peak, peer, base, cap, ratio, z, y, max_units): (
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
        );
        let yes: pred;
        index(i);
        div.u32(row, i, padded);
        rem.u32(col, i, padded);
        mov.f32(x, 0.0);
        setp.lt.u32(yes, row, rows);
        setp.lt.and.u32(yes, col, k, yes);
        if yes {
            if RIGHT {
                mad.lo.u32(at, col, rows, row);
            } else {
                mad.lo.u32(at, row, k, col);
            }
            get(x, src, at);
        }
        abs.f32(ax, x);
        mov.f32(peak, ax);
        for s in 0..5 {
            shfl.sync.bfly.b32(peer, peak, 1 << s, 31, 0xffffffff);
            max.f32(peak, peak, peer);
        }
        block_base(base, peak);
        div.rn.f32(peak, peak, base);
        div.rn.f32(ax, ax, base);
        setp.ne.u32(yes, integer, 0);
        selp.f32(cap, 7.0, 6.0, yes);
        // OCP §5.1 permits a decoder-specific rule beyond finite FP32.
        // This emulation saturates such decoded endpoints to max finite.
        mov.b32(max_units, 0x7f7fffff);
        div.rn.f32(max_units, max_units, base);
        if SR {
            setp.gt.f32(yes, peak, cap);
            selp.f32(ratio, 2.0, 1.0, yes);
            let (lo, hi, ilo, ihi, u): (f32, f32, f32, f32, f32);
            div.rn.f32(z, ax, ratio);
            fp4(lo, hi, z);
            cvt.rmi.f32.f32(ilo, z);
            add.rn.f32(ihi, ilo, 1.0);
            min.f32(ihi, ihi, 7.0);
            setp.ne.u32(yes, integer, 0);
            selp.f32(lo, ilo, lo, yes);
            selp.f32(hi, ihi, hi, yes);
            mul.rn.f32(lo, lo, ratio);
            mul.rn.f32(hi, hi, ratio);
            min.f32(hi, hi, max_units);
            coin(u, i, key);
            draw(y, lo, hi, ax, u);
        } else {
            let (r4, y4, e4, ec, four): (f32, f32, f32, f32, f32);
            mov.f32(four, 4.0);
            nearest_block_scale(r4, peak, base, four);
            nearest_block_scale(ratio, peak, base, cap);
            block_candidate(y4, ax, r4, max_units, integer);
            block_candidate(y, ax, ratio, max_units, integer);
            sub.rn.f32(e4, y4, ax);
            mul.rn.f32(e4, e4, e4);
            sub.rn.f32(ec, y, ax);
            mul.rn.f32(ec, ec, ec);
            for s in 0..5 {
                shfl.sync.bfly.b32(peer, e4, 1 << s, 31, 0xffffffff);
                add.rn.f32(e4, e4, peer);
                shfl.sync.bfly.b32(peer, ec, 1 << s, 31, 0xffffffff);
                add.rn.f32(ec, ec, peer);
            }
            setp.le.f32(yes, e4, ec);
            selp.f32(y, y4, y, yes);
        }
        mul.rn.f32(y, y, base);
        copysign.f32(y, x, y);
        setp.lt.u32(yes, row, rows);
        setp.lt.and.u32(yes, col, k, yes);
        if yes {
            mad.lo.u32(at, row, k, col);
            put(dst, at, y);
        }
    }

    /// Per-panel Gram of the reference operand's columns. Its diagonal gives
    /// the two lengths and its off-diagonal gives the pairing sign.
    pub unsafe extern "ptx-kernel" fn gram(
        dst: *mut f32,
        refs: *const f32,
        rows: u32,
        padded: u32,
    ) {
        let (i, panel, a, b, ia, ib, r): (u32, u32, u32, u32, u32, u32, u32);
        let (x, y, sum): (f32, f32, f32);
        let more: pred;
        index(i);
        shr.u32(panel, i, 14);
        shr.u32(a, i, 7);
        and.b32(a, a, 127);
        and.b32(b, i, 127);
        mad.lo.u32(ia, panel, 128, a);
        mad.lo.u32(ib, panel, 128, b);
        mov.u32(r, 0);
        mov.f32(sum, 0.0);
        label(next_ref);
        get(x, refs, ia);
        get(y, refs, ib);
        fma.rn.f32(sum, x, y, sum);
        add.u32(ia, ia, padded);
        add.u32(ib, ib, padded);
        add.u32(r, r, 1);
        setp.lt.u32(more, r, rows);
        if more {
            bra(next_ref);
        }
        put(dst, i, sum);
    }

    /// Original-order pivot-1x1 from quartet_sr_evaluation/pivotal.rs. One
    /// live lane is carried forward until it hits an endpoint. Each random
    /// move preserves both lane means; the right stage sees the realized left.
    pub unsafe extern "ptx-kernel" fn pivot(
        out: *mut f32,
        src: *const f32,
        low: *const f32,
        high: *const f32,
        gram: *const f32,
        panels: u32,
        count: u32,
        key: u32,
    ) {
        let (id, start, gb, panel, i, j, at, idx, n): (
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
        );
        let (
            ai,
            bi,
            aj,
            bj,
            xi,
            xj,
            ni,
            nj,
            di,
            dj,
            plus,
            minus,
            pi,
            pj,
            mi,
            mj,
            bp,
            bm,
            cosine,
            u,
            total,
            step,
            ei,
            ej,
            v,
        ): (
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
        );
        let (yes, skip, first): (pred, pred, pred);
        index(id);
        setp.ge.u32(yes, id, count);
        if yes {
            ret();
        }
        rem.u32(panel, id, panels);
        shl.b32(gb, panel, 14);
        shl.b32(start, id, 7);
        mov.u32(j, 0);
        mov.u32(i, 128);
        mov.f32(ai, 0.0);
        mov.f32(bi, 0.0);
        mov.f32(xi, 0.0);
        mov.f32(ni, 0.0);
        label(lane);
        add.u32(at, start, j);
        get(xj, src, at);
        get(aj, low, at);
        get(bj, high, at);
        mad.lo.u32(idx, j, 129, gb);
        get(nj, gram, idx);
        sqrt.rn.f32(nj, nj);
        setp.le.f32(skip, xj, aj);
        setp.ge.f32(yes, xj, bj);
        or.pred(skip, skip, yes);
        setp.eq.f32(yes, nj, 0.0);
        or.pred(skip, skip, yes);
        coin(u, at, key);
        if skip {
            draw(v, aj, bj, xj, u);
            put(out, at, v);
            bra(advance);
        }
        setp.eq.u32(first, i, 128);
        if first {
            bra(carry_j);
        }
        mad.lo.u32(idx, i, 128, gb);
        add.u32(idx, idx, j);
        get(cosine, gram, idx);
        max.f32(v, ni, nj);
        div.rn.f32(di, nj, v);
        div.rn.f32(dj, ni, v);
        setp.ge.f32(yes, cosine, 0.0);
        selp.f32(bp, aj, bj, yes);
        selp.f32(bm, bj, aj, yes);
        sub.rn.f32(pi, bi, xi);
        div.rn.f32(pi, pi, di);
        sub.rn.f32(mi, xi, ai);
        div.rn.f32(mi, mi, di);
        sub.rn.f32(pj, bp, xj);
        abs.f32(pj, pj);
        div.rn.f32(pj, pj, dj);
        sub.rn.f32(mj, bm, xj);
        abs.f32(mj, mj);
        div.rn.f32(mj, mj, dj);
        min.f32(plus, pi, pj);
        min.f32(minus, mi, mj);
        add.rn.f32(total, plus, minus);
        mul.rn.f32(u, u, total);
        setp.lt.f32(yes, u, minus);
        if yes {
            mov.f32(step, plus);
            mov.f32(ei, bi);
            mov.f32(ej, bp);
            setp.le.f32(first, pi, pj);
        } else {
            neg.f32(step, minus);
            mov.f32(ei, ai);
            mov.f32(ej, bm);
            setp.le.f32(first, mi, mj);
        }
        if first {
            add.u32(idx, start, i);
            put(out, idx, ei);
            setp.ge.f32(yes, cosine, 0.0);
            neg.f32(v, dj);
            selp.f32(dj, v, dj, yes);
            fma.rn.f32(xj, step, dj, xj);
            min.f32(xj, xj, bj);
            max.f32(xj, xj, aj);
            bra(carry_j);
        }
        put(out, at, ej);
        fma.rn.f32(xi, step, di, xi);
        min.f32(xi, xi, bi);
        max.f32(xi, xi, ai);
        bra(advance);
        label(carry_j);
        mov.u32(i, j);
        mov.f32(xi, xj);
        mov.f32(ai, aj);
        mov.f32(bi, bj);
        mov.f32(ni, nj);
        label(advance);
        add.u32(j, j, 1);
        setp.lt.u32(yes, j, 128);
        if yes {
            bra(lane);
        }
        setp.lt.u32(yes, i, 128);
        if yes {
            add.u32(at, start, i);
            mad.lo.u32(n, count, 128, id);
            coin(u, n, key);
            draw(v, ai, bi, xi, u);
            put(out, at, v);
        }
    }
}
