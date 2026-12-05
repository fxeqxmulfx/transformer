//! The kernels of `super::super::step` for a batch: the same arithmetic for each case, a case to each
//! `ctaid.y`, with the case's memory `case_stride` bytes past the one before. A launch counter in the
//! GPU's memory, one for the batch, picks the slot of the page-locked rings for every case. A case
//! works only where its flags have `ACTIVE`, except in `arm`, which sets that bit, and `gather`.
#[kernite_macros::kernels]
pub(super) mod device {
    /// The bit of a case's flags that says it has a case to train or score now.
    pub const ACTIVE: u32 = 1;

    fn index(i: u32) {
        let (block, lane, size): (u32, u32, u32);
        mov.u32(block, ctaid.x);
        mov.u32(lane, tid.x);
        mov.u32(size, ntid.x);
        mad.lo.u32(i, block, size, lane);
    }

    fn load(value: f32, base: u64, at: u32) {
        let address: u64;
        mad.wide.u32(address, at, 4, base);
        ld.global.f32(value, [address]);
    }

    fn store(base: u64, at: u32, value: f32) {
        let address: u64;
        mad.wide.u32(address, at, 4, base);
        st.global.f32([address], value);
    }

    fn load_word(value: u32, base: u64, at: u32) {
        let address: u64;
        mad.wide.u32(address, at, 4, base);
        ld.global.u32(value, [address]);
    }

    fn store_word(base: u64, at: u32, value: u32) {
        let address: u64;
        mad.wide.u32(address, at, 4, base);
        st.global.u32([address], value);
    }

    /// `pointer` moved to this block's case: `ctaid.y * stride` bytes on.
    fn of_case(pointer: u64, stride: u32) {
        let case: u32;
        mov.u32(case, ctaid.y);
        mad.wide.u32(pointer, case, stride, pointer);
    }

    /// `pointer` moved to this block's case in page-locked memory of `words` words a case.
    fn of_case_words(pointer: u64, words: u32) {
        let (case, bytes): (u32, u32);
        mov.u32(case, ctaid.y);
        shl.b32(bytes, words, 2);
        mad.wide.u32(pointer, case, bytes, pointer);
    }

    /// Whether this block's case is `ACTIVE`, by its flags at `flags`, already moved to the case.
    fn inactive(off: pred, flags: u64) {
        let word: u32;
        ld.global.u32(word, [flags]);
        and.b32(word, word, ACTIVE);
        setp.eq.u32(off, word, 0);
    }

    /// Sets each case's flags to its mask's bits at `base`, with `ACTIVE` where its word of `bits`
    /// for this launch is not zero: the word `clock % slots` of its `slots` words. A thread a case.
    pub unsafe extern "ptx-kernel" fn arm(
        flags: *mut u32,
        base: *const u32,
        bits: *const u32,
        clock: *const u32,
        slots: u32,
        case_stride: u32,
    ) {
        let (f, b, w, slot, word): (u64, u64, u64, u32, u32);
        mov.u64(f, flags);
        of_case(f, case_stride);
        mov.u64(b, base);
        of_case(b, case_stride);
        mov.u64(w, bits);
        of_case_words(w, slots);
        ld.global.u32(slot, [clock]);
        rem.u32(slot, slot, slots);
        load_word(word, w, slot);
        let (mask, on): (u32, u32);
        ld.global.u32(mask, [b]);
        let active: pred;
        setp.ne.u32(active, word, 0);
        selp.u32(on, ACTIVE, 0, active);
        or.b32(mask, mask, on);
        st.global.u32([f], mask);
    }

    /// `step::device::gather` for each case: the tokens and labels of the case's ring slot of the
    /// clock to its own, and from the first thread the slot and its AdamW rate and corrections.
    pub unsafe extern "ptx-kernel" fn gather(
        tokens: *mut u32,
        labels: *mut u32,
        now: *mut u32,
        coefficients: *mut f32,
        ring: *const u32,
        schedule: *const f32,
        clock: *const u32,
        slots: u32,
        stride: u32,
        rows: u32,
        case_stride: u32,
    ) {
        let (i, slot, at, value, words): (u32, u32, u32, u32, u32);
        index(i);
        let past: pred;
        setp.ge.u32(past, i, rows);
        if past {
            ret();
        }
        let (t, l, n, c, r, s): (u64, u64, u64, u64, u64, u64);
        mov.u64(t, tokens);
        of_case(t, case_stride);
        mov.u64(l, labels);
        of_case(l, case_stride);
        mov.u64(n, now);
        of_case(n, case_stride);
        mov.u64(c, coefficients);
        of_case(c, case_stride);
        mul.lo.u32(words, slots, stride);
        shl.b32(words, words, 1);
        mov.u64(r, ring);
        of_case_words(r, words);
        mul.lo.u32(words, slots, 3);
        mov.u64(s, schedule);
        of_case_words(s, words);
        ld.global.u32(slot, [clock]);
        rem.u32(slot, slot, slots);
        // A slot holds its tokens, then its labels.
        mul.lo.u32(at, slot, stride);
        shl.b32(at, at, 1);
        add.u32(at, at, i);
        load_word(value, r, at);
        store_word(t, i, value);
        add.u32(at, at, stride);
        load_word(value, r, at);
        store_word(l, i, value);
        let first: pred;
        setp.ne.u32(first, i, 0);
        if first {
            ret();
        }
        st.global.u32([n], slot);
        let coefficient: f32;
        let k: u32;
        mul.lo.u32(at, slot, 3);
        mov.u32(k, 0);
        for _ in 0..3 {
            load(coefficient, s, at);
            store(c, k, coefficient);
            add.u32(at, at, 1);
            add.u32(k, k, 1);
        }
    }

    /// `step::device::keep` for each active case: its per-row losses to its ring slot.
    pub unsafe extern "ptx-kernel" fn keep(
        out: *mut f32,
        losses: *const f32,
        now: *const u32,
        flags: *const u32,
        slots: u32,
        stride: u32,
        rows: u32,
        case_stride: u32,
    ) {
        let (i, slot, at, words): (u32, u32, u32, u32);
        index(i);
        let past: pred;
        setp.ge.u32(past, i, rows);
        if past {
            ret();
        }
        let (o, l, n, f): (u64, u64, u64, u64);
        mov.u64(f, flags);
        of_case(f, case_stride);
        let off: pred;
        inactive(off, f);
        if off {
            ret();
        }
        mov.u64(l, losses);
        of_case(l, case_stride);
        mov.u64(n, now);
        of_case(n, case_stride);
        mul.lo.u32(words, slots, stride);
        mov.u64(o, out);
        of_case_words(o, words);
        ld.global.u32(slot, [n]);
        mad.lo.u32(at, slot, stride, i);
        let value: f32;
        load(value, l, i);
        store(o, at, value);
    }

    /// `step::device::clip` for each active case, a thread each: the FP64 norm of its `count`
    /// frequency gradients, added in order, divides them when it is finite and above one, and its
    /// slot's flag says whether it is nonfinite.
    pub unsafe extern "ptx-kernel" fn clip(
        gradient: *mut f32,
        out: *mut u32,
        now: *const u32,
        flags: *const u32,
        slots: u32,
        count: u32,
        case_stride: u32,
    ) {
        let (gr, o, n, f): (u64, u64, u64, u64);
        mov.u64(f, flags);
        of_case(f, case_stride);
        let off: pred;
        inactive(off, f);
        if off {
            ret();
        }
        mov.u64(gr, gradient);
        of_case(gr, case_stride);
        mov.u64(n, now);
        of_case(n, case_stride);
        mov.u64(o, out);
        of_case_words(o, slots);
        let (i, slot, flag): (u32, u32, u32);
        let (sum, wide, norm): (f64, f64, f64);
        let (g, divisor): (f32, f32);
        let (more, finite, large): (pred, pred, pred);
        mov.f64(sum, 0f64);
        mov.u32(i, 0);
        label(square);
        load(g, gr, i);
        cvt.f64.f32(wide, g);
        mul.rn.f64(wide, wide, wide);
        add.rn.f64(sum, sum, wide);
        add.u32(i, i, 1);
        setp.lt.u32(more, i, count);
        if more {
            bra(square);
        }
        sqrt.rn.f64(norm, sum);
        setp.le.f64(finite, norm, 1.7976931348623157e308f64);
        selp.u32(flag, 0, 1, finite);
        ld.global.u32(slot, [n]);
        store_word(o, slot, flag);
        setp.gt.f64(large, norm, 1f64);
        and.pred(large, large, finite);
        if !large {
            ret();
        }
        cvt.rn.f32.f64(divisor, norm);
        mov.u32(i, 0);
        label(scale);
        load(g, gr, i);
        div.rn.f32(g, g, divisor);
        store(gr, i, g);
        add.u32(i, i, 1);
        setp.lt.u32(more, i, count);
        if more {
            bra(scale);
        }
    }

    /// `step::device::adamw` for each active case, instruction for instruction.
    pub unsafe extern "ptx-kernel" fn adamw(
        weights: *mut f32,
        first: *mut f32,
        second: *mut f32,
        gradient: *const f32,
        coefficients: *const f32,
        flags: *const u32,
        count: u32,
        decay: f32,
        case_stride: u32,
    ) {
        let i: u32;
        index(i);
        let past: pred;
        setp.ge.u32(past, i, count);
        if past {
            ret();
        }
        let (w, m1, m2, gr, address, f): (u64, u64, u64, u64, u64, u64);
        mov.u64(f, flags);
        of_case(f, case_stride);
        let off: pred;
        inactive(off, f);
        if off {
            ret();
        }
        mov.u64(w, weights);
        of_case(w, case_stride);
        mov.u64(m1, first);
        of_case(m1, case_stride);
        mov.u64(m2, second);
        of_case(m2, case_stride);
        mov.u64(gr, gradient);
        of_case(gr, case_stride);
        let (rate, correction1, correction2): (f32, f32, f32);
        mov.u64(address, coefficients);
        of_case(address, case_stride);
        ld.global.f32(rate, [address]);
        add.u64(address, address, 4);
        ld.global.f32(correction1, [address]);
        add.u64(address, address, 4);
        ld.global.f32(correction2, [address]);
        let (p, m, v, g, scratch, scale): (f32, f32, f32, f32, f32, f32);
        load(p, w, i);
        load(m, m1, i);
        load(v, m2, i);
        load(g, gr, i);
        sub.rn.f32(scratch, g, m);
        fma.rn.f32(m, 0.1, scratch, m);
        mul.rn.f32(scratch, g, g);
        mul.rn.f32(v, v, 0.98);
        fma.rn.f32(v, 0.02, scratch, v);
        store(m1, i, m);
        store(m2, i, v);
        sqrt.rn.f32(scratch, v);
        div.rn.f32(scratch, scratch, correction2);
        add.rn.f32(scratch, scratch, 1e-8);
        div.rn.f32(scale, rate, correction1);
        mul.rn.f32(m, m, scale);
        div.rn.f32(m, m, scratch);
        mul.rn.f32(scale, rate, decay);
        sub.rn.f32(scale, 1.0, scale);
        mul.rn.f32(p, p, scale);
        sub.rn.f32(p, p, m);
        store(w, i, p);
    }

    /// Moves the batch's launch counter on. One thread.
    pub unsafe extern "ptx-kernel" fn advance(clock: *mut u32) {
        let tick: u32;
        ld.global.u32(tick, [clock]);
        add.u32(tick, tick, 1);
        st.global.u32([clock], tick);
    }

    /// Copies `count` words of each active case from `from` to `to`, both in its memory.
    pub unsafe extern "ptx-kernel" fn copy(
        to: *mut u32,
        from: *const u32,
        flags: *const u32,
        count: u32,
        case_stride: u32,
    ) {
        let i: u32;
        index(i);
        let past: pred;
        setp.ge.u32(past, i, count);
        if past {
            ret();
        }
        let (t, s, f): (u64, u64, u64);
        mov.u64(f, flags);
        of_case(f, case_stride);
        let off: pred;
        inactive(off, f);
        if off {
            ret();
        }
        mov.u64(t, to);
        of_case(t, case_stride);
        mov.u64(s, from);
        of_case(s, case_stride);
        let value: u32;
        load_word(value, s, i);
        store_word(t, i, value);
    }

    /// The `count` predictions and losses of each active case, from its memory to page-locked
    /// memory of `count` words of each a case.
    pub unsafe extern "ptx-kernel" fn export(
        predictions: *mut u32,
        losses: *mut f32,
        from_predictions: *const u32,
        from_losses: *const f32,
        flags: *const u32,
        count: u32,
        case_stride: u32,
    ) {
        let i: u32;
        index(i);
        let past: pred;
        setp.ge.u32(past, i, count);
        if past {
            ret();
        }
        let (p, l, fp, fl, f): (u64, u64, u64, u64, u64);
        mov.u64(f, flags);
        of_case(f, case_stride);
        let off: pred;
        inactive(off, f);
        if off {
            ret();
        }
        mov.u64(fp, from_predictions);
        of_case(fp, case_stride);
        mov.u64(fl, from_losses);
        of_case(fl, case_stride);
        mov.u64(p, predictions);
        of_case_words(p, count);
        mov.u64(l, losses);
        of_case_words(l, count);
        let (word, value): (u32, f32);
        load_word(word, fp, i);
        store_word(p, i, word);
        load(value, fl, i);
        store(l, i, value);
    }
}
