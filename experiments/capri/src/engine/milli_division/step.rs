//! Kernels that keep an update of the division grid on the GPU, so that a captured graph can
//! replay it. A clock in the GPU's memory counts the updates; update `clock` reads its batch and
//! AdamW coefficients from slot `clock % slots` of page-locked memory, and leaves its losses and
//! its frequency-gradient flag there.
#[kernite_macros::kernels]
pub(super) mod device {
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

    /// Copies the tokens and labels of the slot of the clock to the engine's. The first thread
    /// also gives the kernels after it the slot and its AdamW rate and corrections.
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
    ) {
        let (i, slot, at, value): (u32, u32, u32, u32);
        index(i);
        let past: pred;
        setp.ge.u32(past, i, rows);
        if past {
            ret();
        }
        ld.global.u32(slot, [clock]);
        rem.u32(slot, slot, slots);
        // A slot holds its tokens, then its labels.
        mul.lo.u32(at, slot, stride);
        shl.b32(at, at, 1);
        add.u32(at, at, i);
        load_word(value, ring, at);
        store_word(tokens, i, value);
        add.u32(at, at, stride);
        load_word(value, ring, at);
        store_word(labels, i, value);
        let first: pred;
        setp.ne.u32(first, i, 0);
        if first {
            ret();
        }
        st.global.u32([now], slot);
        let coefficient: f32;
        let k: u32;
        mul.lo.u32(at, slot, 3);
        mov.u32(k, 0);
        for _ in 0..3 {
            load(coefficient, schedule, at);
            store(coefficients, k, coefficient);
            add.u32(at, at, 1);
            add.u32(k, k, 1);
        }
    }

    /// Keeps the per-row losses of this update in its slot, for the host to add up.
    pub unsafe extern "ptx-kernel" fn keep(
        out: *mut f32,
        losses: *const f32,
        now: *const u32,
        stride: u32,
        rows: u32,
    ) {
        let (i, slot, at): (u32, u32, u32);
        index(i);
        let past: pred;
        setp.ge.u32(past, i, rows);
        if past {
            ret();
        }
        ld.global.u32(slot, [now]);
        mad.lo.u32(at, slot, stride, i);
        let value: f32;
        load(value, losses, i);
        store(out, at, value);
    }

    /// LeRoPE §3.1's clipping group as the host clipped it: the FP64 norm of the `count`
    /// frequency gradients, added in order, divides them when it is finite and above one. The
    /// slot's flag says whether it is nonfinite. One thread.
    pub unsafe extern "ptx-kernel" fn clip(
        gradient: *mut f32,
        flags: *mut u32,
        now: *const u32,
        count: u32,
    ) {
        let (i, slot, flag): (u32, u32, u32);
        let (sum, wide, norm): (f64, f64, f64);
        let (g, divisor): (f32, f32);
        let (more, finite, large): (pred, pred, pred);
        mov.f64(sum, 0f64);
        mov.u32(i, 0);
        label(square);
        load(g, gradient, i);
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
        ld.global.u32(slot, [now]);
        store_word(flags, slot, flag);
        setp.gt.f64(large, norm, 1f64);
        and.pred(large, large, finite);
        if !large {
            ret();
        }
        cvt.rn.f32.f64(divisor, norm);
        mov.u32(i, 0);
        label(scale);
        load(g, gradient, i);
        div.rn.f32(g, g, divisor);
        store(gradient, i, g);
        add.u32(i, i, 1);
        setp.lt.u32(more, i, count);
        if more {
            bra(scale);
        }
    }

    /// The Fast AdamW of `engine::kernels::device::adamw`, instruction for instruction, with the
    /// rate and both corrections read from `coefficients`.
    pub unsafe extern "ptx-kernel" fn adamw(
        weights: *mut f32,
        first: *mut f32,
        second: *mut f32,
        gradient: *const f32,
        coefficients: *const f32,
        count: u32,
        decay: f32,
    ) {
        let i: u32;
        index(i);
        let past: pred;
        setp.ge.u32(past, i, count);
        if past {
            ret();
        }
        let (rate, correction1, correction2): (f32, f32, f32);
        let address: u64;
        mov.u64(address, coefficients);
        ld.global.f32(rate, [address]);
        add.u64(address, address, 4);
        ld.global.f32(correction1, [address]);
        add.u64(address, address, 4);
        ld.global.f32(correction2, [address]);
        let (p, m, v, g, scratch, scale): (f32, f32, f32, f32, f32, f32);
        load(p, weights, i);
        load(m, first, i);
        load(v, second, i);
        load(g, gradient, i);
        sub.rn.f32(scratch, g, m);
        fma.rn.f32(m, 0.1, scratch, m);
        mul.rn.f32(scratch, g, g);
        mul.rn.f32(v, v, 0.98);
        fma.rn.f32(v, 0.02, scratch, v);
        store(first, i, m);
        store(second, i, v);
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
        store(weights, i, p);
    }

    /// Moves the clock to the next update. One thread.
    pub unsafe extern "ptx-kernel" fn advance(clock: *mut u32) {
        let tick: u32;
        ld.global.u32(tick, [clock]);
        add.u32(tick, tick, 1);
        st.global.u32([clock], tick);
    }
}
