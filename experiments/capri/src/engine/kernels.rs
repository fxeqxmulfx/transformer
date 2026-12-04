//! Dynamic-width RMS, residual and AdamW operations for Capri's real stream.
//! The positive-epsilon RMS adjoint follows the Rotate90 mask kernels.
#[kernite_macros::kernels]
pub mod device {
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

    fn index(i: u32) {
        let (block, lane, size): (u32, u32, u32);
        mov.u32(block, ctaid.x);
        mov.u32(lane, tid.x);
        mov.u32(size, ntid.x);
        mad.lo.u32(i, block, size, lane);
    }

    pub unsafe extern "ptx-kernel" fn add_position(
        rows: *mut f32,
        table: *const f32,
        stride: u32,
        count: u32,
    ) {
        let (i, position): (u32, u32);
        let past: pred;
        index(i);
        setp.ge.u32(past, i, count);
        if past {
            ret();
        }
        rem.u32(position, i, stride);
        let (a, p): (f32, f32);
        load(a, rows, i);
        load(p, table, position);
        add.rn.f32(a, a, p);
        store(rows, i, a);
    }

    pub unsafe extern "ptx-kernel" fn position_backward(
        dw: *mut f32,
        dx: *const f32,
        stride: u32,
        count: u32,
        parameters: u32,
    ) {
        let (i, at): (u32, u32);
        let past: pred;
        index(i);
        setp.ge.u32(past, i, parameters);
        if past {
            ret();
        }
        let (sum, value): (f32, f32);
        mov.f32(sum, 0.0);
        setp.ge.u32(past, i, stride);
        if past {
            store(dw, i, sum);
            ret();
        }
        mov.u32(at, i);
        label(batch);
        load(value, dx, at);
        add.rn.f32(sum, sum, value);
        add.u32(at, at, stride);
        setp.lt.u32(past, at, count);
        if past {
            bra(batch);
        }
        store(dw, i, sum);
    }

    // The division grid uses the Rotate90 Fast second moment.
    #[instances(false, true)]
    pub unsafe extern "ptx-kernel" fn adamw<const FAST: bool>(
        weights: *mut f32,
        first: *mut f32,
        second: *mut f32,
        gradient: *const f32,
        count: u32,
        rate: f32,
        decay: f32,
        correction1: f32,
        correction2: f32,
    ) {
        let i: u32;
        index(i);
        let past: pred;
        setp.ge.u32(past, i, count);
        if past {
            ret();
        }
        let (p, m, v, g, scratch, scale): (f32, f32, f32, f32, f32, f32);
        load(p, weights, i);
        load(m, first, i);
        load(v, second, i);
        load(g, gradient, i);
        sub.rn.f32(scratch, g, m);
        fma.rn.f32(m, 0.1, scratch, m);
        mul.rn.f32(scratch, g, g);
        if FAST {
            mul.rn.f32(v, v, 0.98);
            fma.rn.f32(v, 0.02, scratch, v);
        } else {
            mul.rn.f32(v, v, 0.95);
            fma.rn.f32(v, 0.05, scratch, v);
        }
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

    fn warp_sum(value: f32) {
        let peer: f32;
        for bit in 0..5 {
            shfl.sync.bfly.b32(peer, value, 1 << bit, 31, 0xffffffff);
            add.rn.f32(value, value, peer);
        }
    }

    pub unsafe extern "ptx-kernel" fn clear_adjoint_rows(
        out: *mut f32,
        count: u32,
        active: u32,
        capacity: u32,
    ) {
        let (i, step, row, at): (u32, u32, u32, u32);
        index(i);
        let valid: pred;
        setp.lt.u32(valid, i, count);
        if valid {
            div.u32(step, i, active);
            rem.u32(row, i, active);
            mad.lo.u32(at, step, capacity, row);
            let zero: f32;
            mov.f32(zero, 0.0);
            store(out, at, zero);
        }
    }

    // Select packed Q/K/V columns. The adjoint zeroes the unused columns of
    // each branch so both matrix products retain the original layout.
    #[instances(false, true)]
    pub unsafe extern "ptx-kernel" fn qkv_inputs<const BACK: bool>(
        combined: *mut f32,
        raw: *mut f32,
        normalized: *mut f32,
        parts: u32,
        width: u32,
        count: u32,
    ) {
        let (i, part, bit): (u32, u32, u32);
        index(i);
        let past: pred;
        setp.ge.u32(past, i, count);
        if past {
            ret();
        }
        div.u32(part, i, width);
        rem.u32(part, part, 3);
        shr.u32(bit, parts, part);
        and.b32(bit, bit, 1);
        let take_norm: pred;
        setp.ne.u32(take_norm, bit, 0);
        let (value, a, b): (f32, f32, f32);
        if BACK {
            load(value, combined, i);
            selp.f32(a, 0.0, value, take_norm);
            selp.f32(b, value, 0.0, take_norm);
            store(raw, i, a);
            store(normalized, i, b);
        } else {
            load(a, raw, i);
            load(b, normalized, i);
            selp.f32(value, b, a, take_norm);
            store(combined, i, value);
        }
    }

    // Forward computes x + gain * branch. Backward to the branch is gain * upstream.
    #[instances(false, true)]
    pub unsafe extern "ptx-kernel" fn residual<const BACK: bool>(
        out: *mut f32,
        x: *const f32,
        branch: *const f32,
        gain: f32,
        count: u32,
    ) {
        let i: u32;
        index(i);
        let past: pred;
        setp.ge.u32(past, i, count);
        if past {
            ret();
        }
        let (a, b): (f32, f32);
        load(a, x, i);
        if BACK {
            mul.rn.f32(a, a, gain);
        } else {
            load(b, branch, i);
            fma.rn.f32(a, gain, b, a);
        }
        store(out, i, a);
    }

    fn relu_adjoint(g: f32, x: f32) {
        let positive: pred;
        setp.gt.f32(positive, x, 0.0);
        selp.f32(g, g, 0.0, positive);
    }

    fn silu_value(value: f32, gate: f32, x: f32) {
        let (exponential, denominator): (f32, f32);
        let positive: pred;
        abs.f32(exponential, x);
        mul.rn.f32(exponential, exponential, -1.4426950408889634);
        ex2.approx.ftz.f32(exponential, exponential);
        add.rn.f32(denominator, exponential, 1.0);
        setp.ge.f32(positive, x, 0.0);
        selp.f32(gate, 1.0, exponential, positive);
        div.rn.f32(gate, gate, denominator);
        mul.rn.f32(value, x, gate);
    }

    fn qk_column(at: u32, base: u32, col: u32, width: u32, head_width: u32) {
        let (part, coordinate): (u32, u32);
        div.u32(part, col, head_width);
        rem.u32(coordinate, col, head_width);
        mad.lo.u32(at, part, width, base);
        add.u32(at, at, coordinate);
    }

    // One warp reduces the concatenated projected Q and K for one token
    // and head. The value projection stays on its own path.
    #[instances(false, true)]
    pub unsafe extern "ptx-kernel" fn joint_qk<const BACK: bool>(
        out: *mut f32,
        x: *const f32,
        dy: *const f32,
        heads: u32,
        head_width: u32,
        reciprocal_pair_width: f32,
    ) {
        let (i, head, row, lane, width, base, pair_width, col, at): (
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
        index(i);
        shr.u32(i, i, 5);
        div.u32(row, i, heads);
        rem.u32(head, i, heads);
        mov.u32(lane, tid.x);
        and.b32(lane, lane, 31);
        mul.lo.u32(width, heads, head_width);
        mul.lo.u32(base, row, 3);
        mul.lo.u32(base, base, width);
        mad.lo.u32(base, head, head_width, base);
        mul.lo.u32(pair_width, head_width, 2);
        mov.u32(col, lane);
        let (square, dot, value, gradient): (f32, f32, f32, f32);
        mov.f32(square, 0.0);
        mov.f32(dot, 0.0);
        let done: pred;
        label(reduce_pair);
        setp.ge.u32(done, col, pair_width);
        if done {
            bra(pair_summed);
        }
        qk_column(at, base, col, width, head_width);
        load(value, x, at);
        fma.rn.f32(square, value, value, square);
        if BACK {
            load(gradient, dy, at);
            fma.rn.f32(dot, value, gradient, dot);
        }
        add.u32(col, col, 32);
        bra(reduce_pair);
        label(pair_summed);
        warp_sum(square);
        fma.rn.f32(
            square,
            square,
            reciprocal_pair_width,
            0.00000011920928955078125,
        );
        let inverse: f32;
        sqrt.rn.f32(inverse, square);
        div.rn.f32(inverse, 1.0, inverse);
        if BACK {
            warp_sum(dot);
            mul.rn.f32(dot, dot, reciprocal_pair_width);
            div.rn.f32(dot, dot, square);
        }
        mov.u32(col, lane);
        label(write_pair);
        setp.ge.u32(done, col, pair_width);
        if done {
            ret();
        }
        qk_column(at, base, col, width, head_width);
        load(value, x, at);
        if BACK {
            load(gradient, dy, at);
            neg.f32(value, value);
            fma.rn.f32(value, value, dot, gradient);
        }
        mul.rn.f32(value, value, inverse);
        store(out, at, value);
        add.u32(col, col, 32);
        bra(write_pair);
    }

    // A warp owns one row, and a block holds `ntid.x / 32` rows, all of them in the input.
    // ReLU after RMS uses the signs of the original row.
    #[instances((false, false, false, false), (false, true, false, false),
        (true, false, false, false), (true, true, false, false),
        (false, true, true, false), (true, true, true, false),
        (false, false, false, true), (true, false, false, true))]
    pub unsafe extern "ptx-kernel" fn rms<
        const BACK: bool,
        const RELU: bool,
        const AFTER_RELU: bool,
        const SILU: bool,
    >(
        out: *mut f32,
        x: *const f32,
        dy: *const f32,
        width: u32,
        reciprocal_width: f32,
    ) {
        let (row, lane, col, base, at): (u32, u32, u32, u32, u32);
        let (block, rows): (u32, u32);
        mov.u32(block, ctaid.x);
        mov.u32(rows, ntid.x);
        shr.u32(rows, rows, 5);
        mov.u32(lane, tid.x);
        shr.u32(row, lane, 5);
        mad.lo.u32(row, block, rows, row);
        and.b32(lane, lane, 31);
        mul.lo.u32(base, row, width);
        mov.u32(col, lane);
        let (square, dot, value, gradient): (f32, f32, f32, f32);
        let done: pred;
        mov.f32(square, 0.0);
        mov.f32(dot, 0.0);
        label(reduce);
        setp.ge.u32(done, col, width);
        if done {
            bra(summed);
        }
        add.u32(at, base, col);
        load(value, x, at);
        if AFTER_RELU {
            max.f32(value, value, 0.0);
        }
        if SILU {
            let (x_i, gate): (f32, f32);
            mov.f32(x_i, value);
            silu_value(value, gate, x_i);
        }
        fma.rn.f32(square, value, value, square);
        if BACK {
            load(gradient, dy, at);
            if RELU {
                relu_adjoint(gradient, value);
            }
            fma.rn.f32(dot, value, gradient, dot);
        }
        add.u32(col, col, 32);
        bra(reduce);

        label(summed);
        warp_sum(square);
        fma.rn.f32(square, square, reciprocal_width, 1e-5);
        let inverse: f32;
        sqrt.rn.f32(inverse, square);
        div.rn.f32(inverse, 1.0, inverse);
        if BACK {
            warp_sum(dot);
            mul.rn.f32(dot, dot, reciprocal_width);
            div.rn.f32(dot, dot, square);
        }
        mov.u32(col, lane);
        label(write);
        setp.ge.u32(done, col, width);
        if done {
            ret();
        }
        add.u32(at, base, col);
        load(value, x, at);
        let (x_i, gate): (f32, f32);
        if SILU {
            mov.f32(x_i, value);
            silu_value(value, gate, x_i);
        }
        if BACK {
            load(gradient, dy, at);
            if RELU {
                relu_adjoint(gradient, value);
            }
            if AFTER_RELU {
                max.f32(value, value, 0.0);
            }
            neg.f32(value, value);
            fma.rn.f32(value, value, dot, gradient);
            if SILU {
                let slope: f32;
                sub.rn.f32(slope, 1.0, gate);
                fma.rn.f32(slope, x_i, slope, 1.0);
                mul.rn.f32(slope, slope, gate);
                mul.rn.f32(value, value, slope);
            }
        } else if RELU {
            max.f32(value, value, 0.0);
        }
        mul.rn.f32(value, value, inverse);
        store(out, at, value);
        add.u32(col, col, 32);
        bra(write);
    }
}
