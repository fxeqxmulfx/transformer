//! Dynamic-width RMS and residual operations for Capri's real stream.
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

    // A warp owns one row. ReLU after RMS uses the signs of the original row.
    #[instances((false, false), (false, true), (true, false), (true, true))]
    pub unsafe extern "ptx-kernel" fn rms<const BACK: bool, const RELU: bool>(
        out: *mut f32,
        x: *const f32,
        dy: *const f32,
        width: u32,
        reciprocal_width: f32,
    ) {
        let (row, lane, col, base, at): (u32, u32, u32, u32, u32);
        mov.u32(row, ctaid.x);
        mov.u32(lane, tid.x);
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
        if BACK {
            load(gradient, dy, at);
            if RELU {
                relu_adjoint(gradient, value);
            }
            neg.f32(value, value);
            fma.rn.f32(value, value, dot, gradient);
        } else if RELU {
            max.f32(value, value, 0.0);
        }
        mul.rn.f32(value, value, inverse);
        store(out, at, value);
        add.u32(col, col, 32);
        bra(write);
    }
}
