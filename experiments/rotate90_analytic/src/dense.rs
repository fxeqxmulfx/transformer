//! Kernite kernels for the dense Rotate90 models and the scalar residual gain.
#[kernite_macros::kernels]
pub mod kernels {
    fn read(v: f32, base: u64, i: u32) {
        let address: u64;
        mad.wide.u32(address, i, 4, base);
        ld.global.f32(v, [address]);
    }
    fn write(base: u64, i: u32, v: f32) {
        let address: u64;
        mad.wide.u32(address, i, 4, base);
        st.global.f32([address], v);
    }
    fn index(i: u32) {
        let (block, lane, threads): (u32, u32, u32);
        mov.u32(block, ctaid.x);
        mov.u32(lane, tid.x);
        mov.u32(threads, ntid.x);
        mad.lo.u32(i, block, threads, lane);
    }
    fn warp_sum(x: f32) {
        let peer: f32;
        for j in 0..5 {
            shfl.sync.bfly.b32(peer, x, 1 << j, 31, 0xffffffff);
            add.rn.f32(x, x, peer);
        }
    }

    /// The sum over the lanes of a warp, whose halves of 64 bits go through the shuffle apart.
    fn warp_sum64(x: f64) {
        let (low, high, other_low, other_high): (u32, u32, u32, u32);
        let peer: f64;
        for j in 0..5 {
            mov.b64((low, high), x);
            shfl.sync.bfly.b32(other_low, low, 1 << j, 31, 0xffffffff);
            shfl.sync.bfly.b32(other_high, high, 1 << j, 31, 0xffffffff);
            mov.b64(peer, (other_low, other_high));
            add.rn.f64(x, x, peer);
        }
    }

    /// Round a forward operand to BF16 and store its exact value as FP32 for SGEMM.
    pub unsafe extern "ptx-kernel" fn round_bf16(dst: *mut f32, src: *const f32, count: u32) {
        let i: u32;
        index(i);
        let past: pred;
        setp.ge.u32(past, i, count);
        if past {
            ret();
        }
        let value: f32;
        let rounded: bf16;
        read(value, src, i);
        cvt.rn.bf16.f32(rounded, value);
        cvt.f32.bf16(value, rounded);
        write(dst, i, value);
    }

    pub unsafe extern "ptx-kernel" fn sgd(
        params: *mut f32,
        grad: *const f32,
        count: u32,
        rate: f32,
    ) {
        let i: u32;
        index(i);
        let past: pred;
        setp.ge.u32(past, i, count);
        if past {
            ret();
        }
        let (param, gradient): (f32, f32);
        read(param, params, i);
        read(gradient, grad, i);
        neg.f32(gradient, gradient);
        fma.rn.f32(param, rate, gradient, param);
        write(params, i, param);
    }

    /// Argand's `real_readout` on the real sum already computed by the interleaved dot product.
    pub unsafe extern "ptx-kernel" fn half_readout(dst: *mut f32, src: *const f32, count: u32) {
        let i: u32;
        index(i);
        let past: pred;
        setp.ge.u32(past, i, count);
        if past {
            ret();
        }
        let value: f32;
        read(value, src, i);
        mul.rn.f32(value, value, 0.5);
        write(dst, i, value);
    }

    pub unsafe extern "ptx-kernel" fn gain_residual(
        dst: *mut f32,
        skip: *const f32,
        branch: *const f32,
        gain: *const f32,
        count: u32,
    ) {
        let i: u32;
        index(i);
        let past: pred;
        setp.ge.u32(past, i, count);
        if past {
            ret();
        }
        let (x, y, gamma): (f32, f32, f32);
        read(x, skip, i);
        read(y, branch, i);
        ld.global.f32(gamma, [gain]);
        fma.rn.f32(x, gamma, y, x);
        write(dst, i, x);
    }

    /// One warp per row computes dbranch = gamma * dresidual and its contribution to dgamma.
    pub unsafe extern "ptx-kernel" fn gain_backward(
        dbranch: *mut f32,
        partials: *mut f32,
        dresidual: *const f32,
        branch: *const f32,
        gain: *const f32,
        rows: u32,
    ) {
        let (i, row, lane, at): (u32, u32, u32, u32);
        index(i);
        shr.u32(row, i, 5);
        and.b32(lane, i, 31);
        let pred_: pred;
        setp.ge.u32(pred_, row, rows);
        if pred_ {
            ret();
        }
        let (gamma, dy, y, sum, dx): (f32, f32, f32, f32, f32);
        ld.global.f32(gamma, [gain]);
        mov.f32(sum, 0.0);
        mad.lo.u32(at, row, 128, lane);
        for j in 0..4 {
            read(dy, dresidual, at);
            read(y, branch, at);
            fma.rn.f32(sum, y, dy, sum);
            mul.rn.f32(dx, gamma, dy);
            write(dbranch, at, dx);
            add.u32(at, at, 32);
        }
        warp_sum(sum);
        setp.eq.u32(pred_, lane, 0);
        if pred_ {
            write(partials, row, sum);
        }
    }

    /// A single warp sums the row contributions for a minibatch of up to 512 equations.
    pub unsafe extern "ptx-kernel" fn gain_sum(dst: *mut f32, partials: *const f32, rows: u32) {
        let (lane, at): (u32, u32);
        mov.u32(lane, tid.x);
        let (sum, value): (f32, f32);
        let active: pred;
        mov.f32(sum, 0.0);
        for j in 0..16 {
            add.u32(at, lane, 32 * j);
            setp.lt.u32(active, at, rows);
            if active {
                read(value, partials, at);
                add.rn.f32(sum, sum, value);
            }
        }
        warp_sum(sum);
        setp.eq.u32(active, lane, 0);
        if active {
            st.global.f32([dst], sum);
        }
    }

    /// One warp per row. Backward computes inv * (g - y * mean(y*g)).
    #[instances((11, false), (11, true), (22, false), (22, true), (32, false), (32, true), (64, false), (64, true), (97, false), (97, true), (128, false), (128, true), (256, false), (256, true))]
    pub unsafe extern "ptx-kernel" fn norm<const WIDTH: usize, const BACK: bool>(
        dst: *mut f32,
        src: *const f32,
        grad: *const f32,
        rows: u32,
    ) {
        let (i, row, lane, at): (u32, u32, u32, u32);
        index(i);
        shr.u32(row, i, 5);
        and.b32(lane, i, 31);
        let past: pred;
        setp.ge.u32(past, row, rows);
        if past {
            ret();
        }
        let (x, g): ([f32; (WIDTH + 31) / 32], [f32; (WIDTH + 31) / 32]);
        let col: u32;
        let active: pred;
        let (ss, inv, dot, value): (f32, f32, f32, f32);
        mov.f32(ss, 0.0);
        mov.f32(dot, 0.0);
        mad.lo.u32(at, row, WIDTH, lane);
        for j in 0..(WIDTH + 31) / 32 {
            add.u32(col, lane, 32 * j);
            setp.lt.u32(active, col, WIDTH);
            mov.f32(x[j], 0.0);
            if BACK {
                mov.f32(g[j], 0.0);
            }
            if active {
                read(x[j], src, at);
                if BACK {
                    read(g[j], grad, at);
                }
            }
            fma.rn.f32(ss, x[j], x[j], ss);
            add.u32(at, at, 32);
        }
        warp_sum(ss);
        fma.rn.f32(ss, ss, 1.0 / (WIDTH as f32), 0.00001);
        sqrt.rn.f32(inv, ss);
        div.rn.f32(inv, 1.0, inv);
        // The squares of a finite row fit FP64 where their sum does not fit FP32. Its rows that
        // fit keep the bits of the sum in FP32.
        let lost: pred;
        setp.eq.f32(lost, inv, 0.0);
        if !lost {
            bra.uni(fits);
        }
        if true {
            let (sum, wide): (f64, f64);
            mov.f64(sum, 0f64);
            for j in 0..(WIDTH + 31) / 32 {
                cvt.f64.f32(wide, x[j]);
                fma.rn.f64(sum, wide, wide, sum);
            }
            warp_sum64(sum);
            fma.rn.f64(sum, sum, 1f64 / (WIDTH as f64), 0.00001f64);
            sqrt.rn.f64(sum, sum);
            div.rn.f64(sum, 1f64, sum);
            cvt.rn.f32.f64(inv, sum);
        }
        label(fits);
        for j in 0..(WIDTH + 31) / 32 {
            mul.rn.f32(x[j], x[j], inv);
            if BACK {
                fma.rn.f32(dot, x[j], g[j], dot);
            }
        }
        if BACK {
            warp_sum(dot);
            mul.rn.f32(dot, dot, 1.0 / (WIDTH as f32));
        }
        mad.lo.u32(at, row, WIDTH, lane);
        for j in 0..(WIDTH + 31) / 32 {
            if BACK {
                mul.rn.f32(value, x[j], dot);
                sub.rn.f32(value, g[j], value);
                mul.rn.f32(value, value, inv);
            } else {
                mov.f32(value, x[j]);
            }
            add.u32(col, lane, 32 * j);
            setp.lt.u32(active, col, WIDTH);
            if active {
                write(dst, at, value);
            }
            add.u32(at, at, 32);
        }
    }

    /// Forward forms x + scale * branch, with an optional ReLU on branch. Backward differentiates
    /// with respect to branch.
    #[instances((false, false), (false, true), (true, false), (true, true))]
    pub unsafe extern "ptx-kernel" fn scaled_residual<const BACK: bool, const RELU: bool>(
        dst: *mut f32,
        skip_or_upstream: *const f32,
        pre: *const f32,
        scale: f32,
        count: u32,
    ) {
        let i: u32;
        index(i);
        let past: pred;
        setp.ge.u32(past, i, count);
        if past {
            ret();
        }
        let (x, z): (f32, f32);
        read(x, skip_or_upstream, i);
        read(z, pre, i);
        if BACK {
            mul.rn.f32(x, x, scale);
            if RELU {
                let active: pred;
                setp.gt.f32(active, z, 0.0);
                selp.f32(x, x, 0.0, active);
            }
        } else {
            if RELU {
                max.f32(z, z, 0.0);
            }
            fma.rn.f32(x, scale, z, x);
        }
        write(dst, i, x);
    }

    /// grokking_abmod's dense ReLU uses the zero subgradient at the origin.
    #[instances(false, true)]
    pub unsafe extern "ptx-kernel" fn relu<const BACK: bool>(
        dst: *mut f32,
        src: *const f32,
        grad: *const f32,
        count: u32,
    ) {
        let i: u32;
        index(i);
        let past: pred;
        setp.ge.u32(past, i, count);
        if past {
            ret();
        }
        let (x, y, g): (f32, f32, f32);
        read(x, src, i);
        if BACK {
            let active: pred;
            setp.gt.f32(active, x, 0.0);
            read(g, grad, i);
            selp.f32(y, g, 0.0, active);
        } else {
            max.f32(y, x, 0.0);
        }
        write(dst, i, y);
    }

    #[instances(false, true)]
    pub unsafe extern "ptx-kernel" fn silu<const BACK: bool>(
        dst: *mut f32,
        src: *const f32,
        grad: *const f32,
        count: u32,
    ) {
        let i: u32;
        index(i);
        let past: pred;
        setp.ge.u32(past, i, count);
        if past {
            ret();
        }
        let (x, s, y, g): (f32, f32, f32, f32);
        read(x, src, i);
        mul.rn.f32(s, x, -1.4426950408889634);
        ex2.approx.f32(s, s);
        add.rn.f32(s, s, 1.0);
        div.rn.f32(s, 1.0, s);
        mul.rn.f32(y, x, s);
        if BACK {
            sub.rn.f32(x, 1.0, s);
            fma.rn.f32(y, y, x, s);
            read(g, grad, i);
            mul.rn.f32(y, y, g);
        }
        write(dst, i, y);
    }
}

#[cfg(test)]
mod stress;
#[cfg(test)]
mod tests;
