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

    /// One output per thread for narrow row-major products. Accumulate in the
    /// pinned SGEMM's k order and optionally round each factor to BF16 in registers.
    #[instances(false, true)]
    pub unsafe extern "ptx-kernel" fn narrow_mm<const ROUND: bool>(
        out: *mut f32,
        a: *const f32,
        b: *const f32,
        count: u32,
        n: u32,
        k: u32,
    ) {
        let (i, row, col, ia, ib, t): (u32, u32, u32, u32, u32, u32);
        let again: pred;
        index(i);
        setp.ge.u32(again, i, count);
        if again {
            ret();
        }
        div.u32(row, i, n);
        rem.u32(col, i, n);
        mul.lo.u32(ia, row, k);
        mov.u32(ib, col);
        mov.u32(t, 0);
        let (acc, x, y): (f32, f32, f32);
        mov.f32(acc, 0.0);
        label(step);
        read(x, a, ia);
        read(y, b, ib);
        if ROUND {
            let r: bf16;
            cvt.rn.bf16.f32(r, x);
            cvt.f32.bf16(x, r);
            cvt.rn.bf16.f32(r, y);
            cvt.f32.bf16(y, r);
        }
        fma.rn.f32(acc, x, y, acc);
        add.u32(ia, ia, 1);
        add.u32(ib, ib, n);
        add.u32(t, t, 1);
        setp.lt.u32(again, t, k);
        if again {
            bra(step);
        }
        write(out, i, acc);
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

    /// Reflect the quantized gradient about the FP32 gradient with one rounding.
    pub unsafe extern "ptx-kernel" fn reflect_gradient(
        reference: *mut f32,
        quantized: *const f32,
        count: u32,
    ) {
        let position: u32;
        index(position);
        let past: pred;
        setp.ge.u32(past, position, count);
        if past {
            ret();
        }
        let (center, estimate): (f32, f32);
        read(center, reference, position);
        read(estimate, quantized, position);
        neg.f32(estimate, estimate);
        fma.rn.f32(center, center, 2.0, estimate);
        write(reference, position, center);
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

    /// `ops::adamw` of the pinned grokking commit with its moments and epsilon as arguments, in the
    /// order of the fused stacks. `speed` is the rate over the bias correction of the first moment,
    /// `shrink` is one minus the rate times the decay, `root` the square root of the bias correction
    /// of the second moment, and `first_mix` and `second_mix` are one minus beta1 and beta2.
    pub unsafe extern "ptx-kernel" fn adamw(
        params: *mut f32,
        moments: *mut f32,
        variances: *mut f32,
        grad: *const f32,
        count: u32,
        speed: f32,
        shrink: f32,
        root: f32,
        first_mix: f32,
        beta2: f32,
        second_mix: f32,
        epsilon: f32,
    ) {
        let i: u32;
        index(i);
        let past: pred;
        setp.ge.u32(past, i, count);
        if past {
            ret();
        }
        let (p, m, v, g, z): (f32, f32, f32, f32, f32);
        read(p, params, i);
        read(m, moments, i);
        read(v, variances, i);
        read(g, grad, i);
        sub.rn.f32(z, g, m);
        fma.rn.f32(m, first_mix, z, m);
        mul.rn.f32(z, g, g);
        mul.rn.f32(v, v, beta2);
        fma.rn.f32(v, second_mix, z, v);
        write(moments, i, m);
        write(variances, i, v);
        sqrt.rn.f32(z, v);
        div.rn.f32(z, z, root);
        add.rn.f32(z, z, epsilon);
        mul.rn.f32(m, m, speed);
        div.rn.f32(m, m, z);
        mul.rn.f32(p, p, shrink);
        sub.rn.f32(p, p, m);
        write(params, i, p);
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
    #[instances((8, false), (8, true), (11, false), (11, true), (16, false), (16, true), (22, false), (22, true), (24, false), (24, true), (32, false), (32, true), (64, false), (64, true), (97, false), (97, true), (128, false), (128, true), (256, false), (256, true), (512, false), (512, true))]
    pub unsafe extern "ptx-kernel" fn norm<const WIDTH: usize, const BACK: bool>(
        dst: *mut f32,
        src: *const f32,
        grad: *const f32,
        rows: u32,
        epsilon: f64,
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
        let eps32: f32;
        cvt.rn.f32.f64(eps32, epsilon);
        fma.rn.f32(ss, ss, 1.0 / (WIDTH as f32), eps32);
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
            fma.rn.f64(sum, sum, 1f64 / (WIDTH as f64), epsilon);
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

    /// `ops::loss` of the pinned grokking commit, with another derivative at the target: one warp per
    /// row takes the loss, whether the first class with the largest score is the target, and the
    /// gradient of the mean cross-entropy. The share of the target less one has no digits in FP32
    /// once the loss is under 1e-7, so the derivative is minus the share of the other classes. The
    /// loss, the hit and the other derivatives have the bits of `ops::loss`.
    /// `CLASSES` is the vocabulary; at 97 this is the pinned kernel. Each lane holds every 32nd class
    /// of its row.
    #[instances(2, 4, 17, 97, 193)]
    pub unsafe extern "ptx-kernel" fn loss<const CLASSES: usize>(
        dlogits: *mut f32,
        losses: *mut f32,
        hits: *mut u32,
        logits: *const f32,
        targets: *const u32,
        batch: u32,
    ) {
        let (i, b, lane, at, target): (u32, u32, u32, u32, u32);
        let address: u64;
        index(i);
        shr.u32(b, i, 5);
        and.b32(lane, i, 31);
        let past: pred;
        setp.ge.u32(past, b, batch);
        if past {
            ret();
        }
        mad.wide.u32(address, b, 4, targets);
        ld.global.u32(target, [address]);
        let (v, p): ([f32; (CLASSES + 31) / 32], [f32; (CLASSES + 31) / 32]);
        let (max, peer, total, rest, part, chosen, n): (f32, f32, f32, f32, f32, f32, f32);
        let (cls, best, candidate): (u32, u32, u32);
        mov.f32(max, f32::NEG_INFINITY);
        mov.f32(chosen, 0.0);
        mov.u32(best, 0xffffffff);
        for j in 0..(CLASSES + 31) / 32 {
            add.u32(cls, lane, 32 * j);
            mov.f32(v[j], f32::NEG_INFINITY);
            setp.lt.u32(past, cls, CLASSES);
            if past {
                mad.lo.u32(at, b, CLASSES, cls);
                read(v[j], logits, at);
            }
            max.f32(max, max, v[j]);
        }
        for j in 0..5 {
            shfl.sync.bfly.b32(peer, max, 1 << j, 31, 0xffffffff);
            max.f32(max, max, peer);
        }
        mov.f32(total, 0.0);
        mov.f32(rest, 0.0);
        for j in 0..(CLASSES + 31) / 32 {
            sub.rn.f32(p[j], v[j], max);
            mul.rn.f32(p[j], p[j], 1.4426950408889634);
            ex2.approx.f32(p[j], p[j]);
            add.rn.f32(total, total, p[j]);
            add.u32(cls, lane, 32 * j);
            setp.eq.u32(past, cls, target);
            selp.f32(part, 0.0, p[j], past);
            add.rn.f32(rest, rest, part);
            if past {
                mov.f32(chosen, v[j]);
            }
            setp.eq.f32(past, v[j], max);
            if past {
                min.u32(best, best, cls);
            }
        }
        warp_sum(total);
        warp_sum(rest);
        warp_sum(chosen);
        for j in 0..5 {
            shfl.sync.bfly.b32(candidate, best, 1 << j, 31, 0xffffffff);
            min.u32(best, best, candidate);
        }
        cvt.rn.f32.u32(n, batch);
        div.rn.f32(rest, rest, total);
        neg.f32(rest, rest);
        for j in 0..(CLASSES + 31) / 32 {
            add.u32(cls, lane, 32 * j);
            setp.lt.u32(past, cls, CLASSES);
            if past {
                let is_target: pred;
                div.rn.f32(p[j], p[j], total);
                setp.eq.u32(is_target, cls, target);
                selp.f32(p[j], rest, p[j], is_target);
                div.rn.f32(p[j], p[j], n);
                mad.lo.u32(at, b, CLASSES, cls);
                write(dlogits, at, p[j]);
            }
        }
        setp.eq.u32(past, lane, 0);
        if past {
            lg2.approx.f32(total, total);
            mul.rn.f32(total, total, 0.6931471805599453);
            sub.rn.f32(chosen, max, chosen);
            add.rn.f32(total, total, chosen);
            write(losses, b, total);
            let hit: pred;
            setp.eq.u32(hit, best, target);
            selp.u32(best, 1, 0, hit);
            mad.wide.u32(address, b, 4, hits);
            st.global.u32([address], best);
        }
    }
}

#[cfg(test)]
mod stress;
#[cfg(test)]
mod tests;
