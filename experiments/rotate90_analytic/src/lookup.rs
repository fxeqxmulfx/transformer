//! Rotate90 lookup and its adjoint, adapted from fxeqxmulfx/grokking a9a22318,
//! rotate90_complex/src/infrastructure/rotate.rs. Width is a power of two.
#[kernite_macros::kernels]
pub mod kernels {
    fn load(x: f32, base: u64, i: u32) {
        let p: u64;
        mad.wide.u32(p, i, 4, base);
        ld.global.f32(x, [p]);
    }
    fn store(base: u64, i: u32, x: f32) {
        let p: u64;
        mad.wide.u32(p, i, 4, base);
        st.global.f32([p], x);
    }
    fn load_u(x: u32, base: u64, i: u32) {
        let p: u64;
        mad.wide.u32(p, i, 4, base);
        ld.global.u32(x, [p]);
    }
    fn index(i: u32) {
        let (b, t, n): (u32, u32, u32);
        mov.u32(b, ctaid.x);
        mov.u32(t, tid.x);
        mov.u32(n, ntid.x);
        mad.lo.u32(i, b, n, t);
    }
    pub unsafe extern "ptx-kernel" fn embed(
        y: *mut f32,
        numerator: *const f32,
        denominator: *const f32,
        tokens: *const u32,
        count: u32,
        log_width: u32,
    ) {
        let (i, row, col, a, b, at, mate, odd): (u32, u32, u32, u32, u32, u32, u32, u32);
        index(i);
        let past: pred;
        setp.ge.u32(past, i, count);
        if past {
            ret();
        }
        let (width, mask): (u32, u32);
        shl.b32(width, 1, log_width);
        sub.u32(mask, width, 1);
        shr.u32(row, i, log_width);
        and.b32(col, i, mask);
        mul.lo.u32(at, row, 2);
        load_u(a, tokens, at);
        add.u32(at, at, 1);
        load_u(b, tokens, at);
        mad.lo.u32(at, a, width, col);
        let (u, v): (f32, f32);
        load(u, numerator, at);
        xor.b32(mate, col, 1);
        mad.lo.u32(at, b, width, mate);
        load(v, denominator, at);
        and.b32(odd, col, 1);
        setp.eq.u32(past, odd, 0);
        if past {
            neg.f32(v, v);
        }
        add.rn.f32(u, u, v);
        store(y, i, u);
    }
    /// One warp per row returns the least class index attaining the largest logit.
    pub unsafe extern "ptx-kernel" fn predict(classes: *mut u32, logits: *const f32, rows: u32) {
        let (i, row, lane, base, at, cls, best, peer): (u32, u32, u32, u32, u32, u32, u32, u32);
        index(i);
        shr.u32(row, i, 5);
        and.b32(lane, i, 31);
        let (valid, take, equal, smaller): (pred, pred, pred, pred);
        setp.ge.u32(valid, row, rows);
        if valid {
            ret();
        }
        mul.lo.u32(base, row, 97);
        add.u32(at, base, lane);
        let (value, maximum): (f32, f32);
        load(maximum, logits, at);
        mov.u32(best, lane);
        for j in 1..4 {
            add.u32(cls, lane, 32 * j);
            setp.lt.u32(valid, cls, 97);
            if valid {
                add.u32(at, base, cls);
                load(value, logits, at);
                setp.gt.f32(take, value, maximum);
                selp.u32(best, cls, best, take);
                max.f32(maximum, maximum, value);
            }
        }
        for j in 0..5 {
            shfl.sync.bfly.b32(value, maximum, 1 << j, 31, 0xffffffff);
            shfl.sync.bfly.b32(peer, best, 1 << j, 31, 0xffffffff);
            setp.gt.f32(take, value, maximum);
            setp.eq.f32(equal, value, maximum);
            setp.lt.u32(smaller, peer, best);
            and.pred(equal, equal, smaller);
            or.pred(take, take, equal);
            selp.u32(best, peer, best, take);
            max.f32(maximum, maximum, value);
        }
        setp.eq.u32(valid, lane, 0);
        if valid {
            let addr: u64;
            mad.wide.u32(addr, row, 4, classes);
            st.global.u32([addr], best);
        }
    }

    /// Add the selected operand paths into their shared table, including when a=b.
    pub unsafe extern "ptx-kernel" fn embed_bwd(
        g: *mut f32,
        dx: *const f32,
        tokens: *const u32,
        batch: u32,
        log_width: u32,
        entries: u32,
        include_a: u32,
        include_b: u32,
    ) {
        let (i, word, col, row, a, b, at, mate, odd): (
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
        let yes: pred;
        setp.ge.u32(yes, i, entries);
        if yes {
            ret();
        }
        let (width, mask): (u32, u32);
        shl.b32(width, 1, log_width);
        sub.u32(mask, width, 1);
        shr.u32(word, i, log_width);
        and.b32(col, i, mask);
        xor.b32(mate, col, 1);
        and.b32(odd, col, 1);
        let (total, value): (f32, f32);
        let (use_a, omit_b): (pred, pred);
        setp.ne.u32(use_a, include_a, 0);
        setp.eq.u32(omit_b, include_b, 0);
        load(total, g, i);
        mov.u32(row, 0);
        label(iteration);
        mul.lo.u32(at, row, 2);
        load_u(a, tokens, at);
        add.u32(at, at, 1);
        load_u(b, tokens, at);
        setp.eq.u32(yes, a, word);
        and.pred(yes, yes, use_a);
        if yes {
            mad.lo.u32(at, row, width, col);
            load(value, dx, at);
            add.rn.f32(total, total, value);
        }
        setp.ne.u32(yes, b, word);
        or.pred(yes, yes, omit_b);
        if yes {
            bra(skip_b);
        }
        mad.lo.u32(at, row, width, mate);
        load(value, dx, at);
        setp.ne.u32(yes, odd, 0);
        if yes {
            neg.f32(value, value);
        }
        add.rn.f32(total, total, value);
        label(skip_b);
        add.u32(row, row, 1);
        setp.lt.u32(yes, row, batch);
        if yes {
            bra(iteration);
        }
        store(g, i, total);
    }
}

#[cfg(test)]
mod stress;
#[cfg(test)]
mod tests;
