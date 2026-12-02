//! Convert the pinned log(N)/d attention to the SSMax gain in arXiv:2501.19399, `eq:ssmax_impl`.
#[kernite_macros::kernels]
pub(super) mod device {
    /// Threads of a `backward` block.
    pub const THREADS: usize = 256;
    /// Query elements a `backward` block stages in shared memory at a time.
    const CHUNK: usize = 2048;
    /// Elements a thread loads before it stores them, and the first warp before it adds them.
    const STAGE: usize = CHUNK / THREADS;

    fn load(value: f32, base: u64, index: u32) {
        let address: u64;
        mad.wide.u32(address, index, 4, base);
        ld.global.f32(value, [address]);
    }

    fn store(base: u64, index: u32, value: f32) {
        let address: u64;
        mad.wide.u32(address, index, 4, base);
        st.global.f32([address], value);
    }

    /// Multiply Q by s * sqrt(d) after Q/K normalization and rotation.
    pub unsafe extern "ptx-kernel" fn forward(
        output: *mut f32,
        rotated: *const f32,
        scales: *const f32,
        row_width: u32,
        head_width: u32,
        root_d: f32,
        count: u32,
    ) {
        let (block, lane, threads, i, stride, col, head): (u32, u32, u32, u32, u32, u32, u32);
        mov.u32(block, ctaid.x);
        mov.u32(lane, tid.x);
        mov.u32(threads, ntid.x);
        mad.lo.u32(i, block, threads, lane);
        let past: pred;
        setp.ge.u32(past, i, count);
        if past {
            ret();
        }
        mul.lo.u32(stride, row_width, 3);
        rem.u32(col, i, stride);
        let (value, s): (f32, f32);
        load(value, rotated, i);
        let query: pred;
        setp.lt.u32(query, col, row_width);
        if query {
            div.u32(head, col, head_width);
            load(s, scales, head);
            mul.rn.f32(s, s, root_d);
            mul.rn.f32(value, value, s);
        }
        store(output, i, value);
    }

    /// One block of `THREADS` per head. Write ds and return dQ in place while retaining dK/dV.
    ///
    /// Lane `l` of the first warp adds the products of query elements `l`, `l + 32`, ...
    /// in that order, one fused multiply-add each, then the lanes add their sums by a
    /// butterfly. The whole block reads `CHUNK` elements at a time, scales dQ in place
    /// and stages the elements in shared memory; the first warp then adds their products.
    /// `D`, the head width, is a power of two.
    #[instances(16, 32, 128)]
    pub unsafe extern "ptx-kernel" fn backward<const D: usize>(
        ds: *mut f32,
        gradient: *mut f32,
        rotated: *const f32,
        scales: *const f32,
        row_width: u32,
        root_d: f32,
        query_count: u32,
    ) {
        let staged: shared<[f32; 2 * CHUNK], 16>;
        let (head, t, base, stride, e): (u32, u32, u32, u32, u32);
        let (row, col, slot, left): (u32, u32, u32, u32);
        mov.u32(head, ctaid.x);
        mov.u32(t, tid.x);
        mul.lo.u32(stride, row_width, 3);
        let (s, sum, scaled): (f32, f32, f32);
        load(s, scales, head);
        mul.rn.f32(s, s, root_d);
        mov.f32(sum, 0.0);
        mov.u32(slot, staged);
        mad.lo.u32(slot, t, 4, slot);
        let (g, q): ([f32; STAGE], [f32; STAGE]);
        let at: [u32; STAGE];
        let ok: [pred; STAGE];
        let (past, idle): (pred, pred);
        setp.ge.u32(idle, t, 32);
        mov.u32(base, 0);
        label(chunks);
        setp.ge.u32(past, base, query_count);
        if past {
            bra(summed);
        }
        for k in 0..STAGE {
            add.u32(e, base, t);
            add.u32(e, e, THREADS * k);
            setp.lt.u32(ok[k], e, query_count);
            div.u32(row, e, D);
            and.b32(col, e, D - 1);
            mad.lo.u32(at[k], head, D, col);
            mad.lo.u32(at[k], row, stride, at[k]);
            if ok[k] {
                load(g[k], gradient, at[k]);
                load(q[k], rotated, at[k]);
            }
        }
        for k in 0..STAGE {
            if ok[k] {
                mul.rn.f32(scaled, g[k], s);
                store(gradient, at[k], scaled);
                st.shared.f32([slot + 4 * THREADS * k], g[k]);
                st.shared.f32([slot + 4 * (CHUNK + THREADS * k)], q[k]);
            }
        }
        bar.sync(0);
        if idle {
            bra(added);
        }
        sub.u32(left, query_count, base);
        max.u32(left, left, t);
        sub.u32(left, left, t);
        for batch in 0..CHUNK / (32 * STAGE) {
            for k in 0..STAGE {
                let j = batch * STAGE + k;
                setp.gt.u32(ok[k], left, 32 * j);
                if ok[k] {
                    ld.shared.f32(g[k], [slot + 128 * j]);
                    ld.shared.f32(q[k], [slot + 4 * CHUNK + 128 * j]);
                }
            }
            for k in 0..STAGE {
                if ok[k] {
                    fma.rn.f32(sum, g[k], q[k], sum);
                }
            }
        }
        label(added);
        bar.sync(0);
        add.u32(base, base, CHUNK);
        bra(chunks);

        label(summed);
        let peer: f32;
        for bit in 0..5 {
            shfl.sync.bfly.b32(peer, sum, 1 << bit, 31, 0xffffffff);
            add.rn.f32(sum, sum, peer);
        }
        let first: pred;
        setp.eq.u32(first, t, 0);
        if first {
            mul.rn.f32(sum, sum, root_d);
            store(ds, head, sum);
        }
    }
}

#[cfg(test)]
mod tests;
