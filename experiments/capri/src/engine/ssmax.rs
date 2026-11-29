//! Convert the pinned log(N)/d attention to the SSMax gain in arXiv:2501.19399, `eq:ssmax_impl`.
#[kernite_macros::kernels]
pub(super) mod device {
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

    /// One warp per head. Write ds and return dQ in place while retaining dK/dV.
    pub unsafe extern "ptx-kernel" fn backward(
        ds: *mut f32,
        gradient: *mut f32,
        rotated: *const f32,
        scales: *const f32,
        row_width: u32,
        head_width: u32,
        root_d: f32,
        query_count: u32,
    ) {
        let (head, lane, i, stride, row, col, at): (u32, u32, u32, u32, u32, u32, u32);
        mov.u32(head, ctaid.x);
        mov.u32(lane, tid.x);
        mov.u32(i, lane);
        mul.lo.u32(stride, row_width, 3);
        let (g, q, s, sum): (f32, f32, f32, f32);
        load(s, scales, head);
        mul.rn.f32(s, s, root_d);
        mov.f32(sum, 0.0);
        let past: pred;
        label(queries);
        setp.ge.u32(past, i, query_count);
        if past {
            bra(summed);
        }
        div.u32(row, i, head_width);
        rem.u32(col, i, head_width);
        mad.lo.u32(at, head, head_width, col);
        mad.lo.u32(at, row, stride, at);
        load(g, gradient, at);
        load(q, rotated, at);
        fma.rn.f32(sum, g, q, sum);
        mul.rn.f32(g, g, s);
        store(gradient, at, g);
        add.u32(i, i, 32);
        bra(queries);

        label(summed);
        let peer: f32;
        for bit in 0..5 {
            shfl.sync.bfly.b32(peer, sum, 1 << bit, 31, 0xffffffff);
            add.rn.f32(sum, sum, peer);
        }
        let first: pred;
        setp.eq.u32(first, lane, 0);
        if first {
            mul.rn.f32(sum, sum, root_d);
            store(ds, head, sum);
        }
    }
}
