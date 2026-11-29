//! Complex product and its adjoint from the native Argand engine,
//! `experiments/argand/src/engine/kernels.rs` at 2045ce58.
//! This port writes disjoint gradients and expands the packed complex
//! projections for Rotate90's existing real GEMM.

#[kernite_macros::kernels]
pub(super) mod kernels {
    fn index(i: u32) {
        let (block, thread, threads): (u32, u32, u32);
        mov.u32(block, ctaid.x);
        mov.u32(thread, tid.x);
        mov.u32(threads, ntid.x);
        mad.lo.u32(i, block, threads, thread);
    }

    fn read_pair(re: f32, im: f32, base: u64, i: u32) {
        let ptr: u64;
        mad.wide.u32(ptr, i, 8, base);
        ld.global.f32(re, [ptr]);
        ld.global.f32(im, [ptr + 4]);
    }

    fn write_pair(base: u64, i: u32, re: f32, im: f32) {
        let ptr: u64;
        mad.wide.u32(ptr, i, 8, base);
        st.global.f32([ptr], re);
        st.global.f32([ptr + 4], im);
    }

    /// Expand z ↦ z(a + ib) into [[a, b], [-b, a]], or sum the adjoints of
    /// those four entries back into the two independent parameters.
    #[instances(false, true)]
    pub unsafe extern "ptx-kernel" fn projection<const BACK: bool>(
        dst: *mut f32,
        src: *const f32,
        inputs: u32,
        outputs: u32,
    ) {
        let (i, pairs): (u32, u32);
        index(i);
        mul.lo.u32(pairs, inputs, outputs);
        let past: pred;
        setp.ge.u32(past, i, pairs);
        if past {
            ret();
        }
        let (row, column, re, im): (u32, u32, u32, u32);
        div.u32(row, i, outputs);
        rem.u32(column, i, outputs);
        shl.b32(row, row, 1);
        mad.lo.u32(re, row, outputs, column);
        add.u32(im, re, outputs);
        let (a, b): (f32, f32);
        if BACK {
            let (c, d): (f32, f32);
            read_pair(a, b, src, re);
            read_pair(c, d, src, im);
            add.rn.f32(a, a, d);
            sub.rn.f32(b, b, c);
            write_pair(dst, i, a, b);
        } else {
            let minus_b: f32;
            read_pair(a, b, src, i);
            neg.f32(minus_b, b);
            write_pair(dst, re, a, b);
            write_pair(dst, im, minus_b, a);
        }
    }

    pub unsafe extern "ptx-kernel" fn multiply(
        dst: *mut f32,
        gate: *const f32,
        up: *const f32,
        pairs: u32,
    ) {
        let i: u32;
        index(i);
        let past: pred;
        setp.ge.u32(past, i, pairs);
        if past {
            ret();
        }
        let (a, b, c, d, re, im): (f32, f32, f32, f32, f32, f32);
        read_pair(a, b, gate, i);
        read_pair(c, d, up, i);
        mul.rn.f32(re, b, d);
        neg.f32(re, re);
        fma.rn.f32(re, a, c, re);
        mul.rn.f32(im, b, c);
        fma.rn.f32(im, a, d, im);
        write_pair(dst, i, re, im);
    }

    fn product_gradient(re: f32, im: f32, gr: f32, gi: f32, a: f32, b: f32) {
        let minus_b: f32;
        mul.rn.f32(re, gr, a);
        fma.rn.f32(re, gi, b, re);
        mul.rn.f32(im, gi, a);
        neg.f32(minus_b, b);
        fma.rn.f32(im, gr, minus_b, im);
    }

    pub unsafe extern "ptx-kernel" fn multiply_backward(
        dgate: *mut f32,
        dup: *mut f32,
        gate: *const f32,
        up: *const f32,
        gradient: *const f32,
        pairs: u32,
    ) {
        let i: u32;
        index(i);
        let past: pred;
        setp.ge.u32(past, i, pairs);
        if past {
            ret();
        }
        let (a, b, c, d, gr, gi, re, im): (f32, f32, f32, f32, f32, f32, f32, f32);
        read_pair(a, b, gate, i);
        read_pair(c, d, up, i);
        read_pair(gr, gi, gradient, i);
        product_gradient(re, im, gr, gi, c, d);
        write_pair(dgate, i, re, im);
        product_gradient(re, im, gr, gi, a, b);
        write_pair(dup, i, re, im);
    }
}
