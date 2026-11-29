//! Adjoints for the Inkling relative query and the bank of distance profiles.
#[kernite_macros::kernels]
pub mod device {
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

    fn sum(value: f32) {
        let other: f32;
        for bit in 0..5 {
            shfl.sync.bfly.b32(other, value, 1 << bit, 31, 0xffffffff);
            add.rn.f32(value, value, other);
        }
    }

    #[instances(false, true)]
    pub unsafe extern "ptx-kernel" fn clip<const BACK: bool>(
        out: *mut f32,
        scale_rows: *mut f32,
        projected: *const f32,
        scales: *const f32,
        dy: *const f32,
        heads: u32,
    ) {
        let (row, lane, at, h, col): (u32, u32, u32, u32, u32);
        mov.u32(row, ctaid.x);
        mov.u32(lane, tid.x);
        mad.lo.u32(at, row, 16, lane);
        rem.u32(h, row, heads);
        mad.lo.u32(col, h, 16, lane);
        let active: pred;
        setp.lt.u32(active, lane, 16);
        let (x, gamma, a, square, norm, denom, factor, u, dot, radial, g): (
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
        );
        mov.f32(x, 0.0);
        mov.f32(gamma, 0.0);
        mov.f32(u, 0.0);
        if active {
            load(x, projected, at);
            load(gamma, scales, col);
            if BACK {
                load(u, dy, at);
            }
        }
        mul.rn.f32(a, x, gamma);
        mul.rn.f32(square, a, a);
        sum(square);
        sqrt.rn.f32(norm, square);
        add.rn.f32(denom, norm, 1e-6);
        div.rn.f32(factor, 8.0, denom);
        min.f32(factor, factor, 1.0);
        if BACK {
            mul.rn.f32(dot, a, u);
            sum(dot);
            let clipped: pred;
            setp.lt.f32(clipped, factor, 1.0);
            if clipped {
                mul.rn.f32(radial, norm, denom);
                div.rn.f32(radial, dot, radial);
                mul.rn.f32(radial, radial, a);
                sub.rn.f32(u, u, radial);
            }
            mul.rn.f32(g, factor, u);
            if active {
                mul.rn.f32(radial, gamma, g);
                store(out, at, radial);
                mul.rn.f32(radial, x, g);
                store(scale_rows, at, radial);
            }
        } else if active {
            mul.rn.f32(g, factor, a);
            store(out, at, g);
        }
    }

    // The pinned adjoint stores d_logit times the content gain ln(t+1)/d.
    // A one-key softmax has zero bias gradient, including when its gain is zero.
    pub unsafe extern "ptx-kernel" fn score_gradient(
        out: *mut f32,
        scaled: *const f32,
        length: u32,
        heads: u32,
        extent: u32,
        ln2_over_width: f32,
        count: u32,
    ) {
        let (i, thread, size, lag, query, row, head, batch, t, at, visible): (
            u32,
            u32,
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
        mov.u32(i, ctaid.x);
        mov.u32(thread, tid.x);
        mov.u32(size, ntid.x);
        mad.lo.u32(i, i, size, thread);
        let past: pred;
        setp.ge.u32(past, i, count);
        if past {
            ret();
        }
        rem.u32(lag, i, extent);
        div.u32(query, i, extent);
        rem.u32(head, query, heads);
        div.u32(row, query, heads);
        rem.u32(t, row, length);
        let (available, multiple): (pred, pred);
        setp.le.u32(available, lag, t);
        setp.ne.u32(multiple, t, 0);
        and.pred(available, available, multiple);
        let (gradient, gain): (f32, f32);
        mov.f32(gradient, 0.0);
        if available {
            div.u32(batch, row, length);
            mad.lo.u32(at, batch, heads, head);
            mad.lo.u32(at, at, length, t);
            sub.u32(row, t, lag);
            mad.lo.u32(at, at, length, row);
            load(gradient, scaled, at);
            add.u32(visible, t, 1);
            cvt.rn.f32.u32(gain, visible);
            lg2.approx.f32(gain, gain);
            mul.rn.f32(gain, gain, ln2_over_width);
            div.rn.f32(gradient, gradient, gain);
        }
        store(out, i, gradient);
    }

    pub unsafe extern "ptx-kernel" fn scale_gradient(
        out: *mut f32,
        contributions: *const f32,
        rows: u32,
        columns: u32,
    ) {
        let (col, row, lane, at): (u32, u32, u32, u32);
        mov.u32(col, ctaid.x);
        mov.u32(lane, tid.x);
        mov.u32(row, lane);
        let (total, value): (f32, f32);
        mov.f32(total, 0.0);
        let more: pred;
        label(read_rows);
        setp.lt.u32(more, row, rows);
        if more {
            mad.lo.u32(at, row, columns, col);
            load(value, contributions, at);
            add.rn.f32(total, total, value);
            add.u32(row, row, 32);
            bra(read_rows);
        }
        sum(total);
        let lead: pred;
        setp.eq.u32(lead, lane, 0);
        if lead {
            store(out, col, total);
        }
    }
}
