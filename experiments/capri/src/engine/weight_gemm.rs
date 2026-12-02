//! Weight gradients `xᵀ dy`: a small product over many rows, read without a transpose.
#[kernite_macros::kernels]
pub(super) mod device {
    /// Rows and columns of `c` a block computes.
    pub const TILE: usize = 32;
    /// Threads in a block: each computes 2 rows by 2 columns of `c`.
    pub const THREADS: usize = 256;
    /// Steps of `k` a chunk takes.
    const BK: usize = 32;
    /// Floats of one factor's chunk in shared memory: `BK` rows of `TILE`.
    const PLANE: usize = BK * TILE;
    /// Floats of a factor's chunk that a thread loads.
    const LOADS: usize = PLANE / THREADS;

    /// `c = xᵀ b`, of `x`, `k` rows of `m` floats, and `b`, `k` rows of `n`, into `c`, `m` rows
    /// of `n`: each element of `c` a chain of fused multiply-adds over `k` in order, from +0,
    /// the contract of the pinned `sgemm`, which gives the same bits. `m`, `n` and `k` are 1 or
    /// more. The grid is a row of blocks of `THREADS` threads, one for each `TILE` by `TILE`
    /// tile of `c`: the tiles of a row of tiles, then those of the next.
    ///
    /// Thread `t` keeps rows `2 * (t / 16)` and the next, and columns `2 * (t % 16)` and the
    /// next. Chunks of `BK` steps of `k` go through shared memory, rows of `x` and of `b` as
    /// they lie; the next chunk is read into registers while this one is multiplied. The first
    /// chunk has `k % BK` steps, none if `k` is a multiple of `BK`, and the others are whole, so
    /// that no chain takes a step past `k`. Past the edges of `c` the chunks hold zeros, and
    /// nothing is stored.
    pub unsafe extern "ptx-kernel" fn sgemm_tn(
        c: *mut f32,
        x: *const f32,
        b: *const f32,
        m: u32,
        n: u32,
        k: u32,
    ) {
        let tiles: shared<[f32; 2 * PLANE], 16>;
        let (t, tx, ty, lane, step): (u32, u32, u32, u32, u32);
        mov.u32(t, tid.x);
        and.b32(tx, t, 15);
        shr.u32(ty, t, 4);
        and.b32(lane, t, 31);
        shr.u32(step, t, 5);
        let (i0, j0, u): (u32, u32, u32);
        tile(i0, j0, n);

        note("this thread loads column `lane` of steps `step + 8 j` of a chunk of x and of b");
        let (ok_x, ok_b): (pred, pred);
        add.u32(u, i0, lane);
        setp.lt.u32(ok_x, u, m);
        add.u32(u, j0, lane);
        setp.lt.u32(ok_b, u, n);
        let (ox, ob, sx, sb): (u32, u32, u32, u32);
        mad.lo.u32(ox, step, m, i0);
        add.u32(ox, ox, lane);
        mad.lo.u32(ob, step, n, j0);
        add.u32(ob, ob, lane);
        mul.lo.u32(sx, m, THREADS / TILE);
        mul.lo.u32(sb, n, THREADS / TILE);
        let (wr, ra, rb, base): (u32, u32, u32, u32);
        mov.u32(base, tiles);
        mad.lo.u32(wr, t, 4, base);
        mad.lo.u32(ra, ty, 8, base);
        mad.lo.u32(rb, tx, 8, base);
        add.u32(rb, rb, 4 * PLANE);

        let (vx, vb): ([f32; LOADS], [f32; LOADS]);
        for j in 0..LOADS {
            mov.f32(vx[j], 0);
            mov.f32(vb[j], 0);
        }
        let acc: [f32; 4];
        for i in 0..4 {
            mov.f32(acc[i], 0);
        }
        let (fa, fb): ([f32; 2], [f32; 2]);
        let (steps, left, ra_at, rb_at): (u32, u32, u32, u32);
        let (more, in_k, p): (pred, pred, pred);

        and.b32(steps, k, BK - 1);
        setp.eq.u32(more, steps, 0);
        if more {
            bra(whole);
        }
        note("the first chunk is short of BK steps of k, so that the others are whole");
        for j in 0..LOADS {
            add.u32(u, step, (THREADS / TILE) * j);
            setp.lt.u32(in_k, u, steps);
            and.pred(p, in_k, ok_x);
            if p {
                load::<j>(vx[j], x, ox, sx);
            }
            and.pred(p, in_k, ok_b);
            if p {
                load::<j>(vb[j], b, ob, sb);
            }
        }
        store(vx, vb, wr);
        bar.sync(0);
        mov.u32(ra_at, ra);
        mov.u32(rb_at, rb);
        mov.u32(left, steps);
        label(short);
        products::<0>(acc, fa, fb, ra_at, rb_at);
        add.u32(ra_at, ra_at, 4 * TILE);
        add.u32(rb_at, rb_at, 4 * TILE);
        sub.u32(left, left, 1);
        setp.ne.u32(more, left, 0);
        if more {
            bra(short);
        }
        bar.sync(0);
        mad.lo.u32(ox, steps, m, ox);
        mad.lo.u32(ob, steps, n, ob);

        label(whole);
        note("the whole chunks: the next is loaded while this one is multiplied");
        shr.u32(left, k, 5);
        setp.eq.u32(more, left, 0);
        if more {
            bra(done);
        }
        let (cx, cb): (u32, u32);
        mul.lo.u32(cx, m, BK);
        mul.lo.u32(cb, n, BK);
        for j in 0..LOADS {
            if ok_x {
                load::<j>(vx[j], x, ox, sx);
            }
            if ok_b {
                load::<j>(vb[j], b, ob, sb);
            }
        }
        label(chunk);
        store(vx, vb, wr);
        bar.sync(0);
        sub.u32(left, left, 1);
        setp.ne.u32(more, left, 0);
        if more {
            add.u32(ox, ox, cx);
            add.u32(ob, ob, cb);
        }
        for j in 0..LOADS {
            and.pred(p, more, ok_x);
            if p {
                load::<j>(vx[j], x, ox, sx);
            }
            and.pred(p, more, ok_b);
            if p {
                load::<j>(vb[j], b, ob, sb);
            }
        }
        for s in 0..BK {
            products::<s>(acc, fa, fb, ra, rb);
        }
        bar.sync(0);
        if more {
            bra(chunk);
        }

        label(done);
        let (row, col, at): (u32, u32, u32);
        let (ok_r, ok): (pred, pred);
        let address: u64;
        for r in 0..2 {
            mad.lo.u32(row, ty, 2, i0);
            add.u32(row, row, r);
            setp.lt.u32(ok_r, row, m);
            for q in 0..2 {
                mad.lo.u32(col, tx, 2, j0);
                add.u32(col, col, q);
                setp.lt.u32(ok, col, n);
                and.pred(ok, ok, ok_r);
                if ok {
                    mad.lo.u32(at, row, n, col);
                    mad.wide.u32(address, at, 4, c);
                    st.global.f32([address], acc[2 * r + q]);
                }
            }
        }
    }

    /// This block's tile of `c`: its first row `i0` and column `j0`, the tiles counted along a
    /// row of `n` columns, then down.
    fn tile(i0: u32, j0: u32, n: u32) {
        let (across, id): (u32, u32);
        sub.u32(across, n, 1);
        shr.u32(across, across, 5);
        add.u32(across, across, 1);
        mov.u32(id, ctaid.x);
        div.u32(i0, id, across);
        rem.u32(j0, id, across);
        shl.b32(i0, i0, 5);
        shl.b32(j0, j0, 5);
    }

    /// Loads float `J` of this thread's part of a chunk: `stride * J` floats past `offset`.
    fn load<const J: usize>(value: f32, matrix: u64, offset: u32, stride: u32) {
        let (at, address): (u32, u64);
        mad.lo.u32(at, stride, J, offset);
        mad.wide.u32(address, at, 4, matrix);
        ld.global.f32(value, [address]);
    }

    /// Stores what this thread loaded: float `j` of a factor is step `t / 32 + 8 j`, column
    /// `t % 32`, of its plane.
    fn store(vx: [f32; LOADS], vb: [f32; LOADS], wr: u32) {
        for j in 0..LOADS {
            st.shared.f32([wr + 4 * THREADS * j], vx[j]);
            st.shared.f32([wr + 4 * (PLANE + THREADS * j)], vb[j]);
        }
    }

    /// Adds the products of step `S` past `a` and `b` to this thread's 2 by 2 of `c`, each a
    /// fused multiply-add.
    fn products<const S: usize>(acc: [f32; 4], fa: [f32; 2], fb: [f32; 2], a: u32, b: u32) {
        ld.shared.v2.f32((fa[0], fa[1]), [a + 4 * TILE * S]);
        ld.shared.v2.f32((fb[0], fb[1]), [b + 4 * TILE * S]);
        for i in 0..2 {
            for j in 0..2 {
                fma.rn.f32(acc[2 * i + j], fa[i], fb[j], acc[2 * i + j]);
            }
        }
    }
}

#[cfg(test)]
mod tests;
