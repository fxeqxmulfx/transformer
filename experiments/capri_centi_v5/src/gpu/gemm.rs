//! The model's matrix products on tensor cores, of FP16 operands: `C = α Σ_k A(m, k) B(k, n)` over a block of 128 rows
//! by 128 columns, of `K` a multiple of 128. Three layouts serve the model: `X W` of a row of activations by a weight
//! (both in rows), `dY Wᵀ` (the weight in columns), and `Xᵀ dY` (the activations in columns, summed over rows). The
//! sums are FP16 ones that go to f32 every 128 products, at the tensor cores' full speed, or f32 ones at half of it,
//! as `HALF` says.
//!
//! An `unsafe fn`: its blocks own whole tiles of `C`, which kernite cannot tell apart, as each warp's are a quarter or a
//! half of them by numbers that `and` and `shr` work out.

#[kernite_macros::kernels]
pub mod kernels {
    /// Threads of a block: 8 warps, 4 down the block's tile and 2 across.
    pub const THREADS: usize = 256;
    /// Rows and columns of `C` of a block.
    pub const TILE_ROWS: usize = 128;
    pub const TILE_COLUMNS: usize = 128;
    /// Steps of `k` a stage holds, and stages.
    pub const DEPTH: usize = 32;
    pub const STAGES: usize = 3;
    /// Halves a row of a tile with `k` along it takes, 32 and 8 of padding, which puts the 8 rows that an `ldmatrix`
    /// reads in banks of their own; and a row of one with `k` across it, 128 and 8.
    const ALONG: usize = 40;
    const ACROSS: usize = 136;
    /// Bytes of one operand's tile, the larger of the two layouts, and of a stage, `A`'s tile then `B`'s.
    const OPERAND: usize = 128 * ALONG * 2;
    pub const STAGE: usize = 2 * OPERAND;
    /// Bytes of shared memory a block takes.
    pub const SHARED: usize = STAGES * STAGE;

    /// Layouts: `A [M][K]` and `B [K][N]`; `A [M][K]` and `B [N][K]`; `A [K][M]` and `B [K][N]`.
    pub const ROWS_ROWS: usize = 0;
    pub const ROWS_COLUMNS: usize = 1;
    pub const COLUMNS_ROWS: usize = 2;
    /// Outputs: f32 `C = α s`; f32 `C += α s`; FP16 `H = α s`; FP16 `H = α s f'(U)`, the gradient of bounded-silu's
    /// input, of `U` at `aux`; FP16 `H = α s` and `f(α s)` at `activated`, bounded-silu of it.
    pub const STORE: usize = 0;
    pub const ADD: usize = 1;
    pub const HALVES: usize = 2;
    pub const BACK: usize = 3;
    pub const ACTIVATE: usize = 4;
    /// f32 `C += α s` by atomic adds, so that blocks of one part of `k` each may add to the same `C`: `Xᵀ dY` only.
    pub const ACCUMULATE: usize = 5;

    /// The block at `(ctaid.y, ctaid.x)` of the tiles of `C`: rows `128 ctaid.y` on, columns `128 ctaid.x` on, over the
    /// steps of `k` from `part ctaid.z` to `part (ctaid.z + 1)`. `k` and `part` are multiples of 128; each matrix has its
    /// rows `ld` elements apart, and its tiles inside. Blocks of more than one part add up by ACCUMULATE.
    #[instances(
        (0, 2, 1), (0, 4, 1), (1, 0, 1), (1, 1, 1), (1, 2, 1), (1, 3, 1), (2, 5, 1),
        (0, 0, 0), (0, 2, 0), (0, 4, 0), (1, 0, 0), (1, 1, 0), (1, 2, 0), (1, 3, 0), (2, 5, 0)
    )]
    pub unsafe extern "ptx-kernel" fn gemm<const LAYOUT: usize, const OUT: usize, const HALF: usize>(
        a: *const f16,
        b: *const f16,
        c: *mut f32,
        h: *mut f16,
        aux: *const f16,
        activated: *mut f16,
        k: u32,
        part: u32,
        lda: u32,
        ldb: u32,
        ldc: u32,
        alpha: f32,
    ) {
        let smem: shared<[f16], 128>;
        let (t, lane, warp, warp_m, warp_n, m0, n0): (u32, u32, u32, u32, u32, u32, u32);
        mov.u32(t, tid.x);
        and.b32(lane, t, 31);
        shr.u32(warp, t, 5);
        and.b32(warp_m, warp, 3);
        shr.u32(warp_n, warp, 2);
        mov.u32(m0, ctaid.y);
        shl.b32(m0, m0, 7);
        mov.u32(n0, ctaid.x);
        shl.b32(n0, n0, 7);
        let base: u32;
        mov.u32(base, smem);

        // What this thread copies of each operand's tile, and where to: two pieces of 16 bytes.
        let (pa, pb): ([u64; 2], [u64; 2]);
        let (sa, sb): ([u32; 2], [u32; 2]);
        let (step_a, step_b): (u64, u64);
        // This block's part of `k`: from `start`, `count` steps.
        let (start, count, offset): (u32, u32, u32);
        let (from_a, from_b): (u64, u64);
        mov.u32(start, ctaid.z);
        mul.lo.u32(start, start, part);
        sub.u32(count, k, start);
        min.u32(count, count, part);
        if LAYOUT != 2 {
            mov.u32(offset, start);
        } else {
            mul.lo.u32(offset, start, lda);
        }
        mad.wide.u32(from_a, offset, 2, a);
        if LAYOUT == 1 {
            mov.u32(offset, start);
        } else {
            mul.lo.u32(offset, start, ldb);
        }
        mad.wide.u32(from_b, offset, 2, b);
        copies::<{ LAYOUT != 2 }, 0>(pa, sa, step_a, from_a, lda, m0, t);
        copies::<{ LAYOUT == 1 }, OPERAND>(pb, sb, step_b, from_b, ldb, n0, t);

        // Where this lane's `ldmatrix` reads, from a stage's start, for each step of 16 of `k`.
        let (la, lb): ([u32; 4], [u32; 8]);
        fragments_a::<{ LAYOUT != 2 }>(la, lane, warp_m);
        fragments_b::<{ LAYOUT == 1 }>(lb, lane, warp_n);

        let acc: [f32; 64];
        for i in 0..64 {
            mov.f32(acc[i], 0.0);
        }
        let sums: [f16x2; 32];
        if HALF == 1 {
            for i in 0..32 {
                mov.b32(sums[i], 0);
            }
        }

        let (tiles, i, rd, wr): (u32, u32, u32, u32);
        let more: pred;
        shr.u32(tiles, count, 5);
        for s in 0..STAGES - 1 {
            issue::<{ s * STAGE }>(pa, pb, sa, sb, step_a, step_b, base);
            cp.r#async.commit_group();
        }
        mov.u32(rd, base);
        add.u32(wr, base, ((STAGES - 1) * STAGE) as u32);
        mov.u32(i, 0);
        // Four tiles a round, 128 steps of `k`, after which the FP16 sums go to the f32 ones: 128 products of at most
        // 2^8 apart from the rest are within what FP16 holds.
        label(each_round);
        for q in 0..4 {
            tile::<HALF, { LAYOUT != 2 }, { LAYOUT == 1 }, q>(
                i, tiles, pa, pb, sa, sb, step_a, step_b, rd, wr, base, acc, sums, la, lb,
            );
        }
        if HALF == 1 {
            for j in 0..32 {
                add_halves(sums[j], acc[2 * j], acc[2 * j + 1]);
                mov.b32(sums[j], 0);
            }
        }
        add.u32(i, i, 4);
        setp.lt.u32(more, i, tiles);
        if more {
            bra(each_round);
        }
        cp.r#async.wait_all();

        // The thread's outputs: rows `g` and `g + 8` of each tile of 16, columns `2 c` and `2 c + 1` of each of 8.
        let (g, quad, row, col, e): (u32, u32, u32, u32, u32);
        shr.u32(g, lane, 2);
        and.b32(quad, lane, 3);
        shl.b32(quad, quad, 1);
        mad.lo.u32(row, warp_m, 32, m0);
        add.u32(row, row, g);
        mad.lo.u32(col, warp_n, 64, n0);
        add.u32(col, col, quad);
        let at: u64;
        // What `C` holds, all of it loaded before the first store: loads behind stores to `C` would wait one by one.
        let previous: [f32; 64];
        if OUT == 1 {
            for mt in 0..2 {
                for half in 0..2 {
                    let r: u32;
                    add.u32(r, row, (16 * mt + 8 * half) as u32);
                    for nt in 0..8 {
                        let index = 4 * (8 * mt + nt) + 2 * half;
                        mad.lo.u32(e, r, ldc, col);
                        add.u32(e, e, (8 * nt) as u32);
                        mad.wide.u32(at, e, 4, c);
                        ld.global.v2.f32((previous[index], previous[index + 1]), [at]);
                    }
                }
            }
        }
        for mt in 0..2 {
            for half in 0..2 {
                let r: u32;
                add.u32(r, row, (16 * mt + 8 * half) as u32);
                for nt in 0..8 {
                    let index = 4 * (8 * mt + nt) + 2 * half;
                    let (x, y): (f32, f32);
                    mul.rn.f32(x, acc[index], alpha);
                    mul.rn.f32(y, acc[index + 1], alpha);
                    mad.lo.u32(e, r, ldc, col);
                    add.u32(e, e, (8 * nt) as u32);
                    if OUT == 5 {
                        mad.wide.u32(at, e, 4, c);
                        red.global.add.f32([at], x);
                        red.global.add.f32([at + 4], y);
                    } else if OUT == 0 || OUT == 1 {
                        mad.wide.u32(at, e, 4, c);
                        if OUT == 1 {
                            add.rn.f32(x, x, previous[index]);
                            add.rn.f32(y, y, previous[index + 1]);
                        }
                        st.global.v2.f32([at], (x, y));
                    } else {
                        let pair: f16x2;
                        if OUT == 3 {
                            let (bits, low, high): (b32, f16, f16);
                            let (u, v): (f32, f32);
                            mad.wide.u32(at, e, 2, aux);
                            ld.global.nc.b32(bits, [at]);
                            mov.b32((low, high), bits);
                            cvt.f32.f16(u, low);
                            cvt.f32.f16(v, high);
                            slope(u);
                            slope(v);
                            mul.rn.f32(x, x, u);
                            mul.rn.f32(y, y, v);
                        }
                        cvt.rn.f16x2.f32(pair, y, x);
                        mad.wide.u32(at, e, 2, h);
                        st.global.b32([at], pair);
                        if OUT == 4 {
                            activate(x);
                            activate(y);
                            cvt.rn.f16x2.f32(pair, y, x);
                            mad.wide.u32(at, e, 2, activated);
                            st.global.b32([at], pair);
                        }
                    }
                }
            }
        }
    }

    /// Columns of `C` of a block of `wide`, which its 8 warps share as 2 down by 4 across, 64 by 64 each.
    pub const WIDE_COLUMNS: usize = 256;
    /// Halves a row of `wide`'s `B` tile with `k` across it takes: 256 and 8.
    const WIDE_ACROSS: usize = 264;
    /// Bytes of `wide`'s `B` tile, the larger of its layouts; of a stage, `A`'s tile then `B`'s; of its shared memory.
    const WIDE_OPERAND: usize = 256 * ALONG * 2;
    pub const WIDE_STAGE: usize = OPERAND + WIDE_OPERAND;
    pub const WIDE_SHARED: usize = STAGES * WIDE_STAGE;

    /// `gemm` over blocks of 128 rows by 256 columns, which read 3/4 of the bytes per product that blocks of 128 by
    /// 128 do: the products of `gemm` are bound by what L2 delivers. Its warps take 64 by 64 each, and keep only one
    /// fragment of `A` at a time to stay within the registers. Block `ctaid.z` takes the steps of `k` from `part ctaid.z`
    /// to `part (ctaid.z + 1)` of the `k` there are, `part` a multiple of 128.
    #[instances(
        (0, 2, 1), (0, 4, 1), (1, 1, 1), (1, 2, 1), (1, 3, 1), (2, 5, 1),
        (0, 0, 0), (0, 2, 0), (1, 1, 0), (1, 2, 0), (2, 5, 0)
    )]
    #[allow(clippy::too_many_arguments)]
    pub unsafe extern "ptx-kernel" fn wide<const LAYOUT: usize, const OUT: usize, const HALF: usize>(
        a: *const f16,
        b: *const f16,
        c: *mut f32,
        h: *mut f16,
        aux: *const f16,
        activated: *mut f16,
        k: u32,
        part: u32,
        lda: u32,
        ldb: u32,
        ldc: u32,
        alpha: f32,
    ) {
        let smem: shared<[f16], 128>;
        let (t, lane, warp, warp_m, warp_n, m0, n0): (u32, u32, u32, u32, u32, u32, u32);
        mov.u32(t, tid.x);
        and.b32(lane, t, 31);
        shr.u32(warp, t, 5);
        and.b32(warp_m, warp, 1);
        shr.u32(warp_n, warp, 1);
        mov.u32(m0, ctaid.y);
        shl.b32(m0, m0, 7);
        mov.u32(n0, ctaid.x);
        shl.b32(n0, n0, 8);
        let base: u32;
        mov.u32(base, smem);

        // This block's part of `k`: from `start`, `count` steps.
        let (start, count, offset): (u32, u32, u32);
        let (from_a, from_b): (u64, u64);
        mov.u32(start, ctaid.z);
        mul.lo.u32(start, start, part);
        sub.u32(count, k, start);
        min.u32(count, count, part);
        if LAYOUT != 2 {
            mov.u32(offset, start);
        } else {
            mul.lo.u32(offset, start, lda);
        }
        mad.wide.u32(from_a, offset, 2, a);
        if LAYOUT == 1 {
            mov.u32(offset, start);
        } else {
            mul.lo.u32(offset, start, ldb);
        }
        mad.wide.u32(from_b, offset, 2, b);
        let (pa, pb): ([u64; 2], [u64; 4]);
        let (sa, sb): ([u32; 2], [u32; 4]);
        let (step_a, step_b): (u64, u64);
        copies::<{ LAYOUT != 2 }, 0>(pa, sa, step_a, from_a, lda, m0, t);
        copies_wide::<{ LAYOUT == 1 }, OPERAND>(pb, sb, step_b, from_b, ldb, n0, t);

        let (la, lb): (u32, u32);
        fragment_wide_a::<{ LAYOUT != 2 }>(la, lane, warp_m);
        fragment_wide_b::<{ LAYOUT == 1 }>(lb, lane, warp_n);

        let acc: [f32; 128];
        for i in 0..128 {
            mov.f32(acc[i], 0.0);
        }
        let sums: [f16x2; 64];
        if HALF == 1 {
            for i in 0..64 {
                mov.b32(sums[i], 0);
            }
        }

        let (tiles, i, rd, wr): (u32, u32, u32, u32);
        let more: pred;
        shr.u32(tiles, count, 5);
        for s in 0..STAGES - 1 {
            let to: u32;
            add.u32(to, base, (s * WIDE_STAGE) as u32);
            issue_wide_at(pa, pb, sa, sb, step_a, step_b, to);
            cp.r#async.commit_group();
        }
        mov.u32(rd, base);
        add.u32(wr, base, ((STAGES - 1) * WIDE_STAGE) as u32);
        mov.u32(i, 0);
        label(each_round);
        for q in 0..4 {
            tile_wide::<HALF, { LAYOUT != 2 }, { LAYOUT == 1 }, q>(
                i, tiles, pa, pb, sa, sb, step_a, step_b, rd, wr, base, acc, sums, la, lb,
            );
        }
        if HALF == 1 {
            for j in 0..64 {
                add_halves(sums[j], acc[2 * j], acc[2 * j + 1]);
                mov.b32(sums[j], 0);
            }
        }
        add.u32(i, i, 4);
        setp.lt.u32(more, i, tiles);
        if more {
            bra(each_round);
        }
        cp.r#async.wait_all();

        // The thread's outputs: rows `g` and `g + 8` of each of its 4 tiles of 16, columns `2 c` and `2 c + 1` of
        // each of its 8 of 8.
        let (g, quad, row, col, e): (u32, u32, u32, u32, u32);
        shr.u32(g, lane, 2);
        and.b32(quad, lane, 3);
        shl.b32(quad, quad, 1);
        mad.lo.u32(row, warp_m, 64, m0);
        add.u32(row, row, g);
        mad.lo.u32(col, warp_n, 64, n0);
        add.u32(col, col, quad);
        let at: u64;
        // Half the outputs at a time: what `C` holds of them is loaded before the first store.
        for part in 0..2 {
            let previous: [f32; 64];
            if OUT == 1 {
                for pt in 0..2 {
                    let mt = 2 * part + pt;
                    for half in 0..2 {
                        let r: u32;
                        add.u32(r, row, (16 * mt + 8 * half) as u32);
                        for nt in 0..8 {
                            let index = 4 * (8 * pt + nt) + 2 * half;
                            mad.lo.u32(e, r, ldc, col);
                            add.u32(e, e, (8 * nt) as u32);
                            mad.wide.u32(at, e, 4, c);
                            ld.global.v2.f32((previous[index], previous[index + 1]), [at]);
                        }
                    }
                }
            }
            for pt in 0..2 {
                let mt = 2 * part + pt;
                for half in 0..2 {
                    let r: u32;
                    add.u32(r, row, (16 * mt + 8 * half) as u32);
                    for nt in 0..8 {
                        let index = 4 * (8 * mt + nt) + 2 * half;
                        let kept = 4 * (8 * pt + nt) + 2 * half;
                        let (x, y): (f32, f32);
                        mul.rn.f32(x, acc[index], alpha);
                        mul.rn.f32(y, acc[index + 1], alpha);
                        mad.lo.u32(e, r, ldc, col);
                        add.u32(e, e, (8 * nt) as u32);
                        if OUT == 5 {
                            mad.wide.u32(at, e, 4, c);
                            red.global.add.f32([at], x);
                            red.global.add.f32([at + 4], y);
                        } else if OUT == 0 || OUT == 1 {
                            mad.wide.u32(at, e, 4, c);
                            if OUT == 1 {
                                add.rn.f32(x, x, previous[kept]);
                                add.rn.f32(y, y, previous[kept + 1]);
                            }
                            st.global.v2.f32([at], (x, y));
                        } else {
                            let pair: f16x2;
                            if OUT == 3 {
                                let (bits, low, high): (b32, f16, f16);
                                let (u, v): (f32, f32);
                                mad.wide.u32(at, e, 2, aux);
                                ld.global.nc.b32(bits, [at]);
                                mov.b32((low, high), bits);
                                cvt.f32.f16(u, low);
                                cvt.f32.f16(v, high);
                                slope(u);
                                slope(v);
                                mul.rn.f32(x, x, u);
                                mul.rn.f32(y, y, v);
                            }
                            cvt.rn.f16x2.f32(pair, y, x);
                            mad.wide.u32(at, e, 2, h);
                            st.global.b32([at], pair);
                            if OUT == 4 {
                                activate(x);
                                activate(y);
                                cvt.rn.f16x2.f32(pair, y, x);
                                mad.wide.u32(at, e, 2, activated);
                                st.global.b32([at], pair);
                            }
                        }
                    }
                }
            }
        }
    }

    /// `tile` of `wide`.
    fn tile_wide<const HALF: usize, const A_ALONG: bool, const B_ALONG: bool, const Q: usize>(
        i: u32,
        tiles: u32,
        pa: [u64; 2],
        pb: [u64; 4],
        sa: [u32; 2],
        sb: [u32; 4],
        step_a: u64,
        step_b: u64,
        rd: u32,
        wr: u32,
        base: u32,
        acc: [f32; 128],
        sums: [f16x2; 64],
        la: u32,
        lb: u32,
    ) {
        let (ahead, top, from_a, from_b): (u32, u32, u32, u32);
        let (more, end): (pred, pred);
        cp.r#async.wait_group((STAGES - 2) as u32);
        bar.sync(0);
        add.u32(ahead, i, (Q + STAGES - 1) as u32);
        setp.lt.u32(more, ahead, tiles);
        if more {
            issue_wide_at(pa, pb, sa, sb, step_a, step_b, wr);
        }
        cp.r#async.commit_group();
        add.u32(from_a, rd, la);
        add.u32(from_b, rd, lb);
        for step in 0..2 {
            multiply_wide::<HALF, A_ALONG, B_ALONG, step>(acc, sums, from_a, from_b);
        }
        add.u32(top, base, WIDE_SHARED as u32);
        add.u32(rd, rd, WIDE_STAGE as u32);
        setp.ge.u32(end, rd, top);
        if end {
            mov.u32(rd, base);
        }
        add.u32(wr, wr, WIDE_STAGE as u32);
        setp.ge.u32(end, wr, top);
        if end {
            mov.u32(wr, base);
        }
    }

    /// The four pieces of 16 bytes thread `t` copies of `wide`'s `B` tile for each stage. With `k` along its rows,
    /// 256 rows of 32 values from row `first`: rows `t / 4` and 64, 128 and 192 after, values `8 (t mod 4)`. With `k`
    /// across, 32 rows of 256 values from value `first`: rows `t / 32` and 8, 16 and 24 after, values `8 (t mod 32)`.
    fn copies_wide<const ALONG_K: bool, const OFFSET: usize>(
        from: [u64; 4],
        to: [u32; 4],
        step: u64,
        pointer: u64,
        ld: u32,
        first: u32,
        t: u32,
    ) {
        let (r, q, e): (u32, u32, u32);
        for j in 0..4 {
            if ALONG_K {
                shr.u32(r, t, 2);
                add.u32(r, r, (64 * j) as u32);
                and.b32(q, t, 3);
                shl.b32(q, q, 3);
                add.u32(e, first, r);
                mad.lo.u32(e, e, ld, q);
                mad.wide.u32(from[j], e, 2, pointer);
                mad.lo.u32(e, r, ALONG as u32, q);
            } else {
                shr.u32(r, t, 5);
                add.u32(r, r, (8 * j) as u32);
                and.b32(q, t, 31);
                shl.b32(q, q, 3);
                add.u32(e, first, q);
                mad.lo.u32(e, r, ld, e);
                mad.wide.u32(from[j], e, 2, pointer);
                mad.lo.u32(e, r, WIDE_ACROSS as u32, q);
            }
            mad.lo.u32(to[j], e, 2, OFFSET as u32);
        }
        if ALONG_K {
            mov.u64(step, (2 * DEPTH) as u64);
        } else {
            mul.wide.u32(step, ld, (2 * DEPTH) as u32);
        }
    }

    /// Copies the next tile of each operand of `wide` to the stage at `to`.
    fn issue_wide_at(pa: [u64; 2], pb: [u64; 4], sa: [u32; 2], sb: [u32; 4], step_a: u64, step_b: u64, to: u32) {
        let into: u32;
        for j in 0..2 {
            add.u32(into, to, sa[j]);
            cp.r#async.cg.shared.global([into], [pa[j]], 16);
            add.u64(pa[j], pa[j], step_a);
        }
        for j in 0..4 {
            add.u32(into, to, sb[j]);
            cp.r#async.cg.shared.global([into], [pb[j]], 16);
            add.u64(pb[j], pb[j], step_b);
        }
    }

    /// Where lane `lane` of the warp at `warp_m` points `ldmatrix` for `A`'s first fragment, at step 0 of `k`, in
    /// bytes from a stage's start; `wide_a_offset` gives the others.
    fn fragment_wide_a<const ALONG_K: bool>(la: u32, lane: u32, warp_m: u32) {
        let (r, q, mi): (u32, u32, u32);
        if ALONG_K {
            // Row `lane mod 16`, values `8 (lane / 16)` on.
            and.b32(r, lane, 15);
            mad.lo.u32(r, warp_m, 64, r);
            shr.u32(q, lane, 4);
            shl.b32(q, q, 3);
            mad.lo.u32(la, r, ALONG as u32, q);
        } else {
            // Matrix `lane / 8`: `k` 8 on for the third and fourth, rows 8 on for the second and fourth.
            shr.u32(mi, lane, 3);
            and.b32(r, lane, 7);
            shr.u32(q, mi, 1);
            mad.lo.u32(r, q, 8, r);
            and.b32(q, mi, 1);
            shl.b32(q, q, 3);
            mad.lo.u32(q, warp_m, 64, q);
            mad.lo.u32(la, r, ACROSS as u32, q);
        }
        shl.b32(la, la, 1);
    }

    /// Where lane `lane` of the warp at `warp_n` points `ldmatrix` for `B`'s first pair of fragments, at step 0 of
    /// `k`, in bytes from a stage's start; `wide_b_offset` gives the others.
    fn fragment_wide_b<const ALONG_K: bool>(lb: u32, lane: u32, warp_n: u32) {
        let (n, q, mi): (u32, u32, u32);
        shr.u32(mi, lane, 3);
        // Matrix `mi`: columns 8 on for the third and fourth, `k` 8 on for the second and fourth.
        shr.u32(q, mi, 1);
        shl.b32(n, q, 3);
        mad.lo.u32(n, warp_n, 64, n);
        and.b32(q, mi, 1);
        shl.b32(q, q, 3);
        and.b32(mi, lane, 7);
        if ALONG_K {
            // `B [N][K]`: row `n + lane mod 8`, values `q` on.
            add.u32(n, n, mi);
            mad.lo.u32(lb, n, ALONG as u32, q);
        } else {
            // `B [K][N]`: row `q + lane mod 8`, values `n` on.
            add.u32(q, q, mi);
            mad.lo.u32(lb, q, WIDE_ACROSS as u32, n);
        }
        shl.b32(lb, lb, 1);
        add.u32(lb, lb, OPERAND as u32);
    }

    /// The products of step `STEP` of 16 of `k` of `wide`, from `A`'s and `B`'s fragments at `from_a` and `from_b`
    /// on, added to the warp's sums: the four pairs of `B`'s fragments first, then `A`'s four one at a time.
    fn multiply_wide<const HALF: usize, const A_ALONG: bool, const B_ALONG: bool, const STEP: usize>(
        acc: [f32; 128],
        sums: [f16x2; 64],
        from_a: u32,
        from_b: u32,
    ) {
        let (fa, fb): ([f16x2; 4], [f16x2; 16]);
        let at: u32;
        for pair in 0..4 {
            if B_ALONG {
                add.u32(at, from_b, ((16 * pair * ALONG + 16 * STEP) * 2) as u32);
                ldmatrix
                    .sync
                    .aligned
                    .m8n8
                    .x4
                    .shared
                    .b16((fb[4 * pair], fb[4 * pair + 1], fb[4 * pair + 2], fb[4 * pair + 3]), [at]);
            } else {
                add.u32(at, from_b, ((16 * STEP * WIDE_ACROSS + 16 * pair) * 2) as u32);
                ldmatrix
                    .sync
                    .aligned
                    .m8n8
                    .x4
                    .trans
                    .shared
                    .b16((fb[4 * pair], fb[4 * pair + 1], fb[4 * pair + 2], fb[4 * pair + 3]), [at]);
            }
        }
        for mt in 0..4 {
            if A_ALONG {
                add.u32(at, from_a, ((16 * mt * ALONG + 16 * STEP) * 2) as u32);
                ldmatrix.sync.aligned.m8n8.x4.shared.b16((fa[0], fa[1], fa[2], fa[3]), [at]);
            } else {
                add.u32(at, from_a, ((16 * STEP * ACROSS + 16 * mt) * 2) as u32);
                ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16((fa[0], fa[1], fa[2], fa[3]), [at]);
            }
            for nt in 0..8 {
                let ib = 2 * nt;
                let tile = 8 * mt + nt;
                if HALF == 1 {
                    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16(
                        (sums[2 * tile], sums[2 * tile + 1]),
                        (fa[0], fa[1], fa[2], fa[3]),
                        (fb[ib], fb[ib + 1]),
                        (sums[2 * tile], sums[2 * tile + 1]),
                    );
                } else {
                    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32(
                        (acc[4 * tile], acc[4 * tile + 1], acc[4 * tile + 2], acc[4 * tile + 3]),
                        (fa[0], fa[1], fa[2], fa[3]),
                        (fb[ib], fb[ib + 1]),
                        (acc[4 * tile], acc[4 * tile + 1], acc[4 * tile + 2], acc[4 * tile + 3]),
                    );
                }
            }
        }
    }

    /// Tile `i + Q` of the round: waits for its copies, starts those of the tile `STAGES - 1` after it into the stage
    /// that the tile before it had, and adds its products to the sums; `rd` and `wr` move on a stage.
    fn tile<const HALF: usize, const A_ALONG: bool, const B_ALONG: bool, const Q: usize>(
        i: u32,
        tiles: u32,
        pa: [u64; 2],
        pb: [u64; 2],
        sa: [u32; 2],
        sb: [u32; 2],
        step_a: u64,
        step_b: u64,
        rd: u32,
        wr: u32,
        base: u32,
        acc: [f32; 64],
        sums: [f16x2; 32],
        la: [u32; 4],
        lb: [u32; 8],
    ) {
        let (ahead, top): (u32, u32);
        let (more, end): (pred, pred);
        cp.r#async.wait_group((STAGES - 2) as u32);
        bar.sync(0);
        add.u32(ahead, i, (Q + STAGES - 1) as u32);
        setp.lt.u32(more, ahead, tiles);
        if more {
            issue_at(pa, pb, sa, sb, step_a, step_b, wr);
        }
        cp.r#async.commit_group();
        for step in 0..2 {
            multiply::<HALF, A_ALONG, B_ALONG, step>(acc, sums, la, lb, rd);
        }
        add.u32(top, base, SHARED as u32);
        add.u32(rd, rd, STAGE as u32);
        setp.ge.u32(end, rd, top);
        if end {
            mov.u32(rd, base);
        }
        add.u32(wr, wr, STAGE as u32);
        setp.ge.u32(end, wr, top);
        if end {
            mov.u32(wr, base);
        }
    }

    /// bounded-silu, `6 tanh(u / 6) σ(u)`, of `u`, into `u`.
    fn activate(u: f32) {
        let (tangent, sigma): (f32, f32);
        mul.rn.f32(tangent, u, 1.0 / 6.0);
        tanh.approx.f32(tangent, tangent);
        logistic(sigma, u);
        mul.rn.f32(u, tangent, sigma);
        mul.rn.f32(u, u, 6.0);
    }

    /// Its slope at `u`, `σ ((1 − t²) + 6 t (1 − σ))` with `t = tanh(u / 6)`, into `u`.
    fn slope(u: f32) {
        let (tangent, sigma, rest, first): (f32, f32, f32, f32);
        mul.rn.f32(tangent, u, 1.0 / 6.0);
        tanh.approx.f32(tangent, tangent);
        logistic(sigma, u);
        // 1 − t² + 6 t (1 − σ)
        mov.f32(rest, 1.0);
        sub.rn.f32(rest, rest, sigma);
        mul.rn.f32(rest, rest, tangent);
        mul.rn.f32(rest, rest, 6.0);
        neg.f32(first, tangent);
        fma.rn.f32(first, first, tangent, 1.0);
        add.rn.f32(rest, rest, first);
        mul.rn.f32(u, rest, sigma);
    }

    /// `σ(u) = 1 / (1 + e^−u)` into `sigma`.
    fn logistic(sigma: f32, u: f32) {
        mul.rn.f32(sigma, u, -1.442_695_f32);
        ex2.approx.ftz.f32(sigma, sigma);
        add.rn.f32(sigma, sigma, 1.0);
        rcp.approx.ftz.f32(sigma, sigma);
    }

    /// Adds the two sums that `t` holds as FP16 to `a` and `b`.
    fn add_halves(t: f16x2, a: f32, b: f32) {
        let (low, high): (f16, f16);
        let (l, u): (f32, f32);
        mov.b32((low, high), t);
        cvt.f32.f16(l, low);
        cvt.f32.f16(u, high);
        add.rn.f32(a, a, l);
        add.rn.f32(b, b, u);
    }

    /// The two pieces of 16 bytes thread `t` copies of an operand's tile for each stage: from `from` and the address
    /// after, `step` bytes on for each tile of `k`, to `to` from a stage's start. Of a tile with `k` along its rows,
    /// `ALONG`, 128 rows of 32 values from row `first`: rows `t / 4` and 64 after, values `8 (t mod 4)`. Of one with
    /// `k` across, 32 rows of 128 values from value `first`: rows `t / 16` and 16 after, values `8 (t mod 16)`.
    fn copies<const ALONG_K: bool, const OFFSET: usize>(
        from: [u64; 2],
        to: [u32; 2],
        step: u64,
        pointer: u64,
        ld: u32,
        first: u32,
        t: u32,
    ) {
        let (r, q, e): (u32, u32, u32);
        for j in 0..2 {
            if ALONG_K {
                shr.u32(r, t, 2);
                add.u32(r, r, (64 * j) as u32);
                and.b32(q, t, 3);
                shl.b32(q, q, 3);
                add.u32(e, first, r);
                mad.lo.u32(e, e, ld, q);
                mad.wide.u32(from[j], e, 2, pointer);
                mad.lo.u32(e, r, ALONG as u32, q);
            } else {
                shr.u32(r, t, 4);
                add.u32(r, r, (16 * j) as u32);
                and.b32(q, t, 15);
                shl.b32(q, q, 3);
                add.u32(e, first, q);
                mad.lo.u32(e, r, ld, e);
                mad.wide.u32(from[j], e, 2, pointer);
                mad.lo.u32(e, r, ACROSS as u32, q);
            }
            mad.lo.u32(to[j], e, 2, OFFSET as u32);
        }
        if ALONG_K {
            mov.u64(step, (2 * DEPTH) as u64);
        } else {
            mul.wide.u32(step, ld, (2 * DEPTH) as u32);
        }
    }

    /// Copies the next tile of each operand to the stage at `stage`, a constant from `base`, and moves the copies on.
    fn issue<const STAGE_AT: usize>(
        pa: [u64; 2],
        pb: [u64; 2],
        sa: [u32; 2],
        sb: [u32; 2],
        step_a: u64,
        step_b: u64,
        base: u32,
    ) {
        let to: u32;
        add.u32(to, base, STAGE_AT as u32);
        issue_at(pa, pb, sa, sb, step_a, step_b, to);
    }

    /// Copies the next tile of each operand to the stage at `to`.
    fn issue_at(pa: [u64; 2], pb: [u64; 2], sa: [u32; 2], sb: [u32; 2], step_a: u64, step_b: u64, to: u32) {
        let into: u32;
        for j in 0..2 {
            add.u32(into, to, sa[j]);
            cp.r#async.cg.shared.global([into], [pa[j]], 16);
            add.u64(pa[j], pa[j], step_a);
            add.u32(into, to, sb[j]);
            cp.r#async.cg.shared.global([into], [pb[j]], 16);
            add.u64(pb[j], pb[j], step_b);
        }
    }

    /// Where lane `lane` of the warp at `warp_m` points `ldmatrix` for `A`'s fragments of its 2 tiles of 16 rows, at
    /// steps 0 and 16 of `k`: `la[2 step + mt]`, in bytes from a stage's start.
    fn fragments_a<const ALONG_K: bool>(la: [u32; 4], lane: u32, warp_m: u32) {
        let (r, q, mi): (u32, u32, u32);
        for step in 0..2 {
            for mt in 0..2 {
                let at = 2 * step + mt;
                if ALONG_K {
                    // Row `lane mod 16`, values `8 (lane / 16)` on.
                    and.b32(r, lane, 15);
                    mad.lo.u32(r, warp_m, 32, r);
                    add.u32(r, r, (16 * mt) as u32);
                    shr.u32(q, lane, 4);
                    shl.b32(q, q, 3);
                    add.u32(q, q, (16 * step) as u32);
                    mad.lo.u32(la[at], r, ALONG as u32, q);
                } else {
                    // Matrix `lane / 8`: `k` 8 on for the third and fourth, rows 8 on for the second and fourth.
                    shr.u32(mi, lane, 3);
                    and.b32(r, lane, 7);
                    shr.u32(q, mi, 1);
                    mad.lo.u32(r, q, 8, r);
                    add.u32(r, r, (16 * step) as u32);
                    and.b32(q, mi, 1);
                    shl.b32(q, q, 3);
                    mad.lo.u32(q, warp_m, 32, q);
                    add.u32(q, q, (16 * mt) as u32);
                    mad.lo.u32(la[at], r, ACROSS as u32, q);
                }
                shl.b32(la[at], la[at], 1);
            }
        }
    }

    /// Where lane `lane` of the warp at `warp_n` points `ldmatrix` for `B`'s fragments of its 4 pairs of tiles of 8
    /// columns, at steps 0 and 16 of `k`: `lb[4 step + pair]`, in bytes from the start of the stage's `B`.
    fn fragments_b<const ALONG_K: bool>(lb: [u32; 8], lane: u32, warp_n: u32) {
        let (n, q, mi): (u32, u32, u32);
        for step in 0..2 {
            for pair in 0..4 {
                let at = 4 * step + pair;
                shr.u32(mi, lane, 3);
                // Matrix `mi`: columns 8 on for the third and fourth, `k` 8 on for the second and fourth.
                shr.u32(q, mi, 1);
                shl.b32(n, q, 3);
                mad.lo.u32(n, warp_n, 64, n);
                add.u32(n, n, (16 * pair) as u32);
                and.b32(q, mi, 1);
                shl.b32(q, q, 3);
                add.u32(q, q, (16 * step) as u32);
                if ALONG_K {
                    // `B [N][K]`: row `n + lane mod 8`, values `q` on.
                    and.b32(mi, lane, 7);
                    add.u32(n, n, mi);
                    mad.lo.u32(lb[at], n, ALONG as u32, q);
                } else {
                    // `B [K][N]`: row `q + lane mod 8`, values `n` on.
                    and.b32(mi, lane, 7);
                    add.u32(q, q, mi);
                    mad.lo.u32(lb[at], q, ACROSS as u32, n);
                }
                shl.b32(lb[at], lb[at], 1);
                add.u32(lb[at], lb[at], OPERAND as u32);
            }
        }
    }

    /// The products of step `STEP` of 16 of `k` of the stage at `stage`, added to the warp's sums.
    fn multiply<const HALF: usize, const A_ALONG: bool, const B_ALONG: bool, const STEP: usize>(
        acc: [f32; 64],
        sums: [f16x2; 32],
        la: [u32; 4],
        lb: [u32; 8],
        stage: u32,
    ) {
        let (fa, fb): ([f16x2; 8], [f16x2; 16]);
        let at: u32;
        for mt in 0..2 {
            add.u32(at, stage, la[2 * STEP + mt]);
            if A_ALONG {
                ldmatrix
                    .sync
                    .aligned
                    .m8n8
                    .x4
                    .shared
                    .b16((fa[4 * mt], fa[4 * mt + 1], fa[4 * mt + 2], fa[4 * mt + 3]), [at]);
            } else {
                ldmatrix
                    .sync
                    .aligned
                    .m8n8
                    .x4
                    .trans
                    .shared
                    .b16((fa[4 * mt], fa[4 * mt + 1], fa[4 * mt + 2], fa[4 * mt + 3]), [at]);
            }
        }
        for pair in 0..4 {
            add.u32(at, stage, lb[4 * STEP + pair]);
            if B_ALONG {
                ldmatrix
                    .sync
                    .aligned
                    .m8n8
                    .x4
                    .shared
                    .b16((fb[4 * pair], fb[4 * pair + 1], fb[4 * pair + 2], fb[4 * pair + 3]), [at]);
            } else {
                ldmatrix
                    .sync
                    .aligned
                    .m8n8
                    .x4
                    .trans
                    .shared
                    .b16((fb[4 * pair], fb[4 * pair + 1], fb[4 * pair + 2], fb[4 * pair + 3]), [at]);
            }
        }
        for mt in 0..2 {
            for nt in 0..8 {
                let (ia, ib) = (4 * mt, 2 * nt);
                let tile = 8 * mt + nt;
                if HALF == 1 {
                    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16(
                        (sums[2 * tile], sums[2 * tile + 1]),
                        (fa[ia], fa[ia + 1], fa[ia + 2], fa[ia + 3]),
                        (fb[ib], fb[ib + 1]),
                        (sums[2 * tile], sums[2 * tile + 1]),
                    );
                } else {
                    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32(
                        (acc[4 * tile], acc[4 * tile + 1], acc[4 * tile + 2], acc[4 * tile + 3]),
                        (fa[ia], fa[ia + 1], fa[ia + 2], fa[ia + 3]),
                        (fb[ib], fb[ib + 1]),
                        (acc[4 * tile], acc[4 * tile + 1], acc[4 * tile + 2], acc[4 * tile + 3]),
                    );
                }
            }
        }
    }
}

use kernite_cuda::{Error, Grid, Ptr, f16};

/// The operands' layout of a product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// `A [M][K]`, `B [K][N]`: activations by a weight.
    RowsRows,
    /// `A [M][K]`, `B [N][K]`: gradients by a weight's transpose.
    RowsColumns,
    /// `A [K][M]`, `B [K][N]`: activations' transpose by gradients, summed over rows.
    ColumnsRows,
}

/// What a product writes.
#[derive(Clone, Copy, Debug)]
pub enum Output {
    /// f32 `C = α s`.
    Store(Ptr<f32>),
    /// f32 `C += α s`.
    Add(Ptr<f32>),
    /// FP16 `H = α s`.
    Halves(Ptr<f16>),
    /// FP16 `H = α s f'(U)`, `U` the FP16 at the second.
    Back(Ptr<f16>, Ptr<f16>),
    /// FP16 `H = α s` and its bounded-silu at the second.
    Activate(Ptr<f16>, Ptr<f16>),
}

/// One product: `m` by `n` of `k` steps, each operand's rows `ld` apart and the output's `ldc`.
#[derive(Clone, Copy, Debug)]
pub struct Product {
    pub layout: Layout,
    pub a: Ptr<f16>,
    pub lda: usize,
    pub b: Ptr<f16>,
    pub ldb: usize,
    pub output: Output,
    pub ldc: usize,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub alpha: f32,
    /// FP16 sums, at twice the speed, or f32 ones.
    pub half: bool,
}

/// The blocks a product runs on: of 128 by 128 (`gemm`) or of 128 by 256 (`wide`), each of which takes one of `parts`
/// parts of `k`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    Narrow { parts: usize },
    Wide { parts: usize },
}

/// SMs of the RTX 5070 Ti, each of which holds one block of either kernel.
const SMS: usize = 70;

/// The fewest parts of `k`, each of at least 4 rounds of 128 steps, for which `blocks` blocks of output make at least
/// two waves over the SMs with the last at least 9/10 full; else those with the fullest last wave.
fn parts(blocks: usize, k: usize) -> usize {
    let rounds = k / 128;
    let mut best = (0.0, 1);
    for parts in 1..=rounds.min(64) {
        let size = rounds.div_ceil(parts);
        if parts > 1 && (size < 4 || rounds.div_ceil(size) != parts) {
            continue;
        }
        let total = blocks * parts;
        let fullness = total as f64 / (total.div_ceil(SMS) * SMS) as f64;
        if total >= 2 * SMS && fullness >= 0.9 {
            return parts;
        }
        if fullness > best.0 {
            best = (fullness, parts);
        }
    }
    best.1
}

/// Launches a product: on `wide` blocks where it has the output and they fill the SMs, else on blocks of 128 by 128;
/// the weights' gradients (`Xᵀ dY` into f32) in parts of `k`.
///
/// # Safety
///
/// Each pointer reaches the elements the product reads and writes, `m`, `n` and `k` are multiples of 128, and the
/// memory lasts until the kernel ends.
pub unsafe fn launch(kernels: &kernels::Kernels, product: &Product) -> Result<(), Error> {
    let Product { layout, output, m, n, k, half, .. } = *product;
    let covered = match (layout, output, half) {
        (Layout::RowsRows, Output::Halves(_) | Output::Activate(..), true) => true,
        (Layout::RowsRows, Output::Store(_) | Output::Halves(_), false) => true,
        (Layout::RowsColumns, Output::Add(_) | Output::Halves(_) | Output::Back(..), true) => true,
        (Layout::RowsColumns, Output::Add(_) | Output::Halves(_), false) => true,
        (Layout::ColumnsRows, Output::Add(_), _) => true,
        _ => false,
    };
    let blocks = (m / 128) * (n / 256);
    let narrow = if layout == Layout::ColumnsRows {
        Shape::Narrow { parts: parts((m / 128) * (n / 128), k) }
    } else {
        Shape::Narrow { parts: 1 }
    };
    let shape = if !covered || n % 256 != 0 {
        narrow
    } else if layout == Layout::ColumnsRows {
        Shape::Wide { parts: parts(blocks, k) }
    } else if blocks >= 2 * SMS {
        Shape::Wide { parts: 1 }
    } else {
        narrow
    };
    unsafe { launch_shaped(kernels, product, shape) }
}

/// Launches a product on blocks of the given shape.
///
/// # Safety
///
/// As `launch`; a wide shape needs `n` a multiple of 256 and the output among `wide`'s, `Xᵀ dY` into f32 among them.
pub unsafe fn launch_shaped(kernels: &kernels::Kernels, product: &Product, shape: Shape) -> Result<(), Error> {
    let Product { layout, a, lda, b, ldb, output, ldc, m, n, k, alpha, half } = *product;
    assert!(m % 128 == 0 && n % 128 == 0 && k % 128 == 0 && k > 0, "a product of {m} by {n} of {k} steps");
    let none_f32 = Ptr::<f32>::new(0);
    let none_f16 = Ptr::<f16>::new(0);
    let (c, h, aux, activated, out) = match output {
        Output::Store(c) => (c, none_f16, none_f16, none_f16, kernels::STORE),
        Output::Add(c) => (c, none_f16, none_f16, none_f16, kernels::ADD),
        Output::Halves(h) => (none_f32, h, none_f16, none_f16, kernels::HALVES),
        Output::Back(h, u) => (none_f32, h, u, none_f16, kernels::BACK),
        Output::Activate(h, s) => (none_f32, h, none_f16, s, kernels::ACTIVATE),
    };
    let layout = match layout {
        Layout::RowsRows => kernels::ROWS_ROWS,
        Layout::RowsColumns => kernels::ROWS_COLUMNS,
        Layout::ColumnsRows => kernels::COLUMNS_ROWS,
    };
    if let Shape::Wide { parts } = shape {
        assert!(n % 256 == 0, "a wide product of {n} columns");
        // Parts of whole rounds of 128 steps, all but the last of one size.
        let rounds = k / 128;
        let part = rounds.div_ceil(parts) * 128;
        let parts = k.div_ceil(part);
        let grid =
            Grid::of([n / 256, m / 128, parts], [kernels::THREADS, 1, 1]).with_shared(kernels::WIDE_SHARED as u32);
        let (k, part, lda, ldb, ldc) = (k as u32, part as u32, lda as u32, ldb as u32, ldc as u32);
        macro_rules! wide {
            ($l:literal, $o:literal, $h:literal) => {
                unsafe { kernels.wide::<$l, $o, $h>(grid, a, b, c, h, aux, activated, k, part, lda, ldb, ldc, alpha) }
            };
        }
        // The products of different parts add up only by atomic adds.
        assert!(parts == 1 || layout == kernels::COLUMNS_ROWS, "a product in {parts} parts that is not Xᵀ dY");
        return match (layout, out, half) {
            (0, 2, true) => wide!(0, 2, 1),
            (0, 4, true) => wide!(0, 4, 1),
            (1, 1, true) => wide!(1, 1, 1),
            (1, 2, true) => wide!(1, 2, 1),
            (1, 3, true) => wide!(1, 3, 1),
            (2, 1, true) => wide!(2, 5, 1),
            (0, 0, false) => wide!(0, 0, 0),
            (0, 2, false) => wide!(0, 2, 0),
            (1, 1, false) => wide!(1, 1, 0),
            (1, 2, false) => wide!(1, 2, 0),
            (2, 1, false) => wide!(2, 5, 0),
            other => panic!("no wide product of layout, output and sums {other:?}"),
        };
    }
    let Shape::Narrow { parts } = shape else { unreachable!("a wide product returned above") };
    let rounds = k / 128;
    let part = rounds.div_ceil(parts) * 128;
    let parts = k.div_ceil(part);
    assert!(parts == 1 || layout == kernels::COLUMNS_ROWS, "a product in {parts} parts that is not Xᵀ dY");
    let grid = Grid::of([n / 128, m / 128, parts], [kernels::THREADS, 1, 1]).with_shared(kernels::SHARED as u32);
    let (k, part, lda, ldb, ldc) = (k as u32, part as u32, lda as u32, ldb as u32, ldc as u32);
    macro_rules! go {
        ($l:literal, $o:literal, $h:literal) => {
            unsafe { kernels.gemm::<$l, $o, $h>(grid, a, b, c, h, aux, activated, k, part, lda, ldb, ldc, alpha) }
        };
    }
    match (layout, out, half) {
        (0, 2, true) => go!(0, 2, 1),
        (0, 4, true) => go!(0, 4, 1),
        (1, 0, true) => go!(1, 0, 1),
        (1, 1, true) => go!(1, 1, 1),
        (1, 2, true) => go!(1, 2, 1),
        (1, 3, true) => go!(1, 3, 1),
        (2, 1, true) => go!(2, 5, 1),
        (0, 0, false) => go!(0, 0, 0),
        (0, 2, false) => go!(0, 2, 0),
        (0, 4, false) => go!(0, 4, 0),
        (1, 0, false) => go!(1, 0, 0),
        (1, 1, false) => go!(1, 1, 0),
        (1, 2, false) => go!(1, 2, 0),
        (1, 3, false) => go!(1, 3, 0),
        (2, 1, false) => go!(2, 5, 0),
        other => panic!("no product of layout, output and sums {other:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::{MersenneTwister, Normal};
    use kernite_cuda::Cuda;

    fn halves(count: usize, generator: &mut MersenneTwister) -> Vec<f16> {
        let mut normal = Normal::new(1.0);
        (0..count).map(|_| f16::from_f32(normal.draw(generator))).collect()
    }

    /// Every instance against f64 sums of the same FP16 operands, on a product of 256 by 384 of 512 steps.
    #[test]
    fn products_match_f64() -> Result<(), Error> {
        let cuda = Cuda::new()?;
        let kernels = kernels::Kernels::load(&cuda)?;
        let shapes = [
            (Shape::Narrow { parts: 1 }, 256usize, 384usize, 512usize),
            (Shape::Narrow { parts: 3 }, 256, 384, 512),
            (Shape::Wide { parts: 1 }, 256, 512, 512),
            (Shape::Wide { parts: 3 }, 256, 512, 512),
        ];
        for (shape, m, n, k) in shapes {
            let wide = matches!(shape, Shape::Wide { .. });
            let mut generator = MersenneTwister::new(1);
            let a_values = halves(m * k, &mut generator);
            let b_values = halves(k * n, &mut generator);
            let u_values = halves(m * n, &mut generator);
            let prior: Vec<f32> = (0..m * n).map(|index| (index % 7) as f32 - 3.0).collect();
            let a = cuda.upload(&a_values)?;
            let b = cuda.upload(&b_values)?;
            let u = cuda.upload(&u_values)?;
            let at = |values: &[f16], index: usize| f64::from(values[index].to_f32());
            for layout in [Layout::RowsRows, Layout::RowsColumns, Layout::ColumnsRows] {
                // A(i, k) and B(k, j) as each layout stores them.
                let a_of = |i: usize, s: usize| match layout {
                    Layout::ColumnsRows => at(&a_values, s * m + i),
                    _ => at(&a_values, i * k + s),
                };
                let b_of = |s: usize, j: usize| match layout {
                    Layout::RowsColumns => at(&b_values, j * k + s),
                    _ => at(&b_values, s * n + j),
                };
                let exact: Vec<f64> =
                    (0..m * n).map(|index| (0..k).map(|s| a_of(index / n, s) * b_of(s, index % n)).sum()).collect();
                let (lda, ldb) = match layout {
                    Layout::RowsRows => (k, n),
                    Layout::RowsColumns => (k, k),
                    Layout::ColumnsRows => (m, n),
                };
                for half in [false, true] {
                    for kind in 0..5 {
                        let mut c = cuda.upload(&prior)?;
                        let mut h = cuda.alloc::<f16>(m * n)?;
                        let mut s = cuda.alloc::<f16>(m * n)?;
                        let output = match kind {
                            0 => Output::Store(c.ptr()),
                            1 => Output::Add(c.ptr()),
                            2 => Output::Halves(h.ptr()),
                            3 => Output::Back(h.ptr(), u.ptr()),
                            _ => Output::Activate(h.ptr(), s.ptr()),
                        };
                        let supported = matches!(
                            (layout, kind),
                            (Layout::RowsRows, 0 | 2 | 4) | (Layout::RowsColumns, 0..=3) | (Layout::ColumnsRows, 1)
                        );
                        if !supported || (half && matches!((layout, kind), (Layout::RowsRows, 0))) {
                            continue;
                        }
                        let wide_has = match (layout, half) {
                            (Layout::RowsRows, true) => matches!(kind, 2 | 4),
                            (Layout::RowsRows, false) => matches!(kind, 0 | 2),
                            (Layout::RowsColumns, true) => matches!(kind, 1..=3),
                            (Layout::RowsColumns, false) => matches!(kind, 1 | 2),
                            (Layout::ColumnsRows, _) => kind == 1,
                        };
                        // Parts of `k` add up by atomic adds, which only `Xᵀ dY` into f32 takes.
                        let parted = matches!(shape, Shape::Wide { parts: 3 } | Shape::Narrow { parts: 3 });
                        if (wide && !wide_has) || (parted && layout != Layout::ColumnsRows) {
                            continue;
                        }
                        let product = Product {
                            layout,
                            a: a.ptr(),
                            lda,
                            b: b.ptr(),
                            ldb,
                            output,
                            ldc: n,
                            m,
                            n,
                            k,
                            alpha: 0.5,
                            half,
                        };
                        unsafe { launch_shaped(&kernels, &product, shape)? };
                        cuda.sync()?;
                        let got: Vec<f64> = match kind {
                            0 | 1 => c.read()?.iter().map(|&x| f64::from(x)).collect(),
                            _ => h.read()?.iter().map(|x| f64::from(x.to_f32())).collect(),
                        };
                        let activated = s.read()?;
                        let mut worst: f64 = 0.0;
                        for index in 0..m * n {
                            let mut want = 0.5 * exact[index];
                            let u_value = at(&u_values, index);
                            match kind {
                                1 => want += f64::from(prior[index]),
                                3 => want *= crate::reference::bounded_silu_derivative(u_value),
                                _ => {}
                            }
                            worst = worst.max((got[index] - want).abs());
                            if kind == 4 {
                                let want_activated = crate::reference::bounded_silu(f64::from(got[index]));
                                let error = (f64::from(activated[index].to_f32()) - want_activated).abs();
                                assert!(error < 2e-2 * want_activated.abs().max(1.0), "bounded-silu {index}: {error}");
                            }
                        }
                        // Sums of 512 products of N(0, 1) have a deviation near 11; FP16 sums lose about 2^-11 of each
                        // partial sum, and FP16 outputs keep 11 bits.
                        let bound = if half || kind >= 2 { 0.05 } else { 1e-3 };
                        assert!(worst < bound, "{layout:?} output {kind} half {half} {shape:?}: worst error {worst}");
                        drop((&mut c, &mut h, &mut s));
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod timing {
    use super::*;
    use kernite_cuda::{Buffer, Cuda};

    /// FP16 values spread over (−1, 1), so that the tensor cores draw the power they draw in training.
    fn noise(cuda: &Cuda, count: usize, seed: u64) -> Result<Buffer<f16>, Error> {
        let mut state = seed;
        let values: Vec<f16> = (0..count)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                f16::from_f32(((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0)
            })
            .collect();
        cuda.upload(&values)
    }

    /// The products of one visit of a fork batch of one image at width 1024, each as the model makes it:
    /// `cargo test --release time_products -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn time_products() -> Result<(), Error> {
        let cuda = Cuda::new()?;
        let kernels = kernels::Kernels::load(&cuda)?;
        let (rows, width, inner) = (23_424usize, 1024usize, 2048usize);
        let x = noise(&cuda, rows * 3 * width, 1)?;
        let w = noise(&cuda, 3 * width * width, 2)?;
        let u = noise(&cuda, rows * inner, 3)?;
        let y = cuda.alloc::<f16>(rows * 3 * width)?;
        let z = cuda.alloc::<f16>(rows * 3 * width)?;
        let c = cuda.alloc::<f32>(rows * width)?;
        let g = cuda.alloc::<f32>(3 * width * width)?;
        use Layout::*;
        let cases = [
            ("X W_qkv", RowsRows, rows, 3 * width, width, Output::Halves(y.ptr())),
            ("att W_O", RowsRows, rows, width, width, Output::Halves(y.ptr())),
            ("Y W_up, f", RowsRows, rows, inner, width, Output::Activate(y.ptr(), z.ptr())),
            ("S W_down", RowsRows, rows, width, inner, Output::Halves(y.ptr())),
            ("dD W_downT f'", RowsColumns, rows, inner, width, Output::Back(y.ptr(), u.ptr())),
            ("G += dU W_upT", RowsColumns, rows, width, inner, Output::Add(c.ptr())),
            ("dB W_OT", RowsColumns, rows, width, width, Output::Halves(y.ptr())),
            ("G += dP W_qkvT", RowsColumns, rows, width, 3 * width, Output::Add(c.ptr())),
            ("dP W_qkvT, FP16 out", RowsColumns, rows, width, 3 * width, Output::Halves(y.ptr())),
            ("dW_down", ColumnsRows, inner, width, rows, Output::Add(g.ptr())),
            ("dW_up", ColumnsRows, width, inner, rows, Output::Add(g.ptr())),
            ("dW_O", ColumnsRows, width, width, rows, Output::Add(g.ptr())),
            ("dW_qkv", ColumnsRows, width, 3 * width, rows, Output::Add(g.ptr())),
        ];
        let mut visit = 0.0;
        for (index, (name, layout, m, n, k, output)) in cases.into_iter().enumerate() {
            let (lda, ldb) = match layout {
                RowsRows => (k, n),
                RowsColumns => (k, k),
                ColumnsRows => (m, n),
            };
            let product =
                Product { layout, a: x.ptr(), lda, b: w.ptr(), ldb, output, ldc: n, m, n, k, alpha: 1.0, half: true };
            let product = match layout {
                ColumnsRows => Product { b: u.ptr(), ..product },
                _ => product,
            };
            for _ in 0..3 {
                unsafe { launch(&kernels, &product)? };
            }
            let (start, end) = (cuda.timed_event()?, cuda.timed_event()?);
            let repeats = 20;
            start.record()?;
            for _ in 0..repeats {
                unsafe { launch(&kernels, &product)? };
            }
            end.record()?;
            end.sync()?;
            let seconds = end.duration_since(&start)?.as_secs_f64() / f64::from(repeats);
            let tflops = 2.0 * (m * n * k) as f64 / seconds / 1e12;
            if index != 8 {
                visit += seconds;
            }
            println!("{name:>20}: {:.3} ms, {tflops:.1} TFLOPS", seconds * 1e3);
        }
        println!("a visit's products: {:.2} ms", visit * 1e3);
        Ok(())
    }
}

mod listing {
    /// Writes the module's PTX to `$PTX_OUT`, for `ptxas -v`.
    #[test]
    #[ignore]
    fn write_ptx() {
        let path = std::env::var("PTX_OUT").expect("PTX_OUT");
        std::fs::write(path, super::kernels::PTX).expect("written");
    }
}
