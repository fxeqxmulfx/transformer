//! The BF16 kernels of the recipe of `capri_milli_v2.cu`, each one kernite proves safe. A BF16
//! tensor is stored as words of two values, the first in the low half, so that its pointer is a
//! `u32` one; its rows have an even count of values.

#[kernite_macros::kernels]
pub mod kernels {
    /// `C[r][j] = Σ_k A(r, k) B(k, j)` of BF16 `A` and `B`, summed in FP32 on the tensor cores
    /// (`mma` of `m16n8k16`), for `r < rows`, `j < cols` and `k` of the split `p`, the `split8`
    /// runs of 8 from `p · split8` on that are below `inner`, `split8` a multiple of 4, where
    /// `ctaid.z = l · splits + p`. `A` is `rows × inner` of `TA = 0` and `inner × rows` of
    /// `TA = 1`; `B` is `cols × inner` of `TB = 1` and `inner × cols` of `TB = 0`. `rows` of `TA = 1`
    /// is a multiple of 8, and so is `inner` of `TA = 0`, but of `TA = 1` any count, the rows of a
    /// batch; `cols` is a multiple of 16; `rows8`, `cols8` and `inner8` are the three divided by 8,
    /// `inner8` rounded up. Of `TA = 1`, the blocks of `l` below `layers` make the product of
    /// layer `l`, of the `A` and `B` that are `l · astride` and `l · bstride`
    /// runs of 8 on: the weights' gradients of all the layers at once. Of `TA = 0`, launch it on
    /// `splits = layers = 1`.
    ///
    /// What it writes, of `OUT`: 0, `C` in BF16 to `cb`; 1, `cb + C`, in BF16; 2, `C` in FP32 to
    /// `cf`; 3, `u = C` in BF16 to `cb` and `silu(u)` to `cs`; 4, `d · silu'(u)` in BF16 to `cb`,
    /// of `d = C` and `u` in `aux`, each rounded to BF16 first; 5, `C` in FP32 to `cf`, from
    /// `ctaid.z · cstride4` runs of 4 on, rows `8 cols8` values apart: of one split, a layer's
    /// product where its gradient is, and of more a split's part of a sum, which `sum_parts` sums
    /// in the splits' order, so that a run gives the same sum as any other; 6 and 7, those of 3
    /// and 4 of Capri-Milli v3's bounded SiLU, `f(u) = c tanh(u / c) σ(u)` of `c = 6`, in place
    /// of SiLU.
    ///
    /// A block is `[4][8][W]`, `W` warps, 4 or 8, `tid.x = c` and `tid.y = g` of lane `l = c + 4 g`
    /// of warp `w = tid.z`, of a tile of 64 columns, `64 ctaid.x` on, and `16 W` rows, two parts of
    /// `8 W` a grid apart, as kernite proves each thread's writes its own: warp `w` has rows
    /// `8 W ctaid.y + 8 w` on and `8 W nctaid.y` past them, 8 each. Launch it on
    /// `⌈cols / 64⌉ × ⌈rows / 16 W⌉ × layers · splits` blocks. Of 8 warps, a block reads the
    /// columns' B once for twice the rows, so that the GPU's L2, which every piece a block copies
    /// passes through as one request a sector, serves a quarter fewer bytes for each product: the
    /// weights' gradients, whose L2 was busy 91% of the time, took a fifth less time so at width
    /// 512 on the RTX 5070 Ti, but the products of A along `k`, of a short `k`, none less, so
    /// those have an instance of 4 warps alone. Shared memory is a ring of 3 stages,
    /// each 32 values of `k` of both tiles, as pieces of 8 values, 16 bytes: round `i` copies step
    /// `i` to stage `i % 3` by `cp.async` through L1, and each warp makes the 16 products of step
    /// `i − 2`, so that the copies of two steps are in flight while the tensor cores work. Its
    /// fragments it takes by `ldmatrix`, `.trans` where the tile is stored with `k` down its rows.
    /// A round whose pieces are not all inside A and B, at an edge of either, loads them instead,
    /// zero past the matrices, and stores them. (`cp.async.cg`, past L1, took twice as long on the
    /// RTX 5070 Ti.) A copy of a warp writes shared memory once for each line of 128 bytes that
    /// each 8 lanes `4 g + c` read, so a tile stored with `k` down its rows is copied by the lanes
    /// of a row of `k` side by side: of 8 warps a copy reads 4 lines, where a lane a row of `k` read
    /// 32 and took 34 writes, not 16, and the weights' gradients took a sixth less time so. A keeps
    /// piece `(t, i, s)` at `73 t + 18 i + s`, of `W` pieces of 16 rows `t`, `i` the run of 8 values
    /// of `k`, or of `k` two runs of 8 rows of `k`, and `s` the row, or the run of 8 of the row and
    /// the row of `k`; B along `k` keeps `(t, i, s)` at `66 i + 16 t + s`, of 4 pieces of 16
    /// columns, and B down `k` its run of 8 columns `u` of row `r` of `k` at `36 u + r`. So the 16
    /// rows of an `ldmatrix.x2` are 16 pieces in a row, lane `l` the `l`-th, and those of an
    /// `.x4.trans` of B down `k` 32, and the pieces of a line that lanes stage at once are of no
    /// bank alike. At the end the four lanes of a row trade their values by `shfl`, so that each
    /// writes 16 columns in a row.
    #[instances(
        (0, 1, 0, 4), (0, 1, 2, 4), (0, 1, 3, 4), (0, 0, 0, 4), (0, 0, 1, 4), (0, 0, 4, 4), (1, 0, 5, 4), (1, 0, 5, 8),
        (0, 1, 6, 4), (0, 0, 7, 4)
    )]
    #[reqntid(4, 8, W)]
    pub extern "ptx-kernel" fn gemm<const TA: usize, const TB: usize, const OUT: usize, const W: usize>(
        a: *const u32,
        b: *const u32,
        aux: *const u32,
        cb: *mut u32,
        cs: *mut u32,
        cf: *mut f32,
        rows: u32,
        cols: u32,
        inner: u32,
        rows8: u32,
        cols8: u32,
        inner8: u32,
        split8: u32,
        splits: u32,
        layers: u32,
        astride: u32,
        bstride: u32,
        cstride4: u32,
    ) {
        let sa: shared<[u32; 3 * (292 * W + 64)], 16>;
        let sb: shared<[u32; 3456], 16>;
        let (c, g, w, bx, by, ny, k8, kend8, e, row, unit): (u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32);
        let past: pred;
        let at: u64;
        mov.u32(c, tid.x);
        mov.u32(g, tid.y);
        mov.u32(w, tid.z);
        mov.u32(bx, ctaid.x);
        mov.u32(by, ctaid.y);
        mov.u32(ny, nctaid.y);
        // `ctaid.z = layer · splits + part`: of `TA = 1`, the block's product is that of `layer`,
        // whose A, B and C are `astride` and `bstride` runs of 8 and `cstride4` runs of 4 past the
        // layer's before; `part` is its split.
        let (layer, part): (u32, u32);
        mov.u32(e, ctaid.z);
        div.u32(layer, e, splits);
        rem.u32(part, e, splits);
        setp.ge.u32(past, layer, layers);
        if past {
            ret();
        }
        setp.ge.u32(past, part, splits);
        if past {
            ret();
        }
        mul.lo.u32(k8, part, split8);
        add.u32(kend8, k8, split8);
        // The rows of A the thread stages, `rm` and `rm + 8 W nctaid.y`, of TA = 0; of TA = 1, row
        // `8 (rr + ak) + ar` of k of their runs of 8, `um` and `um + W nctaid.y`, which the lanes `g`
        // of 8 warps take side by side, the 128 bytes of a row of k, and the lanes `c` of 4 warps,
        // 64. Of B, of TB = 0, row `8 rr + bk` of k, `bk = 4 w + c`, and of 4 warps 16 past it too,
        // of its run `un = 8 ctaid.x + g`, the lanes `g` side by side; of TB = 1 the rows `rn` and of
        // 4 warps `rn + 8`. So a copy of 8 warps down k reads 4 rows of 128 bytes, where it read 32
        // pieces of 16 bytes from 32 rows, which shared memory took as many writes.
        let (rm, um, un, rn, sm, ak, ar, bk): (u32, u32, u32, u32, u32, u32, u32, u32);
        mul.lo.u32(rm, by, (8 * W) as u32);
        mad.lo.u32(rm, w, 8, rm);
        add.u32(rm, rm, g);
        mul.lo.u32(um, by, W as u32);
        if W == 8 {
            add.u32(um, um, g);
            mov.u32(ak, c);
            mov.u32(ar, w);
        } else {
            add.u32(um, um, c);
            mov.u32(ak, w);
            mov.u32(ar, g);
        }
        shl.b32(un, bx, 3);
        add.u32(un, un, g);
        mad.lo.u32(bk, w, 4, c);
        shl.b32(rn, bx, 6);
        mad.lo.u32(rn, w, (64 / W) as u32, rn);
        add.u32(rn, rn, g);
        mul.lo.u32(sm, ny, (8 * W) as u32);
        let acc: [f32; 32];
        for i in 0..32 {
            mov.f32(acc[i], 0.0);
        }
        let (base_a, base_b, put_a, put_b, get_a, get_b): (u32, u32, u32, u32, u32, u32);
        mov.u32(base_a, sa);
        mov.u32(base_b, sb);
        // The pieces the thread copies, of A `73 t + 18 i + s` and 8 on, of its run `t` of 16 rows,
        // its run `i` of k and its row or row of k `s`: `73 w + 18 c + g` of TA = 0, and of TA = 1
        // `73 g + 18 c + w` of 8 warps and `73 c + 18 w + g` of 4; of B, of TB = 1 `66 c + (64 / W) w + g`
        // and of 4 warps 8 on, and of TB = 0 `36 g + bk`, its run `g` of 8 columns and row of k
        // `bk`, and of 4 warps 16 on. A's runs of 16 rows are an odd count of pieces apart, its runs
        // of k 18, and B's runs of 8 columns 36, so that the lanes of a line that a copy writes at
        // once, of the 8 lanes `4 g + c` of `g` even and `g + 1`, are of no bank alike. The one lane
        // `l` of warp `w` reads, `73 w + l` of A and `l` of B, of k's first run, in stage 0.
        if TA == 0 {
            mad.lo.u32(e, w, 73, g);
            mad.lo.u32(e, c, 18, e);
        } else {
            mad.lo.u32(e, ak, 18, ar);
            if W == 8 {
                mad.lo.u32(e, g, 73, e);
            } else {
                mad.lo.u32(e, c, 73, e);
            }
        }
        mad.lo.u32(put_a, e, 16, base_a);
        if TB == 1 {
            mad.lo.u32(e, c, 66, g);
            mad.lo.u32(e, w, (64 / W) as u32, e);
        } else {
            mad.lo.u32(e, g, 36, bk);
        }
        mad.lo.u32(put_b, e, 16, base_b);
        mad.lo.u32(e, g, 4, c);
        mad.lo.u32(get_b, e, 16, base_b);
        mad.lo.u32(e, w, 73, e);
        mad.lo.u32(get_a, e, 16, base_a);
        let af: [bf16x2; 8];
        let bf: [bf16x2; 16];
        let (rr, kq, stop, q, tail_a, tail_b): (u32, u32, u32, u32, u32, u32);
        let va: [u32; 8];
        let vb: [u32; 8];
        // Past the block's last row of A, of TA = 0, or its last run of 8 rows, of TA = 1; and
        // past its last row of B, of TB = 1, or its last run of 8 columns, of TB = 0.
        add.u32(e, by, ny);
        if TA == 0 {
            mad.lo.u32(tail_a, e, (8 * W) as u32, (8 * W) as u32);
        } else {
            mad.lo.u32(tail_a, e, W as u32, W as u32);
        }
        if TB == 1 {
            mad.lo.u32(tail_b, bx, 64, 64);
        } else {
            mad.lo.u32(tail_b, bx, 8, 8);
        }
        // Round `i`, of the runs `rr = k8 + 4 i` on, copies them to stage `i % 3`, `cp.async`, and
        // makes the products of those of round `i − 2`, which its wait and barrier saw in: the
        // copies of two rounds are in flight while the warps multiply. Stage `i % 3` held the runs
        // of round `i − 3`, whose products every warp made before the barrier.
        add.u32(kq, k8, 8);
        add.u32(stop, kend8, 8);
        mov.u32(rr, k8);
        label(each_triple);
        for st in 0..3 {
            let (put, get) = (((1168 * W + 256) * st) as u32, ((1168 * W + 256) * ((st + 1) % 3)) as u32);
            let (putb, getb) = ((4608 * st) as u32, (4608 * ((st + 1) % 3)) as u32);
            // Never so of `split8` a multiple of 4; it keeps `rr` from wrapping.
            setp.ge.u32(past, rr, stop);
            if past {
                bra(leave);
            }
            bra(stay);
            // A thread leaves with none of its copies in flight.
            label(leave);
            cp.r#async.wait_all();
            bra(done);
            label(stay);
            cp.r#async.wait_group(1);
            bar.sync(0);
            setp.ge.u32(past, rr, kend8);
            if past {
                bra(copied);
            }
            // The round's runs and the block's rows all inside A and B: copies, of no compare of a
            // thread's own, so that the compares that keep its reads of A and B inside them are the
            // block's alone. Else the round loads and stores, as `slow` does.
            add.u32(q, rr, 4);
            setp.gt.u32(past, q, kend8);
            if past {
                bra(slow);
            }
            setp.gt.u32(past, q, inner8);
            if past {
                bra(slow);
            }
            shl.b32(q, q, 3);
            setp.gt.u32(past, q, inner);
            if past {
                bra(slow);
            }
            if TA == 0 {
                setp.gt.u32(past, tail_a, rows);
            } else {
                setp.gt.u32(past, tail_a, rows8);
            }
            if past {
                bra(slow);
            }
            if TB == 1 {
                setp.gt.u32(past, tail_b, cols);
            } else {
                setp.gt.u32(past, tail_b, cols8);
            }
            if past {
                bra(slow);
            }
            // None copies but the threads of a block of `[4][8][W]`: the compares tell kernite how
            // far apart the threads' pieces are.
            setp.ge.u32(past, c, 4);
            if past {
                bra(copied);
            }
            setp.ge.u32(past, g, 8);
            if past {
                bra(copied);
            }
            setp.ge.u32(past, w, W as u32);
            if past {
                bra(copied);
            }
            for j in 0..2 {
                let (o, ob) = (put + (128 * j) as u32, putb + (128 * (2 - TB) * j) as u32);
                // A's piece j. Along k: row `rm` (j = 0) or `rm + 8 W nctaid.y`, run `rr + c`. Down k:
                // row `8 (rr + ak) + ar` of k, run `um` or `um + W nctaid.y`.
                if TA == 0 {
                    mov.u32(row, rm);
                    if j == 1 {
                        add.u32(row, row, sm);
                    }
                    add.u32(unit, rr, c);
                    mad.lo.u32(e, row, inner8, unit);
                } else {
                    add.u32(row, rr, ak);
                    mad.lo.u32(row, row, 8, ar);
                    mov.u32(unit, um);
                    if j == 1 {
                        mad.lo.u32(unit, ny, W as u32, unit);
                    }
                    mad.lo.u32(e, row, rows8, unit);
                    mad.lo.u32(e, layer, astride, e);
                }
                mad.wide.u32(at, e, 16, a);
                cp.r#async.ca.shared.global([put_a + o], [at], 16);
                // B's, of 4 warps two and of 8 one: of TB = 1 row `rn` or `rn + 8`, run `rr + c`; of
                // TB = 0 row `8 (rr + c) + w` of k or 4 past it, run `un`.
                if j < 8 / W {
                    if TB == 1 {
                        mov.u32(row, rn);
                        if j == 1 {
                            add.u32(row, row, 8);
                        }
                        add.u32(unit, rr, c);
                        mad.lo.u32(e, row, inner8, unit);
                    } else {
                        mad.lo.u32(row, rr, 8, bk);
                        if j == 1 {
                            add.u32(row, row, 16);
                        }
                        mad.lo.u32(e, row, cols8, un);
                        if TA == 1 {
                            mad.lo.u32(e, layer, bstride, e);
                        }
                    }
                    mad.wide.u32(at, e, 16, b);
                    cp.r#async.ca.shared.global([put_b + ob], [at], 16);
                }
            }
            bra(copied);
            // A round at an edge of A or B: loads, zeros past them, and stores, of the stage alike.
            label(slow);
            for j in 0..2 {
                for i in 0..4 {
                    mov.u32(va[4 * j + i], 0);
                    mov.u32(vb[4 * j + i], 0);
                }
                if TA == 0 {
                    mov.u32(row, rm);
                    if j == 1 {
                        add.u32(row, row, sm);
                    }
                    add.u32(unit, rr, c);
                    setp.ge.u32(past, row, rows);
                    if past {
                        bra(loaded_a);
                    }
                    setp.ge.u32(past, unit, kend8);
                    if past {
                        bra(loaded_a);
                    }
                    setp.ge.u32(past, unit, inner8);
                    if past {
                        bra(loaded_a);
                    }
                    mad.lo.u32(e, row, inner8, unit);
                } else {
                    add.u32(e, rr, ak);
                    mad.lo.u32(row, e, 8, ar);
                    mov.u32(unit, um);
                    if j == 1 {
                        mad.lo.u32(unit, ny, W as u32, unit);
                    }
                    setp.ge.u32(past, e, kend8);
                    if past {
                        bra(loaded_a);
                    }
                    setp.ge.u32(past, row, inner);
                    if past {
                        bra(loaded_a);
                    }
                    setp.ge.u32(past, unit, rows8);
                    if past {
                        bra(loaded_a);
                    }
                    mad.lo.u32(e, row, rows8, unit);
                    mad.lo.u32(e, layer, astride, e);
                }
                mad.wide.u32(at, e, 16, a);
                ld.global.nc.v4.b32((va[4 * j], va[4 * j + 1], va[4 * j + 2], va[4 * j + 3]), [at]);
                label(loaded_a);
                if j < 8 / W {
                    if TB == 1 {
                        mov.u32(row, rn);
                        if j == 1 {
                            add.u32(row, row, 8);
                        }
                        add.u32(unit, rr, c);
                        setp.ge.u32(past, row, cols);
                        if past {
                            bra(loaded_b);
                        }
                        setp.ge.u32(past, unit, kend8);
                        if past {
                            bra(loaded_b);
                        }
                        setp.ge.u32(past, unit, inner8);
                        if past {
                            bra(loaded_b);
                        }
                        mad.lo.u32(e, row, inner8, unit);
                    } else {
                        mad.lo.u32(row, rr, 8, bk);
                        if j == 1 {
                            add.u32(row, row, 16);
                        }
                        shl.b32(e, kend8, 3);
                        setp.ge.u32(past, row, e);
                        if past {
                            bra(loaded_b);
                        }
                        setp.ge.u32(past, row, inner);
                        if past {
                            bra(loaded_b);
                        }
                        setp.ge.u32(past, un, cols8);
                        if past {
                            bra(loaded_b);
                        }
                        mad.lo.u32(e, row, cols8, un);
                        if TA == 1 {
                            mad.lo.u32(e, layer, bstride, e);
                        }
                    }
                    mad.wide.u32(at, e, 16, b);
                    ld.global.nc.v4.b32((vb[4 * j], vb[4 * j + 1], vb[4 * j + 2], vb[4 * j + 3]), [at]);
                    label(loaded_b);
                }
            }
            setp.ge.u32(past, c, 4);
            if past {
                bra(copied);
            }
            setp.ge.u32(past, g, 8);
            if past {
                bra(copied);
            }
            setp.ge.u32(past, w, W as u32);
            if past {
                bra(copied);
            }
            for j in 0..2 {
                let (o, ob) = (put + (128 * j) as u32, putb + (128 * (2 - TB) * j) as u32);
                st.shared.v4.b32([put_a + o], (va[4 * j], va[4 * j + 1], va[4 * j + 2], va[4 * j + 3]));
                if j < 8 / W {
                    st.shared.v4.b32([put_b + ob], (vb[4 * j], vb[4 * j + 1], vb[4 * j + 2], vb[4 * j + 3]));
                }
            }
            label(copied);
            setp.lt.u32(past, rr, kq);
            if past {
                bra(multiplied);
            }
            // Of k's runs `2 ks` and `2 ks + 1`: a0 and a1, then a2 and a3, of the warp's 16 rows, in
            // `af[4 ks]` on.
            for ks in 0..2 {
                for half in 0..2 {
                    let (o, f) = (get + (288 * (2 * ks + half)) as u32, 4 * ks + 2 * half);
                    if TA == 0 {
                        ldmatrix.sync.aligned.m8n8.x2.shared.b16((af[f], af[f + 1]), [get_a + o]);
                    } else {
                        ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16((af[f], af[f + 1]), [get_a + o]);
                    }
                }
            }
            if TB == 1 {
                for ks in 0..2 {
                    // Of pieces of 16 columns `t`, b0 of its two tiles of 8, then b1, of two pieces at
                    // once, `t = 2 tp` by lanes 0 to 15 and `2 tp + 1` by 16 to 31.
                    for half in 0..2 {
                        for tp in 0..2 {
                            let p = getb + (1056 * (2 * ks + half) + 512 * tp) as u32;
                            let f = 8 * tp + half;
                            ldmatrix
                                .sync
                                .aligned
                                .m8n8
                                .x4
                                .shared
                                .b16((bf[f], bf[f + 2], bf[f + 4], bf[f + 6]), [get_b + p]);
                        }
                    }
                    // Tile nj of 8 columns, `4 (nj / 2) + 2 (nj % 2)`: b0 and b1 of `bf`.
                    for nj in 0..8 {
                        let (k, a) = (4 * nj, 4 * ks);
                        let f = 4 * (nj / 2) + 2 * (nj % 2);
                        mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                            (acc[k], acc[k + 1], acc[k + 2], acc[k + 3]),
                            (af[a], af[a + 1], af[a + 2], af[a + 3]),
                            (bf[f], bf[f + 1]),
                            (acc[k], acc[k + 1], acc[k + 2], acc[k + 3]),
                        );
                    }
                }
            } else {
                // Tile nj of 8 columns: its 32 rows of k, b0 and b1 of both steps, in one load, the
                // run of k `m` by lanes `8 m` to `8 m + 7`.
                for nj in 0..8 {
                    let (k, f, p) = (4 * nj, 4 * (nj % 4), getb + (576 * nj) as u32);
                    ldmatrix
                        .sync
                        .aligned
                        .m8n8
                        .x4
                        .trans
                        .shared
                        .b16((bf[f], bf[f + 1], bf[f + 2], bf[f + 3]), [get_b + p]);
                    for ks in 0..2 {
                        let (a, b) = (4 * ks, f + 2 * ks);
                        mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                            (acc[k], acc[k + 1], acc[k + 2], acc[k + 3]),
                            (af[a], af[a + 1], af[a + 2], af[a + 3]),
                            (bf[b], bf[b + 1]),
                            (acc[k], acc[k + 1], acc[k + 2], acc[k + 3]),
                        );
                    }
                }
            }
            label(multiplied);
            cp.r#async.commit_group();
            add.u32(rr, rr, 4);
        }
        bra(each_triple);
        label(done);
        // Of row `g + 8 h` of the warp's 16, the thread has columns `8 j + 2 c` and the next, `j` of
        // 0 to 7, in `acc[4 j + 2 h]` and `acc[4 j + 2 h + 1]`.
        let (col, x0, x1): (u32, f32, f32);
        let t: [f32; 32];
        // The four threads of a row trade their values, so that thread `c` has columns `16 c`
        // to `16 c + 15`, in `t[16 h + p]`: in round `r` it takes from thread `(c + r) mod 4`,
        // which gives it its columns `8 (2 c + i) + 2 ((c + r) mod 4)` and the next, `i` of 0
        // and 1. Each pick of a register by `c` is a chain of `selp`, as of `is[k]`, `c = k`.
        let is: [pred; 4];
        for k in 0..4 {
            setp.eq.u32(is[k], c, k as u32);
        }
        let from: [u32; 4];
        for r in 0..4 {
            add.u32(e, c, r as u32);
            and.b32(e, e, 3);
            mad.lo.u32(from[r], g, 4, e);
        }
        let (sent, got): (f32, [f32; 16]);
        for h in 0..2 {
            for r in 0..4 {
                for i in 0..2 {
                    for s in 0..2 {
                        // To thread `m = (c − r) mod 4` its run `2 m + i`: `m = k` where `c = (k + r) mod 4`.
                        mov.f32(sent, acc[4 * i + 2 * h + s]);
                        for k in 1..4 {
                            selp.f32(sent, acc[4 * (2 * k + i) + 2 * h + s], sent, is[(k + r) % 4]);
                        }
                        shfl.sync.idx.b32(got[4 * r + 2 * i + s], sent, from[r], 31, 0xffffffff);
                    }
                }
            }
            // Column `16 c + 8 i + 2 q + s` came in round `r = (q − c) mod 4`: `c = (q − r) mod 4`.
            for i in 0..2 {
                for q in 0..4 {
                    for s in 0..2 {
                        let p = 16 * h + 8 * i + 2 * q + s;
                        mov.f32(t[p], got[2 * i + s]);
                        for r in 1..4 {
                            selp.f32(t[p], got[4 * r + 2 * i + s], t[p], is[(q + 4 - r) % 4]);
                        }
                    }
                }
            }
        }
        setp.ge.u32(past, c, 4);
        if past {
            bra(stored);
        }
        setp.ge.u32(past, g, 8);
        if past {
            bra(stored);
        }
        setp.ge.u32(past, w, W as u32);
        if past {
            bra(stored);
        }
        // Of `OUT = 5`, the block's layer and split, below `layers · splits`, and its C's first value.
        let z: u32;
        mov.u32(z, ctaid.z);
        mul.lo.u32(e, layers, splits);
        setp.ge.u32(past, z, e);
        if past {
            bra(stored);
        }
        let zstep: u32;
        shl.b32(zstep, cstride4, 2);
        // Rows `rm` and `rm + 32 nctaid.y`: a loop, whose round writes the first 16 and moves the
        // others down, so that kernite sees each thread's rows a grid apart.
        let (nr, word): (u32, u32);
        let (y0, y1, s0, s1): (f32, f32, f32, f32);
        let (old, bits): (u32, u32);
        let packed: [bf16x2; 8];
        let ol: [u32; 8];
        // The thread's first column, of 16, and its first word.
        shl.b32(col, bx, 6);
        mad.lo.u32(col, c, 16, col);
        mov.u32(row, rm);
        mov.u32(nr, 0);
        label(each_row);
        setp.ge.u32(past, nr, 2);
        if past {
            bra(stored);
        }
        setp.ge.u32(past, row, rows);
        if past {
            bra(stored);
        }
        // Rows of `8 cols8` values, so that kernite sees each 16 bytes from where the row starts.
        add.u32(e, col, 16);
        shl.b32(word, cols8, 3);
        setp.gt.u32(past, e, word);
        if past {
            bra(stored);
        }
        if OUT == 2 || OUT == 5 {
            mul.lo.u32(e, row, cols8);
            shl.b32(e, e, 3);
            add.u32(e, e, col);
            if OUT == 5 {
                // The thread's 16 values within its layer's or split's `zstep`.
                add.u32(word, e, 16);
                setp.gt.u32(past, word, zstep);
                if past {
                    bra(stored);
                }
                mad.lo.u32(e, z, zstep, e);
            }
            mad.wide.u32(at, e, 4, cf);
            for v in 0..4 {
                let o = (16 * v) as i64;
                st.global.v4.f32([at + o], (t[4 * v], t[4 * v + 1], t[4 * v + 2], t[4 * v + 3]));
            }
        } else {
            mul.lo.u32(word, row, cols8);
            shl.b32(word, word, 2);
            shl.b32(e, bx, 5);
            mad.lo.u32(e, c, 8, e);
            add.u32(word, word, e);
            mad.wide.u32(at, word, 4, cb);
            if OUT == 1 {
                ld.global.v4.b32((ol[0], ol[1], ol[2], ol[3]), [at]);
                ld.global.v4.b32((ol[4], ol[5], ol[6], ol[7]), [at + 16]);
            }
            if OUT == 4 || OUT == 7 {
                mad.wide.u32(at, word, 4, aux);
                ld.global.nc.v4.b32((ol[0], ol[1], ol[2], ol[3]), [at]);
                ld.global.nc.v4.b32((ol[4], ol[5], ol[6], ol[7]), [at + 16]);
            }
            for v in 0..8 {
                mov.f32(x0, t[2 * v]);
                mov.f32(x1, t[2 * v + 1]);
                if OUT == 1 {
                    shl.b32(bits, ol[v], 16);
                    mov.b32(y0, bits);
                    and.b32(bits, ol[v], 0xffff0000);
                    mov.b32(y1, bits);
                    add.rn.f32(x0, x0, y0);
                    add.rn.f32(x1, x1, y1);
                }
                cvt.rn.bf16x2.f32(packed[v], x1, x0);
                if OUT == 4 || OUT == 7 {
                    // `d` as BF16, times the slope at `u` of `aux`.
                    mov.b32(old, packed[v]);
                    shl.b32(bits, old, 16);
                    mov.b32(x0, bits);
                    and.b32(bits, old, 0xffff0000);
                    mov.b32(x1, bits);
                    shl.b32(bits, ol[v], 16);
                    mov.b32(y0, bits);
                    and.b32(bits, ol[v], 0xffff0000);
                    mov.b32(y1, bits);
                    if OUT == 4 {
                        silu_slope(s0, y0);
                        silu_slope(s1, y1);
                    } else {
                        bounded_silu_slope(s0, y0);
                        bounded_silu_slope(s1, y1);
                    }
                    mul.rn.f32(x0, x0, s0);
                    mul.rn.f32(x1, x1, s1);
                    cvt.rn.bf16x2.f32(packed[v], x1, x0);
                }
            }
            mad.wide.u32(at, word, 4, cb);
            st.global.v4.b32([at], (packed[0], packed[1], packed[2], packed[3]));
            st.global.v4.b32([at + 16], (packed[4], packed[5], packed[6], packed[7]));
            if OUT == 3 || OUT == 6 {
                // `silu` of `u`, or the bounded one, as BF16, as the next kernel would read it.
                for v in 0..8 {
                    mov.b32(old, packed[v]);
                    shl.b32(bits, old, 16);
                    mov.b32(x0, bits);
                    and.b32(bits, old, 0xffff0000);
                    mov.b32(x1, bits);
                    if OUT == 3 {
                        silu(s0, x0);
                        silu(s1, x1);
                    } else {
                        bounded_silu(s0, x0);
                        bounded_silu(s1, x1);
                    }
                    cvt.rn.bf16x2.f32(packed[v], s1, s0);
                }
                mad.wide.u32(at, word, 4, cs);
                st.global.v4.b32([at], (packed[0], packed[1], packed[2], packed[3]));
                st.global.v4.b32([at + 16], (packed[4], packed[5], packed[6], packed[7]));
            }
        }
        for i in 0..16 {
            mov.f32(t[i], t[i + 16]);
        }
        add.u32(row, row, sm);
        add.u32(nr, nr, 1);
        bra(each_row);
        label(stored);
    }

    /// `s = x σ(x)`, of `σ(x) = 1 / (1 + 2^(-x log₂ e))`, the power and the reciprocal those of the
    /// special function units, each within 2 ULP: far below the BF16 that `s` is rounded to.
    fn silu(s: f32, x: f32) {
        let z: f32;
        mul.rn.f32(z, x, -1.4426950408889634);
        ex2.approx.ftz.f32(z, z);
        add.rn.f32(z, z, 1.0);
        rcp.approx.ftz.f32(z, z);
        mul.rn.f32(s, x, z);
    }

    /// `d silu / dx = σ(x) (1 + x (1 − σ(x)))`, into `s`, `σ` as [`silu`] has it.
    fn silu_slope(s: f32, x: f32) {
        let (z, one_minus): (f32, f32);
        mul.rn.f32(z, x, -1.4426950408889634);
        ex2.approx.ftz.f32(z, z);
        add.rn.f32(z, z, 1.0);
        rcp.approx.ftz.f32(z, z);
        mov.f32(one_minus, 1.0);
        sub.rn.f32(one_minus, one_minus, z);
        fma.rn.f32(one_minus, x, one_minus, 1.0);
        mul.rn.f32(s, z, one_minus);
    }

    /// Capri-Milli v3's bounded SiLU, `s = c tanh(x / c) σ(x)` of `c = 6`, near 0 SiLU and never
    /// past `c`: `σ` as [`silu`] has it, and `tanh` that of the special function units, within
    /// about `2^-11` of it relative, a quarter of the BF16 that `s` is rounded to.
    fn bounded_silu(s: f32, x: f32) {
        let (z, t): (f32, f32);
        mul.rn.f32(z, x, -1.4426950408889634);
        ex2.approx.ftz.f32(z, z);
        add.rn.f32(z, z, 1.0);
        rcp.approx.ftz.f32(z, z);
        mul.rn.f32(t, x, 0.16666666666666666);
        tanh.approx.f32(t, t);
        mul.rn.f32(t, t, 6.0);
        mul.rn.f32(s, t, z);
    }

    /// The slope of [`bounded_silu`], `σ(x) ((1 − t)(1 + t) + c t (1 − σ(x)))` of `t = tanh(x / c)`,
    /// into `s`, `σ` and `tanh` as it has them.
    fn bounded_silu_slope(s: f32, x: f32) {
        let (z, t, below, above, bend): (f32, f32, f32, f32, f32);
        mul.rn.f32(z, x, -1.4426950408889634);
        ex2.approx.ftz.f32(z, z);
        add.rn.f32(z, z, 1.0);
        rcp.approx.ftz.f32(z, z);
        mul.rn.f32(t, x, 0.16666666666666666);
        tanh.approx.f32(t, t);
        mov.f32(below, 1.0);
        sub.rn.f32(below, below, t);
        add.rn.f32(above, t, 1.0);
        mul.rn.f32(below, below, above);
        mov.f32(bend, 1.0);
        sub.rn.f32(bend, bend, z);
        mul.rn.f32(bend, bend, t);
        fma.rn.f32(bend, bend, 6.0, below);
        mul.rn.f32(s, z, bend);
    }
}

/// `x` rounded to BF16, to nearest and ties to even, as `cvt.rn.bf16x2.f32` does it.
pub fn bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    if x.is_nan() {
        return ((bits >> 16) | 0x40) as u16;
    }
    let lsb = (bits >> 16) & 1;
    ((bits + 0x7fff + lsb) >> 16) as u16
}

/// The value of BF16 `h`.
pub fn value(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

/// `x` in BF16, two values a word, the first in the low half; a last value alone has 0 beside it.
pub fn pack(x: &[f32]) -> Vec<u32> {
    x.chunks(2).map(|p| u32::from(bf16(p[0])) | u32::from(bf16(*p.get(1).unwrap_or(&0.0))) << 16).collect()
}

/// The values of words of two BF16 values, the first in the low half.
#[cfg(test)]
pub fn unpack(words: &[u32]) -> Vec<f32> {
    words.iter().flat_map(|&w| [value(w as u16), value((w >> 16) as u16)]).collect()
}

#[cfg(test)]
mod tests;
