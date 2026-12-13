//! Causal attention of the BF16 recipe of `capri_milli_v2.cu` over windows of `T` positions, 4
//! heads of 32 channels in a row of 128, each kernel one that kernite proves safe. The rows of a
//! batch of `W` windows go by position: position `t` of window `w` is row `t W + w`, so that the
//! `T` rows a thread writes are a whole grid apart; each kernel has an instance of `T = 3`, the
//! window `a, b, c`, and of `T = 6`. A head is 16 lanes, lane `x` its channels `2 x` and `2 x + 1`,
//! word `x` of the head; LeRoPE turns channel `c` with `c ± 16`, of lane `x ± 8`, by band
//! `c mod 16`. As in the CUDA program, `Q'` and `K'`, the scores `S`, the weights `P`, the output
//! and, backward, `dP`, `dS`, `dQ`, `dK` and `dV` are rounded to BF16, and every sum, norm,
//! exponential and quotient is in FP32. The angle tables `cosv`, `sinv` and `theta` hold band `b`
//! of position `t` at `16 t + b`, as `angles` of `rows` writes them.

#[kernite_macros::kernels]
pub mod kernels {
    /// The attention of each head of `W = 4 nctaid.x` windows: of `qkv`, rows of 384 BF16 values,
    /// `Q`, `K` and `V`, each 128, it writes into `a` the output of each head, `P V`, with `P` the
    /// causal softmax of `S = Q' K'ᵀ`. `Q'` and `K'` are a head's `Q` and `K` over their RMS
    /// (`√(mean + eps)`), turned by LeRoPE at their position `t`, and `Q'` is times
    /// `gain[head] · smt[t]`, SSMax's factor. A block is `[16][4][4]`: lane `tid.x` of head `tid.y`
    /// of window `4 ctaid.x + tid.z`.
    #[instances(3, 6)]
    pub extern "ptx-kernel" fn attend<const T: usize>(
        qkv: *const u32,
        cosv: *const f32,
        sinv: *const f32,
        smt: *const f32,
        gain: *const f32,
        a: *mut u32,
        eps: f32,
    ) {
        let (x, y, z, e, w, big, m, nr): (u32, u32, u32, u32, u32, u32, u32, u32);
        let (past, second): (pred, pred);
        let at: u64;
        let (wq, wk, wv): (u32, u32, u32);
        let (q, k, v, cs, sn): ([f32; 2 * T], [f32; 2 * T], [f32; 2 * T], [f32; 2 * T], [f32; 2 * T]);
        let sm: [f32; T];
        let (gh, sig, scale, o0, o1): (f32, f32, f32, f32, f32);
        let (qs, kr): ([f32; 2 * T], [f32; 2 * T]);
        let (rq, rk): ([f32; T], [f32; T]);
        let (sc, p): ([f32; T * T], [f32; T * T]);
        let (top, total): (f32, f32);
        let pk: bf16x2;
        let word: [u32; T];
        mov.u32(x, tid.x);
        mov.u32(y, tid.y);
        mov.u32(z, tid.z);
        mov.u32(e, ctaid.x);
        mad.lo.u32(w, e, 4, z);
        mov.u32(big, nctaid.x);
        shl.b32(big, big, 2);
        and.b32(m, x, 7);
        setp.ge.u32(second, x, 8);
        selp.f32(sig, 1.0, -1.0, second);
        for i in 0..2 * T {
            mov.f32(q[i], 0.0);
            mov.f32(k[i], 0.0);
            mov.f32(v[i], 0.0);
            mov.f32(cs[i], 0.0);
            mov.f32(sn[i], 0.0);
        }
        mov.f32(gh, 0.0);
        for t in 0..T {
            mov.f32(sm[t], 0.0);
        }
        setp.ge.u32(past, x, 16);
        if past {
            bra(loaded);
        }
        setp.ge.u32(past, y, 4);
        if past {
            bra(loaded);
        }
        setp.ge.u32(past, z, 4);
        if past {
            bra(loaded);
        }
        setp.ge.u32(past, m, 8);
        if past {
            bra(loaded);
        }
        mad.wide.u32(at, y, 4, gain);
        ld.global.nc.f32(gh, [at]);
        ld.global.nc.f32(sm[0], [smt]);
        for t in 1..T {
            let o = (4 * t) as i64;
            ld.global.nc.f32(sm[t], [smt + o]);
        }
        let row: u32;
        mov.u32(row, w);
        for t in 0..T {
            if t > 0 {
                add.u32(row, row, big);
            }
            mul.lo.u32(e, row, 192);
            mad.lo.u32(e, y, 16, e);
            add.u32(e, e, x);
            mad.wide.u32(at, e, 4, qkv);
            ld.global.nc.u32(wq, [at]);
            ld.global.nc.u32(wk, [at + 256]);
            ld.global.nc.u32(wv, [at + 512]);
            unpack(q[2 * t], q[2 * t + 1], wq);
            unpack(k[2 * t], k[2 * t + 1], wk);
            unpack(v[2 * t], v[2 * t + 1], wv);
            mad.lo.u32(e, m, 2, (16 * t) as u32);
            mad.wide.u32(at, e, 4, cosv);
            ld.global.nc.v2.f32((cs[2 * t], cs[2 * t + 1]), [at]);
            mad.wide.u32(at, e, 4, sinv);
            ld.global.nc.v2.f32((sn[2 * t], sn[2 * t + 1]), [at]);
        }
        label(loaded);
        for t in 0..T {
            mul.rn.f32(scale, gh, sm[t]);
            prepare(qs[2 * t], qs[2 * t + 1], kr[2 * t], kr[2 * t + 1], rq[t], rk[t], q[2 * t], q[2 * t + 1],
                    k[2 * t], k[2 * t + 1], cs[2 * t], cs[2 * t + 1], sn[2 * t], sn[2 * t + 1], sig, scale, eps);
        }
        // The causal weights p[T t + u] of query t over keys u ≤ t, each rounded to BF16; the
        // first query's one key weighs 1.
        for t in 1..T {
            for u in 0..t + 1 {
                dot(sc[T * t + u], qs[2 * t], qs[2 * t + 1], kr[2 * u], kr[2 * u + 1]);
                round1(sc[T * t + u]);
            }
            max.f32(top, sc[T * t], sc[T * t + 1]);
            for u in 2..t + 1 {
                max.f32(top, top, sc[T * t + u]);
            }
            for u in 0..t + 1 {
                exp_below(p[T * t + u], sc[T * t + u], top);
            }
            add.rn.f32(total, p[T * t], p[T * t + 1]);
            for u in 2..t + 1 {
                add.rn.f32(total, total, p[T * t + u]);
            }
            for u in 0..t + 1 {
                div.rn.f32(p[T * t + u], p[T * t + u], total);
                round1(p[T * t + u]);
            }
        }
        mov.f32(p[0], 1.0);
        for t in 0..T {
            mul.rn.f32(o0, p[T * t], v[0]);
            mul.rn.f32(o1, p[T * t], v[1]);
            for u in 1..t + 1 {
                fma.rn.f32(o0, p[T * t + u], v[2 * u], o0);
                fma.rn.f32(o1, p[T * t + u], v[2 * u + 1], o1);
            }
            cvt.rn.bf16x2.f32(pk, o1, o0);
            mov.b32(word[t], pk);
        }
        // Position t's word at `64 (t W + w) + 16 head + x`: a loop whose round writes the first
        // and moves the others down, each a grid of the blocks along x past the one before.
        setp.ge.u32(past, x, 16);
        if past {
            bra(done);
        }
        setp.ge.u32(past, y, 4);
        if past {
            bra(done);
        }
        setp.ge.u32(past, z, 4);
        if past {
            bra(done);
        }
        shl.b32(e, w, 6);
        mad.lo.u32(e, y, 16, e);
        add.u32(e, e, x);
        shl.b32(big, big, 6);
        mov.u32(nr, 0);
        label(each);
        setp.ge.u32(past, nr, T as u32);
        if past {
            bra(done);
        }
        mad.wide.u32(at, e, 4, a);
        st.global.b32([at], word[0]);
        for t in 0..T - 1 {
            mov.b32(word[t], word[t + 1]);
        }
        add.u32(e, e, big);
        add.u32(nr, nr, 1);
        bra(each);
        label(done);
    }

    /// The backward of `attend`, of `da`, the gradient of its output `a`: into `dqkv` the
    /// gradients of `Q`, `K` and `V`, through the norms, LeRoPE and SSMax, and added to `doffset`
    /// and `dgain` those of LeRoPE's offsets, by `theta`, and of the heads' gains. It recomputes
    /// `S` and `P` as `attend` does. A block is `[16][4][4]`, as of `attend`: lane `tid.x` of head
    /// `tid.y` of window `4 ctaid.x + tid.z` of `W = 4 nctaid.x`, writing the lane's channels of
    /// `Q`, `K` and `V`; the block sums its offsets' and gains' gradients in shared memory first.
    #[instances(3, 6)]
    pub extern "ptx-kernel" fn attend_back<const T: usize>(
        qkv: *const u32,
        a: *const u32,
        da: *const u32,
        cosv: *const f32,
        sinv: *const f32,
        theta: *const f32,
        smt: *const f32,
        gain: *const f32,
        dqkv: *mut u32,
        doffset: *mut f32,
        dgain: *mut f32,
        eps: f32,
    ) {
        let sums: shared<[f32; 32], 16>;
        let stage: shared<[u32; 768 * T], 16>;
        let (x, y, z, e, w, big, m, nr, base): (u32, u32, u32, u32, u32, u32, u32, u32, u32);
        let sb: u32;
        let (past, second): (pred, pred);
        let at: u64;
        let (wq, wk, wv, wo, wd): (u32, u32, u32, u32, u32);
        let (q, k, v, o, d): ([f32; 2 * T], [f32; 2 * T], [f32; 2 * T], [f32; 2 * T], [f32; 2 * T]);
        let (cs, sn, th): ([f32; 2 * T], [f32; 2 * T], [f32; 2 * T]);
        let sm: [f32; T];
        let (gh, sig, scale, s, delta): (f32, f32, f32, f32, f32);
        let (qs, kr): ([f32; 2 * T], [f32; 2 * T]);
        let (rq, rk): ([f32; T], [f32; T]);
        let (sc, p, ds): ([f32; T * T], [f32; T * T], [f32; T * T]);
        let (dq, dk, dv): ([f32; 2 * T], [f32; 2 * T], [f32; 2 * T]);
        let (top, total): (f32, f32);
        let pk: bf16x2;
        // The words of Q, K and V of the `T` positions, Q's first.
        let word: [u32; 3 * T];
        mov.u32(x, tid.x);
        mov.u32(y, tid.y);
        mov.u32(z, tid.z);
        mov.u32(e, ctaid.x);
        mad.lo.u32(w, e, 4, z);
        mov.u32(big, nctaid.x);
        shl.b32(big, big, 2);
        and.b32(m, x, 7);
        setp.ge.u32(second, x, 8);
        selp.f32(sig, 1.0, -1.0, second);
        mov.u32(sb, stage);
        mov.u32(base, sums);
        // The block's sums, of bands 0 to 15 and then of heads 0 to 3, start at 0.
        setp.gt.u32(past, z, 0);
        if past {
            bra(zeroed);
        }
        setp.ge.u32(past, y, 2);
        if past {
            bra(zeroed);
        }
        setp.ge.u32(past, x, 16);
        if past {
            bra(zeroed);
        }
        mad.lo.u32(e, y, 16, x);
        mad.lo.u32(e, e, 4, base);
        st.shared.f32([e], 0.0);
        label(zeroed);
        bar.sync(0);
        for i in 0..2 * T {
            mov.f32(q[i], 0.0);
            mov.f32(k[i], 0.0);
            mov.f32(v[i], 0.0);
            mov.f32(o[i], 0.0);
            mov.f32(d[i], 0.0);
            mov.f32(cs[i], 0.0);
            mov.f32(sn[i], 0.0);
            mov.f32(th[i], 0.0);
        }
        mov.f32(gh, 0.0);
        for t in 0..T {
            mov.f32(sm[t], 0.0);
        }
        setp.ge.u32(past, x, 16);
        if past {
            bra(loaded);
        }
        setp.ge.u32(past, y, 4);
        if past {
            bra(loaded);
        }
        setp.ge.u32(past, z, 4);
        if past {
            bra(loaded);
        }
        setp.ge.u32(past, m, 8);
        if past {
            bra(loaded);
        }
        mad.wide.u32(at, y, 4, gain);
        ld.global.nc.f32(gh, [at]);
        ld.global.nc.f32(sm[0], [smt]);
        for t in 1..T {
            let o = (4 * t) as i64;
            ld.global.nc.f32(sm[t], [smt + o]);
        }
        let row: u32;
        mov.u32(row, w);
        for t in 0..T {
            if t > 0 {
                add.u32(row, row, big);
            }
            mul.lo.u32(e, row, 192);
            mad.lo.u32(e, y, 16, e);
            add.u32(e, e, x);
            mad.wide.u32(at, e, 4, qkv);
            ld.global.nc.u32(wq, [at]);
            ld.global.nc.u32(wk, [at + 256]);
            ld.global.nc.u32(wv, [at + 512]);
            shl.b32(e, row, 6);
            mad.lo.u32(e, y, 16, e);
            add.u32(e, e, x);
            mad.wide.u32(at, e, 4, a);
            ld.global.nc.u32(wo, [at]);
            mad.wide.u32(at, e, 4, da);
            ld.global.nc.u32(wd, [at]);
            unpack(q[2 * t], q[2 * t + 1], wq);
            unpack(k[2 * t], k[2 * t + 1], wk);
            unpack(v[2 * t], v[2 * t + 1], wv);
            unpack(o[2 * t], o[2 * t + 1], wo);
            unpack(d[2 * t], d[2 * t + 1], wd);
            mad.lo.u32(e, m, 2, (16 * t) as u32);
            mad.wide.u32(at, e, 4, cosv);
            ld.global.nc.v2.f32((cs[2 * t], cs[2 * t + 1]), [at]);
            mad.wide.u32(at, e, 4, sinv);
            ld.global.nc.v2.f32((sn[2 * t], sn[2 * t + 1]), [at]);
            mad.wide.u32(at, e, 4, theta);
            ld.global.nc.v2.f32((th[2 * t], th[2 * t + 1]), [at]);
        }
        label(loaded);
        for t in 0..T {
            mul.rn.f32(scale, gh, sm[t]);
            prepare(qs[2 * t], qs[2 * t + 1], kr[2 * t], kr[2 * t + 1], rq[t], rk[t], q[2 * t], q[2 * t + 1],
                    k[2 * t], k[2 * t + 1], cs[2 * t], cs[2 * t + 1], sn[2 * t], sn[2 * t + 1], sig, scale, eps);
        }
        // P as `attend` makes it.
        for t in 1..T {
            for u in 0..t + 1 {
                dot(sc[T * t + u], qs[2 * t], qs[2 * t + 1], kr[2 * u], kr[2 * u + 1]);
                round1(sc[T * t + u]);
            }
            max.f32(top, sc[T * t], sc[T * t + 1]);
            for u in 2..t + 1 {
                max.f32(top, top, sc[T * t + u]);
            }
            for u in 0..t + 1 {
                exp_below(p[T * t + u], sc[T * t + u], top);
            }
            add.rn.f32(total, p[T * t], p[T * t + 1]);
            for u in 2..t + 1 {
                add.rn.f32(total, total, p[T * t + u]);
            }
            for u in 0..t + 1 {
                div.rn.f32(p[T * t + u], p[T * t + u], total);
                round1(p[T * t + u]);
            }
        }
        mov.f32(p[0], 1.0);
        // dS = P (dP − dO · O), of dP = dO Vᵀ, each rounded to BF16.
        for t in 0..T {
            dot(delta, d[2 * t], d[2 * t + 1], o[2 * t], o[2 * t + 1]);
            for u in 0..t + 1 {
                dot(s, d[2 * t], d[2 * t + 1], v[2 * u], v[2 * u + 1]);
                round1(s);
                sub.rn.f32(s, s, delta);
                mul.rn.f32(ds[T * t + u], p[T * t + u], s);
                round1(ds[T * t + u]);
            }
        }
        // dQ = dS K', dK = dSᵀ Q' and dV = Pᵀ dO, each rounded to BF16.
        for t in 0..T {
            for c in 0..2 {
                mul.rn.f32(dq[2 * t + c], ds[T * t], kr[c]);
                for u in 1..t + 1 {
                    fma.rn.f32(dq[2 * t + c], ds[T * t + u], kr[2 * u + c], dq[2 * t + c]);
                }
                mul.rn.f32(dk[2 * t + c], ds[T * t + t], qs[2 * t + c]);
                mul.rn.f32(dv[2 * t + c], p[T * t + t], d[2 * t + c]);
                for u in t + 1..T {
                    fma.rn.f32(dk[2 * t + c], ds[T * u + t], qs[2 * u + c], dk[2 * t + c]);
                    fma.rn.f32(dv[2 * t + c], p[T * u + t], d[2 * u + c], dv[2 * t + c]);
                }
            }
            round2(dq[2 * t], dq[2 * t + 1]);
            round2(dk[2 * t], dk[2 * t + 1]);
            round2(dv[2 * t], dv[2 * t + 1]);
            cvt.rn.bf16x2.f32(pk, dv[2 * t + 1], dv[2 * t]);
            mov.b32(word[2 * T + t], pk);
        }
        // Through the norm, LeRoPE and SSMax of Q (`part` 0), then of K: with `n` the normed
        // channel, `n'` and the gradient's `h'` of the one it turns with, of lane `x ± 8`,
        // `y = n cos + sig n' sin` and `y' = n' cos − sig n sin` the turned two, the gradient of
        // `n` is `h cos − sig h' sin`, of `h = g scale`; of the angle, `sig h y'` of each channel,
        // summed in `acc` of Q's and in `acc` of K's apart.
        let (n, g, hh, dn): ([f32; 2], [f32; 2], [f32; 2], [f32; 2]);
        let (np, hp, yv, yp): ([f32; 2], [f32; 2], [f32; 2], [f32; 2]);
        let acc: [f32; 4];
        let (r, dg, part, t0): (f32, f32, f32, f32);
        for i in 0..4 {
            mov.f32(acc[i], 0.0);
        }
        mov.f32(dg, 0.0);
        for qk in 0..2 {
            for t in 0..T {
                if qk == 0 {
                    mov.f32(r, rq[t]);
                    mul.rn.f32(scale, gh, sm[t]);
                } else {
                    mov.f32(r, rk[t]);
                    mov.f32(scale, 1.0);
                }
                for c in 0..2 {
                    if qk == 0 {
                        mul.rn.f32(n[c], q[2 * t + c], r);
                        mov.f32(g[c], dq[2 * t + c]);
                    } else {
                        mul.rn.f32(n[c], k[2 * t + c], r);
                        mov.f32(g[c], dk[2 * t + c]);
                    }
                    mul.rn.f32(hh[c], g[c], scale);
                    shfl.sync.bfly.b32(np[c], n[c], 8, 31, 0xffffffff);
                    shfl.sync.bfly.b32(hp[c], hh[c], 8, 31, 0xffffffff);
                }
                for c in 0..2 {
                    mul.rn.f32(t0, np[c], sn[2 * t + c]);
                    mul.rn.f32(t0, t0, sig);
                    fma.rn.f32(yv[c], n[c], cs[2 * t + c], t0);
                    mul.rn.f32(t0, n[c], sn[2 * t + c]);
                    mul.rn.f32(t0, t0, sig);
                    neg.f32(t0, t0);
                    fma.rn.f32(yp[c], np[c], cs[2 * t + c], t0);
                    mul.rn.f32(t0, hp[c], sn[2 * t + c]);
                    mul.rn.f32(t0, t0, sig);
                    neg.f32(t0, t0);
                    fma.rn.f32(dn[c], hh[c], cs[2 * t + c], t0);
                    mul.rn.f32(t0, hh[c], yp[c]);
                    mul.rn.f32(t0, t0, sig);
                    fma.rn.f32(acc[2 * qk + c], t0, th[2 * t + c], acc[2 * qk + c]);
                }
                if qk == 0 {
                    dot(part, g[0], g[1], yv[0], yv[1]);
                    fma.rn.f32(dg, part, sm[t], dg);
                }
                dot(part, dn[0], dn[1], n[0], n[1]);
                mul.rn.f32(part, part, 0.03125);
                for c in 0..2 {
                    mul.rn.f32(t0, n[c], part);
                    sub.rn.f32(t0, dn[c], t0);
                    mul.rn.f32(g[c], t0, r);
                }
                cvt.rn.bf16x2.f32(pk, g[1], g[0]);
                mov.b32(word[T * qk + t], pk);
            }
        }
        // The angles' gradients of lanes x and x + 8, of one band, summed into the block's sums,
        // Q's and then K's; the gains' by the first lane of each head. The words of each position
        // go to `stage` as the block's four windows have them in `dqkv`, of rows of 192 words:
        // window `z`, then Q, K and V, then head `y`, then lane `x`.
        for i in 0..4 {
            shfl.sync.bfly.b32(t0, acc[i], 8, 31, 0xffffffff);
            add.rn.f32(acc[i], acc[i], t0);
        }
        setp.ge.u32(past, z, 4);
        if past {
            bra(summed);
        }
        setp.ge.u32(past, y, 4);
        if past {
            bra(summed);
        }
        setp.ge.u32(past, x, 16);
        if past {
            bra(summed);
        }
        mul.lo.u32(e, z, 192);
        mad.lo.u32(e, y, 16, e);
        add.u32(e, e, x);
        mad.lo.u32(e, e, 4, sb);
        for t in 0..T {
            for part in 0..3 {
                let o = (4 * (768 * t + 64 * part)) as u32;
                st.shared.b32([e + o], word[T * part + t]);
            }
        }
        setp.ge.u32(past, x, 8);
        if past {
            bra(banded);
        }
        mad.lo.u32(e, x, 8, base);
        red.shared.add.f32([e], acc[0]);
        red.shared.add.f32([e + 4], acc[1]);
        red.shared.add.f32([e], acc[2]);
        red.shared.add.f32([e + 4], acc[3]);
        label(banded);
        setp.gt.u32(past, x, 0);
        if past {
            bra(summed);
        }
        mad.lo.u32(e, y, 4, base);
        red.shared.add.f32([e + 64], dg);
        label(summed);
        bar.sync(0);
        // The block's sums into doffset, by threads (b, 0, 0), and dgain, by (j, 1, 0).
        setp.gt.u32(past, z, 0);
        if past {
            bra(reduced);
        }
        setp.ge.u32(past, y, 2);
        if past {
            bra(reduced);
        }
        setp.ge.u32(past, x, 16);
        if past {
            bra(reduced);
        }
        mad.lo.u32(e, y, 16, x);
        mad.lo.u32(e, e, 4, base);
        ld.shared.f32(s, [e]);
        setp.gt.u32(past, y, 0);
        if past {
            bra(gains);
        }
        mad.wide.u32(at, x, 4, doffset);
        red.global.add.f32([at], s);
        bra(reduced);
        label(gains);
        setp.ge.u32(past, x, 4);
        if past {
            bra(reduced);
        }
        mad.wide.u32(at, x, 4, dgain);
        red.global.add.f32([at], s);
        label(reduced);
        // Position t's 768 words of the block's windows at `192 (t W + 4 ctaid.x)` on, three a
        // thread, `3 i` on of thread `i = 64 z + 16 y + x`: a loop whose round writes position t's
        // and goes a grid of the blocks past it.
        setp.ge.u32(past, x, 16);
        if past {
            bra(done);
        }
        setp.ge.u32(past, y, 4);
        if past {
            bra(done);
        }
        setp.ge.u32(past, z, 4);
        if past {
            bra(done);
        }
        let (i, from): (u32, u32);
        let out: [u32; 3];
        shl.b32(i, z, 6);
        mad.lo.u32(i, y, 16, i);
        add.u32(i, i, x);
        mul.lo.u32(i, i, 3);
        mad.lo.u32(from, i, 4, sb);
        mov.u32(e, ctaid.x);
        mul.lo.u32(e, e, 768);
        add.u32(e, e, i);
        mul.lo.u32(big, big, 192);
        mov.u32(nr, 0);
        label(each);
        setp.ge.u32(past, nr, T as u32);
        if past {
            bra(done);
        }
        ld.shared.b32(out[0], [from]);
        ld.shared.b32(out[1], [from + 4]);
        ld.shared.b32(out[2], [from + 8]);
        mad.wide.u32(at, e, 4, dqkv);
        st.global.b32([at], out[0]);
        st.global.b32([at + 4], out[1]);
        st.global.b32([at + 8], out[2]);
        add.u32(from, from, 3072);
        add.u32(e, e, big);
        add.u32(nr, nr, 1);
        bra(each);
        label(done);
    }


    /// Of a position's `Q` and `K` channels, `q` and `k`: `rq` and `rk`, their inverse RMS over
    /// the head, and `qs` and `kr`, LeRoPE of `q rq` times `scale` and of `k rk`, by the cosines
    /// `c` and sines `s` of the lane's bands, each rounded to BF16.
    #[rustfmt::skip]
    fn prepare(qs0: f32, qs1: f32, kr0: f32, kr1: f32, rq: f32, rk: f32, q0: f32, q1: f32, k0: f32, k1: f32,
               c0: f32, c1: f32, s0: f32, s1: f32, sig: f32, scale: f32, eps: f32) {
        let (s, t0, t1): (f32, f32, f32);
        mul.rn.f32(s, q0, q0);
        fma.rn.f32(s, q1, q1, s);
        group_sum(s);
        inverse_rms(rq, s, eps);
        mul.rn.f32(t0, q0, rq);
        mul.rn.f32(t1, q1, rq);
        rope(qs0, qs1, t0, t1, c0, c1, s0, s1, sig);
        mul.rn.f32(qs0, qs0, scale);
        mul.rn.f32(qs1, qs1, scale);
        round2(qs0, qs1);
        mul.rn.f32(s, k0, k0);
        fma.rn.f32(s, k1, k1, s);
        group_sum(s);
        inverse_rms(rk, s, eps);
        mul.rn.f32(t0, k0, rk);
        mul.rn.f32(t1, k1, rk);
        rope(kr0, kr1, t0, t1, c0, c1, s0, s1, sig);
        round2(kr0, kr1);
    }

    /// `s = a · b` over a head, of the lane's channels `a0, a1` and `b0, b1`, in each lane.
    fn dot(s: f32, a0: f32, a1: f32, b0: f32, b1: f32) {
        mul.rn.f32(s, a0, b0);
        fma.rn.f32(s, a1, b1, s);
        group_sum(s);
    }

    /// The two BF16 values of word `w`, the first in its low half.
    fn unpack(lo: f32, hi: f32, w: u32) {
        let bits: u32;
        shl.b32(bits, w, 16);
        mov.b32(lo, bits);
        and.b32(bits, w, 0xffff0000);
        mov.b32(hi, bits);
    }

    /// `lo` and `hi` rounded to BF16, in FP32.
    fn round2(lo: f32, hi: f32) {
        let packed: bf16x2;
        let bits: u32;
        cvt.rn.bf16x2.f32(packed, hi, lo);
        mov.b32(bits, packed);
        unpack(lo, hi, bits);
    }

    /// `v` rounded to BF16, in FP32.
    fn round1(v: f32) {
        let zero: f32;
        mov.f32(zero, 0.0);
        round2(v, zero);
    }

    /// `s` summed over the 16 lanes of a head, in each.
    fn group_sum(s: f32) {
        let t: f32;
        for k in 0..4 {
            let o = (8 >> k) as u32;
            shfl.sync.bfly.b32(t, s, o, 31, 0xffffffff);
            add.rn.f32(s, s, t);
        }
    }

    /// `r = 1 / √(s / 32 + eps)`, of a sum `s` of a head's 32 squares.
    fn inverse_rms(r: f32, s: f32, eps: f32) {
        mul.rn.f32(r, s, 0.03125);
        add.rn.f32(r, r, eps);
        sqrt.rn.f32(r, r);
        rcp.rn.f32(r, r);
    }

    /// LeRoPE of the lane's two channels `a0` and `a1`, into `y0` and `y1`: `y = a cos + sig a'
    /// sin` of the other half's `a'`, from lane `x ± 8`, and `sig` −1 in the first half, 1 in
    /// the second.
    fn rope(y0: f32, y1: f32, a0: f32, a1: f32, c0: f32, c1: f32, s0: f32, s1: f32, sig: f32) {
        let (p0, p1, t): (f32, f32, f32);
        shfl.sync.bfly.b32(p0, a0, 8, 31, 0xffffffff);
        shfl.sync.bfly.b32(p1, a1, 8, 31, 0xffffffff);
        mul.rn.f32(t, p0, s0);
        mul.rn.f32(t, t, sig);
        fma.rn.f32(y0, a0, c0, t);
        mul.rn.f32(t, p1, s1);
        mul.rn.f32(t, t, sig);
        fma.rn.f32(y1, a1, c1, t);
    }

    /// `y = e^(z − top)`.
    fn exp_below(y: f32, z: f32, top: f32) {
        sub.rn.f32(y, z, top);
        mul.rn.f32(y, y, 1.4426950408889634);
        ex2.approx.f32(y, y);
    }
}

#[cfg(test)]
mod tests;
