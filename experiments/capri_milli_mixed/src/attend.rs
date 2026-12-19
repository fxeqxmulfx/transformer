//! Causal attention of the BF16 recipe of `capri_milli_v2.cu` over windows of `T` positions, in
//! heads of `D` channels, each kernel one that kernite proves safe. The rows of a batch of `W`
//! windows go by position: position `t` of window `w` is row `t W + w`, so that the `T` rows a
//! thread writes are a whole grid apart; each kernel has an instance of `T = 3`, the window
//! `a, b, c`, and of `T = 6`, each of heads of 16, 32 and 64 channels. A block is `Z` windows of
//! `width / 2` threads each, in one dimension: thread `j` of the block takes window
//! `Z ctaid.x + j / (width / 2)` and word `i = j mod (width / 2)` of each of its rows, channels
//! `2 i` and `2 i + 1`, of head `i / (D / 2)`, whose `D / 2` threads are lanes of one warp; a
//! block is whole warps, the threads past its windows' idle, as `launch` makes it. LeRoPE turns
//! channel `c` of a head with `c ± D / 2`, of the lane `D / 4` away, by
//! band `c mod (D / 2)`. As in the CUDA program, `Q'` and `K'`, the scores `S`, the weights `P`,
//! the output and, backward, `dP`, `dS`, `dQ`, `dK` and `dV` are rounded to BF16, and every sum,
//! norm, exponential and quotient is in FP32. The angle tables `cosv`, `sinv` and `theta` hold band
//! `b` of position `t` at `(D / 2) t + b`, as `angles` of `rows` writes them.

use kernite_cuda::Grid;

#[kernite_macros::kernels]
pub mod kernels {
    /// The attention of each head of `W = Z nctaid.x` windows: of `qkv`, rows of `3 width` BF16
    /// values, `Q`, `K` and `V`, each `width`, it writes into `a` the output of each head, `P V`,
    /// with `P` the causal softmax of `S = Q' K'ᵀ`. `Q'` and `K'` are a head's `Q` and `K` over
    /// their RMS (`√(mean + eps)`), turned by LeRoPE at their position `t`, and `Q'` is times
    /// `gain[head] · smt[t]`, SSMax's factor, of `heads` heads; `half` is `width / 2`, the words
    /// of a row of `a`, and `slots` the windows of a block.
    #[instances((3, 16), (3, 32), (3, 64), (6, 16), (6, 32), (6, 64))]
    pub extern "ptx-kernel" fn attend<const T: usize, const D: usize>(
        qkv: *const u32,
        cosv: *const f32,
        sinv: *const f32,
        smt: *const f32,
        gain: *const f32,
        a: *mut u32,
        heads: u32,
        half: u32,
        slots: u32,
        eps: f32,
    ) {
        let (thread, threads, word, slot, block, windows): (u32, u32, u32, u32, u32, u32);
        let (head, band, bit, stride, row, index, count, step): (u32, u32, u32, u32, u32, u32, u32, u32);
        let (past, second): (pred, pred);
        let address: u64;
        let (word_q, word_k, word_v): (u32, u32, u32);
        let (q, k, v, cs, sn): ([f32; 2 * T], [f32; 2 * T], [f32; 2 * T], [f32; 2 * T], [f32; 2 * T]);
        let sm: [f32; T];
        let (head_gain, sign, scale, out0, out1): (f32, f32, f32, f32, f32);
        let (qs, kr): ([f32; 2 * T], [f32; 2 * T]);
        let (rq, rk): ([f32; T], [f32; T]);
        let (sc, p): ([f32; T * T], [f32; T * T]);
        let (top, total): (f32, f32);
        let packed: bf16x2;
        let out: [u32; T];
        mov.u32(thread, tid.x);
        mul.lo.u32(threads, slots, half);
        div.u32(slot, thread, half);
        rem.u32(word, thread, half);
        mov.u32(block, ctaid.x);
        mov.u32(windows, nctaid.x);
        mul.lo.u32(windows, windows, slots);
        div.u32(head, word, (D / 2) as u32);
        and.b32(band, word, (D / 4 - 1) as u32);
        and.b32(bit, word, (D / 4) as u32);
        setp.ne.u32(second, bit, 0);
        selp.f32(sign, 1.0, -1.0, second);
        for i in 0..2 * T {
            mov.f32(q[i], 0.0);
            mov.f32(k[i], 0.0);
            mov.f32(v[i], 0.0);
            mov.f32(cs[i], 0.0);
            mov.f32(sn[i], 0.0);
        }
        mov.f32(head_gain, 0.0);
        for t in 0..T {
            mov.f32(sm[t], 0.0);
        }
        setp.ge.u32(past, word, half);
        if past {
            bra(loaded);
        }
        setp.ge.u32(past, slot, slots);
        if past {
            bra(loaded);
        }
        setp.ge.u32(past, head, heads);
        if past {
            bra(loaded);
        }
        setp.ge.u32(past, band, (D / 4) as u32);
        if past {
            bra(loaded);
        }
        mad.wide.u32(address, head, 4, gain);
        ld.global.nc.f32(head_gain, [address]);
        ld.global.nc.f32(sm[0], [smt]);
        for t in 1..T {
            let offset = (4 * t) as i64;
            ld.global.nc.f32(sm[t], [smt + offset]);
        }
        mul.lo.u32(stride, half, 3);
        mad.lo.u32(row, block, slots, slot);
        for t in 0..T {
            if t > 0 {
                add.u32(row, row, windows);
            }
            mad.lo.u32(index, row, stride, word);
            mad.wide.u32(address, index, 4, qkv);
            ld.global.nc.u32(word_q, [address]);
            add.u32(index, index, half);
            mad.wide.u32(address, index, 4, qkv);
            ld.global.nc.u32(word_k, [address]);
            add.u32(index, index, half);
            mad.wide.u32(address, index, 4, qkv);
            ld.global.nc.u32(word_v, [address]);
            unpack(q[2 * t], q[2 * t + 1], word_q);
            unpack(k[2 * t], k[2 * t + 1], word_k);
            unpack(v[2 * t], v[2 * t + 1], word_v);
            mad.lo.u32(index, band, 2, (D / 2 * t) as u32);
            mad.wide.u32(address, index, 4, cosv);
            ld.global.nc.v2.f32((cs[2 * t], cs[2 * t + 1]), [address]);
            mad.wide.u32(address, index, 4, sinv);
            ld.global.nc.v2.f32((sn[2 * t], sn[2 * t + 1]), [address]);
        }
        label(loaded);
        for t in 0..T {
            mul.rn.f32(scale, head_gain, sm[t]);
            prepare::<D>(
                qs[2 * t],
                qs[2 * t + 1],
                kr[2 * t],
                kr[2 * t + 1],
                rq[t],
                rk[t],
                q[2 * t],
                q[2 * t + 1],
                k[2 * t],
                k[2 * t + 1],
                cs[2 * t],
                cs[2 * t + 1],
                sn[2 * t],
                sn[2 * t + 1],
                sign,
                scale,
                eps,
            );
        }
        // The causal weights p[T t + u] of query t over keys u ≤ t, each rounded to BF16; the
        // first query's one key weighs 1.
        for t in 1..T {
            for u in 0..t + 1 {
                dot::<D>(sc[T * t + u], qs[2 * t], qs[2 * t + 1], kr[2 * u], kr[2 * u + 1]);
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
            mul.rn.f32(out0, p[T * t], v[0]);
            mul.rn.f32(out1, p[T * t], v[1]);
            for u in 1..t + 1 {
                fma.rn.f32(out0, p[T * t + u], v[2 * u], out0);
                fma.rn.f32(out1, p[T * t + u], v[2 * u + 1], out1);
            }
            cvt.rn.bf16x2.f32(packed, out1, out0);
            mov.b32(out[t], packed);
        }
        // Position t's word at `(width / 2) (t W + window) + word`: a loop whose round writes the
        // first and moves the others down, each a grid of the blocks past the one before.
        setp.ge.u32(past, thread, threads);
        if past {
            bra(done);
        }
        mad.lo.u32(index, block, threads, thread);
        mul.lo.u32(step, windows, half);
        mov.u32(count, 0);
        label(each);
        setp.ge.u32(past, count, T as u32);
        if past {
            bra(done);
        }
        mad.wide.u32(address, index, 4, a);
        st.global.b32([address], out[0]);
        for t in 0..T - 1 {
            mov.b32(out[t], out[t + 1]);
        }
        add.u32(index, index, step);
        add.u32(count, count, 1);
        bra(each);
        label(done);
    }

    /// The backward of `attend`, of `da`, the gradient of its output `a`: into `dqkv` the
    /// gradients of `Q`, `K` and `V`, through the norms, LeRoPE and SSMax, and into `doffset` and
    /// `dgain` the block's sums of those of LeRoPE's offsets, by `theta`, and of the `heads` heads'
    /// gains, at most 32, 32 values a block from `32 ctaid.x` on, summed in the order of its heads
    /// and windows, of each thread's from shared memory: `sum_blocks` sums them in the blocks'
    /// order, so that a run gives the same sums as any other. It recomputes `S` and `P` as `attend`
    /// does, on the block of `attend`. Each thread keeps its words of `dQ`,
    /// `dK` and `dV`, of each position, as a run of `3 T` in shared memory, and writes three words
    /// of each position's rows of the block's windows, in their order in `dqkv`. The block has 256
    /// threads at most.
    #[instances((3, 16), (3, 32), (3, 64), (6, 16), (6, 32), (6, 64))]
    pub extern "ptx-kernel" fn attend_back<const T: usize, const D: usize>(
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
        heads: u32,
        half: u32,
        slots: u32,
        eps: f32,
    ) {
        let sums: shared<[f32; 256], 16>;
        let gain_sums: shared<[f32; 256], 16>;
        let stage: shared<[u32; 768 * T], 16>;
        let (thread, threads, word, slot, block, windows): (u32, u32, u32, u32, u32, u32);
        let (head, band, bit, lane, stride, row, index, count, step): (u32, u32, u32, u32, u32, u32, u32, u32, u32);
        let (stage_base, sums_base, gains_base, place): (u32, u32, u32, u32);
        let (past, second): (pred, pred);
        let address: u64;
        let (word_q, word_k, word_v, word_o, word_d): (u32, u32, u32, u32, u32);
        let (q, k, v, o, d): ([f32; 2 * T], [f32; 2 * T], [f32; 2 * T], [f32; 2 * T], [f32; 2 * T]);
        let (cs, sn, th): ([f32; 2 * T], [f32; 2 * T], [f32; 2 * T]);
        let sm: [f32; T];
        let (head_gain, sign, scale, s, delta): (f32, f32, f32, f32, f32);
        let (qs, kr): ([f32; 2 * T], [f32; 2 * T]);
        let (rq, rk): ([f32; T], [f32; T]);
        let (sc, p, ds): ([f32; T * T], [f32; T * T], [f32; T * T]);
        let (dq, dk, dv): ([f32; 2 * T], [f32; 2 * T], [f32; 2 * T]);
        let (top, total): (f32, f32);
        let packed: bf16x2;
        // The words of Q, K and V of the `T` positions, Q's first.
        let out: [u32; 3 * T];
        mov.u32(thread, tid.x);
        mul.lo.u32(threads, slots, half);
        div.u32(slot, thread, half);
        rem.u32(word, thread, half);
        mov.u32(block, ctaid.x);
        mov.u32(windows, nctaid.x);
        mul.lo.u32(windows, windows, slots);
        div.u32(head, word, (D / 2) as u32);
        and.b32(band, word, (D / 4 - 1) as u32);
        and.b32(bit, word, (D / 4) as u32);
        setp.ne.u32(second, bit, 0);
        selp.f32(sign, 1.0, -1.0, second);
        mov.u32(stage_base, stage);
        mov.u32(sums_base, sums);
        mov.u32(gains_base, gain_sums);
        mul.lo.u32(stride, half, 3);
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
        mov.f32(head_gain, 0.0);
        for t in 0..T {
            mov.f32(sm[t], 0.0);
        }
        setp.ge.u32(past, word, half);
        if past {
            bra(loaded);
        }
        setp.ge.u32(past, slot, slots);
        if past {
            bra(loaded);
        }
        setp.ge.u32(past, head, heads);
        if past {
            bra(loaded);
        }
        setp.ge.u32(past, band, (D / 4) as u32);
        if past {
            bra(loaded);
        }
        mad.wide.u32(address, head, 4, gain);
        ld.global.nc.f32(head_gain, [address]);
        ld.global.nc.f32(sm[0], [smt]);
        for t in 1..T {
            let offset = (4 * t) as i64;
            ld.global.nc.f32(sm[t], [smt + offset]);
        }
        mad.lo.u32(row, block, slots, slot);
        for t in 0..T {
            if t > 0 {
                add.u32(row, row, windows);
            }
            mad.lo.u32(index, row, stride, word);
            mad.wide.u32(address, index, 4, qkv);
            ld.global.nc.u32(word_q, [address]);
            add.u32(index, index, half);
            mad.wide.u32(address, index, 4, qkv);
            ld.global.nc.u32(word_k, [address]);
            add.u32(index, index, half);
            mad.wide.u32(address, index, 4, qkv);
            ld.global.nc.u32(word_v, [address]);
            mad.lo.u32(index, row, half, word);
            mad.wide.u32(address, index, 4, a);
            ld.global.nc.u32(word_o, [address]);
            mad.wide.u32(address, index, 4, da);
            ld.global.nc.u32(word_d, [address]);
            unpack(q[2 * t], q[2 * t + 1], word_q);
            unpack(k[2 * t], k[2 * t + 1], word_k);
            unpack(v[2 * t], v[2 * t + 1], word_v);
            unpack(o[2 * t], o[2 * t + 1], word_o);
            unpack(d[2 * t], d[2 * t + 1], word_d);
            mad.lo.u32(index, band, 2, (D / 2 * t) as u32);
            mad.wide.u32(address, index, 4, cosv);
            ld.global.nc.v2.f32((cs[2 * t], cs[2 * t + 1]), [address]);
            mad.wide.u32(address, index, 4, sinv);
            ld.global.nc.v2.f32((sn[2 * t], sn[2 * t + 1]), [address]);
            mad.wide.u32(address, index, 4, theta);
            ld.global.nc.v2.f32((th[2 * t], th[2 * t + 1]), [address]);
        }
        label(loaded);
        for t in 0..T {
            mul.rn.f32(scale, head_gain, sm[t]);
            prepare::<D>(
                qs[2 * t],
                qs[2 * t + 1],
                kr[2 * t],
                kr[2 * t + 1],
                rq[t],
                rk[t],
                q[2 * t],
                q[2 * t + 1],
                k[2 * t],
                k[2 * t + 1],
                cs[2 * t],
                cs[2 * t + 1],
                sn[2 * t],
                sn[2 * t + 1],
                sign,
                scale,
                eps,
            );
        }
        // P as `attend` makes it.
        for t in 1..T {
            for u in 0..t + 1 {
                dot::<D>(sc[T * t + u], qs[2 * t], qs[2 * t + 1], kr[2 * u], kr[2 * u + 1]);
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
            dot::<D>(delta, d[2 * t], d[2 * t + 1], o[2 * t], o[2 * t + 1]);
            for u in 0..t + 1 {
                dot::<D>(s, d[2 * t], d[2 * t + 1], v[2 * u], v[2 * u + 1]);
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
            cvt.rn.bf16x2.f32(packed, dv[2 * t + 1], dv[2 * t]);
            mov.b32(out[2 * T + t], packed);
        }
        // Through the norm, LeRoPE and SSMax of Q (`part` 0), then of K: with `n` the normed
        // channel, `n'` and the gradient's `h'` of the one it turns with, of the lane `D / 4` away,
        // `y = n cos + sign n' sin` and `y' = n' cos − sign n sin` the turned two, the gradient of
        // `n` is `h cos − sign h' sin`, of `h = g scale`; of the angle, `sign h y'` of each
        // channel, summed in `acc` of Q's and in `acc` of K's apart.
        let (n, g, hh, dn): ([f32; 2], [f32; 2], [f32; 2], [f32; 2]);
        let (np, hp, yv, yp): ([f32; 2], [f32; 2], [f32; 2], [f32; 2]);
        let acc: [f32; 4];
        let (r, dg, part, t0): (f32, f32, f32, f32);
        let share = 1.0f32 / (D as f32);
        for i in 0..4 {
            mov.f32(acc[i], 0.0);
        }
        mov.f32(dg, 0.0);
        for qk in 0..2 {
            for t in 0..T {
                if qk == 0 {
                    mov.f32(r, rq[t]);
                    mul.rn.f32(scale, head_gain, sm[t]);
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
                    shfl.sync.bfly.b32(np[c], n[c], (D / 4) as u32, 31, 0xffffffff);
                    shfl.sync.bfly.b32(hp[c], hh[c], (D / 4) as u32, 31, 0xffffffff);
                }
                for c in 0..2 {
                    mul.rn.f32(t0, np[c], sn[2 * t + c]);
                    mul.rn.f32(t0, t0, sign);
                    fma.rn.f32(yv[c], n[c], cs[2 * t + c], t0);
                    mul.rn.f32(t0, n[c], sn[2 * t + c]);
                    mul.rn.f32(t0, t0, sign);
                    neg.f32(t0, t0);
                    fma.rn.f32(yp[c], np[c], cs[2 * t + c], t0);
                    mul.rn.f32(t0, hp[c], sn[2 * t + c]);
                    mul.rn.f32(t0, t0, sign);
                    neg.f32(t0, t0);
                    fma.rn.f32(dn[c], hh[c], cs[2 * t + c], t0);
                    mul.rn.f32(t0, hh[c], yp[c]);
                    mul.rn.f32(t0, t0, sign);
                    fma.rn.f32(acc[2 * qk + c], t0, th[2 * t + c], acc[2 * qk + c]);
                }
                if qk == 0 {
                    dot::<D>(part, g[0], g[1], yv[0], yv[1]);
                    fma.rn.f32(dg, part, sm[t], dg);
                }
                dot::<D>(part, dn[0], dn[1], n[0], n[1]);
                mul.rn.f32(part, part, share);
                for c in 0..2 {
                    mul.rn.f32(t0, n[c], part);
                    sub.rn.f32(t0, dn[c], t0);
                    mul.rn.f32(g[c], t0, r);
                }
                cvt.rn.bf16x2.f32(packed, g[1], g[0]);
                mov.b32(out[T * qk + t], packed);
            }
        }
        // The angles' gradients of a lane and of the one `D / 4` away, of one band, Q's and K's
        // apart, and then those of the offset of lane `j` of the head, `2 band + qk`, from lane
        // `j / 2`: each thread's offset's and its head's gain's in its place in `sums`. The
        // thread's words go to its run of `stage`, position by position, Q's, K's and V's.
        for i in 0..4 {
            shfl.sync.bfly.b32(t0, acc[i], (D / 4) as u32, 31, 0xffffffff);
            add.rn.f32(acc[i], acc[i], t0);
        }
        add.rn.f32(acc[0], acc[0], acc[2]);
        add.rn.f32(acc[1], acc[1], acc[3]);
        let (source, odd): (u32, pred);
        and.b32(lane, word, (D / 2 - 1) as u32);
        and.b32(source, thread, (32 - D / 2) as u32);
        shr.b32(index, lane, 1);
        add.u32(source, source, index);
        shfl.sync.idx.b32(acc[2], acc[0], source, 31, 0xffffffff);
        shfl.sync.idx.b32(acc[3], acc[1], source, 31, 0xffffffff);
        and.b32(index, lane, 1);
        setp.ne.u32(odd, index, 0);
        selp.f32(s, acc[3], acc[2], odd);
        setp.ge.u32(past, thread, threads);
        if past {
            bra(summed);
        }
        setp.ge.u32(past, thread, 256);
        if past {
            bra(summed);
        }
        mad.lo.u32(place, thread, (12 * T) as u32, stage_base);
        for t in 0..T {
            for part in 0..3 {
                let offset = (4 * (3 * t + part)) as u32;
                st.shared.b32([place + offset], out[T * part + t]);
            }
        }
        mad.lo.u32(place, thread, 4, sums_base);
        st.shared.f32([place], s);
        mad.lo.u32(place, thread, 4, gains_base);
        st.shared.f32([place], dg);
        label(summed);
        bar.sync(0);
        // The block's sums, in the order of its heads and windows: of the offsets by its first
        // `D / 2` threads, into `doffset`, and of the gains by its first `heads`, into `dgain`,
        // 32 values a block each.
        mov.u32(block, ctaid.x);
        setp.ge.u32(past, thread, (D / 2) as u32);
        if past {
            bra(gains);
        }
        mov.f32(total, 0.0);
        mov.u32(index, thread);
        label(offsets);
        setp.ge.u32(past, index, threads);
        if past {
            bra(offsets_summed);
        }
        mad.lo.u32(place, index, 4, sums_base);
        ld.shared.f32(s, [place]);
        add.rn.f32(total, total, s);
        add.u32(index, index, (D / 2) as u32);
        bra(offsets);
        label(offsets_summed);
        mad.lo.u32(index, block, 32, thread);
        mad.wide.u32(address, index, 4, doffset);
        st.global.f32([address], total);
        label(gains);
        setp.ge.u32(past, thread, heads);
        if past {
            bra(reduced);
        }
        setp.ge.u32(past, thread, 32);
        if past {
            bra(reduced);
        }
        mov.f32(total, 0.0);
        mul.lo.u32(index, thread, (D / 2) as u32);
        label(windows_gains);
        setp.ge.u32(past, index, threads);
        if past {
            bra(gains_summed);
        }
        mad.lo.u32(place, index, 4, gains_base);
        ld.shared.f32(s, [place]);
        add.rn.f32(total, total, s);
        add.u32(index, index, half);
        bra(windows_gains);
        label(gains_summed);
        mad.lo.u32(index, block, 32, thread);
        mad.wide.u32(address, index, 4, dgain);
        st.global.f32([address], total);
        label(reduced);
        // Position t's rows of the block's windows, `3 width / 2` words each, from
        // `(3 width / 2) (t W + Z ctaid.x)` on, three words a thread, `3 thread` on: word `g` of
        // them is of window `g / (3 width / 2)`, of part (Q, K or V) `j / (width / 2)` of the rest
        // `j`, and of the thread of word `j mod (width / 2)` there. A loop whose round writes
        // position t's and goes a grid of the blocks past it.
        setp.ge.u32(past, thread, threads);
        if past {
            bra(done);
        }
        let (source, within, which, column): (u32, u32, u32, u32);
        let from: [u32; 3];
        let words: [u32; 3];
        for c in 0..3 {
            mad.lo.u32(index, thread, 3, c as u32);
            div.u32(source, index, stride);
            setp.ge.u32(past, source, slots);
            if past {
                bra(done);
            }
            rem.u32(within, index, stride);
            div.u32(which, within, half);
            setp.ge.u32(past, which, 3);
            if past {
                bra(done);
            }
            rem.u32(column, within, half);
            setp.ge.u32(past, column, half);
            if past {
                bra(done);
            }
            mad.lo.u32(index, source, half, column);
            mad.lo.u32(index, index, (3 * T) as u32, which);
            mad.lo.u32(from[c], index, 4, stage_base);
        }
        mad.lo.u32(index, block, threads, thread);
        mul.lo.u32(index, index, 3);
        mul.lo.u32(step, windows, stride);
        mov.u32(count, 0);
        label(each);
        setp.ge.u32(past, count, T as u32);
        if past {
            bra(done);
        }
        for c in 0..3 {
            ld.shared.b32(words[c], [from[c]]);
            add.u32(from[c], from[c], 12);
        }
        mad.wide.u32(address, index, 4, dqkv);
        st.global.b32([address], words[0]);
        st.global.b32([address + 4], words[1]);
        st.global.b32([address + 8], words[2]);
        add.u32(index, index, step);
        add.u32(count, count, 1);
        bra(each);
        label(done);
    }

    /// Of a position's `Q` and `K` channels, `q` and `k`: `rq` and `rk`, their inverse RMS over
    /// the head, and `qs` and `kr`, LeRoPE of `q rq` times `scale` and of `k rk`, by the cosines
    /// `c` and sines `s` of the lane's bands, each rounded to BF16.
    #[rustfmt::skip]
    fn prepare<const D: usize>(qs0: f32, qs1: f32, kr0: f32, kr1: f32, rq: f32, rk: f32, q0: f32, q1: f32,
                                k0: f32, k1: f32, c0: f32, c1: f32, s0: f32, s1: f32, sign: f32, scale: f32,
                                eps: f32) {
        let (s, t0, t1): (f32, f32, f32);
        mul.rn.f32(s, q0, q0);
        fma.rn.f32(s, q1, q1, s);
        group_sum::<D>(s);
        inverse_rms::<D>(rq, s, eps);
        mul.rn.f32(t0, q0, rq);
        mul.rn.f32(t1, q1, rq);
        rope::<D>(qs0, qs1, t0, t1, c0, c1, s0, s1, sign);
        mul.rn.f32(qs0, qs0, scale);
        mul.rn.f32(qs1, qs1, scale);
        round2(qs0, qs1);
        mul.rn.f32(s, k0, k0);
        fma.rn.f32(s, k1, k1, s);
        group_sum::<D>(s);
        inverse_rms::<D>(rk, s, eps);
        mul.rn.f32(t0, k0, rk);
        mul.rn.f32(t1, k1, rk);
        rope::<D>(kr0, kr1, t0, t1, c0, c1, s0, s1, sign);
        round2(kr0, kr1);
    }

    /// `s = a · b` over a head, of the lane's channels `a0, a1` and `b0, b1`, in each lane.
    fn dot<const D: usize>(s: f32, a0: f32, a1: f32, b0: f32, b1: f32) {
        mul.rn.f32(s, a0, b0);
        fma.rn.f32(s, a1, b1, s);
        group_sum::<D>(s);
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

    /// `s` summed over the `D / 2` lanes of a head, in each.
    fn group_sum<const D: usize>(s: f32) {
        let t: f32;
        for k in 0..5 {
            let offset = (D / 4) >> k;
            if offset > 0 {
                shfl.sync.bfly.b32(t, s, offset as u32, 31, 0xffffffff);
                add.rn.f32(s, s, t);
            }
        }
    }

    /// `r = 1 / √(s / D + eps)`, of a sum `s` of a head's `D` squares.
    fn inverse_rms<const D: usize>(r: f32, s: f32, eps: f32) {
        let share = 1.0f32 / (D as f32);
        mul.rn.f32(r, s, share);
        add.rn.f32(r, r, eps);
        sqrt.rn.f32(r, r);
        rcp.rn.f32(r, r);
    }

    /// LeRoPE of the lane's two channels `a0` and `a1`, into `y0` and `y1`: `y = a cos + sign a'
    /// sin` of the other half's `a'`, from the lane `D / 4` away, and `sign` −1 in the first half,
    /// 1 in the second.
    fn rope<const D: usize>(y0: f32, y1: f32, a0: f32, a1: f32, c0: f32, c1: f32, s0: f32, s1: f32, sign: f32) {
        let (p0, p1, t): (f32, f32, f32);
        shfl.sync.bfly.b32(p0, a0, (D / 4) as u32, 31, 0xffffffff);
        shfl.sync.bfly.b32(p1, a1, (D / 4) as u32, 31, 0xffffffff);
        mul.rn.f32(t, p0, s0);
        mul.rn.f32(t, t, sign);
        fma.rn.f32(y0, a0, c0, t);
        mul.rn.f32(t, p1, s1);
        mul.rn.f32(t, t, sign);
        fma.rn.f32(y1, a1, c1, t);
    }

    /// `y = e^(z − top)`.
    fn exp_below(y: f32, z: f32, top: f32) {
        sub.rn.f32(y, z, top);
        mul.rn.f32(y, y, 1.4426950408889634);
        ex2.approx.f32(y, y);
    }
}

/// The launch of `attend` and `attend_back` over `windows` windows of `half` threads each, any
/// count of them, and the windows of a block, `slots`, which divide them: the fewest whose block is
/// 64 threads or more, else the most, each of 256 threads at most. A block is its `half · slots`
/// threads rounded up to whole warps; the threads past them load and write nothing. Of 96
/// registers a thread, an SM holds 20 warps in blocks of 2 or 4, 16 in blocks of 8: at 2,048
/// windows of width 128 the backward took 16.9 µs in blocks of 64 threads against 21.2 of 256.
pub fn launch(half: usize, windows: usize) -> (Grid, usize) {
    let fits: Vec<usize> = (1..=256 / half).filter(|slots| windows.is_multiple_of(*slots)).collect();
    let slots = *fits.iter().find(|slots| half * **slots >= 64).or(fits.last()).unwrap_or(&1);
    (Grid::of([windows / slots, 1, 1], [(half * slots).next_multiple_of(32), 1, 1]), slots)
}

#[cfg(test)]
mod tests;
