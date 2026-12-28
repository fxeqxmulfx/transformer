//! The kernels of the BF16 recipe of `capri_milli_v2.cu` that work row by row, each one kernite
//! proves safe. A warp takes a row of the stream, `width` BF16 values: each of its first `active`
//! lanes a run of `RUN` pairs of words, `4 RUN` values, lane `l` those from `4 RUN l` on, so that
//! `width = 4 RUN active`, and the other lanes idle. Each such kernel has an instance of `RUN` 1, 2
//! and 4, of rows of up to 128, 256 and 512 values; at width 128 it is one pair of words a lane, of
//! all 32 lanes. A block is `[32][n]`, `n` rows, row `ctaid.x · ntid.y + tid.y`. Each sum,
//! root and quotient is in FP32, as in the CUDA program, and a mean is a sum times `1 / width`.

#[kernite_macros::kernels]
pub mod kernels {
    /// `x[i] = 0` for each `i < n`, a thread each.
    pub extern "ptx-kernel" fn zero(x: *mut f32, n: u32) {
        let (i, e, k): (u32, u32, u32);
        mov.u32(e, ctaid.x);
        mov.u32(i, ntid.x);
        mov.u32(k, tid.x);
        mad.lo.u32(i, e, i, k);
        let past: pred;
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        let at: u64;
        mad.wide.u32(at, i, 4, x);
        st.global.f32([at], 0.0);
    }
    /// Of `layers` layers of `per` values each, `cstride` apart in `g`, and of `splits` parts of
    /// each in `parts`, part `s` of layer `l` from `(l · splits + s) · sstride` on: value `i` of
    /// layer `l` in `g` the sum of the parts', in their order, after `g`'s own of `ADD = 1`. Launch
    /// it on `⌈per / 256⌉ × layers` blocks of 256 threads.
    #[instances(0, 1)]
    pub extern "ptx-kernel" fn sum_parts<const ADD: usize>(
        g: *mut f32,
        parts: *const f32,
        per: u32,
        layers: u32,
        cstride: u32,
        splits: u32,
        sstride: u32,
    ) {
        let (i, l, e, s): (u32, u32, u32, u32);
        let (sum, x): (f32, f32);
        let past: pred;
        let at: u64;
        mov.u32(e, ctaid.x);
        mov.u32(i, tid.x);
        mad.lo.u32(i, e, 256, i);
        mov.u32(l, ctaid.y);
        setp.ge.u32(past, i, per);
        if past {
            ret();
        }
        setp.ge.u32(past, i, cstride);
        if past {
            ret();
        }
        setp.ge.u32(past, l, layers);
        if past {
            ret();
        }
        mad.lo.u32(e, l, cstride, i);
        mad.wide.u32(at, e, 4, g);
        mov.f32(sum, 0.0);
        if ADD == 1 {
            ld.global.f32(sum, [at]);
        }
        mov.u32(s, 0);
        label(each);
        setp.ge.u32(past, s, splits);
        if past {
            bra(summed);
        }
        mad.lo.u32(e, l, splits, s);
        mad.lo.u32(e, e, sstride, i);
        mad.wide.u32(at, e, 4, parts);
        ld.global.nc.f32(x, [at]);
        add.rn.f32(sum, sum, x);
        add.u32(s, s, 1);
        bra(each);
        label(summed);
        mad.lo.u32(e, l, cstride, i);
        mad.wide.u32(at, e, 4, g);
        st.global.f32([at], sum);
    }

    /// Of `layers` layers of `blocks` runs of 32 values each, in `parts`, the sums of the runs'
    /// first `count` values into `out`, `ostride` apart a layer: of each value, thread `r` of 32
    /// sums the runs `r`, `r + 32` and on, in their order, four loaded at once, and then the first
    /// the 32 sums in theirs, the same sum in any run. Launch it on `layers` blocks of `[32][32]`.
    pub extern "ptx-kernel" fn sum_blocks(
        parts: *const f32,
        out: *mut f32,
        layers: u32,
        blocks: u32,
        count: u32,
        ostride: u32,
    ) {
        let partial: shared<[f32; 1024], 16>;
        let (v, r, l, b, e, base, place): (u32, u32, u32, u32, u32, u32, u32);
        let (sum, x): (f32, f32);
        let (bk, xs): ([u32; 4], [f32; 4]);
        let past: pred;
        let (at, from): (u64, u64);
        mov.u32(v, tid.x);
        mov.u32(r, tid.y);
        mov.u32(l, ctaid.x);
        mov.u32(base, partial);
        setp.ge.u32(past, l, layers);
        if past {
            ret();
        }
        setp.ge.u32(past, v, 32);
        if past {
            bra(stored);
        }
        setp.ge.u32(past, r, 32);
        if past {
            bra(stored);
        }
        mov.f32(sum, 0.0);
        mov.u64(from, parts);
        mov.u32(b, r);
        label(each);
        setp.ge.u32(past, b, blocks);
        if past {
            bra(summed);
        }
        // Four runs' values loaded at once, then added in their order: a missing one is 0.
        for k in 0..4 {
            add.u32(bk[k], b, (32 * k) as u32);
            run_value(xs[k], from, l, blocks, bk[k], v);
        }
        for k in 0..4 {
            add.rn.f32(sum, sum, xs[k]);
        }
        add.u32(b, b, 128);
        bra(each);
        label(summed);
        mad.lo.u32(place, r, 32, v);
        shl.b32(place, place, 2);
        add.u32(place, place, base);
        st.shared.f32([place], sum);
        label(stored);
        bar.sync(0);
        setp.ge.u32(past, r, 1);
        if past {
            ret();
        }
        setp.ge.u32(past, v, 32);
        if past {
            ret();
        }
        setp.ge.u32(past, v, count);
        if past {
            ret();
        }
        setp.ge.u32(past, v, ostride);
        if past {
            ret();
        }
        mov.f32(sum, 0.0);
        mov.u32(b, 0);
        label(rows);
        setp.ge.u32(past, b, 32);
        if past {
            bra(done);
        }
        mad.lo.u32(place, b, 32, v);
        shl.b32(place, place, 2);
        add.u32(place, place, base);
        ld.shared.f32(x, [place]);
        add.rn.f32(sum, sum, x);
        add.u32(b, b, 1);
        bra(rows);
        label(done);
        mad.lo.u32(e, l, ostride, v);
        mad.wide.u32(at, e, 4, out);
        st.global.f32([at], sum);
    }

    /// `y = x / rms(x)` and `rinv = 1 / rms(x)` of each of `rows` rows, `rms(x) = √(mean(x²) +
    /// eps)`, `y` rounded to BF16: the table normed for the lookup and the classifier.
    #[instances(1, 2, 4)]
    pub extern "ptx-kernel" fn norm_rows<const RUN: usize>(
        x: *const u32,
        y: *mut u32,
        rinv: *mut f32,
        rows: u32,
        active: u32,
        eps: f32,
        inverse_width: f32,
    ) {
        let (lane, row, start): (u32, u32, u32);
        let past: pred;
        let address: u64;
        let words: [u32; 2 * RUN];
        let values: [f32; 4 * RUN];
        let (sum, inverse): (f32, f32);
        let packed: [bf16x2; 2 * RUN];
        lane_row(lane, row);
        for i in 0..2 * RUN {
            mov.u32(words[i], 0);
        }
        setp.ge.u32(past, row, rows);
        if past {
            bra(loaded);
        }
        setp.ge.u32(past, lane, active);
        if past {
            bra(loaded);
        }
        mad.lo.u32(start, row, active, lane);
        mul.lo.u32(start, start, (2 * RUN) as u32);
        mad.wide.u32(address, start, 4, x);
        if RUN == 1 {
            ld.global.nc.v2.b32((words[0], words[1]), [address]);
        } else {
            for i in 0..RUN / 2 {
                let offset = (16 * i) as i64;
                ld.global.nc.v4.b32((words[4 * i], words[4 * i + 1], words[4 * i + 2], words[4 * i + 3]),
                                    [address + offset]);
            }
        }
        label(loaded);
        for i in 0..2 * RUN {
            unpack(values[2 * i], values[2 * i + 1], words[i]);
        }
        mul.rn.f32(sum, values[0], values[0]);
        for i in 1..4 * RUN {
            fma.rn.f32(sum, values[i], values[i], sum);
        }
        warp_sum(sum);
        inverse_rms(inverse, sum, eps, inverse_width);
        setp.ge.u32(past, row, rows);
        if past {
            bra(done);
        }
        setp.ge.u32(past, lane, active);
        if past {
            bra(done);
        }
        for i in 0..4 * RUN {
            mul.rn.f32(values[i], values[i], inverse);
        }
        for i in 0..2 * RUN {
            cvt.rn.bf16x2.f32(packed[i], values[2 * i + 1], values[2 * i]);
        }
        mad.lo.u32(start, row, active, lane);
        mul.lo.u32(start, start, (2 * RUN) as u32);
        mad.wide.u32(address, start, 4, y);
        if RUN == 1 {
            st.global.v2.b32([address], (packed[0], packed[1]));
        } else {
            for i in 0..RUN / 2 {
                let offset = (16 * i) as i64;
                st.global.v4.b32([address + offset], (packed[4 * i], packed[4 * i + 1], packed[4 * i + 2],
                                                      packed[4 * i + 3]));
            }
        }
        setp.gt.u32(past, lane, 0);
        if past {
            bra(done);
        }
        mad.wide.u32(address, row, 4, rinv);
        st.global.f32([address], inverse);
        label(done);
    }

    /// A write into the stream: `out = x + gamma · o / rms(o)`, rounded to BF16, and
    /// `rinv = 1 / rms(o)`, of each of `rows` rows.
    #[instances(1, 2, 4)]
    pub extern "ptx-kernel" fn add_norm<const RUN: usize>(
        x: *const u32,
        o: *const u32,
        out: *mut u32,
        rinv: *mut f32,
        rows: u32,
        active: u32,
        eps: f32,
        inverse_width: f32,
        gamma: f32,
    ) {
        let (lane, row, start): (u32, u32, u32);
        let past: pred;
        let address: u64;
        let (stream_words, write_words): ([u32; 2 * RUN], [u32; 2 * RUN]);
        let (stream, write): ([f32; 4 * RUN], [f32; 4 * RUN]);
        let (sum, inverse): (f32, f32);
        let packed: [bf16x2; 2 * RUN];
        lane_row(lane, row);
        for i in 0..2 * RUN {
            mov.u32(stream_words[i], 0);
            mov.u32(write_words[i], 0);
        }
        setp.ge.u32(past, row, rows);
        if past {
            bra(loaded);
        }
        setp.ge.u32(past, lane, active);
        if past {
            bra(loaded);
        }
        mad.lo.u32(start, row, active, lane);
        mul.lo.u32(start, start, (2 * RUN) as u32);
        mad.wide.u32(address, start, 4, x);
        if RUN == 1 {
            ld.global.nc.v2.b32((stream_words[0], stream_words[1]), [address]);
        } else {
            for i in 0..RUN / 2 {
                let offset = (16 * i) as i64;
                ld.global.nc.v4.b32((stream_words[4 * i], stream_words[4 * i + 1], stream_words[4 * i + 2],
                                     stream_words[4 * i + 3]), [address + offset]);
            }
        }
        mad.wide.u32(address, start, 4, o);
        if RUN == 1 {
            ld.global.nc.v2.b32((write_words[0], write_words[1]), [address]);
        } else {
            for i in 0..RUN / 2 {
                let offset = (16 * i) as i64;
                ld.global.nc.v4.b32((write_words[4 * i], write_words[4 * i + 1], write_words[4 * i + 2],
                                     write_words[4 * i + 3]), [address + offset]);
            }
        }
        label(loaded);
        for i in 0..2 * RUN {
            unpack(stream[2 * i], stream[2 * i + 1], stream_words[i]);
            unpack(write[2 * i], write[2 * i + 1], write_words[i]);
        }
        mul.rn.f32(sum, write[0], write[0]);
        for i in 1..4 * RUN {
            fma.rn.f32(sum, write[i], write[i], sum);
        }
        warp_sum(sum);
        inverse_rms(inverse, sum, eps, inverse_width);
        setp.ge.u32(past, row, rows);
        if past {
            bra(done);
        }
        setp.ge.u32(past, lane, active);
        if past {
            bra(done);
        }
        for i in 0..4 * RUN {
            mul.rn.f32(write[i], write[i], inverse);
            fma.rn.f32(stream[i], gamma, write[i], stream[i]);
        }
        for i in 0..2 * RUN {
            cvt.rn.bf16x2.f32(packed[i], stream[2 * i + 1], stream[2 * i]);
        }
        mad.lo.u32(start, row, active, lane);
        mul.lo.u32(start, start, (2 * RUN) as u32);
        mad.wide.u32(address, start, 4, out);
        if RUN == 1 {
            st.global.v2.b32([address], (packed[0], packed[1]));
        } else {
            for i in 0..RUN / 2 {
                let offset = (16 * i) as i64;
                st.global.v4.b32([address + offset], (packed[4 * i], packed[4 * i + 1], packed[4 * i + 2],
                                                      packed[4 * i + 3]));
            }
        }
        setp.gt.u32(past, lane, 0);
        if past {
            bra(done);
        }
        mad.wide.u32(address, row, 4, rinv);
        st.global.f32([address], inverse);
        label(done);
    }

    /// The backward of `gamma · src / rms(src)` of each of `rows` rows, of `r = rinv[row]` and the
    /// gradient `g`: `out = gamma r (g − y mean(g y))`, `y = src r`. Of `F = 0`, `g` and `out` are
    /// BF16, `g` and `out`; of `F = 1`, FP32, `g32` and `out32`, of the table.
    #[instances((0, 1), (0, 2), (0, 4), (1, 1), (1, 2), (1, 4))]
    pub extern "ptx-kernel" fn norm_back<const F: usize, const RUN: usize>(
        g: *const u32,
        g32: *const f32,
        src: *const u32,
        rinv: *const f32,
        out: *mut u32,
        out32: *mut f32,
        rows: u32,
        active: u32,
        inverse_width: f32,
        gamma: f32,
    ) {
        let (lane, row, start): (u32, u32, u32);
        let past: pred;
        let address: u64;
        let (gradient_words, source_words): ([u32; 2 * RUN], [u32; 2 * RUN]);
        let (gradient, source): ([f32; 4 * RUN], [f32; 4 * RUN]);
        let (sum, inverse, term, scaled): (f32, f32, f32, f32);
        let packed: [bf16x2; 2 * RUN];
        lane_row(lane, row);
        for i in 0..2 * RUN {
            mov.u32(gradient_words[i], 0);
            mov.u32(source_words[i], 0);
        }
        for i in 0..4 * RUN {
            mov.f32(gradient[i], 0.0);
        }
        mov.f32(inverse, 0.0);
        setp.ge.u32(past, row, rows);
        if past {
            bra(loaded);
        }
        setp.ge.u32(past, lane, active);
        if past {
            bra(loaded);
        }
        mad.wide.u32(address, row, 4, rinv);
        ld.global.nc.f32(inverse, [address]);
        mad.lo.u32(start, row, active, lane);
        mul.lo.u32(start, start, (2 * RUN) as u32);
        mad.wide.u32(address, start, 4, src);
        if RUN == 1 {
            ld.global.nc.v2.b32((source_words[0], source_words[1]), [address]);
        } else {
            for i in 0..RUN / 2 {
                let offset = (16 * i) as i64;
                ld.global.nc.v4.b32((source_words[4 * i], source_words[4 * i + 1], source_words[4 * i + 2],
                                     source_words[4 * i + 3]), [address + offset]);
            }
        }
        if F == 0 {
            mad.wide.u32(address, start, 4, g);
            if RUN == 1 {
                ld.global.nc.v2.b32((gradient_words[0], gradient_words[1]), [address]);
            } else {
                for i in 0..RUN / 2 {
                    let offset = (16 * i) as i64;
                    ld.global.nc.v4.b32((gradient_words[4 * i], gradient_words[4 * i + 1],
                                         gradient_words[4 * i + 2], gradient_words[4 * i + 3]), [address + offset]);
                }
            }
        } else {
            mad.wide.u32(address, start, 8, g32);
            for i in 0..RUN {
                let offset = (16 * i) as i64;
                ld.global.nc.v4.f32((gradient[4 * i], gradient[4 * i + 1], gradient[4 * i + 2], gradient[4 * i + 3]),
                                    [address + offset]);
            }
        }
        label(loaded);
        for i in 0..2 * RUN {
            if F == 0 {
                unpack(gradient[2 * i], gradient[2 * i + 1], gradient_words[i]);
            }
            unpack(source[2 * i], source[2 * i + 1], source_words[i]);
        }
        mov.f32(sum, 0.0);
        for i in 0..4 * RUN {
            mul.rn.f32(term, gradient[i], source[i]);
            fma.rn.f32(sum, term, inverse, sum);
        }
        warp_sum(sum);
        mul.rn.f32(sum, sum, inverse_width);
        mul.rn.f32(scaled, gamma, inverse);
        setp.ge.u32(past, row, rows);
        if past {
            bra(done);
        }
        setp.ge.u32(past, lane, active);
        if past {
            bra(done);
        }
        for i in 0..4 * RUN {
            mul.rn.f32(term, source[i], inverse);
            neg.f32(term, term);
            fma.rn.f32(term, term, sum, gradient[i]);
            mul.rn.f32(gradient[i], scaled, term);
        }
        mad.lo.u32(start, row, active, lane);
        mul.lo.u32(start, start, (2 * RUN) as u32);
        if F == 0 {
            for i in 0..2 * RUN {
                cvt.rn.bf16x2.f32(packed[i], gradient[2 * i + 1], gradient[2 * i]);
            }
            mad.wide.u32(address, start, 4, out);
            if RUN == 1 {
                st.global.v2.b32([address], (packed[0], packed[1]));
            } else {
                for i in 0..RUN / 2 {
                    let offset = (16 * i) as i64;
                    st.global.v4.b32([address + offset], (packed[4 * i], packed[4 * i + 1], packed[4 * i + 2],
                                                          packed[4 * i + 3]));
                }
            }
        } else {
            mad.wide.u32(address, start, 8, out32);
            for i in 0..RUN {
                let offset = (16 * i) as i64;
                st.global.v4.f32([address + offset], (gradient[4 * i], gradient[4 * i + 1], gradient[4 * i + 2],
                                                      gradient[4 * i + 3]));
            }
        }
        label(done);
    }

    /// `x[row] = table[tokens[row]]` of each of `rows` rows, a token below `vocab`; another gives
    /// a row of zeros.
    #[instances(1, 2, 4)]
    pub extern "ptx-kernel" fn embed<const RUN: usize>(
        table: *const u32,
        tokens: *const u32,
        x: *mut u32,
        rows: u32,
        active: u32,
        vocab: u32,
    ) {
        let (lane, row, start, token): (u32, u32, u32, u32);
        let past: pred;
        let address: u64;
        let words: [u32; 2 * RUN];
        lane_row(lane, row);
        for i in 0..2 * RUN {
            mov.u32(words[i], 0);
        }
        setp.ge.u32(past, row, rows);
        if past {
            bra(done);
        }
        setp.ge.u32(past, lane, active);
        if past {
            bra(done);
        }
        mad.wide.u32(address, row, 4, tokens);
        ld.global.nc.u32(token, [address]);
        setp.ge.u32(past, token, vocab);
        if past {
            bra(loaded);
        }
        mad.lo.u32(start, token, active, lane);
        mul.lo.u32(start, start, (2 * RUN) as u32);
        mad.wide.u32(address, start, 4, table);
        if RUN == 1 {
            ld.global.nc.v2.b32((words[0], words[1]), [address]);
        } else {
            for i in 0..RUN / 2 {
                let offset = (16 * i) as i64;
                ld.global.nc.v4.b32((words[4 * i], words[4 * i + 1], words[4 * i + 2], words[4 * i + 3]),
                                    [address + offset]);
            }
        }
        label(loaded);
        mad.lo.u32(start, row, active, lane);
        mul.lo.u32(start, start, (2 * RUN) as u32);
        mad.wide.u32(address, start, 4, x);
        if RUN == 1 {
            st.global.v2.b32([address], (words[0], words[1]));
        } else {
            for i in 0..RUN / 2 {
                let offset = (16 * i) as i64;
                st.global.v4.b32([address + offset], (words[4 * i], words[4 * i + 1], words[4 * i + 2],
                                                      words[4 * i + 3]));
            }
        }
        label(done);
    }

    /// The lookup's tokens as rows of 128 BF16 values, of each of `rows` rows 1 at its token and 0
    /// elsewhere, and 0 everywhere of a token past the 128: the lookup's backward is then the
    /// product of these rows and the stream's gradient, summed as any weights' gradient. Launch it
    /// on `⌈rows / 8⌉` blocks of `[64][8]`.
    pub extern "ptx-kernel" fn onehot(tokens: *const u32, out: *mut u32, rows: u32) {
        let (word, row, token, e, low, high): (u32, u32, u32, u32, u32, u32);
        let (first, second, past): (pred, pred, pred);
        let address: u64;
        lane_row(word, row);
        setp.ge.u32(past, word, 64);
        if past {
            ret();
        }
        setp.ge.u32(past, row, rows);
        if past {
            ret();
        }
        mad.wide.u32(address, row, 4, tokens);
        ld.global.nc.u32(token, [address]);
        shl.b32(e, word, 1);
        setp.eq.u32(first, token, e);
        add.u32(e, e, 1);
        setp.eq.u32(second, token, e);
        selp.u32(low, 0x3f80, 0, first);
        selp.u32(high, 0x3f80_0000, 0, second);
        or.b32(low, low, high);
        mad.lo.u32(e, row, 64, word);
        mad.wide.u32(address, e, 4, out);
        st.global.u32([address], low);
    }

    /// Cross-entropy of each of `rows` rows of 128 FP32 logits, of which the first `classes` are
    /// the classes', at the row's target, below `classes` (another is none): the loss to
    /// `losses[row]`, 0 of a row without a target, and 1 added to `hits[0]` where the first
    /// greatest logit is the target. Of `TRAIN = 1`, also `dlogits = scale (softmax − onehot)` in
    /// BF16, 64 words a row, zero past the classes and in a row without a target.
    #[instances(0, 1)]
    pub extern "ptx-kernel" fn xent<const TRAIN: usize>(
        logits: *const f32,
        targets: *const u32,
        dlogits: *mut u32,
        losses: *mut f32,
        hits: *mut u32,
        rows: u32,
        classes: u32,
        scale: f32,
    ) {
        let (lane, row, e, target, j, arg, other): (u32, u32, u32, u32, u32, u32, u32);
        let (past, valid, aimed, better, tie): (pred, pred, pred, pred, pred);
        let at: u64;
        let z: [f32; 4];
        let (top, s, own, t, lse, best, b): (f32, f32, f32, f32, f32, f32, f32);
        let packed: [bf16x2; 2];
        lane_row(lane, row);
        for k in 0..4 {
            mov.f32(z[k], 0.0);
        }
        mov.u32(target, 0xffffffff);
        setp.ge.u32(past, row, rows);
        if past {
            bra(loaded);
        }
        setp.ge.u32(past, lane, 32);
        if past {
            bra(loaded);
        }
        mad.wide.u32(at, row, 4, targets);
        ld.global.nc.u32(target, [at]);
        shl.b32(e, row, 5);
        add.u32(e, e, lane);
        mad.wide.u32(at, e, 16, logits);
        ld.global.nc.v4.f32((z[0], z[1], z[2], z[3]), [at]);
        label(loaded);
        // Past the classes, a logit of no weight; the greatest, the first on ties.
        mov.f32(best, -1.0e30);
        mov.u32(arg, 0xffffffff);
        for k in 0..4 {
            mad.lo.u32(j, lane, 4, k as u32);
            setp.lt.u32(valid, j, classes);
            selp.f32(z[k], z[k], -1.0e30, valid);
            setp.gt.f32(better, z[k], best);
            selp.f32(best, z[k], best, better);
            selp.u32(arg, j, arg, better);
        }
        for k in 0..5 {
            let o = (16 >> k) as u32;
            shfl.sync.bfly.b32(b, best, o, 31, 0xffffffff);
            shfl.sync.bfly.b32(other, arg, o, 31, 0xffffffff);
            setp.gt.f32(better, b, best);
            setp.eq.f32(tie, b, best);
            setp.lt.u32(past, other, arg);
            and.pred(tie, tie, past);
            or.pred(better, better, tie);
            selp.f32(best, b, best, better);
            selp.u32(arg, other, arg, better);
        }
        mov.f32(top, best);
        mov.f32(s, 0.0);
        mov.f32(own, 0.0);
        for k in 0..4 {
            exp_below(t, z[k], top);
            add.rn.f32(s, s, t);
            mad.lo.u32(j, lane, 4, k as u32);
            setp.eq.u32(aimed, j, target);
            selp.f32(t, z[k], 0.0, aimed);
            add.rn.f32(own, own, t);
        }
        warp_sum(s);
        warp_sum(own);
        lg2.approx.f32(lse, s);
        fma.rn.f32(lse, lse, 0.6931471805599453, top);
        setp.ge.u32(past, row, rows);
        if past {
            bra(done);
        }
        setp.ge.u32(past, lane, 32);
        if past {
            bra(done);
        }
        setp.lt.u32(aimed, target, classes);
        if TRAIN == 1 {
            for k in 0..4 {
                exp_below(t, z[k], lse);
                mad.lo.u32(j, lane, 4, k as u32);
                setp.eq.u32(past, j, target);
                selp.f32(b, 1.0, 0.0, past);
                sub.rn.f32(t, t, b);
                mul.rn.f32(t, t, scale);
                setp.lt.u32(valid, j, classes);
                and.pred(valid, valid, aimed);
                selp.f32(z[k], t, 0.0, valid);
            }
            cvt.rn.bf16x2.f32(packed[0], z[1], z[0]);
            cvt.rn.bf16x2.f32(packed[1], z[3], z[2]);
            shl.b32(e, row, 6);
            mad.lo.u32(e, lane, 2, e);
            mad.wide.u32(at, e, 4, dlogits);
            st.global.v2.b32([at], (packed[0], packed[1]));
        }
        setp.ge.u32(past, lane, 1);
        if past {
            ret();
        }
        sub.rn.f32(t, lse, own);
        selp.f32(t, t, 0.0, aimed);
        mad.wide.u32(at, row, 4, losses);
        st.global.f32([at], t);
        setp.eq.u32(past, arg, target);
        and.pred(past, past, aimed);
        selp.u32(e, 1, 0, past);
        red.global.add.u32([hits], e);
        label(done);
    }

    /// `g[i] /= max(‖g‖, 1)` for each `i < 2 pairs`, `pairs` at most 32: one warp, two values a
    /// lane, the offsets' gradient capped at norm 1.
    pub extern "ptx-kernel" fn cap(g: *mut f32, pairs: u32) {
        let lane: u32;
        let past: pred;
        let address: u64;
        let (first, second, sum, norm): (f32, f32, f32, f32);
        mov.u32(lane, tid.x);
        mov.f32(first, 0.0);
        mov.f32(second, 0.0);
        setp.ge.u32(past, lane, pairs);
        if past {
            bra(loaded);
        }
        mad.wide.u32(address, lane, 8, g);
        ld.global.v2.f32((first, second), [address]);
        label(loaded);
        mul.rn.f32(sum, first, first);
        fma.rn.f32(sum, second, second, sum);
        warp_sum(sum);
        sqrt.rn.f32(norm, sum);
        max.f32(norm, norm, 1.0);
        setp.ge.u32(past, lane, pairs);
        if past {
            bra(done);
        }
        setp.ge.u32(past, lane, 32);
        if past {
            bra(done);
        }
        div.rn.f32(first, first, norm);
        div.rn.f32(second, second, norm);
        mad.wide.u32(address, lane, 8, g);
        st.global.v2.f32([address], (first, second));
        label(done);
    }

    /// One coordinate of Adam, shared by packed weights and unpaired controls.
    fn adaptive_step(weight: f32, first: f32, second: f32, gradient: f32, step: f32, root: f32) {
        let (difference, denominator): (f32, f32);
        sub.rn.f32(difference, gradient, first);
        fma.rn.f32(first, difference, 0.1, first);
        mul.rn.f32(difference, gradient, 0.02);
        mul.rn.f32(difference, difference, gradient);
        fma.rn.f32(second, second, 0.98, difference);
        sqrt.rn.f32(denominator, second);
        div.rn.f32(denominator, denominator, root);
        add.rn.f32(denominator, denominator, 1.0e-8);
        mul.rn.f32(difference, step, first);
        div.rn.f32(difference, difference, denominator);
        sub.rn.f32(weight, weight, difference);
    }

    /// An odd count of attention gains leaves subsequent offsets and depth queries
    /// at odd addresses. Update these FP32 controls one coordinate per thread.
    pub extern "ptx-kernel" fn update_controls(
        parameters: *mut f32,
        first_moments: *mut f32,
        second_moments: *mut f32,
        gradients: *const f32,
        scalars: *const f32,
        count: u32,
    ) {
        let (block, size, index): (u32, u32, u32);
        let (parameter, first_address, second_address, source): (u64, u64, u64, u64);
        let (weight, first, second, gradient, step, root): (f32, f32, f32, f32, f32, f32);
        let past: pred;
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(index, tid.x);
        mad.lo.u32(index, block, size, index);
        setp.ge.u32(past, index, count);
        if past {
            ret();
        }
        mad.wide.u32(parameter, index, 4, parameters);
        mad.wide.u32(first_address, index, 4, first_moments);
        mad.wide.u32(second_address, index, 4, second_moments);
        mad.wide.u32(source, index, 4, gradients);
        ld.global.f32(weight, [parameter]);
        ld.global.f32(first, [first_address]);
        ld.global.f32(second, [second_address]);
        ld.global.nc.f32(gradient, [source]);
        ld.global.nc.f32(step, [scalars + 4]);
        ld.global.nc.f32(root, [scalars + 8]);
        adaptive_step(weight, first, second, gradient, step, root);
        st.global.f32([parameter], weight);
        st.global.f32([first_address], first);
        st.global.f32([second_address], second);
    }

    /// AdamW of `capri_milli_v2`, `β = (0.9, 0.98)`, `ε = 10⁻⁸`, on the FP32 masters `p`, moments
    /// `m` and `v` and gradient `g`, two parameters a thread, of `pairs` pairs: of `hyper`, the
    /// decay's shrink `1 − rate · decay`, of the first `decayed` pairs alone, the step `rate /
    /// (1 − β₁^t)` and `√(1 − β₂^t)`. The decayed pairs are then rounded into `low`, in BF16.
    pub extern "ptx-kernel" fn adamw(
        p: *mut f32,
        m: *mut f32,
        v: *mut f32,
        g: *const f32,
        low: *mut u32,
        hyper: *const f32,
        pairs: u32,
        decayed: u32,
    ) {
        let (i, e, k): (u32, u32, u32);
        let (past, shrinks): (pred, pred);
        let at: u64;
        let (x, mi, vi, gi): ([f32; 2], [f32; 2], [f32; 2], [f32; 2]);
        let (shrink, step, root): (f32, f32, f32);
        let packed: bf16x2;
        mov.u32(e, ctaid.x);
        mov.u32(i, ntid.x);
        mov.u32(k, tid.x);
        mad.lo.u32(i, e, i, k);
        setp.ge.u32(past, i, pairs);
        if past {
            ret();
        }
        ld.global.nc.f32(shrink, [hyper]);
        ld.global.nc.f32(step, [hyper + 4]);
        ld.global.nc.f32(root, [hyper + 8]);
        setp.lt.u32(shrinks, i, decayed);
        selp.f32(shrink, shrink, 1.0, shrinks);
        mad.wide.u32(at, i, 8, p);
        ld.global.v2.f32((x[0], x[1]), [at]);
        mad.wide.u32(at, i, 8, m);
        ld.global.v2.f32((mi[0], mi[1]), [at]);
        mad.wide.u32(at, i, 8, v);
        ld.global.v2.f32((vi[0], vi[1]), [at]);
        mad.wide.u32(at, i, 8, g);
        ld.global.nc.v2.f32((gi[0], gi[1]), [at]);
        for k in 0..2 {
            mul.rn.f32(x[k], x[k], shrink);
            adaptive_step(x[k], mi[k], vi[k], gi[k], step, root);
        }
        mad.wide.u32(at, i, 8, p);
        st.global.v2.f32([at], (x[0], x[1]));
        mad.wide.u32(at, i, 8, m);
        st.global.v2.f32([at], (mi[0], mi[1]));
        mad.wide.u32(at, i, 8, v);
        st.global.v2.f32([at], (vi[0], vi[1]));
        setp.ge.u32(past, i, decayed);
        if past {
            ret();
        }
        cvt.rn.bf16x2.f32(packed, x[1], x[0]);
        mad.wide.u32(at, i, 4, low);
        st.global.b32([at], packed);
    }

    /// LeRoPE's angles: of position `t = tid.y` below `positions` and band `b = tid.x` below
    /// `bands`, `θ = t · freq[b] · e^offset[b]`, with its cosine and sine, at `t · bands + b`.
    pub extern "ptx-kernel" fn angles(
        offset: *const f32,
        freq: *const f32,
        cosv: *mut f32,
        sinv: *mut f32,
        theta: *mut f32,
        bands: u32,
        positions: u32,
    ) {
        let (b, t, i): (u32, u32, u32);
        let past: pred;
        let at: u64;
        let (th, f, x, turns, c, s): (f32, f32, f32, f32, f32, f32);
        mov.u32(b, tid.x);
        mov.u32(t, tid.y);
        setp.ge.u32(past, b, bands);
        if past {
            ret();
        }
        setp.ge.u32(past, t, positions);
        if past {
            ret();
        }
        mad.wide.u32(at, b, 4, offset);
        ld.global.nc.f32(x, [at]);
        mad.wide.u32(at, b, 4, freq);
        ld.global.nc.f32(f, [at]);
        mul.rn.f32(x, x, 1.4426950408889634);
        ex2.approx.f32(x, x);
        mul.rn.f32(th, f, x);
        cvt.rn.f32.u32(x, t);
        mul.rn.f32(th, x, th);
        // The angle less whole turns, by two parts of 2π, for the special function units.
        mul.rn.f32(turns, th, 0.15915494309189535);
        cvt.rni.f32.f32(turns, turns);
        fma.rn.f32(x, turns, -6.28125, th);
        fma.rn.f32(x, turns, -0.0019353071795864769, x);
        cos.approx.f32(c, x);
        sin.approx.f32(s, x);
        mad.lo.u32(i, t, bands, b);
        mad.wide.u32(at, i, 4, cosv);
        st.global.f32([at], c);
        mad.wide.u32(at, i, 4, sinv);
        st.global.f32([at], s);
        mad.wide.u32(at, i, 4, theta);
        st.global.f32([at], th);
    }

    /// Lane `tid.x` and the row of warp `tid.y` of block `ctaid.x`.
    fn lane_row(lane: u32, row: u32) {
        let (block, size, y): (u32, u32, u32);
        mov.u32(lane, tid.x);
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.y);
        mov.u32(y, tid.y);
        mad.lo.u32(row, block, size, y);
    }

    /// `x` the value `v` of run `b` of layer `l` of `blocks` runs of 32 values at `parts`, or 0
    /// of `b` past them.
    fn run_value(x: f32, parts: u64, l: u32, blocks: u32, b: u32, v: u32) {
        let (e, at): (u32, u64);
        let past: pred;
        mov.f32(x, 0.0);
        setp.ge.u32(past, b, blocks);
        if past {
            bra(none);
        }
        mad.lo.u32(e, l, blocks, b);
        mad.lo.u32(e, e, 32, v);
        mad.wide.u32(at, e, 4, parts);
        ld.global.nc.f32(x, [at]);
        label(none);
    }

    /// The two BF16 values of word `w`, the first in its low half.
    fn unpack(lo: f32, hi: f32, w: u32) {
        let bits: u32;
        shl.b32(bits, w, 16);
        mov.b32(lo, bits);
        and.b32(bits, w, 0xffff0000);
        mov.b32(hi, bits);
    }

    /// `s` summed over the warp, in each lane.
    fn warp_sum(s: f32) {
        let t: f32;
        for k in 0..5 {
            let o = (16 >> k) as u32;
            shfl.sync.bfly.b32(t, s, o, 31, 0xffffffff);
            add.rn.f32(s, s, t);
        }
    }

    /// `inverse = 1 / √(sum · inverse_width + eps)`, of a sum of a row's squares, times the
    /// inverse of its width.
    fn inverse_rms(inverse: f32, sum: f32, eps: f32, inverse_width: f32) {
        mul.rn.f32(inverse, sum, inverse_width);
        add.rn.f32(inverse, inverse, eps);
        sqrt.rn.f32(inverse, inverse);
        rcp.rn.f32(inverse, inverse);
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
