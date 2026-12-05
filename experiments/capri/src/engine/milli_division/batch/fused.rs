//! The forward and reverse passes of a batch, fused: a thread a row.
//!
//! `Engine::forward_staged` and `Engine::backward_from` take about twenty launches a layer each,
//! and each launch reads and writes its row planes in DRAM once the batch outgrows the L2. Here
//! `forward` keeps a row in registers from the embedding to the last layer. An example's two rows
//! are neighbouring lanes, so the second row reads the first's key and value by a shuffle.
//!
//! The reverse pass takes three launches a layer:
//! - `planes` recomputes the layer's planes;
//! - `reverse` takes each row's gradient from the layer's output to its input;
//! - `reduce` adds the rows up into the layer's weight gradients, its score scale's gradient and
//!   the frequency gradient.
//!
//! A sum over rows is a chain in row order, as `sgemm_tn`, `ssmax::backward`,
//! `position_backward` and `frequency_backward` add it. So `reduce` gives each chain to one thread.
//!
//! Each value is the replay's own bits, because each takes the replay's operations in the
//! replay's order. A product of `sgemm` is a chain of fused multiply-adds over the inner index
//! from +0. The replay's warp sums, a butterfly over lanes 1, 2, 4, 8 and 16 apart, leave in
//! every lane the sum of the pairwise tree that `tree` adds in one thread.
#[kernite_macros::kernels]
pub(super) mod device {
    /// Threads of a block, a row each: an even number, so that the two rows of an example are
    /// neighbouring lanes.
    pub const THREADS: usize = 128;
    /// The width of the residual stream, of the head and of the FFN.
    const D: usize = 32;
    /// Floats of a row of the packed Q, K, V projection, and where its K and V begin.
    const QKV: usize = 3 * D;
    const KEYS: usize = D;
    const VALUES: usize = 2 * D;
    /// Floats of a layer's four matrices, which lie one after the other: QKV, output, up and
    /// down; and where each after the first begins.
    pub const LAYER_WORDS: usize = QKV * D + 3 * D * D;
    const OUT_AT: usize = QKV * D;
    const UP_AT: usize = OUT_AT + D * D;
    const DOWN_AT: usize = UP_AT + D * D;

    /// The bit of a case's flags that says it has a case to train or score now, as in `step`.
    pub const ACTIVE: u32 = 1;
    /// Input RMSNorm before the QKV projections: some input parts or the skip read it.
    pub const INPUT: u32 = 1 << 1;
    /// All three projections read the normalized input.
    pub const ALL_INPUTS: u32 = 1 << 2;
    /// Some projections read the normalized input and some the raw one.
    pub const SPLIT: u32 = 1 << 3;
    /// Some projection reads the normalized input.
    pub const SOME_INPUTS: u32 = 1 << 4;
    /// The attention skip reads the normalized input (bit 32).
    pub const SKIP: u32 = 1 << 5;
    /// RMSNorm on the weighted value sum (bit 128).
    pub const CONTEXT: u32 = 1 << 6;
    /// RMSNorm on the output projection's write (bit 2).
    pub const WRITE: u32 = 1 << 7;
    /// RMSNorm on the write after its gain (bit 256).
    pub const SCALED: u32 = 1 << 8;
    /// RMSNorm on the sum before the FFN (bit 4), and its absence.
    pub const SUM: u32 = 1 << 9;
    pub const NO_SUM: u32 = 1 << 10;
    /// Projected Q/K/V RMSNorm of any kind, and the joint Q/K divisor (bit 4096).
    pub const PROJECTED: u32 = 1 << 11;
    pub const JOINT: u32 = 1 << 12;
    /// Score RMSNorm, and its absence.
    pub const SCORE: u32 = 1 << 13;
    pub const NO_SCORE: u32 = 1 << 14;
    /// Score RMSNorm before the SSMax scale, and its absence.
    pub const BEFORE: u32 = 1 << 15;
    pub const NOT_BEFORE: u32 = 1 << 16;

    /// The entries of a map, a table of words that every case shares: where each buffer lies in
    /// a case's arena, in words from its start. First the case's flags and scalars.
    pub const FLAGS: usize = 0;
    pub const NORM_PARTS: usize = 1;
    pub const INPUT_PARTS: usize = 2;
    pub const SCORE_ORDER: usize = 3;
    pub const ATTENTION_GAIN: usize = 4;
    pub const SUM_GAIN: usize = 5;
    pub const DEPTH_GAIN: usize = 6;
    pub const ONE: usize = 7;
    /// The rotary table of the case's frequencies, and the normalized embedding table.
    pub const ROPE: usize = 8;
    pub const TABLE: usize = 9;
    /// The planes of a pass: its tokens, its embedded rows, the first layer's output and the
    /// words from a layer's output to the next's, and the last layer's output copied.
    pub const TOKENS: usize = 10;
    pub const EMBEDDED: usize = 11;
    pub const LAYER_OUTPUTS: usize = 12;
    pub const PLANE: usize = 13;
    pub const HIDDEN: usize = 14;
    /// The planes of a layer that `planes` writes, as `Model::activate` leaves them for the
    /// reverse pass, and the FFN's down projection before its RMSNorm.
    pub const NORMALIZED_INPUT: usize = 15;
    pub const PROJECTIONS: usize = 16;
    pub const ROTATED: usize = 18;
    pub const PROBABILITIES: usize = 19;
    pub const SCORES: usize = 20;
    pub const SCORE_INVERSE: usize = 21;
    pub const OUTPUT: usize = 22;
    pub const CONTEXT_PLANE: usize = 23;
    pub const WRITE_PLANE: usize = 24;
    pub const SCALED_WRITE: usize = 25;
    pub const SUM_PLANE: usize = 26;
    pub const MIDPOINT: usize = 27;
    pub const PREACTIVATION: usize = 28;
    pub const ACTIVATED: usize = 29;
    pub const DOWN: usize = 30;
    /// The reverse pass's own planes: the gradients that the weight gradients read, the SSMax
    /// query gradient before its scale, the terms of the frequency gradient, the score scale
    /// gradient of each row, and the gradient of each layer's output.
    pub const DOWN_GRADIENT: usize = 31;
    pub const UP_GRADIENT: usize = 32;
    pub const OUTPUT_GRADIENT: usize = 33;
    pub const QKV_GRADIENT: usize = 34;
    pub const QUERY_GRADIENT: usize = 35;
    pub const FREQUENCY_TERMS: usize = 36;
    pub const SCALE_GRADIENT: usize = 37;
    /// The LeRoPE angles, the words from a parameter to its gradient, and the frequency
    /// offsets' gradient.
    pub const ANGLES: usize = 39;
    pub const GRADIENT_SHIFT: usize = 40;
    pub const ALPHA_GRADIENT: usize = 41;
    /// Then a layer's weights, `BLOCK` words a layer: where its four matrices begin, and its
    /// score scale.
    pub const BLOCKS: usize = 48;
    pub const BLOCK: usize = 2;

    /// `pointer` moved to this block's case: `ctaid.y * stride` bytes on.
    fn of_case(pointer: u64, stride: u32) {
        let case: u32;
        mov.u32(case, ctaid.y);
        mad.wide.u32(pointer, case, stride, pointer);
    }

    /// Entry `I` of the map at `map`.
    fn entry<const I: usize>(value: u32, map: u64) {
        ld.global.u32(value, [map + 4 * I]);
    }

    fn word(value: u32, base: u64, at: u32) {
        let address: u64;
        mad.wide.u32(address, at, 4, base);
        ld.global.u32(value, [address]);
    }

    fn scalar(value: f32, base: u64, at: u32) {
        let address: u64;
        mad.wide.u32(address, at, 4, base);
        ld.global.f32(value, [address]);
    }

    fn put_scalar(base: u64, at: u32, value: f32) {
        let address: u64;
        mad.wide.u32(address, at, 4, base);
        st.global.f32([address], value);
    }

    /// Where row `row` of a plane of rows of `W` floats at word `plane` begins in the fused
    /// kernels' tiled layout: 32 rows a tile, and in a tile each four columns of its 32 rows one
    /// after the other, so that a warp's 16-byte loads of its rows' columns read 512 bytes in a
    /// run. Column `c` of the row is `32 c - 31 (c % 4)` floats on.
    fn tile_at<const W: usize>(at: u32, plane: u32, row: u32) {
        let (tile, lane): (u32, u32);
        shr.u32(tile, row, 5);
        and.b32(lane, row, 31);
        mad.lo.u32(at, tile, 32 * W, plane);
        mad.lo.u32(at, lane, 4, at);
    }

    /// The word of column `col` of row `row` of a tiled plane of rows of `W` floats at `plane`.
    fn cell<const W: usize>(at: u32, plane: u32, row: u32, col: u32) {
        let (quad, within): (u32, u32);
        tile_at::<W>(at, plane, row);
        shr.u32(quad, col, 2);
        and.b32(within, col, 3);
        mad.lo.u32(at, quad, 128, at);
        add.u32(at, at, within);
    }

    /// The `D` floats from float `P` of row `row` of a tiled plane of rows of `W` floats at word
    /// `plane` of `base`.
    fn get<const W: usize, const P: usize>(v: [f32; D], base: u64, plane: u32, row: u32) {
        let at: u32;
        tile_at::<W>(at, plane, row);
        let address: u64;
        mad.wide.u32(address, at, 4, base);
        for q in 0..D / 4 {
            ld.global
                .v4
                .f32((v[4 * q], v[4 * q + 1], v[4 * q + 2], v[4 * q + 3]), [address + 128 * P + 512 * q]);
        }
    }

    /// Stores `v` where `get` reads it.
    fn put<const W: usize, const P: usize>(base: u64, plane: u32, row: u32, v: [f32; D]) {
        let at: u32;
        tile_at::<W>(at, plane, row);
        let address: u64;
        mad.wide.u32(address, at, 4, base);
        for q in 0..D / 4 {
            st.global
                .v4
                .f32([address + 128 * P + 512 * q], (v[4 * q], v[4 * q + 1], v[4 * q + 2], v[4 * q + 3]));
        }
    }

    /// Where `get_any` and `put_any` find a row: the address of its first four floats, and the
    /// bytes from each four to the next.
    fn row_at(address: u64, step: u64, base: u64, plane: u32, row: u32, tiled: pred) {
        let (at, other): (u32, u32);
        tile_at::<D>(at, plane, row);
        mad.lo.u32(other, row, D, plane);
        selp.b32(at, at, other, tiled);
        mad.wide.u32(address, at, 4, base);
        selp.b64(step, 512, 16, tiled);
    }

    /// Row `row` of a plane of rows of `D` floats at word `plane`: tiled where `tiled`, else the
    /// rows one after the other, as the replay's own kernels lay them out.
    fn get_any(v: [f32; D], base: u64, plane: u32, row: u32, tiled: pred) {
        let (address, step, at): (u64, u64, u64);
        row_at(address, step, base, plane, row, tiled);
        for q in 0..D / 4 {
            mad.lo.u64(at, step, q, address);
            ld.global.v4.f32((v[4 * q], v[4 * q + 1], v[4 * q + 2], v[4 * q + 3]), [at]);
        }
    }

    /// Stores `v` where `get_any` reads it.
    fn put_any(base: u64, plane: u32, row: u32, v: [f32; D], tiled: pred) {
        let (address, step, at): (u64, u64, u64);
        row_at(address, step, base, plane, row, tiled);
        for q in 0..D / 4 {
            mad.lo.u64(at, step, q, address);
            st.global.v4.f32([at], (v[4 * q], v[4 * q + 1], v[4 * q + 2], v[4 * q + 3]));
        }
    }

    /// Row `row` of a plane of rows of `D` floats one after the other at word `plane`.
    fn get_rows(v: [f32; D], base: u64, plane: u32, row: u32) {
        let at: u32;
        mad.lo.u32(at, row, D, plane);
        let address: u64;
        mad.wide.u32(address, at, 4, base);
        for q in 0..D / 4 {
            ld.global
                .v4
                .f32((v[4 * q], v[4 * q + 1], v[4 * q + 2], v[4 * q + 3]), [address + 16 * q]);
        }
    }

    /// Stores row `row` of the `W`-float rows of map entry `I`, from float `P`, if `store`.
    fn keep<const I: usize, const W: usize, const P: usize>(
        store: pred,
        map: u64,
        base: u64,
        row: u32,
        v: [f32; D],
    ) {
        if store {
            let at: u32;
            entry::<I>(at, map);
            put::<W, P>(base, at, row, v);
        }
    }

    /// Whether `flags` has `BIT`.
    fn has<const BIT: u32>(on: pred, flags: u32) {
        let word: u32;
        and.b32(word, flags, BIT);
        setp.ne.u32(on, word, 0);
    }

    /// The sum of `v` that a warp's butterfly over lanes 1, 2, 4, 8 and 16 apart leaves in
    /// each lane, `v[l]` lane `l`'s term: neighbours first, then neighbouring pairs, and so on.
    /// It overwrites `v`.
    fn tree(s: f32, v: [f32; D]) {
        for i in 0..16 {
            add.rn.f32(v[i], v[2 * i], v[2 * i + 1]);
        }
        for i in 0..8 {
            add.rn.f32(v[i], v[2 * i], v[2 * i + 1]);
        }
        for i in 0..4 {
            add.rn.f32(v[i], v[2 * i], v[2 * i + 1]);
        }
        for i in 0..2 {
            add.rn.f32(v[i], v[2 * i], v[2 * i + 1]);
        }
        add.rn.f32(s, v[0], v[1]);
    }

    /// The forward RMS kernel of `Engine` on a row, `out` and `value` maybe the same.
    fn rms(out: [f32; D], value: [f32; D]) {
        let square: [f32; D];
        for i in 0..D {
            fma.rn.f32(square[i], value[i], value[i], 0.0);
        }
        let (s, inverse): (f32, f32);
        tree(s, square);
        fma.rn.f32(s, s, 0.03125, 1e-5);
        sqrt.rn.f32(inverse, s);
        div.rn.f32(inverse, 1.0, inverse);
        for i in 0..D {
            mul.rn.f32(out[i], value[i], inverse);
        }
    }

    /// `x * sigmoid(x)` as the RMS kernel's SiLU computes it.
    fn silu(value: f32, gate: f32, x: f32) {
        let (exponential, denominator): (f32, f32);
        let positive: pred;
        abs.f32(exponential, x);
        mul.rn.f32(exponential, exponential, -1.4426950408889634);
        ex2.approx.ftz.f32(exponential, exponential);
        add.rn.f32(denominator, exponential, 1.0);
        setp.ge.f32(positive, x, 0.0);
        selp.f32(gate, 1.0, exponential, positive);
        div.rn.f32(gate, gate, denominator);
        mul.rn.f32(value, x, gate);
    }

    /// The FFN's activation and RMSNorm: SiLU, or ReLU, then the RMS kernel.
    fn activation<const SILU: bool>(out: [f32; D], pre: [f32; D]) {
        let (value, gate): ([f32; D], f32);
        for i in 0..D {
            if SILU {
                silu(value[i], gate, pre[i]);
            } else {
                max.f32(value[i], pre[i], 0.0);
            }
        }
        rms(out, value);
    }

    /// `acc[j]` for each `j` below `D`: the products of `input` with column `C + j` of the
    /// matrix of rows of `N` floats at float `M` of the layer's weights in shared memory at
    /// `ws`, as `sgemm` adds them.
    fn product<const N: usize, const M: usize, const C: usize>(
        acc: [f32; D],
        input: [f32; D],
        ws: u32,
    ) {
        for j in 0..D {
            mov.f32(acc[j], 0.0);
        }
        let m: [f32; 4];
        for k in 0..D {
            for q in 0..D / 4 {
                ld.shared
                    .v4
                    .f32((m[0], m[1], m[2], m[3]), [ws + 4 * (M + N * k + C + 4 * q)]);
                for e in 0..4 {
                    fma.rn.f32(acc[4 * q + e], input[k], m[e], acc[4 * q + e]);
                }
            }
        }
    }

    /// `product` of `second` where `take`, else of `first`.
    fn choose<const N: usize, const M: usize, const C: usize>(
        acc: [f32; D],
        first: [f32; D],
        second: [f32; D],
        take: pred,
        ws: u32,
    ) {
        for j in 0..D {
            mov.f32(acc[j], 0.0);
        }
        let m: [f32; 4];
        let x: f32;
        for k in 0..D {
            selp.f32(x, second[k], first[k], take);
            for q in 0..D / 4 {
                ld.shared
                    .v4
                    .f32((m[0], m[1], m[2], m[3]), [ws + 4 * (M + N * k + C + 4 * q)]);
                for e in 0..4 {
                    fma.rn.f32(acc[4 * q + e], x, m[e], acc[4 * q + e]);
                }
            }
        }
    }

    /// Whether projection `part` reads the normalized input: all do, or the input parts say so.
    fn reads_normalized<const PART: u32>(take: pred, parts: u32, all: pred, split: pred) {
        let bit: u32;
        shr.u32(bit, parts, PART);
        and.b32(bit, bit, 1);
        setp.ne.u32(take, bit, 0);
        and.pred(take, take, split);
        or.pred(take, take, all);
    }

    /// The projected RMSNorm of one part, the attention kernels' `norm`: by the root of the mean
    /// square where `on`, else by one.
    fn part_norm(v: [f32; D], on: pred) {
        let z: [f32; D];
        for i in 0..D {
            mul.rn.f32(z[i], v[i], v[i]);
            add.rn.f32(z[i], 0.0, z[i]);
        }
        let s: f32;
        tree(s, z);
        mul.rn.f32(s, s, 1.0 / (D as f32));
        add.rn.f32(s, s, 0.00000011920928955078125);
        rsqrt.approx.f32(s, s);
        selp.f32(s, s, 1.0, on);
        for i in 0..D {
            mul.rn.f32(v[i], v[i], s);
        }
    }

    /// `joint_qk`: Q and K both divided by the root of their joint mean square.
    fn joint(q: [f32; D], k: [f32; D]) {
        let square: [f32; D];
        for i in 0..D {
            fma.rn.f32(square[i], q[i], q[i], 0.0);
            fma.rn.f32(square[i], k[i], k[i], square[i]);
        }
        let (s, inverse): (f32, f32);
        tree(s, square);
        fma.rn.f32(s, s, 0.015625, 0.00000011920928955078125);
        sqrt.rn.f32(inverse, s);
        div.rn.f32(inverse, 1.0, inverse);
        for i in 0..D {
            mul.rn.f32(q[i], q[i], inverse);
            mul.rn.f32(k[i], k[i], inverse);
        }
    }

    /// The attention kernels' forward `rotate` of a Q or K row, by the row's cosines and sines.
    fn rotate(v: [f32; D], co: [f32; 16], si: [f32; 16]) {
        let (low, high, z): (f32, f32, f32);
        for c in 0..16 {
            mul.rn.f32(low, v[c], co[c]);
            mul.rn.f32(z, v[c + 16], si[c]);
            neg.f32(z, z);
            add.rn.f32(low, low, z);
            mul.rn.f32(high, v[c + 16], co[c]);
            mul.rn.f32(z, v[c], si[c]);
            add.rn.f32(high, high, z);
            mov.f32(v[c], low);
            mov.f32(v[c + 16], high);
        }
    }

    /// `exp(v - max)` as the attention kernels take it.
    fn exp(v: f32, max: f32) {
        sub.rn.f32(v, v, max);
        mul.rn.f32(v, v, 1.4426950408889634);
        ex2.approx.f32(v, v);
    }

    /// `out`: the replay's attention of a row over its example's first row (`source`, the lane
    /// of the example's first row) and, for the second, over itself too, from the row's Q, K
    /// and V; with the probabilities and the score norm's planes where `PLANES`.
    fn attention<const PLANES: bool>(
        out: [f32; D],
        q: [f32; D],
        k: [f32; D],
        v: [f32; D],
        base: u64,
        map: u64,
        row: u32,
        t: u32,
        source: u32,
        valid: pred,
        rows: u32,
        flags: u32,
        learned: f32,
    ) {
        let (at, order): (u32, u32);
        let second: pred;
        setp.ne.u32(second, t, 0);
        let (gain, visible): (f32, f32);
        add.u32(at, t, 1);
        cvt.rn.f32.u32(visible, at);
        lg2.approx.f32(gain, visible);
        mul.rn.f32(gain, gain, 0.6931471805599453 / (D as f32));

        note("the dot products of Q with the first row's K and with its own");
        let (first, own, peer): (f32, f32, f32);
        let z: [f32; D];
        for i in 0..D {
            shfl.sync.idx.b32(peer, k[i], source, 31, 0xffffffff);
            mul.rn.f32(z[i], q[i], peer);
            add.rn.f32(z[i], 0.0, z[i]);
        }
        tree(first, z);
        for i in 0..D {
            mul.rn.f32(z[i], q[i], k[i]);
            add.rn.f32(z[i], 0.0, z[i]);
        }
        tree(own, z);

        let score: pred;
        has::<SCORE>(score, flags);
        let (max, total, e0, e1, n0, n1, other): (f32, f32, f32, f32, f32, f32, f32);
        mov.f32(max, f32::NEG_INFINITY);
        mov.f32(n0, 0.0);
        mov.f32(n1, 0.0);
        if score {
            bra(normalized_scores);
        }
        note("`ordinary_forward`");
        mul.rn.f32(first, first, gain);
        mul.rn.f32(own, own, gain);
        max.f32(max, max, first);
        max.f32(other, max, own);
        selp.f32(max, other, max, second);
        bra(softmax);
        label(normalized_scores);
        note("`ordinary_score_forward`");
        let (pre, both, negative): (pred, pred, pred);
        let (energy, inverse, scale, lowest, post, a): (f32, f32, f32, f32, f32, f32);
        entry::<SCORE_ORDER>(at, map);
        word(order, base, at);
        setp.ne.u32(pre, order, 0);
        setp.eq.u32(both, order, 2);
        mov.f32(energy, 0.0);
        mov.f32(scale, 1.0);
        mov.f32(lowest, f32::INFINITY);
        if pre {
            mov.f32(scale, learned);
            mul.rn.f32(scale, scale, 1.0);
            mul.rn.f32(scale, scale, gain);
            mul.rn.f32(scale, scale, D as f32);
            sqrt.rn.f32(gain, D as f32);
            div.rn.f32(gain, 1.0, gain);
        }
        mul.rn.f32(first, first, gain);
        max.f32(max, max, first);
        min.f32(a, lowest, first);
        selp.f32(lowest, a, lowest, pre);
        fma.rn.f32(energy, first, first, energy);
        mul.rn.f32(own, own, gain);
        max.f32(other, max, own);
        selp.f32(max, other, max, second);
        min.f32(a, lowest, own);
        and.pred(negative, pre, second);
        selp.f32(lowest, a, lowest, negative);
        fma.rn.f32(a, own, own, energy);
        selp.f32(energy, a, energy, second);
        div.rn.f32(energy, energy, visible);
        add.rn.f32(energy, energy, 0.00001);
        rsqrt.approx.f32(inverse, energy);
        setp.lt.f32(negative, scale, 0.0);
        and.pred(negative, negative, pre);
        selp.f32(max, lowest, max, negative);
        mul.rn.f32(max, max, inverse);
        mul.rn.f32(a, max, scale);
        selp.f32(max, a, max, pre);
        mov.f32(post, 1.0);
        if both {
            note("RMSNorm again on the scaled, normalized visible scores");
            mov.f32(energy, 0.0);
            mul.rn.f32(a, first, inverse);
            mul.rn.f32(a, a, scale);
            fma.rn.f32(energy, a, a, energy);
            mul.rn.f32(a, own, inverse);
            mul.rn.f32(a, a, scale);
            fma.rn.f32(a, a, a, energy);
            selp.f32(energy, a, energy, second);
            div.rn.f32(energy, energy, visible);
            add.rn.f32(energy, energy, 0.00001);
            rsqrt.approx.f32(post, energy);
            mul.rn.f32(max, max, post);
        }
        if PLANES {
            let store: pred;
            mov.pred(store, valid);
            if store {
                entry::<SCORE_INVERSE>(at, map);
                add.u32(at, at, row);
                put_scalar(base, at, inverse);
            }
            and.pred(store, store, both);
            if store {
                entry::<SCORE_INVERSE>(at, map);
                add.u32(at, at, row);
                add.u32(at, at, rows);
                put_scalar(base, at, post);
            }
        }
        mul.rn.f32(n0, first, inverse);
        mul.rn.f32(a, n0, scale);
        selp.f32(first, a, n0, pre);
        mul.rn.f32(a, first, post);
        selp.f32(first, a, first, both);
        mul.rn.f32(n1, own, inverse);
        mul.rn.f32(a, n1, scale);
        selp.f32(own, a, n1, pre);
        mul.rn.f32(a, own, post);
        selp.f32(own, a, own, both);
        label(softmax);
        note("the softmax of the one or two scores, with the replay's normalizer");
        mov.f32(e0, first);
        exp(e0, max);
        mov.f32(e1, own);
        exp(e1, max);
        mov.f32(total, 0.0);
        add.rn.f32(total, total, e0);
        add.rn.f32(other, total, e1);
        selp.f32(total, other, total, second);
        div.rn.f32(e0, e0, total);
        div.rn.f32(e1, e1, total);
        if PLANES {
            let (store, both_keys): (pred, pred);
            mov.pred(store, valid);
            and.pred(both_keys, store, second);
            shl.b32(at, row, 1);
            let pair: u32;
            entry::<PROBABILITIES>(pair, map);
            add.u32(pair, pair, at);
            if store {
                put_scalar(base, pair, e0);
            }
            if both_keys {
                add.u32(pair, pair, 1);
                put_scalar(base, pair, e1);
            }
            and.pred(store, store, score);
            and.pred(both_keys, both_keys, score);
            entry::<SCORES>(pair, map);
            add.u32(pair, pair, at);
            if store {
                put_scalar(base, pair, n0);
            }
            if both_keys {
                add.u32(pair, pair, 1);
                put_scalar(base, pair, n1);
            }
        }
        note("the probabilities' mix of the values, from the first row's value");
        let (value, mix, step): (f32, f32, f32);
        for i in 0..D {
            shfl.sync.idx.b32(value, v[i], source, 31, 0xffffffff);
            sub.rn.f32(z[i], value, value);
            mul.rn.f32(z[i], e0, z[i]);
            add.rn.f32(mix, 0.0, z[i]);
            sub.rn.f32(step, v[i], value);
            mul.rn.f32(step, e1, step);
            add.rn.f32(step, mix, step);
            selp.f32(mix, step, mix, second);
            add.rn.f32(out[i], value, mix);
        }
    }

    /// One layer of `Engine::forward_staged` on the row in `x`, the residual stream: `activate`,
    /// the FFN's down projection, its RMSNorm and the residual sum, the weights in shared memory
    /// at `ws` and its score scale `learned`. With `PLANES`, the layer stops at the down projection and stores
    /// the planes the reverse pass reads, as `activate` leaves them, without changing `x`.
    fn layer<const SILU: bool, const PLANES: bool>(
        x: [f32; D],
        base: u64,
        map: u64,
        ws: u32,
        learned: f32,
        row: u32,
        t: u32,
        source: u32,
        valid: pred,
        rows: u32,
        root_d: f32,
        flags: u32,
    ) {
        let (at, parts, bits): (u32, u32, u32);
        let (on, store, all, split, take): (pred, pred, pred, pred, pred);
        let gain: f32;

        note("the input RMSNorm, and Q, K and V each from the input the case's mask picks");
        let (normalized, q, k, v): ([f32; D], [f32; D], [f32; D], [f32; D]);
        rms(normalized, x);
        if PLANES {
            has::<INPUT>(on, flags);
            and.pred(store, on, valid);
            keep::<NORMALIZED_INPUT, D, 0>(store, map, base, row, normalized);
        }
        has::<ALL_INPUTS>(all, flags);
        has::<SPLIT>(split, flags);
        entry::<INPUT_PARTS>(at, map);
        word(parts, base, at);
        reads_normalized::<0>(take, parts, all, split);
        choose::<QKV, 0, 0>(q, x, normalized, take, ws);
        reads_normalized::<1>(take, parts, all, split);
        choose::<QKV, 0, KEYS>(k, x, normalized, take, ws);
        reads_normalized::<2>(take, parts, all, split);
        choose::<QKV, 0, VALUES>(v, x, normalized, take, ws);
        note("from here `x` holds the attention skip: the normalized input or the raw one");
        has::<SKIP>(on, flags);
        for i in 0..D {
            selp.f32(x[i], normalized[i], x[i], on);
        }
        entry::<NORM_PARTS>(at, map);
        word(bits, base, at);
        let part: pred;
        if PLANES {
            note("a part's projection only where its norm, its own or the joint one, needs it");
            has::<JOINT>(on, flags);
            has::<1>(part, bits);
            or.pred(part, part, on);
            and.pred(part, part, valid);
            keep::<PROJECTIONS, QKV, 0>(part, map, base, row, q);
            has::<2>(part, bits);
            or.pred(part, part, on);
            and.pred(part, part, valid);
            keep::<PROJECTIONS, QKV, KEYS>(part, map, base, row, k);
            has::<4>(part, bits);
            and.pred(part, part, valid);
            keep::<PROJECTIONS, QKV, VALUES>(part, map, base, row, v);
        }

        note("the projected norms, the rotation and the SSMax scale");
        has::<PROJECTED>(on, flags);
        if !on {
            bra(rotation);
        }
        has::<JOINT>(on, flags);
        if on {
            bra(joint_norm);
        }
        has::<1>(part, bits);
        part_norm(q, part);
        has::<2>(part, bits);
        part_norm(k, part);
        bra(values);
        label(joint_norm);
        joint(q, k);
        label(values);
        has::<4>(part, bits);
        part_norm(v, part);
        label(rotation);
        let (co, si): ([f32; 16], [f32; 16]);
        entry::<ROPE>(at, map);
        mad.lo.u32(at, t, 16, at);
        let address: u64;
        mad.wide.u32(address, at, 4, base);
        for q4 in 0..4 {
            ld.global
                .v4
                .f32((co[4 * q4], co[4 * q4 + 1], co[4 * q4 + 2], co[4 * q4 + 3]), [address + 16 * q4]);
            ld.global
                .v4
                .f32((si[4 * q4], si[4 * q4 + 1], si[4 * q4 + 2], si[4 * q4 + 3]), [address + 128 + 16 * q4]);
        }
        rotate(q, co, si);
        rotate(k, co, si);
        if PLANES {
            keep::<ROTATED, QKV, 0>(valid, map, base, row, q);
            keep::<ROTATED, QKV, KEYS>(valid, map, base, row, k);
            keep::<ROTATED, QKV, VALUES>(valid, map, base, row, v);
        }
        has::<NOT_BEFORE>(on, flags);
        if on {
            let s: f32;
            mul.rn.f32(s, learned, root_d);
            for i in 0..D {
                mul.rn.f32(q[i], q[i], s);
            }
        }

        note("the attention, into `q`");
        attention::<PLANES>(
            q, q, k, v, base, map, row, t, source, valid, rows, flags, learned,
        );
        if PLANES {
            keep::<OUTPUT, D, 0>(valid, map, base, row, q);
        }

        note("the output projection, its norms and gain, and the residual sum before the FFN");
        has::<CONTEXT>(on, flags);
        rms(k, q);
        if PLANES {
            and.pred(store, on, valid);
            keep::<CONTEXT_PLANE, D, 0>(store, map, base, row, k);
        }
        for i in 0..D {
            selp.f32(k[i], k[i], q[i], on);
        }
        product::<D, OUT_AT, 0>(v, k, ws);
        has::<WRITE>(on, flags);
        if PLANES {
            and.pred(store, on, valid);
            keep::<WRITE_PLANE, D, 0>(store, map, base, row, v);
        }
        rms(k, v);
        for i in 0..D {
            selp.f32(v[i], k[i], v[i], on);
        }
        has::<SCALED>(on, flags);
        entry::<ATTENTION_GAIN>(at, map);
        scalar(gain, base, at);
        for i in 0..D {
            mul.rn.f32(k[i], v[i], gain);
        }
        if PLANES {
            and.pred(store, on, valid);
            keep::<SCALED_WRITE, D, 0>(store, map, base, row, k);
        }
        rms(k, k);
        for i in 0..D {
            selp.f32(v[i], k[i], v[i], on);
        }
        entry::<SUM_GAIN>(at, map);
        scalar(gain, base, at);
        for i in 0..D {
            fma.rn.f32(k[i], gain, v[i], x[i]);
        }
        has::<SUM>(on, flags);
        if PLANES {
            and.pred(store, on, valid);
            keep::<SUM_PLANE, D, 0>(store, map, base, row, k);
        }
        rms(v, k);
        for i in 0..D {
            selp.f32(k[i], v[i], k[i], on);
        }
        if PLANES {
            keep::<MIDPOINT, D, 0>(valid, map, base, row, k);
        }

        note("the FFN, from the midpoint in `k`");
        product::<D, UP_AT, 0>(v, k, ws);
        if PLANES {
            keep::<PREACTIVATION, D, 0>(valid, map, base, row, v);
        }
        activation::<SILU>(q, v);
        if PLANES {
            keep::<ACTIVATED, D, 0>(valid, map, base, row, q);
        }
        product::<D, DOWN_AT, 0>(v, q, ws);
        if PLANES {
            keep::<DOWN, D, 0>(valid, map, base, row, v);
        } else {
            rms(q, v);
            entry::<DEPTH_GAIN>(at, map);
            scalar(gain, base, at);
            for i in 0..D {
                fma.rn.f32(x[i], gain, q[i], k[i]);
            }
        }
    }

    /// Copies the four matrices of the layer whose map entries are at `block` to shared memory
    /// at `ws`, a share from each thread of the block, and reads the layer's score scale into
    /// `learned`. The block waits at a barrier before it reads them.
    fn stage(ws: u32, learned: f32, base: u64, block: u64) {
        let (w, scale, s): (u32, u32, u32);
        ld.global.u32(w, [block]);
        ld.global.u32(scale, [block + 4]);
        scalar(learned, base, scale);
        mov.u32(s, tid.x);
        mad.lo.u32(w, s, 4, w);
        let address: u64;
        mad.wide.u32(address, w, 4, base);
        mad.lo.u32(s, s, 16, ws);
        let m: [f32; LAYER_WORDS / THREADS];
        for i in 0..LAYER_WORDS / (4 * THREADS) {
            ld.global
                .v4
                .f32((m[4 * i], m[4 * i + 1], m[4 * i + 2], m[4 * i + 3]), [address + 16 * THREADS * i]);
        }
        for i in 0..LAYER_WORDS / (4 * THREADS) {
            st.shared
                .v4
                .f32([s + 16 * THREADS * i], (m[4 * i], m[4 * i + 1], m[4 * i + 2], m[4 * i + 3]));
        }
    }

    /// What every launch starts with: the case's arena, its flags, and this thread's row, its
    /// position in its example and the lane of the example's first row. A thread past `rows`
    /// works on a copy of the last example, and stores nothing.
    fn start(
        base: u64,
        flags: u32,
        row: u32,
        t: u32,
        source: u32,
        valid: pred,
        map: u64,
        rows: u32,
        stride: u32,
    ) {
        of_case(base, stride);
        let (at, lane, size): (u32, u32, u32);
        entry::<FLAGS>(at, map);
        word(flags, base, at);
        mov.u32(row, ctaid.x);
        mov.u32(lane, tid.x);
        mov.u32(size, ntid.x);
        mad.lo.u32(row, row, size, lane);
        and.b32(t, lane, 1);
        and.b32(lane, lane, 31);
        and.b32(source, lane, 30);
        setp.lt.u32(valid, row, rows);
        if !valid {
            sub.u32(row, rows, 2);
            add.u32(row, row, t);
        }
    }

    /// `Model::forward` from the embedding to the copy of the last layer's output, over the
    /// `rows` rows of a pass whose planes the map at `table` gives, with `layers` layers; with
    /// `OUTPUTS`, the embedded rows and each layer's output are stored for the reverse pass.
    ///
    /// Three blocks an SM: two had left its schedulers idle half the time, and four spill too
    /// much.
    #[instances((false, false), (false, true), (true, false), (true, true))]
    #[maxntid(128)]
    #[minnctapersm(3)]
    pub unsafe extern "ptx-kernel" fn forward<const SILU: bool, const OUTPUTS: bool>(
        arena: *mut f32,
        table: *const u32,
        layers: u32,
        rows: u32,
        root_d: f32,
        stride: u32,
    ) {
        let weights: shared<[f32; LAYER_WORDS], 16>;
        let (base, block): (u64, u64);
        let (flags, row, t, source, at, token, layer, plane): (u32, u32, u32, u32, u32, u32, u32, u32);
        let ws: u32;
        let learned: f32;
        let (valid, off, more): (pred, pred, pred);
        mov.u64(base, arena);
        let map: u64;
        mov.u64(map, table);
        start(base, flags, row, t, source, valid, map, rows, stride);
        let word_of_flags: u32;
        and.b32(word_of_flags, flags, ACTIVE);
        setp.eq.u32(off, word_of_flags, 0);
        if off {
            ret();
        }
        let x: [f32; D];
        entry::<TOKENS>(at, map);
        add.u32(at, at, row);
        word(token, base, at);
        entry::<TABLE>(at, map);
        get_rows(x, base, at, token);
        if OUTPUTS {
            keep::<EMBEDDED, D, 0>(valid, map, base, row, x);
        }
        mov.u32(layer, 0);
        add.u64(block, map, 4 * BLOCKS);
        mov.u32(ws, weights);
        note("one buffer of weights, so that three blocks fit an SM: the block waits for all its
            threads to finish the last layer before it stages the next");
        label(next);
        bar.sync(0);
        stage(ws, learned, base, block);
        bar.sync(0);
        layer::<SILU, false>(x, base, map, ws, learned, row, t, source, valid, rows, root_d, flags);
        if OUTPUTS {
            if valid {
                entry::<LAYER_OUTPUTS>(at, map);
                entry::<PLANE>(plane, map);
                mad.lo.u32(at, layer, plane, at);
                put::<D, 0>(base, at, row, x);
            }
        }
        add.u32(layer, layer, 1);
        add.u64(block, block, 4 * BLOCK);
        setp.lt.u32(more, layer, layers);
        if more {
            bra(next);
        }
        let one: f32;
        entry::<ONE>(at, map);
        scalar(one, base, at);
        for i in 0..D {
            mul.rn.f32(x[i], x[i], one);
        }
        note("`hidden` is the replay's, its rows one after the other");
        let tiled: pred;
        setp.ne.u32(tiled, row, row);
        if valid {
            entry::<HIDDEN>(at, map);
            put_any(base, at, row, x, tiled);
        }
    }

    /// The planes of layer `level` that the reverse pass reads, from its input at word `input`
    /// of each case's arena, over the `rows` rows of an update.
    #[instances(false, true)]
    pub unsafe extern "ptx-kernel" fn planes<const SILU: bool>(
        arena: *mut f32,
        table: *const u32,
        level: u32,
        input: u32,
        rows: u32,
        root_d: f32,
        stride: u32,
    ) {
        let weights: shared<[f32; LAYER_WORDS], 16>;
        let (base, block): (u64, u64);
        let (flags, row, t, source, at, ws): (u32, u32, u32, u32, u32, u32);
        let learned: f32;
        let (valid, off): (pred, pred);
        mov.u64(base, arena);
        let map: u64;
        mov.u64(map, table);
        start(base, flags, row, t, source, valid, map, rows, stride);
        let word_of_flags: u32;
        and.b32(word_of_flags, flags, ACTIVE);
        setp.eq.u32(off, word_of_flags, 0);
        if off {
            ret();
        }
        let x: [f32; D];
        get::<D, 0>(x, base, input, row);
        mad.lo.u32(at, level, BLOCK, BLOCKS);
        mad.wide.u32(block, at, 4, map);
        mov.u32(ws, weights);
        stage(ws, learned, base, block);
        bar.sync(0);
        layer::<SILU, true>(x, base, map, ws, learned, row, t, source, valid, rows, root_d, flags);
    }

    /// One step of `tree` in the order its terms arrive: `e`, the terms `2 J` and `2 J + 1`.
    /// After the last, `s` holds the sum. The partial sums `l1` to `l4` are `tree`'s, so the sum
    /// is the same, with fewer of its terms live at once.
    fn push<const J: usize>(
        s: f32,
        l1: [f32; 16],
        l2: [f32; 8],
        l3: [f32; 4],
        l4: [f32; 2],
        e: [f32; 2],
    ) {
        add.rn.f32(l1[J], e[0], e[1]);
        if J % 2 == 1 {
            add.rn.f32(l2[J / 2], l1[J / 2 * 2], l1[J / 2 * 2 + 1]);
        }
        if J % 4 == 3 {
            add.rn.f32(l3[J / 4], l2[J / 4 * 2], l2[J / 4 * 2 + 1]);
        }
        if J % 8 == 7 {
            add.rn.f32(l4[J / 8], l3[J / 8 * 2], l3[J / 8 * 2 + 1]);
        }
        if J == 15 {
            add.rn.f32(s, l4[0], l4[1]);
        }
    }

    /// `tree` of the products `a[i] b[i]`, each a fused multiply-add on +0, as the RMS kernel
    /// takes its terms.
    fn fma_sum(s: f32, a: [f32; D], b: [f32; D]) {
        let (l1, l2, l3, l4, e): ([f32; 16], [f32; 8], [f32; 4], [f32; 2], [f32; 2]);
        for j in 0..16 {
            for h in 0..2 {
                fma.rn.f32(e[h], a[2 * j + h], b[2 * j + h], 0.0);
            }
            push::<j>(s, l1, l2, l3, l4, e);
        }
    }

    /// `tree` of the products `a[i] b[i]`, each rounded and then added to +0, as the attention
    /// kernels take their terms.
    fn mul_sum(s: f32, a: [f32; D], b: [f32; D]) {
        let (l1, l2, l3, l4, e): ([f32; 16], [f32; 8], [f32; 4], [f32; 2], [f32; 2]);
        for j in 0..16 {
            for h in 0..2 {
                mul.rn.f32(e[h], a[2 * j + h], b[2 * j + h]);
                add.rn.f32(e[h], 0.0, e[h]);
            }
            push::<j>(s, l1, l2, l3, l4, e);
        }
    }

    /// `tree` of `fma(c[i], d[i], fma(a[i], b[i], +0))`: `joint_qk`'s terms, a lane's Q
    /// column and then its K column.
    fn joint_sum(s: f32, a: [f32; D], b: [f32; D], c: [f32; D], d: [f32; D]) {
        let (l1, l2, l3, l4, e): ([f32; 16], [f32; 8], [f32; 4], [f32; 2], [f32; 2]);
        for j in 0..16 {
            for h in 0..2 {
                fma.rn.f32(e[h], a[2 * j + h], b[2 * j + h], 0.0);
                fma.rn.f32(e[h], c[2 * j + h], d[2 * j + h], e[h]);
            }
            push::<j>(s, l1, l2, l3, l4, e);
        }
    }

    /// Row `row` of the `W`-float rows of map entry `I`, from float `P`.
    fn fetch<const I: usize, const W: usize, const P: usize>(
        v: [f32; D],
        map: u64,
        base: u64,
        row: u32,
    ) {
        let at: u32;
        entry::<I>(at, map);
        get::<W, P>(v, base, at, row);
    }

    /// Stores `v` where `fetch` reads it.
    fn save<const I: usize, const W: usize, const P: usize>(
        map: u64,
        base: u64,
        row: u32,
        v: [f32; D],
    ) {
        let at: u32;
        entry::<I>(at, map);
        put::<W, P>(base, at, row, v);
    }

    /// Stores `v[0]` to `v[15]` from float `P` of row `row` of the tiled `D`-float rows of map
    /// entry `I`.
    fn save_half<const I: usize, const P: usize>(map: u64, base: u64, row: u32, v: [f32; D]) {
        let at: u32;
        entry::<I>(at, map);
        tile_at::<D>(at, at, row);
        let address: u64;
        mad.wide.u32(address, at, 4, base);
        for q in 0..4 {
            st.global
                .v4
                .f32([address + 128 * P + 512 * q], (v[4 * q], v[4 * q + 1], v[4 * q + 2], v[4 * q + 3]));
        }
    }

    /// The RMS kernel backward on a row: the gradient of `x` from the gradient `g` of its
    /// normalized row. `out` may be `x` or `g`.
    fn rms_back(out: [f32; D], x: [f32; D], g: [f32; D]) {
        let (s, d, inverse, v): (f32, f32, f32, f32);
        fma_sum(s, x, x);
        fma_sum(d, x, g);
        fma.rn.f32(s, s, 0.03125, 1e-5);
        sqrt.rn.f32(inverse, s);
        div.rn.f32(inverse, 1.0, inverse);
        mul.rn.f32(d, d, 0.03125);
        div.rn.f32(d, d, s);
        for i in 0..D {
            neg.f32(v, x[i]);
            fma.rn.f32(v, v, d, g[i]);
            mul.rn.f32(out[i], v, inverse);
        }
    }

    /// The FFN's activation and RMSNorm backward, the RMS kernel's with SiLU or after ReLU: the
    /// gradient of the preactivation `pre` from the gradient `g` of the activated row, into
    /// `out`, which may be `pre` or `g`. As the kernel does, it takes the activation again for
    /// the second pass.
    fn activation_back<const SILU: bool>(out: [f32; D], pre: [f32; D], g: [f32; D]) {
        let (value, other, v, slope): (f32, f32, f32, f32);
        let positive: pred;
        let (s, d, inverse): (f32, f32, f32);
        let (q1, q2, q3, q4, e): ([f32; 16], [f32; 8], [f32; 4], [f32; 2], [f32; 2]);
        let (p1, p2, p3, p4, f): ([f32; 16], [f32; 8], [f32; 4], [f32; 2], [f32; 2]);
        note("`other` holds the SiLU's gate, or the gradient past the ReLU");
        for j in 0..16 {
            for h in 0..2 {
                let i = 2 * j + h;
                if SILU {
                    silu(value, other, pre[i]);
                    fma.rn.f32(f[h], value, g[i], 0.0);
                } else {
                    max.f32(value, pre[i], 0.0);
                    setp.gt.f32(positive, value, 0.0);
                    selp.f32(other, g[i], 0.0, positive);
                    fma.rn.f32(f[h], value, other, 0.0);
                }
                fma.rn.f32(e[h], value, value, 0.0);
            }
            push::<j>(s, q1, q2, q3, q4, e);
            push::<j>(d, p1, p2, p3, p4, f);
        }
        fma.rn.f32(s, s, 0.03125, 1e-5);
        sqrt.rn.f32(inverse, s);
        div.rn.f32(inverse, 1.0, inverse);
        mul.rn.f32(d, d, 0.03125);
        div.rn.f32(d, d, s);
        for i in 0..D {
            if SILU {
                silu(value, other, pre[i]);
                neg.f32(v, value);
                fma.rn.f32(v, v, d, g[i]);
                sub.rn.f32(slope, 1.0, other);
                fma.rn.f32(slope, pre[i], slope, 1.0);
                mul.rn.f32(slope, slope, other);
                mul.rn.f32(v, v, slope);
            } else {
                max.f32(value, pre[i], 0.0);
                setp.gt.f32(positive, value, 0.0);
                selp.f32(other, g[i], 0.0, positive);
                neg.f32(v, value);
                fma.rn.f32(v, v, d, other);
            }
            mul.rn.f32(out[i], v, inverse);
        }
    }

    /// `out[k]` for each `k` below `D`: the products of `g` with row `k` of the matrix of rows of
    /// `D` floats at float `M` of the layer's weights at `ws`, over its columns in order from +0:
    /// `sgemm` of `g` and the matrix's transpose.
    fn product_t<const M: usize>(out: [f32; D], g: [f32; D], ws: u32) {
        for k in 0..D {
            mov.f32(out[k], 0.0);
        }
        let m: [f32; 4];
        for j in 0..D / 4 {
            for k in 0..D {
                ld.shared
                    .v4
                    .f32((m[0], m[1], m[2], m[3]), [ws + 4 * (M + D * k + 4 * j)]);
                for e in 0..4 {
                    fma.rn.f32(out[k], g[4 * j + e], m[e], out[k]);
                }
            }
        }
    }

    /// Adds to `raw[k]` and `normalized[k]` the products of part `PART` of the QKV gradient,
    /// `g`, with the columns of that part in row `k` of the QKV matrix: to `normalized` where
    /// the part reads the normalized input (`take`), else to `raw`; to the other the products
    /// of +0, as `qkv_inputs` leaves it.
    fn product_part<const PART: usize>(
        raw: [f32; D],
        normalized: [f32; D],
        g: [f32; D],
        take: pred,
        ws: u32,
    ) {
        let (m, x, y): ([f32; 4], [f32; 4], [f32; 4]);
        for j in 0..D / 4 {
            for e in 0..4 {
                selp.f32(x[e], 0.0, g[4 * j + e], take);
                selp.f32(y[e], g[4 * j + e], 0.0, take);
            }
            for k in 0..D {
                ld.shared
                    .v4
                    .f32((m[0], m[1], m[2], m[3]), [ws + 4 * (QKV * k + D * PART + 4 * j)]);
                for e in 0..4 {
                    fma.rn.f32(raw[k], x[e], m[e], raw[k]);
                    fma.rn.f32(normalized[k], y[e], m[e], normalized[k]);
                }
            }
        }
    }

    /// The attention kernels' `rotate` backward of a Q or K gradient, by the cosines in `co[0]`
    /// to `co[15]` and the sines in `si[0]` to `si[15]`.
    fn rotate_back(v: [f32; D], co: [f32; D], si: [f32; D]) {
        let (low, high, z): (f32, f32, f32);
        for c in 0..16 {
            mul.rn.f32(low, v[c], co[c]);
            mul.rn.f32(z, v[c + 16], si[c]);
            add.rn.f32(low, low, z);
            mul.rn.f32(high, v[c + 16], co[c]);
            mul.rn.f32(z, v[c], si[c]);
            neg.f32(z, z);
            add.rn.f32(high, high, z);
            mov.f32(v[c], low);
            mov.f32(v[c + 16], high);
        }
    }

    /// The attention kernels' `norm_backward` of one part: the gradient `g` of the normalized
    /// part, into the gradient of the projection `x`, where `on`; else `g` as it is.
    fn part_norm_back(g: [f32; D], x: [f32; D], on: pred) {
        let (e, d, den, inv, radial, parallel, tangent): (f32, f32, f32, f32, f32, f32, f32);
        let positive: pred;
        mul_sum(e, x, x);
        mul_sum(d, x, g);
        mul.rn.f32(e, e, 1.0 / (D as f32));
        mul.rn.f32(d, d, 1.0 / (D as f32));
        setp.gt.f32(positive, e, 0.0);
        selp.f32(den, e, 1.0, positive);
        add.rn.f32(inv, e, 0.00000011920928955078125);
        sqrt.rn.f32(inv, inv);
        div.rn.f32(inv, 1.0, inv);
        mul.rn.f32(radial, inv, inv);
        mul.rn.f32(radial, radial, inv);
        mul.rn.f32(radial, radial, 0.00000011920928955078125);
        for i in 0..D {
            mul.rn.f32(parallel, x[i], d);
            div.rn.f32(parallel, parallel, den);
            sub.rn.f32(tangent, g[i], parallel);
            mul.rn.f32(tangent, tangent, inv);
            mul.rn.f32(parallel, parallel, radial);
            add.rn.f32(tangent, tangent, parallel);
            selp.f32(g[i], tangent, g[i], on);
        }
    }

    /// `joint_qk` backward: the gradients `gq`, `gk` of the jointly divided Q and K, into the
    /// gradients of the projections `q`, `k`.
    fn joint_back(gq: [f32; D], gk: [f32; D], q: [f32; D], k: [f32; D]) {
        let (s, d, inverse, v): (f32, f32, f32, f32);
        joint_sum(s, q, q, k, k);
        joint_sum(d, q, gq, k, gk);
        fma.rn.f32(s, s, 0.015625, 0.00000011920928955078125);
        sqrt.rn.f32(inverse, s);
        div.rn.f32(inverse, 1.0, inverse);
        mul.rn.f32(d, d, 0.015625);
        div.rn.f32(d, d, s);
        for i in 0..D {
            neg.f32(v, q[i]);
            fma.rn.f32(v, v, d, gq[i]);
            mul.rn.f32(gq[i], v, inverse);
            neg.f32(v, k[i]);
            fma.rn.f32(v, v, d, gk[i]);
            mul.rn.f32(gk[i], v, inverse);
        }
    }

    /// `ordinary_attention::query_backward` or, with the case's score norm,
    /// `ordinary_score_backward::query_backward`, up to the score gradients: those of the row
    /// `row` for its example's first key, `ds0`, and for its own, `ds1` (a second row's only),
    /// with its probabilities `p0`, `p1`, from the gradient `dy` of its attention output. Where
    /// the norm comes before the SSMax scale, it stores the row's score scale gradient. `v0`
    /// and `v1` are scratch.
    fn scores_back(
        ds0: f32,
        ds1: f32,
        p0: f32,
        p1: f32,
        dy: [f32; D],
        v0: [f32; D],
        v1: [f32; D],
        base: u64,
        map: u64,
        input: u32,
        row: u32,
        t: u32,
        rows: u32,
        flags: u32,
        learned: f32,
    ) {
        let (at, order, first_row): (u32, u32, u32);
        let second: pred;
        setp.ne.u32(second, t, 0);
        sub.u32(first_row, row, t);
        let (gain, visible, s0, s1, total, z, w): (f32, f32, f32, f32, f32, f32, f32);
        add.u32(at, t, 1);
        cvt.rn.f32.u32(visible, at);
        lg2.approx.f32(gain, visible);
        mul.rn.f32(gain, gain, 0.6931471805599453 / (D as f32));

        note("each key's dot product of `dy` with its value less the first row's");
        get::<QKV, VALUES>(v0, base, input, first_row);
        get::<QKV, VALUES>(v1, base, input, row);
        for i in 0..D {
            sub.rn.f32(v1[i], v1[i], v0[i]);
            sub.rn.f32(v0[i], v0[i], v0[i]);
        }
        mul_sum(s0, dy, v0);
        mul_sum(s1, dy, v1);
        entry::<PROBABILITIES>(at, map);
        mad.lo.u32(at, row, 2, at);
        scalar(p0, base, at);
        add.u32(at, at, 1);
        scalar(p1, base, at);
        mov.f32(total, 0.0);
        mul.rn.f32(z, p0, s0);
        add.rn.f32(total, total, z);
        mul.rn.f32(z, p1, s1);
        add.rn.f32(z, total, z);
        selp.f32(total, z, total, second);

        let score: pred;
        has::<SCORE>(score, flags);
        if score {
            bra(score_back);
        }
        note("`ordinary_attention::query_backward`");
        sub.rn.f32(ds0, s0, total);
        mul.rn.f32(ds0, ds0, p0);
        mul.rn.f32(ds0, ds0, gain);
        sub.rn.f32(ds1, s1, total);
        mul.rn.f32(ds1, ds1, p1);
        mul.rn.f32(ds1, ds1, gain);
        bra(scored);

        label(score_back);
        note("`ordinary_score_backward::query_backward`");
        let (pre, both): (pred, pred);
        let (factor, unit, post, radial, projection, inverse, n0, n1, a): (
            f32, f32, f32, f32, f32, f32, f32, f32, f32,
        );
        entry::<SCORE_ORDER>(at, map);
        word(order, base, at);
        setp.ne.u32(pre, order, 0);
        setp.eq.u32(both, order, 2);
        mov.f32(factor, 0.0);
        if pre {
            mul.rn.f32(factor, gain, D as f32);
            mul.rn.f32(factor, factor, 1.0);
            mul.rn.f32(gain, learned, factor);
            sqrt.rn.f32(a, D as f32);
            div.rn.f32(gain, gain, a);
        }
        mov.f32(unit, 0.0);
        mov.f32(post, 1.0);
        mov.f32(radial, 1.0);
        entry::<SCORE_INVERSE>(at, map);
        add.u32(at, at, row);
        scalar(inverse, base, at);
        add.u32(at, at, rows);
        if both {
            scalar(post, base, at);
            mul.rn.f32(unit, learned, factor);
            mul.rn.f32(unit, unit, post);
            mul.rn.f32(radial, 0.00001, post);
            mul.rn.f32(radial, radial, post);
            mul.rn.f32(radial, radial, post);
        }
        entry::<SCORES>(at, map);
        mad.lo.u32(at, row, 2, at);
        scalar(n0, base, at);
        add.u32(at, at, 1);
        scalar(n1, base, at);
        note("the projection of the score gradient on the normalized scores");
        mov.f32(projection, 0.0);
        sub.rn.f32(ds0, s0, total);
        mul.rn.f32(ds0, ds0, p0);
        fma.rn.f32(projection, ds0, n0, projection);
        sub.rn.f32(ds1, s1, total);
        mul.rn.f32(ds1, ds1, p1);
        fma.rn.f32(a, ds1, n1, projection);
        selp.f32(projection, a, projection, second);
        note("each key's score gradient through the norm, as the third pass takes it");
        for key in 0..2 {
            if key == 0 {
                mov.f32(w, n0);
                mov.f32(z, ds0);
            } else {
                mov.f32(w, n1);
                mov.f32(z, ds1);
            }
            mov.f32(a, z);
            div.rn.f32(z, projection, visible);
            mul.rn.f32(z, z, w);
            if both {
                mul.rn.f32(w, z, unit);
                mul.rn.f32(w, w, unit);
                sub.rn.f32(a, a, w);
                mul.rn.f32(a, a, post);
                mul.rn.f32(z, z, radial);
            }
            sub.rn.f32(a, a, z);
            mul.rn.f32(a, a, inverse);
            if key == 0 {
                mul.rn.f32(ds0, a, gain);
            } else {
                mul.rn.f32(ds1, a, gain);
            }
        }
        mul.rn.f32(z, projection, factor);
        mul.rn.f32(a, z, radial);
        selp.f32(z, a, z, both);
        if pre {
            entry::<SCALE_GRADIENT>(at, map);
            add.u32(at, at, row);
            put_scalar(base, at, z);
        }
        label(scored);
    }

    /// `Model::backward`'s work on layer `level` for each row, after `planes` of the layer:
    /// from the gradient of the layer's output at word `incoming` to that of its input, which
    /// goes to word `outgoing`, added to +0 where `accumulate` is not zero, as `Model::backward`
    /// adds it to a cleared plane. Bits 0 and 1 of `layouts` say that the incoming and the
    /// outgoing planes are tiled; else their rows lie one after the other. On the way it stores
    /// the planes that `reduce` reads. The rows are a multiple of 32, so that a warp's rows are
    /// all the update's or none.
    ///
    /// Four blocks an SM, as many as the weights in shared memory allow: the kernel waits on
    /// memory more than it computes, and the warps of a fourth block hide more of that than the
    /// few registers it spills cost.
    #[instances(false, true)]
    #[maxntid(128)]
    #[minnctapersm(4)]
    pub unsafe extern "ptx-kernel" fn reverse<const SILU: bool>(
        arena: *mut f32,
        table: *const u32,
        level: u32,
        input: u32,
        incoming: u32,
        outgoing: u32,
        accumulate: u32,
        layouts: u32,
        rows: u32,
        root_d: f32,
        stride: u32,
    ) {
        let weights: shared<[f32; LAYER_WORDS], 16>;
        let (base, block, map): (u64, u64, u64);
        let (flags, row, t, source, at, ws): (u32, u32, u32, u32, u32, u32);
        let (valid, off, on, second, part): (pred, pred, pred, pred, pred);
        let (learned, gain, one, z): (f32, f32, f32, f32);
        mov.u64(base, arena);
        mov.u64(map, table);
        start(base, flags, row, t, source, valid, map, rows, stride);
        and.b32(at, flags, ACTIVE);
        setp.eq.u32(off, at, 0);
        if off {
            ret();
        }
        mad.lo.u32(at, level, BLOCK, BLOCKS);
        mad.wide.u32(block, at, 4, map);
        mov.u32(ws, weights);
        stage(ws, learned, base, block);
        bar.sync(0);
        note("whole warps past the update's rows, which only staged their part of the weights");
        if !valid {
            ret();
        }

        let (a, b, c, d): ([f32; D], [f32; D], [f32; D], [f32; D]);
        let (tiled_in, tiled_out): (pred, pred);
        and.b32(at, layouts, 1);
        setp.ne.u32(tiled_in, at, 0);
        and.b32(at, layouts, 2);
        setp.ne.u32(tiled_out, at, 0);
        note("the FFN: its residual gain, the RMSNorm of its write, its down and up projections");
        get_any(a, base, incoming, row, tiled_in);
        entry::<DEPTH_GAIN>(at, map);
        scalar(gain, base, at);
        for i in 0..D {
            mul.rn.f32(a[i], a[i], gain);
        }
        fetch::<DOWN, D, 0>(b, map, base, row);
        rms_back(a, b, a);
        save::<DOWN_GRADIENT, D, 0>(map, base, row, a);
        product_t::<DOWN_AT>(b, a, ws);
        fetch::<PREACTIVATION, D, 0>(a, map, base, row);
        activation_back::<SILU>(a, a, b);
        save::<UP_GRADIENT, D, 0>(map, base, row, a);
        product_t::<UP_AT>(b, a, ws);
        get_any(a, base, incoming, row, tiled_in);
        for i in 0..D {
            add.rn.f32(b[i], b[i], a[i]);
        }
        note("the norms of the sum, of the scaled write and of the write, and the write's gain;
            the sum's gradient waits in the outgoing row for the skip");
        note("each norm's plane is read only where the case takes that norm");
        has::<SUM>(on, flags);
        if on {
            bra(sum_norm);
        }
        entry::<ONE>(at, map);
        scalar(one, base, at);
        for i in 0..D {
            mul.rn.f32(b[i], b[i], one);
        }
        bra(summed);
        label(sum_norm);
        fetch::<SUM_PLANE, D, 0>(a, map, base, row);
        rms_back(b, a, b);
        label(summed);
        put_any(base, outgoing, row, b, tiled_out);
        has::<SCALED>(on, flags);
        if !on {
            bra(scaled_norm);
        }
        fetch::<SCALED_WRITE, D, 0>(a, map, base, row);
        rms_back(b, a, b);
        label(scaled_norm);
        entry::<ATTENTION_GAIN>(at, map);
        scalar(gain, base, at);
        for i in 0..D {
            mul.rn.f32(b[i], b[i], gain);
        }
        has::<WRITE>(on, flags);
        if !on {
            bra(write_norm);
        }
        fetch::<WRITE_PLANE, D, 0>(a, map, base, row);
        rms_back(b, a, b);
        label(write_norm);
        save::<OUTPUT_GRADIENT, D, 0>(map, base, row, b);
        product_t::<OUT_AT>(a, b, ws);
        has::<CONTEXT>(on, flags);
        if !on {
            bra(context_norm);
        }
        fetch::<OUTPUT, D, 0>(b, map, base, row);
        rms_back(a, b, a);
        label(context_norm);

        note("the attention, from the rotated Q, K and V: the attention's own input but for the
            SSMax scale of Q, which the key gradient applies again");
        let (score_input, partner, first_row, other_row, bits): (u32, u32, u32, u32, u32);
        entry::<ROTATED>(score_input, map);
        let (ds0, ds1, p0, p1): (f32, f32, f32, f32);
        scores_back(
            ds0, ds1, p0, p1, a, b, c, base, map, score_input, row, t, rows, flags, learned,
        );
        setp.ne.u32(second, t, 0);
        add.u32(partner, source, 1);
        sub.u32(first_row, row, t);
        or.b32(other_row, row, 1);
        entry::<NORM_PARTS>(at, map);
        word(bits, base, at);
        let projected: pred;
        has::<PROJECTED>(projected, flags);

        note("`key_backward`'s value gradient: the row's probability for its own query and, for
            a first row, the second's; then its projected norm");
        let (p_own, p_peer, peer): (f32, f32, f32);
        selp.f32(p_own, p1, p0, second);
        shfl.sync.idx.b32(p_peer, p0, partner, 31, 0xffffffff);
        for i in 0..D {
            mul.rn.f32(z, p_own, a[i]);
            add.rn.f32(b[i], 0.0, z);
            shfl.sync.idx.b32(peer, a[i], partner, 31, 0xffffffff);
            mul.rn.f32(z, p_peer, peer);
            add.rn.f32(z, b[i], z);
            selp.f32(b[i], b[i], z, second);
            add.rn.f32(b[i], 0.0, b[i]);
        }
        has::<4>(part, bits);
        if !part {
            bra(value_norm);
        }
        fetch::<PROJECTIONS, QKV, VALUES>(c, map, base, row);
        part_norm_back(b, c, part);
        label(value_norm);
        save::<QKV_GRADIENT, QKV, VALUES>(map, base, row, b);

        note("Q's gradient from the keys' score gradients, kept before the SSMax scale");
        get::<QKV, KEYS>(c, base, score_input, first_row);
        for i in 0..D {
            mul.rn.f32(z, ds0, c[i]);
            add.rn.f32(a[i], 0.0, z);
        }
        get::<QKV, KEYS>(c, base, score_input, row);
        for i in 0..D {
            mul.rn.f32(z, ds1, c[i]);
            add.rn.f32(z, a[i], z);
            selp.f32(a[i], z, a[i], second);
        }
        has::<NOT_BEFORE>(on, flags);
        keep::<QUERY_GRADIENT, D, 0>(on, map, base, row, a);
        mul.rn.f32(gain, learned, root_d);
        for i in 0..D {
            mul.rn.f32(z, a[i], gain);
            selp.f32(a[i], z, a[i], on);
        }

        note("`key_backward`'s key gradient: this row as the key of its own query and, for a
            first row, of the second's");
        let (ds_own, ds_peer): (f32, f32);
        selp.f32(ds_own, ds1, ds0, second);
        shfl.sync.idx.b32(ds_peer, ds0, partner, 31, 0xffffffff);
        get::<QKV, 0>(c, base, score_input, row);
        for i in 0..D {
            mul.rn.f32(z, c[i], gain);
            selp.f32(c[i], z, c[i], on);
            mul.rn.f32(z, ds_own, c[i]);
            add.rn.f32(b[i], 0.0, z);
        }
        get::<QKV, 0>(c, base, score_input, other_row);
        for i in 0..D {
            mul.rn.f32(z, c[i], gain);
            selp.f32(c[i], z, c[i], on);
            mul.rn.f32(z, ds_peer, c[i]);
            add.rn.f32(z, b[i], z);
            selp.f32(b[i], b[i], z, second);
        }

        note("the terms of the frequency gradient, from the rotated Q and K and their gradients,
            each band's in place of the band's real part");
        let w: f32;
        fetch::<ROTATED, QKV, 0>(c, map, base, row);
        for band in 0..16 {
            mul.rn.f32(z, c[band], a[band + 16]);
            mul.rn.f32(w, c[band + 16], a[band]);
            sub.rn.f32(c[band], z, w);
        }
        save_half::<FREQUENCY_TERMS, 0>(map, base, row, c);
        fetch::<ROTATED, QKV, KEYS>(c, map, base, row);
        for band in 0..16 {
            mul.rn.f32(z, c[band], b[band + 16]);
            mul.rn.f32(w, c[band + 16], b[band]);
            sub.rn.f32(c[band], z, w);
        }
        save_half::<FREQUENCY_TERMS, 16>(map, base, row, c);
        note("the rotation, by the row's cosines and sines");
        entry::<ROPE>(at, map);
        mad.lo.u32(at, t, 16, at);
        let address: u64;
        mad.wide.u32(address, at, 4, base);
        for q in 0..4 {
            ld.global
                .v4
                .f32((c[4 * q], c[4 * q + 1], c[4 * q + 2], c[4 * q + 3]), [address + 16 * q]);
            ld.global
                .v4
                .f32((d[4 * q], d[4 * q + 1], d[4 * q + 2], d[4 * q + 3]), [address + 128 + 16 * q]);
        }
        rotate_back(a, c, d);
        rotate_back(b, c, d);

        note("the projected norms of Q and K, each its own or the joint divisor");
        if !projected {
            bra(projected_qk);
        }
        has::<JOINT>(on, flags);
        if on {
            bra(joint_norm);
        }
        has::<1>(part, bits);
        if !part {
            bra(key_norm);
        }
        fetch::<PROJECTIONS, QKV, 0>(c, map, base, row);
        part_norm_back(a, c, part);
        label(key_norm);
        has::<2>(part, bits);
        if !part {
            bra(projected_qk);
        }
        fetch::<PROJECTIONS, QKV, KEYS>(c, map, base, row);
        part_norm_back(b, c, part);
        bra(projected_qk);
        label(joint_norm);
        fetch::<PROJECTIONS, QKV, 0>(c, map, base, row);
        fetch::<PROJECTIONS, QKV, KEYS>(d, map, base, row);
        joint_back(a, b, c, d);
        label(projected_qk);
        save::<QKV_GRADIENT, QKV, 0>(map, base, row, a);
        save::<QKV_GRADIENT, QKV, KEYS>(map, base, row, b);

        note("the QKV projection's input gradient: the raw input's part and the normalized
            input's, each a product of the parts that read it");
        let (all, split, take): (pred, pred, pred);
        let parts: u32;
        has::<ALL_INPUTS>(all, flags);
        has::<SPLIT>(split, flags);
        entry::<INPUT_PARTS>(at, map);
        word(parts, base, at);
        for k in 0..D {
            mov.f32(a[k], 0.0);
            mov.f32(b[k], 0.0);
        }
        reads_normalized::<0>(take, parts, all, split);
        fetch::<QKV_GRADIENT, QKV, 0>(c, map, base, row);
        product_part::<0>(a, b, c, take, ws);
        reads_normalized::<1>(take, parts, all, split);
        fetch::<QKV_GRADIENT, QKV, KEYS>(c, map, base, row);
        product_part::<1>(a, b, c, take, ws);
        reads_normalized::<2>(take, parts, all, split);
        fetch::<QKV_GRADIENT, QKV, VALUES>(c, map, base, row);
        product_part::<2>(a, b, c, take, ws);
        note("the normalized input's part through the input norm: alone, or added to the raw's");
        get::<D, 0>(c, base, input, row);
        rms_back(b, c, b);
        has::<SOME_INPUTS>(on, flags);
        for i in 0..D {
            add.rn.f32(z, a[i], b[i]);
            selp.f32(z, b[i], z, all);
            selp.f32(a[i], z, a[i], on);
        }
        note("the skip: the sum's gradient, through the input norm where the skip reads it");
        get_any(b, base, outgoing, row, tiled_out);
        has::<SKIP>(on, flags);
        rms_back(c, c, b);
        for i in 0..D {
            selp.f32(c[i], c[i], b[i], on);
            add.rn.f32(a[i], a[i], c[i]);
        }
        note("an earlier layer's output gradient: added to the +0 that `clear_adjoint_rows` left");
        setp.ne.u32(on, accumulate, 0);
        for i in 0..D {
            add.rn.f32(z, 0.0, a[i]);
            selp.f32(a[i], z, a[i], on);
        }
        put_any(base, outgoing, row, a, tiled_out);
    }

    /// Threads of a block of `reduce`, and its jobs for each case: the six 32-by-32 tiles of
    /// the layer's weight gradients (Q, K and V of the QKV matrix, then the output, up and down
    /// matrices), the SSMax scale's gradient, the frequency gradient and the score scale's.
    pub const REDUCERS: usize = 256;
    pub const JOBS: usize = 9;
    /// Rows of a chunk of the weight gradients' chains in shared memory, and the floats from a
    /// row there to the next: four more than a row's, so that the 16-byte stores of a tile's
    /// column of rows fall in different banks.
    const CHUNK: usize = 32;
    const PITCH: usize = D + 4;

    /// `acc[2 a + b]`, from +0: the chains over the `rows` rows in order of fused multiply-adds
    /// of `x[row][i0 + a]` and `y[row][j0 + b]`, as `sgemm_tn` adds them; `x` the plane of rows of
    /// `D` floats at word `x`, `y` the columns from `yc` of the plane of rows of `yw` floats at
    /// word `y`. `i0` and `j0` are this thread's: twice `tid.x / 16` and twice `tid.x % 16`. The
    /// chunks go through shared memory at `xs` and `ys`.
    ///
    /// On the way it reads the same columns of the plane at word `other`, and `zero[a]` is what
    /// the chains of column `i0 + a` of that plane with +0 would give: +0 while the column is
    /// finite, for +0 plus either zero is +0, and NaN once it holds an infinity or a NaN: the
    /// GPU gives the same NaN from either, and so does the sum with it. The 32 words at `flags`
    /// in shared memory carry the columns' news between the threads.
    fn chains(
        acc: [f32; 4],
        zero: [f32; 2],
        base: u64,
        x: u32,
        other: u32,
        y: u32,
        yw: u32,
        yc: u32,
        rows: u32,
        xs: u32,
        ys: u32,
        flags: u32,
    ) {
        let (t, r, c, at, row, fx, fy, xr, yr): (u32, u32, u32, u32, u32, u32, u32, u32, u32);
        let address: u64;
        let (vx, vy, vo, e): ([f32; 4], [f32; 4], [f32; 4], [f32; 4]);
        let (fa, fb): ([f32; 2], [f32; 2]);
        let (more, finite): (pred, pred);
        for i in 0..4 {
            mov.f32(acc[i], 0.0);
            mov.f32(e[i], 0.0);
        }
        mov.u32(t, tid.x);
        note("the flags start clear; the chunks' barriers order this before any thread sets one");
        setp.lt.u32(more, t, 32);
        if more {
            mad.lo.u32(at, t, 4, flags);
            st.shared.u32([at], 0);
        }
        and.b32(r, t, 31);
        shr.u32(c, t, 5);
        shl.b32(c, c, 2);
        note("where this thread stages its four floats of a chunk, and reads its two of each row");
        mad.lo.u32(fx, r, 4 * PITCH, xs);
        mad.lo.u32(fx, c, 4, fx);
        mad.lo.u32(fy, r, 4 * PITCH, ys);
        mad.lo.u32(fy, c, 4, fy);
        shr.u32(xr, t, 4);
        mad.lo.u32(xr, xr, 8, xs);
        and.b32(yr, t, 15);
        mad.lo.u32(yr, yr, 8, ys);
        note("a chunk is a tile: thread `t` loads four floats `t` fours into it, the four
            columns from `4 (t / 32)` of its row `t % 32`");
        mov.u32(row, 0);
        label(chunk);
        mad.lo.u32(at, row, D, x);
        mad.lo.u32(at, t, 4, at);
        mad.wide.u32(address, at, 4, base);
        ld.global.v4.f32((vx[0], vx[1], vx[2], vx[3]), [address]);
        mad.lo.u32(at, row, yw, y);
        mad.lo.u32(at, yc, 32, at);
        mad.lo.u32(at, t, 4, at);
        mad.wide.u32(address, at, 4, base);
        ld.global.v4.f32((vy[0], vy[1], vy[2], vy[3]), [address]);
        mad.lo.u32(at, row, D, other);
        mad.lo.u32(at, t, 4, at);
        mad.wide.u32(address, at, 4, base);
        ld.global.v4.f32((vo[0], vo[1], vo[2], vo[3]), [address]);
        note("`v - v` is +0 for a finite `v` and NaN else, and a NaN stays");
        for i in 0..4 {
            sub.rn.f32(vo[i], vo[i], vo[i]);
            add.rn.f32(e[i], e[i], vo[i]);
        }
        st.shared.v4.f32([fx], (vx[0], vx[1], vx[2], vx[3]));
        st.shared.v4.f32([fy], (vy[0], vy[1], vy[2], vy[3]));
        bar.sync(0);
        for s in 0..CHUNK {
            ld.shared.v2.f32((fa[0], fa[1]), [xr + 4 * PITCH * s]);
            ld.shared.v2.f32((fb[0], fb[1]), [yr + 4 * PITCH * s]);
            for a in 0..2 {
                for b in 0..2 {
                    fma.rn.f32(acc[2 * a + b], fa[a], fb[b], acc[2 * a + b]);
                }
            }
        }
        bar.sync(0);
        add.u32(row, row, CHUNK);
        setp.lt.u32(more, row, rows);
        if more {
            bra(chunk);
        }
        note("a thread that met a value that is not finite in column `c + i` sets its flag");
        for i in 0..4 {
            setp.eq.f32(finite, e[i], 0.0);
            if !finite {
                add.u32(at, c, i);
                mad.lo.u32(at, at, 4, flags);
                st.shared.u32([at], 1);
            }
        }
        bar.sync(0);
        let (flag, nan): (u32, f32);
        mov.f32(nan, 0.0);
        div.rn.f32(nan, nan, nan);
        shr.u32(at, t, 4);
        shl.b32(at, at, 1);
        mad.lo.u32(at, at, 4, flags);
        for a in 0..2 {
            ld.shared.u32(flag, [at + 4 * a]);
            setp.eq.u32(finite, flag, 0);
            selp.f32(zero[a], 0.0, nan, finite);
        }
    }

    /// `Model::backward`'s sums over the rows of an update for layer `level`, after `reverse`:
    /// the layer's weight gradients, its SSMax or score scale's gradient and its part of the
    /// frequency gradient, which it adds to the earlier layers' unless `reset`. Each in the
    /// order of the replay's kernel: `sgemm_tn`, `ssmax::backward`, `position_backward` and
    /// `frequency_backward`. The rows are a multiple of `CHUNK`.
    pub unsafe extern "ptx-kernel" fn reduce(
        arena: *mut f32,
        table: *const u32,
        level: u32,
        input: u32,
        reset: u32,
        rows: u32,
        root_d: f32,
        stride: u32,
    ) {
        let tiles: shared<[f32; 2 * CHUNK * PITCH], 16>;
        let nonfinite: shared<[u32; 32], 4>;
        let (base, map, address): (u64, u64, u64);
        let (flags, job, at, layer, shift, scale, x, y, yw, yc, w, xs, ys, t, lane, i0, j0, other): (
            u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32,
        );
        let (off, on, zero, all, split, take, more, lead, first_thread): (
            pred, pred, pred, pred, pred, pred, pred, pred, pred,
        );
        mov.u64(base, arena);
        mov.u64(map, table);
        of_case(base, stride);
        entry::<FLAGS>(at, map);
        word(flags, base, at);
        and.b32(at, flags, ACTIVE);
        setp.eq.u32(off, at, 0);
        if off {
            ret();
        }
        mov.u32(job, ctaid.x);
        mov.u32(t, tid.x);
        and.b32(lane, t, 31);
        setp.eq.u32(lead, lane, 0);
        setp.eq.u32(first_thread, t, 0);
        mad.lo.u32(at, level, BLOCK, BLOCKS);
        mad.wide.u32(address, at, 4, map);
        ld.global.u32(layer, [address]);
        ld.global.u32(scale, [address + 4]);
        entry::<GRADIENT_SHIFT>(shift, map);
        let (sum, value, angle, peer): (f32, f32, f32, f32);
        let acc: [f32; 4];
        setp.lt.u32(on, job, 6);
        if on {
            bra(weights);
        }
        setp.eq.u32(on, job, 7);
        if on {
            bra(frequency);
        }
        setp.eq.u32(on, job, 8);
        if on {
            bra(position);
        }

        note("the SSMax scale: lane `l` of the first warp chains column `l` of the query's gradient");
        has::<NOT_BEFORE>(on, flags);
        setp.lt.u32(more, t, 32);
        and.pred(on, on, more);
        not.pred(off, on);
        if off {
            ret();
        }
        let (g8, q8): ([f32; 8], [f32; 8]);
        let (gp, qp): (u32, u32);
        entry::<QUERY_GRADIENT>(gp, map);
        entry::<ROTATED>(qp, map);
        mov.f32(sum, 0.0);
        mov.u32(at, 0);
        label(ssmax_rows);
        for k in 0..8 {
            add.u32(w, at, k);
            cell::<D>(x, gp, w, lane);
            scalar(g8[k], base, x);
            cell::<QKV>(x, qp, w, lane);
            scalar(q8[k], base, x);
        }
        for k in 0..8 {
            fma.rn.f32(sum, g8[k], q8[k], sum);
        }
        add.u32(at, at, 8);
        setp.lt.u32(more, at, rows);
        if more {
            bra(ssmax_rows);
        }
        for bit in 0..5 {
            shfl.sync.bfly.b32(peer, sum, 1 << bit, 31, 0xffffffff);
            add.rn.f32(sum, sum, peer);
        }
        if lead {
            mul.rn.f32(sum, sum, root_d);
            add.u32(at, scale, shift);
            put_scalar(base, at, sum);
        }
        ret();

        label(position);
        note("the score scale: the rows' gradients added in order");
        has::<BEFORE>(on, flags);
        and.pred(on, on, first_thread);
        not.pred(off, on);
        if off {
            ret();
        }
        entry::<SCALE_GRADIENT>(gp, map);
        mov.f32(sum, 0.0);
        mov.u32(at, 0);
        label(position_rows);
        for k in 0..8 {
            add.u32(x, gp, at);
            add.u32(x, x, k);
            scalar(g8[k], base, x);
        }
        for k in 0..8 {
            add.rn.f32(sum, sum, g8[k]);
        }
        add.u32(at, at, 8);
        setp.lt.u32(more, at, rows);
        if more {
            bra(position_rows);
        }
        add.u32(at, scale, shift);
        put_scalar(base, at, sum);
        ret();

        label(frequency);
        note("warp `w` takes bands `2 w` and `2 w + 1`; lane `l` chains the terms `l`, `l + 32`, ...:
            part `l % 2` of rows `l / 2`, `l / 2 + 16`, ...");
        let (band, part, first, fp, ap): (u32, u32, u32, u32, u32);
        let (accumulate, inside): (pred, pred);
        setp.eq.u32(accumulate, reset, 0);
        and.pred(accumulate, accumulate, lead);
        shr.u32(band, t, 5);
        shl.b32(band, band, 1);
        and.b32(part, lane, 1);
        shr.u32(first, lane, 1);
        entry::<FREQUENCY_TERMS>(fp, map);
        entry::<ANGLES>(ap, map);
        and.b32(at, first, 1);
        mad.lo.u32(ap, at, 16, ap);
        add.u32(ap, ap, band);
        let count: u32;
        mov.u32(count, 0);
        label(frequency_band);
            scalar(angle, base, ap);
            mov.f32(sum, 0.0);
            mov.u32(at, first);
            note("eight of the lane's rows a step, all loaded before the chain takes them; past
                the update's rows a step reads its last row again and adds nothing");
            let last: u32;
            sub.u32(last, rows, 1);
            label(frequency_rows);
            mad.lo.u32(w, part, 16, band);
            for k in 0..8 {
                add.u32(y, at, 16 * k);
                min.u32(y, y, last);
                cell::<D>(x, fp, y, w);
                scalar(g8[k], base, x);
            }
            for k in 0..8 {
                add.u32(y, at, 16 * k);
                setp.lt.u32(inside, y, rows);
                fma.rn.f32(value, g8[k], angle, sum);
                selp.f32(sum, value, sum, inside);
            }
            add.u32(at, at, 128);
            setp.lt.u32(more, at, rows);
            if more {
                bra(frequency_rows);
            }
            for bit in 0..5 {
                shfl.sync.bfly.b32(peer, sum, 1 << bit, 31, 0xffffffff);
                add.rn.f32(sum, sum, peer);
            }
            entry::<ALPHA_GRADIENT>(x, map);
            add.u32(x, x, band);
            mov.f32(value, 0.0);
            if accumulate {
                scalar(value, base, x);
            }
            if lead {
                add.rn.f32(sum, value, sum);
                put_scalar(base, x, sum);
            }
            add.u32(band, band, 1);
            add.u32(ap, ap, 1);
        add.u32(count, count, 1);
        setp.lt.u32(more, count, 2);
        if more {
            bra(frequency_band);
        }
        ret();

        label(weights);
        note("a 32-by-32 tile of a weight gradient: its plane of inputs and of output gradients");
        mov.u32(xs, tiles);
        add.u32(ys, xs, 4 * CHUNK * PITCH);
        shr.u32(i0, t, 4);
        shl.b32(i0, i0, 1);
        and.b32(j0, t, 15);
        shl.b32(j0, j0, 1);
        has::<ALL_INPUTS>(all, flags);
        has::<SPLIT>(split, flags);
        setp.lt.u32(on, job, 3);
        not.pred(zero, on);
        if zero {
            bra(square);
        }
        note("the QKV matrix: part `job` of its columns");
        entry::<INPUT_PARTS>(at, map);
        word(w, base, at);
        shr.u32(w, w, job);
        and.b32(w, w, 1);
        setp.ne.u32(take, w, 0);
        and.pred(take, take, split);
        or.pred(take, take, all);
        note("a split matrix's part reads one input, and its chains of the other input with +0, which
            the replay adds, come from that input's scan");
        entry::<NORMALIZED_INPUT>(at, map);
        selp.u32(x, at, input, take);
        selp.u32(other, input, at, take);
        entry::<QKV_GRADIENT>(y, map);
        mov.u32(yw, QKV);
        shl.b32(yc, job, 5);
        mov.u32(w, QKV);
        mov.pred(more, split);
        bra(passes);

        label(square);
        note("the output, up and down matrices");
        mov.u32(yw, D);
        mov.u32(yc, 0);
        mov.u32(x, 0);
        mov.u32(y, 0);
        setp.eq.u32(on, job, 3);
        if on {
            has::<CONTEXT>(more, flags);
            entry::<CONTEXT_PLANE>(x, map);
            entry::<OUTPUT>(at, map);
            selp.u32(x, x, at, more);
            entry::<OUTPUT_GRADIENT>(y, map);
            add.u32(layer, layer, OUT_AT);
        }
        setp.eq.u32(on, job, 4);
        if on {
            entry::<MIDPOINT>(x, map);
            entry::<UP_GRADIENT>(y, map);
            add.u32(layer, layer, UP_AT);
        }
        setp.eq.u32(on, job, 5);
        if on {
            entry::<ACTIVATED>(x, map);
            entry::<DOWN_GRADIENT>(y, map);
            add.u32(layer, layer, DOWN_AT);
        }
        mov.u32(w, D);
        setp.ne.u32(more, t, t);
        mov.u32(other, x);

        note("one chain of the tile, and for a split QKV matrix, the other input's added, in
            either order the same bits: `linear_backward`, `weight_gradient` and `add`");
        label(passes);
        let zeros: [f32; 2];
        let flags_at: u32;
        mov.u32(flags_at, nonfinite);
        chains(acc, zeros, base, x, other, y, yw, yc, rows, xs, ys, flags_at);
        if more {
            for a in 0..2 {
                for b in 0..2 {
                    add.rn.f32(acc[2 * a + b], acc[2 * a + b], zeros[a]);
                }
            }
        }

        label(store);
        note("element (i0 + a, j0 + b) of the tile, of a matrix of rows of `w` floats");
        add.u32(layer, layer, shift);
        add.u32(layer, layer, yc);
        for a in 0..2 {
            for b in 0..2 {
                add.u32(at, i0, a);
                mad.lo.u32(at, at, w, layer);
                add.u32(at, at, j0);
                add.u32(at, at, b);
                put_scalar(base, at, acc[2 * a + b]);
            }
        }
    }
}

use super::layout::{Layout, Planes, WIDTH};
use super::model::Block;
use crate::engine::Result;
use device::*;

/// The map of the pass over `planes`, for cases of `layout` with the layers of `blocks` and the
/// LeRoPE offsets at parameter `alpha`. The kernels read rows and weights 16 bytes at a time, so
/// each must start at a multiple of four words.
pub(super) fn map(
    layout: &Layout,
    planes: &Planes,
    blocks: &[Block],
    alpha: usize,
) -> Result<Vec<u32>> {
    let l = layout;
    let mut map = vec![0; BLOCKS + BLOCK * blocks.len()];
    let (p, r) = (planes, &l.reverse);
    let entries = [
        (FLAGS, l.flags),
        (NORM_PARTS, l.norm_parts),
        (INPUT_PARTS, l.input_parts),
        (SCORE_ORDER, l.score_order),
        (ATTENTION_GAIN, l.attention_gain),
        (SUM_GAIN, l.sum_gain),
        (DEPTH_GAIN, l.depth_gain),
        (ONE, l.one),
        (ANGLES, l.angles),
        (GRADIENT_SHIFT, l.gradient - l.values),
        (ALPHA_GRADIENT, l.gradient + alpha),
        (SCALE_GRADIENT, r.scale_gradient),
    ];
    let aligned = [
        (ROPE, l.rope),
        (TABLE, l.table_rows),
        (TOKENS, p.inputs),
        (EMBEDDED, p.embedded),
        (LAYER_OUTPUTS, p.output_of(0)),
        (HIDDEN, p.hidden),
        (NORMALIZED_INPUT, p.normalized_input),
        (PROJECTIONS, p.qkv),
        (ROTATED, p.rotated),
        (PROBABILITIES, p.probabilities),
        (SCORES, p.scores),
        (SCORE_INVERSE, p.score_inverse),
        (OUTPUT, p.output),
        (CONTEXT_PLANE, p.context),
        (WRITE_PLANE, p.write),
        (SCALED_WRITE, p.scaled_write),
        (SUM_PLANE, p.sum),
        (MIDPOINT, p.midpoint),
        (PREACTIVATION, p.preactivation),
        (ACTIVATED, p.activated),
        (DOWN, p.normalized_write),
        (DOWN_GRADIENT, r.down_gradient),
        (UP_GRADIENT, r.up_gradient),
        (OUTPUT_GRADIENT, r.output_gradient),
        (QKV_GRADIENT, r.qkv_gradient),
        (QUERY_GRADIENT, r.query_gradient),
        (FREQUENCY_TERMS, r.frequency_terms),
    ];
    let square = WIDTH * WIDTH;
    if blocks.iter().any(|b| {
        (b.output, b.up, b.down) != (b.qkv + 3 * square, b.qkv + 4 * square, b.qkv + 5 * square)
    }) {
        return Err("the fused kernels need a layer's four matrices one after the other".into());
    }
    let weights = (blocks.iter().enumerate()).map(|(layer, b)| (BLOCKS + BLOCK * layer, l.values + b.qkv));
    let scales = (blocks.iter().enumerate())
        .map(|(layer, b)| (BLOCKS + BLOCK * layer + 1, l.values + b.score_scales));
    let aligned: Vec<_> = aligned.into_iter().chain(weights).collect();
    if aligned.iter().any(|&(_, at)| at % 4 != 0) {
        return Err("a buffer of the fused kernels is not 16-byte aligned".into());
    }
    if !p.rows.is_multiple_of(32) {
        return Err("the fused kernels' planes hold whole tiles of 32 rows".into());
    }
    let plane = (PLANE, p.rows * WIDTH);
    for (entry, at) in entries.into_iter().chain(aligned).chain(scales).chain([plane]) {
        map[entry] = u32::try_from(at)?;
    }
    Ok(map)
}
