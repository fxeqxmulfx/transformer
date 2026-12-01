//! Prototype of the BF16 forward pass on tensor cores.
#[kernite_macros::kernels]
pub mod kernels {
    pub const P: usize = 97;
    pub const W: usize = 32;
    pub const E: usize = P * W;
    const ALL: u32 = 0xffffffff;

    const NUMERATOR: u32 = 1 << 0;
    const DENOMINATOR: u32 = 1 << 1;
    const FFN_INPUT: u32 = 1 << 2;
    const SKIP: u32 = 1 << 3;
    const PRE_RELU: u32 = 1 << 4;
    const BRANCH: u32 = 1 << 5;
    const HIDDEN: u32 = 1 << 6;
    const CLASS: u32 = 1 << 7;
    const LOGITS: u32 = 1 << 8;
    const DOWN_OUTPUT: u32 = 1 << 9;
    const POST_ADD: u32 = 1 << 10;
    const OPERAND_SUM: u32 = 1 << 11;
    const USE_SILU: u32 = 1 << 12;
    const AFTER_GAIN: u32 = 1 << 13;
    const NO_GAIN: u32 = 1 << 14;
    /// Set in a mask once its slot has finished.
    pub const DONE: u32 = 1 << 31;

    /// Floats of the two operand tables of a slot: numerator, then denominator.
    pub const TABLE: usize = 2 * P * W;
    /// Words of the class keys of a slot: 13 blocks of eight classes, for the lanes, by four words.
    pub const KEY_WORDS: usize = 13 * 32 * 4;
    /// Words of the weight fragments of one layer: four blocks of eight columns.
    pub const LAYER_WORDS: usize = 4 * 32 * 4;
    /// Equations in a block of `score`.
    pub const SCORE_ROWS: usize = 128;
    pub const SCORE_WARPS: usize = 4;

    const RELU: u32 = 0;
    const LEAKY_RELU: u32 = 1;
    const RELU6: u32 = 2;
    const RELU_SQUARED: u32 = 3;
    const ELU: u32 = 4;
    const SELU: u32 = 5;
    const GELU: u32 = 6;
    const SILU: u32 = 7;
    const TANH: u32 = 8;
    const SIGMOID: u32 = 9;
    const SOFTPLUS: u32 = 10;
    const SOFTSIGN: u32 = 11;
    const HARD_TANH: u32 = 12;
    const HARD_SIGMOID: u32 = 13;
    const HARD_SWISH: u32 = 14;
    const MISH: u32 = 15;
    const SINE: u32 = 16;
    const GAUSSIAN: u32 = 17;
    const ABS: u32 = 18;
    const LINEAR: u32 = 19;
    const SITU: u32 = 20;

    fn exp_e(y: f32, x: f32) {
        mul.rn.f32(y, x, 1.4426950408889634);
        ex2.approx.f32(y, y);
    }

    fn sigmoid(y: f32, x: f32) {
        let z: f32;
        neg.f32(z, x);
        exp_e(z, z);
        add.rn.f32(z, z, 1.0);
        rcp.approx.f32(y, z);
    }

    fn softplus(y: f32, x: f32) {
        exp_e(y, x);
        add.rn.f32(y, y, 1.0);
        lg2.approx.f32(y, y);
        mul.rn.f32(y, y, 0.6931471805599453);
    }

    /// The function value or its derivative at the normalized preactivation.
    fn activation_value<const BACK: bool, const KIND: u32>(y: f32, x: f32) {
        let (a, b, c): (f32, f32, f32);
        let (pos, inside): (pred, pred);
        if KIND == RELU {
            if BACK {
                setp.gt.f32(pos, x, 0.0);
                selp.f32(y, 1.0, 0.0, pos);
            } else {
                max.f32(y, x, 0.0);
            }
        }
        if KIND == LEAKY_RELU {
            setp.gt.f32(pos, x, 0.0);
            if BACK {
                selp.f32(y, 1.0, 0.01, pos);
            } else {
                mul.rn.f32(a, x, 0.01);
                selp.f32(y, x, a, pos);
            }
        }
        if KIND == RELU6 {
            if BACK {
                setp.gt.f32(pos, x, 0.0);
                setp.lt.f32(inside, x, 6.0);
                and.pred(pos, pos, inside);
                selp.f32(y, 1.0, 0.0, pos);
            } else {
                max.f32(y, x, 0.0);
                min.f32(y, y, 6.0);
            }
        }
        if KIND == RELU_SQUARED {
            max.f32(a, x, 0.0);
            if BACK {
                add.rn.f32(y, a, a);
            } else {
                mul.rn.f32(y, a, a);
            }
        }
        if KIND == ELU {
            setp.gt.f32(pos, x, 0.0);
            exp_e(a, x);
            if BACK {
                selp.f32(y, 1.0, a, pos);
            } else {
                sub.rn.f32(a, a, 1.0);
                selp.f32(y, x, a, pos);
            }
        }
        if KIND == SELU {
            setp.gt.f32(pos, x, 0.0);
            exp_e(a, x);
            if BACK {
                mul.rn.f32(a, a, 1.7580993408);
                selp.f32(y, 1.0507009874, a, pos);
            } else {
                sub.rn.f32(a, a, 1.0);
                mul.rn.f32(a, a, 1.7580993408);
                mul.rn.f32(b, x, 1.0507009874);
                selp.f32(y, b, a, pos);
            }
        }
        if KIND == GELU {
            // GELU with the tanh approximation.
            mul.rn.f32(a, x, x);
            fma.rn.f32(b, a, 0.044715, 1.0);
            mul.rn.f32(b, b, x);
            mul.rn.f32(b, b, 0.7978845608);
            tanh.approx.f32(b, b);
            fma.rn.f32(c, b, 0.5, 0.5);
            if BACK {
                fma.rn.f32(a, a, 0.134145, 1.0);
                mul.rn.f32(a, a, 0.3989422804);
                mul.rn.f32(b, b, b);
                sub.rn.f32(b, 1.0, b);
                mul.rn.f32(a, a, b);
                fma.rn.f32(y, a, x, c);
            } else {
                mul.rn.f32(y, c, x);
            }
        }
        if KIND == SILU {
            sigmoid(a, x);
            mul.rn.f32(y, x, a);
            if BACK {
                sub.rn.f32(b, 1.0, a);
                fma.rn.f32(y, y, b, a);
            }
        }
        if KIND == TANH {
            tanh.approx.f32(y, x);
            if BACK {
                mul.rn.f32(y, y, y);
                sub.rn.f32(y, 1.0, y);
            }
        }
        if KIND == SIGMOID {
            sigmoid(y, x);
            if BACK {
                sub.rn.f32(a, 1.0, y);
                mul.rn.f32(y, y, a);
            }
        }
        if KIND == SOFTPLUS {
            if BACK {
                sigmoid(y, x);
            } else {
                softplus(y, x);
            }
        }
        if KIND == SOFTSIGN {
            abs.f32(a, x);
            add.rn.f32(a, a, 1.0);
            rcp.approx.f32(a, a);
            if BACK {
                mul.rn.f32(y, a, a);
            } else {
                mul.rn.f32(y, a, x);
            }
        }
        if KIND == HARD_TANH {
            if BACK {
                abs.f32(a, x);
                setp.lt.f32(pos, a, 1.0);
                selp.f32(y, 1.0, 0.0, pos);
            } else {
                max.f32(y, x, -1.0);
                min.f32(y, y, 1.0);
            }
        }
        if KIND == HARD_SIGMOID {
            if BACK {
                abs.f32(a, x);
                setp.lt.f32(pos, a, 3.0);
                selp.f32(y, 0.1666666667, 0.0, pos);
            } else {
                fma.rn.f32(y, x, 0.1666666667, 0.5);
                max.f32(y, y, 0.0);
                min.f32(y, y, 1.0);
            }
        }
        if KIND == HARD_SWISH {
            if BACK {
                fma.rn.f32(y, x, 0.3333333333, 0.5);
                setp.le.f32(pos, x, -3.0);
                selp.f32(y, 0.0, y, pos);
                setp.ge.f32(pos, x, 3.0);
                selp.f32(y, 1.0, y, pos);
            } else {
                fma.rn.f32(a, x, 0.1666666667, 0.5);
                max.f32(a, a, 0.0);
                min.f32(a, a, 1.0);
                mul.rn.f32(y, x, a);
            }
        }
        if KIND == MISH {
            softplus(a, x);
            tanh.approx.f32(a, a);
            if BACK {
                sigmoid(b, x);
                mul.rn.f32(c, a, a);
                sub.rn.f32(c, 1.0, c);
                mul.rn.f32(c, c, b);
                fma.rn.f32(y, x, c, a);
            } else {
                mul.rn.f32(y, x, a);
            }
        }
        if KIND == SINE {
            if BACK {
                cos.approx.f32(y, x);
            } else {
                sin.approx.f32(y, x);
            }
        }
        if KIND == GAUSSIAN {
            mul.rn.f32(a, x, x);
            neg.f32(a, a);
            exp_e(y, a);
            if BACK {
                mul.rn.f32(a, x, -2.0);
                mul.rn.f32(y, y, a);
            }
        }
        if KIND == ABS {
            if BACK {
                setp.gt.f32(pos, x, 0.0);
                selp.f32(y, 1.0, 0.0, pos);
                setp.lt.f32(pos, x, 0.0);
                selp.f32(y, -1.0, y, pos);
            } else {
                abs.f32(y, x);
            }
        }
        if KIND == SITU {
            mul.rn.f32(a, x, 0.25);
            tanh.approx.f32(a, a);
            mul.rn.f32(c, a, 4.0);
            sigmoid(b, x);
            mul.rn.f32(y, c, b);
            if BACK {
                mul.rn.f32(a, a, a);
                sub.rn.f32(a, 1.0, a);
                mul.rn.f32(a, a, b);
                sub.rn.f32(b, 1.0, b);
                fma.rn.f32(y, y, b, a);
            }
        }
        if KIND == LINEAR {
            if BACK {
                mov.f32(y, 1.0);
            } else {
                mov.f32(y, x);
            }
        }
    }

    fn scalar_case<const BACK: bool, const KIND: u32>(y: f32, x: f32, kind: u32) {
        let other: pred;
        setp.ne.u32(other, kind, KIND);
        if other {
            bra.uni(done);
        }
        activation_value::<BACK, KIND>(y, x);
        label(done);
    }

    fn activation<const BACK: bool>(y: f32, x: f32, kind: u32) {
        if BACK {
            mov.f32(y, 1.0);
        } else {
            mov.f32(y, x);
        }
        for id in 0..21 {
            scalar_case::<BACK, { id }>(y, x, kind);
        }
    }

    /// Dispatch once per tile, keeping coordinate loops free of tests on the activation ID.
    fn activation_case<const BACK: bool, const KIND: u32>(y: [f32; 32], x: [f32; 32], kind: u32) {
        let other: pred;
        setp.ne.u32(other, kind, KIND);
        if other {
            bra.uni(done);
        }
        for j in 0..32 {
            let value: f32;
            activation_value::<BACK, KIND>(value, x[j]);
            if BACK {
                mul.rn.f32(y[j], y[j], value);
            } else {
                mov.f32(y[j], value);
            }
        }
        label(done);
    }

    fn activation_tile<const BACK: bool>(y: [f32; 32], x: [f32; 32], kind: u32) {
        if !BACK {
            for j in 0..32 {
                mov.f32(y[j], x[j]);
            }
        }
        for id in 0..21 {
            activation_case::<BACK, { id }>(y, x, kind);
        }
    }

    /// A normalized real GLU, or its adjoint. SiTU-GLU caps the up branch at 25.
    #[instances(false, true)]
    pub unsafe extern "ptx-kernel" fn gate<const BACK: bool>(
        dst: *mut f32,
        dup: *mut f32,
        gate: *const f32,
        up: *const f32,
        upstream: *const f32,
        count: u32,
        kind: u32,
    ) {
        let (block, thread, size, i): (u32, u32, u32, u32);
        mov.u32(block, ctaid.x);
        mov.u32(thread, tid.x);
        mov.u32(size, ntid.x);
        mad.lo.u32(i, block, size, thread);
        let past: pred;
        setp.ge.u32(past, i, count);
        if past {
            ret();
        }
        let (ptr, off): (u64, u64);
        mul.wide.u32(off, i, 4);
        let (g, u, value, du): (f32, f32, f32, f32);
        add.u64(ptr, gate, off);
        ld.global.f32(g, [ptr]);
        add.u64(ptr, up, off);
        ld.global.f32(u, [ptr]);
        activation::<false>(value, g, kind);
        let capped: pred;
        setp.eq.u32(capped, kind, SITU);
        mov.f32(du, 1.0);
        if capped {
            mul.rn.f32(u, u, 0.04);
            tanh.approx.f32(u, u);
            if BACK {
                mul.rn.f32(du, u, u);
                sub.rn.f32(du, 1.0, du);
            }
            mul.rn.f32(u, u, 25.0);
        }
        if BACK {
            let (d, dg): (f32, f32);
            add.u64(ptr, upstream, off);
            ld.global.f32(d, [ptr]);
            activation::<true>(dg, g, kind);
            mul.rn.f32(dg, dg, u);
            mul.rn.f32(dg, dg, d);
            mul.rn.f32(du, du, value);
            mul.rn.f32(du, du, d);
            add.u64(ptr, dup, off);
            st.global.f32([ptr], du);
            mov.f32(value, dg);
        } else {
            mul.rn.f32(value, value, u);
        }
        add.u64(ptr, dst, off);
        st.global.f32([ptr], value);
    }

    /// The sum over the quad of lanes, whose halves of 64 bits go through the shuffle apart.
    fn quad_sum64(x: f64) {
        let (low, high, other_low, other_high): (u32, u32, u32, u32);
        let peer: f64;
        for b in 0..2 {
            mov.b64((low, high), x);
            shfl.sync.bfly.b32(other_low, low, 1 << b, 31, ALL);
            shfl.sync.bfly.b32(other_high, high, 1 << b, 31, ALL);
            mov.b64(peer, (other_low, other_high));
            add.rn.f64(x, x, peer);
        }
    }

    /// The reciprocal RMS of a row of FP64 sums, as FP32: `sum` is its sum of squares.
    fn inverse64(inv: f32, sum: f64, mean: f32) {
        let wide: f64;
        cvt.f64.f32(wide, mean);
        fma.rn.f64(sum, sum, wide, 0.00001f64);
        sqrt.rn.f64(sum, sum);
        div.rn.f64(sum, 1f64, sum);
        cvt.rn.f32.f64(inv, sum);
    }

    fn rescued<const KIND: u32>(u: f32, x: f32) {
        if KIND == LINEAR {
            mov.f32(u, x);
        } else {
            activated::<{ KIND == SILU }>(u, x);
        }
    }

    /// Replace the reciprocal RMS of the rows whose squares overflowed FP32, where the reciprocal
    /// square root of infinity is 0, by the one of their sum in FP64, which every finite row fits. The
    /// sum is of 8 channels of `x`, and with `PAIR` of `y`, under the activation `KIND`. `mean` is the
    /// reciprocal of the width. Rows that fit keep their bits.
    fn rescue_rows<const PAIR: bool, const KIND: u32>(
        inv: [f32; 4],
        x: [f32; 32],
        y: [f32; 32],
        mean: f32,
    ) {
        let lost: [pred; 4];
        let (some, any): (pred, pred);
        for r in 0..4 {
            setp.eq.f32(lost[r], inv[r], 0.0);
        }
        or.pred(some, lost[0], lost[1]);
        or.pred(some, some, lost[2]);
        or.pred(some, some, lost[3]);
        vote.sync.any.pred(any, some, ALL);
        if !any {
            bra.uni(rows_fit);
        }
        for r in 0..4 {
            let (sum, wide): (f64, f64);
            let kept: f32;
            mov.f64(sum, 0f64);
            for m in 0..8 {
                let u: f32;
                rescued::<{ KIND }>(u, x[8 * r + m]);
                cvt.f64.f32(wide, u);
                fma.rn.f64(sum, wide, wide, sum);
                if PAIR {
                    let v: f32;
                    rescued::<{ KIND }>(v, y[8 * r + m]);
                    cvt.f64.f32(wide, v);
                    fma.rn.f64(sum, wide, wide, sum);
                }
            }
            quad_sum64(sum);
            inverse64(kept, sum, mean);
            selp.f32(inv[r], kept, inv[r], lost[r]);
        }
        label(rows_fit);
    }

    /// The same for the one row of a thread, which the words of E are: 32 channels of `v`.
    fn rescue_word(inv: f32, v: [f32; 32], mean: f32) {
        let lost: pred;
        let (sum, wide): (f64, f64);
        setp.eq.f32(lost, inv, 0.0);
        if lost {
            mov.f64(sum, 0f64);
            for j in 0..32 {
                cvt.f64.f32(wide, v[j]);
                fma.rn.f64(sum, wide, wide, sum);
            }
            inverse64(inv, sum, mean);
        }
    }

    /// The reciprocal RMS of the lane's four rows. Inactive channels are zero and the mean
    /// divides by the active width.
    fn quad_norm(inv: [f32; 4], x: [f32; 32], channel_mean: f32) {
        let s: [f32; 4];
        let peer: f32;
        for r in 0..4 {
            mul.rn.f32(s[r], x[8 * r], x[8 * r]);
            for m in 1..8 {
                fma.rn.f32(s[r], x[8 * r + m], x[8 * r + m], s[r]);
            }
        }
        for b in 0..2 {
            for r in 0..4 {
                shfl.sync.bfly.b32(peer, s[r], 1 << b, 31, ALL);
                add.rn.f32(s[r], s[r], peer);
            }
        }
        for r in 0..4 {
            fma.rn.f32(s[r], s[r], channel_mean, 0.00001);
            rsqrt.approx.f32(inv[r], s[r]);
        }
        rescue_rows::<false, { LINEAR }>(inv, x, x, channel_mean);
    }

    /// One RMS denominator for the two 32-column tiles of an inner row.
    fn quad_norm_pair(inv: [f32; 4], x: [f32; 32], y: [f32; 32]) {
        for r in 0..4 {
            let (sum, peer): (f32, f32);
            mov.f32(sum, 0.0);
            for m in 0..8 {
                fma.rn.f32(sum, x[8 * r + m], x[8 * r + m], sum);
                fma.rn.f32(sum, y[8 * r + m], y[8 * r + m], sum);
            }
            for b in 0..2 {
                shfl.sync.bfly.b32(peer, sum, 1 << b, 31, ALL);
                add.rn.f32(sum, sum, peer);
            }
            fma.rn.f32(sum, sum, 1.0 / 64.0, 0.00001);
            rsqrt.approx.f32(inv[r], sum);
        }
        let mean: f32;
        mov.f32(mean, 1.0 / 64.0);
        rescue_rows::<true, { LINEAR }>(inv, x, y, mean);
    }

    fn scale_rows(x: [f32; 32], scale: [f32; 4]) {
        for r in 0..4 {
            for m in 0..8 {
                mul.rn.f32(x[8 * r + m], x[8 * r + m], scale[r]);
            }
        }
    }

    /// The same for the lane's two rows of eight classes by channel and class, over the 97 classes
    /// of the four lanes. The lane's 26 entries of a row include padding that is zero.
    fn logits_norm(inv: [f32; 2], z: [f32; 52]) {
        let s: [f32; 2];
        let peer: f32;
        for h in 0..2 {
            mul.rn.f32(s[h], z[26 * h], z[26 * h]);
            for q in 1..26 {
                fma.rn.f32(s[h], z[26 * h + q], z[26 * h + q], s[h]);
            }
        }
        for b in 0..2 {
            for h in 0..2 {
                shfl.sync.bfly.b32(peer, s[h], 1 << b, 31, ALL);
                add.rn.f32(s[h], s[h], peer);
            }
        }
        for h in 0..2 {
            fma.rn.f32(s[h], s[h], 1.0 / (P as f32), 0.00001);
            rsqrt.approx.f32(inv[h], s[h]);
        }
        // As `rescue_rows` for scores whose squares overflow.
        let lost: [pred; 2];
        let (some, any): (pred, pred);
        for h in 0..2 {
            setp.eq.f32(lost[h], inv[h], 0.0);
        }
        or.pred(some, lost[0], lost[1]);
        vote.sync.any.pred(any, some, ALL);
        if !any {
            bra.uni(scores_fit);
        }
        for h in 0..2 {
            let (sum, wide): (f64, f64);
            let (kept, mean): (f32, f32);
            mov.f64(sum, 0f64);
            for q in 0..26 {
                cvt.f64.f32(wide, z[26 * h + q]);
                fma.rn.f64(sum, wide, wide, sum);
            }
            quad_sum64(sum);
            mov.f32(mean, 1.0 / (P as f32));
            inverse64(kept, sum, mean);
            selp.f32(inv[h], kept, inv[h], lost[h]);
        }
        label(scores_fit);
    }

    /// The fragments of `m16n8k16` for the lane's two sets of 16 rows: entry `8 s + 4 b + i` has
    /// pair `i` of the channels of block `b`. The rows are multiplied by `scale`.
    fn fragments(a: [bf16x2; 16], x: [f32; 32], scale: [f32; 4]) {
        for s in 0..2 {
            for kb in 0..2 {
                for i in 0..4 {
                    let r = 2 * s + i % 2;
                    let m = 4 * kb + 2 * (i / 2);
                    let (lo, hi): (f32, f32);
                    mul.rn.f32(lo, x[8 * r + m], scale[r]);
                    mul.rn.f32(hi, x[8 * r + m + 1], scale[r]);
                    cvt.rn.bf16x2.f32(a[8 * s + 4 * kb + i], hi, lo);
                }
            }
        }
    }

    /// `pre[8 r + 2 b + e]` is the row `r` times column `8 b + 2 c + e` of a 32 by 32 matrix.
    /// `a` is the rows of `fragments`, `b` the four blocks of columns of the lane.
    fn products<const ADD: bool>(pre: [f32; 32], a: [bf16x2; 16], b: [bf16x2; 16], zero: f32) {
        for s in 0..2 {
            for nb in 0..4 {
                let d: [f32; 4];
                for h in 0..2 {
                    for e in 0..2 {
                        if ADD {
                            mov.f32(d[2 * h + e], pre[8 * (2 * s + h) + 2 * nb + e]);
                        } else {
                            mov.f32(d[2 * h + e], zero);
                        }
                    }
                }
                mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                    (d[0], d[1], d[2], d[3]),
                    (a[8 * s], a[8 * s + 1], a[8 * s + 2], a[8 * s + 3]),
                    (b[4 * nb], b[4 * nb + 1]),
                    (d[0], d[1], d[2], d[3]),
                );
                mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                    (d[0], d[1], d[2], d[3]),
                    (a[8 * s + 4], a[8 * s + 5], a[8 * s + 6], a[8 * s + 7]),
                    (b[4 * nb + 2], b[4 * nb + 3]),
                    (d[0], d[1], d[2], d[3]),
                );
                for h in 0..2 {
                    for e in 0..2 {
                        mov.f32(pre[8 * (2 * s + h) + 2 * nb + e], d[2 * h + e]);
                    }
                }
            }
        }
    }

    /// The four rows of the lane: their numerator and denominator tables added.
    fn embed(x: [f32; 32], num: u64, den: u64, tok: [u32; 4]) {
        for r in 0..4 {
            let (a, b): (u32, u32);
            let (pa, pb): (u64, u64);
            let v: [f32; 4];
            and.b32(a, tok[r], 255);
            bfe.u32(b, tok[r], 8, 8);
            mad.wide.u32(pa, a, 128, num);
            mad.wide.u32(pb, b, 128, den);
            for q in 0..2 {
                ld.global.v4.f32(
                    (
                        x[8 * r + 4 * q],
                        x[8 * r + 4 * q + 1],
                        x[8 * r + 4 * q + 2],
                        x[8 * r + 4 * q + 3],
                    ),
                    [pa + 16 * q],
                );
                ld.global.v4.f32((v[0], v[1], v[2], v[3]), [pb + 16 * q]);
                for e in 0..4 {
                    add.rn.f32(x[8 * r + 4 * q + e], x[8 * r + 4 * q + e], v[e]);
                }
            }
        }
    }

    /// The four BF16 words of one lane of a layer's matrix or of the keys.
    fn blocks(b: [bf16x2; 16], at: u64) {
        for nb in 0..4 {
            ld.global.v4.b32(
                (b[4 * nb], b[4 * nb + 1], b[4 * nb + 2], b[4 * nb + 3]),
                [at + 512 * nb],
            );
        }
    }

    /// The normalized operand tables and the class keys of every slot. One block per slot, a
    /// thread per word of E.
    #[reqntid(97)]
    pub unsafe extern "ptx-kernel" fn tables(
        tables: *mut f32,
        keys: *mut u32,
        kt: *mut f32,
        params: *const f32,
        masks: *const u32,
        params_bytes: u32,
        channel_mean: f32,
    ) {
        let (word, slot, mask): (u32, u32, u32);
        let (p, row, at): (u64, u64, u64);
        mov.u32(word, tid.x);
        mov.u32(slot, ctaid.x);
        mad.wide.u32(p, slot, 4, masks);
        ld.global.u32(mask, [p]);
        mad.wide.u32(row, slot, params_bytes, params);
        mad.wide.u32(row, word, 4 * W, row);
        let v: [f32; 32];
        for q in 0..8 {
            ld.global.v4.f32(
                (v[4 * q], v[4 * q + 1], v[4 * q + 2], v[4 * q + 3]),
                [row + 16 * q],
            );
        }
        let (s, inv): (f32, f32);
        mul.rn.f32(s, v[0], v[0]);
        for j in 1..32 {
            fma.rn.f32(s, v[j], v[j], s);
        }
        fma.rn.f32(s, s, channel_mean, 0.00001);
        rsqrt.approx.f32(inv, s);
        rescue_word(inv, v, channel_mean);
        let (nv, dv, kv): ([f32; 32], [f32; 32], [f32; 32]);
        let (fn_, fd, fk): (f32, f32, f32);
        let (bits, on): (u32, pred);
        and.b32(bits, mask, NUMERATOR);
        setp.ne.u32(on, bits, 0);
        selp.f32(fn_, inv, 1.0, on);
        and.b32(bits, mask, DENOMINATOR);
        setp.ne.u32(on, bits, 0);
        selp.f32(fd, inv, 1.0, on);
        and.b32(bits, mask, CLASS);
        setp.ne.u32(on, bits, 0);
        selp.f32(fk, inv, 1.0, on);
        for j in 0..32 {
            mul.rn.f32(nv[j], v[j], fn_);
            mul.rn.f32(dv[j], v[j], fd);
            mul.rn.f32(kv[j], v[j], fk);
        }
        note("the operands by lane channel: the numerator, and the denominator after the rotation");
        mad.wide.u32(at, slot, 4 * TABLE, tables);
        mad.wide.u32(at, word, 128, at);
        for c in 0..4 {
            for q in 0..2 {
                let (n, d): ([f32; 4], [f32; 4]);
                for e in 0..4 {
                    let m = 4 * q + e;
                    let ch = 8 * (m / 2) + 2 * c + m % 2;
                    mov.f32(n[e], nv[ch]);
                    if m % 2 == 0 {
                        neg.f32(d[e], dv[ch + 1]);
                    } else {
                        mov.f32(d[e], dv[ch - 1]);
                    }
                }
                st.global
                    .v4
                    .f32([at + 32 * c + 16 * q], (n[0], n[1], n[2], n[3]));
                st.global
                    .v4
                    .f32([at + 4 * P * W + 32 * c + 16 * q], (d[0], d[1], d[2], d[3]));
            }
        }
        note("the class keys in BF16, by the lanes' fragments");
        let (nb, r0, at_key): (u32, u32, u64);
        shr.u32(nb, word, 3);
        and.b32(r0, word, 7);
        mul.lo.u32(nb, nb, 32);
        mad.lo.u32(nb, r0, 4, nb);
        mad.wide.u32(at_key, slot, 4 * KEY_WORDS, keys);
        mad.wide.u32(at_key, nb, 16, at_key);
        for c in 0..4 {
            let k: [bf16x2; 4];
            for i in 0..4 {
                cvt.rn
                    .bf16x2
                    .f32(k[i], kv[2 * c + 8 * i + 1], kv[2 * c + 8 * i]);
            }
            st.global
                .v4
                .b32([at_key + 16 * c], (k[0], k[1], k[2], k[3]));
        }
        note("the same keys in FP32 by class, then lane channel, for the gradient of the readout");
        let kt_at: u64;
        mad.wide.u32(kt_at, slot, 4 * 128 * 32, kt);
        mad.wide.u32(kt_at, word, 128, kt_at);
        for c in 0..4 {
            for q in 0..2 {
                let t: [f32; 4];
                for e in 0..4 {
                    let m = 4 * q + e;
                    let ch = 8 * (m / 2) + 2 * c + m % 2;
                    mov.f32(t[e], kv[ch]);
                }
                st.global
                    .v4
                    .f32([kt_at + 32 * c + 16 * q], (t[0], t[1], t[2], t[3]));
            }
        }
    }

    /// The BF16 fragments of every matrix of every slot. A block has the 128 lane fragments of one
    /// layer of one slot: four blocks of columns by 32 lanes.
    #[reqntid(128)]
    pub unsafe extern "ptx-kernel" fn weights(
        frags: *mut u32,
        params: *const f32,
        params_bytes: u32,
        depth: u32,
    ) {
        let (block, t, nb, lane, c, r0, slot, layer, j): (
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
        let (p, base, out): (u64, u64, u64);
        mov.u32(block, ctaid.x);
        mov.u32(t, tid.x);
        shr.u32(nb, t, 5);
        and.b32(lane, t, 31);
        and.b32(c, lane, 3);
        shr.u32(r0, lane, 2);
        div.u32(slot, block, depth);
        rem.u32(layer, block, depth);
        mad.lo.u32(j, nb, 8, r0);
        mad.wide.u32(base, slot, params_bytes, params);
        add.u64(base, base, 4 * E);
        mad.wide.u32(base, layer, 4 * W * W, base);
        let off: u32;
        mad.lo.u32(off, c, 64, j);
        mad.wide.u32(p, off, 4, base);
        mad.wide.u32(out, block, 4 * LAYER_WORDS, frags);
        mad.wide.u32(out, t, 16, out);
        let w: [bf16x2; 4];
        for i in 0..4 {
            let (lo, hi): (f32, f32);
            ld.global.f32(lo, [p + 4 * 32 * 8 * i]);
            ld.global.f32(hi, [p + 4 * (32 * 8 * i + 32)]);
            cvt.rn.bf16x2.f32(w[i], hi, lo);
        }
        st.global.v4.b32([out], (w[0], w[1], w[2], w[3]));
    }

    /// The same of matrices in the order of the tiles, in which the fragments are as well.
    #[reqntid(128)]
    pub unsafe extern "ptx-kernel" fn tile_fragments(
        frags: *mut u32,
        params: *const f32,
        params_bytes: u32,
        depth: u32,
    ) {
        let (block, t, slot, layer): (u32, u32, u32, u32);
        let (from, to): (u64, u64);
        mov.u32(block, ctaid.x);
        mov.u32(t, tid.x);
        div.u32(slot, block, depth);
        rem.u32(layer, block, depth);
        mad.wide.u32(from, slot, params_bytes, params);
        add.u64(from, from, 4 * E);
        mad.wide.u32(from, layer, 4 * W * W, from);
        mad.wide.u32(from, t, 32, from);
        mad.wide.u32(to, block, 4 * LAYER_WORDS, frags);
        mad.wide.u32(to, t, 16, to);
        let (v, w): ([f32; 8], [bf16x2; 4]);
        for q in 0..2 {
            ld.global.v4.f32(
                (v[4 * q], v[4 * q + 1], v[4 * q + 2], v[4 * q + 3]),
                [from + 16 * q],
            );
        }
        for i in 0..4 {
            cvt.rn.bf16x2.f32(w[i], v[2 * i + 1], v[2 * i]);
        }
        st.global.v4.b32([to], (w[0], w[1], w[2], w[3]));
    }

    /// Whether a bit of the mask is set.
    fn flag<const BIT: u32>(p: pred, mask: u32) {
        let b: u32;
        and.b32(b, mask, BIT);
        setp.ne.u32(p, b, 0);
    }

    /// The multiplier of the FFN write: the residual gain, or 1 in a mask without it.
    fn residual_gain(gain: f32, scale: f32, mask: u32) {
        let off: pred;
        flag::<{ NO_GAIN }>(off, mask);
        selp.f32(gain, 1.0, scale, off);
    }

    /// Whether the mask has the other activation than the instance: the slot is the other's.
    fn other_activation<const SILU_ON: bool>(other: pred, mask: u32) {
        let b: u32;
        and.b32(b, mask, USE_SILU);
        if SILU_ON {
            setp.eq.u32(other, b, 0);
        } else {
            setp.ne.u32(other, b, 0);
        }
    }

    /// Skip columns beyond the budget or between scheduled evaluations.
    fn skip_score(skip: pred, update_at: u32, cap: u32, score_every: u32) {
        let (step, offset): (u32, u32);
        let (over, off_grid, before_cap): (pred, pred, pred);
        add.u32(step, update_at, 1);
        rem.u32(offset, step, score_every);
        setp.gt.u32(over, step, cap);
        setp.ne.u32(off_grid, offset, 0);
        setp.lt.u32(before_cap, step, cap);
        and.pred(off_grid, off_grid, before_cap);
        or.pred(skip, over, off_grid);
    }

    /// The reciprocal RMS over the 64 columns of SiLU of an inner row.
    fn silu_norm_pair(inv: [f32; 4], x: [f32; 32], y: [f32; 32]) {
        for r in 0..4 {
            let (sum, peer): (f32, f32);
            mov.f32(sum, 0.0);
            for m in 0..8 {
                let (u, v): (f32, f32);
                activated::<true>(u, x[8 * r + m]);
                activated::<true>(v, y[8 * r + m]);
                fma.rn.f32(sum, u, u, sum);
                fma.rn.f32(sum, v, v, sum);
            }
            for b in 0..2 {
                shfl.sync.bfly.b32(peer, sum, 1 << b, 31, ALL);
                add.rn.f32(sum, sum, peer);
            }
            fma.rn.f32(sum, sum, 1.0 / 64.0, 0.00001);
            rsqrt.approx.f32(inv[r], sum);
        }
        let mean: f32;
        mov.f32(mean, 1.0 / 64.0);
        rescue_rows::<true, { SILU }>(inv, x, y, mean);
    }

    /// The reciprocal RMS over the 64 rectified columns of an inner row.
    fn relu_norm_pair(inv: [f32; 4], x: [f32; 32], y: [f32; 32]) {
        for r in 0..4 {
            let (sum, peer): (f32, f32);
            mov.f32(sum, 0.0);
            for m in 0..8 {
                let (u, v): (f32, f32);
                max.f32(u, x[8 * r + m], 0.0);
                max.f32(v, y[8 * r + m], 0.0);
                fma.rn.f32(sum, u, u, sum);
                fma.rn.f32(sum, v, v, sum);
            }
            for b in 0..2 {
                shfl.sync.bfly.b32(peer, sum, 1 << b, 31, ALL);
                add.rn.f32(sum, sum, peer);
            }
            fma.rn.f32(sum, sum, 1.0 / 64.0, 0.00001);
            rsqrt.approx.f32(inv[r], sum);
        }
        let mean: f32;
        mov.f32(mean, 1.0 / 64.0);
        rescue_rows::<true, { RELU }>(inv, x, y, mean);
    }

    /// The two Up tiles, normalized over all 64 columns if the mask has it.
    fn projected_up(
        left: [f32; 32],
        right: [f32; 32],
        pre_scale: [f32; 4],
        x: [f32; 32],
        input_scale: [f32; 4],
        layer: u64,
        pre_on: pred,
        zero: f32,
    ) {
        let (a, b): ([bf16x2; 16], [bf16x2; 16]);
        let second: u64;
        add.u64(second, layer, 4 * LAYER_WORDS);
        fragments(a, x, input_scale);
        blocks(b, layer);
        products::<false>(left, a, b, zero);
        blocks(b, second);
        products::<false>(right, a, b, zero);
        for r in 0..4 {
            mov.f32(pre_scale[r], 1.0);
        }
        if !pre_on {
            bra.uni(raw_up);
        }
        quad_norm_pair(pre_scale, left, right);
        scale_rows(left, pre_scale);
        scale_rows(right, pre_scale);
        label(raw_up);
    }

    /// The sigmoid at the preactivation. The reciprocal's argument is at least 1, and an exponential
    /// that flushes to 0 adds nothing to 1, so only a sigmoid under 2^-126, where the preactivation is
    /// under -87, is flushed.
    fn silu_gate(s: f32, x: f32) {
        mul.rn.f32(s, x, -1.4426950408889634);
        ex2.approx.ftz.f32(s, s);
        add.rn.f32(s, s, 1.0);
        rcp.approx.ftz.f32(s, s);
    }

    /// The activation of one value.
    fn activated<const SILU_ON: bool>(y: f32, x: f32) {
        if SILU_ON {
            let s: f32;
            silu_gate(s, x);
            mul.rn.f32(y, x, s);
        } else {
            max.f32(y, x, 0.0);
        }
    }

    fn activate_rows<const SILU_ON: bool>(x: [f32; 32]) {
        for j in 0..32 {
            activated::<SILU_ON>(x[j], x[j]);
        }
    }

    /// The reciprocal RMS over the 64 activated columns of an inner row, if the mask has it.
    fn activation_norm<const SILU_ON: bool>(
        inv: [f32; 4],
        x: [f32; 32],
        y: [f32; 32],
        on: pred,
    ) {
        for r in 0..4 {
            mov.f32(inv[r], 1.0);
        }
        if !on {
            bra.uni(done);
        }
        if SILU_ON {
            silu_norm_pair(inv, x, y);
        } else {
            relu_norm_pair(inv, x, y);
        }
        label(done);
    }

    fn projected_fragments<const SILU_ON: bool>(
        a: [bf16x2; 16],
        x: [f32; 32],
        scale: [f32; 4],
    ) {
        for s in 0..2 {
            for kb in 0..2 {
                for i in 0..4 {
                    let r = 2 * s + i % 2;
                    let m = 4 * kb + 2 * (i / 2);
                    let (lo, hi): (f32, f32);
                    activated::<SILU_ON>(lo, x[8 * r + m]);
                    activated::<SILU_ON>(hi, x[8 * r + m + 1]);
                    mul.rn.f32(lo, lo, scale[r]);
                    mul.rn.f32(hi, hi, scale[r]);
                    cvt.rn.bf16x2.f32(a[8 * s + 4 * kb + i], hi, lo);
                }
            }
        }
    }

    fn down_fragments<const KIND: u32>(a: [bf16x2; 16], x: [f32; 32], scale: [f32; 4]) {
        if KIND == LINEAR {
            fragments(a, x, scale);
        } else {
            projected_fragments::<{ KIND == SILU }>(a, x, scale);
        }
    }

    /// The Down product of the rows, under the activation `KIND`.
    fn projected_down<const KIND: u32>(
        write: [f32; 32],
        left: [f32; 32],
        right: [f32; 32],
        activation_scale: [f32; 4],
        layer: u64,
        zero: f32,
    ) {
        let (a, b): ([bf16x2; 16], [bf16x2; 16]);
        let tile: u64;
        add.u64(tile, layer, 2 * 4 * LAYER_WORDS);
        down_fragments::<{ KIND }>(a, left, activation_scale);
        blocks(b, tile);
        products::<false>(write, a, b, zero);
        add.u64(tile, tile, 4 * LAYER_WORDS);
        down_fragments::<{ KIND }>(a, right, activation_scale);
        blocks(b, tile);
        products::<true>(write, a, b, zero);
    }

    fn projected_residual(
        x: [f32; 32],
        write: [f32; 32],
        skip_scale: [f32; 4],
        scale: f32,
    ) {
        scale_rows(x, skip_scale);
        for j in 0..32 {
            fma.rn.f32(x[j], write[j], scale, x[j]);
        }
    }

    fn normalize_scaled_write(
        added: [f32; 32],
        inv: [f32; 4],
        write: [f32; 32],
        scale: f32,
        channel_mean: f32,
    ) {
        for j in 0..32 {
            mul.rn.f32(added[j], scale, write[j]);
        }
        quad_norm(inv, added, channel_mean);
        scale_rows(added, inv);
    }

    fn normalize_rows(x: [f32; 32], on: pred, channel_mean: f32) {
        if !on {
            bra.uni(done);
        }
        let inv: [f32; 4];
        quad_norm(inv, x, channel_mean);
        scale_rows(x, inv);
        label(done);
    }

    fn projected_forward<const SILU_ON: bool>(
        x: [f32; 32],
        layer: u64,
        scale: f32,
        x_on: pred,
        ffn: pred,
        skip: pred,
        pre_on: pred,
        branch_on: pred,
        down_on: pred,
        gain_on: pred,
        post_on: pred,
        zero: f32,
        channel_mean: f32,
    ) {
        let (left, right, write): ([f32; 32], [f32; 32], [f32; 32]);
        let (input_scale, pre_scale, activation_scale, down_scale): (
            [f32; 4],
            [f32; 4],
            [f32; 4],
            [f32; 4],
        );
        let (inv, skip_scale): ([f32; 4], [f32; 4]);
        input_norms(
            inv,
            input_scale,
            skip_scale,
            x,
            x_on,
            ffn,
            skip,
            channel_mean,
        );
        projected_up(left, right, pre_scale, x, input_scale, layer, pre_on, zero);
        activate_rows::<SILU_ON>(left);
        activate_rows::<SILU_ON>(right);
        for r in 0..4 {
            mov.f32(activation_scale[r], 1.0);
        }
        if !branch_on {
            bra.uni(raw_branch);
        }
        quad_norm_pair(activation_scale, left, right);
        label(raw_branch);
        projected_down::<{ LINEAR }>(write, left, right, activation_scale, layer, zero);
        if !down_on {
            bra.uni(raw_down);
        }
        quad_norm(down_scale, write, channel_mean);
        scale_rows(write, down_scale);
        label(raw_down);
        if !gain_on {
            bra.uni(raw_gain);
        }
        let (added, gain_scale, one): ([f32; 32], [f32; 4], f32);
        normalize_scaled_write(added, gain_scale, write, scale, channel_mean);
        mov.f32(one, 1.0);
        projected_residual(x, added, skip_scale, one);
        bra.uni(sum);
        label(raw_gain);
        projected_residual(x, write, skip_scale, scale);
        label(sum);
        normalize_rows(x, post_on, channel_mean);
    }

    /// Add up the two floats of 64 bits that the lanes of a quad hold in shared memory.
    /// Log-sum-exp, the reciprocal norms and the scores of a block of 128 equations.
    /// At most 168 registers: an SM then holds three blocks, where one register more leaves two.
    #[reqntid(128)]
    #[maxnreg(168)]
    #[instances((false, 1, false), (true, 1, false), (false, 4, false), (false, 4, true))]
    pub unsafe extern "ptx-kernel" fn score<const PROBE: bool, const TILES: usize, const SILU_ON: bool>(
        losses: *mut f64,
        hits: *mut u32,
        row_losses: *mut f32,
        row_hits: *mut u32,
        tables: *const f32,
        keys: *const u32,
        frags: *const u32,
        masks: *const u32,
        bases: *const u32,
        tokens: *const u32,
        count: u32,
        depth: u32,
        per_slot: u32,
        column: u32,
        cap: u32,
        score_every: u32,
        init: u32,
        scale: f32,
        kind: u32,
        channel_mean: f32,
    ) {
        let partials: shared<[f64; 32], 16>;
        let (t, warp, lane, r0, c, block, slot, group, mask): (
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
        let (p, q): (u64, u64);
        mov.u32(t, tid.x);
        shr.u32(warp, t, 5);
        and.b32(lane, t, 31);
        shr.u32(r0, lane, 2);
        and.b32(c, lane, 3);
        mov.u32(block, ctaid.x);
        div.u32(slot, block, per_slot);
        rem.u32(group, block, per_slot);
        mad.wide.u32(p, slot, 4, masks);
        ld.global.u32(mask, [p]);
        let (x_on, ffn, skip, pre_on, branch_on, hidden_on, logits_on, stop): (
            pred,
            pred,
            pred,
            pred,
            pred,
            pred,
            pred,
            pred,
        );
        flag::<{ DONE }>(stop, mask);
        if stop {
            ret();
        }
        if TILES == 4 {
            other_activation::<SILU_ON>(stop, mask);
            if stop {
                ret();
            }
        }
        note("an ordinary score is of the state after an update, which the slot must have had");
        let (update_at, ordinary): (u32, pred);
        mad.wide.u32(p, slot, 4, bases);
        ld.global.u32(update_at, [p]);
        add.u32(update_at, update_at, column);
        skip_score(stop, update_at, cap, score_every);
        setp.eq.u32(ordinary, init, 0);
        and.pred(stop, stop, ordinary);
        if stop {
            ret();
        }
        flag::<{ FFN_INPUT | SKIP }>(x_on, mask);
        flag::<{ FFN_INPUT }>(ffn, mask);
        flag::<{ SKIP }>(skip, mask);
        flag::<{ PRE_RELU }>(pre_on, mask);
        flag::<{ BRANCH }>(branch_on, mask);
        flag::<{ HIDDEN }>(hidden_on, mask);
        flag::<{ LOGITS }>(logits_on, mask);

        note("the equations of the lane: rows of the block in sets of 16");
        let (row0, lane_row): (u32, u32);
        let tok: [u32; 4];
        let valid: [pred; 4];
        mul.lo.u32(row0, group, SCORE_ROWS);
        mad.lo.u32(row0, warp, 32, row0);
        add.u32(lane_row, row0, r0);
        mad.wide.u32(p, lane_row, 4, tokens);
        for r in 0..4 {
            let off = 16 * (r / 2) + 8 * (r % 2);
            let at: u32;
            ld.global.u32(tok[r], [p + 4 * off]);
            add.u32(at, lane_row, off);
            setp.lt.u32(valid[r], at, count);
        }
        let (num_at, den_at, key_at, layer_at): (u64, u64, u64, u64);
        mad.wide.u32(num_at, slot, 4 * TABLE, tables);
        mad.wide.u32(num_at, c, 32, num_at);
        add.u64(den_at, num_at, 4 * P * W);
        mad.wide.u32(key_at, slot, 4 * KEY_WORDS, keys);
        mad.wide.u32(key_at, lane, 16, key_at);
        let sd: u32;
        mul.lo.u32(sd, slot, depth);
        mul.lo.u32(sd, sd, TILES);
        mad.wide.u32(layer_at, sd, 4 * LAYER_WORDS, frags);
        mad.wide.u32(layer_at, lane, 16, layer_at);
        let (x, pre): ([f32; 32], [f32; 32]);
        let (a, b): ([bf16x2; 16], [bf16x2; 16]);
        let (zero, left): (f32, u32);
        mov.f32(zero, 0.0);
        embed(x, num_at, den_at, tok);
        let (gain_on, post_on, sum_on): (pred, pred, pred);
        if TILES == 4 {
            flag::<{ AFTER_GAIN }>(gain_on, mask);
            flag::<{ POST_ADD }>(post_on, mask);
            flag::<{ OPERAND_SUM }>(sum_on, mask);
            normalize_rows(x, sum_on, channel_mean);
        }
        let gain: f32;
        residual_gain(gain, scale, mask);

        note("the layers: the norm, the product, ReLU, the norms, the residual");
        let more: pred;
        let (inv, nscale, xscale, s2): ([f32; 4], [f32; 4], [f32; 4], [f32; 4]);
        mov.u32(left, depth);
        let down_on: pred;
        flag::<{ DOWN_OUTPUT }>(down_on, mask);
        label(layers);
        if TILES == 4 {
            projected_forward::<SILU_ON>(
                x,
                layer_at,
                gain,
                x_on,
                ffn,
                skip,
                pre_on,
                branch_on,
                down_on,
                gain_on,
                post_on,
                zero,
                channel_mean,
            );
        } else {
            blocks(b, layer_at);
            for r in 0..4 {
                mov.f32(nscale[r], 1.0);
                mov.f32(xscale[r], 1.0);
            }
            if !x_on {
                bra.uni(no_x);
            }
            quad_norm(inv, x, channel_mean);
            for r in 0..4 {
                selp.f32(nscale[r], inv[r], 1.0, ffn);
                selp.f32(xscale[r], inv[r], 1.0, skip);
            }
            label(no_x);
            fragments(a, x, nscale);
            products::<false>(pre, a, b, zero);
            if !pre_on {
                bra.uni(no_pre);
            }
            quad_norm(inv, pre, channel_mean);
            for r in 0..4 {
                for m in 0..8 {
                    mul.rn.f32(pre[8 * r + m], pre[8 * r + m], inv[r]);
                }
            }
            label(no_pre);
            let relu_on: pred;
            setp.eq.u32(relu_on, kind, RELU);
            if relu_on {
                bra.uni(relu_forward);
            }
            activation_tile::<false>(pre, pre, kind);
            bra.uni(activated);
            label(relu_forward);
            for j in 0..32 {
                max.f32(pre[j], pre[j], 0.0);
            }
            label(activated);
            for r in 0..4 {
                mov.f32(s2[r], scale);
            }
            if !branch_on {
                bra.uni(no_branch);
            }
            quad_norm(inv, pre, channel_mean);
            for r in 0..4 {
                mul.rn.f32(s2[r], inv[r], scale);
            }
            label(no_branch);
            for r in 0..4 {
                for m in 0..8 {
                    let u: f32;
                    mul.rn.f32(u, x[8 * r + m], xscale[r]);
                    fma.rn.f32(x[8 * r + m], pre[8 * r + m], s2[r], u);
                }
            }
        }
        add.u64(layer_at, layer_at, TILES * 4 * LAYER_WORDS);
        sub.u32(left, left, 1);
        setp.ne.u32(more, left, 0);
        if more {
            bra.uni(layers);
        }

        note("the final norm, its fragments and the scores, one set of 16 rows at a time");
        let hscale: [f32; 4];
        for r in 0..4 {
            mov.f32(hscale[r], 1.0);
        }
        if !hidden_on {
            bra.uni(no_hidden);
        }
        quad_norm(hscale, x, channel_mean);
        label(no_hidden);
        fragments(a, x, hscale);
        let (two_c, first): (u32, pred);
        shl.b32(two_c, c, 1);
        setp.eq.u32(first, c, 0);
        let (sum64, loss64, partial_at): (f64, f64, u32);
        let (count_hits, warp_at): (u32, u32);
        mov.f64(sum64, 0f64);
        mov.u32(count_hits, 0);
        for s in 0..2 {
            let z: [f32; 52];
            for nb in 0..13 {
                let (k, d): ([bf16x2; 4], [f32; 4]);
                ld.global
                    .v4
                    .b32((k[0], k[1], k[2], k[3]), [key_at + 512 * nb]);
                mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                    (d[0], d[1], d[2], d[3]),
                    (a[8 * s], a[8 * s + 1], a[8 * s + 2], a[8 * s + 3]),
                    (k[0], k[1]),
                    (zero, zero, zero, zero),
                );
                mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                    (d[0], d[1], d[2], d[3]),
                    (a[8 * s + 4], a[8 * s + 5], a[8 * s + 6], a[8 * s + 7]),
                    (k[2], k[3]),
                    (d[0], d[1], d[2], d[3]),
                );
                for h in 0..2 {
                    for e in 0..2 {
                        mov.f32(z[26 * h + 2 * nb + e], d[2 * h + e]);
                    }
                }
            }
            let li: [f32; 2];
            for h in 0..2 {
                mov.f32(li[h], 1.0);
            }
            if !logits_on {
                bra.uni(no_logits);
            }
            logits_norm(li, z);
            for h in 0..2 {
                for q in 0..26 {
                    mul.rn.f32(z[26 * h + q], z[26 * h + q], li[h]);
                }
            }
            label(no_logits);
            let (losses2, hit): ([f32; 2], [u32; 2]);
            let maxes: [f32; 2];
            for h in 0..2 {
                let r = 2 * s + h;
                let (target, tc, m, total, chosen, ch, peer): (u32, u32, f32, f32, f32, f32, f32);
                let ch_lane: u32;
                shr.u32(target, tok[r], 16);
                sub.u32(tc, target, two_c);
                note("the padded class is out of reach");
                selp.f32(z[26 * h + 24], z[26 * h + 24], -3.4e38, first);
                mov.f32(m, z[26 * h]);
                for qi in 1..25 {
                    max.f32(m, m, z[26 * h + qi]);
                }
                for bb in 0..2 {
                    shfl.sync.bfly.b32(peer, m, 1 << bb, 31, ALL);
                    max.f32(m, m, peer);
                }
                mov.f32(maxes[h], m);
                mov.f32(total, 0.0);
                mov.f32(ch, 0.0);
                for qi in 0..25 {
                    let (e, w): (f32, f32);
                    let eqt: pred;
                    sub.rn.f32(e, z[26 * h + qi], m);
                    mul.rn.f32(e, e, 1.4426950408889634);
                    ex2.approx.f32(e, e);
                    add.rn.f32(total, total, e);
                    setp.eq.u32(eqt, tc, 8 * (qi / 2) + qi % 2);
                    selp.f32(ch, z[26 * h + qi], ch, eqt);
                    mov.f32(w, e);
                }
                for bb in 0..2 {
                    shfl.sync.bfly.b32(peer, total, 1 << bb, 31, ALL);
                    add.rn.f32(total, total, peer);
                }
                note("the target's score from the lane that has its class");
                let (cls_lane, cbits): (u32, u32);
                shr.u32(cbits, target, 1);
                and.b32(cbits, cbits, 3);
                mad.lo.u32(cls_lane, r0, 4, cbits);
                shfl.sync.idx.b32(chosen, ch, cls_lane, 31, ALL);
                let (l, gap): (f32, f32);
                lg2.approx.f32(l, total);
                mul.rn.f32(l, l, 0.6931471805599453);
                sub.rn.f32(gap, m, chosen);
                add.rn.f32(losses2[h], l, gap);
                note("a hit is the largest score with no earlier class sharing it");
                let (cand, tie, search): (pred, pred, pred);
                setp.eq.f32(cand, chosen, m);
                and.pred(cand, cand, valid[r]);
                setp.ge.f32(tie, total, 2.0);
                and.pred(tie, tie, cand);
                vote.sync.any.pred(search, tie, ALL);
                let (beaten, any): (u32, u32);
                mov.u32(beaten, 0);
                mov.u32(any, 0);
                if !search {
                    bra.uni(counted);
                }
                let local: pred;
                let lf: u32;
                mov.u32(lf, 0);
                for qi in 0..25 {
                    let (eqm, lt, b, id): (pred, pred, u32, u32);
                    setp.eq.f32(eqm, z[26 * h + qi], m);
                    add.u32(id, two_c, 8 * (qi / 2) + qi % 2);
                    setp.lt.u32(lt, id, target);
                    and.pred(eqm, eqm, lt);
                    selp.u32(b, 1, 0, eqm);
                    or.b32(lf, lf, b);
                }
                setp.ne.u32(local, lf, 0);
                vote.sync.ballot.b32(any, local, ALL);
                shr.u32(beaten, any, 0);
                let (quad_shift, quad_bits): (u32, u32);
                mul.lo.u32(quad_shift, r0, 4);
                shr.u32(quad_bits, any, quad_shift);
                and.b32(quad_bits, quad_bits, 15);
                mov.u32(beaten, quad_bits);
                label(counted);
                let (ok, good): (pred, pred);
                setp.eq.u32(ok, beaten, 0);
                and.pred(ok, ok, cand);
                and.pred(good, ok, first);
                vote.sync.ballot.b32(any, good, ALL);
                let pop: u32;
                popc.b32(pop, any);
                add.u32(count_hits, count_hits, pop);
                selp.u32(hit[h], 1, 0, ok);
                note("the loss of the row, kept by the lane of its first class");
                let (lf64, vf): (f64, pred);
                cvt.f64.f32(lf64, losses2[h]);
                and.pred(vf, valid[r], first);
                if vf {
                    add.rn.f64(sum64, sum64, lf64);
                }
                if PROBE {
                    let (pr, row): (u64, u32);
                    let keep: pred;
                    let off = 16 * s + 8 * h;
                    add.u32(row, lane_row, off);
                    mad.wide.u32(pr, row, 4, row_losses);
                    mad.wide.u32(q, slot, 4 * 4736, pr);
                    and.pred(keep, valid[r], first);
                    if keep {
                        st.global.f32([q], losses2[h]);
                    }
                    mad.wide.u32(pr, row, 4, row_hits);
                    mad.wide.u32(q, slot, 4 * 4736, pr);
                    if keep {
                        st.global.u32([q], hit[h]);
                    }
                }
            }
        }
        note("a warp's losses and hits: one partial of its rows in a fixed order");
        mov.u32(partial_at, partials);
        mad.lo.u32(partial_at, warp, 64, partial_at);
        mad.lo.u32(partial_at, r0, 8, partial_at);
        if first {
            st.shared.f64([partial_at], sum64);
        }
        bar.warp.sync(ALL);
        setp.ne.u32(stop, lane, 0);
        if stop {
            ret();
        }
        mov.f64(sum64, 0f64);
        mov.u32(partial_at, partials);
        mad.lo.u32(partial_at, warp, 64, partial_at);
        for i in 0..8 {
            ld.shared.f64(loss64, [partial_at + 8 * i]);
            add.rn.f64(sum64, sum64, loss64);
        }
        let stride: u32;
        mul.lo.u32(stride, per_slot, SCORE_WARPS);
        mad.lo.u32(warp_at, group, SCORE_WARPS, warp);
        mad.lo.u32(warp_at, slot, stride, warp_at);
        mad.wide.u32(p, warp_at, 8, losses);
        st.global.f64([p], sum64);
        mad.wide.u32(p, warp_at, 4, hits);
        st.global.u32([p], count_hits);
    }

    /// The FP32 tiles of the gradients: `A` of every layer of every slot by column, then by the
    /// four lanes of a quad, then by the eight channels of a lane. A block has the 128 threads of
    /// one layer of one slot.
    #[reqntid(128)]
    pub unsafe extern "ptx-kernel" fn tiles(
        at: *mut f32,
        params: *const f32,
        params_bytes: u32,
        depth: u32,
    ) {
        let (block, t, c, j, slot, layer): (u32, u32, u32, u32, u32, u32);
        let (p, base, out): (u64, u64, u64);
        mov.u32(block, ctaid.x);
        mov.u32(t, tid.x);
        and.b32(c, t, 3);
        shr.u32(j, t, 2);
        div.u32(slot, block, depth);
        rem.u32(layer, block, depth);
        mad.wide.u32(base, slot, params_bytes, params);
        add.u64(base, base, 4 * E);
        mad.wide.u32(base, layer, 4 * W * W, base);
        let off: u32;
        mad.lo.u32(off, c, 64, j);
        mad.wide.u32(p, off, 4, base);
        mad.wide.u32(out, block, 4 * W * W, at);
        mad.wide.u32(out, t, 32, out);
        let v: [f32; 8];
        for m in 0..8 {
            ld.global
                .f32(v[m], [p + 4 * (256 * (m / 2) + 32 * (m % 2))]);
        }
        st.global.v4.f32([out], (v[0], v[1], v[2], v[3]));
        st.global.v4.f32([out + 16], (v[4], v[5], v[6], v[7]));
    }

    /// Warps of a block of `train`, each with 32 rows, and threads of it.
    pub const TRAIN_WARPS: usize = 8;
    pub const TRAIN_THREADS: usize = 32 * TRAIN_WARPS;
    /// Bytes of shared memory that the launch of a block has past `exchange`: the sums of its warps.
    pub const TRAIN_SHARED: usize = 4096 * TRAIN_WARPS;
    /// Rows of a batch. A block of `train` has half of them.
    pub const BATCH_ROWS: usize = 512;
    /// Rows of saved activations of a warp for one layer: 32 rows of 32 channels.
    const X_BYTES: usize = 4096;

    /// `1 / sqrt(...)` for a row and its adjoint: `g` becomes `(g - y (y . g) / width) inv` for the
    /// four rows, where `y` is the normalized row.
    fn adjoint(g: [f32; 32], y: [f32; 32], inv: [f32; 4], channel_mean: f32) {
        let dot: [f32; 4];
        let peer: f32;
        for r in 0..4 {
            mul.rn.f32(dot[r], y[8 * r], g[8 * r]);
            for m in 1..8 {
                fma.rn.f32(dot[r], y[8 * r + m], g[8 * r + m], dot[r]);
            }
        }
        for b in 0..2 {
            for r in 0..4 {
                shfl.sync.bfly.b32(peer, dot[r], 1 << b, 31, ALL);
                add.rn.f32(dot[r], dot[r], peer);
            }
        }
        let negative_mean: f32;
        neg.f32(negative_mean, channel_mean);
        for r in 0..4 {
            mul.rn.f32(dot[r], dot[r], negative_mean);
        }
        for r in 0..4 {
            for m in 0..8 {
                fma.rn.f32(g[8 * r + m], y[8 * r + m], dot[r], g[8 * r + m]);
                mul.rn.f32(g[8 * r + m], g[8 * r + m], inv[r]);
            }
        }
    }

    /// RMS adjoint over the 64 columns of a projected layer, with both tiles normalized.
    fn adjoint_pair(
        dleft: [f32; 32],
        dright: [f32; 32],
        left: [f32; 32],
        right: [f32; 32],
        inv: [f32; 4],
    ) {
        for r in 0..4 {
            let (dot, peer): (f32, f32);
            mov.f32(dot, 0.0);
            for m in 0..8 {
                let i = 8 * r + m;
                fma.rn.f32(dot, left[i], dleft[i], dot);
                fma.rn.f32(dot, right[i], dright[i], dot);
            }
            for b in 0..2 {
                shfl.sync.bfly.b32(peer, dot, 1 << b, 31, ALL);
                add.rn.f32(dot, dot, peer);
            }
            mul.rn.f32(dot, dot, -1.0 / 64.0);
            for m in 0..8 {
                let i = 8 * r + m;
                fma.rn.f32(dleft[i], left[i], dot, dleft[i]);
                fma.rn.f32(dright[i], right[i], dot, dright[i]);
                mul.rn.f32(dleft[i], dleft[i], inv[r]);
                mul.rn.f32(dright[i], dright[i], inv[r]);
            }
        }
    }

    /// Compute the RMS once if either input path uses it, then select each path's scale.
    fn input_norms(
        inv: [f32; 4],
        nscale: [f32; 4],
        xscale: [f32; 4],
        x: [f32; 32],
        x_on: pred,
        ffn: pred,
        skip: pred,
        channel_mean: f32,
    ) {
        for r in 0..4 {
            mov.f32(nscale[r], 1.0);
            mov.f32(xscale[r], 1.0);
            mov.f32(inv[r], 1.0);
        }
        if !x_on {
            bra.uni(raw);
        }
        quad_norm(inv, x, channel_mean);
        for r in 0..4 {
            selp.f32(nscale[r], inv[r], 1.0, ffn);
            selp.f32(xscale[r], inv[r], 1.0, skip);
        }
        label(raw);
    }

    /// Pass up to the square layer's raw preactivations.
    fn layer_forward(
        pre: [f32; 32],
        a: [bf16x2; 16],
        b: [bf16x2; 16],
        x: [f32; 32],
        inv: [f32; 4],
        nscale: [f32; 4],
        xscale: [f32; 4],
        zero: f32,
        x_on: pred,
        ffn: pred,
        skip: pred,
        channel_mean: f32,
    ) {
        input_norms(inv, nscale, xscale, x, x_on, ffn, skip, channel_mean);
        fragments(a, x, nscale);
        products::<false>(pre, a, b, zero);
    }

    /// Add the raw input gradients and the adjoint of the shared normalized input.
    fn input_adjoint(
        g: [f32; 32],
        x: [f32; 32],
        dn: [f32; 32],
        inv: [f32; 4],
        x_on: pred,
        ffn: pred,
        skip: pred,
        channel_mean: f32,
    ) {
        let (w, y): ([f32; 32], [f32; 32]);
        for r in 0..4 {
            for m in 0..8 {
                let i = 8 * r + m;
                let (from_ffn, from_skip): (f32, f32);
                selp.f32(from_ffn, dn[i], 0.0, ffn);
                selp.f32(from_skip, g[i], 0.0, skip);
                add.rn.f32(w[i], from_ffn, from_skip);
                mul.rn.f32(y[i], x[i], inv[r]);
            }
        }
        if !x_on {
            bra.uni(raw);
        }
        adjoint(w, y, inv, channel_mean);
        for i in 0..32 {
            let (from_ffn, from_skip): (f32, f32);
            selp.f32(from_ffn, 0.0, dn[i], ffn);
            selp.f32(from_skip, 0.0, g[i], skip);
            add.rn.f32(from_ffn, from_ffn, from_skip);
            add.rn.f32(g[i], w[i], from_ffn);
        }
        bra.uni(done);
        label(raw);
        for i in 0..32 {
            add.rn.f32(g[i], g[i], dn[i]);
        }
        label(done);
    }

    /// The exchange buffer gets the lane's eight gradients of a tile's columns, four rows each.
    fn put_exchange(at: u32, d: [f32; 32]) {
        for m in 0..8 {
            let g: [f32; 4];
            for r in 0..4 {
                mov.f32(g[r], d[8 * r + m]);
            }
            st.shared
                .v4
                .f32([at + 128 * (8 * (m / 2) + m % 2)], (g[0], g[1], g[2], g[3]));
        }
    }

    /// One value of a sum over eight lanes by a recursive halving of a vector of eight, for the
    /// lane whose row group is `r0`: the value whose index is `r0`.
    fn scatter(res: f32, v: [f32; 8], b2: pred, b1: pred, b0: pred) {
        let (w, k): ([f32; 4], [f32; 2]);
        let peer: f32;
        for i in 0..4 {
            let (s, own): (f32, f32);
            selp.f32(s, v[i], v[4 + i], b2);
            selp.f32(own, v[4 + i], v[i], b2);
            shfl.sync.bfly.b32(peer, s, 16, 31, ALL);
            add.rn.f32(w[i], own, peer);
        }
        for i in 0..2 {
            let (s, own): (f32, f32);
            selp.f32(s, w[i], w[2 + i], b1);
            selp.f32(own, w[2 + i], w[i], b1);
            shfl.sync.bfly.b32(peer, s, 8, 31, ALL);
            add.rn.f32(k[i], own, peer);
        }
        let (s, own): (f32, f32);
        selp.f32(s, k[0], k[1], b0);
        selp.f32(own, k[1], k[0], b0);
        shfl.sync.bfly.b32(peer, s, 4, 31, ALL);
        add.rn.f32(res, own, peer);
    }

    /// The products of a tile's gradient and a matrix of 32 columns (a layer's matrix, or eight
    /// blocks of class keys), and the products of the same gradient with the rows before it.
    /// `exch` is the warp's exchange buffer, `tile` the matrix at its columns, by column and then
    /// the lane's eight channels in floats; `dn` is added to. `rows` is the source rows times
    /// `scale`, `part` the shared buffer for the sums of the warp, the lane's 32 floats in it.
    fn back_tile<const COLS: usize>(
        dn: [f32; 32],
        rows: [f32; 32],
        scale: [f32; 4],
        exch: u32,
        tile: u64,
        part: u32,
        b2: pred,
        b1: pred,
        b0: pred,
    ) {
        let (tile_at, e_at, p_at): (u64, u32, u32);
        let (left, more): (u32, pred);
        let (ds, d): ([f32; 4], [f32; 4]);
        mov.u64(tile_at, tile);
        mov.u32(e_at, exch);
        mov.u32(p_at, part);
        mov.u32(left, COLS / 4);
        label(cols);
        let res: [f32; 4];
        for jj in 0..4 {
            ld.shared
                .v4
                .f32((d[0], d[1], d[2], d[3]), [e_at + 128 * jj]);
            let k: [f32; 8];
            ld.global
                .v4
                .f32((k[0], k[1], k[2], k[3]), [tile_at + 128 * jj]);
            ld.global
                .v4
                .f32((k[4], k[5], k[6], k[7]), [tile_at + 128 * jj + 16]);
            for r in 0..4 {
                for m in 0..8 {
                    fma.rn.f32(dn[8 * r + m], d[r], k[m], dn[8 * r + m]);
                }
            }
            let pv: [f32; 8];
            for r in 0..4 {
                mul.rn.f32(ds[r], d[r], scale[r]);
            }
            for m in 0..8 {
                mul.rn.f32(pv[m], ds[0], rows[m]);
                for r in 1..4 {
                    fma.rn.f32(pv[m], ds[r], rows[8 * r + m], pv[m]);
                }
            }
            scatter(res[jj], pv, b2, b1, b0);
        }
        st.shared.v4.f32([p_at], (res[0], res[1], res[2], res[3]));
        add.u64(tile_at, tile_at, 4 * 128);
        add.u32(e_at, e_at, 4 * 128);
        add.u32(p_at, p_at, 16);
        sub.u32(left, left, 1);
        setp.ne.u32(more, left, 0);
        if more {
            bra.uni(cols);
        }
    }

    /// Reduce the eight warps' partials and store a row-major W32 matrix gradient.
    fn store_matrix_gradient(gradient: u64, partial: u32, t: u32) {
        bar.sync(0);
        let (v, out, lane_t, j_t): ([f32; 4], [f32; 4], u32, u32);
        let (q64, row_k, lo, kk, col): (u64, u32, u32, u32, u32);
        shr.u32(lane_t, t, 3);
        and.b32(j_t, t, 7);
        mad.lo.u32(col, lane_t, 128, partial);
        mad.lo.u32(col, j_t, 16, col);
        for e in 0..4 {
            mov.f32(out[e], 0.0);
        }
        for w in 0..TRAIN_WARPS {
            ld.shared.v4.f32((v[0], v[1], v[2], v[3]), [col + 4096 * w]);
            for e in 0..4 {
                add.rn.f32(out[e], out[e], v[e]);
            }
        }
        shr.u32(lo, lane_t, 3);
        and.b32(kk, lane_t, 3);
        mad.lo.u32(row_k, lo, 8, 0);
        mad.lo.u32(row_k, kk, 2, row_k);
        shr.u32(lo, lane_t, 2);
        and.b32(lo, lo, 1);
        add.u32(row_k, row_k, lo);
        shl.b32(j_t, j_t, 2);
        mad.wide.u32(q64, row_k, 128, gradient);
        mad.wide.u32(q64, j_t, 4, q64);
        st.global.v4.f32([q64], (out[0], out[1], out[2], out[3]));
        bar.sync(0);
    }

    /// The shared memory of a block of `train_projected`: the exchange buffers of its warps, of
    /// the gradient at a matrix's columns and then of the rows that it multiplies, and a layer's
    /// four matrices and their gradients.
    const ROWS_AT: usize = 4096 * TRAIN_WARPS;
    const LAYER_AT: usize = ROWS_AT + 4096 * TRAIN_WARPS;
    const SUMS_AT: usize = LAYER_AT + 4 * 4 * W * W;
    pub const PROJECTED_SHARED: usize = SUMS_AT + 4 * 4 * W * W;

    /// The exchange buffer of a thread's warp, and the thread's place in the warp: its group of
    /// rows and of channels.
    fn warp_place(buffer: u32, r0: u32, c: u32, t: u32, base: u32) {
        shr.u32(buffer, t, 5);
        mad.lo.u32(buffer, buffer, 4096, base);
        shr.u32(r0, t, 2);
        and.b32(r0, r0, 7);
        and.b32(c, t, 3);
    }

    /// An exchange buffer has 32 lines, one for each channel of a warp's 32 rows. A line has
    /// eight places of four rows, and the rows of group `g` of line `k` are in place
    /// `(g + k) % 8`. The lanes that read four rows of one line, or of lines in a row, read from
    /// different banks either way. `at` is the lane's place in its first two lines.
    fn own_places(at: [u32; 2], t: u32, base: u32) {
        let (buffer, r0, c): (u32, u32, u32);
        warp_place(buffer, r0, c, t, base);
        for o in 0..2 {
            let (k, place): (u32, u32);
            mad.lo.u32(k, c, 2, o);
            add.u32(place, r0, k);
            and.b32(place, place, 7);
            mad.lo.u32(at[o], k, 128, buffer);
            mad.lo.u32(at[o], place, 16, at[o]);
        }
    }

    /// Put the rows, with `SCALED` by `scale`, in the lines of the exchange buffer at `AT`.
    fn put_lines<const AT: usize, const SCALED: bool>(
        x: [f32; 32],
        scale: [f32; 4],
        t: u32,
        base: u32,
    ) {
        let at: [u32; 2];
        own_places(at, t, base);
        for m in 0..8 {
            let v: [f32; 4];
            for r in 0..4 {
                mov.f32(v[r], x[8 * r + m]);
                if SCALED {
                    mul.rn.f32(v[r], v[r], scale[r]);
                }
            }
            st.shared
                .v4
                .f32([at[m % 2] + AT + 1024 * (m / 2)], (v[0], v[1], v[2], v[3]));
        }
    }

    fn get_lines<const AT: usize>(x: [f32; 32], t: u32, base: u32) {
        let at: [u32; 2];
        own_places(at, t, base);
        for m in 0..8 {
            let v: [f32; 4];
            ld.shared
                .v4
                .f32((v[0], v[1], v[2], v[3]), [at[m % 2] + AT + 1024 * (m / 2)]);
            for r in 0..4 {
                mov.f32(x[8 * r + m], v[r]);
            }
        }
    }

    /// Add to `dn`, the lane's four rows by eight channels, the products of the rows in an
    /// exchange buffer and the transpose of a layer's matrix `TILE`, and with `PAIR` those of the
    /// next matrix to `other`.
    fn back_product<const TILE: usize, const PAIR: bool>(
        dn: [f32; 32],
        other: [f32; 32],
        idle: pred,
        t: u32,
        base: u32,
    ) {
        let (buffer, r0, c, k_at, left): (u32, u32, u32, u32, u32);
        let more: pred;
        let at: [u32; 8];
        warp_place(buffer, r0, c, t, base);
        mad.lo.u32(k_at, c, 32, base);
        for e in 0..8 {
            add.u32(at[e], r0, e);
            and.b32(at[e], at[e], 7);
            mad.lo.u32(at[e], at[e], 16, buffer);
        }
        mov.u32(left, 4);
        if idle {
            bra.uni(no_rows);
        }
        label(columns);
        for e in 0..8 {
            let (d, a, b): ([f32; 4], [f32; 8], [f32; 8]);
            ld.shared
                .v4
                .f32((d[0], d[1], d[2], d[3]), [at[e] + 128 * e]);
            for q in 0..2 {
                let k = LAYER_AT + 4 * W * W * TILE + 128 * e + 16 * q;
                ld.shared.v4.f32(
                    (a[4 * q], a[4 * q + 1], a[4 * q + 2], a[4 * q + 3]),
                    [k_at + k],
                );
                if PAIR {
                    ld.shared.v4.f32(
                        (b[4 * q], b[4 * q + 1], b[4 * q + 2], b[4 * q + 3]),
                        [k_at + k + 4 * W * W],
                    );
                }
            }
            for r in 0..4 {
                for m in 0..8 {
                    fma.rn.f32(dn[8 * r + m], d[r], a[m], dn[8 * r + m]);
                    if PAIR {
                        fma.rn.f32(other[8 * r + m], d[r], b[m], other[8 * r + m]);
                    }
                }
            }
        }
        for e in 0..8 {
            add.u32(at[e], at[e], 1024);
        }
        add.u32(k_at, k_at, 1024);
        sub.u32(left, left, 1);
        setp.ne.u32(more, left, 0);
        if more {
            bra.uni(columns);
        }
        label(no_rows);
    }

    /// The gradient of a matrix of 32 columns over the warp's 32 rows: `acc[8 e + m]` is of the
    /// lane's channel `m` and column `8 e + r0`.
    fn weight_gradient(acc: [f32; 32], idle: pred, t: u32, base: u32) {
        let (turn, more): (u32, pred);
        let (buffer, r0, c, d_line, d_turn): (u32, u32, u32, u32, u32);
        let (x_line, x_turn): ([u32; 2], [u32; 2]);
        warp_place(buffer, r0, c, t, base);
        mad.lo.u32(d_line, r0, 128, buffer);
        shl.b32(d_turn, r0, 4);
        for o in 0..2 {
            mad.lo.u32(x_turn[o], c, 2, o);
            mad.lo.u32(x_line[o], x_turn[o], 128, buffer);
            shl.b32(x_turn[o], x_turn[o], 4);
        }
        for j in 0..32 {
            mov.f32(acc[j], 0.0);
        }
        mov.u32(turn, 0);
        if idle {
            bra.uni(no_rows);
        }
        label(groups);
        let (d_at, x_at): (u32, [u32; 2]);
        add.u32(d_at, turn, d_turn);
        and.b32(d_at, d_at, 112);
        add.u32(d_at, d_at, d_line);
        for o in 0..2 {
            add.u32(x_at[o], turn, x_turn[o]);
            and.b32(x_at[o], x_at[o], 112);
            add.u32(x_at[o], x_at[o], x_line[o]);
        }
        let (d, x): ([f32; 16], [f32; 32]);
        for e in 0..4 {
            ld.shared.v4.f32(
                (d[4 * e], d[4 * e + 1], d[4 * e + 2], d[4 * e + 3]),
                [d_at + 1024 * e],
            );
        }
        for m in 0..8 {
            ld.shared.v4.f32(
                (x[4 * m], x[4 * m + 1], x[4 * m + 2], x[4 * m + 3]),
                [x_at[m % 2] + ROWS_AT + 1024 * (m / 2)],
            );
        }
        for r in 0..4 {
            for e in 0..4 {
                for m in 0..8 {
                    fma.rn
                        .f32(acc[8 * e + m], d[4 * e + r], x[4 * m + r], acc[8 * e + m]);
                }
            }
        }
        add.u32(turn, turn, 16);
        setp.lt.u32(more, turn, 128);
        if more {
            bra.uni(groups);
        }
        label(no_rows);
    }

    /// Put a warp's gradient of a layer's matrix `TILE` in the buffer of its rows, which the warp
    /// is done with, and add up the eight warps' in the order of the weights. The sum is added to
    /// the one of the first half of the batch if this is the second.
    fn store_tile_gradient<const TILE: usize>(acc: [f32; 32], second: pred, t: u32, base: u32) {
        let (v, sum): ([f32; 4], [f32; 4]);
        let (at, from): (u32, u32);
        bar.warp.sync(ALL);
        if true {
            let (r0, c): (u32, u32);
            warp_place(at, r0, c, t, base);
            mad.lo.u32(at, r0, 128, at);
            mad.lo.u32(at, c, 32, at);
        }
        for e in 0..4 {
            for q in 0..2 {
                let i = 8 * e + 4 * q;
                st.shared.v4.f32(
                    [at + ROWS_AT + 1024 * e + 16 * q],
                    (acc[i], acc[i + 1], acc[i + 2], acc[i + 3]),
                );
            }
        }
        bar.sync(0);
        mad.lo.u32(from, t, 16, base);
        ld.shared
            .v4
            .f32((sum[0], sum[1], sum[2], sum[3]), [from + ROWS_AT]);
        for w in 1..TRAIN_WARPS {
            ld.shared
                .v4
                .f32((v[0], v[1], v[2], v[3]), [from + ROWS_AT + 4096 * w]);
            for e in 0..4 {
                add.rn.f32(sum[e], sum[e], v[e]);
            }
        }
        bar.sync(0);
        for e in 0..4 {
            mov.f32(v[e], 0.0);
        }
        if second {
            ld.shared.v4.f32(
                (v[0], v[1], v[2], v[3]),
                [from + SUMS_AT + 4 * W * W * TILE],
            );
        }
        for e in 0..4 {
            add.rn.f32(sum[e], sum[e], v[e]);
        }
        st.shared.v4.f32(
            [from + SUMS_AT + 4 * W * W * TILE],
            (sum[0], sum[1], sum[2], sum[3]),
        );
    }

    /// The adjoint of the RMSNorm over the 64 rectified columns, whose normalized rows are the
    /// positive part of `left` and `right` by `inv`.
    fn relu_adjoint_pair(
        dleft: [f32; 32],
        dright: [f32; 32],
        left: [f32; 32],
        right: [f32; 32],
        inv: [f32; 4],
    ) {
        for r in 0..4 {
            let (dot, peer): (f32, f32);
            mov.f32(dot, 0.0);
            for m in 0..8 {
                let i = 8 * r + m;
                let (u, v): (f32, f32);
                max.f32(u, left[i], 0.0);
                max.f32(v, right[i], 0.0);
                fma.rn.f32(dot, u, dleft[i], dot);
                fma.rn.f32(dot, v, dright[i], dot);
            }
            for b in 0..2 {
                shfl.sync.bfly.b32(peer, dot, 1 << b, 31, ALL);
                add.rn.f32(dot, dot, peer);
            }
            mul.rn.f32(dot, dot, inv[r]);
            mul.rn.f32(dot, dot, inv[r]);
            mul.rn.f32(dot, dot, -1.0 / 64.0);
            for m in 0..8 {
                let i = 8 * r + m;
                let (u, v): (f32, f32);
                max.f32(u, left[i], 0.0);
                max.f32(v, right[i], 0.0);
                fma.rn.f32(dleft[i], u, dot, dleft[i]);
                fma.rn.f32(dright[i], v, dot, dright[i]);
                mul.rn.f32(dleft[i], dleft[i], inv[r]);
                mul.rn.f32(dright[i], dright[i], inv[r]);
            }
        }
    }

    /// The place of a thread's rows in the gradients at the operands of a half of the batch.
    fn draw_place(at: u64, draws: u64, half: u32, t: u32) {
        let (warp, r0, c, row): (u32, u32, u32, u32);
        shr.u32(warp, t, 5);
        shr.u32(r0, t, 2);
        and.b32(r0, r0, 7);
        and.b32(c, t, 3);
        mad.lo.u32(row, warp, 32, r0);
        mad.lo.u32(row, half, 256, row);
        mul.lo.u32(row, row, 4 * W);
        mad.lo.u32(row, c, 8, row);
        cvt.u64.u32(at, row);
        add.u64(at, at, draws);
    }

    /// Keep the gradient at the operands of the lane's four rows.
    fn put_draws(at: u64, g: [f32; 32]) {
        for r in 0..4 {
            let off = 16 * (r / 2) + 8 * (r % 2);
            for i in 0..4 {
                st.global.v2.f32(
                    [at + 4 * W * off + 32 * i],
                    (g[8 * r + 2 * i], g[8 * r + 2 * i + 1]),
                );
            }
        }
    }

    fn get_draws(g: [f32; 32], at: u64) {
        for r in 0..4 {
            let off = 16 * (r / 2) + 8 * (r % 2);
            for i in 0..4 {
                ld.global.v2.f32(
                    (g[8 * r + 2 * i], g[8 * r + 2 * i + 1]),
                    [at + 4 * W * off + 32 * i],
                );
            }
        }
    }

    fn load_rows(x: [f32; 32], at: u64) {
        for r in 0..4 {
            for q in 0..2 {
                let i = 8 * r + 4 * q;
                ld.global.v4.f32(
                    (x[i], x[i + 1], x[i + 2], x[i + 3]),
                    [at + 512 * (2 * r + q)],
                );
            }
        }
    }

    /// The same, or zero in a warp without rows.
    fn load_rows_of(x: [f32; 32], at: u64, idle: pred) {
        for r in 0..4 {
            for q in 0..2 {
                let i = 8 * r + 4 * q;
                for e in 0..4 {
                    mov.f32(x[i + e], 0.0);
                }
                if !idle {
                    ld.global.v4.f32(
                        (x[i], x[i + 1], x[i + 2], x[i + 3]),
                        [at + 512 * (2 * r + q)],
                    );
                }
            }
        }
    }

    /// The place of a thread's four rows in the saved rows of a layer.
    fn saved_place(at: u64, rows: u64, t: u32) {
        let (warp, lane): (u32, u32);
        shr.u32(warp, t, 5);
        and.b32(lane, t, 31);
        mad.lo.u32(warp, warp, X_BYTES, 0);
        mad.lo.u32(warp, lane, 16, warp);
        cvt.u64.u32(at, warp);
        add.u64(at, at, rows);
    }

    /// Whether a warp has no row of the batch in a half of it.
    fn warp_idle(idle: pred, warp: u32, half: u32, count: u32) {
        let row: u32;
        mul.lo.u32(row, half, 256);
        mad.lo.u32(row, warp, 32, row);
        setp.ge.u32(idle, row, count);
    }

    fn put_projected_activations<const SILU_ON: bool>(
        x: [f32; 32], scale: [f32; 4], t: u32, base: u32,
    ) {
        let y: [f32; 32];
        for j in 0..32 {
            activated::<SILU_ON>(y[j], x[j]);
        }
        put_lines::<{ ROWS_AT }, true>(y, scale, t, base);
    }

    /// The dots of the gradients and the normalized SiLU rows, for the adjoint of their norm.
    fn silu_dots(
        dots: [f32; 4], dleft: [f32; 32], dright: [f32; 32], left: [f32; 32], right: [f32; 32],
        inv: [f32; 4],
    ) {
        for r in 0..4 {
            let peer: f32;
            mov.f32(dots[r], 0.0);
            for m in 0..8 {
                let i = 8 * r + m;
                let (u, v): (f32, f32);
                activated::<true>(u, left[i]);
                activated::<true>(v, right[i]);
                mul.rn.f32(u, u, inv[r]);
                mul.rn.f32(v, v, inv[r]);
                fma.rn.f32(dots[r], u, dleft[i], dots[r]);
                fma.rn.f32(dots[r], v, dright[i], dots[r]);
            }
            for b in 0..2 {
                shfl.sync.bfly.b32(peer, dots[r], 1 << b, 31, ALL);
                add.rn.f32(dots[r], dots[r], peer);
            }
            mul.rn.f32(dots[r], dots[r], -1.0 / 64.0);
        }
    }

    /// The gradient at a preactivation `x` from the one at its SiLU, with `NORMED` through the norm
    /// that `inv` and the row's dot have.
    fn silu_adjoint<const NORMED: bool>(d: f32, x: f32, inv: f32, dot: f32) {
        let (s, y, rest): (f32, f32, f32);
        silu_gate(s, x);
        mul.rn.f32(y, x, s);
        if NORMED {
            let unit: f32;
            mul.rn.f32(unit, y, inv);
            fma.rn.f32(d, unit, dot, d);
            mul.rn.f32(d, d, inv);
        }
        sub.rn.f32(rest, 1.0, s);
        fma.rn.f32(y, y, rest, s);
        mul.rn.f32(d, d, y);
    }

    fn projected_activation_adjoint<const SILU_ON: bool>(
        dleft: [f32; 32], dright: [f32; 32], left: [f32; 32], right: [f32; 32],
        inv: [f32; 4], branch_on: pred,
    ) {
        if SILU_ON {
            let dots: [f32; 4];
            if !branch_on {
                bra.uni(raw_silu);
            }
            silu_dots(dots, dleft, dright, left, right, inv);
            for r in 0..4 {
                for m in 0..8 {
                    let i = 8 * r + m;
                    silu_adjoint::<true>(dleft[i], left[i], inv[r], dots[r]);
                    silu_adjoint::<true>(dright[i], right[i], inv[r], dots[r]);
                }
            }
            bra.uni(done);
            label(raw_silu);
            for r in 0..4 {
                for m in 0..8 {
                    let i = 8 * r + m;
                    silu_adjoint::<false>(dleft[i], left[i], inv[r], inv[r]);
                    silu_adjoint::<false>(dright[i], right[i], inv[r], inv[r]);
                }
            }
            label(done);
        } else {
            if !branch_on {
                bra.uni(raw_relu);
            }
            relu_adjoint_pair(dleft, dright, left, right, inv);
            label(raw_relu);
            for j in 0..32 {
                let (pos_left, pos_right): (pred, pred);
                setp.gt.f32(pos_left, left[j], 0.0);
                setp.gt.f32(pos_right, right[j], 0.0);
                selp.f32(dleft[j], dleft[j], 0.0, pos_left);
                selp.f32(dright[j], dright[j], 0.0, pos_right);
            }
        }
    }

    fn post_residual_adjoint(
        g: [f32; 32],
        x: [f32; 32],
        write: [f32; 32],
        skip_scale: [f32; 4],
        scale: f32,
        channel_mean: f32,
    ) {
        let inv: [f32; 4];
        projected_residual(x, write, skip_scale, scale);
        quad_norm(inv, x, channel_mean);
        scale_rows(x, inv);
        adjoint(g, x, inv, channel_mean);
    }

    /// Recompute the inner activations, then backpropagate through both rectangular projections.
    /// `rows` and `layer` are the saved rows and the fragments of the layer, and `base` the shared
    /// memory of the block. The gradients of the matrices are left there, and added to what it has
    /// of them if this is the second half of the batch.
    fn projected_backward<const SILU_ON: bool>(
        g: [f32; 32],
        rows: u64,
        layer: u64,
        second: pred,
        scale: f32,
        x_on: pred,
        ffn: pred,
        skip: pred,
        pre_on: pred,
        branch_on: pred,
        down_on: pred,
        gain_on: pred,
        post_on: pred,
        idle: pred,
        zero: f32,
        t: u32,
        base: u32,
        channel_mean: f32,
    ) {
        let (left, right): ([f32; 32], [f32; 32]);
        let (inv, input_scale, pre_scale, activation_scale): ([f32; 4], [f32; 4], [f32; 4], [f32; 4]);
        let (saved, fragments_at): (u64, u64);
        saved_place(saved, rows, t);
        if true {
            let lane: u32;
            and.b32(lane, t, 31);
            mad.wide.u32(fragments_at, lane, 16, layer);
        }
        if true {
            let (x, skip_scale): ([f32; 32], [f32; 4]);
            load_rows_of(x, saved, idle);
            input_norms(
                inv,
                input_scale,
                skip_scale,
                x,
                x_on,
                ffn,
                skip,
                channel_mean,
            );
            projected_up(left, right, pre_scale, x, input_scale, fragments_at, pre_on, zero);
            activation_norm::<SILU_ON>(activation_scale, left, right, branch_on);
            let dwrite: [f32; 32];
            for j in 0..32 {
                mul.rn.f32(dwrite[j], g[j], scale);
            }
            let (write, down_scale): ([f32; 32], [f32; 4]);
            let recompute: pred;
            or.pred(recompute, down_on, post_on);
            or.pred(recompute, recompute, gain_on);
            if !recompute {
                bra.uni(no_write);
            }
            if SILU_ON {
                projected_down::<{ SILU }>(write, left, right, activation_scale, fragments_at, zero);
            } else {
                projected_down::<{ RELU }>(write, left, right, activation_scale, fragments_at, zero);
            }
            for r in 0..4 {
                mov.f32(down_scale[r], 1.0);
            }
            if !down_on {
                bra.uni(raw_down);
            }
            quad_norm(down_scale, write, channel_mean);
            scale_rows(write, down_scale);
            label(raw_down);
            if !gain_on {
                bra.uni(raw_gain);
            }
            let (added, gain_scale): ([f32; 32], [f32; 4]);
            normalize_scaled_write(added, gain_scale, write, scale, channel_mean);
            if !post_on {
                bra.uni(gain_adjoint);
            }
            let one: f32;
            mov.f32(one, 1.0);
            post_residual_adjoint(g, x, added, skip_scale, one, channel_mean);
            label(gain_adjoint);
            for j in 0..32 {
                mov.f32(dwrite[j], g[j]);
            }
            adjoint(dwrite, added, gain_scale, channel_mean);
            for j in 0..32 {
                mul.rn.f32(dwrite[j], dwrite[j], scale);
            }
            bra.uni(branch_done);
            label(raw_gain);
            if !post_on {
                bra.uni(branch_done);
            }
            post_residual_adjoint(g, x, write, skip_scale, scale, channel_mean);
            for j in 0..32 {
                mul.rn.f32(dwrite[j], g[j], scale);
            }
            label(branch_done);
            if !down_on {
                bra.uni(no_write);
            }
            adjoint(dwrite, write, down_scale, channel_mean);
            label(no_write);
            put_lines::<0, false>(dwrite, activation_scale, t, base);
        }
        // The weight-gradient contraction uses the normalized rows, while the
        // gradient at their input uses the unrounded projection matrix.
        let acc: [f32; 32];
        put_projected_activations::<SILU_ON>(left, activation_scale, t, base);
        bar.warp.sync(ALL);
        weight_gradient(acc, idle, t, base);
        store_tile_gradient::<2>(acc, second, t, base);
        put_projected_activations::<SILU_ON>(right, activation_scale, t, base);
        bar.warp.sync(ALL);
        weight_gradient(acc, idle, t, base);
        store_tile_gradient::<3>(acc, second, t, base);
        note("the rows of the left half wait in the buffer of the rows");
        put_lines::<{ ROWS_AT }, false>(left, activation_scale, t, base);
        let (dleft, dright): ([f32; 32], [f32; 32]);
        for j in 0..32 {
            mov.f32(dleft[j], 0.0);
            mov.f32(dright[j], 0.0);
        }
        back_product::<2, true>(dleft, dright, idle, t, base);
        let kept: [f32; 32];
        get_lines::<{ ROWS_AT }>(kept, t, base);
        projected_activation_adjoint::<SILU_ON>(
            dleft, dright, kept, right, activation_scale, branch_on,
        );
        if !pre_on {
            bra.uni(raw_up);
        }
        adjoint_pair(dleft, dright, kept, right, pre_scale);
        label(raw_up);
        let (x, dn): ([f32; 32], [f32; 32]);
        load_rows_of(x, saved, idle);
        for j in 0..32 {
            mov.f32(dn[j], 0.0);
        }
        bar.warp.sync(ALL);
        put_lines::<0, false>(dleft, activation_scale, t, base);
        put_lines::<{ ROWS_AT }, true>(x, input_scale, t, base);
        bar.warp.sync(ALL);
        weight_gradient(acc, idle, t, base);
        store_tile_gradient::<0>(acc, second, t, base);
        back_product::<0, false>(dn, dn, idle, t, base);
        bar.warp.sync(ALL);
        put_lines::<0, false>(dright, activation_scale, t, base);
        put_lines::<{ ROWS_AT }, true>(x, input_scale, t, base);
        bar.warp.sync(ALL);
        back_product::<1, false>(dn, dn, idle, t, base);
        weight_gradient(acc, idle, t, base);
        store_tile_gradient::<1>(acc, second, t, base);
        if idle {
            bra.uni(no_input);
        }
        input_adjoint(g, x, dn, inv, x_on, ffn, skip, channel_mean);
        label(no_input);
    }

    /// The gradient `g` of the mean cross-entropy at the last layer's rows `x`, and at the class
    /// keys, whose sum over the block's 256 rows goes to `dkeys`.
    fn readout_gradient(
        g: [f32; 32],
        x: [f32; 32],
        tok: [u32; 4],
        valid: [pred; 4],
        count: u32,
        key_at: u64,
        kt0: u64,
        dkeys: u64,
        c: u32,
        slot: u32,
        half: u32,
        t: u32,
        hidden_on: pred,
        logits_on: pred,
        zero: f32,
        exch: u32,
        put_at: u32,
        part0: u32,
        partial_base: u32,
        b2: pred,
        b1: pred,
        b0: pred,
        channel_mean: f32,
    ) {
        note("the final norm, the scores, and the gradient of the mean cross-entropy in them");
        let hscale: [f32; 4];
        for r in 0..4 {
            mov.f32(hscale[r], 1.0);
        }
        if !hidden_on {
            bra.uni(no_hidden);
        }
        quad_norm(hscale, x, channel_mean);
        label(no_hidden);
        let a: [bf16x2; 16];
        fragments(a, x, hscale);
        let (two_c, first): (u32, pred);
        let (n_f, yn): (f32, f32);
        shl.b32(two_c, c, 1);
        setp.eq.u32(first, c, 0);
        cvt.rn.f32.u32(n_f, count);
        div.rn.f32(yn, 1.0, n_f);
        let dz: [f32; 104];
        for s in 0..2 {
            let z: [f32; 52];
            for nb in 0..13 {
                let (k, d): ([bf16x2; 4], [f32; 4]);
                ld.global
                    .v4
                    .b32((k[0], k[1], k[2], k[3]), [key_at + 512 * nb]);
                mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                    (d[0], d[1], d[2], d[3]),
                    (a[8 * s], a[8 * s + 1], a[8 * s + 2], a[8 * s + 3]),
                    (k[0], k[1]),
                    (zero, zero, zero, zero),
                );
                mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                    (d[0], d[1], d[2], d[3]),
                    (a[8 * s + 4], a[8 * s + 5], a[8 * s + 6], a[8 * s + 7]),
                    (k[2], k[3]),
                    (d[0], d[1], d[2], d[3]),
                );
                for h in 0..2 {
                    for e in 0..2 {
                        mov.f32(z[26 * h + 2 * nb + e], d[2 * h + e]);
                    }
                }
            }
            let li: [f32; 2];
            for h in 0..2 {
                mov.f32(li[h], 1.0);
            }
            if !logits_on {
                bra.uni(no_logits);
            }
            logits_norm(li, z);
            for h in 0..2 {
                for q in 0..26 {
                    mul.rn.f32(z[26 * h + q], z[26 * h + q], li[h]);
                }
            }
            label(no_logits);
            for h in 0..2 {
                let r = 2 * s + h;
                let (target, tc, m, total, peer, fv): (u32, u32, f32, f32, f32, f32);
                shr.u32(target, tok[r], 16);
                sub.u32(tc, target, two_c);
                selp.f32(z[26 * h + 24], z[26 * h + 24], -3.4e38, first);
                mov.f32(m, z[26 * h]);
                for qi in 1..25 {
                    max.f32(m, m, z[26 * h + qi]);
                }
                for bb in 0..2 {
                    shfl.sync.bfly.b32(peer, m, 1 << bb, 31, ALL);
                    max.f32(m, m, peer);
                }
                note(
                    "the exponentials of the target and of the other classes apart: the derivative at",
                );
                note(
                    "the target is the share of the others, which FP32 has to all of its digits where",
                );
                note("the share of the target less one has none");
                let (rest, own): (f32, f32);
                mov.f32(rest, 0.0);
                mov.f32(own, 0.0);
                for qi in 0..25 {
                    let (e, part): (f32, f32);
                    let label: pred;
                    sub.rn.f32(e, z[26 * h + qi], m);
                    mul.rn.f32(e, e, 1.4426950408889634);
                    ex2.approx.f32(e, e);
                    setp.eq.u32(label, tc, 8 * (qi / 2) + qi % 2);
                    selp.f32(part, 0.0, e, label);
                    add.rn.f32(rest, rest, part);
                    selp.f32(part, e, 0.0, label);
                    add.rn.f32(own, own, part);
                }
                for bb in 0..2 {
                    shfl.sync.bfly.b32(peer, rest, 1 << bb, 31, ALL);
                    add.rn.f32(rest, rest, peer);
                    shfl.sync.bfly.b32(peer, own, 1 << bb, 31, ALL);
                    add.rn.f32(own, own, peer);
                }
                add.rn.f32(total, rest, own);
                note("the gradient of the scores of the row, and its dot with the scores");
                let (yt, dot): (f32, f32);
                div.rn.f32(yt, 1.0, total);
                selp.f32(fv, yn, 0.0, valid[r]);
                mul.rn.f32(rest, rest, yt);
                neg.f32(rest, rest);
                mov.f32(dot, 0.0);
                for qi in 0..25 {
                    let e: f32;
                    let (label, off): (pred, pred);
                    sub.rn.f32(e, z[26 * h + qi], m);
                    mul.rn.f32(e, e, 1.4426950408889634);
                    ex2.approx.f32(e, e);
                    mul.rn.f32(e, e, yt);
                    setp.eq.u32(label, tc, 8 * (qi / 2) + qi % 2);
                    selp.f32(e, rest, e, label);
                    mul.rn.f32(e, e, fv);
                    if qi == 24 {
                        setp.eq.u32(off, c, 0);
                        selp.f32(e, e, 0.0, off);
                    }
                    mov.f32(dz[26 * r + qi], e);
                    fma.rn.f32(dot, z[26 * h + qi], e, dot);
                }
                mov.f32(dz[26 * r + 25], 0.0);
                note("the adjoint of the norm of the scores");
                if !logits_on {
                    bra.uni(no_adjoint);
                }
                for bb in 0..2 {
                    shfl.sync.bfly.b32(peer, dot, 1 << bb, 31, ALL);
                    add.rn.f32(dot, dot, peer);
                }
                mul.rn.f32(dot, dot, -1.0 / (P as f32));
                for qi in 0..25 {
                    fma.rn
                        .f32(dz[26 * r + qi], z[26 * h + qi], dot, dz[26 * r + qi]);
                    mul.rn.f32(dz[26 * r + qi], dz[26 * r + qi], li[h]);
                }
                if true {
                    let off: pred;
                    setp.eq.u32(off, c, 0);
                    selp.f32(dz[26 * r + 24], dz[26 * r + 24], 0.0, off);
                }
                label(no_adjoint);
            }
        }

        note("back through the readout, the classes 32 at a time");
        let (dh, dn): ([f32; 32], [f32; 32]);
        let col: u32;
        for j in 0..32 {
            mov.f32(dn[j], 0.0);
        }
        let kt_at: u64;
        mov.u64(kt_at, kt0);
        for b in 0..4 {
            for r in 0..4 {
                for m in 0..8 {
                    if 8 * b + m < 26 {
                        mov.f32(dh[8 * r + m], dz[26 * r + 8 * b + m]);
                    } else {
                        mov.f32(dh[8 * r + m], 0.0);
                    }
                }
            }
            put_exchange(put_at, dh);
            bar.warp.sync(ALL);
            back_tile::<32>(dn, x, hscale, exch, kt_at, part0, b2, b1, b0);
            bar.sync(0);
            let (v, out, lane_t, j_t, kk): ([f32; 4], [f32; 4], u32, u32, u32);
            shr.u32(lane_t, t, 3);
            and.b32(j_t, t, 7);
            mov.u32(col, partial_base);
            mad.lo.u32(col, lane_t, 128, col);
            mad.lo.u32(col, j_t, 16, col);
            for e in 0..4 {
                mov.f32(out[e], 0.0);
            }
            for w in 0..TRAIN_WARPS {
                ld.shared.v4.f32((v[0], v[1], v[2], v[3]), [col + 4096 * w]);
                for e in 0..4 {
                    add.rn.f32(out[e], out[e], v[e]);
                }
            }
            let (q64, row_k, lo): (u64, u32, u32);
            let keep: pred;
            shr.u32(lo, lane_t, 3);
            and.b32(kk, lane_t, 3);
            mad.lo.u32(row_k, lo, 8, 0);
            mad.lo.u32(row_k, kk, 2, row_k);
            shr.u32(lo, lane_t, 2);
            and.b32(lo, lo, 1);
            add.u32(row_k, row_k, lo);
            shl.b32(j_t, j_t, 2);
            add.u32(j_t, j_t, 32 * b);
            mad.wide.u32(q64, half, 4 * P * W, dkeys);
            mad.wide.u32(q64, slot, 8 * P * W, q64);
            for e in 0..4 {
                let (pp, qq): (u64, u32);
                add.u32(qq, j_t, e);
                setp.lt.u32(keep, qq, P);
                mad.wide.u32(pp, qq, 128, q64);
                mad.wide.u32(pp, row_k, 4, pp);
                if keep {
                    st.global.f32([pp], out[e]);
                }
            }
            bar.sync(0);
            add.u64(kt_at, kt_at, 4 * 32 * 32);
        }

        note("back through the final norm");
        let y: [f32; 32];
        for j in 0..32 {
            mov.f32(g[j], dn[j]);
        }
        if !hidden_on {
            bra.uni(raw_hidden);
        }
        for r in 0..4 {
            for m in 0..8 {
                mul.rn.f32(y[8 * r + m], x[8 * r + m], hscale[r]);
            }
        }
        adjoint(g, y, hscale, channel_mean);
        label(raw_hidden);
    }

    /// One training batch of 512 rows, forward and backward, without the sums over the rows of the
    /// two halves that a block has. A block has 256 rows in eight warps of 32. The forward pass is
    /// in BF16 on the tensor cores, whose factors are the rows and the weights rounded to BF16, and
    /// whose sums are in FP32. The backward pass is in FP32, and takes the unrounded factors.
    ///
    /// The sum of a batch is the sum of the two halves, which `update` takes: `grads` has the
    /// gradient of every matrix of the half in the order of the weights, `dkeys` of the keys, and
    /// `draws` the gradient at the operands' sum of each row.
    #[reqntid(TRAIN_THREADS)]
    pub unsafe extern "ptx-kernel" fn train(
        grads: *mut f32,
        dkeys: *mut f32,
        draws: *mut f32,
        xs: *mut f32,
        tables: *const f32,
        keys: *const u32,
        frags: *const u32,
        at: *const f32,
        kt: *const f32,
        masks: *const u32,
        tokens: *const u32,
        bases: *const u32,
        counts: *const u32,
        params_bytes: u32,
        depth: u32,
        column: u32,
        cap: u32,
        scale: f32,
        kind: u32,
        channel_mean: f32,
    ) {
        let exchange: shared<[f32; TRAIN_WARPS * 1024], 16>;
        let partial: shared<[f32], 16>;
        let (t, warp, lane, r0, c, block, slot, half, mask): (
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
        let p: u64;
        mov.u32(t, tid.x);
        shr.u32(warp, t, 5);
        and.b32(lane, t, 31);
        shr.u32(r0, lane, 2);
        and.b32(c, lane, 3);
        mov.u32(block, ctaid.x);
        shr.u32(slot, block, 1);
        and.b32(half, block, 1);
        mad.wide.u32(p, slot, 4, masks);
        ld.global.u32(mask, [p]);
        let (x_on, ffn, skip, pre_on, branch_on, hidden_on, logits_on, stop): (
            pred,
            pred,
            pred,
            pred,
            pred,
            pred,
            pred,
            pred,
        );
        let first_row: u32;
        flag::<{ DONE }>(stop, mask);
        if stop {
            ret();
        }
        let (bi, count): (u32, u32);
        mad.wide.u32(p, slot, 4, bases);
        ld.global.u32(bi, [p]);
        add.u32(bi, bi, column);
        setp.ge.u32(stop, bi, cap);
        if stop {
            ret();
        }
        mad.wide.u32(p, bi, 4, counts);
        ld.global.u32(count, [p]);
        mul.lo.u32(first_row, half, 256);
        setp.ge.u32(stop, first_row, count);
        if stop {
            ret();
        }
        flag::<{ FFN_INPUT | SKIP }>(x_on, mask);
        flag::<{ FFN_INPUT }>(ffn, mask);
        flag::<{ SKIP }>(skip, mask);
        flag::<{ PRE_RELU }>(pre_on, mask);
        flag::<{ BRANCH }>(branch_on, mask);
        flag::<{ HIDDEN }>(hidden_on, mask);
        flag::<{ LOGITS }>(logits_on, mask);

        note("the rows of the lane, and what the kernel reads and writes");
        let lane_row: u32;
        let tok: [u32; 4];
        let valid: [pred; 4];
        mad.lo.u32(lane_row, warp, 32, first_row);
        add.u32(lane_row, lane_row, r0);
        mad.wide.u32(p, bi, 4 * BATCH_ROWS, tokens);
        mad.wide.u32(p, lane_row, 4, p);
        for r in 0..4 {
            let off = 16 * (r / 2) + 8 * (r % 2);
            let row: u32;
            ld.global.u32(tok[r], [p + 4 * off]);
            add.u32(row, lane_row, off);
            setp.lt.u32(valid[r], row, count);
        }
        let (num_at, den_at, key_at, layer0, tile0, x0, kt0): (u64, u64, u64, u64, u64, u64, u64);
        mad.wide.u32(num_at, slot, 4 * TABLE, tables);
        mad.wide.u32(num_at, c, 32, num_at);
        add.u64(den_at, num_at, 4 * P * W);
        mad.wide.u32(key_at, slot, 4 * KEY_WORDS, keys);
        mad.wide.u32(key_at, lane, 16, key_at);
        let sd: u32;
        mul.lo.u32(sd, slot, depth);
        mad.wide.u32(layer0, sd, 4 * LAYER_WORDS, frags);
        mad.wide.u32(layer0, lane, 16, layer0);
        mad.wide.u32(tile0, sd, 4 * W * W, at);
        mad.wide.u32(tile0, c, 32, tile0);
        mad.wide.u32(kt0, slot, 4 * 128 * 32, kt);
        mad.wide.u32(kt0, c, 32, kt0);
        let bd: u32;
        mul.lo.u32(bd, block, depth);
        mul.wide.u32(x0, bd, 8 * X_BYTES);
        add.u64(x0, x0, xs);
        mad.wide.u32(x0, warp, X_BYTES, x0);
        mad.wide.u32(x0, lane, 16, x0);

        note("the exchange buffer of the warp and its sums");
        let (exch, part_at): (u32, u32);
        mov.u32(exch, exchange);
        mad.lo.u32(exch, warp, 4096, exch);
        mad.lo.u32(exch, r0, 16, exch);
        mov.u32(part_at, partial);
        mad.lo.u32(part_at, warp, 4096, part_at);
        mad.lo.u32(part_at, lane, 128, part_at);
        let (put_at, part0): (u32, u32);
        mad.lo.u32(put_at, c, 256, exch);
        mov.u32(part0, part_at);

        let (b2, b1, b0): (pred, pred, pred);
        let rb: u32;
        and.b32(rb, r0, 4);
        setp.ne.u32(b2, rb, 0);
        and.b32(rb, r0, 2);
        setp.ne.u32(b1, rb, 0);
        and.b32(rb, r0, 1);
        setp.ne.u32(b0, rb, 0);

        note("the rows of the lane, and the layers, which save the rows they start from");
        let (x, pre): ([f32; 32], [f32; 32]);
        let (a, b): ([bf16x2; 16], [bf16x2; 16]);
        let (inv, nscale, xscale, s2): ([f32; 4], [f32; 4], [f32; 4], [f32; 4]);
        let (zero, left): (f32, u32);
        let more: pred;
        let (x_at, layer_at): (u64, u64);
        mov.f32(zero, 0.0);
        embed(x, num_at, den_at, tok);
        mov.u64(x_at, x0);
        mov.u64(layer_at, layer0);
        mov.u32(left, depth);
        let relu_on: pred;
        setp.eq.u32(relu_on, kind, RELU);
        label(layers);
        for r in 0..4 {
            for q in 0..2 {
                st.global.v4.f32(
                    [x_at + 512 * (2 * r + q)],
                    (
                        x[8 * r + 4 * q],
                        x[8 * r + 4 * q + 1],
                        x[8 * r + 4 * q + 2],
                        x[8 * r + 4 * q + 3],
                    ),
                );
            }
        }
        blocks(b, layer_at);
        layer_forward(
            pre,
            a,
            b,
            x,
            inv,
            nscale,
            xscale,
            zero,
            x_on,
            ffn,
            skip,
            channel_mean,
        );
        if !pre_on {
            bra.uni(no_pre);
        }
        quad_norm(inv, pre, channel_mean);
        for r in 0..4 {
            for m in 0..8 {
                mul.rn.f32(pre[8 * r + m], pre[8 * r + m], inv[r]);
            }
        }
        label(no_pre);
        if relu_on {
            bra.uni(relu_forward);
        }
        activation_tile::<false>(pre, pre, kind);
        bra.uni(activated);
        label(relu_forward);
        for j in 0..32 {
            max.f32(pre[j], pre[j], 0.0);
        }
        label(activated);
        for r in 0..4 {
            mov.f32(s2[r], scale);
        }
        if !branch_on {
            bra.uni(no_branch);
        }
        quad_norm(inv, pre, channel_mean);
        for r in 0..4 {
            mul.rn.f32(s2[r], inv[r], scale);
        }
        label(no_branch);
        for r in 0..4 {
            for m in 0..8 {
                let u: f32;
                mul.rn.f32(u, x[8 * r + m], xscale[r]);
                fma.rn.f32(x[8 * r + m], pre[8 * r + m], s2[r], u);
            }
        }
        add.u64(x_at, x_at, 8 * X_BYTES);
        add.u64(layer_at, layer_at, 4 * LAYER_WORDS);
        sub.u32(left, left, 1);
        setp.ne.u32(more, left, 0);
        if more {
            bra.uni(layers);
        }

        let g: [f32; 32];
        let partial_base: u32;
        mov.u32(partial_base, partial);
        readout_gradient(
            g,
            x,
            tok,
            valid,
            count,
            key_at,
            kt0,
            dkeys,
            c,
            slot,
            half,
            t,
            hidden_on,
            logits_on,
            zero,
            exch,
            put_at,
            part0,
            partial_base,
            b2,
            b1,
            b0,
            channel_mean,
        );

        note("back through the layers");
        sub.u64(x_at, x_at, 8 * X_BYTES);
        sub.u64(layer_at, layer_at, 4 * LAYER_WORDS);
        let tile_at: u64;
        mul.lo.u32(left, depth, 1);
        sub.u32(left, left, 1);
        mad.wide.u32(tile_at, left, 4 * W * W, tile0);
        let (grad_at, grad0): (u64, u64);
        let (gb, gd): (u32, u32);
        mov.u32(gb, half);
        mad.lo.u32(gb, slot, 2, gb);
        mul.lo.u32(gd, gb, 1);
        mad.wide.u32(grad0, gd, params_bytes, grads);
        add.u64(grad0, grad0, 4 * E);
        mad.wide.u32(grad_at, left, 4 * W * W, grad0);
        mov.u32(left, depth);
        label(layers_back);
        load_rows(x, x_at);
        blocks(b, layer_at);
        layer_forward(
            pre,
            a,
            b,
            x,
            inv,
            nscale,
            xscale,
            zero,
            x_on,
            ffn,
            skip,
            channel_mean,
        );
        let (inv4, inv5): ([f32; 4], [f32; 4]);
        for r in 0..4 {
            mov.f32(inv4[r], 1.0);
            mov.f32(inv5[r], 1.0);
        }
        if !pre_on {
            bra.uni(no_pre_back);
        }
        quad_norm(inv4, pre, channel_mean);
        for r in 0..4 {
            for m in 0..8 {
                mul.rn.f32(pre[8 * r + m], pre[8 * r + m], inv4[r]);
            }
        }
        label(no_pre_back);
        let (act, d): ([f32; 32], [f32; 32]);
        if relu_on {
            bra.uni(relu_recompute);
        }
        activation_tile::<false>(act, pre, kind);
        bra.uni(recomputed);
        label(relu_recompute);
        for j in 0..32 {
            max.f32(act[j], pre[j], 0.0);
        }
        label(recomputed);
        for j in 0..32 {
            mul.rn.f32(d[j], g[j], scale);
        }
        if !branch_on {
            bra.uni(no_branch_back);
        }
        quad_norm(inv5, act, channel_mean);
        for r in 0..4 {
            for m in 0..8 {
                mul.rn.f32(act[8 * r + m], act[8 * r + m], inv5[r]);
            }
        }
        adjoint(d, act, inv5, channel_mean);
        label(no_branch_back);
        if relu_on {
            bra.uni(relu_adjoint);
        }
        activation_tile::<true>(d, pre, kind);
        bra.uni(activation_adjoint);
        label(relu_adjoint);
        for j in 0..32 {
            let pos: pred;
            setp.gt.f32(pos, pre[j], 0.0);
            selp.f32(d[j], d[j], 0.0, pos);
        }
        label(activation_adjoint);
        if !pre_on {
            bra.uni(no_pre_adjoint);
        }
        adjoint(d, pre, inv4, channel_mean);
        label(no_pre_adjoint);
        put_exchange(put_at, d);
        bar.warp.sync(ALL);
        let dn: [f32; 32];
        for j in 0..32 {
            mov.f32(dn[j], 0.0);
        }
        back_tile::<32>(dn, x, nscale, exch, tile_at, part0, b2, b1, b0);
        store_matrix_gradient(grad_at, partial_base, t);

        note("the gradient of the layer's input, through the norm if the mask has it");
        input_adjoint(g, x, dn, inv, x_on, ffn, skip, channel_mean);
        sub.u64(x_at, x_at, 8 * X_BYTES);
        sub.u64(layer_at, layer_at, 4 * LAYER_WORDS);
        sub.u64(tile_at, tile_at, 4 * W * W);
        sub.u64(grad_at, grad_at, 4 * W * W);
        sub.u32(left, left, 1);
        setp.ne.u32(more, left, 0);
        if more {
            bra.uni(layers_back);
        }

        note("the gradient at the sum of the operands of each row");
        let (draw_at, two_c): (u64, u32);
        shl.b32(two_c, c, 1);
        mad.wide.u32(draw_at, slot, 4 * BATCH_ROWS * W, draws);
        mad.wide.u32(draw_at, two_c, 4, draw_at);
        mad.wide.u32(draw_at, lane_row, 4 * W, draw_at);
        put_draws(draw_at, g);
    }

    /// Apply the input sum's adjoint before distributing its gradient to the two operand tables.
    fn operand_sum_adjoint(
        g: [f32; 32], num: u64, den: u64, tokens: u64, warp: u32, r0: u32,
        half: u32, count: u32, sum_on: pred, channel_mean: f32,
    ) {
        let idle: pred;
        warp_idle(idle, warp, half, count);
        or.pred(idle, idle, !sum_on);
        if idle {
            bra.uni(done);
        }
        let row: u32;
        let at: u64;
        let tok: [u32; 4];
        mad.lo.u32(row, warp, 32, r0);
        mad.lo.u32(row, half, 256, row);
        mad.wide.u32(at, row, 4, tokens);
        for r in 0..4 {
            let off = 16 * (r / 2) + 8 * (r % 2);
            ld.global.u32(tok[r], [at + 4 * off]);
        }
        let x: [f32; 32];
        let inv: [f32; 4];
        embed(x, num, den, tok);
        quad_norm(inv, x, channel_mean);
        scale_rows(x, inv);
        adjoint(g, x, inv, channel_mean);
        label(done);
    }

    /// One update of the projected matrices of every slot: forward, backward and AdamW of a batch,
    /// and the BF16 fragments of the new matrices. A block has a slot, and takes its batch in two
    /// halves of 256 rows, one after the other. It keeps a layer's matrices in shared memory while
    /// it goes back through it, so that they can be updated in place before the next.
    ///
    /// `dkeys` and `draws` are as `train` leaves them, for `update_words`.
    #[reqntid(TRAIN_THREADS)]
    #[instances((false, 1, false), (false, 2, false), (true, 2, false), (false, 1, true), (false, 2, true), (true, 2, true))]
    pub unsafe extern "ptx-kernel" fn train_projected<const PROBE: bool, const PHASE: u32, const SILU_ON: bool>(
        params: *mut f32,
        moments: *mut f32,
        variances: *mut f32,
        frags: *mut u32,
        gradients: *mut f32,
        dkeys: *mut f32,
        draws: *mut f32,
        xs: *mut f32,
        tables: *const f32,
        keys: *const u32,
        kt: *const f32,
        masks: *const u32,
        tokens: *const u32,
        bases: *const u32,
        counts: *const u32,
        scalars: *const f32,
        params_bytes: u32,
        depth: u32,
        column: u32,
        cap: u32,
        scale: f32,
        channel_mean: f32,
        first_mix: f32,
        beta2: f32,
        second_mix: f32,
        epsilon: f32,
    ) {
        let buffers: shared<[f32], 16>;
        let (t, warp, lane, r0, c, slot, half, mask): (u32, u32, u32, u32, u32, u32, u32, u32);
        let p: u64;
        mov.u32(t, tid.x);
        shr.u32(warp, t, 5);
        and.b32(lane, t, 31);
        shr.u32(r0, lane, 2);
        and.b32(c, lane, 3);
        mov.u32(slot, ctaid.x);
        mad.wide.u32(p, slot, 4, masks);
        ld.global.u32(mask, [p]);
        let (x_on, ffn, skip, pre_on, branch_on, down_on, hidden_on, logits_on, stop): (
            pred,
            pred,
            pred,
            pred,
            pred,
            pred,
            pred,
            pred,
            pred,
        );
        flag::<{ DONE }>(stop, mask);
        if stop {
            ret();
        }
        other_activation::<SILU_ON>(stop, mask);
        if stop {
            ret();
        }
        let (bi, count): (u32, u32);
        mad.wide.u32(p, slot, 4, bases);
        ld.global.u32(bi, [p]);
        add.u32(bi, bi, column);
        setp.ge.u32(stop, bi, cap);
        if stop {
            ret();
        }
        mad.wide.u32(p, bi, 4, counts);
        ld.global.u32(count, [p]);
        let two: pred;
        setp.gt.u32(two, count, 256);
        flag::<{ FFN_INPUT | SKIP }>(x_on, mask);
        flag::<{ FFN_INPUT }>(ffn, mask);
        flag::<{ SKIP }>(skip, mask);
        flag::<{ PRE_RELU }>(pre_on, mask);
        flag::<{ BRANCH }>(branch_on, mask);
        flag::<{ DOWN_OUTPUT }>(down_on, mask);
        flag::<{ HIDDEN }>(hidden_on, mask);
        flag::<{ LOGITS }>(logits_on, mask);
        let (gain_on, post_on, sum_on): (pred, pred, pred);
        flag::<{ AFTER_GAIN }>(gain_on, mask);
        flag::<{ POST_ADD }>(post_on, mask);
        flag::<{ OPERAND_SUM }>(sum_on, mask);
        let gain: f32;
        residual_gain(gain, scale, mask);

        note("what the kernel reads and writes, and its buffers in shared memory");
        let (num_at, den_at, key_at, kt0, layer0, rows0, draws0, half_rows, from_slot): (
            u64,
            u64,
            u64,
            u64,
            u64,
            u64,
            u64,
            u64,
            u64,
        );
        let (matrices, base): (u32, u32);
        mad.wide.u32(num_at, slot, 4 * TABLE, tables);
        mad.wide.u32(num_at, c, 32, num_at);
        add.u64(den_at, num_at, 4 * P * W);
        mad.wide.u32(key_at, slot, 4 * KEY_WORDS, keys);
        mad.wide.u32(key_at, lane, 16, key_at);
        mad.wide.u32(kt0, slot, 4 * 128 * 32, kt);
        mad.wide.u32(kt0, c, 32, kt0);
        mul.lo.u32(matrices, slot, depth);
        mad.wide.u32(layer0, matrices, 4 * 4 * LAYER_WORDS, frags);
        mad.wide.u32(rows0, matrices, 2 * 8 * X_BYTES, xs);
        mul.wide.u32(half_rows, depth, 8 * X_BYTES);
        mad.wide.u32(draws0, slot, 4 * BATCH_ROWS * W, draws);
        mov.u32(base, buffers);

        note("the halves of the batch: the layers, which save the rows they start from");
        let (zero, left): (f32, u32);
        let more: pred;
        mov.f32(zero, 0.0);
        if PHASE == 2 {
            bra.uni(skip_forward);
        }
        mov.u32(half, 0);
        label(forward_halves);
        if true {
            let x: [f32; 32];
            let tok: [u32; 4];
            let valid: [pred; 4];
            let lane_row: u32;
            let (x_at, layer_at): (u64, u64);
            mad.lo.u32(lane_row, warp, 32, r0);
            mad.lo.u32(lane_row, half, 256, lane_row);
            mad.wide.u32(p, bi, 4 * BATCH_ROWS, tokens);
            mad.wide.u32(p, lane_row, 4, p);
            for r in 0..4 {
                let off = 16 * (r / 2) + 8 * (r % 2);
                let row: u32;
                ld.global.u32(tok[r], [p + 4 * off]);
                add.u32(row, lane_row, off);
                setp.lt.u32(valid[r], row, count);
            }
            embed(x, num_at, den_at, tok);
            saved_place(x_at, rows0, t);
            mad.wide.u32(layer_at, lane, 16, layer0);
            mov.u32(left, depth);
            let idle: pred;
            warp_idle(idle, warp, half, count);
            if idle {
                bra.uni(layers_done);
            }
            normalize_rows(x, sum_on, channel_mean);
            label(layers);
            for r in 0..4 {
                for q in 0..2 {
                    let i = 8 * r + 4 * q;
                    st.global.v4.f32(
                        [x_at + 512 * (2 * r + q)],
                        (x[i], x[i + 1], x[i + 2], x[i + 3]),
                    );
                }
            }
            projected_forward::<SILU_ON>(
                x,
                layer_at,
                gain,
                x_on,
                ffn,
                skip,
                pre_on,
                branch_on,
                down_on,
                gain_on,
                post_on,
                zero,
                channel_mean,
            );
            add.u64(x_at, x_at, 8 * X_BYTES);
            add.u64(layer_at, layer_at, 4 * 4 * LAYER_WORDS);
            sub.u32(left, left, 1);
            setp.ne.u32(more, left, 0);
            if more {
                bra.uni(layers);
            }
            label(layers_done);
            let g: [f32; 32];
            let (exch, part0, put_at, rows_base): (u32, u32, u32, u32);
            add.u32(rows_base, base, ROWS_AT);
            mad.lo.u32(exch, warp, 4096, base);
            mad.lo.u32(exch, r0, 16, exch);
            mad.lo.u32(part0, warp, 4096, rows_base);
            mad.lo.u32(part0, lane, 128, part0);
            mad.lo.u32(put_at, c, 256, exch);
            let (b2, b1, b0, bit): (pred, pred, pred, u32);
            and.b32(bit, r0, 4);
            setp.ne.u32(b2, bit, 0);
            and.b32(bit, r0, 2);
            setp.ne.u32(b1, bit, 0);
            and.b32(bit, r0, 1);
            setp.ne.u32(b0, bit, 0);
            readout_gradient(
                g,
                x,
                tok,
                valid,
                count,
                key_at,
                kt0,
                dkeys,
                c,
                slot,
                half,
                t,
                hidden_on,
                logits_on,
                zero,
                exch,
                put_at,
                part0,
                rows_base,
                b2,
                b1,
                b0,
                channel_mean,
            );
            let at: u64;
            draw_place(at, draws0, half, t);
            put_draws(at, g);
        }
        add.u64(rows0, rows0, half_rows);
        add.u32(half, half, 1);
        setp.eq.u32(more, half, 1);
        and.pred(more, more, two);
        if more {
            bra.uni(forward_halves);
        }
        if PHASE == 1 {
            ret();
        }
        label(skip_forward);
        mad.wide.u32(rows0, matrices, 2 * 8 * X_BYTES, xs);

        note("back through the layers, the halves of the batch in turn in each");
        let (g, waiting): ([f32; 32], [f32; 32]);
        if true {
            let (at, first, other): (u64, u32, u32);
            mov.u32(first, 0);
            mov.u32(other, 1);
            draw_place(at, draws0, first, t);
            get_draws(g, at);
            draw_place(at, draws0, other, t);
            get_draws(waiting, at);
        }
        let (rate, decay, bc1, root, speed, shrink): (f32, f32, f32, f32, f32, f32);
        mad.wide.u32(p, bi, 16, scalars);
        ld.global.v4.f32((rate, decay, bc1, root), [p]);
        div.rn.f32(speed, rate, bc1);
        mul.rn.f32(shrink, rate, decay);
        sub.rn.f32(shrink, 1.0, shrink);
        note("the layer's rows, fragments and weights, at the first thread");
        let (rows_at, layer_at, tile_at, m_at, v_at, g_at, last): (
            u64,
            u64,
            u64,
            u64,
            u64,
            u64,
            u32,
        );
        sub.u32(last, depth, 1);
        mad.wide.u32(rows_at, last, 8 * X_BYTES, rows0);
        mad.wide.u32(layer_at, last, 4 * 4 * LAYER_WORDS, layer0);
        mul.wide.u32(from_slot, slot, params_bytes);
        add.u64(from_slot, from_slot, 4 * E);
        mad.wide.u32(from_slot, last, 4 * 4 * W * W, from_slot);
        add.u64(tile_at, params, from_slot);
        add.u64(m_at, moments, from_slot);
        add.u64(v_at, variances, from_slot);
        add.u64(g_at, gradients, from_slot);
        mov.u32(half, 0);
        mov.u32(left, depth);
        label(layers_back);
        if true {
            let (from, to): (u64, u32);
            mad.wide.u32(from, t, 16, tile_at);
            mad.lo.u32(to, t, 16, base);
            for q in 0..4 {
                let w: [f32; 4];
                ld.global
                    .v4
                    .f32((w[0], w[1], w[2], w[3]), [from + 4 * W * W * q]);
                st.shared
                    .v4
                    .f32([to + LAYER_AT + 4 * W * W * q], (w[0], w[1], w[2], w[3]));
            }
        }
        let step: u32;
        mov.u32(step, 0);
        label(halves_back);
        let (rows, second, idle): (u64, pred, pred);
        setp.ne.u32(second, half, 0);
        mov.u64(rows, rows_at);
        if second {
            add.u64(rows, rows, half_rows);
        }
        setp.ne.u32(second, step, 0);
        warp_idle(idle, warp, half, count);
        projected_backward::<SILU_ON>(
            g,
            rows,
            layer_at,
            second,
            gain,
            x_on,
            ffn,
            skip,
            pre_on,
            branch_on,
            down_on,
            gain_on,
            post_on,
            idle,
            zero,
            t,
            base,
            channel_mean,
        );
        note("the halves take turns at being first, so they change places once per layer");
        if !two {
            bra.uni(layer_done);
        }
        add.u32(step, step, 1);
        setp.eq.u32(more, step, 2);
        if more {
            bra.uni(layer_done);
        }
        for j in 0..32 {
            let keep: f32;
            mov.f32(keep, g[j]);
            mov.f32(g[j], waiting[j]);
            mov.f32(waiting[j], keep);
        }
        xor.b32(half, half, 1);
        bra.uni(halves_back);
        label(layer_done);

        note("the weights of the layer, four tiles of sixteen weights per thread");
        if true {
            let (value, m, v, grad): ([f32; 16], [f32; 16], [f32; 16], [f32; 16]);
            let (own, own_tile, own_m, own_v, own_fragment): (u32, u64, u64, u64, u64);
            mad.lo.u32(own, t, 16, base);
            mad.wide.u32(own_tile, t, 16, tile_at);
            mad.wide.u32(own_m, t, 16, m_at);
            mad.wide.u32(own_v, t, 16, v_at);
            mad.wide.u32(own_fragment, t, 8, layer_at);
            for q in 0..4 {
                let i = 4 * q;
                ld.shared.v4.f32(
                    (value[i], value[i + 1], value[i + 2], value[i + 3]),
                    [own + LAYER_AT + 4 * W * W * q],
                );
                ld.global.v4.f32(
                    (m[i], m[i + 1], m[i + 2], m[i + 3]),
                    [own_m + 4 * W * W * q],
                );
                ld.global.v4.f32(
                    (v[i], v[i + 1], v[i + 2], v[i + 3]),
                    [own_v + 4 * W * W * q],
                );
                ld.shared.v4.f32(
                    (grad[i], grad[i + 1], grad[i + 2], grad[i + 3]),
                    [own + SUMS_AT + 4 * W * W * q],
                );
            }
            if PROBE {
                let own_g: u64;
                mad.wide.u32(own_g, t, 16, g_at);
                for q in 0..4 {
                    let i = 4 * q;
                    st.global.v4.f32(
                        [own_g + 4 * W * W * q],
                        (grad[i], grad[i + 1], grad[i + 2], grad[i + 3]),
                    );
                }
            }
            for j in 0..16 {
                adamw(
                    value[j], m[j], v[j], grad[j], speed, shrink, root, first_mix, beta2,
                    second_mix, epsilon,
                );
            }
            for q in 0..4 {
                let i = 4 * q;
                let w: [bf16x2; 2];
                st.global.v4.f32(
                    [own_tile + 4 * W * W * q],
                    (value[i], value[i + 1], value[i + 2], value[i + 3]),
                );
                st.global.v4.f32(
                    [own_m + 4 * W * W * q],
                    (m[i], m[i + 1], m[i + 2], m[i + 3]),
                );
                st.global.v4.f32(
                    [own_v + 4 * W * W * q],
                    (v[i], v[i + 1], v[i + 2], v[i + 3]),
                );
                for e in 0..2 {
                    cvt.rn
                        .bf16x2
                        .f32(w[e], value[i + 2 * e + 1], value[i + 2 * e]);
                }
                st.global
                    .v2
                    .b32([own_fragment + 4 * LAYER_WORDS * q], (w[0], w[1]));
            }
        }
        sub.u64(rows_at, rows_at, 8 * X_BYTES);
        sub.u64(layer_at, layer_at, 4 * 4 * LAYER_WORDS);
        sub.u64(tile_at, tile_at, 4 * 4 * W * W);
        sub.u64(m_at, m_at, 4 * 4 * W * W);
        sub.u64(v_at, v_at, 4 * 4 * W * W);
        sub.u64(g_at, g_at, 4 * 4 * W * W);
        sub.u32(left, left, 1);
        setp.ne.u32(more, left, 0);
        if more {
            bra.uni(layers_back);
        }
        if true {
            let (at, other): (u64, u32);
            let batch: u64;
            mad.wide.u32(batch, bi, 4 * BATCH_ROWS, tokens);
            operand_sum_adjoint(g, num_at, den_at, batch, warp, r0, half, count, sum_on, channel_mean);
            draw_place(at, draws0, half, t);
            put_draws(at, g);
            if !two {
                bra.uni(first_only);
            }
            xor.b32(other, half, 1);
            operand_sum_adjoint(waiting, num_at, den_at, batch, warp, r0, other, count, sum_on, channel_mean);
            draw_place(at, draws0, other, t);
            put_draws(at, waiting);
            label(first_only);
        }
    }

    /// The gradient of a row before its norm, from the gradient `g` of the normalized row `y`,
    /// whose reciprocal RMS is `inv`.
    fn unit_adjoint(g: [f32; 32], y: [f32; 32], inv: f32, channel_mean: f32) {
        let dot: f32;
        mul.rn.f32(dot, y[0], g[0]);
        for j in 1..32 {
            fma.rn.f32(dot, y[j], g[j], dot);
        }
        let negative_mean: f32;
        neg.f32(negative_mean, channel_mean);
        mul.rn.f32(dot, dot, negative_mean);
        for j in 0..32 {
            fma.rn.f32(g[j], y[j], dot, g[j]);
            mul.rn.f32(g[j], g[j], inv);
        }
    }

    /// One AdamW update of a value and its state: `p` is the weight, `m` and `v` its moments, and
    /// `g` its gradient, which is used up. `speed` is the learning rate over the bias correction of
    /// `m`, and `root` the square root of the one of `v`.
    fn adamw(
        p: f32,
        m: f32,
        v: f32,
        g: f32,
        speed: f32,
        shrink: f32,
        root: f32,
        first_mix: f32,
        beta2: f32,
        second_mix: f32,
        epsilon: f32,
    ) {
        let z: f32;
        sub.rn.f32(z, g, m);
        fma.rn.f32(m, first_mix, z, m);
        mul.rn.f32(z, g, g);
        mul.rn.f32(v, v, beta2);
        fma.rn.f32(v, second_mix, z, v);
        sqrt.rn.f32(z, v);
        div.rn.f32(z, z, root);
        add.rn.f32(z, z, epsilon);
        mul.rn.f32(g, m, speed);
        div.rn.f32(g, g, z);
        mul.rn.f32(p, p, shrink);
        sub.rn.f32(p, p, g);
    }

    /// The words of E: one update of each row, whose gradient comes from its lookups by the
    /// operands (numerator and denominator) and from the keys. The sites that the mask normalizes
    /// take their gradient through the norm of the row. One block per slot, one thread per word.
    #[reqntid(97)]
    #[instances((false, false), (true, false), (false, true), (true, true))]
    pub unsafe extern "ptx-kernel" fn update_words<const PROBE: bool, const SGD: bool>(
        params: *mut f32,
        moments: *mut f32,
        variances: *mut f32,
        gradients: *mut f32,
        dkeys: *const f32,
        draws: *const f32,
        masks: *const u32,
        bases: *const u32,
        counts: *const u32,
        scalars: *const f32,
        offsets: *const u32,
        entries: *const u32,
        params_bytes: u32,
        column: u32,
        cap: u32,
        first_mix: f32,
        beta2: f32,
        second_mix: f32,
        epsilon: f32,
        embedding_decay: f32,
        channel_mean: f32,
    ) {
        let (slot, word, mask, bi, count): (u32, u32, u32, u32, u32);
        let (p, q): (u64, u64);
        let (stop, two): (pred, pred);
        mov.u32(slot, ctaid.x);
        mov.u32(word, tid.x);
        mad.wide.u32(p, slot, 4, masks);
        ld.global.u32(mask, [p]);
        flag::<{ DONE }>(stop, mask);
        if stop {
            ret();
        }
        mad.wide.u32(p, slot, 4, bases);
        ld.global.u32(bi, [p]);
        add.u32(bi, bi, column);
        setp.ge.u32(stop, bi, cap);
        if stop {
            ret();
        }
        mad.wide.u32(p, bi, 4, counts);
        ld.global.u32(count, [p]);
        setp.gt.u32(two, count, 256);
        let (rate, decay, bc1, root, speed, shrink): (f32, f32, f32, f32, f32, f32);
        if SGD {
            ld.global.f32(rate, [scalars]);
        } else {
            mad.wide.u32(p, bi, 16, scalars);
            ld.global.v4.f32((rate, decay, bc1, root), [p]);
            div.rn.f32(speed, rate, bc1);
            mul.rn.f32(shrink, rate, embedding_decay);
            sub.rn.f32(shrink, 1.0, shrink);
        }

        note("the state of the word");
        let (value, m, v): ([f32; 32], [f32; 32], [f32; 32]);
        let (pp, mp, vp): (u64, u64, u64);
        mad.wide.u32(pp, slot, params_bytes, params);
        mad.wide.u32(pp, word, 4 * W, pp);
        if !SGD {
            mad.wide.u32(mp, slot, params_bytes, moments);
            mad.wide.u32(mp, word, 4 * W, mp);
            mad.wide.u32(vp, slot, params_bytes, variances);
            mad.wide.u32(vp, word, 4 * W, vp);
        }
        for k in 0..8 {
            ld.global.v4.f32(
                (
                    value[4 * k],
                    value[4 * k + 1],
                    value[4 * k + 2],
                    value[4 * k + 3],
                ),
                [pp + 16 * k],
            );
            if !SGD {
                ld.global.v4.f32(
                    (m[4 * k], m[4 * k + 1], m[4 * k + 2], m[4 * k + 3]),
                    [mp + 16 * k],
                );
                ld.global.v4.f32(
                    (v[4 * k], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3]),
                    [vp + 16 * k],
                );
            }
        }

        note("the gradient of the word as a class, from the halves of the batch");
        let (gk, half): ([f32; 32], [f32; 4]);
        let kp: u64;
        mad.wide.u32(kp, slot, 8 * P * W, dkeys);
        mad.wide.u32(kp, word, 4 * W, kp);
        for k in 0..8 {
            ld.global.v4.f32(
                (gk[4 * k], gk[4 * k + 1], gk[4 * k + 2], gk[4 * k + 3]),
                [kp + 16 * k],
            );
        }
        if !two {
            bra(one_half);
        }
        for k in 0..8 {
            ld.global.v4.f32(
                (half[0], half[1], half[2], half[3]),
                [kp + 4 * P * W + 16 * k],
            );
            for e in 0..4 {
                add.rn.f32(gk[4 * k + e], gk[4 * k + e], half[e]);
            }
        }
        label(one_half);

        note("the gradients at the operands, in row order of the lookups");
        let (gn, gd, dx): ([f32; 32], [f32; 32], [f32; 32]);
        let (at, end, entry, row): (u32, u32, u32, u32);
        let (second, more): (pred, pred);
        let (op, ep, rp): (u64, u64, u64);
        for j in 0..32 {
            mov.f32(gn[j], 0.0);
            mov.f32(gd[j], 0.0);
        }
        mad.wide.u32(op, bi, 4 * (P + 1), offsets);
        mad.wide.u32(op, word, 4, op);
        ld.global.u32(at, [op]);
        ld.global.u32(end, [op + 4]);
        mad.wide.u32(ep, bi, 4 * 2 * BATCH_ROWS, entries);
        mad.wide.u32(rp, slot, 4 * BATCH_ROWS * W, draws);
        setp.ge.u32(more, at, end);
        if more {
            bra(looked);
        }
        label(lookup);
        mad.wide.u32(q, at, 4, ep);
        ld.global.u32(entry, [q]);
        shr.u32(row, entry, 1);
        and.b32(entry, entry, 1);
        setp.ne.u32(second, entry, 0);
        mad.wide.u32(q, row, 4 * W, rp);
        for k in 0..8 {
            ld.global.v4.f32(
                (dx[4 * k], dx[4 * k + 1], dx[4 * k + 2], dx[4 * k + 3]),
                [q + 16 * k],
            );
        }
        for k in 0..16 {
            let (even, odd): (f32, f32);
            let (n0, n1): (f32, f32);
            note("the denominator is E[b] after the rotation, so its gradient comes back rotated");
            neg.f32(odd, dx[2 * k]);
            selp.f32(even, dx[2 * k + 1], dx[2 * k], second);
            selp.f32(odd, odd, dx[2 * k + 1], second);
            add.rn.f32(n0, gn[2 * k], even);
            add.rn.f32(n1, gn[2 * k + 1], odd);
            selp.f32(gn[2 * k], gn[2 * k], n0, second);
            selp.f32(gn[2 * k + 1], gn[2 * k + 1], n1, second);
            add.rn.f32(n0, gd[2 * k], even);
            add.rn.f32(n1, gd[2 * k + 1], odd);
            selp.f32(gd[2 * k], n0, gd[2 * k], second);
            selp.f32(gd[2 * k + 1], n1, gd[2 * k + 1], second);
        }
        add.u32(at, at, 1);
        setp.lt.u32(more, at, end);
        if more {
            bra(lookup);
        }
        label(looked);

        note(
            "the gradients of the normalized sites, through the norm of the row, and the raw ones",
        );
        let (num_on, den_on, cls_on, any_on): (pred, pred, pred, pred);
        let (bits, s, inv): (u32, f32, f32);
        let (g, raw, y): ([f32; 32], [f32; 32], [f32; 32]);
        flag::<{ NUMERATOR }>(num_on, mask);
        flag::<{ DENOMINATOR }>(den_on, mask);
        flag::<{ CLASS }>(cls_on, mask);
        and.b32(bits, mask, NUMERATOR | DENOMINATOR | CLASS);
        setp.ne.u32(any_on, bits, 0);
        for j in 0..32 {
            let (a, b, c0): (f32, f32, f32);
            let t0: f32;
            selp.f32(a, gn[j], 0.0, num_on);
            selp.f32(b, gd[j], 0.0, den_on);
            selp.f32(c0, gk[j], 0.0, cls_on);
            add.rn.f32(t0, a, b);
            add.rn.f32(g[j], t0, c0);
            selp.f32(a, 0.0, gn[j], num_on);
            selp.f32(b, 0.0, gd[j], den_on);
            selp.f32(c0, 0.0, gk[j], cls_on);
            add.rn.f32(t0, a, b);
            add.rn.f32(raw[j], t0, c0);
        }
        if !any_on {
            bra.uni(no_norm);
        }
        mul.rn.f32(s, value[0], value[0]);
        for j in 1..32 {
            fma.rn.f32(s, value[j], value[j], s);
        }
        fma.rn.f32(s, s, channel_mean, 0.00001);
        rsqrt.approx.f32(inv, s);
        rescue_word(inv, value, channel_mean);
        for j in 0..32 {
            mul.rn.f32(y[j], value[j], inv);
        }
        unit_adjoint(g, y, inv, channel_mean);
        label(no_norm);
        for j in 0..32 {
            if any_on {
                add.rn.f32(g[j], g[j], raw[j]);
            } else {
                mov.f32(g[j], raw[j]);
            }
        }
        if PROBE {
            let at_g: u64;
            mad.wide.u32(at_g, slot, params_bytes, gradients);
            mad.wide.u32(at_g, word, 4 * W, at_g);
            for k in 0..8 {
                st.global.v4.f32(
                    [at_g + 16 * k],
                    (g[4 * k], g[4 * k + 1], g[4 * k + 2], g[4 * k + 3]),
                );
            }
        }
        if SGD {
            let negative_rate: f32;
            neg.f32(negative_rate, rate);
            for j in 0..32 {
                fma.rn.f32(value[j], negative_rate, g[j], value[j]);
            }
        } else {
            for j in 0..32 {
                adamw(
                    value[j], m[j], v[j], g[j], speed, shrink, root, first_mix, beta2, second_mix,
                    epsilon,
                );
            }
        }
        for k in 0..8 {
            st.global.v4.f32(
                [pp + 16 * k],
                (
                    value[4 * k],
                    value[4 * k + 1],
                    value[4 * k + 2],
                    value[4 * k + 3],
                ),
            );
            if !SGD {
                st.global.v4.f32(
                    [mp + 16 * k],
                    (m[4 * k], m[4 * k + 1], m[4 * k + 2], m[4 * k + 3]),
                );
                st.global.v4.f32(
                    [vp + 16 * k],
                    (v[4 * k], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3]),
                );
            }
        }
    }

    /// The matrices of the layers: one update of each weight. One block per layer of each
    /// slot, whose 128 threads take eight weights each.
    #[reqntid(128)]
    #[instances((false, false), (true, false), (false, true), (true, true))]
    pub unsafe extern "ptx-kernel" fn update_matrices<const PROBE: bool, const SGD: bool>(
        params: *mut f32,
        moments: *mut f32,
        variances: *mut f32,
        gradients: *mut f32,
        grads: *const f32,
        masks: *const u32,
        bases: *const u32,
        counts: *const u32,
        scalars: *const f32,
        params_bytes: u32,
        depth: u32,
        column: u32,
        cap: u32,
        first_mix: f32,
        beta2: f32,
        second_mix: f32,
        epsilon: f32,
    ) {
        let (block, t, slot, layer, mask, bi, count, index): (
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
        );
        let p: u64;
        let (stop, two): (pred, pred);
        mov.u32(block, ctaid.x);
        mov.u32(t, tid.x);
        div.u32(slot, block, depth);
        rem.u32(layer, block, depth);
        mad.wide.u32(p, slot, 4, masks);
        ld.global.u32(mask, [p]);
        flag::<{ DONE }>(stop, mask);
        if stop {
            ret();
        }
        mad.wide.u32(p, slot, 4, bases);
        ld.global.u32(bi, [p]);
        add.u32(bi, bi, column);
        setp.ge.u32(stop, bi, cap);
        if stop {
            ret();
        }
        mad.wide.u32(p, bi, 4, counts);
        ld.global.u32(count, [p]);
        setp.gt.u32(two, count, 256);
        let (rate, decay, bc1, root, speed, shrink): (f32, f32, f32, f32, f32, f32);
        if SGD {
            ld.global.f32(rate, [scalars]);
        } else {
            mad.wide.u32(p, bi, 16, scalars);
            ld.global.v4.f32((rate, decay, bc1, root), [p]);
            div.rn.f32(speed, rate, bc1);
            mul.rn.f32(shrink, rate, decay);
            sub.rn.f32(shrink, 1.0, shrink);
        }

        mul.lo.u32(index, layer, W * W);
        add.u32(index, index, E);
        mad.lo.u32(index, t, 8, index);
        let (pp, mp, vp, g0, g1, gp, off): (u64, u64, u64, u64, u64, u64, u64);
        mul.wide.u32(off, index, 4);
        mad.wide.u32(pp, slot, params_bytes, params);
        add.u64(pp, pp, off);
        if !SGD {
            mad.wide.u32(mp, slot, params_bytes, moments);
            add.u64(mp, mp, off);
            mad.wide.u32(vp, slot, params_bytes, variances);
            add.u64(vp, vp, off);
        }
        note("the halves of the batch have their gradients in the two blocks of the slot");
        let (first_half, half_bytes): (u32, u64);
        mul.lo.u32(first_half, slot, 2);
        mad.wide.u32(g0, first_half, params_bytes, grads);
        add.u64(g0, g0, off);
        mul.wide.u32(half_bytes, params_bytes, 1);
        add.u64(g1, g0, half_bytes);
        mad.wide.u32(gp, slot, params_bytes, gradients);
        add.u64(gp, gp, off);
        let (value, m, v, g): ([f32; 8], [f32; 8], [f32; 8], [f32; 8]);
        let h: [f32; 4];
        for k in 0..2 {
            ld.global.v4.f32(
                (
                    value[4 * k],
                    value[4 * k + 1],
                    value[4 * k + 2],
                    value[4 * k + 3],
                ),
                [pp + 16 * k],
            );
            if !SGD {
                ld.global.v4.f32(
                    (m[4 * k], m[4 * k + 1], m[4 * k + 2], m[4 * k + 3]),
                    [mp + 16 * k],
                );
                ld.global.v4.f32(
                    (v[4 * k], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3]),
                    [vp + 16 * k],
                );
            }
            ld.global.v4.f32(
                (g[4 * k], g[4 * k + 1], g[4 * k + 2], g[4 * k + 3]),
                [g0 + 16 * k],
            );
        }
        if !two {
            bra(half_only);
        }
        for k in 0..2 {
            ld.global.v4.f32((h[0], h[1], h[2], h[3]), [g1 + 16 * k]);
            for e in 0..4 {
                add.rn.f32(g[4 * k + e], g[4 * k + e], h[e]);
            }
        }
        label(half_only);
        if PROBE {
            for k in 0..2 {
                st.global.v4.f32(
                    [gp + 16 * k],
                    (g[4 * k], g[4 * k + 1], g[4 * k + 2], g[4 * k + 3]),
                );
            }
        }
        if SGD {
            let negative_rate: f32;
            neg.f32(negative_rate, rate);
            for j in 0..8 {
                fma.rn.f32(value[j], negative_rate, g[j], value[j]);
            }
        } else {
            for j in 0..8 {
                adamw(
                    value[j], m[j], v[j], g[j], speed, shrink, root, first_mix, beta2, second_mix,
                    epsilon,
                );
            }
        }
        for k in 0..2 {
            st.global.v4.f32(
                [pp + 16 * k],
                (
                    value[4 * k],
                    value[4 * k + 1],
                    value[4 * k + 2],
                    value[4 * k + 3],
                ),
            );
            if !SGD {
                st.global.v4.f32(
                    [mp + 16 * k],
                    (m[4 * k], m[4 * k + 1], m[4 * k + 2], m[4 * k + 3]),
                );
                st.global.v4.f32(
                    [vp + 16 * k],
                    (v[4 * k], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3]),
                );
            }
        }
    }

    /// Close a column of the log of every slot: how many equations were right, and their losses.
    /// The weights become the best of the slot if no earlier column of it was as right. A slot is
    /// done once all equations are right, or a loss is not finite. A column closed with `init` is
    /// of the weights before any update, and the last of the log's `columns`. One block per slot.
    #[reqntid(128)]
    pub unsafe extern "ptx-kernel" fn finish(
        counts_out: *mut u32,
        totals_out: *mut f64,
        best: *mut f32,
        best_correct: *mut u32,
        params: *const f32,
        masks: *mut u32,
        losses: *const f64,
        hits: *const u32,
        bases: *const u32,
        fresh: *const u32,
        columns: u32,
        column: u32,
        cap: u32,
        score_every: u32,
        stop_at_perfect: u32,
        init: u32,
        warps: u32,
        rows: u32,
        params_bytes: u32,
        params_len: u32,
    ) {
        let flags: shared<[u32; 4], 16>;
        let (slot, t, mask, bits): (u32, u32, u32, u32);
        let (p, q): (u64, u64);
        let (stop, is_init): (pred, pred);
        mov.u32(slot, ctaid.x);
        mov.u32(t, tid.x);
        mad.wide.u32(p, slot, 4, masks);
        ld.global.u32(mask, [p]);
        flag::<{ DONE }>(stop, mask);
        if stop {
            ret();
        }
        let (fr, update_at, log_at): (u32, u32, u32);
        mad.wide.u32(p, slot, 4, fresh);
        ld.global.u32(fr, [p]);
        mad.wide.u32(p, slot, 4, bases);
        ld.global.u32(update_at, [p]);
        add.u32(update_at, update_at, column);
        setp.eq.u32(is_init, init, 1);
        if !is_init {
            bra(ordinary_column);
        }
        setp.ne.u32(stop, fr, 1);
        mov.u32(log_at, columns);
        sub.u32(log_at, log_at, 1);
        bra(checked);
        label(ordinary_column);
        skip_score(stop, update_at, cap, score_every);
        mov.u32(log_at, column);
        label(checked);
        if stop {
            ret();
        }

        note("the first thread sums what the slot's warps left, and writes the column");
        let (i, correct, best_now, improved_now): (u32, u32, u32, u32);
        let (sum, part): (f64, f64);
        let (other, more, better, finite, all_right): (pred, pred, pred, pred, pred);
        let (lp, hp, cp, tp): (u64, u64, u64, u64);
        setp.ne.u32(other, t, 0);
        if other {
            bra(joined);
        }
        mul.lo.u32(i, slot, warps);
        mad.wide.u32(lp, i, 8, losses);
        mad.wide.u32(hp, i, 4, hits);
        mov.f64(sum, 0f64);
        mov.u32(correct, 0);
        mov.u32(i, 0);
        label(warp_sum);
        ld.global.f64(part, [lp]);
        add.rn.f64(sum, sum, part);
        ld.global.u32(bits, [hp]);
        add.u32(correct, correct, bits);
        add.u64(lp, lp, 8);
        add.u64(hp, hp, 4);
        add.u32(i, i, 1);
        setp.lt.u32(more, i, warps);
        if more {
            bra(warp_sum);
        }
        mul.lo.u32(i, slot, columns);
        add.u32(i, i, log_at);
        mad.wide.u32(cp, i, 4, counts_out);
        st.global.u32([cp], correct);
        mad.wide.u32(tp, i, 8, totals_out);
        st.global.f64([tp], sum);
        note("an init column starts over the best of the slot");
        mad.wide.u32(q, slot, 4, best_correct);
        ld.global.u32(best_now, [q]);
        setp.gt.u32(better, correct, best_now);
        or.pred(better, better, is_init);
        testp.finite.f64(finite, sum);
        and.pred(better, better, finite);
        selp.u32(improved_now, 1, 0, better);
        if better {
            st.global.u32([q], correct);
        }
        setp.eq.u32(all_right, correct, rows);
        let first_perfect: pred;
        setp.ne.u32(first_perfect, stop_at_perfect, 0);
        and.pred(all_right, all_right, first_perfect);
        not.pred(finite, finite);
        or.pred(all_right, all_right, finite);
        if all_right {
            or.b32(mask, mask, DONE);
            mad.wide.u32(p, slot, 4, masks);
            st.global.u32([p], mask);
        }
        mov.u32(bits, flags);
        st.shared.u32([bits], improved_now);
        label(joined);
        bar.sync(0);
        mov.u32(bits, flags);
        ld.shared.u32(improved_now, [bits]);
        setp.eq.u32(stop, improved_now, 0);
        if stop {
            ret();
        }
        note("the weights of the slot, kept as its best, sixteen floats per thread in turn");
        let (from, to): (u64, u64);
        let left: u32;
        let more_copy: pred;
        let x: [f32; 16];
        mul.lo.u32(left, t, 16);
        mad.wide.u32(from, slot, params_bytes, params);
        mad.wide.u32(to, slot, params_bytes, best);
        mad.wide.u32(from, left, 4, from);
        mad.wide.u32(to, left, 4, to);
        label(copy);
        for k in 0..4 {
            ld.global.v4.f32(
                (x[4 * k], x[4 * k + 1], x[4 * k + 2], x[4 * k + 3]),
                [from + 16 * k],
            );
        }
        for k in 0..4 {
            st.global.v4.f32(
                [to + 16 * k],
                (x[4 * k], x[4 * k + 1], x[4 * k + 2], x[4 * k + 3]),
            );
        }
        add.u64(from, from, 4 * 16 * 128);
        add.u64(to, to, 4 * 16 * 128);
        add.u32(left, left, 16 * 128);
        setp.lt.u32(more_copy, left, params_len);
        if more_copy {
            bra(copy);
        }
    }
}
