//! One warp per token, with the same row layout as the projection kernels.
//! A lane owns four channels per group. Inactive lanes participate in every warp sum.

#[kernite_macros::kernels]
pub(super) mod operations {
    fn unpack(first: f32, second: f32, word: u32) {
        let bits: u32;
        shl.b32(bits, word, 16);
        mov.b32(first, bits);
        and.b32(bits, word, 0xffff0000);
        mov.b32(second, bits);
    }

    fn warp_sum(sum: f32) {
        let other: f32;
        for step in 0..5 {
            let distance = (16 >> step) as u32;
            shfl.sync.bfly.b32(other, sum, distance, 31, 0xffffffff);
            add.rn.f32(sum, sum, other);
        }
    }

    fn exponential(result: f32, score: f32, maximum: f32) {
        sub.rn.f32(result, score, maximum);
        mul.rn.f32(result, result, 1.4426950408889634);
        ex2.approx.f32(result, result);
    }

    /// Forward builds a stable online softmax, saving the mean before the mass multiplier.
    /// Backward recomputes the scores, using the same maximum and denominator. For a read
    /// of mass M, probability p and incoming gradient g, the score derivative is
    /// M p <g, source - mean>. Each source gets M p g plus the score path through the query.
    /// The stream receives the newest source's accumulated gradient for its RMSNorm backward.
    #[instances((0, 1), (0, 2), (0, 4), (1, 1), (1, 2), (1, 4))]
    pub extern "ptx-kernel" fn mix<const BACKWARD: usize, const GROUPS: usize>(
        sources: *const u32,
        query: *const f32,
        stream: *mut u32,
        statistics: *mut f32,
        means: *mut f32,
        gradients: *mut f32,
        contributions: *mut f32,
        rows: u32,
        active: u32,
        count: u32,
        inverse_root: f32,
        log_gamma: f32,
        mass: f32,
    ) {
        let (lane, block, size, row, place, start, index, source): (u32, u32, u32, u32, u32, u32, u32, u32);
        let (past, first): (pred, pred);
        let address: u64;
        let (highest, total, dot, score, weight, previous, difference, derivative, prior): (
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
        let (words, packed): ([u32; 2 * GROUPS], [bf16x2; 2 * GROUPS]);
        let (reader, values, result, mean, incoming, accumulated): (
            [f32; 4 * GROUPS],
            [f32; 4 * GROUPS],
            [f32; 4 * GROUPS],
            [f32; 4 * GROUPS],
            [f32; 4 * GROUPS],
            [f32; 4 * GROUPS],
        );

        mov.u32(lane, tid.x);
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.y);
        mov.u32(row, tid.y);
        mad.lo.u32(row, block, size, row);
        setp.ge.u32(past, row, rows);
        if past {
            ret();
        }
        mov.f32(highest, -3.4028234e38);
        mov.f32(total, 0.0);
        if BACKWARD == 1 {
            setp.gt.u32(past, lane, 0);
            if past {
                bra(broadcast);
            }
            mad.wide.u32(address, row, 8, statistics);
            ld.global.v2.f32((highest, total), [address]);
            label(broadcast);
            shfl.sync.idx.b32(highest, highest, 0, 31, 0xffffffff);
            shfl.sync.idx.b32(total, total, 0, 31, 0xffffffff);
        }
        for channel in 0..4 * GROUPS {
            mov.f32(reader[channel], 0.0);
            mov.f32(result[channel], 0.0);
            mov.f32(mean[channel], 0.0);
            mov.f32(incoming[channel], 0.0);
            mov.f32(accumulated[channel], 0.0);
        }
        mad.lo.u32(place, row, active, lane);
        mul.lo.u32(start, place, (2 * GROUPS) as u32);
        setp.ge.u32(past, lane, active);
        if past {
            bra(prepared);
        }
        mad.wide.u32(address, lane, (16 * GROUPS) as u32, query);
        for channel in 0..4 * GROUPS {
            let offset = (4 * channel) as i64;
            ld.global.nc.f32(reader[channel], [address + offset]);
        }
        if BACKWARD == 1 {
            mad.wide.u32(address, start, 8, means);
            for group in 0..GROUPS {
                let offset = (16 * group) as i64;
                ld.global.v4.f32(
                    (mean[4 * group], mean[4 * group + 1], mean[4 * group + 2], mean[4 * group + 3]),
                    [address + offset],
                );
            }
            mad.wide.u32(address, start, 4, stream);
            for group in 0..GROUPS {
                let offset = (8 * group) as i64;
                ld.global.v2.b32((words[2 * group], words[2 * group + 1]), [address + offset]);
            }
            for pair in 0..2 * GROUPS {
                unpack(incoming[2 * pair], incoming[2 * pair + 1], words[pair]);
            }
        }
        label(prepared);
        mov.u32(source, 0);
        label(each);
        setp.ge.u32(past, source, count);
        if past {
            bra(finished);
        }
        for pair in 0..2 * GROUPS {
            mov.u32(words[pair], 0);
        }
        setp.ge.u32(past, lane, active);
        if past {
            bra(loaded);
        }
        mad.lo.u32(index, source, rows, row);
        mad.lo.u32(index, index, active, lane);
        mul.lo.u32(index, index, (2 * GROUPS) as u32);
        mad.wide.u32(address, index, 4, sources);
        for group in 0..GROUPS {
            let offset = (8 * group) as i64;
            ld.global.nc.v2.b32((words[2 * group], words[2 * group + 1]), [address + offset]);
        }
        label(loaded);
        for pair in 0..2 * GROUPS {
            unpack(values[2 * pair], values[2 * pair + 1], words[pair]);
        }
        mov.f32(dot, 0.0);
        for channel in 0..4 * GROUPS {
            fma.rn.f32(dot, values[channel], reader[channel], dot);
        }
        warp_sum(dot);
        setp.eq.u32(first, source, 0);
        selp.f32(prior, 0.0, log_gamma, first);
        fma.rn.f32(score, dot, inverse_root, prior);
        if BACKWARD == 0 {
            max.f32(previous, score, highest);
            exponential(weight, highest, previous);
            mov.f32(highest, previous);
            exponential(previous, score, highest);
            fma.rn.f32(total, total, weight, previous);
            for channel in 0..4 * GROUPS {
                mul.rn.f32(result[channel], result[channel], weight);
                fma.rn.f32(result[channel], values[channel], previous, result[channel]);
            }
        } else {
            exponential(weight, score, highest);
            mul.rn.f32(weight, weight, total);
            mov.f32(dot, 0.0);
            for channel in 0..4 * GROUPS {
                sub.rn.f32(difference, values[channel], mean[channel]);
                fma.rn.f32(dot, incoming[channel], difference, dot);
            }
            warp_sum(dot);
            mul.rn.f32(derivative, dot, weight);
            mul.rn.f32(derivative, derivative, inverse_root);
            setp.ge.u32(past, lane, active);
            if past {
                bra(next);
            }
            // A source spans one whole grid. Training rows are padded to a multiple of 64.
            let grid_rows: u32;
            mov.u32(grid_rows, nctaid.x);
            mul.lo.u32(grid_rows, grid_rows, size);
            mad.lo.u32(index, source, grid_rows, row);
            mad.lo.u32(index, index, active, lane);
            mul.lo.u32(index, index, (2 * GROUPS) as u32);
            mad.wide.u32(address, index, 8, gradients);
            for group in 0..GROUPS {
                let offset = (16 * group) as i64;
                ld.global.v4.f32(
                    (
                        accumulated[4 * group],
                        accumulated[4 * group + 1],
                        accumulated[4 * group + 2],
                        accumulated[4 * group + 3],
                    ),
                    [address + offset],
                );
            }
            for channel in 0..4 * GROUPS {
                fma.rn.f32(result[channel], values[channel], derivative, result[channel]);
                fma.rn.f32(accumulated[channel], incoming[channel], weight, accumulated[channel]);
                fma.rn.f32(accumulated[channel], reader[channel], derivative, accumulated[channel]);
            }
            for group in 0..GROUPS {
                let offset = (16 * group) as i64;
                st.global.v4.f32(
                    [address + offset],
                    (
                        accumulated[4 * group],
                        accumulated[4 * group + 1],
                        accumulated[4 * group + 2],
                        accumulated[4 * group + 3],
                    ),
                );
            }
            label(next);
        }
        add.u32(source, source, 1);
        bra(each);
        label(finished);
        setp.ge.u32(past, lane, active);
        if past {
            ret();
        }
        if BACKWARD == 0 {
            rcp.rn.f32(total, total);
            for channel in 0..4 * GROUPS {
                mul.rn.f32(mean[channel], result[channel], total);
                mul.rn.f32(result[channel], mean[channel], mass);
            }
            mad.wide.u32(address, start, 8, means);
            for group in 0..GROUPS {
                let offset = (16 * group) as i64;
                st.global.v4.f32(
                    [address + offset],
                    (mean[4 * group], mean[4 * group + 1], mean[4 * group + 2], mean[4 * group + 3]),
                );
            }
            mul.rn.f32(total, total, mass);
            setp.gt.u32(past, lane, 0);
            if past {
                bra(saved);
            }
            mad.wide.u32(address, row, 8, statistics);
            st.global.v2.f32([address], (highest, total));
            label(saved);
            for pair in 0..2 * GROUPS {
                cvt.rn.bf16x2.f32(packed[pair], result[2 * pair + 1], result[2 * pair]);
            }
        } else {
            mad.wide.u32(address, start, 8, contributions);
            for group in 0..GROUPS {
                let offset = (16 * group) as i64;
                st.global.v4.f32(
                    [address + offset],
                    (result[4 * group], result[4 * group + 1], result[4 * group + 2], result[4 * group + 3]),
                );
            }
            for pair in 0..2 * GROUPS {
                cvt.rn.bf16x2.f32(packed[pair], accumulated[2 * pair + 1], accumulated[2 * pair]);
            }
        }
        mad.wide.u32(address, start, 4, stream);
        for group in 0..GROUPS {
            let offset = (8 * group) as i64;
            st.global.v2.b32([address + offset], (packed[2 * group], packed[2 * group + 1]));
        }
    }

    /// The embedding also feeds the first attention directly.
    pub extern "ptx-kernel" fn embedding_gradient(stream: *mut u32, gradients: *const f32, pairs: u32) {
        let (block, size, pair, word): (u32, u32, u32, u32);
        let (address, target): (u64, u64);
        let (first, second, left, right): (f32, f32, f32, f32);
        let combined: bf16x2;
        let past: pred;
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(pair, tid.x);
        mad.lo.u32(pair, block, size, pair);
        setp.ge.u32(past, pair, pairs);
        if past {
            ret();
        }
        mad.wide.u32(target, pair, 4, stream);
        ld.global.b32(word, [target]);
        unpack(first, second, word);
        mad.wide.u32(address, pair, 8, gradients);
        ld.global.nc.v2.f32((left, right), [address]);
        add.rn.f32(first, first, left);
        add.rn.f32(second, second, right);
        cvt.rn.bf16x2.f32(combined, second, first);
        st.global.b32([target], combined);
    }
}
