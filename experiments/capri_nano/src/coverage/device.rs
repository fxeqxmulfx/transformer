//! Reconstruct a shuffled membership bit per pair with one thread per seed.
//! A draw needing rejection is sent to the original CPU shuffle.

#[kernite_macros::kernels]
pub(super) mod kernels {
    pub extern "ptx-kernel" fn frequencies(
        output: *mut u64,
        first: u32,
        count: u32,
        key: u64,
        offset: u64,
        increment: u64,
        first_multiplier: u64,
        second_multiplier: u64,
    ) {
        let (block, threads, lane, index, seed): (u32, u32, u32, u32, u32);
        let (branch, current): (pred, pred);
        mov.u32(block, ctaid.x);
        mov.u32(threads, ntid.x);
        mov.u32(lane, tid.x);
        mad.lo.u32(index, block, threads, lane);
        setp.ge.u32(branch, index, count);
        if branch {
            ret();
        }
        add.u32(seed, first, index);

        // Undo the shuffle on a prefix indicator. The last 4,703 swaps are
        // entirely inside the prefix and leave all its bits equal to one.
        // Word position p of thread i occupies shared cell 32*p + i.
        // Atomic AND both reads the old bit and transfers it out of the prefix.
        let previous: u32;
        let membership: shared<[u32; 295 * 32], 4>;
        let (base, address, slot, active, incoming, bit, position): (u32, u32, u32, u32, u32, u32, u32);
        setp.ge.u32(branch, lane, 32);
        if branch {
            bra(invalid);
        }
        mov.u32(base, membership);
        mad.lo.u32(base, lane, 4, base);
        mov.u32(slot, 0);
        mov.u32(active, 0xffffffff);
        label(initial);
        setp.ge.u32(branch, slot, 147);
        if branch {
            bra(initialized);
        }
        mad.lo.u32(address, slot, 128, base);
        atom.shared.exch.b32(previous, [address], active);
        add.u32(slot, slot, 1);
        bra(initial);
        label(initialized);

        let (state, mixed, shifted, wide, pointer): (u64, u64, u64, u64, u64);
        let (destination, bound, selected, column, flag, packed_word): (u32, u32, u32, u32, u32, u32);
        cvt.u64.u32(state, seed);
        xor.b64(state, state, key);
        add.u64(state, state, offset);
        mov.u32(bound, 4705);
        mov.u32(destination, 147);
        label(word);
        mov.u32(active, 0);
        mov.u32(position, 0);
        label(draw);
        setp.gt.u32(branch, bound, 9409);
        if branch {
            bra(finish_word);
        }
        shr.u64(shifted, state, 30);
        xor.b64(mixed, state, shifted);
        mul.lo.u64(mixed, mixed, first_multiplier);
        shr.u64(shifted, mixed, 27);
        xor.b64(mixed, mixed, shifted);
        mul.lo.u64(mixed, mixed, second_multiplier);
        shr.u64(shifted, mixed, 31);
        xor.b64(mixed, mixed, shifted);
        // The rejection threshold for any of these draws is below 9,409.
        // One possible rejection changes the alignment of every later draw.
        setp.lt.u64(branch, mixed, 9409);
        if branch {
            bra(rejected);
        }

        cvt.u64.u32(wide, bound);
        rem.u64(wide, mixed, wide);
        cvt.u32.u64(selected, wide);
        shr.u32(slot, selected, 5);
        and.b32(column, selected, 31);
        setp.ge.u32(branch, slot, 295);
        if branch {
            bra(invalid);
        }
        mad.lo.u32(address, slot, 128, base);
        setp.eq.u32(current, slot, destination);
        mov.u32(flag, 1);
        shl.b32(flag, flag, column);
        not.b32(flag, flag);
        if current {
            mov.u32(packed_word, active);
            and.b32(active, active, flag);
        } else {
            atom.shared.and.b32(packed_word, [address], flag);
        }
        shr.u32(incoming, packed_word, column);
        and.b32(incoming, incoming, 1);
        shl.b32(bit, incoming, position);
        or.b32(active, active, bit);
        add.u32(position, position, 1);
        add.u32(bound, bound, 1);
        add.u64(state, state, increment);
        setp.lt.u32(branch, position, 32);
        if branch {
            bra(draw);
        }
        label(finish_word);
        setp.ge.u32(branch, destination, 295);
        if branch {
            bra(invalid);
        }
        mad.lo.u32(address, destination, 128, base);
        atom.shared.exch.b32(previous, [address], active);
        add.u32(destination, destination, 1);
        setp.lt.u32(branch, destination, 295);
        if branch {
            bra(word);
        }
        // A row is 97 consecutive bits. The four words below are a
        // bitwise vector of 97 counters, each represented in seven planes.
        let right: [u32; 28];
        let answers: [u32; 28];
        let raw: [u32; 4];
        let row: [u32; 4];
        let (left, minimum_left, maximum_left, start_bit, shift, complement, ones, total): (
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
        );
        let (temporary, carry_right, carry_answers, next_carry, low): (u32, u32, u32, u32, u32);
        for plane in 0..28 {
            mov.u32(right[plane], 0);
            mov.u32(answers[plane], 0);
        }
        mov.u32(minimum_left, 97);
        mov.u32(maximum_left, 0);
        mov.u32(total, 0);
        mov.u32(left, 0);
        label(count_row);
        setp.ge.u32(branch, left, 97);
        if branch {
            bra(finish_counts);
        }
        mul.lo.u32(start_bit, left, 97);
        shr.u32(slot, start_bit, 5);
        setp.ge.u32(branch, slot, 292);
        if branch {
            bra(invalid);
        }
        mad.lo.u32(address, slot, 128, base);
        and.b32(shift, start_bit, 31);
        setp.gt.u32(branch, shift, 31);
        if branch {
            bra(invalid);
        }
        mov.u32(complement, 32);
        sub.u32(complement, complement, shift);
        mov.u32(ones, 0);
        for part in 0..4 {
            atom.shared.or.b32(raw[part], [address + 128 * part], 0);
        }
        for part in 0..4 {
            shr.u32(row[part], raw[part], shift);
            if part < 3 {
                shl.b32(temporary, raw[part + 1], complement);
                or.b32(row[part], row[part], temporary);
            } else {
                and.b32(row[part], row[part], 1);
            }
            popc.b32(temporary, row[part]);
            add.u32(ones, ones, temporary);
        }
        min.u32(minimum_left, minimum_left, ones);
        max.u32(maximum_left, maximum_left, ones);
        add.u32(total, total, ones);

        // Before row a, counter b must stand for the answer a+b. Advance
        // from the preceding row by rotating its counters right by one.
        for plane in 0..7 {
            and.b32(low, answers[4 * plane], 1);
            for part in 0..3 {
                shr.u32(answers[4 * plane + part], answers[4 * plane + part], 1);
                shl.b32(temporary, answers[4 * plane + part + 1], 31);
                or.b32(answers[4 * plane + part], answers[4 * plane + part], temporary);
            }
            mov.u32(answers[4 * plane + 3], low);
        }
        for part in 0..4 {
            mov.u32(carry_right, row[part]);
            mov.u32(carry_answers, row[part]);
            for plane in 0..7 {
                and.b32(next_carry, right[4 * plane + part], carry_right);
                xor.b32(right[4 * plane + part], right[4 * plane + part], carry_right);
                mov.u32(carry_right, next_carry);
                and.b32(next_carry, answers[4 * plane + part], carry_answers);
                xor.b32(answers[4 * plane + part], answers[4 * plane + part], carry_answers);
                mov.u32(carry_answers, next_carry);
            }
        }
        add.u32(left, left, 1);
        bra(count_row);
        label(finish_counts);
        setp.ne.u32(branch, total, 4704);
        if branch {
            bra(invalid);
        }
        let (eligible, preferred): ([u32; 4], [u32; 4]);
        let (extreme, combined, digit): (u32, u32, u32);
        let result: u64;
        cvt.u64.u32(result, minimum_left);
        cvt.u64.u32(wide, maximum_left);
        shl.b64(wide, wide, 24);
        or.b64(result, result, wide);
        // Choose the best remaining bit from most to least significant.
        // The output stores three minima followed by three maxima.
        for category in 0..4 {
            for part in 0..3 {
                mov.u32(eligible[part], 0xffffffff);
            }
            mov.u32(eligible[3], 1);
            mov.u32(extreme, 0);
            for rank in 0..7 {
                mov.u32(combined, 0);
                for part in 0..4 {
                    if category == 0 || category == 2 {
                        mov.u32(digit, right[4 * (6 - rank) + part]);
                    } else {
                        mov.u32(digit, answers[4 * (6 - rank) + part]);
                    }
                    if category < 2 {
                        not.b32(digit, digit);
                    }
                    and.b32(preferred[part], eligible[part], digit);
                    or.b32(combined, combined, preferred[part]);
                }
                setp.ne.u32(branch, combined, 0);
                if branch {
                    for part in 0..4 {
                        mov.u32(eligible[part], preferred[part]);
                    }
                }
                if category < 2 {
                    setp.eq.u32(branch, combined, 0);
                }
                if branch {
                    or.b32(extreme, extreme, 1 << (6 - rank));
                }
            }
            cvt.u64.u32(wide, extreme);
            if category < 2 {
                shl.b64(wide, wide, 8 * (1 + category));
            } else {
                shl.b64(wide, wide, 8 * (2 + category));
            }
            or.b64(result, result, wide);
        }
        bra(store);
        label(rejected);
        mov.u64(result, 0xffffffffffffffff);
        bra(store);
        label(invalid);
        mov.u64(result, 0xfffffffffffffffe);
        label(store);
        mad.wide.u32(pointer, index, 8, output);
        st.global.u64([pointer], result);
    }
}
