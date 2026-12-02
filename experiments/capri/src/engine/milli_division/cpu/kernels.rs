//! The products and transposes of the CPU engine, as kernite x86-64-v3 kernels.
//!
//! A product works on 16 lanes of each row at a time: `out[j][l] (+)= sum_i w(i, j) x[i][l]`, with `w(i, j)` at
//! `w + i * si + j * SJ` floats. A block of `J` outputs keeps `2 J` sums in registers and broadcasts one weight at a
//! time, so a block of 6 has the 12 independent sums that keep both FMA units of a core busy through their latency.
//! The forward product, the input gradient and the weight gradient of a layer are all of this form: only the strides
//! differ.

#[kernite_macros::kernels]
pub(super) mod cpu {
    /// `out[j][l] (+)= sum_{i < count} w[i * si + j * SJ] x[i * xs + l]` for `j < J * blocks` and `l < 16`, with
    /// `out`'s rows `os` bytes apart. `shape` points at `count`, `si`, `xs` and `os`, the last three in bytes, and
    /// `blocks`; `count` and `blocks` are positive.
    #[instances(
        (6, false, 1), (4, false, 1), (2, false, 1), (1, false, 1),
        (6, true, 1), (4, true, 1), (2, true, 1), (1, true, 1),
        (6, false, 32), (4, false, 32), (2, false, 32), (1, false, 32),
        (6, true, 32), (4, true, 32), (2, true, 32), (1, true, 32),
        (6, true, 16), (4, true, 16), (2, true, 16), (1, true, 16)
    )]
    pub unsafe extern "sysv64" fn product<const J: usize, const ACC: bool, const SJ: usize>(
        out: *mut f32,
        w: *const f32,
        x: *const f32,
        shape: *const usize,
    ) {
        let (count, si, xs, os, blocks): (gpr, gpr, gpr, gpr, gpr);
        mov(count, [shape]);
        mov(si, [shape + 8]);
        mov(xs, [shape + 16]);
        mov(os, [shape + 24]);
        mov(blocks, [shape + 32]);
        let (o, pw, px, n): (gpr, gpr, gpr, gpr);
        let acc: [ymm; 2 * J];
        let (x0, x1, b): (ymm, ymm, ymm);
        label(block);
        mov(o, out);
        for j in 0..J {
            if ACC {
                vmovups(acc[2 * j], [o]);
                vmovups(acc[2 * j + 1], [o + 32]);
                add(o, os);
            } else {
                zero(acc[2 * j]);
                zero(acc[2 * j + 1]);
            }
        }
        mov(pw, w);
        mov(px, x);
        mov(n, count);
        label(step);
        vmovups(x0, [px]);
        vmovups(x1, [px + 32]);
        for j in 0..J {
            vbroadcastss(b, [pw + 4 * SJ * j]);
            vfmadd231ps(acc[2 * j], b, x0);
            vfmadd231ps(acc[2 * j + 1], b, x1);
        }
        add(pw, si);
        add(px, xs);
        dec(n);
        jnz(step);
        for j in 0..J {
            vmovups([out], acc[2 * j]);
            vmovups([out + 32], acc[2 * j + 1]);
            add(out, os);
        }
        add(w, 4 * SJ * J);
        dec(blocks);
        jnz(block);
    }

    /// `out[r][f] = x[f][r]` for `r < R` and `f < 32`: the first `R` lanes of a plane of 32 rows of 32 floats, as
    /// `R` rows of 32 floats. Eight by eight at a time, by unpacks, shuffles and swaps of 128-bit halves.
    #[instances(16, 32)]
    pub unsafe extern "sysv64" fn transpose<const R: usize>(out: *mut f32, x: *const f32) {
        let r: [ymm; 8];
        let t: [ymm; 8];
        for fb in 0..4 {
            for lb in 0..R / 8 {
                for i in 0..8 {
                    vmovups(r[i], [x + 128 * (8 * fb + i) + 32 * lb]);
                }
                for i in 0..4 {
                    vunpcklps(t[2 * i], r[2 * i], r[2 * i + 1]);
                    vunpckhps(t[2 * i + 1], r[2 * i], r[2 * i + 1]);
                }
                for h in 0..2 {
                    vshufps(r[4 * h], t[4 * h], t[4 * h + 2], 0x44);
                    vshufps(r[4 * h + 1], t[4 * h], t[4 * h + 2], 0xee);
                    vshufps(r[4 * h + 2], t[4 * h + 1], t[4 * h + 3], 0x44);
                    vshufps(r[4 * h + 3], t[4 * h + 1], t[4 * h + 3], 0xee);
                }
                for i in 0..4 {
                    vperm2f128(t[i], r[i], r[i + 4], 0x20);
                    vperm2f128(t[i + 4], r[i], r[i + 4], 0x31);
                }
                for i in 0..8 {
                    vmovups([out + 128 * (8 * lb + i) + 32 * fb], t[i]);
                }
            }
        }
    }
}

/// The strides of a product, in floats: `out[j][l] (+)= sum_{i < count} w[i * si + j * sj] x[i * xs + l]` for
/// `j < n` and the 16 lanes `l` that the slices given start at.
#[derive(Clone, Copy, Debug)]
pub(super) struct Product {
    pub count: usize,
    pub si: usize,
    pub sj: usize,
    pub xs: usize,
    pub os: usize,
    pub n: usize,
}

/// The product `p` of 16 lanes, into `out` or added to it. Each slice starts at the first element the product reaches
/// of it, and holds every element it reaches.
pub(super) fn product(out: &mut [f32], w: &[f32], x: &[f32], p: Product, accumulate: bool) {
    let Product {
        count,
        si,
        sj,
        xs,
        os,
        n,
    } = p;
    assert!(count > 0 && n > 0 && matches!(sj, 1 | 16 | 32));
    assert!((n - 1) * os + 16 <= out.len(), "product output {p:?}");
    assert!(
        (count - 1) * si + (n - 1) * sj < w.len(),
        "product weights {p:?}"
    );
    assert!((count - 1) * xs + 16 <= x.len(), "product input {p:?}");
    let mut j = 0;
    while j < n {
        let left = n - j;
        let (width, blocks) = match left {
            6.. => (6, left / 6),
            4 | 5 => (4, 1),
            2 | 3 => (2, 1),
            _ => (1, 1),
        };
        let shape = [count, 4 * si, 4 * xs, 4 * os, blocks];
        // SAFETY: the asserts keep each element that the blocks from output `j` reach in its slice: rows
        // `j..j + width * blocks` of `out`, from 16 lanes, the weights of those columns for `count` steps, and
        // `count` rows of 16 lanes of `x`. The crate is built for a CPU with AVX2 and FMA.
        unsafe {
            let (o, w) = (out.as_mut_ptr().add(j * os), w.as_ptr().add(j * sj));
            let (x, s) = (x.as_ptr(), shape.as_ptr());
            macro_rules! call {
                ($($width:literal),*) => {
                    match (width, accumulate, sj) {
                        $(
                            ($width, false, 1) => cpu::product::<$width, false, 1>(o, w, x, s),
                            ($width, true, 1) => cpu::product::<$width, true, 1>(o, w, x, s),
                            ($width, false, 32) => cpu::product::<$width, false, 32>(o, w, x, s),
                            ($width, true, 32) => cpu::product::<$width, true, 32>(o, w, x, s),
                            ($width, true, 16) => cpu::product::<$width, true, 16>(o, w, x, s),
                        )*
                        _ => panic!("no product kernel for {p:?}, accumulate {accumulate}"),
                    }
                };
            }
            call!(6, 4, 2, 1);
        }
        j += width * blocks;
    }
}

/// `out[r][f] = x[f][r]` for the first `rows` lanes, 16 or 32, of the plane `x` of 32 rows of 32 floats.
pub(super) fn transpose(out: &mut [f32], x: &[f32], rows: usize) {
    assert!(x.len() >= 31 * 32 + rows && out.len() >= rows * 32);
    // SAFETY: the kernel reads lanes below `rows` of the 32 rows of `x`, and writes `rows` rows of 32 floats of
    // `out`; the crate is built for a CPU with AVX2.
    unsafe {
        match rows {
            16 => cpu::transpose::<16>(out.as_mut_ptr(), x.as_ptr()),
            32 => cpu::transpose::<32>(out.as_mut_ptr(), x.as_ptr()),
            _ => panic!("transpose takes 16 or 32 lanes"),
        }
    }
}
